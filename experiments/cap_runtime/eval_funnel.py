"""Operator-side train cohorts, exposure history and paired promotion decisions."""

import hashlib
import hmac
import itertools
import json
import math
import os
import sqlite3
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dg_assets import AssetEntry, compute_cap_train_fold
from dg_contracts import BoundaryViolationError
from dg_judge import compare_paired_runs, wilson_ci95

if __package__ == "experiments.cap_runtime":
    from .. import cap_scene_shared as scene
else:
    import cap_scene_shared as scene


def is_full_train_allowed(role: str, *, include_fold3: bool) -> bool:
    return not include_fold3 or role in ("operator", "audit")


def compute_replay_budget(base_budget: int, *, distinct_seeds: int, distinct_strata: int,
                          bonus: int = 8) -> dict[str, Any]:
    unlocked = distinct_seeds >= 6 and distinct_strata >= 3
    extra = bonus if unlocked else 0
    return dict(base_budget=base_budget, bonus=extra, bonus_unlocked=unlocked, budget=base_budget + extra)


def t1_early_reject(candidate_rate: float, incumbent_rate: float, valid: int, *,
                    early_reject_margin: float = 0.15) -> bool:
    """Evaluate one hand at a time."""
    return valid >= 8 and candidate_rate < incumbent_rate - early_reject_margin - 1e-12


class ExposureLedger:
    """Private WAL ledger. Each successful submission reservation returns its epoch."""

    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS exposures(
                group_id TEXT, asset_id TEXT, tier TEXT, epoch INTEGER, round_id TEXT,
                ts REAL, task TEXT, stratum TEXT, outcome TEXT);
            CREATE TABLE IF NOT EXISTS dev_scans(task TEXT PRIMARY KEY, next_seed INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS counts(
                id INTEGER PRIMARY KEY, screens INTEGER, gates INTEGER, promotions INTEGER,
                budget_used INTEGER, rotations INTEGER, t1_cursor INTEGER NOT NULL DEFAULT 0);
            INSERT OR IGNORE INTO counts(id,screens,gates,promotions,budget_used,rotations) VALUES(1,0,0,0,0,0);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if "t1_cursor" not in {row[1] for row in self.db.execute("PRAGMA table_info(counts)")}:
                self.db.execute("ALTER TABLE counts ADD COLUMN t1_cursor INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        self.db.close()

    def reserve_dev_scan(self, task: str, span: int) -> int:
        """Reserve a disjoint T0 seed interval before doing any geometry work."""
        if type(span) is not int or span <= 0:
            raise ValueError("invalid development scan size")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT OR IGNORE INTO dev_scans VALUES(?,0)", (task,))
            start = self.db.execute("SELECT next_seed FROM dev_scans WHERE task=?", (task,)).fetchone()[0]
            self.db.execute("UPDATE dev_scans SET next_seed=next_seed+? WHERE task=?", (span, task))
            return start

    def record(self, *, group_id: str, asset_id: str, tier: str, epoch: int, round_id: str,
               task: str, stratum: str, outcome: str, ts: float | None = None) -> None:
        with self.db:
            self.db.execute("INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?)",
                            (group_id, asset_id, tier, epoch, round_id, time.time() if ts is None else ts,
                             task, stratum, outcome))

    def unique_groups_seen(self, tier: str | None = None) -> int:
        return self.db.execute("SELECT count(DISTINCT group_id) FROM exposures WHERE ? IS NULL OR tier=?",
                               (tier, tier)).fetchone()[0]

    def under_sampled_groups(self, candidates: Iterable[str], limit: int) -> list[str]:
        counts = dict(self.db.execute("SELECT group_id,count(*) FROM exposures GROUP BY group_id"))
        return sorted(set(candidates), key=lambda g: (counts.get(g, 0), g))[:limit]

    @property
    def t1_submissions(self) -> int:
        return self.db.execute("SELECT screens FROM counts").fetchone()[0]

    @property
    def t2_submissions(self) -> int:
        return self.db.execute("SELECT gates FROM counts").fetchone()[0]

    @property
    def t2_promotions(self) -> int:
        return self.db.execute("SELECT promotions FROM counts").fetchone()[0]

    @property
    def t1_epoch(self) -> int:
        return self.t1_submissions // 3

    @property
    def t2_epoch(self) -> int:
        return self.db.execute("SELECT gates/8 + rotations FROM counts").fetchone()[0]

    @property
    def t1_cursor(self) -> int:
        return self.db.execute("SELECT t1_cursor FROM counts").fetchone()[0]

    def reserve_t1(self, size: int) -> dict[str, int]:
        if type(size) is not int or not 1 <= size <= 1000:
            raise ValueError("invalid screen size")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            index = self.t1_submissions
            start = self.t1_cursor
            self.db.execute("UPDATE counts SET screens=screens+1, t1_cursor=t1_cursor+?", (size,))
            return dict(epoch=index // 3, start=start, screen_index=index)

    def record_submission(self, tier: str, *, t1_passed: bool = False, t1_delta: float = 0.) -> int:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if tier == "T1":
                epoch = self.t1_epoch
                self.db.execute("UPDATE counts SET screens=screens+1")
            elif tier == "T2":
                epoch = self.t2_epoch
                cost = int(not (t1_passed and t1_delta >= .02 - 1e-12))
                result = self.db.execute("""UPDATE counts SET gates=gates+1, budget_used=budget_used+?
                    WHERE gates < screens AND budget_used+? <= screens/5""", (cost, cost))
                if not result.rowcount:
                    raise ValueError("T2 confirmation budget exhausted")
            else:
                raise ValueError("expected T1 or T2")
            return epoch

    def record_promotion(self) -> bool:
        """Return whether to enqueue a private T3 audit."""
        with self.db:
            if not self.db.execute("UPDATE counts SET promotions=promotions+1 WHERE promotions<gates").rowcount:
                raise ValueError("no outstanding gate")
            return self.audit_due()

    def audit_due(self, *, milestone: bool = False) -> bool:
        count = self.t2_promotions
        return milestone or (count > 0 and count % 5 == 0)

    def check_overfit_gap(self, t2_rate: float, t3_rate: float, *, max_gap: float = .10) -> bool:
        rotate_epoch = t2_rate - t3_rate > max_gap + 1e-12
        if rotate_epoch:
            with self.db:
                self.db.execute("UPDATE counts SET rotations=rotations+1")
        return rotate_epoch


def _tier(group_id: str) -> str:
    fold = compute_cap_train_fold(group_id)
    if fold != 3:
        return "T1" if fold == 4 else "T0"
    # INVARIANT: A fixed threshold preserves the audit partition under task-specific filtering.
    digest = hmac.digest(b"dg-fold3-audit-v2", group_id.encode(), "sha256")
    return "T3" if int.from_bytes(digest, "big") * 10 < 3 * 2**256 else "T2"


def _pool(pool: Iterable[AssetEntry], tier: str) -> list[AssetEntry]:
    selected = []
    lineage = {}
    for asset in pool:
        if asset.split_name != "train":
            raise BoundaryViolationError("train assets required")
        for key in (asset.asset_id, asset.base_model_id, asset.parent_id,
                    asset.metadata.get("source_base_model_id"), asset.metadata.get("source_parent_id")):
            if key and lineage.setdefault(key, asset.group_id) != asset.group_id:
                raise BoundaryViolationError("inconsistent asset lineage")
        if _tier(asset.group_id) == tier:
            selected.append(asset)
    return selected


def _stratum(asset: AssetEntry) -> str:
    ext = asset.bbox_extents_m
    return "|".join((scene.aspect_bucket(ext), scene.size_bucket(max(ext)), scene.mass_bucket(asset.mass_kg)))


def task_seed_cycle(task: str, dev_seeds: Sequence[int], *,
                    t5_recipe: str | None = None) -> tuple[tuple[int, ...] | None, int | None]:
    if t5_recipe is not None:
        if os.getenv("DG_T5_TRAIN_RESIDUES", "").strip():
            raise ValueError("DG_T5_TRAIN_RESIDUES conflicts with a fixed T5 recipe")
        return scene.t5_residues(task, t5_recipe), 5
    if task == "T7":
        residues = {s % 3 for s in dev_seeds}
        if residues in ({1}, {2}):
            return (next(iter(residues)),), 3
    if task == "T5":
        env_raw = os.getenv("DG_T5_TRAIN_RESIDUES", "").strip()
        if env_raw:
            cycle = tuple(int(x) for x in env_raw.split(",") if x.strip())
            if not cycle or not all(0 <= r < 5 for r in cycle):
                raise ValueError("DG_T5_TRAIN_RESIDUES requires residues from 0 to 4")
            return cycle, 5
        return (0, 1, 2, 3, 4), 5
    return None, None


def task_seed_constraint(task: str, dev_seeds: Sequence[int]) -> tuple[int | None, int | None]:
    cycle, modulus = task_seed_cycle(task, dev_seeds)
    if cycle and len(set(cycle)) == 1:
        return cycle[0], modulus
    return None, None


def _case(asset: AssetEntry, task: str, base: int, idx: int, *,
          residue: int | None = None, modulus: int | None = None, t5_recipe: str | None = None) -> dict:
    constraint = dict(residue=residue, modulus=modulus) if None not in (residue, modulus) else {}
    seed = scene.balanced_episode_seed(3 * base if task == "T7" else base, task, idx,
                                       t5_recipe=t5_recipe, **constraint)
    return dict(case_id=f"{task}:{seed}:{asset.asset_id}", task=task, seed=seed,
                asset_id=asset.asset_id, group_id=asset.group_id, split_name="train",
                fold=compute_cap_train_fold(asset.group_id), stratum=_stratum(asset), **scene.t5_identity(t5_recipe))


def sample_dev_cases(pool: Iterable[AssetEntry], *, ledger: ExposureLedger | None, task: str,
                     n: int = 16, focus: str = "balanced", failure_buckets: Sequence[str] = (),
                     seed: int = 0, seed_residues: Sequence[int] | None = None,
                     seed_modulus: int | None = None, cycle_offset: int = 0,
                     t5_recipe: str | None = None) -> list[dict]:
    if focus not in ("balanced", "undersampled", "failures") or n < 0:
        raise ValueError("invalid sampling request")
    assets = _pool(pool, "T0")
    seen, strata, failures = Counter(), Counter(), set(failure_buckets)
    if ledger is not None:
        history = ledger.db.execute("""SELECT group_id,stratum,outcome FROM exposures
            WHERE tier='T0' AND task=? ORDER BY ts DESC""", (task,))
        for i, (group, bucket, outcome) in enumerate(history):
            seen[group] += 1
            strata[bucket] += 1
            if i < 64 and outcome not in ("success", "infra_error") and (
                    not failure_buckets or outcome in failure_buckets):
                failures.add(bucket)
    key = f"dev:{task}:{seed}".encode()
    queues = defaultdict(list)
    for asset in assets:
        bucket = _stratum(asset)
        failed = bucket in failures or asset.group_id in failures or asset.asset_id in failures
        queues[bucket, failed].append(asset)
    for queue in queues.values():
        queue.sort(key=lambda a: (seen[a.group_id], hmac.digest(key, a.asset_id.encode(), "sha256")), reverse=True)
    cases, used = [], set()
    while queues and len(cases) < n:
        def rank(pair):
            bucket, failed = pair
            group = queues[pair][-1].group_id
            priority = (seen[group], strata[bucket])
            if focus == "failures":
                return (not failed, *priority, pair)
            if focus == "balanced":
                return (bool(seen[group]), strata[bucket], not failed, seen[group], pair)
            return (*priority, pair)

        pair = min(queues, key=rank)
        asset = queues[pair].pop()
        if not queues[pair]:
            del queues[pair]
        if asset.group_id not in used:
            i = len(cases)
            residue = seed_residues[(i + cycle_offset) % len(seed_residues)] if seed_residues else None
            cases.append(_case(asset, task, seed, i, residue=residue, modulus=seed_modulus, t5_recipe=t5_recipe))
            used.add(asset.group_id)
            strata[pair[0]] += 1
    return cases


class _FrozenCase(dict):
    def _immutable(self, *args, **kwargs):
        raise TypeError("immutable cohort case")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class CohortManifest:
    manifest_id: str
    tier: str
    epoch: int
    task: str
    hands: tuple[str, ...]
    cases: tuple[dict, ...]
    group_ids: tuple[str, ...]
    recipe_digest: str
    created_at_s: float
    manifest_sha256: str

    def __post_init__(self):
        object.__setattr__(self, "hands", tuple(self.hands))
        object.__setattr__(self, "cases", tuple(map(_FrozenCase, self.cases)))
        object.__setattr__(self, "group_ids", tuple(self.group_ids))
        if self.group_ids != tuple(dict.fromkeys(c["group_id"] for c in self.cases)):
            raise BoundaryViolationError("inconsistent cohort groups")
        recipe = self.cases[0].get("t5_recipe") if self.cases else None
        if recipe and self.recipe_digest != _digest(scene.t5_identity(recipe)):
            raise ValueError("T5 manifest recipe digest mismatch")
        for case in self.cases:
            scene.check_t5_identity(case, recipe)
            if recipe:
                scene.check_t5_case(self.task, case["seed"], recipe)
            if case.get("split_name") != "train" or _tier(case["group_id"]) != self.tier:
                raise BoundaryViolationError("case outside tier")
        payload = vars(self).copy()
        if payload.pop("manifest_sha256") != _digest(payload):
            raise ValueError("cohort checksum mismatch")

    def save(self, path: str | Path) -> None:
        with tempfile.NamedTemporaryFile("w", dir=Path(path).parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                json.dump(vars(self), stream, sort_keys=True)
                stream.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "CohortManifest":
        return cls(**json.loads(Path(path).read_text()))


def assert_disjoint_blocks(t0: CohortManifest, t1: CohortManifest, t2: CohortManifest, t3: CohortManifest) -> None:
    seen = set()
    for index, cohort in enumerate((t0, t1, t2, t3)):
        if cohort.tier != f"T{index}" or seen.intersection(cohort.group_ids):
            raise BoundaryViolationError("overlapping or misassigned cohort")
        seen.update(cohort.group_ids)


def ordered_targets(assets: Iterable[AssetEntry], fold: int, task: str) -> tuple[AssetEntry, ...]:
    ordered = scene.stratified_order(assets, split_name="train", fold=fold, task=task)
    groups = {}
    for asset in ordered:
        groups.setdefault(asset.group_id, asset)
    return tuple(groups.values())


def build_manifest(pool: Iterable[AssetEntry], *, tier: str, task: str, hands: Sequence[str],
                   epoch: int | None = None, recipe_digest: str = "", ledger: ExposureLedger | None = None,
                   t2_size: int = 48, failure_buckets: Sequence[str] = (),
                   role: str = "operator", t1_size: int | None = None, start_offset: int | None = None,
                   seed_residue: int | None = None, seed_modulus: int | None = None,
                   seed_residues: Sequence[int] | None = None, t5_recipe: str | None = None) -> CohortManifest:
    """Pass a reserved epoch for submissions, or preview the ledger's next epoch."""
    if t5_recipe is not None:
        if seed_residue is not None or seed_residues is not None or seed_modulus is not None or recipe_digest:
            raise ValueError("conflicting T5 manifest settings")
        task_seed_cycle(task, (), t5_recipe=t5_recipe)
        recipe_digest = _digest(scene.t5_identity(t5_recipe))
    if role not in ("operator", "audit") and tier != "T0":
        raise BoundaryViolationError("blind cohort")
    assets = _pool(pool, tier)
    if epoch is None:
        epoch = 0
        if ledger and tier in ("T1", "T2"):
            epoch = ledger.t1_epoch if tier == "T1" else ledger.t2_epoch
    if (not assets or not hands or len(set(hands)) != len(hands) or epoch < 0
            or not 48 <= t2_size <= 256):
        raise ValueError("empty cohort or invalid configuration")
    if tier == "T0":
        anchors = sample_dev_cases(assets, ledger=None, task=task, n=8,
                                   seed_residues=seed_residues, seed_modulus=seed_modulus, t5_recipe=t5_recipe)
        fixed = {case["group_id"] for case in anchors}
        rotating = sample_dev_cases((a for a in assets if a.group_id not in fixed), ledger=ledger,
                                    task=task, n=8, seed=epoch+1, failure_buckets=failure_buckets,
                                    seed_residues=seed_residues, seed_modulus=seed_modulus,
                                    cycle_offset=len(anchors), t5_recipe=t5_recipe)
        selected = anchors + rotating
        cases = tuple(dict(c, hand=hands[(i // 2) % len(hands)], tier=tier) for i, c in enumerate(selected))
    else:
        unique = ordered_targets(assets, 4 if tier == "T1" else 3, task)
        size = {"T1": 24 if t1_size is None else t1_size, "T2": t2_size, "T3": min(256, len(unique))}[tier]
        if type(size) is not int or not 1 <= size <= 1000:
            raise ValueError("invalid cohort size")
        if start_offset is not None and (type(start_offset) is not int or start_offset < 0):
            raise ValueError("invalid cohort offset")
        start = (epoch * size if start_offset is None else start_offset) % len(unique)
        base = epoch if start_offset is None else start_offset
        selected = [_case(unique[(start+i) % len(unique)], task, base, i,
                          residue=seed_residues[i % len(seed_residues)] if seed_residues else seed_residue,
                          modulus=seed_modulus, t5_recipe=t5_recipe) for i in range(min(size, len(unique)))]
        cases = tuple(dict(case, hand=hand, tier=tier) for case in selected for hand in hands)
    data = dict(tier=tier, epoch=epoch, task=task, hands=tuple(hands), cases=cases,
                group_ids=tuple(dict.fromkeys(c["group_id"] for c in selected)), recipe_digest=recipe_digest)
    data.update(manifest_id=_digest(data)[:24], created_at_s=time.time())
    return CohortManifest(**data, manifest_sha256=_digest(data))


Row = Mapping[str, Any]
_FAILURES = frozenset("""
    no_contact lost_contact no_lift lost_lift tilt spill penetration clearance not_extracted
    give_up empty_hold reset_drift external_support shelf_collision wall_jamming extra_pick
    protected_disturbed support_chain missing_direct_support load_share excessive_robot_force other
""".split())


def _flag(row: Row, name: str) -> bool:
    return (bool(row.get(name)) or name in (row.get("failures") or ())
            or any(row.get(k) == name for k in ("status", "error", "reason", "termination_reason", "termination")))


def _key(row: Row) -> tuple:
    if row.get("case_id") is not None:
        return row["case_id"], row["hand"]
    return row["seed"], row["asset_id"], row["hand"]


def _cluster_p_one_sided(deltas: Sequence[float], direction: int) -> float:
    """Sign randomization by group, with a normal approximation for large sets."""
    if not direction:
        return 1.
    nonzero = [abs(x) for x in deltas if x]
    observed = direction * math.fsum(deltas)
    if len(nonzero) <= 14:
        signs = itertools.product((-1, 1), repeat=len(nonzero))
        tail = sum(math.fsum(x*y for x, y in zip(s, nonzero)) >= observed - 1e-12 for s in signs)
        return tail / 2**len(nonzero)
    return .5 * math.erfc(observed / math.sqrt(2 * math.fsum(x*x for x in nonzero)))


def _rates(pairs: list[tuple[bool, bool]]) -> dict:
    n = len(pairs)
    before = sum(x for x, _ in pairs)
    after = sum(y for _, y in pairs)
    return dict(n=n, incumbent_successes=before, candidate_successes=after,
                incumbent_rate=before/(n or 1), candidate_rate=after/(n or 1), delta=(after-before)/(n or 1))


def _success(row: Row) -> bool | None:
    if row.get("status") in ("invalid_asset", "error", "timeout") or _flag(row, "infra_error"):
        return None
    if row.get("steps") == 0 or any(_flag(row, name) for name in ("give_up", "policy_error", "isolation_violation")):
        return False
    value = row.get("success")
    return bool(value) if value in (0, 1) else None


def _matched(a: Row, b: Row) -> bool:
    fields = ("case_id", "hand", "group_id", "asset_id", "seed", "subtype", "task", "t5_recipe", "t5_batch_id")
    return (not _flag(a, "infra_error") and not _flag(b, "infra_error")
            and all(a.get(k) == b.get(k) for k in fields))


def decide_promotion(incumbent_digest: str, expected_incumbent_digest: str, candidate_digest: str,
                     incumbent_rows: Sequence[Row], candidate_rows: Sequence[Row],
                     min_delta: float = .02, worst_stratum_rescue: float = .05,
                     alpha: float = .10, max_stratum_regression: float = .05, *,
                     min_stratum_n: int = 16) -> dict[str, Any]:
    """Only a complete T2 comparison against the current best can promote."""
    superseded = incumbent_digest != expected_incumbent_digest
    veto = next((name for name in ("isolation_violation", "policy_error")
                 if any(_flag(row, name) for row in candidate_rows)), None)
    pairs, retry = [], []
    excluded_invalid_pairs = 0
    groups, hands, subtypes = defaultdict(list), defaultdict(list), defaultdict(list)
    failures = Counter()
    before, after = {}, {}
    for side, (rows, index) in enumerate(((incumbent_rows, before), (candidate_rows, after))):
        for i, row in enumerate(rows):
            try:
                key = _key(row)
            except KeyError:
                key = ("unidentified", side, i, None)
            if key in index:
                index[key] = dict(row, infra_error=True)
                continue
            index[key] = row
    for key in dict.fromkeys((*before, *after)):
        a, b = before.get(key, {}), after.get(key, {})
        group = a.get("group_id")
        matched = group and _matched(a, b)
        if matched and a.get("status") == b.get("status") == "invalid_asset":
            excluded_invalid_pairs += 1
            continue
        inc, cand = _success(a), _success(b)
        if not matched or inc is None or cand is None:
            retry.append({k: (a or b)[k] for k in ("case_id", "hand", "seed", "asset_id") if k in (a or b)})
            continue
        pair = inc, cand
        pairs.append(pair)
        groups[group].append(pair[1] - pair[0])
        hands[a["hand"]].append(pair)
        subtype = a.get("subtype") or b.get("subtype")
        if subtype:
            subtypes[subtype].append(pair)
        if not pair[1]:
            reason = (b.get("failure_bucket") or (b.get("failures") or [None])[0]
                      or b.get("reason") or b.get("termination_reason") or b.get("termination"))
            failures[reason if isinstance(reason, str) and reason in _FAILURES else "other"] += 1

    n = len(pairs)
    counts = compare_paired_runs([x for x, _ in pairs], [y for _, y in pairs])
    rates = _rates(pairs)
    per_hand = {k: _rates(v) for k, v in hands.items()}
    per_subtype = {k: _rates(v) for k, v in subtypes.items()}
    strata = [s for s in itertools.chain(per_hand.values(), per_subtype.values()) if s["n"] >= min_stratum_n]
    worst = min(strata, key=lambda s: (s["incumbent_rate"], s["delta"]), default=None)
    worst_gain = worst["delta"] if worst else 0.
    changes = [statistics.fmean(values) for values in groups.values()]
    delta = statistics.fmean(changes) if changes else 0.
    discordant = counts["rescued"] + counts["regressed"]
    direction = (delta > 0) - (delta < 0)
    p_mcnemar = 1.
    if direction and counts["rescued"] != counts["regressed"]:
        tail = counts["regressed"] if direction > 0 else counts["rescued"]
        log_scale = math.lgamma(discordant + 1) - discordant * math.log(2)
        p_mcnemar = min(1., math.fsum(
            math.exp(log_scale - math.lgamma(i + 1) - math.lgamma(discordant - i + 1))
            for i in range(tail + 1)))
    p_cluster = _cluster_p_one_sided(changes, direction)
    p_val = max(p_mcnemar, p_cluster) if n > len(groups) else p_mcnemar
    if superseded:
        verdict, reason = "superseded", "incumbent_changed"
    elif veto:
        verdict, reason = "rejected", veto
    elif retry or not n or n < math.ceil(.5 * (n + excluded_invalid_pairs)):
        verdict, reason = "inconclusive", "infra_incomplete"
    elif any(r.get("tier") != "T2" for r in itertools.chain(incumbent_rows, candidate_rows)):
        verdict, reason = "inconclusive", "not_promotion_gate"
    elif any(s["delta"] < -max_stratum_regression for s in strata):
        verdict, reason = "rejected", "stratum_regression"
    elif p_val <= alpha and (delta >= min_delta or (delta >= 0 and worst_gain >= worst_stratum_rescue)):
        verdict, reason = "promoted", "paired_gain"
    elif delta < -min_delta and p_val <= alpha:
        verdict, reason = "rejected", "paired_regression"
    else:
        verdict, reason = "inconclusive", "insufficient_evidence"
    return dict(rates, **counts, verdict=verdict, reason=reason, promoted=verdict == "promoted",
                incumbent_digest=incumbent_digest, candidate_digest=candidate_digest,
                scheduled=n + len(retry) + excluded_invalid_pairs, excluded_invalid_pairs=excluded_invalid_pairs,
                valid_pairs=n, infra_error=len(retry), retry_cases=retry,
                delta=delta, worst_stratum_gain=worst_gain, p_mcnemar=p_mcnemar,
                p_cluster=p_cluster, p_val=p_val, per_hand=per_hand, per_subtype=per_subtype,
                unique_groups=len(groups), top_3_failures=[name for name, _ in failures.most_common(3)],
                wilson_ci95_incumbent=wilson_ci95(rates["incumbent_successes"], n) if n else None,
                wilson_ci95_candidate=wilson_ci95(rates["candidate_successes"], n) if n else None)


def coarse_dev_summary(decision: Row) -> dict[str, Any]:
    interval = decision["wilson_ci95_candidate"]
    return dict(verdict=decision["verdict"], promoted=decision["promoted"], reason=decision["reason"],
                candidate_rate_rounded=round(decision["candidate_rate"], 2) if interval else None,
                wilson_ci95_rounded=[round(x, 2) for x in interval] if interval else None,
                delta_rounded=round(decision["delta"], 2) if interval else None,
                top_3_failures=[x for x in decision["top_3_failures"] if x in _FAILURES][:3])


def _rig_parts(name: str) -> tuple[str, str, str]:
    parts = name.split("__")
    if len(parts) == 3:
        arm, connector, hand = parts
        return hand, arm, connector
    return name, "legacy", "native"


@lru_cache(maxsize=16)
def _hand_order(hands: tuple[str, ...], seed: int) -> tuple[str, ...]:
    key = f"hands:{seed}".encode()

    def rank(value: str) -> bytes:
        return hmac.digest(key, value.encode(), "sha256")

    remaining = {name: _rig_parts(name) for name in hands}
    if len(remaining) != len(hands):
        raise ValueError("duplicate hands")
    axes = [sorted(set(axis), key=rank) for axis in zip(*remaining.values())]
    lengths = list(map(len, axes))
    if math.lcm(*lengths) == math.prod(lengths) == len(hands):
        # INVARIANT: Coprime axis periods visit each rig exactly once while minimizing each marginal count.
        rigs = {parts: name for name, parts in remaining.items()}
        return tuple(rigs[tuple(axis[i % len(axis)] for axis in axes)] for i in range(len(hands)))
    counts = [Counter() for _ in axes]
    ranks = {name: rank(name) for name in hands}
    ordered = []
    while remaining:
        def priority(name):
            return (*[c[v] for c, v in zip(counts, remaining[name])], ranks[name])

        name = min(remaining, key=priority)
        ordered.append(name)
        for counter, value in zip(counts, remaining.pop(name)):
            counter[value] += 1
    return tuple(ordered)


def sample_hand_cohort(hands: Sequence[str], k: int, epoch: int, *, seed: int = 0) -> tuple[str, ...]:
    if k <= 0 or k >= len(hands):
        return tuple(hands)
    ordered = _hand_order(tuple(hands), seed)
    return tuple(ordered[(epoch * k + i) % len(ordered)] for i in range(k))


def summarize_hands(hands: Sequence[str], *, sample_limit: int = 6) -> str:
    if len(hands) <= 8:
        return str(list(hands))
    types, arms, connectors = (len(set(axis)) for axis in zip(*map(_rig_parts, hands)))
    examples = ", ".join(hands[:sample_limit])
    if len(examples) > 175:
        examples = examples[:171].rsplit(", ", 1)[0] + ", …"
    return f"{len(hands)} modular hands ({arms} arms, {connectors} connectors, {types} hand types, e.g. {examples})"

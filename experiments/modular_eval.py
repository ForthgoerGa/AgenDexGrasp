"""Frozen V6 comparison schedule and paired extension. No asset or policy access."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from cap_scene_shared import T5_CARDINALITIES, balanced_episode_seed, t5_identity, t5_options, t5_residues
from dg_judge import compare_paired_runs, wilson_ci95
from eval_suite import TASKS, TIERS, catalog_id, validate_split

SEEN = "seen_train_rig"
OUTSIDE = "outside_task_training"
RETRY = ("error", "timeout")
VALID = ("ok", "policy_failure")
LIMIT = 4


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Freeze:
    task: str
    policy_sha256: str
    simulator_sha256: str
    protocol_sha256: str
    scene_manifest_sha256: str
    training_sha256: str
    split_sha256: str
    screening_sha256: str
    t5_recipe: str | None = None


@dataclass(frozen=True)
class Episode:
    run: str
    task: str
    index: int
    seed: int
    rig: str
    tier: str
    bucket: str
    legacy_slot: str | None
    t5_recipe: str | None = None

    @property
    def key(self) -> str:
        return digest(_fields(self))


def _fields(item: Episode | Freeze) -> dict:
    fields = asdict(item)
    if fields["t5_recipe"] is None:
        del fields["t5_recipe"]
    return fields


def _unique(values: list[str]) -> set[str]:
    if not isinstance(values, list) or not values or any(catalog_id(x) != x for x in values):
        raise ValueError("expected canonical rig list")
    if len(values) != len(set(values)):
        raise ValueError("duplicate rig")
    return set(values)


def _bucket(task: str, seed: int) -> str:
    if task == "T5":
        return "n=" + str(T5_CARDINALITIES[seed % 5])
    if task == "T3":
        return ("dense_9_15", "ultra_dense_16_25")[seed % 2]
    if task == "T6":
        return ("6A_handled", "6B_handle_free")[seed % 2]
    prefix, variant = ("box", "deep") if task == "T7_in_box" else ("cabinet", "clutter")
    return prefix + ("_" + variant if seed // 3 % 2 else "_standard")


def schedule(freeze: Freeze, split: dict, screening: dict, training: list[str]) -> tuple[Episode, ...]:
    """Bind ordered legacy lists and the actual per-task roster to a frozen run."""
    task = freeze.task
    pins = _fields(freeze)
    strict = screening.get("strict_box_seen", False)
    if type(strict) is not bool or (strict and task != "T7_in_box"):
        raise ValueError("strict_box_seen requires Box")
    if freeze.t5_recipe is not None:
        t5_residues(task, freeze.t5_recipe)
    if task not in TASKS or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                                for k, v in pins.items() if k not in ("task", "t5_recipe")):
        raise ValueError("invalid task or freeze")
    if (freeze.training_sha256, freeze.split_sha256, freeze.screening_sha256) != (
        digest(training), digest(split), digest(screening)
    ):
        raise ValueError("manifest digest mismatch")
    validate_split([x for group in split.values() for x in group], split)
    if any(catalog_id(x) != x for group in split.values() for x in group):
        raise ValueError("noncanonical split")
    legacy = screening["train_verified"]
    actual = _unique(training)
    base = _unique(legacy)
    box = _unique(screening["train_box_verified"])
    if not box <= base <= set(split["train"]) or actual != (box if task == "T7_in_box" else base):
        raise ValueError("task training roster mismatch")
    old = screening["unseen_tiers_verified"]
    if set(old) != set(TIERS) or old[TIERS[2]] or old[TIERS[3]]:
        raise ValueError("expected original V6 screening")
    pools = [old[TIERS[0]], old[TIERS[1]], split[TIERS[2]], split[TIERS[3]]]
    if list(map(len, pools)) != [20, 23, 27, 1] or (len(base), len(box)) != (270, 255):
        raise ValueError("unexpected V6 pool size")
    components = [set(col) for col in zip(*(x.split("__") for x in actual))]
    unseen = ("xarm7", "yaw_45deg", "allegro_v4")
    if any(x in col for x, col in zip(unseen, components)):
        raise ValueError("unseen component in task training")
    for tier, rigs, missing in zip(TIERS, pools, ({1}, {2}, {0}, {0, 1, 2}), strict=True):
        if not _unique(rigs) <= set(split[tier]):
            raise ValueError("assignment outside frozen split")
        for rig in rigs:
            for i, value in enumerate(rig.split("__")):
                if not (value == unseen[i] if i in missing else value in components[i]):
                    raise ValueError("component contamination")
    version = "modular-box-strict-seen-v1" if strict else "modular-v6-paired-v1"
    run = digest([version, pins])
    if strict:
        spare = iter(rig for rig in legacy[250:] if rig in actual)
        legacy = [rig if rig in actual else next(spare) for rig in legacy[:250]]
    rows = []
    for i in range(1000):
        block, pos = divmod(i, 8)
        seed = balanced_episode_seed(0, task, i, **t5_options(freeze))
        if pos in (0, 1, 4, 5):
            slot = "strict_control" if strict else "legacy_control"
            rig = legacy[(2 * block + pos // 4) % len(legacy)]
            tier = SEEN if rig in actual else OUTSIDE
        else:
            k = int(pos >= 6)
            slot = tier = TIERS[k]
            rig = pools[k][block % len(pools[k])]
        rows.append(Episode(run, task, i, seed, rig, tier, _bucket(task, seed), slot, freeze.t5_recipe))
    controls = defaultdict(list)
    for row in rows:
        if row.tier == SEEN and row.index % 8 in (4, 5):
            controls[row.bucket].append(row)
    for i in range(250):
        target = rows[8 * (i // 2) + i % 2]
        ref = target if target.tier == SEEN else controls[target.bucket].pop()
        for k in (2, 3):
            rig = pools[k][i // 2 % len(pools[k])]
            rows.append(Episode(run, task, ref.index, ref.seed, rig, TIERS[k], ref.bucket, None, freeze.t5_recipe))
    return tuple(rows)


@dataclass(frozen=True)
class Attempt:
    key: str
    number: int
    status: str
    success: bool
    policy_sha256: str
    simulator_sha256: str
    scene_sha256: str | None = None
    bucket: str | None = None


def _counts(items: list[tuple[Episode, Attempt | None]]) -> dict:
    counts = Counter(a.status if a else "missing" for _, a in items)
    valid = [(e, a) for e, a in items if a and a.status in VALID]
    n = len(valid)
    wins = sum(a.success for _, a in valid)
    return dict(scheduled=len(items), valid=n, wins=wins, statuses=dict(counts),
                scheduled_rigs=len({e.rig for e, _ in items}), valid_rigs=len({e.rig for e, _ in valid}),
                sr=wins / n if n else None, wilson_ci95=list(wilson_ci95(wins, n)) if n else None,
                attempts=sum(a.number for _, a in items if a))


def summarize(freeze: Freeze, split: dict, screening: dict, training: list[str],
              attempts: Iterable[Attempt]) -> dict:
    """Replay an append-only operator journal. Each retry must retain its original key."""
    rows = schedule(freeze, split, screening, training)
    by_key = {e.key: e for e in rows}
    latest: dict[str, Attempt] = {}
    scenes: dict[int, str] = {}
    for a in attempts:
        e = by_key.get(a.key)
        if e is None or (a.policy_sha256, a.simulator_sha256) != (
                freeze.policy_sha256, freeze.simulator_sha256):
            raise ValueError("unknown episode or changed execution environment")
        prior = latest.get(a.key)
        if (type(a.number) is not int or a.number != (prior.number + 1 if prior else 1)
                or a.number > LIMIT or (prior and prior.status not in RETRY)):
            raise ValueError("invalid retry")
        if (a.status not in (*VALID, *RETRY, "invalid_asset") or type(a.success) is not bool
                or (a.success and a.status != "ok")):
            raise ValueError("invalid outcome")
        if a.status in VALID and (not a.scene_sha256 or a.bucket != e.bucket):
            raise ValueError("missing scene proof or unexpected bucket")
        if a.bucket is not None and a.bucket != e.bucket:
            raise ValueError("scene bucket mismatch")
        if a.scene_sha256 is not None:
            if (not re.fullmatch("[0-9a-f]{64}", a.scene_sha256)
                    or scenes.setdefault(e.index, a.scene_sha256) != a.scene_sha256):
                raise ValueError("scene mismatch between attempts or paired rigs")
        latest[a.key] = a
    groups = defaultdict(list)
    buckets = defaultdict(list)
    legacy = defaultdict(list)
    pending = []
    items = []
    for key, e in by_key.items():
        a = latest.get(key)
        item = (e, a)
        items.append(item)
        if a is None or (a.status in RETRY and a.number < LIMIT):
            pending.append((key, a.number + 1 if a else 1))
        groups[e.tier].append(item)
        buckets[e.tier, e.bucket].append(item)
        if e.legacy_slot:
            legacy[e.legacy_slot].append(item)
    comparisons = {}
    for left, right in ((SEEN, TIERS[2]), (SEEN, TIERS[3]), (TIERS[2], TIERS[3])):
        earlier = {e.index: a for e, a in groups[left] if a and a.status in VALID}
        pairs = [(earlier[e.index].success, a.success) for e, a in groups[right]
                 if a and a.status in VALID and e.index in earlier]
        comparisons[left + "_to_" + right] = dict(
            scheduled=len(groups[right]), common_valid=len(pairs),
            paired=compare_paired_runs(*map(list, zip(*pairs))) if pairs else None)
    return dict(freeze=_fields(freeze), run=rows[0].run, complete=not pending, pending=pending,
                **t5_identity(freeze.t5_recipe),
                overall=_counts(items), legacy_1000=_counts(items[:1000]),
                legacy_slots={k: _counts(v) for k, v in legacy.items()},
                by_tier={k: _counts(v) for k, v in groups.items()},
                by_bucket={k + "/" + b: _counts(v) for (k, b), v in buckets.items()},
                paired=comparisons, tier4_limitation="One rig only. No between-rig inference.")

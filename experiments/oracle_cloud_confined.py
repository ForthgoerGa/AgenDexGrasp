"""Build and verify cross-fold T7 development schedules for full-surface cloud training."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from oracle_cloud_budget import LEGACY_PROTOCOL, PROTOCOL
from oracle_cloud_report import Attempt, Case, SAMPLER, attempt, batch_protocol, case_key, paired_report
from dg_judge import wilson_ci95

RECIPE = "confined-ordinal-v1"
HANDS = ("xhand", "shadow", "wuji")
GEOMETRY = {
    "T7_in_cabinet": "forced target does not fit the cabinet",
    "T7_in_box": "forced target is absent from the box pool",
}
RESET = {"settle_shift": "cold_reset", "invalid_drop": "_validate_settled_drop"}


def ordinal(seed: int) -> int:
    if type(seed) is not int or seed < 0 or seed % 3 not in (1, 2):
        raise ValueError("invalid confined seed")
    return seed // 3


def schedule(start: int, count: int) -> list[list]:
    """Each group of six ordinals covers three development folds and both fixture subtypes."""
    if type(start) is not int or start < 0 or type(count) is not int or count < 6 or count % 6:
        raise ValueError("expected a nonnegative offset and complete six-scene blocks")
    return [["T7", 3 * i + family, hand, "candidate"]
            for i in range(start, start + count) for family in (1, 2) for hand in HANDS]


def _events(path: Path) -> dict[Case, str]:
    """Read separate, normalized operator log lines for pre-control exclusions."""
    result = {}
    for line in path.read_text(encoding="utf8").splitlines():
        match = re.fullmatch(r"OPC (COMPILE|ACTIVATION) T7 ([a-z0-9_]+) ([0-9]+) (.+)", line)
        if not match:
            raise ValueError("invalid confined event")
        stage, hand, number, detail = match.groups()
        if hand == "xarm7__eaas_quick_change__wuji":
            hand = "wuji"
        key = case_key("T7", int(number), hand, "candidate")[:3]
        if key in result:
            raise ValueError("duplicate confined event")
        if stage == "COMPILE" and detail == "InvalidContractError " + GEOMETRY[key[0]]:
            result[key] = "ineligible_geometry"
        elif stage == "ACTIVATION" and detail in {f"{r} InvalidContractError {o}" for r, o in RESET.items()}:
            result[key] = detail.split()[0]
        else:
            raise ValueError("unclassified confined event")
    return result


def _checked_row(row: dict, revision: str, excluded: str | None) -> Attempt:
    seed = row["seed"]
    if (row.get("target_schedule") != RECIPE or type(row.get("target_ordinal")) is not int
            or row["target_ordinal"] != ordinal(seed) or row.get("revision") != revision
            or row.get("sampler_sha256") != SAMPLER or row.get("split", "train") != "train"
            or row.get("validation", False) is not False or row.get("track", "ORACLE_CLOUD") != "ORACLE_CLOUD"
            or row.get("protocol_sha256", LEGACY_PROTOCOL) not in (LEGACY_PROTOCOL, PROTOCOL)):
        raise ValueError("unexpected confined schedule, source or partition")
    if excluded is None:
        result = attempt(row, revision)
        if result.fold != ordinal(seed) % 3:
            raise ValueError("unexpected development fold or missing reset event")
        return result
    forbidden = {"initial_public", "tick", "final_tick", "stop", "probe_judgment", "commands_sha256", "target_fold"}
    expected = {"ok": False, "error": "cloud training scene unavailable", "error_type": "InvalidContractError"}
    if row.get("error") != "RuntimeError" or row.get("reason") != str(expected) or forbidden.intersection(row):
        raise ValueError("conflicting failure evidence")
    if excluded == "ineligible_geometry":
        if "activation_failure" in row:
            raise ValueError("conflicting compilation and activation")
    elif row.get("activation_failure") != dict(reason=excluded, exception="InvalidContractError", origin=RESET[excluded]):
        raise ValueError("mismatched activation failure")
    return Attempt(None, "", "", "", excluded, False, row.get("protocol_sha256", LEGACY_PROTOCOL))


def read_confined(revision: str, manifest: Path, shards: list[Path], events: Path) -> dict[Case, Attempt]:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full revision")
    planned = json.loads(manifest.read_bytes())
    if not isinstance(planned, list) or not planned or not all(isinstance(v, list) and len(v) == 4 for v in planned):
        raise ValueError("expected a nonempty schedule")
    keys = {case_key(*v) for v in planned}
    start = min(ordinal(k[2]) for k in keys)
    if len(keys) != len(planned) or keys != {case_key(*v) for v in schedule(start, len(planned) // 6)}:
        raise ValueError("incomplete, duplicated or unbalanced confined schedule")
    failures = _events(events)
    records = {}
    for shard in shards:
        with shard.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                key = case_key(row["task"], row["seed"], row["hand"], row["variant"])
                if key not in keys or key[:3] in records:
                    raise ValueError("duplicate or unscheduled confined attempt")
                records[key[:3]] = _checked_row(row, revision, failures.pop(key[:3], None))
    if failures or len(records) != len(keys):
        raise ValueError("unmatched events or missing attempts")
    batch_protocol(records)
    return records


def _counts(rows: list[Attempt]) -> dict:
    valid = [r for r in rows if r.fold is not None]
    n = len(valid)
    won = sum(r.success for r in valid)
    return dict(scheduled=len(rows), valid=n, invalid=len(rows) - n, successes=won,
                rate=won / n if n else None, wilson_ci95=wilson_ci95(won, n) if n else None,
                exclusions=dict(Counter(r.reason for r in rows if r.fold is None)),
                failures=dict(Counter(r.reason for r in valid if not r.success)))


def summarize(rows: dict[Case, Attempt]) -> dict:
    settings = []
    for task, hand in sorted({key[:2] for key in rows}):
        group = [(k[2], rows[k]) for k in sorted(rows) if k[:2] == (task, hand)]
        folds = {str(f): _counts([r for s, r in group if ordinal(s) % 3 == f]) for f in range(3)}
        settings.append(dict(task=task, hand=hand, by_fold=folds,
                             valid_seeds=[s for s, r in group if r.fold is not None],
                             excluded=[dict(seed=s, reason=r.reason) for s, r in group if r.fold is None],
                             **_counts([r for _, r in group])))
    return dict(track="ORACLE_CLOUD", split="train", partition="development", formal_evaluation=False,
                schedule=RECIPE, protocol_sha256=batch_protocol(rows), sampler_sha256=SAMPLER,
                settings=settings, totals=_counts(list(rows.values())))


def compare(before: dict[Case, Attempt], after: dict[Case, Attempt]) -> dict:
    if before.keys() != after.keys() or not before:
        raise ValueError("different confined schedules")
    shared = [k for k in before if before[k].fold is not None and after[k].fold is not None]
    result = paired_report({k: before[k] for k in shared}, {k: after[k] for k in shared}) if shared else {"settings": []}
    result.update(previous=summarize(before), current=summarize(after), eligible_in_both=len(shared),
                  scheduled_per_version=len(before), formal_evaluation=False, split="train",
                  partition="development", track="ORACLE_CLOUD", schedule=RECIPE,
                  only_previous=[list(k) for k in sorted(before) if before[k].fold is not None and after[k].fold is None],
                  only_current=[list(k) for k in sorted(before) if before[k].fold is None and after[k].fold is not None])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    plan = mode.add_parser("plan")
    plan.add_argument("--start", type=int, required=True)
    plan.add_argument("--count", type=int, required=True)
    report = mode.add_parser("report")
    report.add_argument("--schedule", type=Path, required=True)
    report.add_argument("--revision", required=True)
    report.add_argument("--events", type=Path, required=True)
    report.add_argument("--metrics", type=Path, nargs="+", required=True)
    report.add_argument("--previous-revision")
    report.add_argument("--previous-events", type=Path)
    report.add_argument("--previous-metrics", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "plan":
        print(json.dumps(schedule(args.start, args.count)))
        return
    previous = (args.previous_revision, args.previous_events, args.previous_metrics)
    if any(v is not None for v in previous) and not all(previous):
        parser.error("comparison requires all previous run arguments")
    current = read_confined(args.revision, args.schedule, args.metrics, args.events)

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if all(previous):
        prior = read_confined(args.previous_revision, args.schedule, args.previous_metrics, args.previous_events)
        out = compare(prior, current)
        out.update(previous_revision=args.previous_revision, previous_events_sha256=digest(args.previous_events),
                   previous_metrics_sha256=sorted(map(digest, args.previous_metrics)))
    else:
        out = summarize(current)
    out.update(revision=args.revision, schedule_sha256=digest(args.schedule), events_sha256=digest(args.events),
               metrics_sha256=sorted(map(digest, args.metrics)))
    print(json.dumps(out, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

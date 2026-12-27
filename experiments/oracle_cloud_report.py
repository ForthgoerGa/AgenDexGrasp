"""Recompute development outcomes from scheduled Isaac cloud attempts and their metric shards."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from cap_scene_shared import t5_index
from dg_judge import compare_paired_runs, wilson_ci95
from oracle_cloud_budget import LEGACY_PROTOCOL, PROTOCOL, cloud_budget

SAMPLER = "4955049e22896f785252aece50a76b0ee802db8634ce6be4584aa0ab414cb55d"
Case = tuple[str, str, int]
Key = tuple[str, str, int, str]


@dataclass(frozen=True)
class Attempt:
    fold: int | None
    initial: str
    scene: str
    calibration: str
    reason: str
    success: bool
    protocol: str = PROTOCOL
    ticks: int = 0


def case_key(task: str, seed: int, hand: str, variant: str) -> Key:
    if type(seed) is not int or seed < 0 or hand not in ("xhand", "shadow", "wuji"):
        raise ValueError("invalid cloud schedule")
    if task == "T7":
        task = {1: "T7_in_cabinet", 2: "T7_in_box"}.get(seed % 3, "")
    if task not in ("T3", "T5", "T6", "T7_in_box", "T7_in_cabinet") or variant not in ("candidate", "incumbent"):
        raise ValueError("unsupported task or controller")
    if task == "T5":
        t5_index(seed, "t5-pair-v1")
    if task.startswith("T7") and seed % 3 != (2 if task == "T7_in_box" else 1):
        raise ValueError("wrong confined scene")
    return task, hand, seed, variant


def _digest(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("missing cloud digest")
    return value


def attempt(row: dict, revision: str) -> Attempt:
    if (row.get("revision") != revision or row.get("sampler_sha256") != SAMPLER
            or row.get("split", "train") != "train" or row.get("validation", False) is not False
            or row.get("track", "ORACLE_CLOUD") != "ORACLE_CLOUD"):
        raise ValueError("unexpected revision, sampler or cohort")
    protocol = row.get("protocol_sha256", LEGACY_PROTOCOL)
    timing = cloud_budget(row["task"], protocol)
    if "max_ticks" in row and (type(row["max_ticks"]) is not int or row["max_ticks"] != timing.max_ticks):
        raise ValueError("wrong cloud action limit")
    fold = row.get("target_fold")
    if fold is not None and (type(fold) is not int or fold not in (0, 1, 2)):
        raise ValueError("outside development folds")
    if "error" in row:
        rejected = row.get("activation_failure")
        if (rejected != {"exception": "InvalidContractError", "origin": "_validate_settled_drop",
                         "reason": "invalid_drop"} or row.get("error") != "RuntimeError"
                or any(k in row for k in ("probe_judgment", "tick", "final_tick", "initial_public", "stop"))):
            raise ValueError("unclassified infrastructure error")
        return Attempt(None, "", "", "", "invalid_drop", False, protocol)
    if (row.get("rev") != revision or "protocol_sha256" not in row
            or row.get("track") != "ORACLE_CLOUD" or fold is None or "activation_failure" in row):
        raise ValueError("unverified cloud run")
    tick = row.get("tick")
    verdict = row.get("probe_judgment")
    stopped = row.get("stop")
    if (type(tick) is not int or not 0 <= tick <= timing.max_ticks or not isinstance(verdict, dict)
            or type(row.get("final_tick")) is not int or row["final_tick"] != tick
            or type(verdict.get("steps")) is not int or verdict["steps"] != tick
            or type(verdict.get("success")) is not bool or type(row.get("dt")) not in (int, float)
            or not math.isclose(row["dt"], tick / 120., abs_tol=1e-6, rel_tol=0.)
            or row.get("target_count") != (2 if row["task"] == "T5" else 1)
            or "stop" not in row or (stopped is not None and not (isinstance(stopped, dict) and stopped.get("error")))
            or (not timing.completed(tick) and stopped is None)):
        raise ValueError("incomplete or inconsistent cloud attempt")
    error = row.get("transform_error_m")
    if tick and (type(error) not in (int, float) or not 0. <= error < 2e-6):
        raise ValueError("invalid surface transform")
    reason = verdict.get("reason")
    if not isinstance(reason, str) or not re.fullmatch("[a-z0-9_]{1,80}", reason):
        raise ValueError("invalid verdict reason")
    if verdict["success"] != (reason == "success" and timing.completed(tick)):
        raise ValueError("inconsistent verdict")
    return Attempt(fold, _digest(row.get("initial_public")), _digest(row.get("scene_sha256")),
                   _digest(row.get("calibration_sha256")), "policy_stop" if stopped else reason,
                   verdict["success"] and stopped is None, protocol, tick)


def read_batch(revision: str, schedule: Path, shards: list[Path]) -> dict[Key, Attempt]:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full revision")
    planned = json.loads(schedule.read_bytes())
    if not isinstance(planned, list) or not planned or not all(isinstance(v, list) and len(v) == 4 for v in planned):
        raise ValueError("expected a nonempty cloud schedule")
    keys = {case_key(*v) for v in planned}
    if len(keys) != len(planned):
        raise ValueError("duplicate scheduled attempt")
    rows = {}
    for path in shards:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                key = case_key(row["task"], row["seed"], row["hand"], row["variant"])
                if key not in keys or key in rows:
                    raise ValueError("duplicate or unscheduled attempt")
                rows[key] = attempt(row, revision)
    if rows.keys() != keys:
        raise ValueError("missing scheduled attempt")
    batch_protocol(rows)
    return rows


def batch_protocol(rows: dict) -> str:
    protocols = {r.protocol for r in rows.values() if r.fold is not None}
    if not protocols:
        protocols = {r.protocol for r in rows.values()}
    if len(protocols) != 1:
        raise ValueError("mixed cloud protocols in one schedule")
    return protocols.pop()


def select(batch: dict[Key, Attempt], variant: str) -> dict[Case, Attempt]:
    return {key[:3]: row for key, row in batch.items() if key[3] == variant}


def _counts(rows: list[Attempt]) -> dict:
    valid = [row for row in rows if row.fold is not None]
    won = sum(row.success for row in valid)
    return dict(scheduled=len(rows), invalid=len(rows) - len(valid), valid=len(valid), successes=won,
                wilson_ci95=wilson_ci95(won, len(valid)) if valid else None,
                failures=dict(Counter(row.reason for row in valid if not row.success)),
                by_fold={str(f): dict(n=sum(r.fold == f for r in valid),
                                      successes=sum(r.fold == f and r.success for r in valid)) for f in (0, 1, 2)})


def paired_report(before: dict[Case, Attempt], after: dict[Case, Attempt]) -> dict:
    if not before or before.keys() != after.keys():
        raise ValueError("expected the same nonempty schedule on both sides")
    old_protocol, new_protocol = batch_protocol(before), batch_protocol(after)
    output = []
    for task, hand in sorted({key[:2] for key in after}):
        cases = sorted(k for k in after if k[:2] == (task, hand))
        matched = []
        excluded = []
        for k in cases:
            a, b = before[k], after[k]
            if a.fold is None or b.fold is None:
                excluded.append(dict(seed=k[2], reason="invalid_drop"))
            elif (a.fold, a.scene, a.initial, a.calibration) != (b.fold, b.scene, b.initial, b.calibration):
                excluded.append(dict(seed=k[2], reason="reset_mismatch"))
            else:
                matched.append(k)
        old = [before[k].success for k in matched]
        new = [after[k].success for k in matched]
        output.append(dict(task=task, hand=hand, baseline=_counts([before[k] for k in cases]),
                           candidate=_counts([after[k] for k in cases]), paired_n=len(matched),
                           paired=compare_paired_runs(old, new), excluded=excluded))
    return dict(track="ORACLE_CLOUD", split="train", partition="development", formal_evaluation=False,
                protocol_sha256=new_protocol, baseline_protocol_sha256=old_protocol,
                sampler_sha256=SAMPLER, settings=output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    batch = read_batch(args.revision, args.schedule, args.metrics)
    report = paired_report(select(batch, "incumbent"), select(batch, "candidate"))
    report.update(revision=args.revision, schedule_sha256=hashlib.sha256(args.schedule.read_bytes()).hexdigest(),
                  metrics_sha256=sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in args.metrics))
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

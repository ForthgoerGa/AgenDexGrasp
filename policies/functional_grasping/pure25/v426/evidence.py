"""Offline replay-file grader. The contact and functional-zone channels are required."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .quality import DOF, FLEX, evaluate
from .criteria import passed


def engagement(verdict, loads):
    """Stricter breakdown of secondary contacts, independent of the base score."""
    if not verdict["ok"]:
        return dict(visible=[], first_contact=[])
    off = verdict["off"]
    force = np.asarray(loads)[:, :, 0]
    visible = [k for k in verdict["recruited"] if verdict["measured_rad"][k - 1] >= 0.09]
    fresh = [k for k in visible if force[:off, k].max() < 0.35]
    return dict(visible=visible, first_contact=fresh)


def after_separation(hand, verdict, loads, q, reference):
    """Check the actual order again using a single frame exactly at separation.

    This diagnostic is intentionally stricter than the smoothed transition
    used in evaluate(). Compare the hold to the encoder angle at separation,
    the last command before separation, and the first three airborne loads.
    """
    if not verdict["ok"]:
        return dict(assist=[], new=[], fresh=[])
    n = verdict["off"]
    first = np.asarray(loads)[:, :, 0]
    q = np.asarray(q)
    ref = np.asarray(reference)
    j = 7 + np.asarray(FLEX[hand])
    motion = (np.median(q[-121:, j], axis=0) - q[n, j]).sum(1)
    step = (np.median(ref[-121:, j], axis=0) - ref[n - 1, j]).sum(1)
    force = np.median(first[-121:, 1:], axis=0) - np.median(first[n : n + 3, 1:], axis=0)
    assist = [k for k in verdict["assist"] if step[k - 1] >= 0.02 and force[k - 1] >= 0.5]
    new = [
        k
        for k in assist
        if k in verdict["recruited"] and motion[k - 1] >= 0.09 and verdict["measured_rad"][k - 1] >= 0.09
    ]
    fresh = [k for k in new if first[:n, k].max() < 0.35]
    return dict(
        assist=assist,
        new=new,
        fresh=fresh,
        measured_rad=motion.round(4).tolist(),
        commanded_rad=step.round(4).tolist(),
        gain_N=force.round(3).tolist(),
    )


def retained(verdict, extra_loads):
    """Check continuing support by the same digit over two later 1 s windows.

    Each window contains 120 new samples. The endpoints that are shared
    with the preceding hold are omitted. This diagnostic is supplemental.
    """
    values = np.asarray(extra_loads)
    if values.shape != (240, 5, 8) or not np.isfinite(values).all() or (values[:, :, 0] < 0.0).any():
        raise ValueError("Missing or invalid sustained-load evidence")
    f = values[:, :, 0].reshape(2, 120, 5)
    share = f[:, :, 1:] / np.maximum(f[:, :, 1:].sum(2, keepdims=True), 1.0e-8)
    digits = (f[:, :, 1:] >= 0.40) & (share >= 0.07)
    carrying = (digits.sum(2) >= 2) & (f[:, :, 0] >= 0.40)
    duty = (digits & carrying[:, :, None]).mean(1)
    maintain = [k for k in verdict.get("assist", []) if verdict["ok"] and (duty[:, k - 1] >= 0.9).all()]
    return dict(
        assist=maintain,
        recruited=[k for k in maintain if k in verdict["recruited"]],
        duty=duty.round(4).tolist(),
    )


def _hold(values, clear, xyz, rot):
    """Regrade the 121 samples of one window, including its initial frame."""
    if not np.isin(values[:, 1], [0, 1]).all() or (values[:, 2:] < 0.0).any():
        raise ValueError("Invalid contact measurements")
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1.0e-5) or not np.allclose(
        np.linalg.det(rot), 1.0, atol=1.0e-5
    ):
        raise ValueError("Invalid rotation matrices")
    drift = float(np.linalg.norm(xyz - xyz[0], axis=1).max())
    turn = float(Rotation.from_matrix(rot @ rot[0].T).magnitude().max())
    checks = dict(
        whole=bool(clear.min() >= 0.10),
        hold=bool(values[:, 0].min() >= 0.10),
        intent=bool((values[:, 1] == 1.0).all()),
        stable=drift < 0.015 and turn < 0.22,
    )
    tip = float((values[:, 4] + values[:, 8]).sum() / max(1.0e-9, (values[:, 2] + values[:, 6]).sum()))
    return dict(
        ok=all(checks.values()),
        checks=checks,
        tip_dominated=tip >= 0.95,
        min_rise_mm=round(1000.0 * float(clear[:, 1].min()), 3),
        bottom_mm=round(1000.0 * float(clear[:, 0].min()), 3),
        drift_mm=round(1000.0 * drift, 3),
        turn_deg=round(float(np.degrees(turn)), 3),
    )


def _later_windows(series, xyz, rot):
    count = 2
    for key, shape in (
        ("metrics", (count, 121, 9)),
        ("clearance", (count, 121, 2)),
        ("xyz", (count, 121, 3)),
        ("rot", (count, 121, 3, 3)),
    ):
        a = series.get(key)
        if a is None or a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError("Incomplete extra hold or disturbance data")
    checks = []
    for i in range(count):
        points, rotation = series["xyz"][i], series["rot"][i]
        if not (np.array_equal(points[0], xyz) and np.array_equal(rotation[0], rot)):
            raise ValueError("Discontinuous test window")
        checks.append(_hold(series["metrics"][i], series["clearance"][i], points, rotation))
        xyz, rot = points[-1], rotation[-1]
    return dict(extra=checks[0], pulse=checks[1], stress=all(r["ok"] for r in checks))


def grade_capture(hand, path):
    """Recalculate both verdicts from a trusted 'run_case.sh --record' capture.

    The v424 evaluator computed the per-frame functional-zone indicator
    and all-vertex clearance, including the original pose on retries. We
    cannot recover those channels from a pose sequence or camera XYZ alone.
    """
    fields = ("loads", "table", "bottom", "q", "reference", "metrics", "clearance", "xyz", "rot")
    with np.load(path, allow_pickle=False) as record:
        missing = set(fields).difference(record.files)
        if missing:
            raise ValueError(f"Missing contact or hold evidence {sorted(missing)}")
        data = {key: record[key] for key in fields}
        later = {k[6:]: record[k] for k in record.files if k.startswith("later_")}
        follow = record["extra_loads"] if "extra_loads" in record else None
        if "retry_start" in record:
            # Batch archives also retain the initial pickup and withdrawal.
            marker = record["retry_start"]
            if marker.ndim or marker.dtype.kind not in "ui" or int(marker) not in (0, 1123):
                raise ValueError("Invalid withdrawal marker")
            data["reference"] = data["reference"][int(marker) :]
    n = len(data["bottom"])
    if (
        hand not in DOF
        or n < 481
        or data["metrics"].shape != (121, 9)
        or data["clearance"].shape != (121, 2)
        or data["xyz"].shape != (n, 3)
        or data["rot"].shape != (n, 3, 3)
    ):
        raise ValueError("Invalid hold record")
    if not all(value.dtype.kind in "fiu" and np.isfinite(value).all() for value in data.values()):
        raise ValueError("Non-numeric or nonfinite samples")
    values = data["metrics"]
    clear = data["clearance"]
    original = _hold(values, clear, data["xyz"][-121:], data["rot"][-121:])
    strict = evaluate(
        hand, data["loads"], data["table"], data["bottom"], data["q"], data["reference"], original
    )
    result = dict(
        hand=hand,
        samples=n,
        ok=strict["ok"],
        legacy=original,
        wrap=strict,
        engagement=engagement(strict, data["loads"]),
        after=after_separation(hand, strict, data["loads"], data["q"], data["reference"]),
    )
    if later:
        if follow is None or not follow.size or not original["ok"]:
            raise ValueError("Unmatched follow-up evidence")
        result.update(_later_windows(later, data["xyz"][-1], data["rot"][-1]))
    if follow is not None and follow.size:
        result["retained"] = retained(strict, follow)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hand", choices=sorted(DOF))
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--require-new-finger",
        action="store_true",
        help="require a visibly closing, previously unloaded supporting finger",
    )
    parser.add_argument(
        "--require-first-contact",
        action="store_true",
        help="also require no earlier in-zone load >=0.35 N on that finger",
    )
    parser.add_argument(
        "--require-stress",
        action="store_true",
        help="require both later holds with the same assisting finger",
    )
    args = parser.parse_args()
    verdict = grade_capture(args.hand, args.capture)
    verdict["strict"] = verdict["ok"]
    verdict["ok"] = passed(
        verdict["wrap"],
        verdict["engagement"],
        require_new_finger=args.require_new_finger,
        require_first_contact=args.require_first_contact,
    )
    if args.require_stress:
        if "stress" not in verdict:
            parser.error("the selected capture has no complete stress test")
        digits = (
            verdict["engagement"]["first_contact"]
            if args.require_first_contact
            else verdict["engagement"]["visible"]
            if args.require_new_finger
            else verdict["wrap"].get("assist", [])
        )
        verdict["ok"] = bool(
            verdict["ok"] and verdict["stress"] and set(digits).intersection(verdict["retained"]["assist"])
        )
    print(json.dumps(verdict, allow_nan=False, indent=2))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

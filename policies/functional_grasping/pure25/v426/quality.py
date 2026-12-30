"""Sequence test for a tabletop pickup. Inputs are measured at 120 Hz.

The four fingers after the thumb are index, middle, ring and little, in that
order, for all three hands. No simulator state is exposed to the controller.
"""

import numpy as np

FLEX = {
    "XHand": ((4, 5), (6, 7), (8, 9), (10, 11)),
    "Wuji": ((4, 6, 7), (8, 10, 11), (12, 14, 15), (16, 18, 19)),
    "Shadow": ((1, 2, 3), (5, 6, 7), (9, 10, 11), (14, 15, 16)),
}
DOF = {"XHand": 19, "Wuji": 27, "Shadow": 29}


def _run(mask, count):
    return bool(len(mask) >= count and np.convolve(mask, np.ones(count), "valid").max() == count)


def evaluate(hand, loads, table, bottom, q, reference, original):
    """Return a strict verdict and diagnostics alongside the unmodified v424 grade.

    One row per observation, one command per preceding 1/120 s interval.
    The last 121 observations must be the original uninterrupted hold. For a
    retry, pass only the observations after withdrawal and its own commands.
    """
    loads, table, bottom, q, reference = map(np.asarray, (loads, table, bottom, q, reference))
    n = len(bottom)
    if (
        n < 481
        or bottom.shape != (n,)
        or table.shape != (n,)
        or loads.shape != (n, 5, 8)
        or q.shape != (n, DOF[hand])
        or reference.shape != (n - 1, DOF[hand])
    ):
        raise ValueError("Incomplete pickup record")
    if not all(np.isfinite(a).all() for a in (loads, table, bottom, q, reference)):
        raise ValueError("Nonfinite pickup record")
    force = loads[:, :, 0]
    if np.any(force < 0) or np.any(table < 0):
        raise ValueError("Negative contact load")
    checks = {
        "v424": bool(original["ok"]),
        "table_hook": False,
        "lift_support": False,
        "opposition": False,
        "distributed": False,
        "tighten": False,
        "not_tip_only": not bool(original["tip_dominated"]),
    }
    info = dict(ok=False, checks=checks)
    # A force-bearing rest state, followed by continuous clearance. A throw
    # cannot substitute for carrying the tool through separation.
    hold = n - 121
    air = (bottom >= 0.003) & (table < 0.05)
    off = np.flatnonzero(~air)
    if len(off) == 0 or not _run((table[:120] >= 0.1) & (bottom[:120] < 0.003), 6):
        return info
    t = int(off[-1] + 1)
    if t < 24 or t + 8 >= hold or bottom[t - 1] > 0.008:
        return info
    joints = 7 + np.asarray(FLEX[hand])
    bend = q[:, joints]
    vectors = loads[:, :, 1:4]
    length = np.linalg.norm(vectors, axis=-1)
    normal = vectors / np.maximum(length[:, :, None], 1e-8)
    cos = np.sum(normal[:, :1] * normal[:, 1:], axis=-1)
    opposed = (cos < -0.20) & (force[:, :1] >= 0.35) & (force[:, 1:] >= 0.35)
    # The hooking finger must be curled under load or bear on an upward
    # facing contact. A straight two-sided clamp is insufficient.
    curled = (bend.sum(axis=-1) >= 1.0) & (bend[:, :, 1:].sum(axis=-1) >= 0.22)
    under = loads[:, 1:, 7] >= 0.35
    hook = opposed & (curled | under)
    window = slice(t - 22, t + 3)
    at_table = bottom[window] <= 0.006
    hooks = hook[window] & at_table[:, None]
    viable = np.array([_run(x, 4) for x in hooks.T])
    checks["table_hook"] = bool(viable.any())
    checks["lift_support"] = bool(opposed[t:hold].any(axis=1).mean() >= 0.90)
    before = np.median(force[t - 6 : t + 2, 1:], axis=0)
    primary = int(np.argmax(np.where(viable, before, -1.0))) if viable.any() else int(np.argmax(before))
    tail = force[hold:, 1:]
    share = tail / np.maximum(tail.sum(axis=1, keepdims=True), 1e-8)
    bearing = (tail >= 0.4) & (share >= 0.07)
    duty = bearing.mean(axis=0)
    persistent = duty >= 0.90
    checks["opposition"] = bool(opposed[hold:].any(axis=1).mean() >= 0.95)
    checks["distributed"] = bool(
        persistent.sum() >= 2 and ((bearing.sum(axis=1) >= 2) & (force[hold:, 0] >= 0.4)).mean() >= 0.90
    )
    # An additional finger must close or actively preload after liftoff.
    # A blocked finger can gain pressure without appreciable joint motion.
    # Require sustained measured force gain, even if the command increases.
    old = np.median(reference[t - 5 : t, joints], axis=0)
    new = np.median(reference[hold - 1 :, joints], axis=0)
    close = (new - old).sum(axis=1)
    motion = (np.median(bend[hold:], axis=0) - np.median(bend[t - 5 : t], axis=0)).sum(axis=1)
    gain = np.median(tail, axis=0) - before
    increased = (tail > before + np.maximum(0.25, 0.05 * before)).mean(axis=0) >= 0.80
    assists = (
        persistent
        & (np.arange(4) != primary)
        & (close >= 0.02)
        & (gain >= np.maximum(0.5, 0.10 * before))
        & increased
    )
    checks["tighten"] = bool(assists.any())
    info.update(
        ok=all(checks.values()),
        off=t,
        primary=primary + 1,
        assist=(1 + np.flatnonzero(assists)).tolist(),
        recruited=(1 + np.flatnonzero(assists & (before < 0.35))).tolist(),
        fingers=int(persistent.sum()),
        opposed=round(float(opposed[hold:].any(axis=1).mean()), 4),
        early_N=before.round(3).tolist(),
        hold_N=np.median(force[hold:], axis=0).round(3).tolist(),
        duty=duty.round(3).tolist(),
        flex_rad=close.round(4).tolist(),
        measured_rad=motion.round(4).tolist(),
        gain_N=gain.round(3).tolist(),
        supporting=round(float(under[t:hold].any(axis=1).mean()), 4),
        second_share=round(float(np.median(np.sort(share, axis=1)[:, -2])), 4),
    )
    return info

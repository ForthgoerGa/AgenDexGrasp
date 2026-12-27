"""Limit pre-contact motion and track escaping objects using observed cloud displacement."""

import numpy as np

from .policy import smooth


def respond(c, t, points):
    cfg = c.feedback
    if t < 155 or t > 246 or t % 3:
        return
    xy = points[:, :2].mean(0, dtype=float) - c.ref[:2]
    amp = np.linalg.norm(xy)
    if (
        not getattr(c, "triggered", False)
        and t <= 198
        and amp >= cfg["trigger_mm"] * 0.001
    ):
        c.triggered = True
        c.trigger_tick = t
        # INVARIANT: Slow the remaining approach, preserving the endpoint and the lift schedule.
        if t < 187 and cfg["brake"]:
            times = np.arange(t, 199)
            src = np.interp(times, [t, 198], [t, 189])
            arm = c.cmd[:, : c.n]
            for j in range(c.n):
                arm[t:199, j] = np.interp(src, times, arm[t:199, j])
        lead = cfg["lead"]
        if lead:
            ticks = np.arange(t, c.grip + 1)
            src = np.interp(ticks, [t, 220, c.grip], [t, 220 + lead, c.grip])
            for mat in (c.cmd[:, c.n :], c.mix):
                if mat is None:
                    continue
                for j in range(mat.shape[1]):
                    mat[ticks, j] = np.interp(src, ticks, mat[ticks, j])
    if t not in cfg["track"] or amp < cfg["track_mm"] * 0.001 or amp > 0.145:
        return
    residual = xy - c.applied[:2]
    length = np.linalg.norm(residual)
    if length < 0.004:
        return
    move = np.r_[residual * min(cfg["gain"], 0.032 / length), 0.0]
    anchor = c.cmd[[c.grip, c.high], : c.n]
    x, r, *_ = c.arm.fk(anchor)
    target = x + move
    new = c.arm.ik(anchor, target, r, 12)
    err, links = c.arm.check(new, target, r)
    if (
        err.max() > 0.0015
        or (links[:, -2:, 2] < c.floor + np.array([0.102, 0.060])).any()
    ):
        return
    delta = new - anchor
    if abs(delta).max() > 0.26:
        return
    ticks = np.arange(t, len(c.cmd))
    ramp = smooth((ticks - t) / min(13, c.grip - t))
    lift = smooth((ticks - c.grip) / (c.high - c.grip))
    curve = c.cmd[t:, : c.n] + ramp[:, None] * (
        delta[0] + lift[:, None] * (delta[1] - delta[0])
    )
    if (
        (curve < c.arm.lo).any()
        or (curve > c.arm.hi).any()
        or abs(np.diff(curve, axis=0)).max() > 0.05
    ):
        return
    c.cmd[t:, : c.n] = curve
    c.applied += move
    c.tracked = True

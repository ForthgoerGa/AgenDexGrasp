"""Direct pad opposition using the instruction's axis and an observed section."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .articulate_v8 import functional, pitch_matrix, solve
from .motion import Candidate, smooth


@lru_cache(maxsize=192)
def template(planner, width, level, variant):
    HAND, spec = planner.h, planner.spec
    cal = planner.robot["cal"]["pads"]
    q, p, t, f, nt, nf, tc, fc, cost = solve(HAND, spec, cal, width, level, variant)
    at = functional(HAND, spec, cal)
    th = cal["thumb"]
    g = cal["flex"][1]
    lo, hi = cal["limits"]

    def move(which, indices, d):
        indices = np.array(indices)
        y = q.copy()
        start = at(q, *p)[which].copy()
        for j in range(6):
            point = at(y, *p)[which]
            J = np.stack(
                [(at(y + 0.0003 * np.eye(len(q))[k], *p)[which] - point) / 0.0003 for k in indices],
                axis=1,
            )
            delta = start + np.array([d, 0, 0]) - point
            weights = np.array([1.0, 0.35, 0.62])
            A = J * weights[:, None]
            dx = A.T @ np.linalg.solve(A @ A.T + np.eye(3) * 75, delta * weights)
            y[indices] = np.clip(y[indices] + np.clip(dx, -0.28, 0.28), lo[indices], hi[indices])
        return y[indices]

    opened = q.copy()
    target = q.copy()
    opened[th] = move(0, th, -22.0)
    target[th] = move(0, th, 9.0)
    openf = move(1, g, 24.0)
    closef = move(1, g, -9.0)
    for flex in cal["flex"]:
        opened[flex] = openf
        target[flex] = closef
    return q, p, t, f, tc, fc, opened, target


def section(pc, task, j):
    a = np.asarray(task["frame"])[:, 0]
    s = pc @ a
    lo, hi = task["interval"]
    L = task["length"]
    seq = [0.55, 0.42, 0.65, 0.35, 0.51, 0.60, 0.46, 0.67]
    offset = lo + (hi - lo) * seq[(j // 2) % 8]
    side = a.copy()
    side[2] = 0.0
    if np.linalg.norm(side) < 0.25:
        return
    side /= np.linalg.norm(side)
    if j % 2:
        side = -side
    up = np.array([0.0, 0.0, 1.0])
    across = np.cross(side, up)
    value = s.min() + offset * L
    local = pc[abs(s - value) < np.clip(0.24 * L * (hi - lo), 0.009, 0.021)]
    if len(local) < 36:
        return
    xy = local @ np.stack((across, side), 1)
    lower, upper = np.quantile(xy, [0.025, 0.975], axis=0)
    width = upper[0] - lower[0]
    level = float(np.quantile(local[:, 2], 0.54))
    center = (lower[0] + upper[0]) * 0.5 * across + np.median(xy[:, 1]) * side
    return center, across, side, up, width, level, offset


class Fitted:
    def __init__(self, c, proposal):
        self.c = c
        self.proposal = proposal
        self.cmd = c.cmd

    def step(self, t, points, env, q):
        c = self.c
        x = self.cmd[t].copy()
        if t in (196, 217):
            # Measure displacement of the surface during pre-shaping.
            d = points.mean(axis=0, dtype=float) - c.center
            d[2] = 0.0
            if 0.004 < np.linalg.norm(d) < 0.030:
                goal = c.original
                pos, rot, *_ = c.arm.fk(goal)
                d = np.clip(d, -0.009, 0.009)
                adjusted = c.arm.ik(goal, pos + d, rot, 14)
                if (
                    c.arm.check(adjusted, pos + d, rot)[0].max() < 0.0015
                    and np.abs(adjusted - goal).max() < 0.16
                ):
                    c.center = c.center + d
                    c.original = adjusted.copy()
                    for lo, hi, u, v in [
                        (t + 1, 243, q[: c.n], adjusted[0]),
                        (243, 266, adjusted[0], adjusted[0]),
                        (266, c.high + 1, adjusted[0], adjusted[1]),
                        (c.high + 1, 481, adjusted[1], adjusted[1]),
                    ]:
                        w = smooth(np.arange(1, hi - lo + 1) / (hi - lo))[:, None]
                        c.cmd[lo:hi, : c.n] = u + w * (v - u)
        return x


def fit(planner, pc, task, angles, j, u):
    HAND, spec = planner.h, planner.spec
    import policy
    from arm import Arm

    cross = section(pc, task, j)
    if cross is None:
        return None
    ctr, front, side, up, width, level, off = cross
    cal = planner.robot["cal"]["pads"]
    arm = Arm(planner.robot, cal["palm"])
    width_mm = int(np.clip(np.round(1000 * width / 4) * 4, 12, 84))
    lev = int(np.clip(np.round(level * 1000 / 5) * 5, 5, 32))
    variant = (j // 2) % 3
    ref, p, t, f, tc, fc, opened, target = template(planner, width_mm, lev, variant)
    p = p.copy()
    p[0] += np.deg2rad((u[2] - 0.5) * 7.0)
    rot = np.column_stack([front, side, up]) @ pitch_matrix(*p)
    desired = ctr + front * 0.012 * (u[1] - 0.43) + up * (max(0.007, level) + 0.011 * (u[3] - 0.58))
    local = 0.001 * 0.5 * (t + f)
    local[2] -= 0.0005
    palm = desired - np.column_stack([front, side, up]) @ local
    n = len(spec["home"])
    x = palm + np.array([0.170, 0.078, 0.0, 0.195 + 0.032 * u[4]])[:, None] * up
    seed = np.tile(angles[:n], (4, 1))
    R = np.tile(rot, (4, 1, 1))
    dst = arm.ik(seed, x, R, 31)
    err, joints = arm.check(dst, x, R)
    if err.max() > 0.0022:
        dst = arm.ik(np.tile(dst[2], (4, 1)), x, R, 24)
        err, joints = arm.check(dst, x, R)
    if err.max() > 0.0022 or not np.isfinite(dst).all():
        return None
    if abs(dst[0] - angles[:n]).max() > 2.85 or abs(dst[3] - dst[2]).max() > 1.5:
        return None
    if np.max(np.abs(np.diff(dst, axis=0))) > 1.55:
        return None
    qpath = np.vstack(
        [
            angles[:n],
            *[
                policy.interpolate(a, b, k)
                for a, b, k in zip(
                    [angles[:n], *dst[:3], dst[2], dst[3]],
                    [*dst[:3], dst[2], dst[3], dst[3]],
                    [105, 40, 44, 76, 90, 125],
                )
            ],
        ]
    )
    v = arm.fk(qpath[::5])[3]
    if v[:, -2, 2].min() < 0.102 or v[:, -1, 2].min() < 0.06:
        return None
    start = opened.copy()
    finish = target.copy()
    ix = cal["thumb"]
    if HAND == "Wuji":
        start[ix[-1]] = min(start[ix[-1]], -0.36)
    goal = ref + (finish - ref) * (0.62 + u[5] * 1.06)
    goal[ix] = ref[ix] + (finish[ix] - ref[ix]) * (0.60 + u[6])
    free = []
    for k, chain in enumerate(cal["flex"]):
        if (task["mode"] == "pinch" and k >= 2) or (k == 3 and u[7] > 0.6):
            start[chain] = cal["poses"][True][0][chain] * 0.8
            goal[chain] = start[chain]
            free.extend(chain)
    ticks = np.arange(481)
    a = smooth((ticks - 191) / 55)
    b = smooth((ticks - 196 + (u[0] - 0.5) * 16) / 55)
    init = angles[n:] + smooth(ticks / 104)[:, None] * (start - angles[n:])
    hand = init + a[:, None] * (goal - start)
    hand[:, ix] = init[:, ix] + b[:, None] * (goal - start)[ix]
    hand = np.clip(hand, *cal["limits"])
    c = SimpleNamespace(
        arm=arm,
        n=n,
        cmd=np.column_stack([qpath, hand]),
        grip=265,
        high=355,
        start=191,
        end=246,
        floor=0.0,
        hand=cal,
        center=pc.mean(0, dtype=float),
        original=dst[[2, 3]].copy(),
        free=free,
    )
    return Fitted(c, Candidate(j % 16, j % 8, offset=float(off)))

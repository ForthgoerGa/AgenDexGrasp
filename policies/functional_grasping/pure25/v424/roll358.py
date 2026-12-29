"""Produce a wrist trajectory from a constrained opposing-patch solve."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .direct_v6 import Fitted
from .motion import Candidate, smooth
from .seat354 import patches, solve
from .tripod import section


def travel(pad, R, q, goal, limits):
    idx = np.asarray(pad.joints)
    x = q.copy()
    ref = pad.pose(q, R)[0]
    weights = np.array([1.0, 0.10, 0.36])
    basis = np.eye(len(q))
    for _ in range(8):
        p = pad.pose(x, R)[0]
        J = np.stack([(pad.pose(x + 0.0002 * basis[k], R)[0] - p) / 0.0002 for k in idx], axis=1)
        diff = goal + ref - p
        A = J * weights[:, None]
        d = A.T @ np.linalg.solve(A @ A.T + np.eye(3) * 92.0, diff * weights)
        x[idx] = np.clip(x[idx] + np.clip(d, -0.18, 0.18), limits[0][idx], limits[1][idx])
    return x[idx]


@lru_cache(maxsize=360)
def posture(planner, h, width, level, k, v):
    spec = planner.spec
    cal = planner.robot["cal"]["pads"]
    th, fi = patches(h, spec, cal, k)
    rec = solve(h, spec, cal, width, level, k, v)
    if min(rec["normal"]) < 0.59 or abs(rec["separation"][0] - width) > 5.0 or rec["clear"] < -8.0:
        return
    R = rec["rot"]
    q = rec["q"]
    pre = q.copy()
    closed = q.copy()
    for pad, s in ((th, 1.0), (fi, -1.0)):
        pre[pad.joints] = travel(pad, R, q, np.array([-s * 17.0, 0.0, 1.5]), cal["limits"])
        closed[pad.joints] = travel(pad, R, q, np.array([s * 9.0, 0.0, 1.7]), cal["limits"])
    return rec, pre, closed


def proposals(pc, task):
    samples = qmc.Halton(12, seed=34752, scramble=True).random(128)
    options = []
    for f in (0.5, 0.42, 0.62, 0.31, 0.69, 0.24, 0.76):
        patch = section(pc, task, f)
        if patch is None:
            continue
        center, frame, shape, offset = patch
        w, d, z, area, tilt = shape
        if not (0.006 < w < 0.084 and 0.005 < d < 0.085):
            continue
        # Prefer sufficient material above the table for opposing the pads.
        cost = (
            0.022 * abs(f - 0.5)
            + 0.18 * np.linalg.norm(center - pc.mean(0))
            + 0.6 * max(0.017 - z, 0.0)
            + 0.2 * abs(d - w)
            + 0.014 * abs(tilt)
        )
        options.append((float(cost), f))
    if not options:
        return
    seq = [z[1] for z in sorted(options)]
    for i, u in enumerate(samples):
        j = i // 2
        slot = [3, 0, 2, 1, 3, 0, 3, 0][j % 8]
        yield dict(
            j=i,
            frac=seq[(j // 3) % len(seq)],
            side=1 if i % 2 == 0 else -1,
            slot=slot,
            variant=[0, 1, 0, 1, 4, 2, 3, 0][j % 8],
            u=u.tolist(),
        )


def build(planner, pc, task, angles, recipe):
    HAND, spec = planner.h, planner.spec
    import policy
    from arm import Arm

    k = recipe["slot"]
    j = recipe["j"]
    u = np.array(recipe["u"])
    patch = section(pc, task, recipe["frac"])
    if patch is None:
        return
    center, basis, shape, off = patch
    basis = basis * np.array([recipe["side"], recipe["side"], 1.0])
    width = int(np.clip(np.round(shape[0] * 250.0) * 4, 8, 84))
    level = int(np.clip(np.round(shape[2] * 250.0) * 4, 8, 40))
    sol = posture(planner, HAND, width, level, k, recipe["variant"])
    if sol is None:
        return
    pose, pre, close = sol
    cal = planner.robot["cal"]["pads"]
    arm = Arm(planner.robot, cal["palm"])
    R = basis @ Rotation.from_rotvec((u[:3] - 0.5) * np.array([0.06, 0.07, 0.08])).as_matrix()
    aim = center + R @ np.array([0.005 * (u[3] - 0.5), 0.004 * (u[4] - 0.5), 0.004 * (u[5] - 0.5)])
    # A modest clearance increase accounts for the final link thickness.
    aim[2] = max(aim[2], (pose["level"] - pose["clear"]) * 0.001 - 0.002 + 0.0025 * u[5])
    palm = aim - R @ pose["center"] * 0.001
    rot = R @ pose["rot"]
    n = len(spec["home"])
    x = palm + np.array([0.165, 0.068, 0.0, 0.170 + 0.046 * u[6]])[:, None] * np.array([0.0, 0.0, 1.0])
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
    thumb = cal["thumb"]
    active = cal["flex"][k]
    neutral = pose["q"]
    goal = neutral + (close - neutral) * (0.63 + u[7] * 1.02)
    goal[thumb] = neutral[thumb] + (close[thumb] - neutral[thumb]) * (0.42 + 1.0 * u[10])
    start = neutral + (pre - neutral) * (0.8 + 0.5 * u[8])
    ticks = np.arange(481)
    alpha = smooth((ticks - 191) / 54.0)
    beta = smooth((ticks - 191.0 + (u[9] - 0.5) * 13.0) / 54.0)
    free = []
    for d, g in enumerate(cal["flex"]):
        if d == k:
            continue
        # Open the unused fingers to clear the handle before the primary pair
        # has lifted. For a wrap, allow a neighbouring finger to share load.
        if pose["angles"][0] < 0:
            start[g] = [1.83, 1.80] if d < max(2, k) else [1.50, 1.65]
        elif d > k and k >= 1:
            start[g] = [1.86, 1.87]
        else:
            start[g] = [0.0, 0.0]
        goal[g] = start[g]
        free.extend(g)
    path = angles[n:] + smooth(ticks / 103.0)[:, None] * (start - angles[n:])
    path += alpha[:, None] * (goal - start)
    path[:, thumb] += (beta - alpha)[:, None] * (goal - start)[thumb]
    if task["mode"] == "wrap" and u[11] > 0.68:
        group = cal["flex"][k - 1 if k else 1]
        path[:, group] += smooth((ticks - 255.0 - 25.0 * u[10]) / 47.0)[:, None] * (
            goal[active] - goal[group]
        )
    cmd = np.column_stack([qpath, np.clip(path, *cal["limits"])])
    c = SimpleNamespace(
        arm=arm,
        n=n,
        cmd=cmd,
        grip=265,
        high=355,
        start=191,
        end=245,
        floor=0.0,
        hand=cal,
        center=pc.mean(0, dtype=float),
        original=dst[[2, 3]].copy(),
        free=free,
    )
    return Fitted(c, Candidate(j % 16, j % 8, offset=float(off)))

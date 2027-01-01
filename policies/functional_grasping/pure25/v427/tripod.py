"""Solve a tilted contact tripod and reserve the second long finger until lift.

Only the observed segment and calibrated collision links enter the fit. Geometry
is expressed in millimetres inside the small nonlinear least-squares problem.
"""

from functools import lru_cache
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from v424.tripod import section
from v424.seat365 import patches, solve
from v424.roll365 import travel
from v424.direct_v6 import Fitted
from v424.motion import Candidate, smooth
from v426.search import PROFILES
from v426.staged import Staged
from .clearance import compensate


def sections(pc, task, flat=False):
    options = []
    for u in (0.54, 0.41, 0.66, 0.30, 0.76, 0.48, 0.59):
        rec = section(pc, task, u)
        if not rec:
            continue
        center, basis, shape, off = rec
        w, d, z, reach, tilt = shape * 1000
        if min(d, w) < 6 or w > 74 or d > 80 or z < 7 or reach < 33:
            continue
        # A primary tip needs space below the centerline and contact material
        # near the thumb, without placing the parked digit at the tool head.
        cost = abs(u - 0.51) * 14 + 0.18 * np.linalg.norm(center - pc.mean(0)) * 1e3
        cost += (0.21 if flat else 0.33) * abs(w - d) + 0.012 * abs(tilt) + 1.4 * max(0, 19 - z)
        options.append((cost, off, rec))
    return [x[-1] for x in sorted(options)]


def tangent(patch, q, rotation, normal, flat):
    p, n, cap, verts = patch.pose(q, rotation)
    # Smooth support at the requested face, biased toward the pad instead
    # of an arbitrary point on a flat side of the phalanx.
    bias = 0.93 * p + 0.07 * cap if flat else 0.72 * p + 0.28 * cap
    weight = (verts @ normal) * 1.85 - np.sum((verts - bias) ** 2, axis=1) / 170.0
    a = np.exp(weight - weight.max())
    support = (a @ verts) / a.sum()
    return support, n, verts, (verts - support) @ normal


@lru_cache(maxsize=240)
def posture(planner, diameter, level, k, style, flat=False):
    h, spec, cal = planner.h, planner.spec, planner.robot["cal"]["pads"]
    gap = {"XHand": 12.5, "Wuji": 10.5, "Shadow": 11.8}[h]
    thumb, one = patches(h, spec, cal, k)
    other = patches(h, spec, cal, k + 1)[1]
    lead = style % 2
    pads = [thumb, one, other]
    v = [0, 1, 2, 3, 4][style % 5]
    parent = solve(h, spec, cal, diameter, level, k, v)
    ids = np.asarray(thumb.joints + one.joints + other.joints)
    low, high = cal["limits"]
    lo = np.r_[low[ids] + 0.006, [-0.57, -0.68, -0.53]]
    hi = np.r_[high[ids] - 0.006, [0.57, 0.82, 0.53]]
    seed = np.clip(np.r_[parent["q"][ids], 0.0, 0.24, 0.0], lo, hi)
    # Align the primary pad with a point below the equator. The opposite
    # thumb is higher and points slightly downward. The second finger lands
    # nearer the equator so it can still close after leaving the table.
    rise = ((0.47, 0.54, 0.61, 0.40, 0.35) if flat else (0.49, 0.44, 0.58, 0.53, 0.63))[style % 5]
    descent = 0.13 if flat else 0.32
    normals = np.array(
        [
            [np.sqrt(1 - descent**2), 0.0, -descent],
            [-np.sqrt(1 - 0.15**2), 0.0, 0.15],
            [-np.sqrt(1 - 0.15**2), 0.0, 0.15],
        ]
    )
    normals[lead + 1] = [-np.sqrt(1 - rise * rise), 0.0, rise]
    goal = -0.5 * diameter * normals
    goal[1:, 1] = [gap, -gap]

    def decode(vec):
        q = parent["q"].copy()
        q[ids] = vec[:-3]
        R = Rotation.from_rotvec(vec[-3:]).as_matrix() @ parent["rot"]
        contact = [tangent(p, q, R, n, flat) for p, n in zip(pads, normals)]
        point, n, verts, push = map(list, zip(*contact))
        pos = goal - np.asarray(point)
        center = -np.average(pos, axis=0, weights=[2.0, 1.0, 1.0])
        return q, R, center, pos, np.asarray(n), verts, push

    # A flatter thumb can move pressure off the distal edge while the
    # opposing digit approaches below the observed equator.
    along = 1 if h == "XHand" else 2
    dist = thumb.shell[:, along] >= {"XHand": 41.0, "Wuji": 25.5, "Shadow": 27.5}[h]
    pad_bias = -0.1 + 0.03 * (style % 4)

    def error(vec):
        q, R, center, delta, n, verts, push = decode(vec)
        edge_terms = []
        if flat:
            thumb_link = R @ thumb.link(q)[:3, :3]
            pad = thumb.pose(q, R)[0]
            edge = verts[0][dist, 0].max() - pad[0]
            edge_terms = [27.5 * (thumb_link[0, along] - pad_bias), 3.8 * max(0.0, edge + 0.45)]
        overlap = np.maximum(0, np.asarray([np.max(p) for p in push]) - 1.4)
        minz = np.array([p[:, 2].min() for p in verts]) - center[2] + level
        return np.r_[
            ((delta + center) * ([1.95, 0.78, 1.34] if flat else [1.95, 0.54, 1.25])).ravel(),
            ((n - normals) * [9.0, 5.0, 11.5]).ravel(),
            2.1 * np.maximum(0.7 - minz, 0),
            1.8 * overlap,
            *edge_terms,
            0.9 * max(0.0, center[2] - level + 81),
            2.8 * (vec - seed),
        ]

    fit = least_squares(error, seed, bounds=(lo, hi), max_nfev=32, ftol=8.0e-5)
    q, R, center, delta, n, verts, _ = decode(fit.x)
    mismatch = np.max(np.abs(delta[:, 0] + center[0]))
    floor = min(p[:, 2].min() for p in verts) - center[2] + level
    if floor < -7 or mismatch > 5 or np.min(np.sum(n * normals, axis=1)) < 0.54:
        return None
    pre, close = q.copy(), q.copy()
    for j, p in enumerate(pads):
        s = 1 if not j else -1
        pre[p.joints] = travel(p, R, q, np.array([-s * 18.0, 0.0, 1.5]), cal["limits"])
        close[p.joints] = travel(p, R, q, np.array([s * 8.0, 0.0, 0.5 if j else -1.5]), cal["limits"])
    return dict(
        q=q,
        rot=R,
        center=center,
        pre=pre,
        close=close,
        lead=lead,
        clear=floor,
        level=level,
        loss=float(fit.cost),
    )


def wrist(planner, center, frame, solution, q, dz, dx, flat):
    from arm import Arm
    import policy

    arm = Arm(planner.robot, planner.robot["cal"]["pads"]["palm"])
    target = center + frame @ np.array([0.001 * dx, 0.0, 0.001 * dz])
    target[2] = max(target[2], 0.001 * (solution["level"] - solution["clear"] - 0.55))
    R = frame @ solution["rot"]
    pos = target - 0.001 * frame @ solution["center"]
    stations = pos + np.array([0.162, 0.064 if flat else 0.063, 0.0, 0.226 if flat else 0.201])[:, None] * [
        0.0,
        0.0,
        1.0,
    ]
    seed = np.tile(q[:7], (4, 1))
    orient = np.tile(R, (4, 1, 1))
    dst = arm.ik(seed, stations, orient, 27)
    if arm.check(dst, stations, orient)[0].max() > 0.002:
        dst = arm.ik(np.tile(dst[2], (4, 1)), stations, orient, 24)
    if not np.isfinite(dst).all() or arm.check(dst, stations, orient)[0].max() > 0.002:
        return
    if abs(dst[0] - q[:7]).max() > 2.85 or np.max(abs(np.diff(dst, axis=0))) > 1.5:
        return
    path = np.vstack(
        [
            q[:7],
            *[
                policy.interpolate(a, b, n)
                for a, b, n in zip(
                    [q[:7], *dst[:3], dst[2], dst[3]],
                    [*dst[:3], dst[2], dst[3], dst[3]],
                    [105, 40, 44, 76, 90, 125],
                )
            ],
        ]
    )
    sweep = arm.fk(path[::4])[3]
    if sweep[:, -2, 2].min() < 0.102 or sweep[:, -1, 2].min() < 0.06:
        return
    return arm, dst, path


def make(planner, pc, task, q, patch, k, style, side, mode=0, flat=False):
    center, frame, shape, offset = patch
    width = int(np.clip(np.rint(shape[0] * 250.0) * 4, 8, 72))
    level = int(np.clip(np.rint(shape[2] * 250.0) * 4, 8, 44))
    rec = posture(planner, width, level, k, style, flat)
    if rec is None:
        return
    frame = frame * np.array([side, side, 1.0])
    target = wrist(planner, center, frame, rec, q, (-0.7, -2.2, 1.0)[mode], (0.0, -1.25, 1.25)[mode], flat)
    if target is None:
        return
    arm, dst, path = target
    cal = planner.robot["cal"]["pads"]
    lead = k + rec["lead"]
    helper = k + 1 - rec["lead"]
    neutral = rec["q"]
    start = rec["pre"].copy()
    goal = neutral + (rec["close"] - neutral) * ((1.16, 1.34, 1.03) if flat else (0.99, 1.24, 0.82))[mode]
    thumb = cal["thumb"]
    goal[thumb] = (
        neutral[thumb]
        + (rec["close"] - neutral)[thumb] * ((1.34, 1.53, 1.19) if flat else (1.18, 1.32, 0.97))[mode]
    )
    free = []
    for j, g in enumerate(cal["flex"]):
        if j in (lead, helper):
            continue
        start[g] = cal["poses"][True][0][g] * 0.66
        if planner.h == "XHand":
            # Keep nonparticipants clear during the initial descent.
            start[g] = [0.00, 0.00] if style != (4 if flat else 1) else [1.75, 1.66]
        goal[g] = start[g]
        free.extend(g)
    ticks = np.arange(481)
    from_open = smooth((ticks - 191.0) / 54.0)
    hand_path = q[7:] + smooth(ticks / 103.0)[:, None] * (start - q[7:])
    hand_path += from_open[:, None] * (goal - start)
    hand_path[:, thumb] += (smooth((ticks - 188.0) / 52.0) - from_open)[:, None] * (goal - start)[thumb]
    ref = np.column_stack([path, np.clip(hand_path, *cal["limits"])])
    c = SimpleNamespace(
        arm=arm,
        n=7,
        cmd=ref,
        grip=265,
        high=355,
        start=191,
        end=245,
        hand=cal,
        original=dst[[2, 3]].copy(),
        floor=0.0,
        center=pc.mean(0, dtype=float),
        free=free,
    )
    base = Fitted(c, Candidate(style, k, offset=float(offset)))
    cfg = replace(
        PROFILES["ring"],
        delay_at=202,
        delay=(0.255, 0.19, 0.155)[mode],
        finger=helper,
        block_ticks=27,
        close_ticks=24,
        hook=0.0,
        threshold=0.005,
        stabilize=0.35,
        latch=0.035,
    )
    if flat:
        cfg = replace(
            cfg,
            delay=(0.29, 0.22, 0.20)[mode],
            redistribute=0.039,
            companion=0.16,
            squeeze=0.41,
            couple=0.48,
            target=0.057,
            track=0.33,
        )
    body = Staged(base, planner.h, pc, task, cfg)
    if flat:
        corrected = compensate(body, planner.spec, raise_mm=1.9, late=0.84, settle=0.16)
    else:
        corrected = compensate(body, planner.spec, raise_mm=2.6, late=0.91, settle=0.45)
    return corrected if corrected is not None else body


def candidates(planner, pc, task, q, limit=10, flat=False):
    options = sections(pc, task, flat)
    if not options:
        return
    n = 0
    for j, (i, slot, style, mode) in enumerate(
        [
            (0, 0, 0, 0),
            (0, 0, 1, 0),
            (1, 0, 2, 0),
            (0, 1, 0, 0),
            (0, 0, 3, 1),
            (1, 0, 1, 1),
            (2, 0, 0, 1),
            (0, 0, 2, 1),
            (0, 1, 1, 1),
            (1, 0, 4, 2),
            (0, 0, 0, 2),
            (1, 0, 3, 1),
        ]
    ):
        if slot and task["mode"] == "pinch":
            continue
        for side in [1, -1]:
            ctrl = make(planner, pc, task, q, options[i % len(options)], slot, style, side, mode, flat)
            if ctrl is None:
                continue
            name = "pad" if flat else "tripod"
            yield f"{name}{j}{'a' if side > 0 else 'b'}", ctrl
            n += 1
            if n >= limit:
                return

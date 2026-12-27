"""Search for opposed lateral motion between extended, neighboring fingers."""

from itertools import combinations
import time

import numpy as np
from dg_primitives import euler_xyz_to_matrix, forward_kinematics

from .confined_grasp import _fit, _solve, _sweep, Obstacles, SOLVER_ERRORS


def lateral_options(m, target):
    # When curling the whole hand would put the wrist through a wall,
    # check whether two extended rays can instead pinch by adduction.
    points = m.material
    site = (points.min(0) + points.max(0)) / 2
    yaw = np.arange(0, np.pi, np.pi / 36)
    axes = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    widths = np.ptp(points[:, :2] @ axes.T, axis=0)
    # A tip above a wall cannot descend even if the final pose under the
    # lip is reachable. Prefer an opening parallel to an adjacent wall.
    extension = np.abs(axes) * (widths[:, None] / 2 + 0.015)
    slack = np.minimum(site[:2] - m.lo, m.hi - site[:2])
    overhang = np.maximum(0., extension + 0.008 - slack).sum(1)
    idx = np.argmin(widths + 2.4 * overhang) if m.thin else widths.argmin()
    normal = axes[idx]
    width = widths[idx]
    if width > 0.085:
        return
    tangent = np.array([normal[1], -normal[0]])
    _, home = forward_kinematics(m.chain, m.arm)
    initial = np.clip(m.neutral + 0.14 * (m.flex - m.neutral), *m.bounds)
    pts, _, jac, _ = m.pads(initial, home)
    options = []
    walls = Obstacles(m.walls, [])
    for i, j in combinations(np.argsort(pts[:, 2]), 2):
        if options and time.process_time() > m.cpu_deadline - 1.5:
            break
        line = pts[i, :2] - pts[j, :2]
        span = np.linalg.norm(line)
        if span < 0.014 or abs(pts[i, 2] - pts[j, 2]) > 0.025:
            continue
        unit = line / span
        sensitivity = (jac[i, :, :2] - jac[j, :, :2]) @ unit
        travel = np.sum(np.minimum(sensitivity * (m.bounds[0] - initial),
                                   sensitivity * (m.bounds[1] - initial)))
        if span + travel > width - 0.003:
            continue
        pair = [i, j]
        moving = np.isin(m.ray_ids, pair)
        idle = np.ones_like(initial, dtype=bool)
        idle[m.cols[moving]] = False
        q0 = initial.copy()
        q0[idle] = m.neutral[idle] + 0.82 * (m.flex - m.neutral)[idle]
        angle = np.arctan2(normal[1], normal[0]) - np.arctan2(unit[1], unit[0])
        for turn in (0., np.pi):
            for pitch in (-0.24, -0.18, -0.32, -0.12, 0.12):
                m.check_cpu()
                rot = euler_xyz_to_matrix(0., pitch, angle + turn) @ home
                base = m.pads(q0, rot)[0][pair].mean(0)
                if base[2] > -0.06:
                    continue
                axis = np.r_[normal, 0.] * np.cos(turn)

                def fit(distance):
                    goal = base + np.array([axis, -axis]) * (distance / 2)
                    def residual(q):
                        pads, _, dp, _ = m.pads(q, rot)
                        return (np.r_[(pads[pair] - goal).ravel(), 0.009 * (q - q0)],
                                np.vstack((dp[pair].transpose(0, 2, 1).reshape(6, -1),
                                           np.eye(q.size) * 0.009)))
                    return _fit(residual, q0, m.bounds, 6)

                key = (i, j, tuple(np.round(rot.ravel(), 3)), round(float(width), 4))
                if key not in m.lateral_fits:
                    try:
                        m.lateral_fits[key] = (
                            fit(width + 0.030),
                            fit(max(0.004, width - 0.019)),
                            fit(width + 0.006),
                        )
                    except SOLVER_ERRORS:
                        continue
                opened, closed, ref = m.lateral_fits[key]
                ends = m.pads(closed, rot)[0][pair]
                if np.linalg.norm(ends[0] - ends[1]) > width + 0.001:
                    continue
                entry = m.pads(opened, rot)[0][pair, :2] - base[:2]
                for offset in (0., 0.018, -0.018):
                    center = site.copy()
                    center[:2] += tangent * offset
                    if m.thin:
                        fit_xy = np.clip(center[:2], m.lo + 0.009 - entry.min(0),
                                         m.hi - 0.009 - entry.max(0))
                        if np.linalg.norm(fit_xy - center[:2]) > 0.018:
                            continue
                        center[:2] = fit_xy
                    center[2] = max(m.floor + 0.006, center[2] - 0.012)
                    pos = center - base
                    try:
                        arm = _solve(m, m.arm, pos, rot)
                        start, end = np.r_[arm, opened], np.r_[arm, closed]
                        clearance = _sweep(m, np.stack([start, end]), True, 1)
                    except SOLVER_ERRORS:
                        continue
                    if clearance >= -0.018:
                        xyz, radii = m.spheres(start)
                        gap = walls.gaps(xyz, radii)
                        cost = 0.3 * abs(offset) + np.maximum(0., -gap - 0.012).sum()
                        options.append((cost, i, (cost, clearance, clearance, 0., center,
                                                  rot, pos, pos, start, end, ref, 0., 0.015)))
    for _, i, option in sorted(options, key=lambda item: item[0]):
        yield i, option

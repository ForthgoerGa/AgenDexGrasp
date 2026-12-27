"""Fit a second pinch to the moved object using measured contact geometry."""

import numpy as np
from dg_primitives import forward_kinematics, verify_waypoints_kinematics

from .confined_grasp import _fit, _solve, _sweep, _vertices, rise, extraction
from ._motion import path


def capture(m, measured, obj):
    """Record where the active distal segments actually seated during closure."""
    palm, rot = forward_kinematics(m.chain, measured[:m.split])
    tips, dirs = m.pads(measured[m.split:], rot)[:2]
    pads = palm + tips - 0.006 * dirs
    pts = _vertices(obj)
    center = (pts.min(0) + pts.max(0)) / 2
    return pads - center


def aligned_retry(m, obj, route, current, observed, attempt):
    j = m.split
    close = route[2]
    a, r = forward_kinematics(m.chain, close[0, :j])
    b = forward_kinematics(m.chain, close[-1, :j])[0]
    points = _vertices(obj)
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    opp = m.opponent
    # The most useful finger is close to the opposing pad in the closed
    # pose, yet far enough from it to straddle the target on descent.
    opened, closed = close[0, j:], close[-1, j:]
    pts = m.pads(closed, r)[0] + b
    entry = m.pads(opened, r)[0] + a
    dist = np.linalg.norm(pts - pts[opp], axis=1)
    dist += 1.5 * abs(entry[:, 2] - entry[opp, 2])
    other = np.where(m.side < 0, dist, np.inf).argmin()
    pair = [opp, other]
    across = entry[opp, :2] - entry[other, :2]
    across /= max(0.001, np.linalg.norm(across))
    angles = np.linspace(-np.pi, np.pi, 144, endpoint=False)
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    spans = np.ptp(points[:, :2] @ axes.T, axis=0)
    # Prefer the shortest aperture attainable from this wrist pose.
    normal = axes[np.argmin(spans + 0.045 * (1 - axes @ across))]
    tangent = np.array([-normal[1], normal[0]])
    height = hi[2] - m.floor
    u = (points[:, :2] - center[:2]) @ normal
    width = u.max() - u.min()
    center[:2] += normal * (u.max() + u.min()) * 0.5
    bias = np.clip(observed[pair, :2].mean(0) @ tangent, -0.016, 0.016)
    center[:2] -= tangent * bias * 0.55
    # A stationary target after a deep pinch often indicates that a pad
    # landed on its upper face. Straddle the wider edge on the next pass.
    if m.oblong and height < 0.024:
        # Look for a taller section along the narrow pinch line. Keep
        # enough material beyond each side of the pads to resist rolling.
        longitudinal = (points[:, :2] - center[:2]) @ tangent
        crest = longitudinal[points[:, 2] >= hi[2] - 0.20 * height]
        mid = 0.5 * (longitudinal.min() + longitudinal.max())
        reach = 0.27 * np.ptp(longitudinal)
        site = np.clip(np.median(crest), mid - reach, mid + reach)
        if attempt:
            site = mid - 0.65 * (site - mid)
        center[:2] += site * tangent
        local = u[np.abs(longitudinal - site) <= 0.014]
        if len(local) and np.ptp(local) >= 0.6 * width:
            center[:2] += 0.5 * (local.min() + local.max() - u.min() - u.max()) * normal
    elif attempt:
        span = np.ptp(points[:, :2] @ tangent)
        center[:2] += tangent * min(0.20 * span, 0.012) * (1 if bias <= 0 else -1)
    axis = np.r_[normal, 0.]
    # Leave the rounded pad above the floor while closing across the
    # lower half of the target. A floor-loaded digit cannot curl inward.
    depth = max(hi[2] - 0.052, m.floor + np.clip(0.36 * height, 0.008, 0.014))
    # Estimate pad centers a short distance back along the distal segment.
    # Joint and wrist translation are solved together to avoid closing by
    # pressing down on the object.
    def fit(q, origin, space, z):
        goals = np.array([axis, -axis]) * (width / 2 + space) + center
        goals[:, 2] = z
        initial = np.r_[q, origin + center - m.target_center]
        penalty = np.r_[np.full(len(q), 0.008), np.full(3, 0.25)]
        limits = np.column_stack((m.bounds, initial[-3:] + np.array([[-0.027], [0.027]])))

        def residual(x):
            tips, dirs, dp, dt = m.pads(x[:-3], r)
            actual = tips[pair] - 0.006 * dirs[pair] + x[-3:]
            jac = (dp[pair] - 0.006 * dt[pair]).transpose(0, 2, 1).reshape(6, -1)
            mat = np.column_stack((jac, np.tile(np.eye(3), (2, 1))))
            return (np.r_[(actual - goals).ravel(), penalty * (x - initial)],
                    np.vstack([mat, np.diag(penalty)]))

        x = _fit(residual, initial, limits, 10)
        return x[:-3], x[-3:]

    opened, a = fit(opened, a, 0.016 + 0.003 * attempt, depth + 0.002)
    grip, b = fit(closed, b, -min(0.009, 0.23 * width), depth - 0.001 * attempt)
    start = np.r_[_solve(m, close[0, :j], a, r), opened]
    goal = np.r_[_solve(m, start[:j], b, r), grip]
    lift = np.array([0., 0., max(0.045, hi[2] - depth + 0.028)])
    top = rise(m, start, a, r, lift, 4)
    enter = path(m, [current, top[-1]], 0.42, transit=True)
    down = path(m, top[::-1], 0.52)
    wrap = path(m, [start, goal], 0.58)
    gap = _sweep(m, np.vstack([enter, down, wrap]), True)
    if gap < -0.018:
        m.rejection("retry clearance", goal[:j], b, r, gap, m.remaining)
        raise ValueError("retry clearance")
    shift = np.r_[np.clip((m.mid - center[:2]) * 0.03, -0.004, 0.004), 0.015]
    if height < 0.024:
        shift[:2] = 0.
    peel = path(m, rise(m, goal, b, r, shift, 3), 0.36)
    m.anchor = center + shift
    up = extraction(m, peel[-1], b + shift, r, m.stop_z - m.anchor[2], m.remaining)
    rows = np.vstack([current, enter, down, wrap, peel, up])
    report = verify_waypoints_kinematics(
        m.moving_geometry, rows[:, m.body_order], dt_s=1.0 / m.hz,
        table_height_m=m.table, fixtures=m.side_fixtures,
        target_centers_m=[center], sample_stride=12,
    )
    if report.min_joint_margin_rad < -1e-6:
        m.rejection("retry limits", goal[:j], b, r, gap, m.remaining)
        raise ValueError("retry limits")
    if m.debug:
        actual = forward_kinematics(m.chain, goal[:j])[0]
        m.debug("retry", True, "aligned pads", dict(
            ik_residual_mm=float(1000 * np.linalg.norm(actual - b)),
            clearance_mm=float(1000 * report.min_fixture_clearance_m),
            remaining_steps=int(m.remaining - len(rows) + 1),
        ))
    touch = 0.65 * grip + 0.35 * opened
    return enter, down, wrap, peel, up, touch

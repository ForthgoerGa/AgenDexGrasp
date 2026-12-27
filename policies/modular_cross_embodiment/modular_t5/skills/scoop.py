"""Refit individual contacts and rotate a loaded hand around the grasp center."""

from time import process_time

import numpy as np
from dg_primitives import forward_kinematics, inverse_kinematics, smoothstep_quintic

from ._motion import clear, cubic_spline_eval


ERRORS = (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError)
UP = np.array([0., 0., 1.])


def move(start, end, ticks):
    return start + smoothstep_quintic(ticks)[:, None] * (end - start)


def palm(arm, row):
    return forward_kinematics(arm.chain, row[:arm.arm_dof], arm.base)


def tips(model, row):
    pos, rot = palm(model.arm, row)
    frames = model.frames(row[model.arm.arm_dof:])
    return pos + model.end_points(frames) @ rot.T


def solve_arm(arm, seed, pos, rot):
    q = inverse_kinematics(arm.chain, seed, pos, rot, arm.base, max_iters=28,
                           joint_limits_rad=arm.limits[:arm.arm_dof])
    p, r = forward_kinematics(arm.chain, q, arm.base)
    if np.linalg.norm(pos - p) + 0.2 * np.linalg.norm(rot - r) > 0.001:
        raise ValueError("wrist IK")
    return q


def contact_goals(model, opened, closed, clouds, table, preload, missed):
    """Intersect the fingertip sweep lanes with the live, low mesh sections."""
    start = tips(model, opened)
    end = tips(model, closed)
    goals = end.copy()
    weight = np.zeros(len(end))
    top = max(p[:, 2].max() for p in clouds)
    centers = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    for i, (a, b) in enumerate(zip(start, end)):
        stroke = b[:2] - a[:2]
        travel = np.linalg.norm(stroke)
        if travel < 0.003 or min(a[2], b[2]) > top + model.pad_size[i]:
            continue
        normal = stroke / travel
        tangent = np.array([-normal[1], normal[0]])
        hits = []
        for h, cloud in enumerate(clouds):
            if process_time() >= model.deadline:
                raise ValueError("CPU reserve")
            delta = cloud[:, :2] - a[:2]
            lateral = delta @ tangent
            across = delta @ normal
            gap = max(0., lateral.min(), -lateral.max())
            if gap > model.pad_size[i] * 1.7 or across.max() < -model.pad_size[i]:
                continue
            low = cloud[:, 2] < table + 0.022
            band = (abs(lateral) <= model.pad_size[i] + gap) & low
            if not band.any():
                band = abs(lateral) <= abs(lateral).min() + model.pad_size[i]
            edge = across[band].min()
            score = edge + 2.0 * gap - (0.009 if missed[h] else 0.)
            hits.append((score, h, edge))
        if not hits:
            continue
        _, h, edge = min(hits)
        # Bound the correction about the kinematically feasible nominal cage.
        # Keep any existing preload on a broad opposing face.
        depth = np.clip(preload + 0.006 * missed[h], 0.014, 0.024)
        inward = np.clip(edge + depth - travel, 0., 0.012)
        lateral = (centers[h, :2] - a[:2]) @ tangent
        limit = 0.008 if missed[h] else 0.002
        goals[i, :2] += normal * inward + tangent * np.clip(lateral, -limit, limit)
        goals[i, 2] = table + np.clip(0.28 * (clouds[h][:, 2].max() - table), 0.003, 0.006)
        weight[i] = 1. if missed[h] else 0.6
    return goals, weight


def fit(model, opened, closed, clouds, table, missed, preload, gain):
    """Solve all lanes together so coupled palm and distal joints share the load."""
    arm = model.arm
    n = arm.arm_dof
    if not clouds:
        raise ValueError("no contact geometry")
    goals, weights = contact_goals(model, opened, closed, clouds, table, preload, missed)
    pos, rot = palm(arm, closed)
    zero = (0., 0., 0.)
    basis = rot @ model.rotation(*zero).T
    q = closed[n:].copy()
    reference = q.copy()
    low, high = arm.limits[n:].T
    natural = tips(model, closed)
    curl = goals - natural
    # Align the fingertip beyond the shaft in the direction of compression.
    direction = natural - tips(model, opened)
    direction[:, 2] = 0.
    direction /= np.maximum(0.003, np.linalg.norm(direction, axis=1, keepdims=True))
    target = natural + gain * weights[:, None] * curl
    reg = 0.009**2
    for _ in range(6):
        if process_time() >= model.deadline:
            break
        xyz, jac = model.evaluate(q, np.zeros(3), zero, ends=True)
        pad = model.pads
        actual = pos + xyz[pad] @ basis.T
        j = basis @ jac[pad, :, :arm.hand_dof]
        residual = target - actual
        centers, shaft = model.evaluate(q, np.zeros(3), zero)
        advance = (xyz[pad] - centers[pad]) @ basis.T
        derivative = j - basis @ shaft[pad, :, :arm.hand_dof]
        d = np.einsum("ni,nij->nj", direction, derivative)
        under = 0.0025 - (advance * direction).sum(1)
        w = 0.65 * gain * weights * (under > 0)
        matrix = np.vstack([j.reshape(-1, len(q)), d * w[:, None]])
        rhs = np.r_[residual.ravel(), w * under]
        step = np.linalg.solve(matrix.T @ matrix + reg * np.eye(len(q)),
                               matrix.T @ rhs + reg * (reference - q))
        q = np.clip(q + np.clip(step, -0.08, 0.08), low, high)
        if np.linalg.norm(step) < 0.0002:
            break
    result = closed.copy()
    result[n:] = q
    return result


def refine(model, paths, cut, clouds, table, preload, gain, missed=None):
    close = paths[2]
    if missed is None:
        missed = np.zeros(len(clouds), bool)
    target = fit(model, paths[1][-1], close[-1], clouds, table, missed, preload, gain)
    if not np.isfinite(target).all():
        raise ValueError("invalid contact fit")
    change = target - close[-1]
    close[cut:] += smoothstep_quintic(len(close) - cut)[:, None] * change
    paths[3] += change
    paths[4] += change


def cradle(model, spec, start, carry, clouds, obstacles):
    """Pitch the hand about the payload after it clears the table."""
    arm = model.arm
    pos, rot = palm(arm, start)
    final, _ = palm(arm, carry[-1])
    center = np.mean([0.5 * (p.max(0) + p.min(0)) for p in clouds], axis=0)
    # Curl direction is the inward palm normal in the public hand frame.
    axis = np.cross(rot @ model.basis[0], UP)
    norm = np.linalg.norm(axis)
    if norm < 1e-5:
        return carry
    skew = np.cross(axis / norm, np.eye(3)).T
    for angle in ((48., 40., 28., 18.) if len(clouds) >= 4 else (40., 28., 18.)):
        if process_time() >= model.deadline:
            break
        try:
            path = _pitch(model, spec, start, carry, obstacles, center, skew, pos, rot, final, angle)
        except ERRORS:
            continue
        if path is not carry:
            return path
    return carry


def _pitch(model, spec, start, carry, obstacles, center, skew, pos, rot, final, angle):
    arm = model.arm
    q = start[:arm.arm_dof]
    knots = [q]
    for s in np.linspace(0., 1., 7)[1:]:
        if process_time() >= model.deadline:
            return carry
        t = s if angle >= 45. else max(0., (s - 0.25) / 0.75)
        theta = np.deg2rad(angle) * t * t * (3 - 2 * t)
        turn = np.eye(3) + np.sin(theta) * skew + (1. - np.cos(theta)) * (skew @ skew)
        target = center + turn @ (pos - center) + s * (final - pos)
        q = solve_arm(arm, q, target, turn @ rot)
        knots.append(q)
    path = carry.copy()
    path[:, :arm.arm_dof] = cubic_spline_eval(
        np.linspace(0., 1., len(knots)), np.array(knots), smoothstep_quintic(len(path)))
    if np.any(path < arm.limits[:, 0] - 1.e-6) or np.any(path > arm.limits[:, 1] + 1.e-6):
        return carry
    if clear(arm, np.vstack([path[::6], path[-1]]), obstacles, spec.table_height_m):
        return path
    return carry


def balance_lanes(model, paths, measured, retention):
    """Limit buckling of long chains by matching the preload in each lane.

    Estimate horizontal deflection in the commanded palm frame. The two
    ends of a long row can fold around their seam when tightly compressed.
    Keep the load on short rows and relax only the more deflected pair.
    """
    arm = model.arm
    n = arm.arm_dof
    closed = paths[2][-1]
    actual = np.r_[closed[:n], measured[n:]]
    ends = tips(model, actual)
    offset = np.linalg.norm((ends - tips(model, closed))[:, :2], axis=1)
    direction = tips(model, paths[1][-1]) - tips(model, closed)
    direction[:, 2] = 0.
    direction /= np.maximum(0.001, np.linalg.norm(direction, axis=1, keepdims=True))
    diff = ends[:, None] - ends
    length = np.sum(diff * direction[:, None], axis=2)
    transverse = np.linalg.norm(diff - length[:, :, None] * direction[:, None], axis=2)
    opposed = (direction @ direction.T < -0.65) & (length > 0.)
    change = np.zeros_like(closed)
    for i, cols in enumerate(model.paths):
        if not cols or not opposed[i].any():
            continue
        j = np.argmin(np.where(opposed[i], transverse[i], np.inf))
        if length[i, j] < 4 * model.spacing or transverse[i, j] > model.spacing:
            continue
        correction = np.clip((offset[i] + offset[j] - 0.016) / 0.012, 0., 1.)
        ids = np.asarray(cols) + n
        change[ids] = correction * (1 - retention) * (actual[ids] - closed[ids])
    count = max(3, len(paths[3]) // 2)
    paths[3][:count] += smoothstep_quintic(count)[:, None] * change
    paths[3][count:] += change
    paths[4] += change
    return float(np.linalg.norm(change))


def follow_through(model, paths, measured, table, enclosure=False):
    """Continue the squeeze as low pads unload from the tabletop."""
    arm = model.arm
    n = arm.arm_dof
    opened, closed = paths[1][-1], paths[2][-1]
    ends = tips(model, closed)
    stroke = ends - tips(model, opened)
    stroke[:, 2] = 0.
    distance = np.linalg.norm(stroke, axis=1)
    inward = stroke / np.maximum(0.006, distance[:, None])
    # Only advance tips on the low rim. Deflection along the contact normal
    # estimates how much preload each pad already carries.
    deflection = np.sum((ends - tips(model, measured)) * inward, axis=1)
    amount = np.clip(0.011 - 0.55 * deflection, 0.001, 0.009)
    if enclosure:
        # As the cage lifts, retain preload on the outer faces even when
        # a table reaction was keeping the fingers spread at closure.
        amount = np.clip(0.014 - 0.45 * deflection, 0.004, 0.012)
    amount[ends[:, 2] > table + 0.024] = 0.
    _, rot = palm(arm, closed)
    basis = rot @ model.rotation(0.).T
    _, jac = model.evaluate(closed[n:], np.zeros(3), (0., 0., 0.), ends=True)
    mat = (basis @ jac[model.pads, :, :arm.hand_dof]).reshape(-1, arm.hand_dof)
    delta = np.linalg.solve(mat.T @ mat + 0.00024 * np.eye(arm.hand_dof),
                            mat.T @ (inward * amount[:, None]).ravel())
    lo, hi = arm.limits[n:].T
    delta = np.clip(closed[n:] + np.clip(delta, -0.12, 0.12), lo, hi) - closed[n:]
    count = max(3, round(len(paths[3]) * 0.5))
    paths[3][:count, n:] += smoothstep_quintic(count)[:, None] * delta
    paths[3][count:, n:] += delta
    paths[4][:, n:] += delta


def floor_gap(model, row, table):
    pos, rot = palm(model.arm, row)
    frames = model.frames(row[model.arm.arm_dof:])
    return float(np.min(pos[2] + model.pad_centers(frames) @ rot[2] - model.pad_radius) - table)


def closure_arc(model, paths, table, debug, clearance=0.0025):
    """Keep rounded pads clear of the table as the finger chains extend mid-stroke."""
    arm = model.arm
    n = arm.arm_dof
    descend, close, probe = paths[1:4]
    a, b = descend[-1], close[-1]
    knots = np.linspace(0., 1., 5)
    lift = []
    shifts = []
    gaps = []
    for s in knots:
        row = a + s * (b - a)
        gap = floor_gap(model, row, table)
        # Leave extra room on the approach. Blend into the low contact plane.
        dz = max(0., clearance - gap)
        shift = np.zeros(n)
        if dz > 0.00005:
            pos, rot = palm(arm, row)
            shift = solve_arm(arm, row[:n], pos + UP * dz, rot) - row[:n]
        gaps.append(gap)
        lift.append(dz)
        shifts.append(shift)
    # Arrive above the contact plane and settle before the pinch so that
    # the approach offset does not perturb the closing spline.
    approach = max(0., 0.006 - gaps[0] - lift[0])
    if approach > 0.00005:
        pos, rot = palm(arm, a)
        q = solve_arm(arm, a[:n], pos + UP * (lift[0] + approach), rot)
        extra = q - a[:n] - shifts[0]
    if max(lift) > 0.00005:
        # Keep the original time law for grasps whose approach was retimed.
        delta = b - a
        phase = np.clip((close - a) @ delta / max(delta @ delta, 1.e-12), 0., 1.)
        descend[:, :n] += smoothstep_quintic(len(descend))[:, None] * shifts[0]
        close[:, :n] += cubic_spline_eval(knots, np.array(shifts), phase)
        probe[:, :n] += (1. - smoothstep_quintic(len(probe)))[:, None] * shifts[-1]
    if approach > 0.00005:
        count = min(len(close), 12)
        descend[:, :n] += smoothstep_quintic(len(descend))[:, None] * extra
        close[:count, :n] += (1. - smoothstep_quintic(count))[:, None] * extra
    debug("arc", True, "pad clearance", dict(before_mm=1000 * min(gaps),
          wrist_rise_mm=1000 * max(lift), end_mm=1000 * floor_gap(model, close[-1], table)))


def raise_transit(model, rows, table, obstacles):
    """Lift the middle of a wrist turn if its joint interpolation dips below the table."""
    arm = model.arm
    n = arm.arm_dof
    knots = np.unique(np.rint(np.linspace(0, len(rows) - 1, 13)).astype(int))
    shifts = np.zeros((len(knots), n))
    for i, k in enumerate(knots[1:-1], 1):
        if process_time() >= model.deadline - 0.25:
            break
        h = floor_gap(model, rows[k], table)
        if h < 0.038:
            pos, rot = palm(arm, rows[k])
            q = solve_arm(arm, rows[k, :n], pos + UP * (0.053 - h), rot)
            shifts[i] = q - rows[k, :n]
    if not shifts.any():
        return rows
    lifted = rows.copy()
    lifted[:, :n] += cubic_spline_eval(knots, shifts, np.arange(len(rows)))
    if not clear(arm, lifted[::8], obstacles, table):
        raise ValueError("blocked wrist turn")
    return lifted

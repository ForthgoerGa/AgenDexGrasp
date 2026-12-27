"""Plan low sweeps from live world-space target and obstacle clouds."""

from time import process_time

import numpy as np
from dg_primitives import swept_clearance_profile

from ._motion import clear
from .scoop import ERRORS, UP, move, palm, solve_arm


def spread(xy):
    return np.linalg.norm(xy - xy.mean(0), axis=1)


def retract(arm, row, height):
    pos, rot = palm(arm, row)
    q = row[:arm.arm_dof]
    for dz in (height, 0.7 * height, 0.4 * height):
        try:
            return np.r_[solve_arm(arm, q, pos + dz * UP, rot), row[arm.arm_dof:]]
        except ERRORS:
            continue
    raise ValueError("vertical retreat unreachable")


def packing_frame(clouds, table, base):
    """Orient the short grasp axis across the rows of the actual footprint."""
    from .multi_grasp import axes

    center, basis = axes(clouds, table)
    mat = basis[:, [1, 0, 2]] * [1., -1., 1.]
    if (center - base) @ mat[:, 0] < 0:
        mat[:, :2] *= -1.
    return mat


def outlier(xy, mat, clouds=None):
    center = xy.mean(0)
    if mat is not None:
        local = (xy - center) @ mat[:2, :2]
        for axis, limit in ((1, 0.056), (0, 0.038)):
            offsets = local[:, axis]
            k = np.argmax(abs(offsets))
            if abs(offsets[k]) > limit:
                u = -np.sign(offsets[k]) * mat[:2, axis]
                return k, u, abs(offsets[k]) - limit, axis
            # Center tests miss elongated and off-origin objects. Look for a
            # protruding end with enough free travel to move it into the row.
            if clouds is None:
                continue
            direction = mat[:2, axis]
            edges = [(p[:, :2] - center) @ direction for p in clouds]
            lo = np.array([p.min() for p in edges])
            hi = np.array([p.max() for p in edges])
            width = 0.115 if axis else 0.078
            overflow = hi.max() - lo.min() - width
            if overflow > 0.002 and np.max(hi - lo) < width:
                intervals = sorted(zip(lo, hi))
                end = intervals[0][1]
                free = 0.
                for a, b in intervals[1:]:
                    free += max(0., a - end)
                    end = max(end, b)
                # Already touching, nearly rectangular pieces cannot be
                # made narrower by forcing their faces into each other.
                if free < 0.004 and overflow < 0.012:
                    continue
                positive = hi.max() > -lo.min()
                k = int(hi.argmax() if positive else lo.argmin())
                return k, -direction if positive else direction, min(overflow, 0.022), axis
        if spread(xy).max() <= 0.050:
            return None
    radius = spread(xy)
    k = int(radius.argmax())
    if radius[k] <= 0.050:
        return None
    return k, (center - xy[k]) / radius[k], radius[k] - 0.050, -1


def sweep(model, spec, xy, clouds, blockers, bounds, remaining, debug, choice):
    """Fit a partly flexed bank behind the outlier and find a clear sweep."""
    arm = model.arm
    k, u, excess, axis = choice
    edge = np.min((clouds[k][:, :2] - xy[k]) @ u)
    start = xy[k] + (edge - 0.035) * u
    goal = xy.mean(0) + 0.032 * u
    if axis >= 0:
        goal = xy[k] + (excess + 0.007) * u
    goal = np.clip(goal, *bounds)
    # Aim the object at the goal. Reserve room for the other objects in
    # that lane, so an already touching chain is never swept off its base.
    push = max(0., (goal - xy[k]) @ u)
    transverse = np.array([-u[1], u[0]])
    lateral = (clouds[k][:, :2] - xy[k]) @ transverse
    for j, cloud in enumerate(clouds):
        if j == k:
            continue
        delta = cloud[:, :2] - xy[k]
        band = delta @ transverse
        overlap = min(band.max(), lateral.max()) - max(band.min(), lateral.min())
        if overlap > 0.004 and (xy[j] - xy[k]) @ u > 0:
            push = min(push, max(excess + 0.007, (delta @ u).min() + edge))
    end = xy[k] + (edge + push) * u
    yaw = np.arctan2(u[1], u[0])
    obstacles = [(v.min(0), v.max(0)) for v in blockers]
    top = max(v[:, 2].max() for v in clouds) - spec.table_height_m
    hand = arm.opened() + (0.40 / 0.52) * (model.bent - arm.opened())
    frames = model.frames(hand)
    tips = model.pad_centers(frames)
    skeleton = model.points(frames)
    for turn, pitch in ((0., 0.55), (0., 0.32), (np.pi, 0.62), (1.57, 0.6), (-1.57, 0.6)):
        if process_time() >= model.deadline - 3.0:
            break
        rot = model.rotation(pitch, 0., yaw + turn)
        ends = tips @ rot.T
        low = min(np.min(ends[:, 2] - model.pad_radius), np.min(skeleton @ rot[2] - model.radius) + 0.012)
        reach = ends[:, :2] @ u
        contact = np.argmax(np.where(ends[:, 2] <= ends[:, 2].min() + 0.009, reach, -np.inf))
        offset = ends[contact, :2] + u * model.pad_radius[contact]
        z = spec.table_height_m + 0.006 - low
        a, b = np.r_[start - offset, z], np.r_[end - offset, z]
        q, err = arm.solve(a, rot)
        down = np.r_[q, hand]
        try:
            if err > 0.002:
                raise ValueError("sweep IK")
            high = np.r_[solve_arm(arm, q, a + UP * max(0.055, top + 0.018), rot), hand]
            finish = np.r_[solve_arm(arm, q, b, rot), hand]
            up = retract(arm, finish, 0.052)
            transit = max(10, int(70 * np.max(abs(arm.current - high))))
            reach_path = np.vstack([move(arm.current, high, transit), move(high, down, 28 if top > 0.05 else 14)])
            push_path = move(down, finish, max(22, int(530 * np.linalg.norm(b - a))))
            sampled = np.vstack([reach_path[::6], down, push_path[::4], finish, up])
            if len(reach_path) + len(push_path) + 18 > remaining:
                raise ValueError("sweep budget")
            if not clear(arm, sampled, obstacles, spec.table_height_m):
                raise ValueError("sweep obstacle")
        except ERRORS as exc:
            gap = swept_clearance_profile(spec.embodiments[0], [down],
                                          table_height_m=spec.table_height_m, fixtures=spec.fixtures)
            debug("herd", False, str(exc), dict(ik_mm=1000 * err, remaining=float(remaining),
                                                clearance_mm=1000 * gap.min_clearance_m))
            continue
        return reach_path[:transit], reach_path[transit:], push_path, high
    return None


def brick_contacts(model, clouds, center, mat):
    """Pin the short axis against a rear stop, with end fingers cupping the flanks."""
    for direction in (1., -1.):
        frame = mat * [direction, direction, 1.]
        parts = [(cloud - center) @ frame for cloud in clouds]
        low = np.array([part.min(0) for part in parts])
        high = np.array([part.max(0) for part in parts])
        mids = 0.5 * (low + high)
        back = mids[:, 0] < np.median(mids[:, 0])
        if not back.any() or back.all():
            continue
        front = ~back
        x0, x1 = low[:, 0].min(), high[:, 0].max()
        y0, y1 = low[:, 1].min(), high[:, 1].max()
        mid = (y0 + y1) * 0.5
        stop = np.clip(mids[back, 1].mean(), mid - 0.008, mid + 0.008)
        pad = model.pad_radius
        lanes = np.linspace(-1., 1., len(pad) - 1)
        half = min(0.5 * (y1 - y0), 0.60 * model.spacing * len(lanes))
        height = np.clip(np.median(high[:, 2]) * 0.36, 0.004, 0.018)
        gap = max(0., low[front, 0].min() - high[back, 0].max())
        # Fit individual exposed faces for stepped stacks. Where two
        # members meet, bias both flank contacts toward the seam.
        goals = []
        for opened in (True, False):
            depth = 0.018 if opened else -0.013 - 0.5 * gap
            pts = [[x0 - depth, stop, height]]
            for i, side in enumerate(lanes, 1):
                y = mid + side * half * (1. if opened else 0.81)
                distance = np.maximum(low[:, 1] - y, y - high[:, 1])
                edge = np.max(high[:, 0] - np.maximum(0., distance) * 0.7)
                x = x1 + depth if opened else edge + depth
                if abs(side) > 0.8:
                    x -= min(0.015, (x1 - x0) * 0.17)
                    y += side * (0.010 if opened else -0.001)
                pts.append([x, y, height])
            goals.append(np.array(pts))
        yield "brick", frame, goals, None

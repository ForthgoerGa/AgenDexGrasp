"""Fit an opposed grasp to a projected cluster of objects on the table."""

from itertools import product
from time import process_time

import numpy as np
from dg_contracts import ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import transform_points

from ._motion import audit_path, make_path, rejection_margins, orient_at_contact
from .wrap import wrap_candidates
from .herd import brick_contacts
from .cluster_fit import channels, surround, corner_stop
from .scoop import palm as wrist_pose
from .gather import align_end, backstop, cross_pinch, gather, level_pairs, row_cage, row_support, section


def _cloud(obj):
    if obj.pose_world is None:
        raise ValueError("missing target pose")
    if obj.vertices_local_m:
        local = obj.vertices_local_m
    elif obj.bbox_extents_m:
        local = np.array(list(product((-0.5, 0.5), repeat=3))) * obj.bbox_extents_m
    else:
        raise ValueError("missing geometry")
    cloud = transform_points(local, obj.pose_world)
    if not len(cloud) or not np.isfinite(cloud).all():
        raise ValueError("invalid object mesh")
    return cloud


def _axes(clouds):
    """Rank approach axes by cluster width and alignment of the opposed loads."""
    centers = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    center = centers.mean(0)
    options = []
    for i, (x, y, _) in enumerate(center - centers):
        for turn in (0.0, -0.25, 0.25, -0.5, 0.5):
            yaw = np.arctan2(y, x) + turn
            c, s = np.cos(yaw), np.sin(yaw)
            basis = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            local = [(p - center) @ basis for p in clouds]
            low = np.array([p.min(0) for p in local])
            high = np.array([p.max(0) for p in local])
            pos = 0.5 * (low + high)
            bank = np.delete(pos, i, axis=0)
            span, width, _ = high.max(0) - low.min(0)
            score = (
                4 * (low[i, 0] - low[:, 0].min())
                + 2 * abs(pos[i, 1])
                + np.std(bank[:, 0])
                + 0.5 * width
                + max(0.0, span - 0.117)
                + 2 * np.maximum(abs(bank[:, 1]) - 0.03, 0.0).sum()
                + 0.02 * abs(turn)
            )
            options.append((score, basis, low, high, i))
    return center, sorted(options, key=lambda x: x[0])


def _contacts(model, low, high, i, table):
    radii = model.radius[model.pads]
    pos = (low + high) / 2
    half = (high - low) / 2
    others = np.delete(np.arange(len(pos)), i)
    gap = max(0.0, low[others, 0].min() - high[i, 0])
    packed = pos.copy()
    packed[others, 0] -= gap * 0.5
    packed[i, 0] += gap * 0.5
    center = 0.5 * ((packed + half).max(0) + (packed - half).min(0))
    count = len(radii) - 1
    angles = np.linspace(-1.0, 1.0, count) * min(1.44, 0.48 * (count - 1))
    normal = np.column_stack((np.r_[-1.0, np.cos(angles)], np.r_[0.0, np.sin(angles)]))
    extent = np.linalg.norm(normal[:, None] * half[:, :2], axis=2)
    support = normal @ packed[:, :2].T + extent
    which = support.argmax(1)
    which[0] = i
    surface = packed[which, :2] + half[which, :2] * normal
    side = abs(normal[:, 1]) > 0.9
    surface[side, 0] = center[0]
    z = table + radii + 0.0013
    offset = np.sum(normal * surface, axis=1)
    travel = (normal @ pos[:, :2].T + extent).max(1) - offset
    opened = np.column_stack((surface + normal * (travel + radii + 0.006)[:, None], z + 0.002))
    spread = np.ptp(packed[:, :2], axis=0)
    span = 0.30 * spread + np.mean(half[:, :2], axis=0) * 0.65
    span += 0.2 * max(0.0, 2 * np.median(radii) - (high[:, 2].max() - table))
    closed = np.column_stack((center[:2] + normal * (span + (radii - 0.009)[:, None]), z))
    for points in (opened, closed):
        for _ in range(4):
            delta = points[2:, :2] - points[1:-1, :2]
            dist = np.maximum(0.0001, np.linalg.norm(delta, axis=1))
            shift = 0.5 * np.maximum(0.0, (radii[2:] + radii[1:-1] + 0.001) / dist - 1)
            points[2:, :2] += delta * shift[:, None]
            points[1:-1, :2] -= delta * shift[:, None]
    return opened, closed


def _strips(clouds, center, base, model):
    """Partition parallel elongated objects into columns for paired compression."""
    if any(len(p) < 2 for p in clouds):
        return
    flat = [p[:, :2] - p[:, :2].mean(0) for p in clouds]
    _, axes = np.linalg.eigh(sum(np.cov(p.T) for p in flat))
    x = axes[:, -1]
    if x @ (center[:2] - base[:2]) < 0.0:
        x = -x
    basis = np.array([[x[0], -x[1], 0.0], [x[1], x[0], 0.0], [0.0, 0.0, 1.0]])
    local = [(p - center) @ basis for p in clouds]
    low = np.array([p.min(0) for p in local])
    high = np.array([p.max(0) for p in local])
    mid = 0.5 * (low + high)
    ext = high - low
    if np.any(ext[:, 0] < 1.5 * ext[:, 1]) or np.any(ext[:, 1] <= 0.0):
        return
    idx = np.argsort(mid[:, 0])
    groups = np.split(idx, 1 + np.flatnonzero(np.diff(mid[idx, 0]) > 0.5 * np.median(ext[:, 0])))
    if len(groups) < 2 or 2 * len(groups) > len(model.pads[1:]) or min(map(len, groups)) < 2:
        return
    # INVARIANT: Each pair needs a common contact line across all the strips.
    if any(low[g, 0].max() >= high[g, 0].min() for g in groups):
        return
    yield basis, low, high, groups[::-1]


def columns(clouds, center, base):
    """Find common lines of compression by fitting two sets of collinear centers."""
    points = np.array([0.5 * (p.max(0) + p.min(0)) - center for p in clouds])
    plane = points[:, :2]
    edges = plane[:, None, :] - plane
    used = set()
    options = []
    for a, b in edges.reshape(-1, 2):
        if a * a + b * b < 0.0001:
            continue
        ids = np.argsort(plane @ np.array([-b, a]))
        for cut in range(2, len(points) - 1):
            side = ids[:cut]
            key = tuple(sorted(side if 0 in side else ids[cut:]))
            if key in used:
                continue
            used.add(key)
            groups = (side, ids[cut:])
            within = np.vstack([plane[g] - plane[g].mean(0) for g in groups])
            _, dirs = np.linalg.eigh(within.T @ within)
            axis = dirs[:, 0]
            approach = center[:2] - base[:2]
            if approach @ axis < 0.0:
                axis = -axis
            x, y = axis
            mat = np.array([[x, -y, 0.0], [y, x, 0.0], [0.0, 0.0, 1.0]])
            local = [(p - center) @ mat for p in clouds]
            low = np.array([p.min(0) for p in local])
            high = np.array([p.max(0) for p in local])
            groups = sorted(groups, key=lambda g: -(plane[g] @ axis).mean())
            shared = min(high[g, 0].min() - low[g, 0].max() for g in groups)
            if shared < 0.001:
                continue
            width = max(high[g, 1].max() - low[g, 1].min() for g in groups)
            dx = abs((plane[groups[0]] @ axis).mean() - (plane[groups[1]] @ axis).mean())
            score = np.linalg.norm(within @ axis) + 0.27 * width - 0.12 * shared + 0.25 * abs(dx - 0.041)
            options.append((score, mat, low, high, groups))
    for _, mat, low, high, groups in sorted(options, key=lambda x: x[0])[:3]:
        yield mat, low, high, groups


def _grid_axes(clouds, center, base, model):
    if len(clouds) >= 4:
        yield from columns(clouds, center, base)


def _strip_contacts(model, low, high, groups):
    """Gather the strips in each column between opposing lateral pads."""
    mid = 0.5 * (low + high)
    ids = np.arange(2 * len(groups)) + 1
    side = np.repeat([-1.0, 1.0], len(groups))
    size = model.pad_size[ids]
    lo = np.tile([low[g, 1].min() for g in groups], 2)
    hi = np.tile([high[g, 1].max() for g in groups], 2)
    width = np.tile([np.sum(high[g, 1] - low[g, 1]) for g in groups], 2)
    across = np.tile([np.mean(mid[g, 0]) for g in groups], 2)
    opened = np.tile([-0.06, 0.07, max(0.065, high[:, 2].max() + 0.035)], (len(model.pads), 1))
    opened[ids, 2] = model.radius[model.pads[ids]] + 0.0015
    opened[ids, 1] = 0.5 * (lo + hi) + side * (0.5 * (hi - lo) + size + 0.004)
    opened[ids, 0] = across - np.sign(across) * 0.003

    far = across > 0.0
    gap = np.maximum(0.0, hi - lo - width)
    packed = 0.5 * (lo + hi) - 0.54 * gap * far
    preload = np.minimum(0.0075, 0.95 * size)
    closed = opened.copy()
    closed[ids, 1] = packed + side * (0.5 * width + size - 0.0055 - (preload - 0.0055) * far)
    return opened, closed


def _row_axes(clouds, center, model):
    """Find separated lanes with room for two pads between adjacent objects."""
    bank = model.pad_size[1 : 1 + 2 * len(clouds)]
    if bank.size < 2 * len(clouds):
        return
    means = np.array([0.5 * (c.min(0) + c.max(0)) for c in clouds])
    _, axes = np.linalg.eigh(np.cov(means[:, :2].T))
    for y in (axes[:, -1], -axes[:, -1]):
        basis = np.array([[y[1], y[0], 0.0], [-y[0], y[1], 0.0], [0.0, 0.0, 1.0]])
        local = [(p - center) @ basis for p in clouds]
        low = np.array([p.min(0) for p in local])
        high = np.array([p.max(0) for p in local])
        idx = np.argsort((low + high)[:, 1])
        gaps = low[idx[1:], 1] - high[idx[:-1], 1]
        required = 2 * (bank[1:-1:2] + bank[2::2])
        if np.all(gaps > required + 0.002):
            yield basis, low, high


def _row_contacts(model, low, high):
    """Assign an opposed pair from the lateral bank to each separated row."""
    mid = 0.5 * (low + high)
    order = np.argsort(mid[:, 1])
    count = 2 * len(mid)
    ids = np.arange(count) + 1
    normal = np.tile([-1.0, 1.0], len(mid))
    centers = np.repeat(mid[order], 2, axis=0)
    half = 0.5 * np.repeat((high - low)[order, 1], 2)
    sizes = model.pad_size[ids]
    open_pos = np.tile([-0.06, 0.07, max(0.065, high[:, 2].max() + 0.035)], (len(model.pads), 1))
    open_pos[ids, 0] = centers[:, 0]
    open_pos[ids, 1] = centers[:, 1] + normal * (half + sizes + 0.001)
    open_pos[ids, 2] = model.radius[model.pads[ids]] + 0.0015
    closed = open_pos.copy()
    preload = np.minimum(0.003, 0.4 * sizes)
    closed[ids, 1] = centers[:, 1] + normal * (half + sizes - preload)
    return open_pos, closed


def axes(clouds, table):
    """Minimum-area oriented bounding box from the convex hull of all projected vertices."""
    points = np.vstack(clouds)
    xy = sorted(set(map(tuple, points[:, :2])))

    def chain(points):
        hull = []
        for p in points:
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                hull.pop()
            hull.append(p)
        return hull

    hull = np.array(chain(xy)[:-1] + chain(xy[::-1])[:-1])
    if len(hull) < 3:
        raise ValueError("degenerate footprint")
    edges = np.roll(hull, -1, axis=0) - hull
    unit = edges / np.linalg.norm(edges, axis=1)[:, None]
    perp = unit[:, ::-1] * [-1.0, 1.0]
    u = np.ptp(hull @ unit.T, axis=0)
    v = np.ptp(hull @ perp.T, axis=0)
    i = np.argmin(u * v)
    x = unit[i] if u[i] >= v[i] else perp[i]
    basis = np.array([[x[0], -x[1], 0.0], [x[1], x[0], 0.0], [0.0, 0.0, 1.0]])
    box = points @ basis
    center = basis @ (0.5 * (box.min(0) + box.max(0)))
    center[2] = table
    return center, basis


def _rear_line(mid):
    """Center the opposing contact across all parts tied for the rear row."""
    depth = mid[:, 0]
    # A perfectly straight row has no member behind the mean depth.
    if np.ptp(depth) < 1e-7:
        return mid[:, 1].mean()
    return mid[depth < depth.mean(), 1].mean()


def wall(clouds, model):
    """Oppose a backstop and a finger bank, accounting for the projected gaps."""
    low = np.array([p.min(0) for p in clouds])
    high = np.array([p.max(0) for p in clouds])
    mid = 0.5 * (low + high)
    rear = mid[:, 0].argmin()
    front = mid[:, 0].argmax()
    lo, hi = low[:, 0].min(), high[:, 0].max()
    ix = np.argsort(low[:, 0])
    gap = np.maximum(0.0, low[ix[1:], 0] - np.maximum.accumulate(high[ix[:-1], 0])).sum()
    lane = np.linspace(-0.5, 0.5, len(model.pads) - 1) * model.spacing * (len(model.pads) - 2)
    y = np.r_[mid[rear, 1], lane + mid[front, 1] * 0.5]
    if len(mid) > 3:
        y[0] = _rear_line(mid)
        y[1:] = lane
    s = model.sign
    edge = np.where(s > 0, hi, lo)
    opened = np.column_stack((edge + s * 0.013, y, np.full(len(s), 0.006)))
    closed = opened.copy()
    closed[:, 0] = edge + s * (-0.001 - gap * 0.5)
    closed[:, 2] = 0.006
    if np.ptp(mid[:, 1]) < 0.023 and len(clouds) > 2:
        closed[[1, -1], 0] -= np.clip(0.32 * (hi - lo - gap), 0.012, 0.032)
        closed[[1, -1], 1] *= 0.87
    return opened, closed


def clamp_columns(model, clouds, center, base):
    """Pair each row of small parts with a differentially curled pair of pads."""
    for mat, _, _, groups in _grid_axes(clouds, center, base, model):
        for turn in (1.0, -1.0):
            u = mat[:, 1] * turn
            v = -mat[:, 0] * turn
            basis = np.column_stack([u, v, mat[:, 2]])
            local = [(p - center) @ basis for p in clouds]
            lo = np.array([p.min(0) for p in local])
            hi = np.array([p.max(0) for p in local])
            mid = 0.5 * (lo + hi)
            sorted_groups = sorted(groups, key=lambda g: mid[g, 1].mean())
            arm_width = model.spacing
            goals = []
            for opened in (True, False):
                goal = []
                for k, g in enumerate(sorted_groups):
                    a, b = lo[g, 0].min(), hi[g, 0].max()
                    span = np.sum(hi[g, 0] - lo[g, 0])
                    gap = max(0.0, b - a - span)
                    y = np.mean(mid[g, 1])
                    for j in range(2):
                        outer = j == k
                        sign = -1.0 if outer else 1.0
                        x = b if sign > 0 else a
                        x += sign * (
                            (0.014 if sign > 0 else 0.020)
                            if opened
                            else (0.001 if sign > 0 else 0.005) - 0.5 * gap
                        )
                        end = g[np.argmax(hi[g, 0]) if sign > 0 else np.argmin(lo[g, 0])]
                        z = max(0.010 if opened else 0.008, min(0.032, 0.42 * hi[end, 2]))
                        goal.append([x, y + (j - 0.5) * arm_width, z])
                goal.insert(0, [min(goal[0][0], goal[-1][0]) - 0.007, 0.0, 0.020])
                goals.append(np.array(goal))
            yield "split", basis, goals, None


def rails(model, low, high, groups, load_limit=0.0055):
    """Match each pair to the narrowest shared cross-section in its column."""
    count = len(groups)
    opened = np.tile([-0.060, 0.075, max(0.063, high[:, 2].max() + 0.032)], (len(model.pads), 1))
    closed = opened.copy()
    size = model.pad_size
    for k, g in enumerate(groups):
        ids = np.array([1 + k, 1 + count + k])
        side = np.array([-1.0, 1.0])
        centers = 0.5 * (high[g] + low[g])
        width = high[g] - low[g]
        weights = 1.0 / np.maximum(0.004, width[:, 0]) ** 2
        line = np.average(centers[:, 0], weights=weights)
        line = np.clip(line, low[g, 0].max() + 0.002, high[g, 0].min() - 0.002)
        ends = g[[np.argmin(low[g, 1]), np.argmax(high[g, 1])]]
        a, b = low[g, 1].min(), high[g, 1].max()
        gap = max(0.0, b - a - width[:, 1].sum())
        span = b - a - gap
        palm_offset = 0.5 * (a + b)
        load = np.minimum(load_limit, 1.2 * size[ids])
        low_height = high[ends, 2]
        z = model.radius[model.pads[ids]] + 0.0015
        z += np.clip((low_height - 0.018) * 0.11, -0.0015, 0.002)
        if len(low) >= 4:
            z = np.maximum(z, 0.46 * low_height)
        opened[ids, 0] = line
        opened[ids, 1] = palm_offset + side * (0.5 * (b - a) + size[ids] + 0.006)
        opened[ids, 2] = z
        closed[ids, 0] = line
        closed[ids, 1] = palm_offset + side * (0.5 * span + size[ids] - load)
        closed[ids, 2] = z
    return opened, closed


def line_clamp(model, clouds, center, basis):
    """Gather a line of objects with opposed end stops and two side guards."""
    x = basis[:, 1]
    if x @ (center - np.array(model.arm.base.xyz_m)) < 0.0:
        x = -x
    for s in (1.0, -1.0):
        mat = np.column_stack([s * x, -s * basis[:, 0] * np.sign(x @ basis[:, 1]), basis[:, 2]])
        local = [(p - center) @ mat for p in clouds]
        lo = np.array([p.min(0) for p in local])
        hi = np.array([p.max(0) for p in local])
        mid = 0.5 * (lo + hi)
        idx = np.argsort(mid[:, 1])
        width = hi - lo
        if np.ptp(mid[:, 0]) > 0.015:
            continue
        opened = np.tile([-0.068, 0.071, max(0.065, hi[:, 2].max() + 0.03)], (len(model.pads), 1))
        closed = opened.copy()
        for i, k in ((1, 0), (-1, 2)):
            j = idx[k]
            side = float(k - 1)
            opened[i] = [mid[j, 0], mid[j, 1] + side * (0.5 * width[j, 1] + 0.013), 0.018]
            closed[i] = [mid[j, 0], np.mean(mid[:, 1]) + side * (0.5 * width[:, 1].sum() + 0.005), 0.018]
        j = idx[1]
        for i, side in ((2, 1.0), (3, -1.0)):
            opened[i] = [mid[j, 0] + side * (0.5 * width[j, 0] + 0.015), mid[j, 1] + side * 0.007, 0.018]
            closed[i] = [mid[j, 0] + side * (0.5 * width[j, 0] + 0.005), mid[j, 1] + side * 0.003, 0.018]
        yield "rail", mat, (opened, closed), True


def line_enclosure(model, clouds, center, basis):
    """Center a single pad on the narrow end and put the isolated digit on the wide end."""
    means = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    order = np.argsort(means @ basis[:, 0])
    axis = means[order[-1]] - means[order[0]]
    axis[2] = 0.0
    if np.linalg.norm(axis) < 1e-6:
        return
    axis /= np.linalg.norm(axis)
    side = np.cross([0.0, 0.0, 1.0], axis)
    if np.ptp(means @ side) > 0.022:
        return
    # Ignore roundoff when the two ends have the same projected width.
    if np.ptp(clouds[order[-1]] @ side) + 1e-8 < np.ptp(clouds[order[0]] @ side):
        axis = -axis
        side = -side
    for turn in (1.0, -1.0):
        mat = np.column_stack([-axis * turn, -side * turn, [0.0, 0.0, 1.0]])
        clouds1 = [(p - center) @ mat for p in clouds]
        clouds1.sort(key=lambda p: 0.5 * (p[:, 0].min() + p[:, 0].max()))
        low = np.array([p.min(0) for p in clouds1])
        high = np.array([p.max(0) for p in clouds1])
        mid = 0.5 * (low + high)
        dims = high - low
        lo, hi = low[:, 0].min(), high[:, 0].max()
        width = min(hi - lo, dims[:, 0].sum())
        gap = hi - lo - width
        sizes = model.spacing
        if high[:, 2].min() >= 0.75 * high[:, 2].max() and high[:, 2].max() > 0.070:
            # Tall, level row. Two central fingertips brace the far end high up,
            # while the outside pads resist sideways roll at a lower height.
            poses = []
            for spread in (True, False):
                lead = 0.029 if spread else 0.004 - 0.5 * gap
                pts = [[lo - lead, mid[0, 1], 0.65 * high[0, 2]]]
                for lane in (-1.5, -0.5, 0.5, 1.5):
                    if abs(lane) < 1.0:
                        u = hi + (0.026 if spread else -0.5 * gap)
                        pts.append([u, mid[2, 1] + sizes * lane, 0.65 * high[-1, 2]])
                    else:
                        span = 0.5 * dims[1, 1] + (0.024 if spread else 0.0)
                        pts.append([mid[1, 0], mid[1, 1] + np.sign(lane) * span, 0.30 * high[1, 2]])
                poses.append(np.array(pts))
            yield "shelf", mat, poses, None
            continue
        narrow = dims[-1, 1] < 0.75 * sizes
        brace = dims[-1, 1] > sizes or high[:, 2].max() > 0.038
        thin = brace and dims[-1, 0] < 0.5 * sizes
        single = high[:, 2].max() > 0.038 and not thin and dims[-1, 1] < 1.25 * sizes
        bias = (
            -min(0.010, 0.55 * sizes)
            if single
            else 0.0
            if brace
            else min(0.010, 0.5 * sizes) * (1.0 if narrow else -1.0)
        )
        lanes = (np.arange(len(model.pads) - 1) - 0.5 * (len(model.pads) - 2)) * sizes + bias
        y = np.r_[mid[0, 1], mid[-1, 1] + lanes]
        guards = 1 + np.flatnonzero(np.abs(lanes) > dims[-1, 1] / 2 + 0.005)
        direction = model.sign
        opened = np.column_stack(
            (np.where(direction > 0, hi + 0.014, lo - 0.014), y, np.full(len(y), 0.006))
        )
        closed = opened.copy()
        preload = 0.002 if narrow else 0.005
        backing = 0.004 if narrow else 0.005
        margin = 0.004
        if brace:
            preload, backing = (-0.005, 0.011) if thin else (0.001, 0.001)
            margin = 0.005 if thin else 0.006
        if single:
            preload, backing, margin = 0.005, 0.007, 0.003
        fraction = 0.0 if thin else 0.5
        closed[:, 0] = np.where(
            direction > 0, hi - fraction * gap - preload, lo + (1.0 - fraction) * gap + backing
        )
        closed[:, 2] = 0.005
        closed[guards, 0] = mid[1, 0] + (0.004 + 0.35 * gap if thin else 0.0)
        closed[guards, 1] = mid[1, 1] + np.sign(y[guards]) * (0.5 * dims[1, 1] + margin)
        closed[guards, 2] = 0.009 if narrow else 0.008
        opened[guards, 0] = mid[1, 0] + 0.005
        opened[guards, 1] = mid[1, 1] + np.sign(y[guards]) * (0.5 * dims[1, 1] + 0.018)
        opened[guards, 2] = 0.010
        if thin:
            opened[1:, 2] = 0.005
            opened[2:4, 0] = hi + 0.009
            closed[2:4, 2] = 0.004
        if narrow and dims[0, 1] < 0.75 * sizes:
            # Both slender ends can roll out under a two-sided preload.
            # Keep a passive thumb stop and take up only the free space in the row.
            closed[0, 0] = lo - 0.006
            closed[1 + np.argmin(np.abs(lanes)), 0] = hi - gap
            closed[0, 2] = 0.006
        yield "brace" if brace else "line", mat, (opened, closed), None


def high_contacts(model, clouds, center, basis):
    """Approach tall cylinders broadside, leaving the palm above the highest rim."""
    base = np.array(model.arm.base.xyz_m)
    middle = np.array([0.5 * (p.max(0) + p.min(0)) for p in clouds])
    x = middle[-1] - middle[0]
    x[2] = 0.0
    if np.linalg.norm(x) < 1e-6:
        return
    x /= np.linalg.norm(x)
    if (center - base) @ x < 0.0:
        x = -x
    y = np.cross([0.0, 0.0, 1.0], x)
    for sign in (1.0, -1.0):
        mat = np.column_stack([y * sign, -x * sign, basis[:, 2]])
        local = [(p - center) @ mat for p in clouds]
        low = np.array([p.min(0) for p in local])
        high = np.array([p.max(0) for p in local])
        mid = 0.5 * (low + high)
        opened, closed = wall(local, model)
        lane = opened[1:, 1]
        idx = abs(lane[:, None] - mid[:, 1]).argmin(1)
        opened[1:, 0] = high[idx, 0] + 0.021
        closed[1:, 0] = high[idx, 0] + 0.006
        opened[0, 0] = low[:, 0].min() - 0.021
        closed[0, 0] = low[:, 0].max() - 0.004
        seam = 0.5 * (high[np.argmin(mid[:, 1]), 1] + low[np.argmax(mid[:, 1]), 1])
        for goal in (opened, closed):
            goal[0, 1] = seam
            goal[0, 2] = max(0.025, high[:, 2].min() * 0.58)
            goal[1:, 2] = np.maximum(0.025, high[idx, 2] * 0.43)
        yield "upright", mat, (opened, closed), None


def separate_pairs(model, clouds, center, basis, missed=None):
    """Reach two separate short cross sections on a wide, staggered pair."""
    base = np.array(model.arm.base.xyz_m)
    shapes = []
    for p in clouds:
        _, frame = axes([p], 0.0)
        shapes.append(frame[:, 0])
    candidates = []
    for x in shapes + [basis[:, 0], basis[:, 1]]:
        for sign in (1.0, -1.0):
            u = x * sign
            v = np.cross([0.0, 0.0, 1.0], u)
            mat = np.column_stack([u, v, basis[:, 2]])
            local = [(p - center) @ mat for p in clouds]
            lo = np.array([p.min(0) for p in local])
            hi = np.array([p.max(0) for p in local])
            mid = 0.5 * (lo + hi)
            width = hi - lo
            dx, dy = abs(mid[0, :2] - mid[1, :2])
            if dx < 0.020:
                continue
            approach = np.dot(u, (center - base) / np.linalg.norm(center - base))
            score = 0.45 * abs(dx - 0.046) + 0.40 * width[:, 1].sum() + 0.28 * dy - 0.013 * approach
            candidates.append((score, mat, local, lo, hi, mid, width))
    for _, mat, local, lo, hi, mid, width in sorted(candidates, key=lambda x: x[0])[:3]:
        slots = []
        for i in range(2):
            j = 1 - i
            x = mid[i, 0] + np.sign(mid[j, 0] - mid[i, 0]) * min(
                0.04 * width[i, 0], 0.34 * max(0.0, abs(mid[j, 0] - mid[i, 0]) - 0.042)
            )
            band = local[i][abs(local[i][:, 0] - x) < 0.010]
            if len(band) < 4:
                band = local[i]
            edges = (band[:, 1].min(), band[:, 1].max())
            if missed is not None and missed[i]:
                # A sparse or diagonal mesh can have most of its width
                # away from the pinch line. Aim at the local cross section.
                limits = section(local[i], x)
                if limits[1] - limits[0] > 0.004:
                    edges = limits
            for s, e in zip((-1.0, 1.0), edges):
                slots.append((e, x, s, i))
        slots.sort()
        opened = np.tile([-0.06, 0.067, 0.080], (len(model.pads), 1))
        closed = opened.copy()
        for k, (edge, x, side, i) in enumerate(slots, 1):
            rad = model.pad_size[k]
            z = model.radius[model.pads[k]] + 0.001
            extra = 0.005 if missed is not None and missed[i] else 0.
            opened[k] = [x, edge + side * (rad + 0.004 + extra), z]
            closed[k] = [x, edge + side * (rad - 0.008 - extra), z - extra]
        yield "paired" if missed is None else "regrip", mat, (opened, closed), True


def offset_pair(model, clouds, center, basis):
    """Place one distal clamp on each part using differential finger flexion."""
    sizes = np.array([np.ptp(p[:, :2], axis=0).max() for p in clouds])
    far = np.argmax(sizes)
    _, frame = axes([clouds[far]], 0.0)
    for turn in (1.0, -1.0):
        u = frame[:, 1] * turn
        v = np.cross([0.0, 0.0, 1.0], u)
        mat = np.column_stack([u, v, basis[:, 2]])
        coords = [(p - center) @ mat for p in clouds]
        coords.sort(key=lambda p: p[:, 1].min() + p[:, 1].max())
        low = np.array([p.min(0) for p in coords])
        high = np.array([p.max(0) for p in coords])
        mid = 0.5 * (low + high)
        width = high - low
        if np.ptp(mid[:, 1]) < 0.028:
            continue
        rear = np.argmin(mid[:, 0])
        toward_rear = np.sign(mid[rear, 1] - mid[1 - rear, 1])
        lanes = model.spacing * np.arange(-1.5, 2.0)
        lanes += np.average(mid[:, 1], weights=1.0 / width[:, 1]) + toward_rear * 0.007
        poses = []
        for opened in (True, False):
            pts = [
                [low[rear, 0] - (0.017 if opened else -0.009), mid[rear, 1] + toward_rear * 0.009, 0.018]
            ]
            for j, y in enumerate(lanes):
                i = j // 2
                outside = j in (0, 3)
                side = 1.0 if i == rear or outside else -1.0
                band = coords[i][abs(coords[i][:, 1] - y) < 0.006]
                if len(band) < 3:
                    band = coords[i]
                edge = band[:, 0].max() if side > 0 else band[:, 0].min()
                margin = (0.014 if side > 0 else 0.018) if opened else (-0.009 if side > 0 else 0.001)
                if i == rear:
                    margin = 0.012 if opened else -0.005
                pts.append([edge + side * margin, y, 0.018 if i == rear else 0.009])
            poses.append(np.array(pts))
        yield "offset", mat, poses, None


def triangular_groups(model, clouds, center, base):
    """Pinch a single object beside a two-part column through the centers of both parts."""
    points = np.array([0.5 * (p.max(0) + p.min(0)) - center for p in clouds])
    options = []
    for k in range(3):
        i, j = [h for h in range(3) if h != k]
        v = points[j] - points[i]
        v[2] = 0.0
        distance = np.linalg.norm(v)
        if distance < 0.005:
            continue
        v /= distance
        u = np.cross(v, [0.0, 0.0, 1.0])
        if u @ (center - base) < 0.0:
            u = -u
            v = -v
        lateral = (points[k] - points[i]) @ u
        if abs(lateral) < 0.026:
            continue
        mat = np.column_stack([u, v, [0.0, 0.0, 1.0]])
        local = [(p - center) @ mat for p in clouds]
        lo = np.array([p.min(0) for p in local])
        hi = np.array([p.max(0) for p in local])
        groups = [np.array([k]), np.array([i, j])]
        if lateral < 0.0:
            groups.reverse()
        widths = hi - lo
        gap = abs(lateral) - 0.5 * (widths[k, 0] + min(widths[i, 0], widths[j, 0]))
        pitch = model.spacing
        score = abs(distance - 2.5 * pitch) + abs(abs(lateral) - 1.75 * pitch) + 0.25 * max(0.0, -gap)
        options.append((score, mat, lo, hi, groups))
    for _, mat, lo, hi, groups in sorted(options, key=lambda e: e[0]):
        yield mat, lo, hi, groups


def rim_grasp(model, clouds, center, forward, retry, narrow):
    """Squeeze along the line of centers with the thumb on the near side."""
    mid = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    axis = mid[1] - mid[0]
    axis[2] = 0.
    length = np.linalg.norm(axis)
    if length < 0.005:
        return
    axis /= length
    up = np.array([0., 0., 1.])
    mat = np.column_stack((axis, np.cross(up, axis), up))
    if mat[:, 0] @ forward < 0.:
        mat = mat * [-1., -1., 1.]
    opened, closed = wall([(p - center) @ mat for p in clouds], model)
    # A narrow pair can buckle sideways under compression. Widen the
    # approach and reduce the inward travel of the fingertips at closure.
    opened[:, 0] += (0.009 if narrow else 0.006) * model.sign
    closed[:, 0] -= (0.006 if narrow else 0.009) * model.sign
    closed[1:, 1] *= 0.8
    # Vary the wrist angle while preserving the contact line in world space.
    angles = (0.16, -0.16, 0., 0.32, -0.32) if narrow else (0., 0.29, -0.29, 0.14, -0.14)
    angle = angles[retry % len(angles)]
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    yield "spread" if narrow else "rim", mat @ turn, (opened @ turn, closed @ turn), None


def cradle(model, clouds, center, basis):
    """Brace a compact pair against the isolated digit, with two guards by the seam."""
    depth, height, advance = 0.005, 0.30, 0.006
    points = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    axis = points[1] - points[0]
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    if points[0, 2] >= points[1, 2]:
        axis = -axis
    mat = np.column_stack((axis, np.cross([0.0, 0.0, 1.0], axis), basis[:, 2]))
    local = [(p - center) @ mat for p in clouds]
    local.sort(key=lambda c: c[:, 0].mean())
    lo = np.array([p.min(0) for p in local])
    hi = np.array([p.max(0) for p in local])
    gap = max(0.0, lo[1, 0] - hi[0, 0])
    opened, closed = wall(local, model)
    z = np.clip(height * hi[:, 2], 0.0055, 0.023)
    for open_, goal in ((True, opened), (False, closed)):
        goal[0, 0] = lo[0, 0] - (0.017 if open_ else -depth - 0.5 * gap)
        goal[0, 2] = z[0] + 0.001 * open_
        goal[1:, 0] = hi[1, 0] + (0.017 if open_ else -depth - 0.5 * gap)
        goal[1:, 2] = z[1] + 0.001 * open_
        for k, sign in ((1, -1.0), (-1, 1.0)):
            y = 0.5 * (hi[:, 1].max() - lo[:, 1].min())
            goal[k, 1] = sign * (y + (0.017 if open_ else 0.005))
            goal[k, 0] = 0.5 * (hi[0, 0] + lo[1, 0]) + advance + (0.016 if open_ else 0.0)
            goal[k, 2] = 0.011 if open_ else 0.009
    yield "cradle", mat, (opened, closed), None


def split_row(model, clouds, center, basis):
    """Oppose two independent pairs when the largest gap admits two pads."""
    means = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    ix = np.argsort(means @ basis[:, 0])
    y = means[ix[-1]] - means[ix[0]]
    y[2] = 0.0
    if np.linalg.norm(y) < 1e-6:
        return
    y /= np.linalg.norm(y)
    if y[1] < 0.0:
        y = -y
    x = np.cross(y, [0.0, 0.0, 1.0])
    mat = np.column_stack((x, y, basis[:, 2]))
    local = [(p - center) @ mat for p in clouds]
    low = np.array([p.min(0) for p in local])
    high = np.array([p.max(0) for p in local])
    idx = np.argsort(low[:, 1] + high[:, 1])
    gaps = low[idx[1:], 1] - high[idx[:-1], 1]
    if gaps.max() < 1.7 * np.median(model.pad_size) or np.ptp(means @ x) > model.spacing:
        return
    groups = np.split(idx, [1 + gaps.argmax()])
    lo = np.array([low[g].min(0) for g in groups])
    hi = np.array([high[g].max(0) for g in groups])
    op, cl = _row_contacts(model, lo, hi)
    for k, gp in enumerate(groups):
        gap = max(0.0, hi[k, 1] - lo[k, 1] - np.sum(high[gp, 1] - low[gp, 1]))
        sl = slice(1 + k * 2, 3 + k * 2)
        cl[sl, 1] -= np.array([-1.0, 1.0]) * (0.5 * gap + 0.001)

    yield "bridge", mat, (op, cl), False


def perimeter(model, clouds, center, basis, base):
    """Keep the outside digits beyond both corners until the pads have descended."""
    flexible = model.abduction > model.spacing
    press = min(0.095, 1.1 * np.median(model.pad_size) / max(0.01, np.ptp(np.vstack(clouds) @ basis[:, 0])))
    for i in (0, 1) if flexible else (1, 0):
        x = basis[:, i]
        if x @ (center - base) < 0.0:
            x = -x
        for direction in (1.0, -1.0):
            u = x * direction
            mat = np.column_stack((u, np.cross([0.0, 0.0, 1.0], u), basis[:, 2]))
            local = [(p - center) @ mat for p in clouds]
            lo = np.array([p.min(0) for p in local])
            hi = np.array([p.max(0) for p in local])
            mid = 0.5 * (lo + hi)
            a, b = lo[:, 0].min(), hi[:, 0].max()
            left, right = lo[:, 1].min(), hi[:, 1].max()
            axis = 0.5 * (left + right)
            span = b - a
            rear = _rear_line(mid)
            # Two separated end pieces can leave the mean contact over air.
            # Back the lane with the largest vertical lever arm in that case.
            end = lo[:, 0] <= a + model.pad_size[0]
            bias = 0.0
            if not np.any(end & (lo[:, 1] <= rear) & (hi[:, 1] >= rear)):
                primary = mid[np.argmax(hi[:, 2]), 1]
                contact = mid[end, 1]
                if contact.size:
                    lane = contact[np.argmin(abs(contact - primary))]
                    rear += np.clip(lane - rear, -0.018, 0.018)
                    bias = min(0.006, model.pad_size[0])
            z = np.clip(0.47 * np.median(hi[:, 2]), 0.006, 0.015)
            size = model.pad_size
            goals = []
            for op in (True, False):
                load = 0.020 if op else -press * span
                corner = 0.020 if op else -press * (right - left)
                points = [[a - load, rear, z]]
                for j, side in enumerate(np.linspace(-1.0, 1.0, len(size) - 1), 1):
                    if abs(side) > 0.8:
                        xy = [
                            0.5 * (a + b) + (0.26 if op else 0.035) * span,
                            axis + side * (0.5 * (right - left) + corner),
                        ]
                    else:
                        xy = [b + load, axis + side * 0.5 * (right - left)]
                    points.append([*xy, z])
                if not op:
                    points[0][0] += bias
                goals.append(np.array(points))
            yield "dome", mat, goals, None


def staggered_columns(model, clouds, center, basis):
    """With little finger spread, yaw the wrist so alternate pads straddle each column."""
    x = basis[:, 0]
    midpoints = np.array([0.5 * (c.min(0) + c.max(0)) for c in clouds])
    ends = np.argsort(midpoints @ x)[[0, -1]]
    # Put the isolated pad at the shorter end and keep the high side clear on descent.
    if midpoints[ends[0], 2] > midpoints[ends[1], 2]:
        x = -x
    mat = np.column_stack([x, np.cross([0.0, 0.0, 1.0], x), basis[:, 2]])
    local = sorted([(p - center) @ mat for p in clouds], key=lambda p: p[:, 0].mean())
    lo = np.array([p.min(0) for p in local])
    hi = np.array([p.max(0) for p in local])
    mid = 0.5 * (lo + hi)
    width = hi - lo
    if np.ptp(mid[:, 1]) > model.spacing or hi[:, 2].min() < 1.5 * model.spacing:
        return
    if hi[0, 2] > 0.75 * hi[:, 2].max():
        return
    gap = max(0.0, lo[1, 0] - hi[0, 0])
    z = 0.44 * hi[:, 2]
    poses = []
    for spread in (True, False):
        lead = 0.015 if spread else -gap - 0.019
        pts = [[lo[0, 0] - lead, mid[0, 1] - 0.010, z[0]]]
        for k, side in [(2, -1.0), (1, -1.0), (2, 1.0), (1, 1.0)]:
            margin = (0.024 if k == 2 else 0.018) if spread else (0.004 if k == 2 else 0.003)
            u = mid[k, 0] + (0.005 if k == 2 else 0.0)
            v = mid[k, 1] + side * (width[k, 1] * 0.5 + margin)
            if spread and k == 1:
                v -= 0.004
            pts.append([u, v, z[k]])
        poses.append(np.array(pts))
    yield "alternate", mat, poses, None


def stepped_row(model, clouds, center, basis):
    """Use two pairs at different heights and feed the small end into the nearer pair."""
    x = basis[:, 0]
    midpoints = np.array([0.5 * (c.min(0) + c.max(0)) for c in clouds])
    tops = np.array([p[:, 2].max() - center[2] for p in clouds])
    stepped = tops.max() >= 3 * np.median(tops)
    if stepped:
        direction = midpoints[np.argmax(midpoints[:, 2])] - center
    else:
        if tops.min() < 1.7 * model.spacing:
            return
        direction = np.cross(basis[:, 2], center - np.array(model.arm.base.xyz_m))
    if direction @ x < 0.0:
        x = -x
    mat = np.column_stack([x, np.cross([0.0, 0.0, 1.0], x), basis[:, 2]])
    local = sorted([(p - center) @ mat for p in clouds], key=lambda p: p[:, 0].mean())
    lo = np.array([p.min(0) for p in local])
    hi = np.array([p.max(0) for p in local])
    mid = 0.5 * (lo + hi)
    width = hi - lo
    if np.ptp(mid[:, 1]) > model.spacing or (stepped and hi[2, 2] < 3 * max(hi[:2, 2])):
        return
    gap = max(0.0, lo[1, 0] - hi[0, 0])
    # A narrow terminal part needs less lateral clearance. Feed the nearer pair
    # toward the isolated pad so the end part cannot lose its longitudinal support.
    if stepped and width[0, 1] > width[0, 0]:
        # A broad, short end can rotate across the nearer pair instead of feeding between them.
        return
    if stepped:
        z = [0.0125, 0.011, 0.32 * hi[2, 2]]
        margins = (0.006, -0.002)
        lead_in, offset, shift = 0.013, 0.004, 0.004
    elif width[2, 1] < model.spacing or hi[:, 2].min() < 0.75 * hi[:, 2].max():
        z = 0.45 * hi[:, 2]
        margins = (0.004, 0.003)
        lead_in, offset, shift = 0.005, 0.0, 0.005
    else:
        z = 0.53 * hi[:, 2]
        margins = (0.005, 0.008)
        lead_in, offset, shift = -0.008, 0.0, 0.0
    poses = []
    for spread in (True, False):
        lead = 0.015 if spread else -gap - lead_in
        pts = [[lo[0, 0] - lead, mid[0, 1] + offset, z[0]]]
        # The outer pair meets the nearer part. The two inside pads reach past it.
        for k, side in [(1, -1.0), (2, -1.0), (2, 1.0), (1, 1.0)]:
            margin = (0.024 if k == 2 else 0.018) if spread else margins[k - 1]
            u = mid[k, 0]
            if not spread and k == 1:
                u -= shift
            v = mid[k, 1] + side * (width[k, 1] * 0.5 + margin)
            pts.append([u, v, z[k]])
        poses.append(np.array(pts))
    yield "stepped" if stepped else "columns", mat, poses, None


def staggered_cradle(model, clouds, center, basis):
    """Pack the offset object between two opposed end pieces with a second, shorter stroke."""
    means = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    dist = np.linalg.norm(means[:, None, :2] - means[None, :, :2], axis=2)
    i, j = np.unravel_index(dist.argmax(), dist.shape)
    if dist[i, j] < 1e-6:
        return
    k = 3 - i - j
    x = means[j] - means[i]
    x[2] = 0.0
    x /= np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    lateral = (means[k] - means[i]) @ y
    if abs(lateral) < 1.25 * model.spacing:
        return
    if lateral > 0.0:
        x, y = -x, -y
        i, j = j, i
    mat = np.column_stack((x, y, basis[:, 2]))
    local = [(p - center) @ mat for p in clouds]
    lo = np.array([p.min(0) for p in local])
    hi = np.array([p.max(0) for p in local])
    mid = 0.5 * (lo + hi)
    gap = max(0.0, lo[j, 0] - hi[i, 0])
    lanes = mid[i, 1] - (-0.007 + model.spacing * (2.0 - np.arange(len(model.pads) - 1)))
    poses = []
    for spread in (True, False):
        margin = 0.016 if spread else -0.003 - 0.5 * gap
        pts = [[lo[i, 0] - margin, mid[i, 1], 0.006]]
        for n, u in enumerate(lanes):
            if n == 0:
                # Travel from the exposed edge to the seam while the end stops close.
                touch = hi[k, 0] + (0.013 if spread else -0.020)
                pts.append([touch, u, 0.007])
            elif n == len(lanes) - 1:
                pts.append([0.5 * (mid[i, 0] + mid[j, 0]), u, 0.009])
            else:
                pts.append([hi[j, 0] + margin, u, 0.006])
        poses.append(np.array(pts))
    yield "cradle", mat, poses, None


def basket(model, clouds, center, basis):
    """Use outer pads as end stops and the thumb opposite two inside pads."""
    x = basis[:, 1]
    if x @ (center - np.array(model.arm.base.xyz_m)) < 0.0:
        x = -x
    mat = np.column_stack([x, np.cross([0.0, 0.0, 1.0], x), basis[:, 2]])
    local = [(p - center) @ mat for p in clouds]
    local.sort(key=lambda p: p[:, 1].max() + p[:, 1].min())
    lo = np.array([p.min(0) for p in local])
    hi = np.array([p.max(0) for p in local])
    mid = 0.5 * (lo + hi)
    width = hi - lo
    if min(width[0, 0], width[2, 0]) > 1.25 * model.spacing:
        return
    a, b = lo[:, 1].min(), hi[:, 1].max()
    gap = max(0.0, b - a - width[:, 1].sum())
    poses = []
    for open_ in (True, False):
        pts = []
        margin = 0.016 if open_ else 0.001
        z = np.maximum(0.015, 0.5 * hi[:, 2])
        pts.append([lo[1, 0] - margin, mid[1, 1] + 0.004, z[1] + 0.005])
        for pos in range(4):
            s = -1.0 if pos < 2 else 1.0
            k = 0 if pos < 2 else 2
            if pos in (0, 3):
                x0 = mid[k, 0] - 0.0025
                y = (a if s < 0 else b) + s * (margin if open_ else margin - gap * 0.50 + 0.001)
                pts.append([x0, y, z[k]])
            else:
                frac = 0.55
                y = (1 - frac) * mid[1, 1] + frac * mid[k, 1] - s * (0.0 if open_ else gap * 0.5 * frac)
                edge = (1 - frac) * hi[1, 0] + frac * hi[k, 0]
                pts.append([edge + margin, y, z[1]])
        poses.append(np.array(pts))
    yield "basket", mat, poses, False


def _enclosures(model, clouds, center, basis):
    """Fit the complete bank to either side of each oriented footprint axis."""
    base = np.array(model.arm.base.xyz_m)
    sign = 1.0 if (center - base) @ basis[:, 0] > 0 else -1.0
    for axis in (sign * basis[:, 0], -sign * basis[:, 0], basis[:, 1], -basis[:, 1]):
        mat = np.array([[axis[0], -axis[1], 0.0], [axis[1], axis[0], 0.0], [0.0, 0.0, 1.0]])
        local = [(p - center) @ mat for p in clouds]
        yield "cage", mat, wall(local, model), None


def plans(model, clouds, center, basis, lowest_center):
    """Rank closure families by footprint and attainable lateral motion of the pads."""
    base = np.array(model.arm.base.xyz_m)
    top = max(p[:, 2].max() for p in clouds) - center[2]
    footprint = np.ptp(np.vstack(clouds) @ basis[:, 0])
    heights = np.array([p[:, 2].max() - center[2] for p in clouds])
    wide = footprint > model.abduction + model.spacing
    # Two lateral lanes consume two separate contacts apiece. Fall back
    # to a shared opposing surface if the available pads cannot cover them.
    lanes = min(2, len(clouds))
    if len(model.pads[1:]) < 2 * lanes:
        if len(clouds) > 2:
            yield from perimeter(model, clouds, center, basis, base)
        yield from _enclosures(model, clouds, center, basis)
        return
    if model.abduction > model.spacing and footprint < model.abduction + 2.5 * model.spacing:
        if (len(clouds) >= 5 or len(clouds) == 3) and top <= 2.5 * model.spacing:
            yield from row_cage(model, clouds, center, basis)
    if len(clouds) >= 4 and model.abduction > model.spacing:
        # Low, aligned parts need contact near the table. Reserve the wider
        # perimeter grasp for clusters that cannot fit between the spread pads.
        if top <= 2 * model.spacing and not wide:
            for mat, lo, hi, groups in columns(clouds, center, base):
                if 2 * len(groups) > len(model.pads) - 1:
                    break
                goals = gather(model, [(p - center) @ mat for p in clouds], groups)
                if goals is not None:
                    yield "gather", mat, goals, True
        elif wide and top < 4 * model.spacing:
            order = np.argsort([np.linalg.norm(np.ptp(p[:, :2], axis=0)) for p in clouds])[::-1]
            longest = clouds[order[0]]
            _, frame = axes([longest], center[2])
            length, width = np.ptp(longest @ frame, axis=0)[:2]
            if length > 2.0 * width and length > model.abduction:
                yield from backstop(model, [clouds[i] for i in order], center, frame[:, 0])
            yield from perimeter(model, clouds, center, basis, base)
    if len(clouds) >= 4 and model.abduction > model.spacing and top > 0.075:
        for mat, lo, hi, groups in columns(clouds, center, base):
            if top > 4.5 * np.median(heights):
                yield "steep", mat, rails(model, lo, hi, groups, 0.005), True
            elif len(clouds) == 4:
                yield "grid", mat, rails(model, lo, hi, groups), True
    if (
        len(clouds) == 4
        and model.abduction > model.spacing
        and footprint < 0.125
        and 2 * model.spacing < top < 0.075
    ):
        for grid, _, _, _ in columns(clouds, center, base):
            mat = np.column_stack((grid[:, 1], -grid[:, 0], basis[:, 2]))
            local = [(p - center) @ mat for p in clouds]
            low = np.array([p.min(0) for p in local])
            high = np.array([p.max(0) for p in local])
            order = np.argsort((low + high)[:, 0])
            groups = [order[2:], order[:2]]
            op, cl = rails(model, low, high, groups, 0.007)
            cl[1:, 1] *= 0.93
            yield "cross", mat, (op, cl), True
    if (
        len(clouds) >= 4
        and not (wide and model.abduction > model.spacing)
        and 0.026 < top < 4.0 * model.spacing
        and (
            footprint > 0.125
            or (
                lowest_center < 0.005 and top > 2.0 * np.median([p[:, 2].max() - center[2] for p in clouds])
            )
        )
    ):
        yield from perimeter(model, clouds, center, basis, base)
    if len(clouds) == 3 and model.abduction <= model.spacing and footprint < 0.150:
        if top > 0.070:
            if np.min(heights) >= 0.75 * top:
                yield from line_enclosure(model, clouds, center, basis)
            yield from staggered_columns(model, clouds, center, basis)
        yield from staggered_cradle(model, clouds, center, basis)
    if len(clouds) == 3 and model.abduction > model.spacing:
        for mat, lo, hi, groups in triangular_groups(model, clouds, center, base):
            yield "tripod", mat, rails(model, lo, hi, groups, 0.006), True
        yield from split_row(model, clouds, center, basis)
        if top > 0.070 and np.min(heights) > 0.0:
            yield from stepped_row(model, clouds, center, basis)
        if 0.038 < top < 0.070:
            yield from basket(model, clouds, center, basis)
    if len(clouds) == 3 and 0.038 <= top < 0.068 and model.abduction <= model.spacing:
        yield from line_enclosure(model, clouds, center, basis)
    if len(clouds) == 2 and model.abduction > model.spacing and footprint < 0.134:
        uneven = top > 3.0 * min(heights)
        if top < 0.023 or uneven:
            try:
                frames = [axes([p], center[2])[1] for p in clouds]
            except (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError):
                frames = [basis for _ in clouds]
            # Crossed, flat parts can take independent short-axis pinches.
            # Otherwise the taller part needs room behind the lower lane.
            if uneven or abs(frames[0][:, 0] @ frames[1][:, 0]) > 0.30:
                yield from level_pairs(model, clouds, center, frames)
            else:
                yield from cross_pinch(model, clouds, center, frames)
    if len(clouds) == 2 and top < 0.055 and footprint < 0.120:
        u = np.array([0.5 * (p.min(0) + p.max(0)) - center for p in clouds])
        axis = u[1, :2] - u[0, :2]
        axis /= max(1e-6, np.linalg.norm(axis))
        span = min(np.ptp(p[:, :2] @ axis) for p in clouds)
        if span > 0.016:
            if model.abduction > model.spacing:
                x = u[1] - u[0]
                x[2] = 0.0
                x /= np.linalg.norm(x)
                if x[1] < 0.0:
                    x = -x
                y = x
                transverse = np.cross(y, [0.0, 0.0, 1.0])
                row = np.column_stack((transverse, y, basis[:, 2]))
                local = [(p - center) @ row for p in clouds]
                low = np.array([p.min(0) for p in local])
                high = np.array([p.max(0) for p in local])
                gap = low[:, 1].max() - high[:, 1].min()
                if gap > 2.5 * np.median(model.pad_size):
                    op, cl = _row_contacts(model, low, high)
                    cl[1 : 1 + 2 * len(low), 1] -= np.tile([-1.0, 1.0], len(low)) * 0.003
                    yield "inner", row, (op, cl), False
                x = -x
                mat = np.column_stack((x, np.cross([0.0, 0.0, 1.0], x), basis[:, 2]))
                local = [(p - center) @ mat for p in clouds]
                lo = np.array([p.min(0) for p in local])
                hi = np.array([p.max(0) for p in local])
                groups = [np.array([k]) for k in np.argsort(lo[:, 0])[::-1]]
                opened, closed = rails(model, lo, hi, groups, 0.006)
                # An oblique rod may fill less than half its bounding box at
                # the contact line. Close on its local section in that case.
                for lane, group in enumerate(groups):
                    i = group[0]
                    line = closed[1 + lane, 0]
                    edges = np.array(section(local[i], line))
                    width = edges[1] - edges[0]
                    if 0.004 < width < 0.70 * (hi[i, 1] - lo[i, 1]):
                        ids = np.array([1 + lane, 1 + lane + len(groups)])
                        sign = np.array([-1., 1.])
                        opened[ids, 1] = edges + sign * (model.pad_size[ids] + 0.009)
                        closed[ids, 1] = edges + sign * (model.pad_size[ids] - 0.008)
                yield "tripod", mat, (opened, closed), True
            else:
                yield from cradle(model, clouds, center, basis)
    if len(clouds) == 2 and top > 0.100:
        if model.abduction > model.spacing:
            means = np.array([0.5 * (p.max(0) + p.min(0)) for p in clouds])
            x = means[1] - means[0]
            x[2] = 0.0
            x /= max(1e-8, np.linalg.norm(x))
            if x[1] < 0.0:
                x = -x
            y = np.cross([0.0, 0.0, 1.0], x)
            mat = np.column_stack((x, y, basis[:, 2]))
            local = [(p - center) @ mat for p in clouds]
            lo = np.array([p.min(0) for p in local])
            hi = np.array([p.max(0) for p in local])
            groups = [np.array([i]) for i in np.argsort(lo[:, 0])[::-1]]
            op, cl = rails(model, lo, hi, groups, 0.007)
            op[1:, 1] += 0.006 * np.sign(op[1:, 1])
            for goal in (op, cl):
                goal[1 : 1 + 2 * len(lo), 2] = np.tile(hi[np.argsort(lo[:, 0])[::-1], 2], 2) * 0.55
            yield "pillar", mat, (op, cl), True
        yield from high_contacts(model, clouds, center, basis)
    if len(clouds) == 3 and top < 0.038:
        if model.abduction > model.spacing:
            yield from line_clamp(model, clouds, center, basis)
        yield from line_enclosure(model, clouds, center, basis)
    if model.abduction > model.spacing:
        if len(clouds) == 2 and footprint > 0.120:
            yield from separate_pairs(model, clouds, center, basis)
        for mat, low, high in _row_axes(clouds, center, model):
            goals = _row_contacts(model, low, high)
            yield "lanes", mat, goals, False

        for grid, layouts in ((False, _strips), (True, _grid_axes)):
            for mat, low, high, groups in layouts(clouds, center, base, model):
                goals = (
                    rails(model, low, high, groups) if grid else _strip_contacts(model, low, high, groups)
                )
                yield "grid" if grid else "strips", mat, goals, True
        if top > 0.028:
            mid, angles = _axes(clouds)
            floor = np.array([0.0, 0.0, center[2] - mid[2]])
            for _, mat, lo, hi, index in angles[:4]:
                a, b = _contacts(model, lo, hi, index, floor[2])
                yield "radial", mat, (a - floor, b - floor), False
    if len(clouds) == 2 and footprint > 0.120:
        yield from offset_pair(model, clouds, center, basis)
    if top > 0.032 and len(clouds) <= 3:
        for poses in wrap_candidates(model, clouds, center):
            yield "wrap", np.eye(3), poses, None
    if len(clouds) > 3:
        yield from clamp_columns(model, clouds, center, base)
        basis = basis[:, [1, 0, 2]] * [-1.0, 1.0, 1.0]
    yield from _enclosures(model, clouds, center, basis)


def compression(model, clouds, center, basis, reverse=False):
    """Sweep a bank of fingertips toward a single opposing contact."""
    axis = center - np.asarray(model.arm.base.xyz_m)
    yaw = np.arctan2(axis[1], axis[0])
    cross = basis[:, 1]
    if cross @ axis < 0:
        cross = -cross
    angles = [np.arctan2(cross[1], cross[0]), yaw, yaw - 1.25, yaw + 1.25,
              yaw - 0.70, yaw + 0.70, yaw - 1.65, yaw + 1.65, yaw - 1.4, yaw + 1.4, yaw - 1.05, yaw + 1.05]
    if reverse:
        from .scoop import palm
        _, rotation = palm(model.arm, model.arm.current)
        forward = rotation @ model.basis[2]
        # Keep the current approach side for a retry. A wrist reversal
        # from just above the table can rake the pile with the knuckles.
        angles = [np.arctan2(forward[1], forward[0]) - np.pi] + angles
    for angle in angles:
        if process_time() >= model.deadline:
            return
        angle += np.pi if reverse else 0.
        c, s = np.cos(angle), np.sin(angle)
        mat = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        local = [(p - center) @ mat for p in clouds]
        a, b = wall(local, model)
        v = np.vstack(local)
        mid = 0.5 * (v[:, 1].max() + v[:, 1].min())
        # The opposing pad braces the seam. Tuck both ends of the
        # finger bank around the outer corners to prevent lateral escape.
        a[0, 1] = b[0, 1] = mid
        lane = np.linspace(-1., 1., len(a) - 1)
        span = min(np.ptp(v[:, 1]) * 0.50, model.spacing * len(lane) * 0.53)
        a[1:, 1] = mid + lane * span
        b[1:, 1] = mid + lane * span * 0.78
        a[:, 0] += 0.005 * model.sign
        b[:, 0] -= 0.011 * model.sign
        b[1:, 0] -= 0.009 * lane**2
        yield "press", mat, (a, b), None


def _pad_gaps(model, poses, clouds):
    """Estimate the closest approach of a rounded pad to each convex footprint."""
    (p0, rot, q0), (p1, _, q1) = poses
    pads = []
    for t in (0., 0.5, 1.):
        frames = model.frames(q0 + t * (q1 - q0))
        pads.append(model.pad_centers(frames) @ rot.T + p0 + t * (p1 - p0))
    pads = np.stack(pads)
    # Project onto several horizontal axes to avoid counting empty
    # corners of an oblique object's world bounding box as contact.
    angles = np.arange(8) * (np.pi / 8)
    axes = np.stack((np.cos(angles), np.sin(angles)))
    projected = pads[:, :, :2] @ axes
    gaps = []
    for cloud in clouds:
        extent = cloud[:, :2] @ axes
        side = np.maximum(extent.min(0) - projected, projected - extent.max(0))
        height = np.maximum(cloud[:, 2].min() - pads[:, :, 2], pads[:, :, 2] - cloud[:, 2].max())
        distance = np.hypot(np.maximum(0., side.max(2)), np.maximum(0., height))
        gaps.append(max(0., float((distance - model.pad_radius).min())))
    return np.array(gaps)


def plan_multi_grasp(
    spec: TaskPublicSpec,
    obs: ObservationFrame,
    targets: tuple[ObjectGeometryView, ...],
    distractors: tuple[ObjectGeometryView, ...] = (),
    debug=None,
    *, model=None, retry=0, packing=None, missed=(), history=(),
):
    """Fit a cluster grasp and test the full arm trajectory before committing."""
    if model is None:
        from .cluster_hand import ContactModel, cluster_arm
        model = ContactModel(cluster_arm(spec, obs))
    deadline = model.deadline - 0.6
    arm = model.arm
    clouds = [_cloud(t) for t in targets]
    obstacles = []
    for obj in (*distractors, *spec.fixtures):
        cloud = _cloud(obj)
        obstacles.append((cloud.min(0), cloud.max(0)))
    center, basis = axes(clouds, spec.table_height_m)
    if model.abduction > model.spacing:
        center[:2] = np.mean([0.5 * (p.min(0) + p.max(0)) for p in clouds], axis=0)[:2]
    top = max(p[:, 2].max() for p in clouds) - center[2]
    if debug:
        debug(
            "cluster",
            True,
            "footprint",
            {
                "top_mm": top * 1000,
                "actions": float(obs.remaining_budget.max_actions),
                "points": float(len(clouds[0])),
                "width_mm": float(np.ptp(np.vstack(clouds) @ basis[:, 1]) * 1000),
            },
        )
    lowest_center = min(t.pose_world.xyz_m[2] for t in targets) - spec.table_height_m

    def candidates():
        failed = np.array([obj.handle_id in missed for obj in targets])
        forward = center - np.asarray(arm.base.xyz_m)
        if retry:
            forward = wrist_pose(arm, arm.current)[1] @ model.basis[2]
        forward[2] = 0.
        forward /= max(np.linalg.norm(forward), 1.e-6)
        if (len(clouds) == 2 and len(model.pads) == 5 and history
                and history[-1] in ("paired", "channels", "tripod")
                and failed.sum() == 1 and "regrip" not in history):
            yield from separate_pairs(model, clouds, center, basis, missed=failed)
        if len(clouds) in (3, 4) and retry < 4:
            if len(clouds) == 4 and retry and "corner_stop" not in history:
                yield from corner_stop(model, clouds, center, forward, failed, 0)
            if retry % 2 and "surround" not in history:
                yield from surround(model, clouds, center, forward, retry // 2)
            if "channels" not in history or retry == 2:
                yield from channels(model, clouds, center, forward, failed, retry // 2)
            if not retry % 2 and "surround" not in history:
                yield from surround(model, clouds, center, forward, retry // 2)
        if len(clouds) >= 3 and retry >= 4 and history.count("corner_stop") < 2:
            yield from corner_stop(model, clouds, center, forward, failed, history.count("corner_stop"))
        if len(clouds) == 2 and len(model.pads) >= 4 and model.abduction <= model.spacing:
            width = np.ptp(np.vstack(clouds) @ basis[:, 1])
            # For a tall, compact pair, reach down both sides before
            # squeezing so the shorter member moves with the taller one.
            if 0.055 <= top < 0.065 and width <= 0.055:
                yield from rim_grasp(model, clouds, center, forward, retry, narrow=False)
            elif (0.012 < top < 0.055 and (top < 0.023 or width > 0.055 or width < 0.025)
                    and (width < 0.085 or "wrap" in history or "offset" in history or "rim" in history or "spread" in history)):
                yield from rim_grasp(model, clouds, center, forward, retry, narrow=width < 0.050 or "spread" in history)
        if (len(clouds) == 2 and retry in (2, 3) and model.abduction <= model.spacing
                and len(model.pads) >= 4 and "cradle" in history
                and min(p[:, 2].max() - center[2] for p in clouds) >= 0.55 * top
                and 0.022 < top < 0.055 and np.ptp(np.vstack(clouds) @ basis[:, 1]) <= 0.055):
            # Brace both ends of a compact pair. Vary yaw while keeping
            # the desired pad locations fixed in the table frame.
            for _, frame, (opened, closed), _ in cradle(model, clouds, center, basis):
                opened[:, 0] += 0.007 * model.sign
                closed[:, 0] -= 0.005 * model.sign
                for pose in (opened, closed):
                    pose[:, 2] = np.minimum(pose[:, 2], 0.007)
                for angle in ((0.,) if retry == 2 else (0.22, -0.22)):
                    c, s = np.cos(angle), np.sin(angle)
                    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                    yield "pair_brace", frame @ turn, (opened @ turn, closed @ turn), None
        if retry >= 2 and len(clouds) == 2:
            if "channels" not in history:
                yield from channels(model, clouds, center, forward, failed, retry - 2)
            if len(model.pads[1:]) >= 4:
                if "paired" not in history:
                    yield from separate_pairs(model, clouds, center, basis)
                frames = [axes([p], center[2])[1] for p in clouds]
                if "tiered" not in history:
                    yield from level_pairs(model, clouds, center, frames)
                if "individual" not in history:
                    yield from cross_pinch(model, clouds, center, frames)
        if retry >= 2:
            for candidate in plans(model, clouds, center, basis, lowest_center):
                if candidate[0] not in history:
                    yield candidate
        if packing is not None and not retry:
            yield from brick_contacts(model, clouds, center, packing)
        if retry:
            yield from row_support(model, clouds, center)
            yield from compression(model, clouds, center, basis, reverse=True)
        yield from plans(model, clouds, center, basis, lowest_center)
        yield from compression(model, clouds, center, basis)

    best = None
    best_gap = np.inf
    checked = 0
    for mode, mat, goals, paired in candidates():
        if process_time() >= deadline:
            if debug:
                debug("search", False, "CPU reserve", {"remaining": float(obs.remaining_budget.max_steps)})
            break
        world = []
        try:
            if mode == "wrap":
                poses = goals
                if len(clouds) == 2:
                    # Lower the wrap until the fingertip rims overlap the short object.
                    short = min(p[:, 2].max() - center[2] for p in clouds)
                    for p, rot, q in poses:
                        pads = model.pad_centers(model.frames(q))
                        bottom = (pads @ rot[2] - model.pad_radius).min() + p[2]
                        p[2] -= np.clip(bottom - 0.34 * short, 0., 0.005 if top > 2.1 * short else 0.009)
                    if top > 2.1 * short:
                        (p0, r, q0), (p1, _, q1) = poses
                        poses = [(p0, r, q0), (p1, r, q0 + 0.68 * (q1 - q0))]
            elif not np.isfinite(mat).all() or any(
                np.shape(goal) != (len(model.pads), 3) or not np.isfinite(goal).all()
                for goal in goals
            ):
                continue
            elif paired is None:
                # The tall terminal object sits beyond the palm, between the extended pads.
                palm_clearance = min(top, 0.065) if mode == "stepped" else top
                poses = model.enclosure(
                    goals, palm_clearance, alternate=mode == "alternate",
                    high_stop=mode == "shelf", surround=mode in ("backstop", "seam", "press", "brick", "row", "surround", "corner_stop"),
                )
                if mode in ("rim", "spread"):
                    for p, rot, q in poses:
                        frame = model.frames(q)
                        gap = (model.pad_centers(frame) @ rot[2] - model.pad_radius).min() + p[2]
                        p[2] -= np.clip(gap - 0.001, 0., 0.006)
                if mode == "corner_stop":
                    for (p, rot, q), goal in zip(poses, goals):
                        actual = model.pad_centers(model.frames(q)) @ rot.T + p
                        # Screen the actual fitted posture after the free-space
                        # span estimate. Keep the low-contact side near the table.
                        error = np.linalg.norm((actual - goal)[:, :2], axis=1)
                        if np.median(error) > 0.016 or error.max() > 0.033:
                            raise ValueError("corner beyond pad reach")
                        p[2] -= np.clip(np.min(actual[:, 2] - model.pad_radius) - 0.0005, 0., 0.008)
                if mode == "split" and 0.020 < top <= 0.026:
                    (p, r0, s), (q, r1, t) = poses
                    p[2] += 0.004
                    q[2] += 0.004
                    poses = [(p, r0, s), (p + 0.88 * (q - p), r1, s + 0.88 * (t - s))]
                if mode == "alternate":
                    # Interleaved tips approach both sides, so retain part of the aperture.
                    (p, rot, opened), (t, _, closed) = poses
                    stroke = 0.89
                    poses = [(p, rot, opened), (p + stroke * (t - p), rot, opened + stroke * (closed - opened))]
                if mode == "shelf":
                    (p, rot, opened), closed = poses
                    # Start partway through finger flexion, clear of the upper rim.
                    preshape = opened + 0.20 * (closed[2] - opened)
                    poses = [(p + np.array([0.004, 0.0, 0.0]), rot, preshape), closed]
                if mode in ("dome", "press", "brick"):
                    # Use the distal frame instead of the enclosing shaft sphere.
                    # The opposing digits should meet below the mid-plane of low parts.
                    target_z = np.clip(0.40 * np.median([p[:, 2].max() - center[2] for p in clouds]),
                                       0.005, 0.012)
                    for p, rot, q in poses:
                        frames = model.frames(q)
                        tips = model.end_points(frames)
                        p[2] = target_z - np.median(tips @ rot[2])
                if mode in ("cage", "line", "split", "offset", "upright"):
                    for p, rot, q in poses:
                        p[2] += max(0.0, 0.6 * model.pad_size.max() - 0.0025)
            else:
                distal = mode in ("gather", "individual", "tiered")
                # The high lane is beyond the palm in a tiered grasp.
                palm_floor = min(top, 0.083) if mode == "tiered" else top
                palm, rot, a, b = model.lateral_fit(
                    *goals, palm_floor, paired=mode != "radial", lanes=paired, distal=distal
                )
                if distal:
                    frames = model.frames(b)
                    ends = model.end_points(frames)[1:]
                    # Leave room for compliant deflection under the squeeze. The open
                    # and loaded poses use distinct palm heights to keep tips low.
                    close_height = min(0.003, 0.4 * np.median(model.pad_size))
                    if mode == "tiered":
                        close_height = 0.005
                    if mode in ("individual", "tiered"):
                        heights = goals[1][1:, 2]
                        ends = ends[heights < heights.min() + 0.005]
                    palm[2] = close_height - np.median(ends @ rot[2])
                if mode in ("paired", "regrip"):
                    actual = model.points(model.frames(a))[model.pads[1:]] @ rot.T + palm
                    if np.max(abs(actual[:, :2] - goals[0][1:, :2])) > 0.010:
                        continue
                    palm[2] -= 0.002
                    # For shallow parts the enclosing shaft spheres hold the
                    # real pads too high. Lower until the lowest rounded pad
                    # clears the table, with the closure arc guarding midstroke.
                    if mode == "regrip" and top < 0.030:
                        pads = model.pad_centers(model.frames(b))[1:]
                        bottom = (pads @ rot[2] - model.pad_radius[1:]).min() + palm[2]
                        palm[2] -= np.clip(bottom - 0.001, 0., 0.006)
                if mode in ("cross", "bridge"):
                    palm[2] -= 0.004
                if mode == "inner":
                    palm[2] -= 0.003
                if mode == "basket":
                    palm[2] -= 0.003
                    b = a + 0.91 * (b - a)
                if mode == "pillar":
                    centers = model.points(model.frames(b))[model.pads[1:]] @ rot.T + palm
                    palm[2] += max(0.0, np.median(goals[1][1:, 2] - centers[:, 2]))
                if mode in ("tripod", "channels"):
                    palm[2] -= 0.002
                if mode == "steep":
                    palm[2] += 0.011
                    b = a + 0.94 * (b - a)
                if mode == "grid":
                    palm[2] += np.clip(0.10 * (top - 0.035), -0.001, 0.002)
                    b = a + 0.97 * (b - a)
                if mode == "radial" and len(targets) > 2:
                    palm[2] += 0.001
                    b = a + 0.92 * (b - a)
                if (
                    mode == "rail"
                    or (mode == "radial" and top > 0.075)
                    or (mode == "grid" and 0.020 < top <= 0.026)
                ):
                    palm[2] += 0.004
                    b = a + 0.88 * (b - a)
                start = palm.copy()
                if distal:
                    start[2] += np.median(model.pad_size) + 0.001 - close_height
                poses = [(start, rot, a), (palm, rot, b)]
            if len(targets) > 2 and mode in ("grid", "split", "wrap"):
                heights = np.array([cloud[:, 2].max() - center[2] for cloud in clouds])
                uneven = top - np.median(heights)
                allowance = 0.0
                retained = 1.0
                if mode == "grid" and top > 0.055:
                    allowance = np.clip(0.14 * (uneven - 0.006), 0.0, 0.005)
                if mode == "split" and top > 0.045:
                    allowance = np.clip(0.44 * uneven, 0.0, 0.011)
                    retained = 0.95
                if mode == "wrap" and top > 0.055:
                    allowance = np.clip(0.10 * uneven, 0.0, 0.006)
                    retained = 0.90
                if allowance > 0.001:
                    (p0, r, q0), (p1, _, q1) = poses
                    shift = np.array([0.0, 0.0, allowance])
                    poses = [
                        (p0 + shift, r, q0),
                        (p0 + shift + retained * (p1 - p0), r, q0 + retained * (q1 - q0)),
                    ]
            if mode in ("split", "offset", "cage", "line") and top < 0.055:
                for p, rot, q in poses:
                    frames = model.frames(q)
                    ends = model.end_points(frames)
                    z = ends @ rot[2] + p[2]
                    p[2] -= max(0., min(z.min() - 0.002, np.median(z) - 0.006))
            world = [(center + mat @ p, mat @ r, q) for p, r, q in poses]
            if mode in ("row", "rim", "spread", "pair_brace", "press", "channels", "surround", "corner_stop") and arm.solve(*world[0][:2])[1] > 0.003:
                world = orient_at_contact(arm, world, center)
            paths = make_path(spec, arm, world, obstacles, slow=mode != "backstop",
                              close_s=1.75 if mode == "shelf" else 1.30)
            if retry:
                travel = np.max(abs(paths[0][-1, :arm.arm_dof] - arm.current[:arm.arm_dof]))
                if travel > (1.60 if retry == 1 else 2.45) and mode != "press":
                    raise ValueError("retry wrist travel")
            if mode == "backstop" and process_time() < deadline and not retry:
                # Keep the direct approach if there is no clear path to the projecting end.
                try:
                    aligned = align_end(model, spec, poses, center, mat, clouds, obstacles)
                except (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    if debug:
                        debug("align", False, str(exc),
                              rejection_margins(spec, arm, world, obs.remaining_budget.max_steps))
                else:
                    if aligned is not None:
                        paths, world = aligned
            # A reachable wrist can still leave one part outside every
            # finger's sweep. On recovery, compare a few feasible grasps
            # only when that gap exceeds our contact model's tolerance.
            gap = 0.
            if retry and missed:
                gaps = _pad_gaps(model, world, clouds)
                weights = np.array([1.5 if t.handle_id in missed else 1. for t in targets])
                gap = float(np.max(gaps * weights))
            checked += 1
            if gap < best_gap:
                best_gap = gap
                best = paths, world, mode
            if best_gap <= 0.006 or checked >= 3:
                break
            deadline = min(deadline, process_time() + 0.8)
            if debug:
                debug("coverage", False, mode, {"weighted_gap_mm": 1000 * gap})
        except (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
            if debug:
                margins = {"remaining": float(obs.remaining_budget.max_steps)}
                if world and process_time() < deadline:
                    margins = rejection_margins(spec, arm, world, obs.remaining_budget.max_steps)
                debug("grasp", False, mode + " " + str(exc), margins)
    if best is None:
        raise ValueError("no clear reachable path")
    paths, world, mode = best
    if debug:
        if process_time() < model.deadline - 0.3:
            try:
                audit_path(spec, arm, paths, world, targets, debug, obs.remaining_budget.max_steps)
            except (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
                debug("dry_run", False, str(exc), {})
        debug("grasp", True, mode, {"ticks": float(sum(map(len, paths)))})
    return arm, paths, obstacles, mode

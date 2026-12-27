"""Plan simultaneous pinches along common mesh sections."""

import numpy as np


def section(points, line):
    """Support limits of the convex footprint at a given transverse coordinate."""
    # Intersect supporting half-planes of the projected mesh with the contact line.
    slopes = np.linspace(-2.0, 2.0, 41)
    heights = points[:, 1, None] + (points[:, 0, None] - line) * slopes
    return heights.min(0).max(), heights.max(0).min()


def gather(model, local, groups):
    """Close the free space between parts before applying pad preload."""
    low = np.array([p.min(0) for p in local])
    high = np.array([p.max(0) for p in local])
    size = model.pad_size
    preload = min(0.011, 1.4 * np.median(size))
    opened = np.tile([-0.06, 0.067, high[:, 2].max() + 0.05], (len(size), 1))
    closed = opened.copy()
    for k, group in enumerate(groups):
        a, b = low[group, 0].max(), high[group, 0].min()
        if b - a < np.median(size):
            return None
        line = (a + b) * 0.5
        ranges = np.array([section(local[i], line) for i in group])
        left, right = ranges[:, 0].min(), ranges[:, 1].max()
        free = max(0.0, right - left - np.diff(ranges, axis=1).sum())
        # A finger descending into another lane can pin the wrong object.
        for i, points in enumerate(local):
            if i not in group and low[i, 0] < line < high[i, 0]:
                lower, upper = section(points, line)
                if lower < left or upper > right:
                    return None
        for side, edge, j in [(-1, left, k + 1), (1, right, k + 1 + len(groups))]:
            z = size[j] + 0.001
            opened[j] = [line, edge + side * (size[j] + 0.006), z]
            closed[j] = [line, edge + side * (size[j] - preload - 0.5 * free), z]
    return opened, closed


def backstop(model, clouds, center, long_axis):
    """Squeeze a scattered group against the broad side of its longest member."""
    y = long_axis
    x = np.cross(y, [0.0, 0.0, 1.0])
    if x @ (center - clouds[0].mean(0)) < 0:
        x, y = -x, -y
    mat = np.column_stack((x, y, [0.0, 0.0, 1.0]))
    local = [(p - center) @ mat for p in clouds]
    low = np.array([p.min(0) for p in local])
    high = np.array([p.max(0) for p in local])
    mid = 0.5 * (low + high)
    if mid[0, 0] >= low[1:, 0].mean():
        return
    # Keep both outside pads clear of the corners on descent, and drive
    # the central pads towards the backstop along the two main contact lines.
    a, b = low[1:, 1].min(), high[1:, 1].max()
    lane = np.linspace(a, b, len(model.pad_size) - 1)
    radius = np.median(model.pad_size)
    poses = []
    for opened in (True, False):
        margin = 2.7 * radius if opened else -1.9 * radius
        points = [[low[0, 0] - margin, np.clip(mid[1:, 1].mean(), low[0, 1], high[0, 1]),
                   0.27 * high[0, 2]]]
        for k, v in enumerate(lane):
            if k == 0 or k == len(lane) - 1:
                i = (np.argmin(low[1:, 1]) if k == 0 else np.argmax(high[1:, 1])) + 1
                u = mid[i, 0] - (0 if opened else radius)
                v += (-1 if k == 0 else 1) * margin
            else:
                covering = np.flatnonzero((low[:, 1] <= v) & (high[:, 1] >= v))
                if not len(covering):
                    return
                i = covering[np.argmax(high[covering, 0])]
                u = high[i, 0] + margin
            points.append([u, v, 0.27 * min(high[i, 2], high[0, 2])])
        poses.append(np.array(points))
    yield "backstop", mat, poses, None


def _load_opposing_pad(model, pose, stroke):
    """Bias the isolated pad into a compliant pinch without moving the other tips."""
    p, rot, hand = pose
    low, high = model.arm.limits[model.arm.arm_dof:].T
    cols = list(model.paths[0])
    idx = model.pads[0]
    # Express the desired displacement in the zero-angle Jacobian frame.
    neutral = (0.0, 0.0, 0.0)
    basis = rot @ model.rotation(*neutral).T
    point = model.evaluate(hand, np.zeros(3), neutral, True)[0][idx]
    goal = point + basis.T @ np.array([stroke, 0.0, 0.0])
    q = hand.copy()
    for _ in range(8):
        xyz, jac = model.evaluate(q, np.zeros(3), neutral, True)
        j = jac[idx][:, cols]
        step = j.T @ np.linalg.solve(j @ j.T + np.eye(3) * 0.012**2, goal - xyz[idx])
        q[cols] += np.clip(step, -0.12, 0.12)
        q = np.clip(q, low, high)
    return p, rot, q


def align_end(model, spec, poses, center, mat, clouds, obstacles):
    """Slide a projecting end toward the load line, then close against its broad face."""
    from dg_primitives import smoothstep_quintic
    from ._motion import clear, make_path

    arm = model.arm
    x, y, up = mat.T
    long = max(clouds, key=lambda cloud: np.ptp(cloud @ y))
    p, rot, q = poses[0]
    tip = model.end_points(model.frames(q))[0]
    midpoint = 0.5 * (long.min(0) + long.max(0))
    offset = (midpoint - center - mat @ (p + rot @ tip)) @ y
    radius = model.pad_size[0]
    if abs(offset) < 1.5 * radius:
        return None
    outward = np.sign(offset) * y
    edge = (long @ outward).max()
    end = long[long @ outward > edge - min(0.015, 2 * radius)]
    u = 0.5 * (np.min(end @ x) + np.max(end @ x))
    height = min(0.012, 0.55 * np.ptp(end[:, 2]))
    inset = min(0.005, 0.16 * np.ptp(end @ x))
    near = u * x + edge * outward + up * (spec.table_height_m + height) + inset * x
    before = near + 0.025 * outward
    after = near - min(0.030, abs(offset) + radius) * outward

    # The wrist and finger drives deflect substantially against the backstop.
    # Bound the virtual pad travel by both the object and the attainable spread.
    stroke = min(0.075, 2.1 * np.ptp(long @ x), model.abduction + radius)
    loaded = _load_opposing_pad(model, poses[1], stroke)
    world = [(center + mat @ pos, mat @ r, hand) for pos, r, hand in (poses[0], loaded)]
    paths = make_path(spec, arm, world, obstacles)
    reach = paths[0][-1]
    available = spec.budget.max_steps - round(1.15 * spec.control_hz) - sum(map(len, paths[1:]))

    # Pitch the other fingertips up while planting the opposing pad.
    angle = 0.62
    skew = np.cross(-y, np.eye(3)).T
    roll = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    r = roll @ world[0][1]

    def solve(point, seed):
        a, error = arm.solve(point - r @ tip, r, seed)
        if error > 0.001:
            raise ValueError("alignment IK")
        return np.r_[a, q]

    start = solve(before, reach)
    finish = solve(after, start)
    raised = solve(after + 0.10 * up, finish)
    high = solve(before + 0.09 * up, start)

    def move(a, b, seconds):
        ticks = round(seconds * spec.control_hz)
        return a + smoothstep_quintic(ticks)[:, None] * (b - a)

    rows = np.vstack([
        move(arm.current, high, 1.29), move(high, start, 0.775),
        move(start, finish, 0.71), move(finish, raised, 0.53), move(raised, reach, 0.65),
    ])
    if len(rows) > available or not clear(arm, rows[::6], obstacles, spec.table_height_m):
        raise ValueError("alignment path")
    paths[0] = rows
    return paths, world


def cross_pinch(model, clouds, center, frames):
    """Allocate contacts across each part's short axis in a two-part row."""
    local = [p - center for p in clouds]
    centers = np.array([0.5 * (p.min(0) + p.max(0)) for p in local])
    y = centers[1] - centers[0]
    y[2] = 0.0
    if np.linalg.norm(y) < 0.024:
        return
    y /= np.linalg.norm(y)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, up)
    if x @ (center - np.asarray(model.arm.base.xyz_m)) < 0.0:
        x, y = -x, -y
    layout = np.column_stack([x, y, up])
    radius = np.median(model.pad_size)
    options = []
    for cloud, frame in zip(local, frames):
        span = np.ptp(cloud @ frame, axis=0)
        axis = x if span[0] < 1.35 * span[1] else frame[:, 1]
        long = np.cross(axis, up)
        mid = 0.5 * ((cloud @ long).min() + (cloud @ long).max())
        band = abs(cloud @ long - mid) < radius
        edges = (cloud[band] if np.count_nonzero(band) >= 6 else cloud) @ axis
        lower, upper = edges.min(), edges.max()
        z = np.clip(0.36 * cloud[:, 2].max(), radius + 0.001, 0.048)
        preload = min(0.012, 0.35 * (upper - lower))
        for side, edge in [(-1, lower), (1, upper)]:
            point = axis * edge + long * mid + z * up
            opened = point + side * axis * (radius + 0.006)
            closed = point + side * axis * (radius - preload)
            options.append((opened, closed))
    for turn in (1.0, -1.0):
        mat = layout * [turn, turn, 1.0]
        targets = sorted(options, key=lambda pair: (pair[0] @ mat[:, 1], pair[0] @ mat[:, 0]))
        goals = []
        for k in (0, 1):
            pads = np.tile([-0.06, 0.067, 0.073], (len(model.pad_size), 1))
            pads[1:len(targets) + 1] = np.array([pair[k] @ mat for pair in targets])
            goals.append(pads)
        yield "individual", mat, goals, True


def level_pairs(model, clouds, center, frames):
    """Reach over the lower part and fit a separate pinch at each height."""
    parts = [p - center for p in clouds]
    mid = np.array([0.5 * (p.max(0) + p.min(0)) for p in parts])
    heights = np.array([p[:, 2].max() for p in parts])
    high = heights.argmax()
    x = mid[high] - mid[1 - high]
    x[2] = 0.0
    if np.linalg.norm(x) < 0.020 or heights.max() > model.height - np.median(model.pad_size):
        return
    x /= np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0])
    y = np.cross(up, x)
    mat = np.column_stack([x, y, up])
    park = [-0.060, 0.075, max(0.063, heights.max() + 0.032)]
    opened = np.tile(park, (len(model.pads), 1))
    closed = opened.copy()
    for rank, i in enumerate(np.argsort(-mid @ x)):
        cloud = parts[i]
        # Exclude thin projecting flanges which carry no load at pad height.
        band = cloud[cloud[:, 2] > 0.28 * heights[i]]
        if len(band) < 4:
            band = cloud
        direction = y
        if heights.max() > 3 * heights.min() and i != high and abs(frames[i][:, 0] @ y) < 0.93:
            direction = frames[i][:, 1] * np.sign(frames[i][:, 1] @ y)
        tangent = np.cross(direction, up)
        line = 0.5 * ((band @ tangent).min() + (band @ tangent).max())
        edges = band @ direction
        z = np.clip(heights[i] * 0.58, 0.009, 0.070)
        for side, edge, idx in ((-1, edges.min(), rank + 1), (1, edges.max(), rank + 1 + len(parts))):
            point = direction * edge + tangent * line + up * z
            opened[idx] = (point + side * direction * (model.pad_size[idx] + 0.006)) @ mat
            closed[idx] = (point + side * direction * (model.pad_size[idx] - 0.009)) @ mat
    yield "tiered", mat, (opened, closed), True


def row_cage(model, clouds, center, basis):
    """Support a row's seam and keep a separate contact on each exposed end.

    Put the isolated pad behind the end with the smallest unsupported
    transverse gap. A separated pair at the other end gets two pads.
    Outer fingers brace the middle of the row against sideways buckling.
    """
    up = basis[:, 2]
    radius = np.median(model.pad_size)
    options = []
    for axis in (basis[:, 0], -basis[:, 0]):
        mat = np.column_stack((axis, np.cross(up, axis), up))
        local = [(p - center) @ mat for p in clouds]
        lo = np.array([p.min(0) for p in local])
        hi = np.array([p.max(0) for p in local])
        mid = 0.5 * (lo + hi)
        a, b = lo[:, 0].min(), hi[:, 0].max()
        span = b - a
        back = np.flatnonzero(mid[:, 0] < a + 0.31 * span)
        front = np.flatnonzero(mid[:, 0] > b - 0.31 * span)
        if not front.size or not back.size:
            continue
        middle = np.setdiff1d(np.arange(len(mid)), np.r_[back, front])
        if not middle.size:
            continue
        weight = np.clip(hi[:, 2], radius, 3 * radius)
        rear = np.average(mid[back, 1], weights=weight[back])
        gap = np.min(np.maximum(lo[back, 1] - rear, rear - hi[back, 1]))
        score = gap - 0.4 * np.ptp(mid[front, 1]) + 0.5 * abs(rear)
        ordered = np.argsort(lo[:, 0])
        air = np.maximum(0., lo[ordered[1:], 0] - np.maximum.accumulate(hi[ordered[:-1], 0])).sum()
        count = len(model.pads) - 3
        inner = np.linspace(-0.5, 0.5, count)
        far = mid[front, 1]
        lanes = np.mean(far) + inner * max(np.ptp(far), model.spacing * (count - 1))
        z = np.clip(np.median(hi[:, 2]) * 0.32, 0.004, 0.012)
        poses = []
        for free in (True, False):
            travel = 2.5 * radius if free else -1.25 * radius - air / 2
            pts = [[a - travel, rear, z]]
            for side in (-1., 1.):
                idx = middle[np.argmax(hi[middle, 1]) if side > 0 else np.argmin(lo[middle, 1])]
                edge = hi[idx, 1] if side > 0 else lo[idx, 1]
                x = mid[idx, 0] + (span * 0.16 if free else -0.13 * span)
                pts.append([x, edge + side * radius * (2.5 if free else -0.05), z])
                if side < 0:
                    for lane in lanes:
                        h = front[np.argmin(abs(far - lane))]
                        edge = b if free else hi[h, 0]
                        pts.append([edge + travel, lane, z])
            poses.append(np.array(pts))
        options.append((score, mat, poses))
    for _, mat, poses in sorted(options, key=lambda item: item[0]):
        yield "seam", mat, poses, None


def row_support(model, clouds, center):
    """Press along the row of centers, placing a low backstop at the smaller end."""
    if len(clouds) not in (2, 3):
        return
    points = np.array([0.5 * (p.min(0) + p.max(0)) for p in clouds])
    delta = points[:, :2] - points[:, :2].mean(0)
    _, _, axes = np.linalg.svd(delta, full_matrices=False)
    x = np.r_[axes[0], 0.]
    z = np.array([0., 0., 1.])
    if (points[np.argmax(points @ x), 2] < points[np.argmin(points @ x), 2]):
        x = -x
    for sign in (1., -1.):
        mat = np.column_stack((sign * x, sign * np.cross(z, x), z))
        local = sorted(((p - center) @ mat for p in clouds), key=lambda p: p[:, 0].min() + p[:, 0].max())
        lo = np.array([p.min(0) for p in local])
        hi = np.array([p.max(0) for p in local])
        mid = (hi + lo) * 0.5
        gap = np.maximum(0., lo[1:, 0] - hi[:-1, 0]).sum()
        span = hi[-1, 0] - lo[0, 0]
        if span > 0.145 or np.ptp(mid[:, 1]) > 0.032:
            continue
        shift = min(0.024, 0.5 * gap)
        lanes = np.arange(len(model.pads) - 1, dtype=float)
        lanes -= lanes.mean()
        op, cl = [], []
        for opened, goals in ((True, op), (False, cl)):
            pad = model.pad_radius
            rim = np.clip(hi[:, 2] * 0.28, 0.004, 0.021)
            inset = -0.018 if opened else shift + 0.008
            goals.append([lo[0, 0] + inset, mid[0, 1], rim[0]])
            for i, lane in enumerate(lanes):
                side = np.sign(lane)
                if abs(lane) >= 1.:
                    # Guard the middle of the chain with two fingers on opposite sides.
                    edge = hi[:, 1].max() if side > 0 else lo[:, 1].min()
                    y = edge + side * (pad[i + 1] + (0.008 if opened else -0.010))
                    line = (hi[0, 0] + lo[-1, 0]) * 0.5
                    goals.append([line + (0.018 if opened else 0.), y, np.min(rim) + 0.002])
                else:
                    offset = lane * min(model.spacing, 0.61 * (hi[-1, 1] - lo[-1, 1]))
                    y = mid[-1, 1] + offset
                    edge = section(local[-1][:, [1, 0, 2]], y)[1]
                    goals.append([(hi[-1, 0] if opened else edge) - inset, y, rim[-1]])
        yield "row", mat, (np.array(op), np.array(cl)), None

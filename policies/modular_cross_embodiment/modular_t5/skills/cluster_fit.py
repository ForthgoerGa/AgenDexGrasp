"""Choose exposed contact lines on the current cluster in table coordinates."""

from itertools import combinations

import numpy as np

from .gather import section


def layouts(clouds, center, forward):
    """Partition parts into two parallel rows with overlapping cross sections."""
    parts = [p - center for p in clouds]
    mid = np.array([(p.min(0) + p.max(0)) * 0.5 for p in parts])
    up = np.array([0., 0., 1.])
    choices = []
    for i, j in combinations(range(len(parts)), 2):
        v = mid[j] - mid[i]
        v[2] = 0.
        if np.linalg.norm(v) < 0.010:
            continue
        v /= np.linalg.norm(v)
        axis = np.cross(v, up) if len(parts) > 2 else v
        for sign in (1., -1.):
            x = sign * axis
            frame = np.column_stack((x, np.cross(up, x), up))
            local = [p @ frame for p in parts]
            low = np.array([p.min(0) for p in local])
            high = np.array([p.max(0) for p in local])
            pos = 0.5 * (low + high)
            order = np.argsort(-pos[:, 0])
            gap = -np.diff(pos[order, 0])
            groups = np.split(order, [1 + gap.argmax()])
            if gap.max() < 0.015 or max(map(len, groups)) > 2:
                continue
            lines = []
            cost = 0.021 * (1 - forward @ x)
            for group in groups:
                a = low[group, 0].max()
                b = high[group, 0].min()
                if b - a < 0.007:
                    break
                line = 0.5 * (a + b)
                ranges = np.array([section(local[k], line) for k in group])
                lo, hi = ranges[:, 0].min(), ranges[:, 1].max()
                air = max(0., hi - lo - np.diff(ranges, axis=1).sum())
                ends = group[[ranges[:, 0].argmin(), ranges[:, 1].argmax()]]
                cost += np.ptp(pos[group, 0]) + air + 0.25 * (hi - lo)
                lines.append((line, np.array([lo, hi]), air, ends))
            if len(lines) == 2:
                choices.append((cost, frame, lines, high))
    return sorted(choices, key=lambda item: item[0])


def channels(model, clouds, center, forward, failed, cycle):
    """Load two lanes independently, compensating for the air between parts."""
    if len(model.pads[1:]) < 4 or len(clouds) > 4:
        return
    options = layouts(clouds, center, forward)
    if not options:
        return
    turn = cycle % len(options)
    for _, frame, lines, high in options[turn:] + options[:turn]:
        park = [-0.055, 0.065, high[:, 2].max() + 0.045]
        opened = np.tile(park, (len(model.pads), 1))
        closed = opened.copy()
        # The long row uses the outer fingers and the short row uses
        # the inner fingers. Also try interleaving for similar row widths.
        outer = np.argmax([np.ptp(line[1]) for line in lines])
        for k, (line, edges, air, ends) in enumerate(lines):
            ids = np.array([1 + k, 3 + k])
            if cycle % 2 == 0 and len(clouds) == 3:
                ids = np.array([1, 4] if k == outer else [2, 3])
            side = np.array([-1., 1.])
            size = model.pad_size[ids]
            load = np.minimum(0.014, 0.008 + 0.003 * failed[ends] + 0.002 * (cycle % 2))
            z = model.radius[model.pads[ids]] + np.clip(0.16 * (high[ends, 2] - 0.030), 0., 0.008)
            opened[ids, 0] = closed[ids, 0] = line
            opened[ids, 2] = closed[ids, 2] = z
            opened[ids, 1] = edges + side * (size + 0.006)
            closed[ids, 1] = edges + side * (size - load - 0.5 * air)
        yield "channels", frame, (opened, closed), True


def surround(model, clouds, center, forward, cycle):
    """Oppose a single rear part to the two front corners of a triangle."""
    if len(clouds) != 3:
        return
    parts = [p - center for p in clouds]
    mid = np.array([0.5 * (p.max(0) + p.min(0)) for p in parts])
    up = np.array([0., 0., 1.])
    choices = []
    for i in range(3):
        x = mid.mean(0) - mid[i]
        x[2] = 0.
        if np.linalg.norm(x) < 0.009:
            continue
        x /= np.linalg.norm(x)
        mat = np.column_stack([x, np.cross(up, x), up])
        pos = mid @ mat
        a, b = sorted((j for j in range(3) if j != i), key=lambda j: pos[j, 1])
        if pos[b, 1] - pos[a, 1] < 0.016:
            continue
        cost = abs(pos[a, 0] - pos[b, 0]) - 0.018 * x @ forward
        choices.append((cost, mat, pos, i, a, b))
    choices.sort(key=lambda item: item[0])
    for _, mat, pos, rear, left, right in choices[cycle:] + choices[:cycle]:
        goals = []
        for free in (True, False):
            rows = []
            for k, lane in enumerate(np.r_[0., np.linspace(-1., 1., len(model.pads) - 1)]):
                idx = rear if k == 0 else (left if lane < 0. else right)
                normal = np.array([-1., 0., 0.]) if k == 0 else np.array([1., 1.5 * lane, 0.])
                normal /= np.linalg.norm(normal)
                part = parts[idx] @ mat
                edge = ((part - pos[idx]) @ normal).max()
                margin = model.pad_radius[k] + 0.010 if free else -0.009
                point = pos[idx] + normal * (edge + margin)
                point[2] = np.clip(part[:, 2].max() * 0.30, 0.005, 0.015)
                rows.append(point)
            goals.append(np.array(rows))
        yield "surround", mat, goals, None


def span_limits(model):
    """Sample attainable pad separations, with coupled actuators moving together."""
    arm = model.arm
    lo, hi = arm.limits[arm.arm_dof:].T
    base = arm.opened()
    samples = []
    for t in (0., 0.55, 1.):
        q = base + t * (model.bent - base)
        pos, jac = model.evaluate(q, np.zeros(3), (0., 0., 0.), ends=True)
        samples.append(q)
        for i, j in combinations(model.pads, 2):
            v = pos[j] - pos[i]
            grad = v @ (jac[j, :, :-6] - jac[i, :, :-6])
            delta = np.clip(grad / max(1.e-6, abs(grad).max()) * 0.55, -0.42, 0.42)
            samples.extend([np.clip(q + delta, lo, hi), np.clip(q - delta, lo, hi)])
    tips = np.array([model.pad_centers(model.frames(q)) for q in samples])
    span = np.linalg.norm(tips[:, :, None] - tips[:, None], axis=-1)
    return span.min(0), span.max(0)


def corner_stop(model, clouds, center, forward, failed, cycle):
    """Put a lagging corner against the isolated pad and bracket the far edge."""
    parts = [p - center for p in clouds]
    mid = np.array([0.5 * (p.max(0) + p.min(0)) for p in parts])
    origin = mid.mean(0)
    up = np.array([0., 0., 1.])
    lanes = np.linspace(-1., 1., len(model.pad_radius) - 1)
    shortest, longest = model.spans
    options = []
    for rear in range(len(parts)):
        x = origin - mid[rear]
        x[2] = 0.
        if np.linalg.norm(x) < 0.008:
            continue
        x /= np.linalg.norm(x)
        frame = np.column_stack((x, np.cross(up, x), up))
        local = [p @ frame for p in parts]
        pos = mid @ frame
        # The outer pads form side walls when the bank can span the cluster.
        # With less spread, move them forward to squeeze against the rear stop.
        width = np.ptp(np.vstack(local)[:, 1])
        aperture = longest[1, -1] - model.pad_radius[1] - model.pad_radius[-1]
        angle = np.clip(aperture / max(width, 0.01), 0.55, 1.35)
        for spread in (angle, 0.80 * angle):
            theta = lanes * spread
            normals = np.vstack(([-1., 0., 0.],
                                 np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))))
            # Choose the exposed part in each direction. Near a seam, favor
            # the member that was still supported on the previous probe.
            projection = np.array([(p @ normals.T).max(0) for p in local])
            contact = (projection + 0.004 * failed[:, None]).argmax(0)
            face = projection.max(0)
            tangent = np.cross(up, normals)
            lateral = np.sum(pos[contact] * tangent, axis=1)
            lateral[1:] += 0.006 * lanes
            height = np.array([local[j][:, 2].max() for j in contact])
            z = np.clip(0.20 * height, 0.003, 0.008)
            goals = []
            for margin in (model.pad_radius + 0.009, -0.012 - 0.004 * failed[contact]):
                pts = (face + margin)[:, None] * normals + lateral[:, None] * tangent
                pts[:, 2] = z
                goals.append(pts)
            wide, tight = [np.linalg.norm(g[:, None] - g[None, :], axis=-1) for g in goals]
            error = np.maximum(0., wide - longest) + np.maximum(0., shortest - tight)
            missing = np.ones(len(parts), bool)
            missing[contact] = False
            cost = error.max() + error.mean() - 0.012 * x @ forward
            cost += 0.012 * missing.sum() + 0.009 * failed[missing].sum() - 0.008 * failed[rear]
            options.append((cost, frame, goals))
    options.sort(key=lambda row: row[0])
    if options:
        turn = (2 * cycle) % len(options)
        for _, frame, goals in options[turn:] + options[:turn]:
            yield "corner_stop", frame, goals, None

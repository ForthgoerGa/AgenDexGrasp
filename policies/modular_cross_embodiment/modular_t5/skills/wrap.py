"""Height-aware support planes for bulky parts with unequal side walls."""

from time import process_time

import numpy as np


class Surface:
    def __init__(self, model, gather):
        self.gather = gather
        arm = model.arm
        self.model = model
        self.low, self.high = arm.limits[arm.arm_dof :].T
        larger = np.where(self.high >= -self.low, self.high, self.low)
        flex = np.where(abs(self.high + self.low) < 0.3 * (self.high - self.low), 0.0, 0.58 * larger)
        self.rest = np.clip(flex, self.low, self.high)
        self.reach = np.max(np.linalg.norm(model.points(model.frames(arm.opened())), axis=1))
        self.pad = model.pads
        self.opposed = 0
        self.front = np.arange(len(self.pad)) != self.opposed
        self.fixed = model.owner < 0
        self.sign = model.sign[model.owner]
        self.digit = model.owner
        self.r = model.radius.copy()
        self.r[self.pad] = np.clip(0.40 * model.spacing, 0.006, 0.011)
        self.clearance = self.r.copy()
        self.clearance[~self.fixed] = np.minimum(self.clearance[~self.fixed], self.r[self.pad[0]])
        self.depth = np.zeros(len(self.r))
        self.depth[self.pad] = 1.0
        xyz = self.geometry(arm.opened())[0]
        self.lanes = (xyz @ model.basis.T)[self.pad, 1]
        self.lanes -= self.lanes[self.front].mean()

    def rotation(self, pitch):
        return self.model.rotation(pitch)

    def geometry(self, q):
        xyz, jac = self.model.evaluate(q, np.zeros(3), (0.0, 0.0, 0.0), True)
        inv = self.model.rotation(0.0).T
        return xyz @ inv.T, inv @ jac[:, :, :-6]


class Envelope:
    """Horizontal support planes for the convex footprint of each target."""

    def __init__(self, clouds, gather=False):
        bound = 0.18 if gather else 0.84
        angle = np.linspace(-bound, bound, 13)
        self.normal = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        self.support = np.stack(
            [[np.max((p[:, :2] * [s, 1.0]) @ self.normal.T, axis=0) for p in clouds] for s in (-1.0, 1.0)]
        )
        self.top = max(p[:, 2].max() for p in clouds)

    def gaps(self, xyz, hand):
        side = hand.sign
        xy = xyz[:, :2] * np.column_stack((side, np.ones_like(side)))
        gaps = (xy @ self.normal.T)[:, None, :] - self.support[(side > 0).astype(int)]
        obj = np.argmin(gaps.max(axis=2), axis=1)
        row = np.arange(len(xyz))
        plane = np.argmax(gaps[row, obj], axis=1)
        n = self.normal[plane].copy()
        n[:, 0] *= side
        return gaps[row, obj, plane] - hand.clearance, n


def fit(hand, envelope, lanes, heights, offset, start=None):
    """Damped least squares in the vertical plane of the grasp, in metres."""
    closing = start is None
    if closing:
        pitch = np.deg2rad(22.0)
        q = hand.rest.copy()
        xyz = hand.geometry(q)[0] @ hand.rotation(pitch).T
        palm = np.array(
            [
                -0.5 * (xyz[hand.pad[hand.front], 0].mean() + xyz[hand.pad[hand.opposed], 0]),
                0.0,
                0.003 - (xyz[:, 2] - hand.clearance).min(),
            ]
        )
    else:
        palm, pitch, q = start
    scale = np.clip(0.4 * hand.reach, 0.04, 0.09)
    x = np.r_[palm / scale, pitch, q]
    ref = x.copy()
    min_pitch = np.clip(0.20 + 10.0 * (envelope.top - 0.037), 0.20, 0.37)
    low = np.r_[[-np.inf, -0.018 / scale, 0.0, min_pitch], hand.low]
    high = np.r_[[np.inf, 0.018 / scale, np.inf, 0.72 if hand.gather else 0.393], hand.high]
    reg = np.r_[[0.002, 0.009, 0.002, 0.015], np.full(len(q), 0.004 if closing else 0.007)]
    pads = hand.pad
    vertical = 1.5 if hand.gather else 0.85
    iterations = 40 if hand.gather else 20
    for iteration in range(iterations if closing else 14):
        if iteration and process_time() >= hand.model.deadline:
            break
        rot = hand.rotation(x[3])
        local, dq = hand.geometry(x[4:])
        points = local @ rot.T
        jac = np.zeros((len(points), 3, len(x)))
        jac[:, :, :3] = scale * np.eye(3)
        jac[:, :, 3] = np.cross([0.0, 1.0, 0.0], points)
        jac[:, :, 4:] = rot @ dq
        points += x[:3] * scale
        gap, normal = envelope.gaps(points, hand)
        grad = np.einsum("ij,ijk->ik", normal, jac[:, :2])
        floor = points[:, 2] - hand.clearance
        desired = np.full(len(points), offset)
        if closing:
            desired[hand.sign < 0] *= 1.06 if hand.gather else 1.18
        wall = np.maximum(gap, points[:, 2] - envelope.top - hand.r)
        side = (
            (hand.depth < hand.depth[hand.pad[hand.digit]])
            & (~hand.fixed)
            & (wall < desired - 0.0005)
            & (wall == gap)
        )
        if hand.gather:
            side &= floor < envelope.top + 0.002
        under = floor < 0.0015
        overhead = hand.fixed & (floor < envelope.top + 0.003) & (np.abs(points[:, 0]) < 0.065)
        err = np.r_[
            gap[pads] - desired[pads],
            0.65 * (points[pads, 1] - lanes),
            vertical * (floor[pads] - heights),
            1.7 * (gap[side] - desired[side]),
            3.0 * (floor[under] - 0.0015),
            1.8 * (floor[overhead] - envelope.top - 0.003),
            reg * (x - ref),
        ]
        mat = np.vstack(
            (
                grad[pads],
                0.65 * jac[pads, 1],
                vertical * jac[pads, 2],
                1.7 * grad[side],
                3.0 * jac[under, 2],
                1.8 * jac[overhead, 2],
                np.diag(reg),
            )
        )
        active = np.ones(len(x), dtype=bool)
        active[:4] = closing
        step = np.zeros_like(x)
        for _ in range(3):
            a = mat[:, active]
            step[active] = np.linalg.solve(a.T @ a + 0.000045 * np.eye(a.shape[1]), -a.T @ err)
            blocked = ((x <= low + 1e-7) & (step < 0)) | ((x >= high - 1e-7) & (step > 0))
            if not blocked.any():
                break
            active[blocked] = False
            step[blocked] = 0.0
        if np.max(abs(step)) < 0.0004:
            break
        x = np.clip(x + step * min(0.72, 0.23 / max(abs(step))), low, high)
    return x[:3] * scale, x[3], x[4:]


def _orientations(clouds, table, rear_bias):
    centers = np.array([(c.min(0) + c.max(0)) / 2 for c in clouds])
    center = centers.mean(0)
    options = []
    for rear, (dx, dy, _) in enumerate(center - centers):
        for turn in (0.0, 0.22, -0.22, 0.45, -0.45):
            yaw = np.arctan2(dy, dx) + turn
            c, s = np.cos(yaw), np.sin(yaw)
            basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            group = np.vstack(clouds) @ basis
            span = np.ptp(group[:, 0])
            front = np.delete(centers @ basis, rear, axis=0)
            y = front[:, 1].mean()
            rear_y = centers[rear] @ basis[:, 1]
            block = (clouds[rear] @ basis[:, 0]).min() - group[:, 0].min()
            origin = basis @ [(group[:, 0].min() + group[:, 0].max()) / 2, y, table]
            score = (
                4 * block
                + abs(rear_y - y)
                + 0.4 * np.std(front[:, 0])
                + np.maximum(abs(front[:, 1] - y) - 0.03, 0.0).sum()
                + 0.04 * abs(turn)
                + max(span - 0.115, 0.0)
            )
            options.append((score - rear_bias[rear], basis, origin, rear, rear_y - y))
    return sorted(options, key=lambda opt: opt[0])


def _grip(hand, clouds, rear, rear_y, gap, uneven):
    env = Envelope(clouds, hand.gather)
    lanes = hand.lanes.copy()
    if hand.gather:
        front_y = np.delete([np.mean(p[:, 1]) for p in clouds], rear)
        width = np.ptp(lanes[hand.front])
        lanes[hand.front] *= np.clip((np.ptp(front_y) + 0.012) / max(width, 0.001), 0.70, 1.15)
    lanes[hand.opposed] = rear_y
    height = np.array([np.ptp(p[:, 2]) for p in clouds])
    heights = np.where(hand.front, np.delete(height, rear).mean(), height[rear])
    floor = np.clip(0.31 * heights - hand.r[hand.pad], 0.002, 0.014)
    wrap_height = 0.036
    preload = np.clip(wrap_height - 0.5 * height.max(), 0.016, 0.018)
    if hand.gather:
        # INVARIANT: A tall rear surface can engage before the shorter targets.
        preload = np.clip(0.5 * gap + 0.010, 0.013 if uneven else 0.018, 0.028)
    pose = fit(hand, env, lanes, floor, -preload)
    palm, pitch, closed = pose
    rot = hand.rotation(pitch)
    if hand.gather:
        _, _, opened = fit(hand, env, lanes, floor + 0.002, 0.006, pose)
        depths = np.array(
            [np.max(hand.clearance - hand.geometry(q)[0] @ rot[2]) for q in np.linspace(opened, closed, 11)]
        )
        descent = np.clip(depths[0] - depths[-1], 0.004, 0.022)
        reach = np.max(depths + descent * np.linspace(0.0, 1.0, 11))
        palm[2] = max(reach + 0.00045, env.top + descent + 0.045)
        return palm, rot, opened, opened + 0.975 * (closed - opened), descent
    _, _, opened = fit(hand, env, lanes, floor + 0.004, 0.012, pose)
    sweep = np.max(abs(closed - opened))
    shallow = np.clip((wrap_height - height.max()) / 0.006, 0.0, 1.0)
    relief = shallow * max(0.0, 1.0 - 0.36 / max(sweep, 1e-6))
    closed = closed + relief * (opened - closed)
    phases = np.linspace(0.0, 1.0, 11)
    depths = np.array(
        [
            np.max(hand.clearance - hand.geometry(q)[0] @ rot[2])
            for q in np.linspace(opened, closed, len(phases))
        ]
    )
    descent = np.clip(depths[0] - depths[-1], 0.0, 0.022)
    reach = np.max(depths + descent * phases)
    margin = 0.010 - preload + 0.018 * relief
    if height.max() > wrap_height:
        margin = 0.002 - 0.38 * preload
    clearance = np.clip(0.16 - reach, 0.0, 0.038) + 0.032
    margin = max(margin, -0.32 * np.min(hand.r[hand.pad]))
    clearance -= 0.45 * max(0.0, clearance - 0.042)
    palm[2] = max(reach + margin, env.top + descent + clearance)
    return palm, rot, opened, closed, descent


def wrap_candidates(model, clouds, center):
    tops = np.array([p[:, 2].max() - center[2] for p in clouds])
    uneven = tops.max() > max(0.055, 1.8 * np.median(tops))
    bias = 0.65 * tops if uneven else np.zeros_like(tops)
    for _, basis, origin, rear, y in _orientations(clouds, center[2], bias)[:4]:
        if process_time() >= model.deadline:
            return
        local = [(p - origin) @ basis for p in clouds]
        bounds = sorted((p[:, 0].min(), p[:, 0].max()) for p in local)
        left, right = np.array(bounds).T
        gap = np.maximum(0.0, left[1:] - np.maximum.accumulate(right)[:-1]).sum()
        hand = Surface(model, uneven or gap > 0.018)
        p, rot, a, b, descent = _grip(hand, local, rear, y, gap, uneven)
        p = origin - center + basis @ p
        r = basis @ rot
        yield [(p, r, a), (p - [0.0, 0.0, descent], r, b)]

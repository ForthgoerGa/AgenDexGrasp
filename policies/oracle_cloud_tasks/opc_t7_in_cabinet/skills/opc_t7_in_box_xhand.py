"""Vertical box extraction with opposed XHand pad fits adapted from the public R11 teacher."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, euler_xyz_to_matrix, forward_kinematics,
    hand_collision_spheres, hand_kinematic_frame, inverse_kinematics,
    kinematic_tree_from_embodiment,
)

from ._motion import cubic_spline_eval, quintic
from .cloud_policy import CloudFrame


@dataclass(frozen=True)
class _Box:
    lower_m: np.ndarray
    upper_m: np.ndarray
    floor_m: float
    rim_m: float
    clutter_m: np.ndarray

    @classmethod
    def observe(cls, environment_m: np.ndarray, target_m: np.ndarray) -> "_Box":
        low, high = target_m.min(0), target_m.max(0)
        xyz = np.asarray(environment_m, dtype=float)

        def planes(values: np.ndarray) -> np.ndarray:
            levels, counts = np.unique(np.rint(values * 1000), return_counts=True)
            if not len(counts):
                return np.empty(0)
            return levels[counts >= max(6, .19 * counts.max())] * .001

        floor = planes(xyz[xyz[:, 2] <= low[2] + .004, 2])
        if not len(floor):
            raise ValueError("missing support plane")
        floor_m = float(floor.max())
        if low[2] - floor_m > .006:
            levels, counts = np.unique(np.rint(xyz[:, 2] * 1000), return_counts=True)
            candidates = levels[counts >= max(12, .45 * counts.max())] * .001
            for level in candidates[::-1]:
                if not floor_m < level <= min(high[2] - .008, low[2] + .030):
                    continue
                face = xyz[np.abs(xyz[:, 2] - level) <= .0005, :2]
                if np.all(np.ptp(face, axis=0) >= .095):
                    floor_m = float(level)
                    break
        raised = xyz[xyz[:, 2] > floor_m + .004]
        lower, upper, tops = [], [], []
        for i in range(2):
            candidates = planes(raised[:, i])
            for sign, limit, sides in ((-1., low[i], lower), (1., high[i], upper)):
                near = candidates[sign * (candidates - limit) > -.004]
                for value in near[np.argsort(sign * near)]:
                    face = raised[np.abs(raised[:, i] - value) <= .0015]
                    span = np.quantile(face[:, 1 - i], [.20, .80])
                    if np.ptp(face[:, 2]) >= .038 and np.ptp(span) >= .055:
                        sides.append(value)
                        tops.append(np.quantile(face[:, 2], .997))
                        break
                else:
                    raise ValueError("missing box wall")
        lo, hi = np.asarray(lower), np.asarray(upper)
        if np.any(hi - lo < .075):
            raise ValueError("invalid box dimensions")
        inside = ((raised[:, :2] > lo + .002) & (raised[:, :2] < hi - .002)).all(1)
        obstacles = raised[inside]
        if len(obstacles):
            cells, inverse = np.unique(np.floor(obstacles[:, :2] / .006), axis=0, return_inverse=True)
            levels = np.full(len(cells), floor_m)
            np.maximum.at(levels, inverse.ravel(), obstacles[:, 2])
            obstacles = np.column_stack(((cells + .5) * .006, levels))
        return cls(lo, hi, floor_m, float(np.median(tops)), obstacles)

    def wall_gap(self, xyz: np.ndarray, radii: np.ndarray) -> np.ndarray:
        lateral = np.minimum(xyz[..., :2] - self.lower_m, self.upper_m - xyz[..., :2]).min(-1)
        return np.maximum(lateral, xyz[..., 2] - self.rim_m) - radii

    def obstacle_gap(self, xyz: np.ndarray, radii: np.ndarray) -> float:
        if not len(self.clutter_m):
            return .1
        dx, dy, dz = (xyz[:, None, :] - self.clutter_m).transpose(2, 0, 1)
        gap = np.maximum(np.hypot(dx, dy) - .004, dz) - radii[:, None]
        return float(gap.min())


@dataclass(frozen=True)
class _Approach:
    normal: int | None
    inward: np.ndarray
    scoop: bool

    @classmethod
    def observe(cls, points_m: np.ndarray, lower_m: np.ndarray, upper_m: np.ndarray,
                floor_m: float) -> "_Approach":
        low, high = np.quantile(points_m, (.001, .999), axis=0)
        gaps = np.minimum(low[:2] - lower_m, upper_m - high[:2])
        toward = lower_m + upper_m - low[:2] - high[:2]
        blocked = gaps < .050
        normal = int(np.argmin(gaps)) if blocked.any() else None
        if normal is not None:
            toward = np.sign(toward) * blocked
        inward = toward / max(1.e-6, np.linalg.norm(toward))
        return cls(normal, inward, bool(blocked.all() or high[2] - floor_m <= .028))

    @classmethod
    def for_pinch(cls, points_m: np.ndarray, box: _Box) -> "_Approach":
        approach = cls.observe(points_m, box.lower_m, box.upper_m, box.floor_m)
        gap = np.minimum(points_m[:, :2].min(0) - box.lower_m, box.upper_m - points_m[:, :2].max(0))
        if gap.min() >= .030:
            return cls(None, approach.inward, False)
        return approach

    def parallel(self, axes: np.ndarray) -> np.ndarray:
        if self.normal is None:
            return np.ones(len(axes), dtype=bool)
        return np.abs(axes[:, self.normal]) < 1.e-6


class _BoxController:
    def __init__(self, body: EmbodimentPublicSpec, arm_rate: float, finger_rate: float) -> None:
        self.body = body
        low, high = np.asarray(body.joint_limits_rad, dtype=float).T
        self.safe_rad = low + 2.e-4, high - 2.e-4
        rates = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        caps = [arm_rate] * body.arm_dof + [finger_rate] * body.hand_dof
        self.step_rad = np.array([min(cap, rates.get(name) or cap) / 120.
                                  for name, cap in zip(body.joint_names, caps, strict=True)])
        self.retry = 0
        self.previous: np.ndarray | None = None

    def begin_retry(self, index: int) -> None:
        if self.previous is not None or index < 1:
            raise ValueError("retry requires a fresh candidate and positive attempt index")
        self.retry = index

    def _command(self, frame: CloudFrame) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self.previous = np.clip(frame.q_rad, *self.safe_rad)
        if self.previous is None:
            raise ValueError("expected reset frame")
        desired = self._command(frame)
        delta = np.clip(desired - self.previous, -self.step_rad, self.step_rad)
        self.previous = np.clip(self.previous + delta, *self.safe_rad)
        return self.previous.copy()


class _Hand:
    def __init__(self, body: EmbodimentPublicSpec, initial_rad: np.ndarray) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.chain = arm_hand_chain_from_embodiment(body)
        names = self.chain.joint_names
        self.order = [names.index(n) for n in self.tree.active_joint_names]
        self.out = [names.index(n) for n in body.joint_names]
        self.limits = np.array(body.joint_limits_rad)[np.argsort(self.out)]
        self.home = np.clip(initial_rad[np.argsort(self.out)], *self.limits.T)
        self.arm = self.home[:body.arm_dof]
        rates = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        caps = np.r_[np.full(body.arm_dof, 3.14), np.full(body.hand_dof, 5.)]
        self.speed = np.minimum(caps, [rates.get(n) or cap for n, cap in zip(names, caps, strict=True)])
        lo, hi = self.limits[body.arm_dof:].T
        reserve = np.minimum(.035, .05 * (hi - lo))
        self.bounds = np.stack((lo + reserve, hi - reserve))
        self.neutral = np.clip(np.zeros(body.hand_dof), lo, hi)
        lo, hi = self.bounds
        self.flex = np.where(abs(lo) > hi, lo, hi)
        self.flex = np.where(abs(hi + lo) < 0.15 * (hi - lo), self.neutral, self.flex)
        frame = hand_kinematic_frame(
            self.tree, body.palm_link, body.fingertip_links, self.neutral, 0.48 * self.flex
        )
        self.basis = frame["canonical_to_palm_rot"]
        tips = np.array([frame["fingertip_open_palm_m"][t] for t in body.fingertip_links]) @ self.basis.T
        self.opponent = np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1))
        self.side = -np.ones(len(tips))
        self.side[self.opponent] = 1.0
        self.lateral = tips[:, 1].copy()
        self.lateral[self.opponent] = np.median(self.lateral[self.side < 0])
        self.center_y = self.lateral[self.opponent]
        parents = {j.child: j.parent for j in body.kinematic_joints}
        frames = self.frames(self.home)
        self.bases = []
        for tip in body.fingertip_links:
            base = parents[tip]
            while (
                base != body.palm_link
                and np.linalg.norm(frames[base][:3, 3] - frames[tip][:3, 3]) < 0.008
            ):
                base = parents[base]
            self.bases.append(base)
        joints = {j.child: j for j in body.kinematic_joints}
        self.rays = []
        for i, tip in enumerate(body.fingertip_links):
            link = tip
            while link != body.palm_link:
                j = joints[link]
                if j.joint_type != "fixed":
                    col = self.chain.hand_joint_names.index(j.mimic_joint or j.name)
                    self.rays.append((i, col, j))
                link = j.parent
        self.ray_ids = np.array([i for i, _, _ in self.rays], int)
        self.cols = np.array([k for _, k, _ in self.rays], int)
        self.axes = np.array([j.axis for _, _, j in self.rays], float)
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.axes *= np.array(
            [j.mimic_multiplier if j.mimic_joint else 1.0 for _, _, j in self.rays]
        )[:, None]
        self.sliding = np.array([j.joint_type == "prismatic" for _, _, j in self.rays])

        extension = []
        for tip, base in zip(body.fingertip_links, self.bases, strict=True):
            direction = frames[tip][:3, 3] - frames[base][:3, 3]
            direction /= max(1.e-6, np.linalg.norm(direction))
            for link, offset, radius in body.link_collision_spheres:
                if link == base:
                    xyz = frames[base][:3, :3] @ offset + frames[base][:3, 3]
                    extension.append(radius + (xyz - frames[tip][:3, 3]) @ direction)
        self.tip_allowance = np.clip(np.median(extension) if extension else .005, .002, .011)
        self.shapes: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}

    def frames(self, q: np.ndarray) -> dict[str, np.ndarray]:
        return self.tree.link_transforms(q[self.order], self.body.base_pose_world)

    def pads(self, hand: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, ...]:
        f = self.frames(np.concatenate((self.arm, hand)))
        palm = f[self.body.palm_link]
        tips = np.array([f[t][:3, 3] for t in self.body.fingertip_links])
        bases = np.array([f[t][:3, 3] for t in self.bases])
        transform = palm[:3, :3] @ rot.T
        direction = (tips - bases) @ transform
        direction /= np.maximum(1e-6, np.linalg.norm(direction, axis=1, keepdims=True))
        points = (tips - palm[:3, 3]) @ transform
        pivots = np.array([f[j.child] for _, _, j in self.rays])
        axes = np.einsum("ijk,ik->ij", pivots[:, :3, :3], self.axes)
        delta = np.cross(axes, tips[self.ray_ids] - pivots[:, :3, 3])
        delta[self.sliding] = axes[self.sliding]
        tangent = np.cross(axes @ transform, direction[self.ray_ids])
        tangent[self.sliding] = 0.0
        dp = np.zeros((len(tips), len(hand), 3))
        dt = np.zeros_like(dp)
        np.add.at(dp, (self.ray_ids, self.cols), delta @ transform)
        np.add.at(dt, (self.ray_ids, self.cols), tangent)
        return points, direction, dp, dt

    def pinch(self, width: float, lateral: float) -> tuple[np.ndarray, np.ndarray]:
        span = width / 2 + 0.006
        desired = self.lateral.copy()
        desired[self.opponent] += lateral

        def orient(angle: float) -> np.ndarray:
            return euler_xyz_to_matrix(0.0, -angle, 0.0) @ self.basis

        initial = 0.43 * self.flex
        curl = np.where(self.side < 0, 0.09, 0.39)

        def residual(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            h, pitch, u, depth = x[:-3], *x[-3:]
            tips, axes, dp, dt = self.pads(h, orient(pitch))
            err = np.r_[
                tips[:, 0] - u - self.side * span,
                0.55 * (tips[:, 2] - depth),
                0.7 * (tips[:, 1] - desired),
                0.026 * (axes[:, 0] + curl * self.side),
                0.018 * (axes[:, 2] - 0.96),
                0.005 * (h - initial),
                0.004 * (pitch - 0.85),
            ]
            jac = np.zeros((len(err), len(x)))
            jac[:-1, :-3] = np.vstack(
                (
                    dp[:, :, 0],
                    0.55 * dp[:, :, 2],
                    0.7 * dp[:, :, 1],
                    0.026 * dt[:, :, 0],
                    0.018 * dt[:, :, 2],
                    0.005 * np.eye(len(h)),
                )
            )
            m = len(tips)
            jac[: 5 * m, -3] = np.r_[
                -tips[:, 2], 0.55 * tips[:, 0], np.zeros(m), -0.026 * axes[:, 2], 0.018 * axes[:, 0]
            ]
            jac[:m, -2] = -1.0
            jac[m : 2 * m, -1] = -0.55
            jac[-1, -3] = 0.004
            return err, jac

        x = np.r_[initial, 0.9, -0.035, 0.14]
        bounds = np.column_stack((self.bounds, [[-0.1, -0.25, 0.02], [1.6, 0.25, 0.35]]))
        x = _fit(residual, x, bounds, 13)
        return orient(x[-3]), x[:-3]


def _fit(residual: Callable, x: np.ndarray, bounds: np.ndarray, iterations: int) -> np.ndarray:
    for _ in range(iterations):
        err, jac = residual(x)
        step = np.linalg.solve(jac.T @ jac + 2e-5 * np.eye(len(x)), -jac.T @ err)
        trial = np.clip(x + step / max(1.0, np.max(abs(step)) / 0.35), *bounds)
        if np.max(abs(trial - x)) < 1e-5:
            break
        x = trial
    return x


@dataclass(frozen=True)
class _Shape:
    rotation: np.ndarray
    opened: tuple[np.ndarray, ...]
    closed: tuple[np.ndarray, ...]
    touch: np.ndarray
    centers_m: np.ndarray
    radii_m: np.ndarray
    lowest_pad_m: float


def _shape(m: _Hand, width: float, lateral: float, roll: float, opening: float,
           lean: float, precision: bool, scale: float) -> _Shape:
    key = (width, lateral)
    if key not in m.shapes:
        m.shapes[key] = m.pinch(width, lateral)
    rot, ref = m.shapes[key]
    rot = euler_xyz_to_matrix(roll, 0.0, 0.0) @ euler_xyz_to_matrix(0.0, lean, 0.0) @ rot
    row = m.side < 0
    opp = m.opponent
    y = m.lateral.copy() - m.center_y - lateral
    y[opp] = 0.0
    wanted = np.column_stack((m.side * width / 2, y, np.minimum(0.0, y * np.sin(roll))))
    count = len(y)
    weight = np.tile([1.0, 0.28, 0.78], (count, 1))
    weight[opp] = [1.6, 1.0, 1.4]
    trans = np.tile(np.eye(3), (count, 1))
    bounds = np.column_stack((m.bounds, [[-0.26] * 3, [0.26] * 3]))

    def fit(h: np.ndarray, pos: np.ndarray, space: float, prior: float) -> tuple[np.ndarray, ...]:
        desired = wanted.copy()
        desired[:, 0] += space * m.side
        penalty = np.r_[np.full(len(ref), 0.009), np.full(3, prior)]
        initial = np.r_[h, pos]

        def error(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pts, _, dp, _ = m.pads(x[:-3], rot)
            e = (pts + x[-3:] - desired) * weight
            deriv = dp.transpose(0, 2, 1).reshape(-1, len(h))
            mat = np.column_stack((deriv, trans)) * weight.reshape(-1, 1)
            return np.r_[e.ravel(), penalty * (x - initial)], np.vstack((mat, np.diag(penalty)))

        v = _fit(error, initial, bounds, 9)
        q, p = v[:-3], v[-3:]
        pts = m.pads(q, rot)[0] + p
        return q, p, pts

    start = m.pads(ref, rot)[0]
    center = np.array(
        [0.5 * (start[opp, 0] + np.median(start[row, 0])), start[opp, 1], start[opp, 2]]
    )
    touch, p, _ = fit(ref, -center, 0.005, 0.08)
    opened = fit(touch, p, opening, 0.42)
    compression = np.clip(0.24 * width, 0.0075, 0.012)
    compression -= 0.60 * max(0.0, m.tip_allowance - 0.003)
    closed = fit(touch, p, -compression, 0.42)
    loaded = np.clip(touch + scale * (closed[0] - touch), *m.bounds)
    closed = loaded, closed[1], m.pads(loaded, rot)[0] + closed[1]
    if precision:
        dist = np.where(row, abs(y), np.inf)
        active = dist < 0.015
        active[dist.argmin()] = True
        active[opp] = True
        idle = np.ones_like(ref, dtype=bool)
        idle[m.cols[active[m.ray_ids]]] = False

        def fold(pose: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
            q, p, _ = pose
            q[idle] = (.855 * m.flex)[idle]
            return q, p, m.pads(q, rot)[0] + p

        opened = fold(opened)
        closed = fold(closed)
        touch[idle] = opened[0][idle]
    balls = []
    for q, origin, _ in (opened, closed):
        xyz, r = hand_collision_spheres(m.tree, q, palm_link=m.body.palm_link)
        balls.append((xyz @ rot.T + origin, r))
    midway = m.pads((opened[0] + closed[0]) / 2, rot)[0] + (opened[1] + closed[1]) / 2
    lowest = max(pts[:, 2].max() for pts in (opened[2], midway, closed[2]))
    return _Shape(rot, opened, closed, touch, np.vstack([a for a, _ in balls]),
                  np.concatenate([b for _, b in balls]), float(lowest))


@dataclass(frozen=True)
class _Pinch:
    cost: float
    center_m: np.ndarray
    rotation: np.ndarray
    entry_m: np.ndarray
    grip_m: np.ndarray
    shape: _Shape


def _upright(points_m: np.ndarray) -> bool:
    span_m = np.ptp(points_m, axis=0)
    return bool(span_m[2] > 1.5 * np.linalg.norm(span_m[:2]))


def _pinches(m: _Hand, box: _Box, points: np.ndarray, *, compact: bool = False) -> list[_Pinch]:
    low, high = points.min(0), points.max(0)
    height = high[2] - box.floor_m
    thin = height < .032
    depth = np.clip(.18 * height, .004, .015) + max(0., m.tip_allowance - .003)
    z = box.floor_m + .003 if thin else max(box.floor_m + depth, high[2] - .046)
    z = min(z, high[2] - .002)
    wall = np.minimum(low[:2] - box.lower_m, box.upper_m - high[:2])
    approach = _Approach.for_pinch(points, box)
    tight = approach.normal is not None
    yaw = np.arange(36) * np.pi / 36
    normals = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
    normals = np.vstack((normals, -normals))
    projection = points @ normals.T
    support = np.minimum.reduce([(projection + slope * (points[:, 2:] - z)).max(0)
                                 for slope in (0., .25, .6, 1., 2., 5.)])
    width = support + np.roll(support, len(yaw))
    oblong = width.max() > 1.85 * width.min()
    precision = thin or (oblong and wall.max() < .02)
    scale = 1.17 if thin else .91 if oblong else .82
    slender = thin and width.max() > 2.5 * width.min()
    if height < .014:
        scale = 1.36
    modes = [(.020, 0., .019, 0.), (.031, .24, .018, 0.), (.0, 0., .019, 0.),
             (-.018, 0., .018, 0.), (.030, -.22, .018, 0.), (.023, -.15, .021, .16)]
    if precision:
        modes = [(.022, .08, .013, .12), (.031, -.22, .013, .24),
                 (-.021, .20, .013, .19), (.030, .30, .016, .26)]
    if tight and precision:
        modes.extend([(.022, .08, .010, .02), (.032, -.12, .009, .11),
                      (-.022, .09, .010, .04), (.025, -.22, .009, .18)])
    if tight or len(box.clutter_m):
        modes.extend([(.031, -.34, .009, .30), (.031, -.53, .007, .20),
                      (-.020, .27, .011, .22), (.019, -.12, .012, .31),
                      (.033, -.35, .005, .49), (.029, .0, .010, .18)])
    if compact:
        modes = [(.030, 0., .009, .10), (.022, .08, .009, .22), (.018, -.15, .009, .20),
                 (-.019, .15, .009, .26), (.028, -.30, .008, .19)]
        precision = True
    if _upright(points):
        modes = [(lateral, roll, max(opening, .024), fold) for lateral, roll, opening, fold in modes]
    slopes = np.array([0., .4, .9, 1.5])
    planes = np.repeat(normals[::2], len(slopes), axis=0)
    planes[:, 2] = np.tile(slopes, len(planes) // len(slopes))
    planes /= np.linalg.norm(planes, axis=1)[:, None]
    boundary = (points @ planes.T).max(0)
    cache: dict[tuple[float, ...], _Shape] = {}
    options = []
    eligible = approach.parallel(normals)
    for i in np.argsort(width, kind="stable"):
        if not eligible[i]:
            continue
        if width[i] > min(.122, width[eligible].min() + (.014 if thin else .028)):
            break
        normal = normals[i]
        along = np.array([normal[1], -normal[0], 0.])
        frame = np.column_stack((normal, along, [0., 0., -1.]))
        u, v = projection[:, i], points @ along
        hi, lo = support[i], support[i] - width[i]
        near = points[:, 2] > z - .006
        left = v[(u <= lo + .005) & near]
        right = v[(u >= hi - .005) & near]
        if not len(left) or not len(right):
            continue
        a, b = max(left.min(), right.min()), min(left.max(), right.max())
        middle = (v.min() + v.max()) / 2
        patch = np.clip((a + b) / 2, middle - .021, middle + .021)
        stations = np.repeat([middle, patch, patch - .013, patch + .013, middle - .028, middle + .028], 3)
        centers = (stations[:, None] * along + normal * ((hi + lo) / 2 + np.tile([0., .004, -.004], 6))[:, None])
        centers[:, 2] = z
        size = np.clip(round(width[i] / .006) * .006, .024, .114)
        for mode in modes:
            key = size, *mode
            if key not in cache:
                cache[key] = _shape(m, *key, precision, scale)
            shape = cache[key]
            xyz = shape.centers_m @ frame.T
            radius = shape.radii_m
            lower = xyz[:, 2] + z - radius < box.rim_m + .004
            start = centers.copy()
            if tight:
                start[:, :2] += .004 * approach.inward
            pad_height = min(.29 * height, max(.0045, m.tip_allowance + .001))
            if compact:
                pad_height = min(.34 * height, pad_height + .001)
            start[:, 2] = max(z, box.floor_m + pad_height + shape.lowest_pad_m)
            end = start.copy()
            for location, part in zip((start, end), np.array_split(np.arange(len(radius)), 2), strict=True):
                indices = part[lower[part]]
                if len(indices):
                    xy, rad = xyz[indices, :2], radius[indices, None]
                    lower_xy = box.lower_m + .002 - (xy - rad).min(0)
                    upper_xy = box.upper_m - .002 - (xy + rad).max(0)
                    location[:, :2] = np.clip(location[:, :2], lower_xy, upper_xy)
            if approach.scoop:
                end[:, :2] += .005 * approach.inward
            travel = end[:, :2] - start[:, :2]
            distance = np.linalg.norm(travel, axis=1)
            end[:, :2] = start[:, :2] + travel * np.minimum(1., .012 / np.maximum(.001, distance))[:, None]
            diff = np.linalg.norm(start - centers, axis=1)
            end += np.array([0., 0., 0. if thin else np.clip(m.tip_allowance - .001, .002, .007)])
            entry = start[:, None] + shape.opened[2] @ frame.T
            contact = end[:, None] + shape.closed[2] @ frame.T
            gap = (entry @ planes.T - boundary).max(2).min(1)
            error = (contact @ planes.T - boundary).max(2)
            pad, row = error[:, m.opponent], error[:, m.side < 0].min(1)
            miss = np.maximum(pad, row)
            cost = (.55 * width[i] + .50 * max(0., a - b) + .34 * abs(stations - middle)
                    + 4.5 * np.maximum(.012 - gap, 0.) + 5. * np.maximum(miss + .006, 0.)
                    + .9 * abs(pad - row) + .65 * np.maximum(0., -.014 - error.min(1))
                    + .005 * abs(mode[1]) + .05 * abs(mode[0] - .019) + .25 * diff)
            if slender:
                second = np.partition(error[:, m.side < 0], 1, axis=1)[:, 1]
                cost += 1.5 * np.clip(second - .001, 0., .010)
            valid = (miss < .006) & (gap > -.008) & (diff < .032)
            for j in np.argsort(np.where(valid, cost, np.inf))[:6 if compact else 2]:
                if not valid[j]:
                    break
                sweep = xyz + np.repeat([start[j], end[j]], len(radius) // 2, axis=0)
                clearance = box.wall_gap(sweep, radius).min()
                if clearance < -.006:
                    continue
                obstacle = box.obstacle_gap(sweep, radius)
                score = cost[j] + 5. * max(.003 - obstacle, 0.) + 4. * max(.006 - clearance, 0.)
                if obstacle < .003:
                    entry_gap = box.obstacle_gap(entry[j], np.full(len(entry[j]), .010))
                    score += 10. * max(.001 - entry_gap, 0.)
                options.append(_Pinch(score, end[j], frame @ shape.rotation,
                                      start[j] + frame @ shape.opened[1],
                                      end[j] + frame @ shape.closed[1], shape))
    return sorted(options, key=lambda p: p.cost)


def _solve(m: _Hand, seed: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    q = inverse_kinematics(m.chain, seed, position, rotation, m.body.base_pose_world,
                           max_iters=32, damping=.018, joint_limits_rad=m.limits[:len(seed)])
    p, r = forward_kinematics(m.chain, q, m.body.base_pose_world)
    if np.linalg.norm(p - position) + .20 * np.linalg.norm(r - rotation) > .0015:
        raise ValueError("unreachable palm")
    return q


def _retime(m: _Hand, phases: list[np.ndarray]) -> tuple[np.ndarray, int]:
    paths, minima, weights = [], [], []
    for phase, weight in zip(phases, (70, 80, 53, 9, 25, 107), strict=True):
        knots = np.linspace(0., 1., len(phase))
        curve = cubic_spline_eval(knots, phase, quintic(np.linspace(0., 1., 121)))
        curve = np.clip(curve, *m.limits.T)
        paths.append(curve[1:])
        minima.append(np.max(abs(np.diff(curve, axis=0)) * 120. / m.speed, axis=1))
        weights.append(np.full(120, weight))
    path = np.vstack([m.home, *paths])
    minimum = np.concatenate(minima)
    spare = 354 - minimum.sum()
    if spare <= 0.:
        raise ValueError("joint rate budget")
    weight = np.concatenate(weights)
    duration = minimum + spare * weight / weight.sum()
    wrist = len(m.arm) - 1
    wrist_ticks = abs(np.diff(path[:, wrist])) * 120. / 1.94
    if np.maximum(wrist_ticks - duration, 0.).sum() > 16.:
        minimum = np.maximum(minimum, wrist_ticks)
        spare = 354 - minimum.sum()
        if spare < 18.:
            raise ValueError("insufficient time to settle wrist")
        duration = minimum + spare * weight / weight.sum()
    edges = np.r_[0., np.cumsum(duration)]
    rows = np.stack([np.interp(np.arange(1, 355), edges, col) for col in path.T], axis=1)
    return np.vstack([rows, np.tile(rows[-1], (127, 1))]), int(np.ceil(edges[360]))


def _shorten_wrist(m: _Hand, phases: tuple[np.ndarray, ...]) -> None:
    wrist = len(m.arm) - 1
    turn = 2. * np.pi * np.round((m.home[wrist] - phases[0][0, wrist]) / (2. * np.pi))
    if turn:
        lo, hi = m.limits[wrist]
        if all(np.all((a[:, wrist] + turn >= lo) & (a[:, wrist] + turn <= hi)) for a in phases):
            for phase in phases:
                phase[:, wrist] += turn


def _rim_crossing(box: _Box, previous_m: np.ndarray, pads_m: np.ndarray) -> bool:
    height_m = pads_m[:, 2] - box.rim_m
    fall_m = previous_m[:, 2] - pads_m[:, 2]
    approaching = (height_m > .010) & (height_m < .019) & (fall_m > .0015)
    travel = height_m / np.maximum(fall_m, .0015)
    at_rim_m = pads_m[:, :2] + travel[:, None] * (pads_m - previous_m)[:, :2]
    gap_m = np.minimum(at_rim_m - box.lower_m, box.upper_m - at_rim_m).min(1)
    return bool(np.any(approaching & (gap_m < .006)))


def _rim_inset(box: _Box, tips_m: np.ndarray, travel_m: np.ndarray) -> np.ndarray:
    lower = tips_m[:, :2].min(0) - box.lower_m
    upper = box.upper_m - tips_m[:, :2].max(0)
    slack = .5 * (lower + upper)
    margin = np.minimum(slack, .058)
    near = np.minimum(lower, upper) < .045
    shift = np.maximum(0., margin - lower) - np.maximum(0., margin - upper)
    return np.where(near & (shift * travel_m < 0.), np.clip(shift, -.038, .038), 0.)


def _route(m: _Hand, box: _Box, grasp: _Pinch, lift_m: float) -> tuple[np.ndarray, int]:
    r = grasp.rotation
    opened, closed = grasp.shape.opened[0], grasp.shape.closed[0]
    a, b = grasp.entry_m, grasp.grip_m
    seat = _solve(m, m.arm, a, r)
    grip = _solve(m, seat, b, r)
    start, end = np.r_[seat, opened], np.r_[grip, closed]

    def rise(q: np.ndarray, origin: np.ndarray, delta: np.ndarray,
             steps: int, tilt_rad: float = 0., inset_m: np.ndarray | None = None) -> np.ndarray:
        poses = [q]
        radial = grasp.center_m[:2] - m.body.base_pose_world.xyz_m[:2]
        axis = euler_xyz_to_matrix(0., 0., np.arctan2(radial[1], radial[0]))
        for t in np.linspace(0., 1., steps + 1)[1:]:
            tilt = axis @ euler_xyz_to_matrix(0., tilt_rad * t * t, 0.) @ axis.T
            point = origin + delta * t + (tilt - np.eye(3)) @ (b - grasp.center_m)
            if inset_m is not None:
                point[:2] += inset_m * quintic(np.clip((t - .25) / .58, 0., 1.))
            arm = _solve(m, poses[-1][:len(m.arm)], point, tilt @ r)
            poses.append(np.r_[arm, q[len(m.arm):]])
        return np.asarray(poses)

    dz = box.rim_m + .045 - grasp.center_m[2]
    tips = m.pads(opened, r)[0] + a
    home, orientation = forward_kinematics(m.chain, m.arm, m.body.base_pose_world)
    inset = _rim_inset(box, tips, a[:2] - home[:2])
    down = rise(start, a, np.array([0., 0., dz]), 9, inset_m=inset)[::-1]
    inward = .12 * ((box.lower_m + box.upper_m) * .5 - grasp.center_m[:2])
    inward *= min(1., .005 / max(.001, np.linalg.norm(inward)))
    peel = np.r_[inward, .015]
    lift = rise(end, b, peel, 3)
    for pitch in (0., -.24, -.45):
        try:
            up = rise(lift[-1], b + peel, np.array([0., 0., lift_m - peel[2]]), 12, pitch)
            break
        except ValueError:
            continue
    else:
        raise ValueError("lift unreachable")
    _shorten_wrist(m, (down, start[None], end[None], lift, up))
    transfer = np.stack([m.home, down[0]])
    if m.body.link_collision_spheres:
        def approach_gap(path: np.ndarray) -> float:
            return _clearance(m, box, cubic_spline_eval(np.linspace(0., 1., len(path)), path,
                                                         np.linspace(0., 1., 25)), stride=1)

        gap = approach_gap(transfer)
        if gap < .010:
            for height in (.125, .20):
                try:
                    via = _solve(m, m.arm, home + [0., 0., height], orientation)
                except ValueError:
                    continue
                staged = np.stack([m.home, np.r_[via, m.home[len(m.arm):]], down[0]])
                clearance = approach_gap(staged)
                if clearance > gap:
                    transfer, gap = staged, clearance
                if gap >= .010:
                    break
    return _retime(m, [transfer, down, np.stack([start, end]), np.stack([end, end]), lift, up])


def _clearance(m: _Hand, box: _Box, rows: np.ndarray, stride: int = 9) -> float:
    spheres = m.body.link_collision_spheres
    if not spheres:
        return .01
    links, offsets, radii = zip(*spheres, strict=True)
    local = np.column_stack((offsets, np.ones(len(links))))
    lo, hi = box.lower_m, box.upper_m
    lower = np.array([[lo[0] - .016, lo[1] - .016, box.floor_m],
                      [hi[0], lo[1] - .016, box.floor_m],
                      [lo[0], lo[1] - .016, box.floor_m],
                      [lo[0], hi[1], box.floor_m]])
    upper = np.array([[lo[0], hi[1] + .016, box.rim_m],
                      [hi[0] + .016, hi[1] + .016, box.rim_m],
                      [hi[0], lo[1], box.rim_m],
                      [hi[0], hi[1] + .016, box.rim_m]])
    best = np.inf
    for row in rows[:355:stride]:
        frames = m.frames(row)
        matrices = np.array([frames[n][:3] for n in links])
        points = np.einsum("ijk,ik->ij", matrices, local)[:, None]
        distance = np.linalg.norm(points - np.clip(points, lower, upper), axis=2)
        best = min(best, float((distance.min(1) - radii).min()))
    return best


def _clearance_reserve(m: _Hand, path: np.ndarray, start: int, height_m: float) -> np.ndarray:
    arm = len(m.arm)
    knots = np.linspace(start, 353, 10).round().astype(int)
    positions, rotations = forward_kinematics(m.chain, path[knots, :arm], m.body.base_pose_world)
    reserve = np.zeros_like(path[:, :arm])
    radial = positions[-1, :2] - m.body.base_pose_world.xyz_m[:2]
    axis = euler_xyz_to_matrix(0., 0., np.arctan2(radial[1], radial[0]))
    tip = m.pads(path[-1, arm:], np.eye(3))[0][m.opponent]
    for fraction, pitch in ((1., 0.), (.5, 0.), (1., -.20), (1., -.32), (.5, -.16)):
        offsets = [np.zeros(arm)]
        try:
            for k in range(1, len(knots)):
                progress = quintic(k / (len(knots) - 1))
                dz = height_m * fraction * progress
                nominal = path[knots[k], :arm]
                rot = rotations[k]
                if pitch:
                    rot = axis @ euler_xyz_to_matrix(0., pitch * progress, 0.) @ axis.T @ rot
                target = positions[k] + [0., 0., dz] + (rotations[k] - rot) @ tip
                raised = _solve(m, nominal, target, rot)
                offsets.append(raised - nominal)
        except ValueError:
            continue
        delta = cubic_spline_eval(knots, np.asarray(offsets), np.arange(start, len(path)))
        rows = path[start:, :arm] + delta
        speed = np.max(abs(np.diff(rows, axis=0)), axis=0) * 120.
        lo, hi = m.limits[:arm].T
        if np.all(speed <= m.speed[:arm]) and np.all((rows >= lo) & (rows <= hi)):
            reserve[start:] = delta
            break
    return reserve


def _tilt_risk(target_m: np.ndarray, initial_span_m: float) -> float:
    span = np.ptp(target_m[:, 2])
    return float(np.clip((span - initial_span_m - .012) / .028, 0., 1.))


def _opposed_gap(points_m: np.ndarray, pads_m: np.ndarray, opponent: int) -> float:
    distances = np.linalg.norm(pads_m[:, None] - points_m, axis=2).min(1)
    return float(max(distances[opponent], np.delete(distances, opponent).min()))


def _nearby_grasps(m: _Hand, box: _Box, points_m: np.ndarray,
                   original: _Pinch) -> list[_Pinch]:
    shape = original.shape
    rotation = original.rotation @ shape.rotation.T
    entry = shape.opened[2] @ rotation.T + original.entry_m - rotation @ shape.opened[1]
    contact = shape.closed[2] @ rotation.T + original.grip_m - rotation @ shape.closed[1]
    envelope = shape.centers_m @ rotation.T
    anchor = np.stack((original.entry_m - rotation @ shape.opened[1],
                       original.grip_m - rotation @ shape.closed[1]))
    envelope += np.repeat(anchor, len(envelope) // 2, axis=0)
    radius = np.full(len(entry), .010)
    proposals = []
    for lateral_m in (0., .005, -.005, .010, -.010, .020, -.020, .030, -.030, .040, -.040):
        shift = lateral_m * rotation[:, 1]
        opened, closed = entry + shift, contact + shift
        wall = box.wall_gap(envelope + shift, shape.radii_m).min()
        obstacle = box.obstacle_gap(opened, radius)
        if wall < -.004 or obstacle < -.002:
            continue
        gap = _opposed_gap(points_m, closed, m.opponent)
        if gap > .010:
            continue
        delta = points_m[None] - opened[:, None]
        lateral = np.linalg.norm(delta[:, :, :2], axis=2)
        clearance = np.maximum(lateral, -delta[:, :, 2]).min()
        if clearance < .006:
            continue
        cost = (.3 * abs(lateral_m) + gap + 2. * max(.005 - wall, 0.)
                + 3. * max(.004 - obstacle, 0.) + max(.012 - clearance, 0.))
        proposals.append(_Pinch(cost, original.center_m + shift, original.rotation,
                                original.entry_m + shift, original.grip_m + shift, shape))
    return proposals


def _needs_support(points_m: np.ndarray, pads_m: np.ndarray, opponent: int) -> bool:
    height = np.ptp(points_m[:, 2])
    if height > .038:
        return False
    thumb = pads_m[opponent]
    row = np.delete(pads_m, opponent, axis=0)
    active = row[row[:, 2] < thumb[2] + .018]
    if len(active) < 2 or height < .012:
        return True
    if height > .025:
        return False
    axis = active[0, :2] - active[-1, :2]
    span = (points_m[:, :2] - thumb[:2]) @ axis
    return bool(abs(np.median(span)) > .11 * np.ptp(span))


def _shallow_patch(points_m: np.ndarray, floor_m: float) -> bool:
    height = np.ptp(points_m[:, 2])
    if height >= .035:
        return False
    directions = np.arange(36) * np.pi / 36
    spans = np.ptp(points_m[:, :2] @ np.stack((np.cos(directions), np.sin(directions))), axis=0)
    embedded = np.quantile(points_m[:, 2], .05) < floor_m - .002
    broad = spans.min() > .060
    return bool(height < .012 or spans.min() < .040 or broad or embedded)


def _purchase(points_m: np.ndarray, pads_m: np.ndarray, sides: np.ndarray) -> float:
    dx, dy, dz = (points_m[None] - pads_m[:, None]).transpose(2, 0, 1)
    reach = dx * sides[:, None]
    near = (abs(dy) < .007) & (reach > 0.) & (reach < .022)
    above = np.where(near, -dz, -.010).max(1)
    return float(min(above[sides > 0].max(), np.partition(above[sides < 0], -2)[-2]))


def _edge_support(points_m: np.ndarray, pads_m: np.ndarray, sides: np.ndarray) -> np.ndarray:
    dx, dy, dz = (points_m[None] - pads_m[:, None]).transpose(2, 0, 1)
    local = (abs(dy) <= .008) & (dz <= .002) & (abs(dx) <= .022)
    support = np.where(local, sides[:, None] * dx - np.maximum(dz, 0.), -np.inf).max(1)
    nearby = (dx**2 + dy**2 + dz**2).min(1) <= .010**2
    return np.where(nearby, support, -np.inf)


def _sections(m: _Hand, box: _Box, points_m: np.ndarray, *, balance: bool = False,
              shallow: bool = False, retry: int = 0) -> list[_Pinch]:
    approach = _Approach.for_pinch(points_m, box)
    yaw = np.arange(36) * np.pi / 36
    if retry and approach.normal is None:
        yaw += np.pi / 72
    axes = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)))
    widths = np.ptp(points_m @ axes.T, axis=0)
    top_m = points_m[:, 2].max()
    height = top_m - box.floor_m
    depth = np.clip(.17 * height, .0035, .015)
    modes = [(lateral, opening, lean) for lateral in (.022, -.020)
             for opening, lean in ((.016, .12), (.010, .26), (.013, -.06))]
    scale = 1.22 if height < .032 else .93
    slender = height < .025 and widths.max() > 3.0 * widths.min()
    if balance and slender:
        scale = 1.37
    if shallow:
        depth = np.clip(.16 * height, .0035, .005)
        modes = [(lat, opening, lean) for lat in (.022, -.020)
                 for opening, lean in ((.014, .18), (.010, .12), (.008, .24), (.012, .0))]
        if slender:
            modes.extend((lat, .006, .15) for lat in (.022, -.020))
    shapes: dict[tuple[float, ...], _Shape] = {}
    proposals = []
    order = np.argsort(widths, kind="stable")
    for i in order[approach.parallel(axes[order])][:4]:
        for normal in (axes[i], -axes[i]):
            along = np.array([normal[1], -normal[0], 0.])
            frame = np.column_stack((normal, along, [0., 0., -1.]))
            u, v, _ = (points_m @ frame).T
            mid = .5 * (v.min() + v.max())
            center_v = np.median(v) if balance else mid
            shifts = (0., -.012, .012, -.024, .024)
            if balance:
                shifts += (-.005, .005, -.035, .035)
            if shallow:
                shifts = (0., .006, -.006, .014, -.014, .023, -.023, .032, -.032)
            for shift in shifts:
                station = center_v + shift
                local = u[abs(v - station) < .020]
                if not len(local) or not .009 < np.ptp(local) < .112:
                    continue
                width = np.clip(round(np.ptp(local) / .006) * .006, .024, .108)
                origin = .5 * (local.max() + local.min()) * normal + station * along
                for lateral, opening, lean in modes:
                    key = width, lateral, opening, lean
                    if key not in shapes:
                        shapes[key] = _shape(m, width, lateral, 0., opening, lean, True, scale)
                    shape = shapes[key]
                    center = origin.copy()
                    center[2] = max(box.floor_m + depth + shape.lowest_pad_m, top_m - .046)
                    sweep = center + shape.centers_m @ frame.T
                    wall = box.wall_gap(sweep, shape.radii_m).min()
                    if wall < .002:
                        continue
                    local_m = (points_m - center) @ frame
                    contact = shape.closed[2]
                    support = _edge_support(local_m, contact, m.side)
                    second = np.partition(support[m.side < 0], -2)[-2]
                    worst = min(support[m.opponent], second)
                    if worst < -.002:
                        continue
                    entry = shape.opened[2]
                    delta = local_m[None] - entry[:, None]
                    gap = np.maximum(np.linalg.norm(delta[:, :, :2], axis=2), delta[:, :, 2]).min()
                    if gap < .007:
                        continue
                    obstacle = box.obstacle_gap(center + entry @ frame.T, np.full(len(entry), .010))
                    if obstacle < -.001:
                        continue
                    cost = (.38 * abs(shift) + .20 * width + 1.5 * max(.009 - worst, 0.)
                            + 2. * max(.023 - wall, 0.) + 2. * max(.006 - obstacle, 0.)
                            + 2. * max(.013 - gap, 0.))
                    if balance:
                        cost += 1.35 * abs(shift) + .22 * (widths[i] - widths.min())
                    if shallow:
                        purchase = _purchase(local_m, contact, m.side)
                        if purchase < .001:
                            continue
                        cost += 3. * max(.013 - purchase, 0.) + .8 * max(0., widths[i] - widths.min())
                        if slender:
                            cost += 2. * abs(shift)
                    if retry:
                        alternate = min(.016, .15 * np.ptp(v)) * (1. if retry % 2 else -1.)
                        cost += 4. * abs(shift - alternate)
                    drag_m = np.r_[.005 * approach.inward, 0.] if approach.scoop else np.zeros(3)
                    proposals.append(_Pinch(cost, center + drag_m, frame @ shape.rotation,
                                            center + frame @ shape.opened[1],
                                            center + drag_m + frame @ shape.closed[1], shape))
    return proposals


def _plan(m: _Hand, box: _Box, target_m: np.ndarray, *, retry: int = 0) -> tuple[np.ndarray, int, np.ndarray]:
    lift = box.rim_m - min(box.floor_m, target_m[:, 2].min()) + .075
    options = _pinches(m, box, target_m, compact=bool(retry % 2))
    _, rotation = forward_kinematics(m.chain, m.arm, m.body.base_pose_world)

    def rank(pinch: _Pinch) -> float:
        turn = np.linalg.norm(pinch.rotation - rotation)
        return float(pinch.cost + .004 * turn + .001 * max(0., turn - 2.))

    ranked = sorted(options, key=rank)
    best, winner = np.inf, None
    selected = None
    seen = set()
    for grasp in ranked:
        key = tuple(np.round(np.r_[grasp.entry_m, grasp.rotation.ravel()], 4))
        if key in seen:
            continue
        if winner is not None and len(seen) >= 12 and best < grasp.cost + .012:
            break
        if len(seen) >= 52:
            break
        if grasp.cost >= best:
            continue
        seen.add(key)
        try:
            rows, tick = _route(m, box, grasp, lift)
        except ValueError:
            continue
        gap = _clearance(m, box, rows)
        if gap < -.010:
            continue
        travel = np.max(abs(rows[:tick, :len(m.arm)] - m.arm))
        lift_time = (354 - tick) / 120.
        cost = (grasp.cost + .002 * np.linalg.norm(grasp.rotation - rotation)
                + .004 * travel + 2. * max(.004 - gap, 0.) + .16 * max(.72 - lift_time, 0.))
        if cost < best:
            winner = rows, tick, grasp.shape.closed[0] - grasp.shape.touch
            selected = grasp
            best = cost
        if gap >= .004 and travel < 1.85 and cost <= best + .001:
            break
    latest_close = 354 - 102
    balance = False
    if selected is not None:
        contact = m.pads(selected.shape.closed[0], selected.rotation)[0] + selected.grip_m
        balance = _needs_support(target_m, contact, m.opponent)
    tight = winner is None or _clearance(m, box, winner[0]) < .004
    thin = target_m[:, 2].max() - box.floor_m < .018
    shallow = _shallow_patch(target_m, box.floor_m)
    searches = [(True, True)] if shallow or retry or winner is None else []
    if balance or (thin and tight) or winner is None:
        searches.append((True, False))
    if tight or thin or (winner is not None and winner[1] > latest_close):
        searches.append((False, False))
    for centered, refine in searches:
        sections = _sections(m, box, target_m, balance=centered, shallow=refine,
                             retry=retry)
        sections.sort(key=lambda p: p.cost + .015 * np.linalg.norm(p.rotation - rotation))
        deadline = latest_close
        if centered and winner is not None:
            deadline = max(deadline, min(winner[1], 266))
        for option in sections[:24]:
            try:
                rows, tick = _route(m, box, option, lift)
            except ValueError:
                continue
            if tick <= deadline and _clearance(m, box, rows, stride=1) >= .004:
                return rows, tick, option.shape.closed[0] - option.shape.touch
    if winner is None or selected is None:
        return np.tile(m.home, (481, 1)), 481, np.zeros(m.body.hand_dof)
    entry = m.pads(selected.shape.opened[0], selected.rotation)[0] + selected.entry_m
    contact = m.pads(selected.shape.closed[0], selected.rotation)[0] + selected.grip_m
    blocked = box.obstacle_gap(entry, np.full(len(entry), .010)) < -.002
    unsupported = _opposed_gap(target_m, contact, m.opponent) > .011
    if blocked or unsupported:
        alternatives = _nearby_grasps(m, box, target_m, selected)
        for option in ranked[:18]:
            alternatives.extend(_nearby_grasps(m, box, target_m, option))
        if blocked:
            compact = _pinches(m, box, target_m, compact=True)
            for option in compact[:24]:
                alternatives.extend(_nearby_grasps(m, box, target_m, option))
        tried = set()
        for option in sorted(alternatives, key=lambda p: p.cost):
            key = tuple(np.round(np.r_[option.entry_m, option.rotation.ravel()], 4))
            if key in tried:
                continue
            if len(tried) >= 40:
                break
            tried.add(key)
            try:
                rows, tick = _route(m, box, option, lift)
            except ValueError:
                continue
            if tick < 280 and _clearance(m, box, rows) >= -.006:
                return rows, tick, option.shape.closed[0] - option.shape.touch
    return winner


def _grip_deficit(points_m: np.ndarray, pads_m: np.ndarray, opponent: int) -> float:
    delta = points_m[None] - pads_m[:, None]
    distance_m = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))
    row = int(np.argmin(np.where(np.arange(len(pads_m)) == opponent, np.inf, distance_m)))
    axis = pads_m[opponent, :2] - pads_m[row, :2]
    width_m = float(np.linalg.norm(axis))
    if width_m <= .012 or min(distance_m[row], distance_m[opponent]) > .012:
        return 0.
    axis /= width_m
    projection_m = delta[row, :, :2] @ axis
    lateral_m = delta[row, :, :2] @ np.array([-axis[1], axis[0]])
    between = (projection_m > 0.) & (projection_m < width_m) & (abs(lateral_m) < .012)
    if not np.any(between & (abs(delta[row, :, 2]) < .010) & (abs(delta[opponent, :, 2]) < .010)):
        return 0.
    gap_m = max(distance_m[opponent], distance_m[row])
    return float(np.clip((gap_m - .009) / .006, 0., 1.) * np.clip((.025 - gap_m) / .006, 0., 1.))


def _closing_deficit(m: _Hand, measured: np.ndarray, command: np.ndarray) -> float:
    def aperture(hand: np.ndarray) -> float:
        pads = m.pads(hand, np.eye(3))[0]
        return float(np.linalg.norm(pads[m.side < 0] - pads[m.opponent], axis=1).min())

    blocked_m = aperture(measured) - aperture(command)
    return float(np.clip((.006 - blocked_m) / .004, 0., 1.))


class Candidate(_BoxController):
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 12 or not bodies[0].kinematic_joints:
            raise ValueError("expected a single calibrated XHand")
        super().__init__(bodies[0], 3.14, 5.)
        self.model: _Hand | None = None
        self.path: np.ndarray | None = None
        self.peak_m = -np.inf
        self.extra_rad = np.zeros(12)
        self.delay = 0
        self.reserve: np.ndarray | None = None
        self.tilt = 0.
        self.extra_lift = 0.
        self.squeeze = 0.
        self.shallow = False
        self.reverse_tick: int | None = None
        self.last_pads_m: np.ndarray | None = None

    def _command(self, frame: CloudFrame) -> np.ndarray:
        target, = frame.targets_m
        if self.model is None:
            self.model = _Hand(self.body, frame.q_rad)
            points = target.astype(float)
            try:
                box = _Box.observe(frame.environment_m, points)
            except ValueError:
                self.path, self.closure_tick = np.tile(self.model.home, (481, 1)), 481
            else:
                if self.retry and np.quantile(points[:, 2], .01) > box.floor_m + .006:
                    self.path, self.closure_tick = np.tile(self.model.home, (481, 1)), 481
                    return self.model.home[self.model.out]
                self.path, self.closure_tick, self.preload = _plan(self.model, box, points, retry=self.retry)
                self.initial_span_m = float(np.ptp(points[:, 2]))
                if self.closure_tick < 300:
                    self.reserve_start = max(280, self.closure_tick + 14)
                    self.shallow = self.initial_span_m < .038 and _shallow_patch(points, box.floor_m)
                    travel = .070 if self.shallow else .045
                    self.reserve = _clearance_reserve(self.model, self.path, self.reserve_start, travel)
                    raised = self.path[self.reserve_start:354].copy()
                    raised[:, :self.body.arm_dof] += self.reserve[self.reserve_start:354]
                    if _clearance(self.model, box, raised, stride=3) < -.010:
                        self.reserve.fill(0.)
                    self.box = box
                    self.rim_m = box.rim_m
                    palm_path, _ = forward_kinematics(self.model.chain, self.path[:, :self.body.arm_dof],
                                                     self.body.base_pose_world)
                    self.entry_tick = int(np.argmax(palm_path[:self.closure_tick, 2]))
                    self.end_z_m = palm_path[-1, 2]
        m = self.model
        assert self.path is not None
        arm = len(m.arm)
        q = frame.q_rad[np.argsort(m.out)]
        tick = frame.tick - self.delay
        if 0 < tick < self.closure_tick and self.delay < 6:
            lag = np.max(abs(q[:arm] - self.path[tick - 1, :arm]))
            if lag > .18:
                self.delay += 1
                assert self.previous is not None
                return self.previous
        row = self.path[tick].copy()
        if self.reserve is not None and (tick < self.closure_tick or self.reverse_tick is not None):
            assert self.previous is not None
            last = self.previous[np.argsort(m.out)]
            if self.reverse_tick is None and self.entry_tick < tick < self.closure_tick - 20:
                deflection = q[arm:] - last[arm:]
                motion = (q[arm:] - self.last_hand) * np.sign(deflection)
                if self.delay < 6:
                    palm, rotation = forward_kinematics(m.chain, q[:arm], self.body.base_pose_world)
                    pads = m.pads(q[arm:], rotation)[0] + palm
                    previous = self.last_pads_m
                    self.last_pads_m = pads
                    if previous is not None and _rim_crossing(self.box, previous, pads):
                        self.delay += 1
                        self.last_hand = q[arm:]
                        return self.previous
                if np.any((abs(deflection) > .09) & (motion > .006)):
                    palm, rotation = forward_kinematics(m.chain, q[:arm], self.body.base_pose_world)
                    pads = m.pads(q[arm:], rotation)[0] + palm
                    height = pads[:, 2].min()
                    rim_contact = abs(height - self.rim_m) < .040
                    tall_contact = self.initial_span_m > .070 and target[:, 2].max() - .035 < height < self.rim_m
                    if rim_contact or tall_contact:
                        self.reverse_tick = tick
            self.last_hand = q[arm:]
            if self.reverse_tick is not None:
                back = max(self.entry_tick, 2 * self.reverse_tick - tick)
                row = self.path[back].copy()
                row[arm:] = np.clip(row[arm:], q[arm:] - .06, q[arm:] + .06)
                return row[m.out]
        if tick >= self.closure_tick:
            palm, rotation = forward_kinematics(m.chain, q[:arm], self.body.base_pose_world)
            if self.peak_m == -np.inf:
                self.up = rotation[2]
            relative = float(np.median((target - palm) @ (rotation @ self.up)))
            self.peak_m = max(self.peak_m, relative)
            slip = np.clip((self.peak_m - relative - .002) / .009, 0., 1.)
            if self.reserve is not None:
                if self.initial_span_m < .038:
                    self.tilt = max(self.tilt, _tilt_risk(target, self.initial_span_m))
                if tick == self.reserve_start:
                    bottom_m = np.quantile(target[:, 2], .01)
                    predicted_m = bottom_m + self.end_z_m - palm[2]
                    need = np.clip((self.rim_m + .054 - predicted_m) / .025, 0., 1.)
                    self.extra_lift = max(self.tilt, float(need))
                row[:arm] += self.extra_lift * self.reserve[tick]
            lag = np.maximum(0., (row[arm:] - q[arm:]) * np.sign(self.preload))
            if 4 <= tick - self.closure_tick <= 14:
                deficit = _closing_deficit(m, q[arm:], row[arm:] + self.extra_rad)
                if not self.shallow and deficit > 0.:
                    pads_m = m.pads(q[arm:], rotation)[0] + palm
                    deficit *= _grip_deficit(target, pads_m, m.opponent)
                self.squeeze = max(self.squeeze, deficit)
            amount = (.12 + .58 * slip) * np.clip((.20 - lag) / .14, 0., 1.)
            if self.squeeze:
                amount = np.maximum(amount, .58 * self.squeeze * np.clip((.16 - lag) / .10, 0., 1.))
            if self.peak_m - relative > .016:
                pads_m = m.pads(q[arm:], rotation)[0] + palm
                if _opposed_gap(target, pads_m, m.opponent) < .016:
                    self.squeeze = 1.
                    amount = np.maximum(amount, .86 * np.clip((.20 - lag) / .12, 0., 1.))
            amount += .25 * self.tilt * np.clip((.32 - lag) / .15, 0., 1.)
            rate = np.minimum(m.speed[arm:] / 120., .006)
            self.extra_rad += np.clip(amount * self.preload - self.extra_rad, -rate, rate)
            row[arm:] = np.clip(row[arm:] + self.extra_rad, *m.bounds)
        return row[m.out]

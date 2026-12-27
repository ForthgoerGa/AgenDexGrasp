"""Top-down Wuji extraction from a single segmented target and unlabelled surroundings."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics,
    is_thumb_link, kinematic_tree_from_embodiment,
)

from .cloud_policy import CloudFrame


@dataclass(frozen=True)
class _Box:
    lower_m: np.ndarray
    upper_m: np.ndarray
    floor_m: float
    rim_m: float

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
        return cls(lo, hi, floor_m, float(np.median(tops)))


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


def _box_levels(environment_m: np.ndarray, bottom_m: np.ndarray) -> tuple[float, float]:
    local = environment_m[np.max(np.abs(environment_m[:, :2] - bottom_m[:2]), axis=1) < .45]
    below = local[local[:, 2] <= bottom_m[2] + .008, 2]
    floor_m = float(bottom_m[2])
    if len(below):
        bins, counts = np.unique(np.rint(below * 500.), return_counts=True)
        floor_m = float(bins[counts >= .35 * counts.max()].max()) / 500.
    elevated = local[local[:, 2] > floor_m + .009]
    if not len(elevated):
        return floor_m, floor_m + .12
    heights = []
    for axis in (0, 1):
        coord = elevated[:, axis]
        bins, counts = np.unique(np.rint(coord * 250.), return_counts=True)
        for side in (-1., 1.):
            eligible = side * (bins / 250. - bottom_m[axis]) > .035
            if not eligible.any():
                continue
            peak_m = bins[np.argmax(counts * eligible)] / 250.
            panel = elevated[np.abs(coord - peak_m) < .003]
            if len(panel) >= 8 and np.ptp(panel[:, 1 - axis]) > .11:
                heights.append(np.quantile(panel[:, 2], .995))
    rim_m = np.median(heights) if heights else np.quantile(elevated[:, 2], .99)
    return floor_m, float(rim_m)


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(1e-9, float(np.linalg.norm(vector)))


def _yaw(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def _section(target_m: np.ndarray, floor_m: float) -> tuple[np.ndarray, float]:
    low, high = np.quantile(target_m[:, 2], (.01, .99))
    height_m = high - low
    pad_height_m = np.clip(.5 * height_m, .009, .0105)
    level_m = max(pad_height_m, .34 * height_m + low - floor_m, high - floor_m - .043)
    band = target_m[np.abs(target_m[:, 2] - floor_m - level_m) < max(.004, .15 * height_m)]
    if len(band) < 12:
        band = target_m
    return band, float(level_m)


def _patch(band: np.ndarray) -> tuple[float, float, np.ndarray]:
    lo, hi = np.quantile(band[:, :2], (.015, .985), axis=0)
    center = (lo + hi) / 2.
    depth_m = hi[1] - lo[1]
    if depth_m > .06:
        center[1] = np.clip(np.median(band[:, 1]), lo[1] + .024, hi[1] - .024)
    local = band[np.abs(band[:, 1] - center[1]) < .018]
    if len(local) >= 16:
        lo[0], hi[0] = np.quantile(local[:, 0], (.02, .98))
        center[0] = .5 * (lo[0] + hi[0])
    return float(hi[0] - lo[0]), float(depth_m), center


def _inset_band(band_m: np.ndarray, box: _Box) -> np.ndarray:
    margins = np.minimum(band_m[:, :2] - box.lower_m, box.upper_m - band_m[:, :2])
    distance_m = margins.min(axis=1)
    if distance_m.min() >= .024:
        return band_m[:0]
    strip = band_m[distance_m >= max(.024, distance_m.max() - .048)]
    return strip if len(strip) >= 32 else band_m[:0]


def _face_angles(target_m: np.ndarray) -> tuple[float, float]:
    angles = np.arange(180) * (np.pi / 360.)
    axes = np.array([np.cos(angles), np.sin(angles)])
    xy_m = target_m[:, :2].astype(float)
    xy_m -= xy_m.mean(0)
    widths = np.ptp(xy_m @ axes, axis=0)
    depths = np.ptp(xy_m @ np.vstack((-axes[1], axes[0])), axis=0)
    angle = float(angles[np.argmin(widths * depths)])
    return angle, angle + np.pi / 2.


def _opposition_error(band: np.ndarray, width_m: float) -> float:
    edges = []
    for y_m in (-.011, 0., .011):
        stripe = band[np.abs(band[:, 1] - y_m) <= .006, 0]
        if len(stripe) < 4:
            return .012
        edges.append(np.quantile(stripe, (.03, .97)))
    left, right = np.asarray(edges).T
    slope_m = max(abs(left[2] - left[0]), abs(right[2] - right[0]))
    missing_m = max(0., width_m * .5 - min(-left[1], right[0], right[2]))
    return float(slope_m + missing_m)


def _seat_pads(target_m: np.ndarray, tips_m: np.ndarray, depth_m: float,
               *, sweep_m: np.ndarray | None = None,
               columns_m: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    low_wall = sweep_m is not None
    span_m = np.clip(.5 * depth_m - .020, 0., .028 if low_wall else .016)
    shifts_m = np.linspace(-span_m, span_m, 15 if low_wall else 9)
    radius_m = .008
    side = np.array([-1., 1., 1.])
    local = target_m[np.abs(target_m[:, 2] - np.mean(tips_m[:, 2])) <= radius_m + np.ptp(tips_m[:, 2])]
    if not len(local):
        return np.zeros(3), .022
    dx, dy, dz = (local[np.argsort(local[:, 2]), None, :] - tips_m).T
    radial_sq = radius_m ** 2 - dz ** 2 - (dy - shifts_m[:, None, None]) ** 2
    travel = dx * side[:, None] + np.sqrt(np.maximum(radial_sq, 0.))
    travel = np.where(radial_sq >= 0., travel, -np.inf)
    extent_m = np.maximum(travel.max(axis=2), -.040 if low_wall else -.010)
    near = travel >= extent_m[:, :, None] - .001
    low_m = np.sum(near * dz, axis=2) / np.maximum(1, near.sum(axis=2))
    correction_m = np.clip(.5 * (extent_m[:, 1:].mean(1) - extent_m[:, 0]), -.003, .003)
    overlap_m = extent_m - correction_m[:, None] * side
    imbalance_m = np.ptp(overlap_m, axis=1)
    miss_m = np.maximum(0., .003 - overlap_m.min(axis=1))
    excess_m = np.maximum(0., overlap_m.max(axis=1) - .007)
    slope_m = np.maximum(0., -.001 - low_m).sum(axis=1)
    cost = imbalance_m + 5. * miss_m + 2. * excess_m + 1.2 * slope_m + .32 * np.abs(shifts_m)
    if low_wall:
        cost += 3. * np.maximum(0., -.001 - low_m).max(axis=1) + slope_m
        cost += 14. * np.maximum(0., .001 - overlap_m.min(axis=1))
    if sweep_m is not None and columns_m is not None and len(columns_m):
        for index, shift_m in enumerate(shifts_m):
            path = sweep_m + [correction_m[index], shift_m, 0.]
            cost[index] += 5. * max(0., .013 - _pad_clearance_m(columns_m, path))
    index = int(np.argmin(cost))
    return np.array([correction_m[index], shifts_m[index], 0.]), float(cost[index])


def _balance_cost_m(tips_m: np.ndarray, center_m: np.ndarray, radius_m: float) -> float:
    across_m = tips_m[1:3].mean(0) - tips_m[0]
    width_m = np.linalg.norm(across_m[:2])
    direction = _unit(across_m[:2])
    offset_m = center_m[:2] - tips_m[0, :2]
    lever_m = abs(offset_m @ np.array([-direction[1], direction[0]]))
    span_excess_m = max(0., width_m - 6. * radius_m)
    return float(9. * span_excess_m + 12. * max(0., lever_m - radius_m))


def _carry_reserve_m(target_m: np.ndarray) -> float:
    lo, hi = np.quantile(target_m, (.005, .995), axis=0)
    span_m = hi - lo
    downward_m = .5 * (np.linalg.norm(span_m) - span_m[2])
    return float(np.clip(downward_m - .012, 0., .032))


def _lift_fraction(tick: int, shallow: float = 0., closing: float = 0.) -> float:
    delay = 7. * closing
    duration = 98. + 10. * max(shallow, closing) - delay
    t = np.clip((tick - 250 - delay) / duration, 0., 1.)
    return float(t ** 3 * (10. - 15. * t + 6. * t ** 2))


def _shallow_grasp(height_m: float, pad_radius_m: float) -> float:
    return float(np.clip((2.5 * pad_radius_m - height_m) / pad_radius_m, 0., 1.))


def _settling_delay(aperture_change_m: float, pad_radius_m: float) -> float:
    return float(np.clip(3. * (aperture_change_m / pad_radius_m - .25), 0., 1.))


class _Pads:
    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.tree = kinematic_tree_from_embodiment(body)
        self.palm = body.palm_link
        self.order = [body.joint_names.index(name) for name in self.tree.active_joint_names]
        self.arm_dof = body.arm_dof
        self.lo, self.hi = np.asarray(body.joint_limits_rad[body.arm_dof:]).T
        self.joints = [next(j for j in body.kinematic_joints if j.name == name)
                       for name in body.joint_names[body.arm_dof:]]
        parent = {j.child: j for j in body.kinematic_joints}
        zero = self.tree.link_transforms(np.zeros(len(self.order)))
        tips = body.fingertip_links
        paths = []
        offsets, radii = [], []
        for tip in tips:
            link = tip
            path = []
            while link != self.palm:
                joint = parent[link]
                if joint in self.joints:
                    path.append(self.joints.index(joint))
                link = joint.parent
            paths.append(path[::-1])
            distal = self.joints[path[0]].child
            rigid = {tip}
            link = tip
            while parent[link].joint_type == "fixed":
                link = parent[link].parent
                rigid.add(link)
            pivot = zero[distal][:3, 3]
            spheres = [(zero[name][:3, :3] @ c + zero[name][:3, 3], r)
                       for name, c, r in body.link_collision_spheres if name in rigid]
            if spheres:
                center, radius = max(spheres, key=lambda s: np.linalg.norm(s[0] - pivot) + s[1])
                offset = zero[tip][:3, :3].T @ (center - zero[tip][:3, 3])
            elif parent[tip].joint_type == "fixed":
                offset, radius = np.zeros(3), .009
            else:
                direction = zero[tip][:3, 3] - zero[parent[tip].parent][:3, 3]
                offset, radius = .014 * (zero[tip][:3, :3].T @ _unit(direction)), .009
            offsets.append(offset)
            radii.append(radius)

        roots = np.array([zero[self.joints[p[0]].child][:3, 3] for p in paths])
        thumb = next((i for i, name in enumerate(tips) if is_thumb_link(name)),
                     int(np.argmax(np.linalg.norm(roots - np.median(roots, axis=0), axis=1))))
        fingers = [i for i in range(5) if i != thumb]
        center = roots[fingers].mean(0)
        _, _, vectors = np.linalg.svd(roots[fingers] - center)
        across = vectors[0]
        if (roots[thumb] - center) @ across > 0.:
            across = -across
        digits = [thumb] + sorted(fingers, key=lambda i: float(roots[i] @ across))
        self.thumb = paths[thumb]
        self.tips = [tips[i] for i in digits]
        self.offset_m = np.array(offsets)[digits]
        self.r_m = np.array(radii)[digits]
        self.active = np.zeros((5, body.hand_dof))
        for k, i in enumerate(digits):
            self.active[k, paths[i]] = 1.
        self.proximal = [paths[i][0] for i in digits]
        self.distal = [paths[i][-1] for i in digits]

    def geometry(self, hand_rad: np.ndarray, *, distal: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.r_[np.zeros(self.arm_dof), hand_rad]
        frames = self.tree.link_transforms(q[self.order])
        palm = frames[self.palm]
        pads = np.array([frames[tip][:3, :3] @ off + frames[tip][:3, 3]
                         for tip, off in zip(self.tips, self.offset_m, strict=True)])
        pivots = np.array([frames[j.child][:3, 3] for j in self.joints])
        axes = np.array([frames[j.child][:3, :3] @ j.axis for j in self.joints])
        if distal:
            pads = np.vstack((pads, pivots[self.distal]))
        jac = np.cross(axes, pads[:, None] - pivots) * np.tile(self.active, (2 if distal else 1, 1))[:, :, None]
        rot = palm[:3, :3]
        return (pads - palm[:3, 3]) @ rot, (pivots - palm[:3, 3]) @ rot, jac @ rot

    def seed(self, aperture_m: float) -> tuple[np.ndarray, np.ndarray]:
        extent = np.where(-self.lo > self.hi, self.lo, self.hi)
        extent[np.abs(self.lo + self.hi) < .25 * (self.hi - self.lo)] = 0.
        best = np.inf
        for curl in (.23, .41, .57):
            for base in (.28, .62, .89):
                for joint in (.17, .5, .83):
                    hand = np.clip(curl * extent, self.lo, self.hi)
                    idx = self.thumb[:2]
                    hand[idx] = self.lo[idx] + (self.hi[idx] - self.lo[idx]) * [base, joint]
                    pads, pivots, _ = self.geometry(hand)
                    row = pivots[self.proximal]
                    opposed = pads[1:3].mean(0) - pads[0]
                    lateral = _unit(row[-1] - row[1])
                    x = _unit(opposed - lateral * (opposed @ lateral))
                    z = _unit(np.cross(x, lateral))
                    center = pads[0] + .5 * opposed
                    if z @ center > 0.:
                        z *= -1.
                    rotation = np.stack((x, np.cross(z, x), z))
                    height_m = (pivots - center) @ z
                    cost = (abs(opposed @ x - aperture_m)
                            + 2. * max(0., .08 + z @ center)
                            + 2. * max(0., .004 - height_m.min())
                            + np.linalg.norm((pads[1] - pads[2]) @ rotation[[0, 2]].T)
                            + .75 * abs(opposed @ lateral))
                    if np.linalg.det(rotation) > .99 and cost < best:
                        best = cost
                        choice = hand, rotation
        if not np.isfinite(best):
            raise ValueError("calibration does not define opposing fingers")
        return choice

    def fit(self, width_m: float, height_m: float, depth_m: float, level_m: float,
            *, opening_m: float = .018) -> tuple[np.ndarray, ...]:
        hand, rotation = self.seed(width_m + .012)
        forward = rotation @ _unit(self.geometry(hand)[1][self.proximal[1:]].mean(0))
        if forward[0] > .45:
            pitch = np.arctan2(forward[2], forward[0]) + np.clip(.28 + 4. * width_m, .38, .73)
            c, s = np.cos(pitch), np.sin(pitch)
            rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]) @ rotation
        return self._fit_orientation(width_m, height_m, depth_m, level_m, hand, rotation, opening_m)

    def _fit_orientation(self, width_m: float, height_m: float, depth_m: float, tip_z_m: float,
                         hand: np.ndarray, rotation: np.ndarray, opening_m: float) -> tuple[np.ndarray, ...]:
        pads = self.geometry(hand)[0] @ rotation.T
        origin = .5 * (pads[0] + pads[1:3].mean(0))
        y = (pads - origin)[:, 1]
        sign = 1. if y[2] > y[1] else -1.
        pitch_m = .0215
        y[:] = sign * pitch_m * np.array([0., -.5, .5, 1.5, 2.5])
        side = np.array([-1., 1., 1., 1., 1.])
        weights = np.array([1., 1., 1., .45, .35])[:, None]
        goal = np.column_stack((side * (width_m / 2.), y, np.full(5, tip_z_m)))
        if tip_z_m < .014:
            goal[3:, 2] += [.005, .011]
        origin[2] -= tip_z_m
        prior = hand.copy()
        shallow = _shallow_grasp(height_m, float(self.r_m[:3].mean()))
        low_wall = height_m < 2.75 * float(self.r_m[:3].mean())

        def solve(start: np.ndarray, gap_m: float, move_palm: bool) -> np.ndarray:
            q = start.copy()
            target = goal.copy()
            target[:, 0] += gap_m * side
            if gap_m < .005:
                target[3:, 0] += .003
            if gap_m < 0.:
                target[:3, 2] -= min(.003, max(0., tip_z_m - .009))
            if low_wall:
                target[:3, 2] = max(.009, tip_z_m) + (.002 if gap_m > .01 else 0.)
            for _ in range(18):
                tips, _, jac = self.geometry(q, distal=True)
                xyz = tips @ rotation.T - origin
                error = target - xyz[:5]
                length_m = np.linalg.norm(xyz[:5] - xyz[5:], axis=1)
                inward_m = np.maximum(.013 - gap_m, length_m * (.18 if gap_m > .01 else .52))
                if gap_m <= .005:
                    inward_m[:3] = np.maximum(inward_m[:3], length_m[:3] * (.52 + .18 * shallow))
                distal_error = side * inward_m - (xyz[5:, 0] - xyz[:5, 0])
                error = np.r_[error.ravel(), distal_error]
                rotated = jac @ rotation.T
                direction = rotated[5:, :, 0] - rotated[:5, :, 0]
                matrix = np.vstack((rotated[:5].transpose(0, 2, 1).reshape(15, -1), direction))
                regularizer = .004 * np.eye(len(q))
                bias = .004 * (prior - q)
                if move_palm:
                    translation = np.tile(-.04 * np.eye(3), (5, 1))
                    matrix = np.column_stack((matrix, np.vstack((translation, np.zeros((5, 3))))))
                    regularizer = .004 * np.eye(len(q) + 3)
                    bias = np.r_[bias, np.zeros(3)]
                w = np.vstack((np.repeat(weights, 3, axis=0), .55 * weights))
                if gap_m > .01:
                    w[:15:3] *= 2.8
                lhs = np.vstack((matrix * w, regularizer))
                rhs = np.r_[error.ravel() * w.ravel(), bias]
                delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
                stuck = ((q <= self.lo + 1e-6) & (delta[:len(q)] < 0.)) | (
                    (q >= self.hi - 1e-6) & (delta[:len(q)] > 0.))
                if stuck.any():
                    lhs[:, np.flatnonzero(stuck)] = 0.
                    delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
                q = np.clip(q + np.clip(delta[:len(q)], -.16, .16), self.lo, self.hi)
                if move_palm:
                    origin[:] += .04 * np.clip(delta[-3:], -.18, .18)
            return q

        pinch = solve(hand, .004, True)
        prior = pinch
        if low_wall:
            goal[3:, 2] = np.maximum(goal[3:, 2], height_m + self.r_m[3:] + .003)
            goal[3:, 0] += .004
        opened = solve(pinch, opening_m, False)
        closed = solve(pinch, .002, False)
        snug = solve(closed, max(-.005, .0055 - .5 * width_m), False)
        positions = []
        shift_m = 0.
        for pose in (opened, (opened + closed) / 2., closed):
            tips, joints, _ = self.geometry(pose)
            tips = tips @ rotation.T - origin
            joints = joints @ rotation.T - origin
            shift_m = max(shift_m, .009 - tips[:, 2].min(), .012 - joints[:, 2].min())
            above = (np.abs(joints[:, 0]) < width_m / 2. + .006) & (np.abs(joints[:, 1]) < depth_m / 2. + .006)
            if above.any():
                shift_m = max(shift_m, height_m + .010 - joints[above, 2].min())
            positions.append(np.vstack((tips, joints)))
        shift_m = min(shift_m, max(.0, height_m - tip_z_m - .012), .006)
        if low_wall:
            for pose in (opened * .75 + closed * .25, opened * .25 + closed * .75, snug):
                z_m = self.geometry(pose)[0] @ rotation[2] - origin[2]
                shift_m = max(shift_m, .009 - z_m.min())
            shift_m = max(shift_m, .009 - min(p[:5, 2].min() for p in positions))
        origin[2] -= shift_m
        return rotation, -origin, opened, closed, snug, np.vstack(positions) + [0., 0., shift_m]


def _height_map(env_m: np.ndarray, center_m: np.ndarray) -> np.ndarray:
    grid = np.zeros((101, 101))
    local = env_m - center_m
    points = local[(local[:, 2] > .004) & (np.max(np.abs(local[:, :2]), axis=1) < .25)]
    cells = np.rint(points[:, :2] / .005).astype(int) + 50
    np.maximum.at(grid, tuple(cells.T), points[:, 2])
    for axis in (0, 1):
        view = grid if axis == 0 else grid.T
        for index in np.flatnonzero(np.bincount(cells[:, axis]) >= 16):
            face = cells[cells[:, axis] == index, 1 - axis]
            stations = np.unique(face)
            if len(stations) < 6 or np.ptp(stations) < 22:
                continue
            heights = view[index, stations]
            rim_m = float(np.median(heights))
            if rim_m < .038 or np.count_nonzero(heights >= rim_m - .012) < .7 * len(stations):
                continue
            for left, right in zip(stations[:-1], stations[1:], strict=True):
                if 1 < right - left <= 8:
                    segment = view[index, left + 1:right]
                    np.maximum(segment, min(rim_m, view[index, left], view[index, right]), out=segment)
    return grid


def _obstructions(grid: np.ndarray, points_m: np.ndarray) -> float:
    cells = np.rint(points_m[:, :2] / .005).astype(int) + 50
    offsets = np.array([(i, j) for i in range(-3, 4) for j in range(-3, 4) if i*i+j*j <= 10])
    neighbors = np.clip(cells[:, None, :] + offsets, 0, len(grid) - 1)
    height = grid[neighbors[:, :, 0], neighbors[:, :, 1]].max(axis=1)
    return float(np.clip(height + .01 - points_m[:, 2], 0., .05).sum())


def _pad_clearance_m(columns_m: np.ndarray, pads_m: np.ndarray) -> float:
    if not len(columns_m):
        return np.inf
    gap = pads_m[:, None] - columns_m
    gap[:, :, 2] = np.maximum(0., gap[:, :, 2])
    return float(np.sqrt(np.einsum("ijk,ijk->ij", gap, gap).min()))


def _contact_error(target_m: np.ndarray, open_m: np.ndarray, closed_m: np.ndarray,
                   radii_m: np.ndarray) -> float:
    distance = np.linalg.norm(closed_m[:, None] - target_m, axis=2).min(axis=1)
    line = _unit(closed_m[1:].mean(0) - closed_m[0])
    closure = (open_m - closed_m) @ line * [-1., 1., 1.]
    level_error = np.ptp(closed_m[:, 2])
    path = np.maximum(0., open_m[:, None, 2] - target_m[:, 2])
    lateral = np.linalg.norm(open_m[:, None, :2] - target_m[:, :2], axis=2)
    approach = np.hypot(path, lateral).min(axis=1) - radii_m
    return float(distance.max() + distance.mean() + level_error + (.011 - closure).clip(min=0.).sum()
                 + (.002 - approach).clip(min=0.).sum())


def _pad_correction(jacobian: np.ndarray, axis: np.ndarray, lag_rad: np.ndarray,
                    trim_rad: np.ndarray, proximity_m: np.ndarray) -> np.ndarray:
    directions = np.array([1., -1., -1.])[:, None] * axis
    inward = np.einsum("ijk,ik->ij", jacobian, directions)
    deflection_m = inward @ lag_rad
    travel_m = inward @ trim_rad
    free = np.clip((.0018 - deflection_m) / .0014, 0., 1.)
    near = np.clip((.017 - proximity_m) / .006, 0., 1.)
    advance_m = np.minimum(.00017 * free * near, np.maximum(0., .003 - travel_m))
    gram = jacobian.transpose(0, 2, 1) @ jacobian + .00010 * np.eye(3)
    desired_m = directions * advance_m[:, None]
    solution = np.linalg.solve(gram, desired_m[:, :, None])
    delta_rad = (jacobian @ solution).sum(axis=0).ravel()
    return np.clip(trim_rad + np.clip(delta_rad, -.005, .005), -.085, .085)


def _edge_correction(tips_m: np.ndarray, cloud_m: np.ndarray, axis: np.ndarray,
                     floor_m: float) -> np.ndarray:
    side = np.array([1., -1., -1.])
    direction = side[:, None] * axis
    rel_m = cloud_m[None] - tips_m[:, None]
    along_m = np.einsum("ijk,ik->ij", rel_m, direction)
    lateral_m = rel_m @ np.array([-axis[1], axis[0], 0.])
    dz_m = rel_m[:, :, 2]
    radius_m = .008
    radial_sq = radius_m ** 2 - lateral_m ** 2 - dz_m ** 2
    valid = (radial_sq >= 0.) & (along_m > 0.) & (along_m < 3. * radius_m)
    remaining_m = np.where(valid, along_m - np.sqrt(np.maximum(0., radial_sq)), np.inf)
    first_m = remaining_m.min(axis=1)
    near = valid & (remaining_m <= first_m[:, None] + .001)
    shoulder_m = np.where(near, dz_m, -np.inf).max(axis=1)
    target_m = max(floor_m + .009, float(tips_m[:, 2].min()))
    down_m = np.maximum(tips_m[:, 2] - target_m, -shoulder_m - .001)
    down_m = np.clip(down_m, 0., np.maximum(0., tips_m[:, 2] - floor_m - .009))
    correction_m = direction * np.clip(first_m + .0005, 0., .003)[:, None]
    correction_m[:, 2] = -np.minimum(.003, down_m)
    return np.where(np.isfinite(first_m[:, None]), correction_m, 0.)


def _carry_pressure(jacobian: np.ndarray, axis: np.ndarray, delta_rad: np.ndarray,
                    load: float) -> np.ndarray:
    inward = (jacobian @ axis) * np.array([1., -1., -1.])[:, None]
    compression_m = inward @ delta_rad
    deficit_m = np.clip(.006 * load - compression_m, 0., .004 * load)
    norm_sq = np.einsum("ij,ij->i", inward, inward)
    increment = (deficit_m / np.maximum(norm_sq, .0004)) @ inward
    return delta_rad + np.clip(increment, -.035, .035)


def _limit_squeeze(jacobian: np.ndarray, axis: np.ndarray, delta_rad: np.ndarray,
                   carry: float = 0.) -> np.ndarray:
    inward = (jacobian @ axis) * np.array([1., -1., -1.])[:, None]
    compression_m = inward @ delta_rad
    limit_m = .004 + .003 * carry
    scale = limit_m / np.maximum(limit_m, compression_m)
    return delta_rad * np.min(np.where(inward * delta_rad > 0., scale[:, None], 1.), axis=0)


def _curve(tick: int, begin: int, end: int) -> float:
    t = np.clip((tick - begin) / (end - begin), 0., 1.)
    return float(t * t * (3. - 2. * t))


class Candidate(_BoxController):
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 20 or len(bodies[0].fingertip_links) != 5:
            raise ValueError("expected one calibrated Wuji hand")
        body, = bodies
        super().__init__(body, 3., 4.)
        self.pads = _Pads(body)
        self.chain = arm_hand_chain_from_embodiment(body)
        self.base = body.base_pose_world
        frames = self.pads.tree.link_transforms(np.zeros(len(body.joint_names)))
        parent = {j.child: j for j in body.kinematic_joints}
        link = body.palm_link
        while link in parent and parent[link].joint_type == "fixed":
            link = parent[link].parent
        rigid = {link}
        for _ in range(len(parent)):
            extended = rigid | {j.child for j in parent.values() if j.parent in rigid and j.joint_type == "fixed"}
            if extended == rigid:
                break
            rigid = extended
        hull = []
        for name, c, radius in body.link_collision_spheres:
            if name in rigid:
                palm = frames[body.palm_link]
                point = (frames[name][:3, :3] @ c + frames[name][:3, 3] - palm[:3, 3]) @ palm[:3, :3]
                hull.extend(point + (radius - .008) * np.vstack((np.eye(3), -np.eye(3))))
        self.envelope = np.asarray(hull)
        self.n = body.arm_dof
        self.limits = np.asarray(body.joint_limits_rad, dtype=float)
        if body.link_collision_spheres:
            links, local, radii = zip(*body.link_collision_spheres, strict=True)
            self.links = tuple(dict.fromkeys(links))
            self.indices = [self.links.index(name) for name in links]
            self.local_m = np.column_stack((local, np.ones(len(links))))
            self.radii_m = np.asarray(radii)

    def _clearance(self, box: _Box, arm: np.ndarray, hand: np.ndarray,
                   *, conservative: bool = False) -> tuple[float, float]:
        if not self.body.link_collision_spheres:
            return np.inf, np.inf
        frames = self.pads.tree.link_transforms(np.r_[arm, hand][self.pads.order], self.base)
        matrices = np.array([frames[n][:3] for n in self.links])
        xyz = np.einsum("ijk,ik->ij", matrices[self.indices], self.local_m)
        outside = np.maximum(box.lower_m - xyz[:, :2], xyz[:, :2] - box.upper_m)
        bottom = np.maximum(outside.max(1), xyz[:, 2] - box.floor_m)
        planes = np.maximum(-outside, outside - .016)
        vertical = np.maximum(box.floor_m - xyz[:, 2], xyz[:, 2] - box.rim_m)
        distances = np.stack((planes, outside[:, ::-1], np.broadcast_to(vertical[:, None], planes.shape)), axis=2)
        if conservative:
            walls = distances.max(axis=2).min(axis=1)
        else:
            edges = np.linalg.norm(np.maximum(0., distances), axis=2)
            walls = (edges + np.minimum(0., distances.max(axis=2))).min(axis=1)
        return float((bottom - self.radii_m).min()), float((walls - self.radii_m).min())

    def _ik(self, pos_m: np.ndarray, rotation: np.ndarray, start_rad: np.ndarray,
            *, explore: bool = False) -> tuple[np.ndarray, float]:
        seeds = [start_rad]
        limits = self.limits[:self.n]
        if explore:
            middle = limits.mean(axis=1)
            direction = np.resize([0., .6, 0., -1., 0., .8, 0.], self.n)
            seeds.extend(np.clip(middle + scale * direction, *limits.T) for scale in (-1., 1.))
        q = inverse_kinematics(self.chain, seeds, pos_m, rotation, self.base,
                               joint_limits_rad=limits, damping=.025)
        nearest = q - 2. * np.pi * np.rint((q - start_rad) / (2. * np.pi))
        q = np.where((nearest >= limits[:, 0]) & (nearest <= limits[:, 1]), nearest, q)
        positions, rotations = forward_kinematics(self.chain, q, self.base)
        residual = np.linalg.norm(positions - pos_m, axis=1) + .12 * np.linalg.norm(
            rotations - rotation, axis=(1, 2))
        distance = np.max(np.abs(q - start_rad), axis=1)
        best = int(np.argmin(residual + .003 * distance))
        return q[best], float(residual[best])

    def _plan(self, frame: CloudFrame) -> None:
        target, = frame.targets_m
        low, high = np.quantile(target, (.01, .99), axis=0)
        center = (low + high) / 2.
        center[2] = low[2]
        floor_m, rim_m = _box_levels(frame.environment_m, center)
        self.box = _Box.observe(frame.environment_m, target)
        self.seat_fraction = 0.
        self.stall_ticks = 0
        self.last_arm = frame.q_rad[:self.n].copy()
        center[2] = floor_m
        rise_m = max(.135, rim_m - floor_m + .067)
        carry_m = rise_m + _carry_reserve_m(target)
        grid = _height_map(frame.environment_m, center)
        occupied = np.argwhere(grid > 0.)
        columns = np.column_stack(((occupied - 50) * .005, grid[tuple(occupied.T)]))
        self.initial = np.clip(frame.q_rad, *self.safe_rad)
        arm = self.initial[:self.n]
        height_m = max(.01, high[2] - floor_m)
        self.pad_radius_m = float(self.pads.r_m[:3].mean())
        self.low_wall = height_m < 2.75 * self.pad_radius_m
        self.floor_m = floor_m
        self.rim_m = rim_m
        self.release_tick: int | None = None
        self.delay = 0
        self.retreat = False
        self.edge_rad = np.zeros(20)
        self.shallow = _shallow_grasp(height_m, self.pad_radius_m)
        self.closing = 0.
        self.aperture_m: float | None = None
        band, level_m = _section(target, floor_m)
        centroid_m = np.mean(target, axis=0, dtype=float)
        span_m = np.ptp(target, axis=0)
        faces = _face_angles(target)
        breadth_m, length_m = sorted(np.ptp(target @ _yaw(faces[0])[:, :2], axis=0))
        broad = breadth_m > 4. * self.pad_radius_m
        self.compact = self.low_wall and (
            breadth_m < 2. * self.pad_radius_m or (broad and height_m > 1.5 * self.pad_radius_m))
        nominal_m = level_m
        if min(span_m) > 5. * self.pad_radius_m and breadth_m < 7. * self.pad_radius_m:
            level_m = max(.30 * height_m, level_m - self.pad_radius_m)
        elif not self.low_wall and length_m > 2.5 * breadth_m and height_m < 1.25 * breadth_m:
            level_m = max(.011, .25 * height_m)
        if level_m != nominal_m:
            lower_band = target[np.abs(target[:, 2] - floor_m - level_m) < .12 * height_m]
            if len(lower_band) >= 12:
                band = lower_band
        best = np.inf
        angles = list(np.arange(12) * np.pi / 12.)
        if self.low_wall:
            angles.extend((np.arange(12) + .5) * np.pi / 12.)
        ordered = target[np.lexsort(target.T)]
        eigen, axes = np.linalg.eigh(np.cov(ordered[:, :2].T))
        if eigen[1] > 1.25 * eigen[0]:
            angles.append(float(np.arctan2(axes[1, 0], axes[0, 0])))
        if self.retry:
            step = np.pi / (24 if self.low_wall else 12)
            offset_rad = step * (.5 if self.retry % 2 else -.25)
            angles = [angle + offset_rad for angle in angles]
            level_m = max(.009, level_m - min(.007, .12 * height_m))
        if self.compact or self.retry:
            angles.extend(faces)
        patches = [(angle, band) for angle in angles]
        if self.compact and broad:
            patches.extend((angle, target) for angle in faces)
        inset = _inset_band(band, self.box)
        if len(inset):
            patches.extend((angle, inset) for angle in angles[:12])
        for angle, section in patches:
            rotation = _yaw(angle)
            cross_section = (section - center) @ rotation
            width, depth, offset = _patch(cross_section)
            opposition = _opposition_error(cross_section[:, :2] - offset, width)
            alignment = abs(rotation[:2, 0] @ axes[:, 1])
            eccentricity = np.clip(1. - eigen[0] / max(eigen[1], 1e-9), 0., 1.)
            rot, palm, opened, closed, snug, links = self.pads.fit(
                width, height_m, depth, level_m, opening_m=.015 if self.compact else .018)
            snug_tips = self.pads.geometry(snug)[0][:3] @ rot.T + palm
            line_m = snug_tips[1:].mean(0) - snug_tips[0]
            opposed = np.linalg.norm(line_m[1:]) + max(0., .010 - line_m[0])
            patch = _yaw(angle) @ np.r_[offset, 0.]
            pinch = links.reshape(3, -1, 3)[-1]
            sweep_m = links.reshape(3, -1, 3)[:, :5].reshape(-1, 3) if self.low_wall else None
            if sweep_m is not None and self.envelope.size:
                sweep_m = np.vstack((sweep_m, self.envelope @ rot.T + palm))
            for yaw in (angle, angle + np.pi):
                world = _yaw(yaw)
                local_columns = (columns - patch) @ world if self.low_wall else None
                if local_columns is not None:
                    local_columns = local_columns[np.max(np.abs(local_columns[:, :2]), axis=1) < .18]
                correction, seating = _seat_pads((target - center - patch) @ world, pinch[:3], depth,
                                                sweep_m=sweep_m, columns_m=local_columns)
                xy = patch + world @ correction
                points = links @ world.T + xy
                collision = _obstructions(grid, points)
                clearance_m = _pad_clearance_m(columns, points.reshape(3, -1, 3)[:, :5].reshape(-1, 3))
                collision += 48. * max(0., .012 - clearance_m)
                if not self.low_wall:
                    collision += 100. * max(0., .010 - clearance_m)
                goal, orientation = center + xy + world @ palm, world @ rot
                contact, error = self._ik(goal, orientation, arm, explore=True)
                raised, lift_error = self._ik(goal + [0., 0., carry_m], orientation, contact)
                positions, rotations = forward_kinematics(self.chain, contact[None], self.base)
                local = (links.reshape(3, -1, 3) - palm) @ rot
                tips = local[:, :3] @ rotations[0].T + positions[0]
                reach_q = np.linspace(arm, raised, 13)[1:]
                reach_pos, reach_rot = forward_kinematics(self.chain, reach_q, self.base)
                sweep = local[0] @ reach_rot.transpose(0, 2, 1) + reach_pos[:, None] - center
                collision += _obstructions(grid, sweep.reshape(-1, 3))
                if self.envelope.size:
                    hull = self.envelope @ rotations[0].T + positions[0] - center
                    collision += _obstructions(grid, hull)
                    if self.low_wall:
                        collision += 84. * max(0., .012 - _pad_clearance_m(columns, hull))
                    approach = self.envelope @ reach_rot.transpose(0, 2, 1) + reach_pos[:, None] - center
                    collision += _obstructions(grid, approach.reshape(-1, 3))
                fit = _contact_error(target, tips[0], tips[-1], self.pads.r_m[:3])
                if self.low_wall:
                    idle_m = points.reshape(3, -1, 3)[:, 3:5].reshape(-1, 3)
                    idle_clearance_m = _pad_clearance_m(target - center, idle_m)
                    fit += 2. * max(0., .013 - idle_clearance_m)
                fingers = pinch[:3] - pinch[5 + np.asarray(self.pads.distal[:3])]
                inward = fingers[:, 0] * [1., -1., -1.]
                fit += np.maximum(.007 - inward, 0.).sum()
                fit += np.linalg.norm((pinch[0] - pinch[1:3].mean(0))[1:])
                fit += 3. * max(0., .009 - links[:5, 2].min(), .009 - pinch[:5, 2].min())
                travel = np.max(np.abs(raised - arm)) + 2. * np.max(np.abs(raised - contact))
                rates = self.step_rad[:self.n]
                reach_ratio = np.max(np.abs(raised - arm) / (112. * rates))
                descend_ratio = np.max(np.abs(raised - contact) / (90. * rates))
                overload = max(0., reach_ratio - .62, descend_ratio - .6)
                cost = (.45 * width + 3. * fit + 4. * error + 2. * lift_error
                        + .5 * collision + .012 * travel + .35 * overload
                        + 2. * opposition + 4. * opposed + .11 * eccentricity * alignment + 4. * seating)
                balance = _balance_cost_m(tips[-1], centroid_m, self.pad_radius_m)
                cost += (.45 if self.retry else 1.) * balance
                if self.compact:
                    cost += .28 * max(0., alignment - .50) * eccentricity
                if self.low_wall:
                    cost += 24. * max(0., width - .095)
                    cost += 9. * max(0., width - 2. * breadth_m - self.pad_radius_m)
                    offset_m = np.linalg.norm(xy[:2] + center[:2] - centroid_m[:2])
                    cost += (2. if self.retry else 10.) * max(0., offset_m - self.pad_radius_m)
                if cost < best:
                    wall_m = self._clearance(self.box, contact, opened, conservative=not self.compact)[1]
                    if self.compact:
                        cost += 22. * max(0., .001 - wall_m)
                    else:
                        cost += 32. * max(0., (.003 if self.low_wall else -.006) - wall_m)
                    cost += 95. * max(0., -.010 - wall_m)
                if self.retry and cost < best:
                    floor, wall = np.min([self._clearance(self.box, contact, pose)
                                          for pose in (opened, closed, snug)], axis=0)
                    cost += 80. * max(0., .005 - wall) + 60. * max(0., -floor)
                    cost += 4. * max(0., np.linalg.norm(xy[:2]) - .010)
                if cost < best:
                    best = cost
                    self.open, self.closed, self.snug = opened, closed, snug
                    self.pinch_axis = rot[0]
                    self.wide = width > 5. * self.pad_radius_m
                    self.off_center = np.linalg.norm(xy[:2] + center[:2] - centroid_m[:2]) > self.pad_radius_m
                    contact_pose = goal, orientation, contact
        goal, orientation, contact = contact_pose
        path = [contact]
        heights = list(np.linspace(0., rise_m, 13))
        for height in heights[1:]:
            q, _ = self._ik(goal + [0., 0., height], orientation, path[-1])
            path.append(q)
        if self.low_wall and self.off_center:
            carry_m += 2. * self.pad_radius_m
        if carry_m > rise_m:
            for height in np.linspace(rise_m, carry_m, 5)[1:]:
                q, error = self._ik(goal + [0., 0., height], orientation, path[-1])
                motion = np.array([_lift_fraction(t) for t in range(250, 349)]) * height
                portion = np.clip((motion - heights[-1]) / (height - heights[-1]), 0., 1.)
                peak_step = np.diff(portion).max() * np.abs(q - path[-1])
                if error > .002 or np.any(peak_step > .95 * self.step_rad[:self.n]):
                    break
                heights.append(height)
                path.append(q)
        self.vertical = np.array(path)
        self.fractions = np.array(heights) / heights[-1]
        self.entry_fraction = rise_m / heights[-1]
        lower, upper = self.limits[self.n:].T
        initial = self.initial[self.n:]
        at_stop = np.minimum(initial - lower, upper - initial) < .001
        reserve = np.where(at_stop, np.minimum(.060, .12 * (upper - lower)), 0.)
        self.open = np.clip(self.open, lower + reserve, upper - reserve)
        self.reference_level_m: float | None = None
        self.tightening = 0.
        self.load = 0.
        self.reinforce = bool(self.retry or self.wide or self.off_center or height_m > 3. * self.pad_radius_m)
        self.trim_rad = np.zeros_like(self.closed)

    def _vertical(self, fraction: float) -> np.ndarray:
        x = np.interp(fraction, self.fractions, np.arange(len(self.vertical)))
        i = min(int(x), len(self.vertical) - 2)
        return self.vertical[i] + (x - i) * (self.vertical[i+1] - self.vertical[i])

    def _lift(self, tick: int) -> float:
        return _lift_fraction(tick, self.shallow, self.closing)

    def _insertion(self, tick: int, measured_rad: np.ndarray) -> int:
        assert self.previous is not None
        hand = measured_rad[self.n:]
        error = hand - self.previous[self.n:]
        lower, upper = self.limits[self.n:].T
        clearance = np.where(error < 0., hand - lower, upper - hand)
        blocked = (abs(error) > .085) | ((abs(error) > .025) & (clearance < .030))
        arm = measured_rad[:self.n]
        lag = self.previous[:self.n] - arm
        stationary = (arm - self.last_arm) * np.sign(lag) < .001
        arm_lag = np.max(np.where(stationary, abs(lag), 0.))
        self.last_arm = arm.copy()
        proximal_lag = np.max(abs(error[self.pads.proximal]))
        loaded = arm_lag > .040 or proximal_lag > .050
        self.stall_ticks = self.stall_ticks + 1 if loaded else 0
        cursor = tick - self.delay
        if not self.retreat and (self.stall_ticks >= 3 or np.any(blocked)):
            floor, wall = self._clearance(self.box, measured_rad[:self.n], hand)
            if cursor >= 192 and wall > .004 and np.all(clearance[blocked] > .005):
                self.seat_fraction = self.entry_fraction * (1. - _curve(cursor - 1, 112, 202))
                return 202
            if min(floor, wall) < .012:
                blocked |= (arm_lag > .040) | (proximal_lag > .050)
        if self.retreat or np.any(blocked):
            self.delay = min(tick - 112, self.delay + 2)
            if self.delay >= 16:
                self.retreat = True
        return max(112, tick - self.delay)

    def _command(self, frame: CloudFrame) -> np.ndarray:
        tick = frame.tick
        if tick == 0:
            self._plan(frame)
        assert self.previous is not None
        carry = 0.
        if tick < 113:
            blend = _curve(tick, 0, 112)
            entry = self._vertical(self.entry_fraction)
            desired = self.initial + blend * (np.r_[entry, self.open] - self.initial)
        else:
            cursor = tick - self.delay
            if self.seat_fraction:
                cursor = max(cursor, 202)
            elif cursor <= 202:
                cursor = self._insertion(tick, frame.q_rad)
            reach = self.entry_fraction * (1. - _curve(cursor, 112, 202))
            lift = 0. if self.retreat else self._lift(tick)
            reach = max(self.seat_fraction, reach)
            arm = self._vertical(reach + (1. - reach) * lift)
            if cursor >= 234:
                residual = self.previous[self.n:] - frame.q_rad[self.n:]
                moving = np.sign(self.snug - self.closed)
                lag = np.max(residual * moving * self.pads.active[:3], axis=1)
                if min(lag[0], max(lag[1:])) < .016:
                    self.tightening = min(1., self.tightening + .05)
            if not self.retreat and tick >= 250:
                palm, _ = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                level_m = float(np.median(frame.targets_m[0][:, 2]) - palm[0, 2])
                if self.reference_level_m is None:
                    self.reference_level_m = level_m
                slip_m = self.reference_level_m - level_m
                if tick <= 320:
                    demand = float(np.clip((slip_m - .001) / .004, 0., 1.))
                    self.load = max(self.load, demand)
                self.tightening = min(self.tightening + .04,
                                      max(self.tightening, float(np.clip((slip_m - .0015) / .006, 0., 1.))))
            measured = frame.q_rad[self.n:]
            if cursor >= 202:
                local, _, jac = self.pads.geometry(measured)
                if tick in (232, 248):
                    aperture_m = float((local[1:3].mean(0) - local[0]) @ self.pinch_axis)
                    if tick == 232:
                        self.aperture_m = aperture_m
                    elif self.aperture_m is not None:
                        self.closing = _settling_delay(self.aperture_m - aperture_m, self.pad_radius_m)
                if cursor >= 228 and tick <= 276:
                    palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                    tips_m = local[:3] @ rotation[0].T + palm[0]
                    gap_m = np.linalg.norm(tips_m[:, None] - frame.targets_m[0], axis=2).min(axis=1)
                    if self.low_wall and tick == 248 and max(gap_m[0], gap_m[1:].min()) < self.pad_radius_m:
                        self.reinforce = True
                    lag_rad = self.previous[self.n:] - measured
                    self.trim_rad = _pad_correction(jac[:3], self.pinch_axis, lag_rad, self.trim_rad, gap_m)
                    if self.low_wall and tick <= 252:
                        axis = rotation[0] @ self.pinch_axis
                        axis[2] = 0.
                        shift_m = _edge_correction(tips_m, frame.targets_m[0], _unit(axis), self.floor_m)
                        if self.retry:
                            shift_m[:, 2] = np.maximum(shift_m[:, 2], np.minimum(
                                0., self.floor_m + self.pads.r_m[:3] + .001 - tips_m[:, 2]))
                        world_jac = jac[:3] @ rotation[0].T
                        gram = world_jac.transpose(0, 2, 1) @ world_jac + .00008 * np.eye(3)
                        solution = np.linalg.solve(gram, shift_m[:, :, None])
                        increment = (world_jac @ solution).sum(axis=0).ravel()
                        self.edge_rad = np.clip(self.edge_rad + np.clip(.10 * increment, -.005, .005), -.08, .08)
                if tick >= 360 and self.release_tick is None:
                    palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                    pads_m = local @ rotation[0].T + palm[0]
                    top_m = float(frame.targets_m[0][:, 2].max())
                    if top_m < self.rim_m and pads_m[:, 2].min() > self.rim_m + 2. * self.pad_radius_m:
                        self.release_tick = tick
            if self.reinforce and self.release_tick is None and not self.retreat:
                self.tightening = max(self.tightening, .80 * _curve(cursor, 244, 291))
            grip = self.closed + self.tightening * (self.snug - self.closed) + self.trim_rad + self.edge_rad
            hand = self.open + _curve(cursor, 202, 233) * (grip - self.open)
            if self.release_tick is not None:
                hand += _curve(tick, self.release_tick, self.release_tick + 75) * (self.open - hand)
            if cursor >= 202:
                carry = _curve(cursor, 250, 282) if self.reinforce and self.release_tick is None else 0.
                bound_rad = .042 + self.tightening * (.009 * lift + .024 * carry)
                if self.low_wall:
                    bound_rad -= .008 * (1. - _curve(tick, 254, 280))
                delta_rad = np.clip(hand - measured, -bound_rad, bound_rad)
                if self.release_tick is None and not self.retreat:
                    pressure = max(self.load, float(self.reinforce)) * _curve(tick, 244, 262)
                    if self.compact:
                        pressure *= 1. + .25 * self.load
                    nominal_rad = delta_rad.copy()
                    delta_rad = _carry_pressure(jac[:3], self.pinch_axis, delta_rad, pressure)
                    delta_rad = np.clip(delta_rad, np.minimum(nominal_rad, hand - measured - .075),
                                        np.maximum(nominal_rad, hand - measured + .075))
                    delta_rad = np.clip(delta_rad, -.075, .075)
                    carry = max(carry, pressure)
                hand = measured + _limit_squeeze(jac[:3], self.pinch_axis, delta_rad, carry)
            desired = np.r_[arm, hand]
        bound = np.full_like(desired, .065)
        bound[self.n:] += .010 * carry
        bound[:self.n] = .085 - .043 * _curve(tick, 163, 194) * (1. - _curve(tick, 255, 285))
        return frame.q_rad + np.clip(desired - frame.q_rad, -bound, bound)

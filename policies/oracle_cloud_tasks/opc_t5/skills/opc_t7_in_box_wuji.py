"""Top-down Wuji extraction from a single segmented target and unlabelled surroundings."""

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics,
    is_thumb_link, kinematic_tree_from_embodiment,
)

from .cloud_policy import CloudFrame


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


def _opposition_error(band: np.ndarray, width_m: float) -> float:
    """Estimate lateral imbalance across the span of the two opposing fingers."""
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
    """Balance the inward travel to the surface across the three closing paths."""
    low_wall = sweep_m is not None
    span_m = np.clip(.5 * depth_m - .020, 0., .028 if low_wall else .016)
    shifts_m = np.linspace(-span_m, span_m, 15 if low_wall else 9)
    radius_m = .008
    side = np.array([-1., 1., 1.])
    local = target_m[np.abs(target_m[:, 2] - np.mean(tips_m[:, 2])) <= radius_m + np.ptp(tips_m[:, 2])]
    if not len(local):
        return np.zeros(3), .022
    dx, dy, dz = (local[np.argsort(local[:, 2]), None, :] - tips_m).T
    # INVARIANT: A rounded pad first touches the outermost surface expanded by its circular cross section.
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
        # INVARIANT: A shoulder below the pad equator directs part of the squeeze toward the floor.
        cost += 3. * np.maximum(0., -.001 - low_m).max(axis=1) + slope_m
        cost += 14. * np.maximum(0., .001 - overlap_m.min(axis=1))
    if sweep_m is not None and columns_m is not None and len(columns_m):
        for index, shift_m in enumerate(shifts_m):
            path = sweep_m + [correction_m[index], shift_m, 0.]
            cost[index] += 5. * max(0., .013 - _pad_clearance_m(columns_m, path))
    index = int(np.argmin(cost))
    return np.array([correction_m[index], shifts_m[index], 0.]), float(cost[index])


def _carry_reserve_m(target_m: np.ndarray) -> float:
    """Allow the lower end of a rotating target to fall relative to the palm."""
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
    """A low sidewall leaves little purchase above the center of a rounded pad."""
    return float(np.clip((2.5 * pad_radius_m - height_m) / pad_radius_m, 0., 1.))


def _settling_delay(aperture_change_m: float, pad_radius_m: float) -> float:
    """Reserve settling time when the opposing pads are still converging before lift."""
    return float(np.clip(3. * (aperture_change_m / pad_radius_m - .25), 0., 1.))


class _Pads:
    """Fit a thumb and two opposing pads while keeping the remaining fingers off the floor."""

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

    def fit(self, width_m: float, height_m: float, depth_m: float, level_m: float) -> tuple[np.ndarray, ...]:
        hand, rotation = self.seed(width_m + .012)
        forward = rotation @ _unit(self.geometry(hand)[1][self.proximal[1:]].mean(0))
        if forward[0] > .45:
            pitch = np.arctan2(forward[2], forward[0]) + np.clip(.28 + 4. * width_m, .38, .73)
            c, s = np.cos(pitch), np.sin(pitch)
            rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]) @ rotation
        return self._fit_orientation(width_m, height_m, depth_m, level_m, hand, rotation)

    def _fit_orientation(self, width_m: float, height_m: float, depth_m: float, tip_z_m: float,
                         hand: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, ...]:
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
        opened = solve(pinch, .018, False)
        closed = solve(pinch, .002, False)
        # INVARIANT: Opposing pad centers must stay separated when closing across a thin section.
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
            # INVARIANT: The distal arc can dip below both endpoint heights during closure.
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
    return grid


def _obstructions(grid: np.ndarray, points_m: np.ndarray) -> float:
    cells = np.rint(points_m[:, :2] / .005).astype(int) + 50
    offsets = np.array([(i, j) for i in range(-3, 4) for j in range(-3, 4) if i*i+j*j <= 10])
    neighbors = np.clip(cells[:, None, :] + offsets, 0, len(grid) - 1)
    height = grid[neighbors[:, :, 0], neighbors[:, :, 1]].max(axis=1)
    return float(np.clip(height + .01 - points_m[:, 2], 0., .05).sum())


def _pad_clearance_m(columns_m: np.ndarray, pads_m: np.ndarray) -> float:
    """Minimum distance from any descending pad to the occupied height map."""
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
    """Advance lightly loaded pads along the pinch axis while keeping vertical motion small."""
    directions = np.array([1., -1., -1.])[:, None] * axis
    inward = np.einsum("ijk,ik->ij", jacobian, directions)
    deflection_m = inward @ lag_rad
    travel_m = inward @ trim_rad
    free = np.clip((.0018 - deflection_m) / .0014, 0., 1.)
    near = np.clip((.017 - proximity_m) / .006, 0., 1.)
    advance_m = np.minimum(.00017 * free * near, np.maximum(0., .003 - travel_m))
    # INVARIANT: Each finger has independent actuators, so their damped Cartesian increments add.
    gram = jacobian.transpose(0, 2, 1) @ jacobian + .00010 * np.eye(3)
    desired_m = directions * advance_m[:, None]
    solution = np.linalg.solve(gram, desired_m[:, :, None])
    delta_rad = (jacobian @ solution).sum(axis=0).ravel()
    return np.clip(trim_rad + np.clip(delta_rad, -.005, .005), -.085, .085)


def _edge_correction(tips_m: np.ndarray, cloud_m: np.ndarray, axis: np.ndarray,
                     floor_m: float) -> np.ndarray:
    """Seat opposing pads at a shared height and approach the near edge of each side independently."""
    side = np.array([1., -1., -1.])
    direction = side[:, None] * axis
    rel_m = cloud_m[None] - tips_m[:, None]
    along_m = np.einsum("ijk,ik->ij", rel_m, direction)
    lateral_m = rel_m @ np.array([-axis[1], axis[0], 0.])
    dz_m = rel_m[:, :, 2]
    radius_m = .008
    # INVARIANT: A sphere approaching an edge first meets its nearest expanded cross section.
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


def _limit_squeeze(jacobian: np.ndarray, axis: np.ndarray, delta_rad: np.ndarray) -> np.ndarray:
    """Limit commanded pad deflection when several joints on one digit stall together."""
    inward = (jacobian @ axis) * np.array([1., -1., -1.])[:, None]
    compression_m = inward @ delta_rad
    scale = .004 / np.maximum(.004, compression_m)
    return delta_rad * np.min(np.where(inward * delta_rad > 0., scale[:, None], 1.), axis=0)


def _curve(tick: int, begin: int, end: int) -> float:
    t = np.clip((tick - begin) / (end - begin), 0., 1.)
    return float(t * t * (3. - 2. * t))


class Candidate:
    """Control a calibrated Wuji hand for an overhead extraction at 120 Hz."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 20 or len(bodies[0].fingertip_links) != 5:
            raise ValueError("expected one calibrated Wuji hand")
        body, = bodies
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
        speeds = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        self.step_rad = np.array([min(cap, speeds.get(name) or cap) / 120. for name, cap in
                                  zip(body.joint_names, [3.] * self.n + [4.] * 20, strict=True)])
        self.last_rad: np.ndarray | None = None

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
        center[2] = floor_m
        rise_m = max(.135, rim_m - floor_m + .067)
        carry_m = rise_m + _carry_reserve_m(target)
        grid = _height_map(frame.environment_m, center)
        occupied = np.argwhere(grid > 0.)
        columns = np.column_stack(((occupied - 50) * .005, grid[tuple(occupied.T)]))
        self.initial = np.clip(frame.q_rad, *self.limits.T)
        arm = self.initial[:self.n]
        height_m = max(.01, high[2] - floor_m)
        self.pad_radius_m = float(self.pads.r_m[:3].mean())
        self.low_wall = height_m < 2.75 * self.pad_radius_m
        self.floor_m = floor_m
        self.rim_m = rim_m
        self.release_tick: int | None = None
        self.edge_rad = np.zeros(20)
        self.shallow = _shallow_grasp(height_m, self.pad_radius_m)
        self.closing = 0.
        self.aperture_m: float | None = None
        band, level_m = _section(target, floor_m)
        best = np.inf
        angles = list(np.arange(12) * np.pi / 12.)
        if self.low_wall:
            angles.extend((np.arange(12) + .5) * np.pi / 12.)
        ordered = target[np.lexsort(target.T)]
        eigen, axes = np.linalg.eigh(np.cov(ordered[:, :2].T))
        if eigen[1] > 1.25 * eigen[0]:
            angles.append(float(np.arctan2(axes[1, 0], axes[0, 0])))
        for angle in angles:
            rotation = _yaw(angle)
            cross_section = (band - center) @ rotation
            width, depth, offset = _patch(cross_section)
            opposition = _opposition_error(cross_section[:, :2] - offset, width)
            alignment = abs(rotation[:2, 0] @ axes[:, 1])
            eccentricity = np.clip(1. - eigen[0] / max(eigen[1], 1e-9), 0., 1.)
            rot, palm, opened, closed, snug, links = self.pads.fit(width, height_m, depth, level_m)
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
                if cost < best:
                    best = cost
                    self.open, self.closed, self.snug = opened, closed, snug
                    self.pinch_axis = rot[0]
                    contact_pose = goal, orientation, contact
        goal, orientation, contact = contact_pose
        path = [contact]
        heights = list(np.linspace(0., rise_m, 13))
        for height in heights[1:]:
            q, _ = self._ik(goal + [0., 0., height], orientation, path[-1])
            path.append(q)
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
        self.last_rad = self.initial
        self.reference_level_m: float | None = None
        self.tightening = 0.
        self.trim_rad = np.zeros_like(self.closed)

    def _vertical(self, fraction: float) -> np.ndarray:
        x = np.interp(fraction, self.fractions, np.arange(len(self.vertical)))
        i = min(int(x), len(self.vertical) - 2)
        return self.vertical[i] + (x - i) * (self.vertical[i+1] - self.vertical[i])

    def _lift(self, tick: int) -> float:
        return _lift_fraction(tick, self.shallow, self.closing)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        tick = frame.tick
        if tick == 0:
            self._plan(frame)
        if self.last_rad is None:
            raise ValueError("expected reset frame")
        if tick < 113:
            blend = _curve(tick, 0, 112)
            entry = self._vertical(self.entry_fraction)
            desired = self.initial + blend * (np.r_[entry, self.open] - self.initial)
        else:
            reach = self.entry_fraction * (1. - _curve(tick, 112, 202))
            lift = self._lift(tick)
            arm = self._vertical(reach + lift)
            if tick >= 234:
                residual = self.last_rad[self.n:] - frame.q_rad[self.n:]
                moving = np.sign(self.snug - self.closed)
                lag = np.max(residual * moving * self.pads.active[:3], axis=1)
                if min(lag[0], max(lag[1:])) < .016:
                    self.tightening = min(1., self.tightening + .05)
            if tick >= 250:
                palm, _ = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                level_m = float(np.median(frame.targets_m[0][:, 2]) - palm[0, 2])
                if self.reference_level_m is None:
                    self.reference_level_m = level_m
                slip_m = self.reference_level_m - level_m
                self.tightening = min(self.tightening + .04,
                                      max(self.tightening, float(np.clip((slip_m - .0015) / .006, 0., 1.))))
            measured = frame.q_rad[self.n:]
            if tick >= 202:
                local, _, jac = self.pads.geometry(measured)
                if tick in (232, 248):
                    aperture_m = float((local[1:3].mean(0) - local[0]) @ self.pinch_axis)
                    if tick == 232:
                        self.aperture_m = aperture_m
                    elif self.aperture_m is not None:
                        self.closing = _settling_delay(self.aperture_m - aperture_m, self.pad_radius_m)
                if 228 <= tick <= 276:
                    palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                    tips_m = local[:3] @ rotation[0].T + palm[0]
                    gap_m = np.linalg.norm(tips_m[:, None] - frame.targets_m[0], axis=2).min(axis=1)
                    lag_rad = self.last_rad[self.n:] - measured
                    self.trim_rad = _pad_correction(jac[:3], self.pinch_axis, lag_rad, self.trim_rad, gap_m)
                    if self.low_wall and tick <= 252:
                        axis = rotation[0] @ self.pinch_axis
                        axis[2] = 0.
                        shift_m = _edge_correction(tips_m, frame.targets_m[0], _unit(axis), self.floor_m)
                        world_jac = jac[:3] @ rotation[0].T
                        gram = world_jac.transpose(0, 2, 1) @ world_jac + .00008 * np.eye(3)
                        solution = np.linalg.solve(gram, shift_m[:, :, None])
                        increment = (world_jac @ solution).sum(axis=0).ravel()
                        self.edge_rad = np.clip(self.edge_rad + np.clip(.10 * increment, -.005, .005), -.08, .08)
                if self.low_wall and tick >= 360 and self.release_tick is None:
                    palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
                    pads_m = local @ rotation[0].T + palm[0]
                    top_m = float(frame.targets_m[0][:, 2].max())
                    if top_m < self.rim_m and pads_m[:, 2].min() > self.rim_m + 2. * self.pad_radius_m:
                        self.release_tick = tick
            grip = self.closed + self.tightening * (self.snug - self.closed) + self.trim_rad + self.edge_rad
            hand = self.open + _curve(tick, 202, 233) * (grip - self.open)
            if self.release_tick is not None:
                hand += _curve(tick, self.release_tick, self.release_tick + 75) * (self.open - hand)
            if tick >= 202:
                # INVARIANT: Bounding commanded deflection limits stored elastic energy for a stalled joint.
                bound_rad = .042 + .009 * self.tightening * lift
                if self.low_wall:
                    bound_rad -= .008 * (1. - _curve(tick, 254, 280))
                delta_rad = np.clip(hand - measured, -bound_rad, bound_rad)
                hand = measured + _limit_squeeze(jac[:3], self.pinch_axis, delta_rad)
            desired = np.r_[arm, hand]
        bound = np.full_like(desired, .065)
        bound[:self.n] = .085 - .043 * _curve(tick, 163, 194) * (1. - _curve(tick, 255, 285))
        desired = frame.q_rad + np.clip(desired - frame.q_rad, -bound, bound)
        delta = np.clip(desired - self.last_rad, -self.step_rad, self.step_rad)
        self.last_rad = np.clip(self.last_rad + delta, *self.limits.T)
        return self.last_rad.copy()

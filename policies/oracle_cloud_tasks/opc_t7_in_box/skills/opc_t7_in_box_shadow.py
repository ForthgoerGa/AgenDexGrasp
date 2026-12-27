"""Shadow extraction using segmented surface geometry and measured finger tracking."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    euler_xyz_to_matrix,
    forward_kinematics,
    hand_collision_spheres,
    hand_kinematic_frame,
    inverse_kinematics,
    kinematic_tree_from_embodiment,
)

from .cloud_policy import CloudFrame
from .cloud_shadow import HandFeedback
from .opc_t7_in_box_xhand import _Approach, _BoxController


@dataclass(frozen=True)
class _Box:
    low_m: np.ndarray
    high_m: np.ndarray
    floor_m: float
    rim_m: float
    clutter_m: np.ndarray

    def sweep_m(self, xyz_m: np.ndarray, radii_m: np.ndarray) -> float:
        nearest_m = np.minimum(abs(xyz_m[:, :2] - self.low_m), abs(xyz_m[:, :2] - self.high_m))
        lateral_m = np.maximum(self.low_m - xyz_m[:, :2], xyz_m[:, :2] - self.high_m)
        side_m = np.maximum(nearest_m, lateral_m[:, ::-1])
        vertical_m = np.maximum(self.floor_m - xyz_m[:, 2], xyz_m[:, 2] - self.rim_m)
        walls_m = np.maximum(side_m.min(axis=1) - .006, vertical_m)
        return float(np.min(walls_m - radii_m))

    def gaps(self, xyz_m: np.ndarray, radii_m: np.ndarray) -> tuple[float, float]:
        inside_m = np.minimum(xyz_m[:, :2] - self.low_m, self.high_m - xyz_m[:, :2])
        wall_m = np.maximum(inside_m.min(axis=1), xyz_m[:, 2] - self.rim_m) - radii_m
        if not len(self.clutter_m):
            return float(wall_m.min()), np.inf
        delta_m = xyz_m[:, None] - self.clutter_m
        horizontal_m = np.hypot(delta_m[:, :, 0], delta_m[:, :, 1]) - .005
        blocker_m = np.maximum(horizontal_m, delta_m[:, :, 2]) - radii_m[:, None]
        return float(wall_m.min()), float(blocker_m.min())


def _modes(values_m: np.ndarray) -> np.ndarray:
    bins, counts = np.unique(np.rint(values_m * 1000), return_counts=True)
    if not len(counts):
        return np.empty(0)
    return bins[counts >= max(4, counts.max() * .18)] * .001


def _box(environment_m: np.ndarray, bounds_m: np.ndarray) -> _Box:
    env = np.asarray(environment_m, dtype=float)
    low_m, high_m = bounds_m
    sides = []
    tops = []
    for axis in range(2):
        for sign, edge_m in ((-1, low_m[axis]), (1, high_m[axis])):
            beyond = env[(env[:, axis] - edge_m) * sign >= -.002]
            faces = []
            for level in _modes(beyond[:, axis]):
                plane = beyond[np.abs(beyond[:, axis] - level) <= .0015]
                spans = np.ptp(plane, axis=0)
                area = spans[1 - axis] * spans[2]
                faces.append((area * np.sqrt(len(plane)), level, plane))
            if not faces or max(row[0] for row in faces) <= 0.:
                raise ValueError("missing vertical box wall")
            best = max(row[0] for row in faces)
            _, coordinate_m, wall = min(
                (row for row in faces if row[0] >= .60 * best), key=lambda row: sign * row[1]
            )
            sides.append(coordinate_m)
            tops.append(np.quantile(wall[:, 2], .997))
    lo, hi = np.array(sides).reshape(2, 2).T
    rim_m = float(np.median(tops))
    interior = env[np.all((env[:, :2] > lo + .002) & (env[:, :2] < hi - .002), axis=1)]
    support = interior[interior[:, 2] <= low_m[2] + .004]
    planes = _modes(support[:, 2])
    if not len(planes) or rim_m <= planes.max():
        raise ValueError("missing box floor or rim")
    bins = np.rint(support[:, 2] * 1000)
    counts = np.array([np.count_nonzero(bins == round(level * 1000)) for level in planes])
    floor_m = float(planes[counts >= .55 * counts.max()].max())
    clutter = interior[interior[:, 2] > floor_m + .004]
    if len(clutter):
        cells, indices = np.unique(np.rint(clutter[:, :2] / .007), axis=0, return_inverse=True)
        heights_m = np.full(len(cells), -np.inf)
        np.maximum.at(heights_m, indices.reshape(-1), clutter[:, 2])
        clutter = np.column_stack((cells * .007, heights_m))
    return _Box(lo, hi, floor_m, rim_m, clutter)


@dataclass(frozen=True)
class _Grip:
    rotation: np.ndarray
    open_rad: np.ndarray
    touch_rad: np.ndarray
    touch_m: np.ndarray
    closed_rad: np.ndarray
    open_m: np.ndarray
    closed_m: np.ndarray
    spheres_m: np.ndarray
    radii_m: np.ndarray


class _Hand:
    def __init__(self, body: EmbodimentPublicSpec, initial_rad: np.ndarray) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.chain = arm_hand_chain_from_embodiment(body)
        names = self.chain.joint_names
        self.output = [names.index(name) for name in body.joint_names]
        self.order = [names.index(name) for name in self.tree.active_joint_names]
        self.limits = np.asarray(body.joint_limits_rad)[np.argsort(self.output)]
        self.home = np.clip(initial_rad[np.argsort(self.output)], *self.limits.T)
        self.n = self.chain.arm_dof
        self.bounds = self.limits[self.n:].T.copy()
        self.thumb_joints = np.array([name[-4:].startswith("THJ") for name in self.chain.hand_joint_names])
        lower, upper = self.bounds
        flex = np.where(-lower > upper, lower, upper)
        self.rest = np.clip(np.zeros_like(flex), lower, upper)
        self.flex = np.where(abs(upper + lower) < .15 * (upper - lower), self.rest, flex)
        frame = hand_kinematic_frame(self.tree, body.palm_link, body.fingertip_links, self.rest, .48 * self.flex)
        self.basis = frame["canonical_to_palm_rot"]
        parents = {joint.child: joint for joint in body.kinematic_joints}
        self.bases = []
        rays = []
        frames = self.frames(self.home)
        for i, tip in enumerate(body.fingertip_links):
            base = parents[tip].parent
            while base != body.palm_link and np.linalg.norm(frames[tip][:3, 3] - frames[base][:3, 3]) < .008:
                base = parents[base].parent
            self.bases.append(base)
            link = tip
            while link != body.palm_link:
                joint = parents[link]
                if joint.joint_type != "fixed":
                    col = self.chain.hand_joint_names.index(joint.mimic_joint or joint.name)
                    rays.append((i, col, joint))
                link = joint.parent
        self.links = [joint.child for _, _, joint in rays]
        self.fingers = np.array([i for i, _, _ in rays])
        self.cols = np.array([k for _, k, _ in rays])
        axes = np.array([joint.axis for _, _, joint in rays], float)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        self.axes = axes * np.array([j.mimic_multiplier if j.mimic_joint else 1. for _, _, j in rays])[:, None]
        tips = self.pads(self.rest, self.basis)[0]
        self.thumb = int(np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1)))
        self.side = np.full(len(tips), -1.)
        self.side[self.thumb] = 1.
        self.lateral = tips[:, 1].copy()
        self.lateral[self.thumb] = np.median(self.lateral[self.side < 0])

    def frames(self, q_rad: np.ndarray) -> dict[str, np.ndarray]:
        return self.tree.link_transforms(q_rad[self.order], self.body.base_pose_world)

    def pads(self, hand_rad: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, ...]:
        frames = self.frames(np.r_[self.home[:self.n], hand_rad])
        palm = frames[self.body.palm_link]
        tips = np.array([frames[t][:3, 3] for t in self.body.fingertip_links])
        bases = np.array([frames[t][:3, 3] for t in self.bases])
        transform = palm[:3, :3] @ rotation.T
        direction = (tips - bases) @ transform
        direction /= np.maximum(1e-6, np.linalg.norm(direction, axis=1, keepdims=True))
        pivots = np.array([frames[t] for t in self.links])
        axes = np.einsum("ijk,ik->ij", pivots[:, :3, :3], self.axes)
        dp = np.zeros((len(tips), len(hand_rad), 3))
        dt = np.zeros_like(dp)
        np.add.at(dp, (self.fingers, self.cols), np.cross(axes, tips[self.fingers] - pivots[:, :3, 3]) @ transform)
        np.add.at(dt, (self.fingers, self.cols), np.cross(axes @ transform, direction[self.fingers]))
        return (tips - palm[:3, 3]) @ transform, direction, dp, dt

    def fit(self, width_m: float, lateral_m: float, opening_m: float) -> _Grip:
        y = self.lateral.copy()
        y[self.thumb] += lateral_m
        prior = .43 * self.flex
        pose = np.r_[prior, .90, -.035, .14]
        limits = np.column_stack((self.bounds, [[-.10, -.25, .02], [1.6, .25, .35]]))
        curl = np.where(self.side < 0, .09, .39)
        for _ in range(13):
            rot = euler_xyz_to_matrix(0., -pose[-3], 0.) @ self.basis
            p, d, dp, dd = self.pads(pose[:-3], rot)
            residual = np.r_[
                p[:, 0] - pose[-2] - self.side * (.5 * width_m + .006),
                .55 * (p[:, 2] - pose[-1]), .7 * (p[:, 1] - y),
                .026 * (d[:, 0] + self.side * curl), .018 * (d[:, 2] - .96),
                .005 * (pose[:-3] - prior), .004 * (pose[-3] - .85),
            ]
            count = len(p)
            jac = np.zeros((len(residual), len(pose)))
            jac[:-1, :-3] = np.vstack((dp[:, :, 0], .55 * dp[:, :, 2], .7 * dp[:, :, 1],
                                       .026 * dd[:, :, 0], .018 * dd[:, :, 2], .005 * np.eye(len(prior))))
            jac[:5 * count, -3] = np.r_[-p[:, 2], .55 * p[:, 0], np.zeros(count), -.026 * d[:, 2], .018 * d[:, 0]]
            jac[:count, -2] = -1.
            jac[count:2 * count, -1] = -.55
            jac[-1, -3] = .004
            pose = _step(pose, limits, jac, residual)

        rotation = euler_xyz_to_matrix(0., -pose[-3], 0.) @ self.basis
        desired = np.column_stack((.5 * width_m * self.side, y - y[self.thumb], np.zeros(count)))
        weight = np.tile([1., .32, .84], (count, 1))
        weight[self.thumb] = (1.6, 1., 1.4)
        limits[:, -3:] = np.array([[-.26], [.26]])

        def solve(start: np.ndarray, space_m: float, anchor: float) -> np.ndarray:
            target = desired.copy()
            target[:, 0] += self.side * space_m
            penalty = np.r_[np.full(len(prior), .009), np.full(3, anchor)]
            q = start
            for _ in range(9):
                tips, _, dp, _ = self.pads(q[:-3], rotation)
                residual = (tips + q[-3:] - target) * weight
                jac = np.column_stack((dp.transpose(0, 2, 1).reshape(-1, len(prior)), np.tile(np.eye(3), (count, 1))))
                jac *= weight.reshape(-1, 1)
                q = _step(q, limits, np.vstack((jac, np.diag(penalty))),
                          np.r_[residual.ravel(), penalty * (q - start)])
            return q

        touch = solve(np.r_[pose[:-3], -pose[-2], -y[self.thumb], -pose[-1]], .005, .08)
        opened = solve(touch, opening_m, .42)
        closed = solve(touch, -np.clip(.38 * width_m, .010, .020), .42)
        envelopes = []
        for q in (opened, closed):
            xyz, radii = hand_collision_spheres(self.tree, q[:-3], palm_link=self.body.palm_link)
            envelopes.append(np.column_stack((xyz @ rotation.T + q[-3:], radii)))
        envelope = np.vstack(envelopes)
        return _Grip(rotation, opened[:-3], touch[:-3], touch[-3:], closed[:-3],
                     opened[-3:], closed[-3:], envelope[:, :3], envelope[:, 3])


def _step(pose: np.ndarray, limits: np.ndarray, jac: np.ndarray, residual: np.ndarray) -> np.ndarray:
    delta = np.linalg.solve(jac.T @ jac + 2e-5 * np.eye(len(pose)), -jac.T @ residual)
    return np.clip(pose + delta / max(1., abs(delta).max() / .35), *limits)


@dataclass(frozen=True)
class _Pose:
    score: float
    center_m: np.ndarray
    frame: np.ndarray
    grip: _Grip
    shallow: bool
    thin: bool
    align_thumb: bool
    scoop: bool = False


def _opposing_gap_m(cloud_m: np.ndarray, pads_m: np.ndarray, thumb: int) -> float:
    delta = pads_m[:, None, :] - cloud_m
    distances_m = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))
    others = np.arange(len(pads_m)) != thumb
    return float(max(distances_m[thumb], distances_m[others].min()))


def _entry_offset_m(pads_m: np.ndarray, low_m: np.ndarray, high_m: np.ndarray,
                    travel_m: np.ndarray, inward_m: np.ndarray) -> tuple[np.ndarray, bool]:
    lower_m = pads_m[:, :2].min(0) - low_m
    upper_m = high_m - pads_m[:, :2].max(0)
    margin_m = .033 + np.clip(abs(travel_m) * .26, 0., .057)
    start_m = np.where(travel_m < 0., margin_m, .032) - lower_m
    end_m = upper_m - np.where(travel_m > 0., margin_m, .032)
    entry_m = inward_m * min(.20, .018 / max(.001, np.linalg.norm(inward_m)))
    guarded = bool(np.any((entry_m < start_m) | (entry_m > end_m)))
    if guarded:
        centered_m = (upper_m - lower_m) * .5
        entry_m = np.where(start_m > end_m, centered_m, np.clip(entry_m, start_m, end_m))
        entry_m = np.clip(entry_m, -.065, .065)
    return entry_m, guarded


def _section_cost_m(points_m: np.ndarray, touch_m: np.ndarray, thumb: int) -> float:
    delta_m = touch_m[:, None] - points_m
    distance_m = np.sqrt(np.einsum("ijk,ijk->ij", delta_m, delta_m).min(axis=1))
    lateral_m = abs(touch_m[:, 1] - touch_m[thumb, 1])
    fingers = np.arange(len(distance_m)) != thumb
    support_m = distance_m[fingers] + .55 * np.maximum(lateral_m[fingers] - .011, 0.)
    return float(max(distance_m[thumb], support_m.min()) + .40 * np.partition(support_m, 1)[1])


def _proposals(hand: _Hand, box: _Box, points_m: np.ndarray, *, focus: bool = True,
               retry: bool = False, compact: bool = False) -> list[_Pose]:
    low_m, high_m = np.quantile(points_m, [.002, .998], axis=0)
    height_m = high_m[2] - box.floor_m
    depth_m = max(high_m[2] - .056, box.floor_m + np.clip(.13 * height_m - .002, .005, .014))
    thin = height_m < .028
    shallow = height_m < .056
    if shallow:
        depth_m = max(depth_m, box.floor_m + min(.012, .30 * height_m))
    if thin:
        depth_m = box.floor_m + np.clip(.38 * height_m, .005, .010)
    else:
        depth_m = max(depth_m, box.floor_m + .009)
    band = points_m[points_m[:, 2] >= depth_m - .006]
    if len(band) < 4:
        band = points_m
    raised = False
    if focus and height_m < .035:
        upper = points_m[points_m[:, 2] > box.floor_m + .48 * height_m]
        if len(upper) >= max(12, .12 * len(points_m)):
            peak_m = np.sort(upper, axis=0).mean(0)
            centroid_m = np.sort(points_m, axis=0).mean(0)
            raised = np.linalg.norm(peak_m[:2] - centroid_m[:2]) > max(.008, .32 * height_m)
            if raised:
                band = upper
                depth_m = box.floor_m + np.clip(.51 * height_m, .008, .016)
    gap = np.min(np.minimum(low_m[:2] - box.low_m, box.high_m - high_m[:2]))
    angles = np.arange(36) * np.pi / 18
    if retry and gap >= .025:
        angles += np.pi / 36
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    spans = np.quantile(band[:, :2] @ axes.T, [.002, .998], axis=0)
    widths_m = spans[1] - spans[0]
    slender = widths_m.min() < .026
    wide = shallow and widths_m.min() > .065 and height_m < .5 * widths_m.min()
    against_wall = gap < .012
    precision = slender or wide or thin or against_wall or raised
    edge = focus and thin and slender
    reserve_rad = .105 if wide or edge else (.065 if thin else .040)
    fraction = .18 if wide or edge else .12
    if raised and thin and len(band) < .3 * len(points_m):
        reserve_rad = .155
        fraction = .20
        depth_m += .002
    margin = np.minimum(reserve_rad, fraction * np.ptp(hand.bounds, axis=0)) * hand.thumb_joints
    hand.bounds += np.outer([1., -1.], margin)
    center_xy = .5 * (low_m[:2] + high_m[:2])
    if raised:
        center_xy = peak_m[:2]
    tight = gap < .040 or len(box.clutter_m) > 0
    modes = ((.020, .017), (.0, .016), (.028, .010)) if tight else ((.020, .020), (.0, .019))
    if thin:
        modes = ((.018, .014), (.0, .013), (.026, .010))
    if slender and not thin:
        depth_m = box.floor_m + np.clip(.25 * height_m, .007, .012)
    if slender:
        modes = ((.011, .019), (.022, .017), *modes)
    elif wide or against_wall:
        modes = ((.011, .021), (.022, .019), *modes)
    if edge:
        modes = ((.011, .014), (.0, .011), (.018, .012), *modes)
    templates = {}
    choices = []
    approach = _Approach.observe(points_m, box.low_m, box.high_m, box.floor_m)
    narrow = gap < .025 or (gap < .035 and widths_m.min() < .050 and not retry)
    eligible = approach.parallel(axes) if narrow else np.ones(len(axes), dtype=bool)
    crowded = (retry or thin) and widths_m.min() > .050
    if crowded and not thin:
        modes += ((.012, .009), (.021, .008), (.0, .009))
    if compact:
        eligible = np.ones(len(axes), dtype=bool)
        modes = ((.010, .009), (.020, .010), (0., .008))
    max_width_m = max(.048, widths_m[eligible].min() + .028)
    offsets = (0., -.012, .012, -.024, .024) if crowded else (0., -.012, .012)
    if compact:
        offsets = (0., -.009, .009, -.018, .018, -.032, .032)
    for i in np.argsort(widths_m, kind="stable"):
        if not eligible[i]:
            continue
        width_m = widths_m[i]
        if width_m > max_width_m:
            break
        x, y = axes[i]
        frame = np.array([[x, y, 0.], [y, -x, 0.], [0., 0., -1.]])
        u, v = (band[:, :2] @ frame[:2, :2]).T
        left_m, right_m = spans[:, i]
        front = v[u >= right_m - .005]
        back = v[u <= left_m + .005]
        near = max(front.min(), back.min())
        far = min(front.max(), back.max())
        middle = center_xy @ frame[:2, 1]
        along = np.clip(.5 * (near + far), middle - .018, middle + .018)
        local_m = band @ frame if precision else None
        for lateral_m, opening_m in modes:
            size_m = float(np.clip(round(width_m / .008) * .008, .024, .112))
            key = size_m, lateral_m, opening_m
            if key not in templates:
                grip = hand.fit(*key)
                pads = hand.pads(grip.closed_rad, grip.rotation)[0] + grip.closed_m
                entry = hand.pads(grip.open_rad, grip.rotation)[0] + grip.open_m
                touch = hand.pads(grip.touch_rad, grip.rotation)[0] + grip.touch_m
                templates[key] = grip, pads, entry, touch
            grip, pads, entry, touch = templates[key]
            for offset_m in offsets:
                center_m = frame @ [.5 * (left_m + right_m), along + offset_m, -depth_m]
                if compact and narrow:
                    center_m[:2] += .012 * approach.inward
                if narrow and not retry:
                    center_m[:2] += .004 * approach.inward
                wall_m, blocker_m = box.gaps(grip.spheres_m @ frame.T + center_m, grip.radii_m)
                if wall_m < -.014 or blocker_m < -.021:
                    continue
                lateral = pads[:, 1] + center_m @ frame[:, 1]
                dist = np.hypot(lateral[:, None] - v, pads[:, None, 0] + .5 * (left_m + right_m) - u)
                distances = dist.min(axis=1)
                miss = max(distances[hand.thumb], distances[hand.side < 0].min())
                free = (entry[:, 0] * hand.side).min() - .5 * width_m
                score = (
                    .78 * width_m + .50 * max(0., near - far) + .8 * abs(along + offset_m - middle)
                    + 5. * max(0., .011 - free) + 4. * max(0., .004 - wall_m)
                    + 2.7 * max(0., .005 - blocker_m) + 2. * max(0., miss - .014)
                    + .004 * (lateral_m == 0.)
                )
                if shallow:
                    overlap_m = np.maximum(near - lateral, lateral - far)
                    thumb_m = overlap_m[hand.thumb]
                    across_m = np.sort(overlap_m[hand.side < 0])
                    score += 1.6 * max(0., thumb_m) + max(0., across_m[1])
                    score += 1.2 * abs(lateral[hand.thumb] - middle)
                if thin:
                    score += 4. * max(0., .010 - wall_m) + 2. * max(0., .009 - blocker_m)
                if thin or retry:
                    entry_gap = box.gaps(entry @ frame.T + center_m, np.full(len(entry), .010))[1]
                    score += 14. * max(0., -.006 - entry_gap)
                touch_m = touch @ frame.T + center_m
                bilateral_m = _opposing_gap_m(band, touch_m, hand.thumb)
                squeeze_m = (.5 * (touch + pads)) @ frame.T + center_m
                engaged_m = _opposing_gap_m(band, squeeze_m, hand.thumb)
                score += 2.5 * max(0., bilateral_m - .013) + 2. * max(0., engaged_m - .010)
                if raised:
                    score += 1.8 * np.linalg.norm(center_m[:2] - center_xy)
                    score += 3. * max(0., bilateral_m - .009)
                if local_m is not None:
                    support_m = _section_cost_m(local_m, touch + center_m @ frame, hand.thumb)
                    score += 2.5 * max(0., support_m - .014)
                    if slender:
                        score += 1.4 * abs(along + offset_m - middle)
                        score += 2. * max(0., .015 - free)
                choices.append(_Pose(float(score), center_m, frame, grip, shallow, thin,
                                     raised or edge or slender, (retry or thin) and approach.scoop))
    return sorted(choices, key=lambda o: o.score)


def _solve(hand: _Hand, seed: np.ndarray, pos_m: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    q = inverse_kinematics(hand.chain, seed, pos_m, rotation, max_iters=36,
                           damping=.018, joint_limits_rad=hand.limits[:hand.n])
    p, r = forward_kinematics(hand.chain, q)
    if not np.isfinite(q).all() or np.linalg.norm(p - pos_m) + .2 * np.linalg.norm(r - rotation) > .002:
        raise ValueError("palm pose unreachable")
    return q


def _schedule(phases: list[tuple[str, np.ndarray]], speed_rad_s: np.ndarray, tight: bool = False) -> tuple[np.ndarray, list[str]]:
    costs = [np.max(np.abs(np.diff(q, axis=0)) * 120 / speed_rad_s, axis=1) for _, q in phases]
    minimum = np.array([c.sum() for c in costs])
    if np.ceil(minimum).sum() > 360:
        raise ValueError("insufficient time to extract and hold")
    budget = max(358 if tight else 350, int(np.ceil(minimum).sum()))
    weights = np.array([.21, .36, .16, .08, .19]) if tight else np.array([.24, .23, .18, .10, .25])
    steps = np.ceil(minimum).astype(int)
    steps += np.floor((budget - steps.sum()) * weights).astype(int)
    rows = []
    labels = []
    for (label, q), cost, n in zip(phases, costs, steps, strict=True):
        if n == 0:
            continue
        edges = np.r_[0., np.cumsum(cost)]
        ramp = max(0., min(.22, 1. - edges[-1] / n))
        t = np.arange(1, n + 1) / n
        if ramp > 1e-6:
            near = np.minimum(t, 1 - t)
            alpha = (np.minimum(near, ramp) ** 2 / (2 * ramp) + np.maximum(near - ramp, 0.)) / (1. - ramp)
            t = np.where(t <= .5, alpha, 1. - alpha)
        rows.append(np.column_stack([np.interp(t * edges[-1], edges, col) for col in q.T]))
        labels.extend([label] * n)
    hold = 481 - len(labels)
    rows.append(np.tile(rows[-1][-1], (hold, 1)))
    return np.vstack(rows), labels + ["hold"] * hold


def _route(hand: _Hand, box: _Box, pose: _Pose, lift_m: float,
           speed: np.ndarray) -> tuple[np.ndarray, list[str], float]:
    grip = pose.grip
    rotation = pose.frame @ grip.rotation
    start_m = pose.center_m + pose.frame @ grip.open_m
    end_m = pose.center_m + pose.frame @ grip.closed_m
    q = _solve(hand, hand.home[:hand.n], start_m, rotation)
    seated = np.r_[q, grip.open_rad]
    carry = _solve(hand, q, end_m, rotation)
    closed = np.r_[carry, grip.closed_rad]
    closure = [seated, closed]
    if pose.shallow:
        touch = _solve(hand, q, pose.center_m + pose.frame @ grip.touch_m, rotation)
        closure.insert(1, np.r_[touch, grip.touch_rad])
        if pose.thin:
            leveled = [seated]
            for start, end in zip(closure[:-1], closure[1:], strict=True):
                middle = .5 * (start + end)
                p, _ = forward_kinematics(hand.chain, middle[:hand.n])
                pads = hand.pads(middle[hand.n:], rotation)[0] + p
                p[2] += np.clip(pose.center_m[2] - pads[:, 2].min(), 0., .005)
                middle[:hand.n] = _solve(hand, middle[:hand.n], p, rotation)
                leveled.extend((middle, end))
            closure = leveled
    inward = .5 * (box.low_m + box.high_m) - pose.center_m[:2]
    distance_m = max(.001, np.linalg.norm(inward))
    pads_m = hand.pads(grip.open_rad, rotation)[0] + start_m
    home_m = forward_kinematics(hand.chain, hand.home[:hand.n])[0]
    travel_m = start_m[:2] - home_m[:2]
    entry_m, guarded = _entry_offset_m(pads_m, box.low_m, box.high_m, travel_m, inward)
    lateral_clearance_m = np.min(np.minimum(pads_m[:, :2] - box.low_m, box.high_m - pads_m[:, :2]))
    narrow = guarded and lateral_clearance_m < .050
    shift_m = inward * min(.15, .008 / distance_m)
    if pose.shallow:
        shift_m *= .35
    if pose.scoop:
        entry_m += .008 * inward / distance_m
        shift_m = .009 * inward / distance_m
    approach_m = box.rim_m + .053 - pose.center_m[2]
    insertion = [seated]
    for t in np.linspace(0., 1., 9)[1:]:
        if narrow:
            alpha = np.clip((t - .17) / .43, 0., 1.)
            blend = alpha * alpha * (3. - 2. * alpha)
        else:
            blend = np.clip((t - .3) / .55, 0., 1.)
        target = start_m + np.r_[entry_m * blend, t * approach_m]
        q = _solve(hand, q, target, rotation)
        insertion.append(np.r_[q, grip.open_rad])
    peel = [closed]
    for t in (.5, 1.):
        carry = _solve(hand, carry, end_m + t * np.r_[shift_m, .021], rotation)
        peel.append(np.r_[carry, grip.closed_rad])
    lift = [peel[-1]]
    for dz_m in np.linspace(.021, lift_m, 10)[1:]:
        carry = _solve(hand, carry, end_m + np.r_[shift_m, dz_m], rotation)
        lift.append(np.r_[carry, grip.closed_rad])
    sweep_m = np.inf
    blocker_m = np.inf
    if hand.body.link_collision_spheres:
        links, local_m, radii_m = zip(*hand.body.link_collision_spheres)
        offsets = np.column_stack((local_m, np.ones(len(local_m))))
        ids = tuple(dict.fromkeys(links))
        indices = [ids.index(name) for name in links]
        reach = np.linspace(hand.home, insertion[-1], 13)
        radii = np.asarray(radii_m)
        obstacle_top_m = box.clutter_m[:, 2].max(initial=-np.inf)
        for row in [*reach[1:-1], *insertion, *closure[1:-1], *peel, *lift[1:]]:
            frames = hand.frames(row)
            transforms = np.array([frames[name][:3] for name in ids])
            centers_m = np.einsum("ijk,ik->ij", transforms[indices], offsets)
            sweep_m = min(sweep_m, box.sweep_m(centers_m, radii))
            if sweep_m < -.016:
                raise ValueError("approach crosses box walls")
            low = centers_m[:, 2] - radii < obstacle_top_m
            if np.any(low):
                blocker_m = min(blocker_m, box.gaps(centers_m[low], radii[low])[1])
    phases = [
        ("reach", np.array([hand.home, insertion[-1]])),
        ("insert", np.array(insertion[::-1])),
        ("close", np.array(closure)),
        ("lift", np.array(peel)),
        ("lift", np.array(lift)),
    ]
    rates = speed.copy()
    if guarded:
        rates[np.asarray(hand.output) < hand.n] *= .87
    wrist = hand.output.index(hand.n - 1)
    if pose.thin and abs(insertion[-1][hand.n - 1] - hand.home[hand.n - 1]) > 2.2:
        rates[wrist] = min(rates[wrist], 2.1)
    try:
        path, labels = _schedule([(label, q[:, hand.output]) for label, q in phases], rates, guarded)
    except ValueError:
        if np.array_equal(rates, speed):
            raise
        path, labels = _schedule([(label, q[:, hand.output]) for label, q in phases], speed, guarded)
    if narrow:
        path, labels = _settle_above_rim(path, labels, speed)
    penalty = 1.6 * max(0., .008 - sweep_m) + 1.3 * max(0., -.004 - blocker_m)
    return path, labels, penalty


def _settle_above_rim(path: np.ndarray, labels: list[str], speed: np.ndarray) -> tuple[np.ndarray, list[str]]:
    start = labels.index("insert")
    end = labels.index("close")
    rows = path[start - 1:end]
    costs = np.max(abs(np.diff(rows, axis=0)) * 120. / speed, axis=1)
    slack = len(costs) - costs.sum()
    pause = min(12, max(0, int(.40 * slack)))
    if not pause:
        return path, labels
    durations = 1. - (1. - costs) * (pause / slack)
    times = np.r_[pause, pause + np.cumsum(durations)]
    query = np.arange(1, len(rows))
    path[start:end] = np.column_stack([np.interp(query, times, col) for col in rows.T])
    return path, labels


def _thumb_step_m(points_m: np.ndarray, pads_m: np.ndarray, thumb: int,
                  lag_rad: float) -> np.ndarray:
    finger_m = np.delete(pads_m, thumb, axis=0)
    delta_m = points_m - pads_m[thumb]
    distance_m = np.linalg.norm(delta_m, axis=1)
    gap_m = float(distance_m.min())
    opposed_m = np.linalg.norm(points_m - finger_m[:, None], axis=2).min()
    load = np.clip((.085 - lag_rad) / .055, 0., 1.)
    if load == 0. or gap_m <= .009 or gap_m > .032 or opposed_m > .014:
        return np.zeros(3)
    near_m = delta_m[distance_m <= gap_m + .003]
    step_m = np.sort(near_m, axis=0).mean(0)
    step_m[2] = 0.
    length_m = min(.009, gap_m - .008)
    return step_m * (load * length_m / max(.004, np.linalg.norm(step_m)))


def _seat_step_m(points_m: np.ndarray, pads_m: np.ndarray, thumb: int, digit: int,
                 lag_rad: float) -> np.ndarray:
    if digit == thumb:
        return _thumb_step_m(points_m, pads_m, thumb, lag_rad)
    pair = pads_m[[digit, thumb]]
    step_m = _thumb_step_m(points_m, pair, 0, lag_rad)
    inward_m = pair[1, :2] - pair[0, :2]
    return step_m if step_m[:2] @ inward_m > 0. else np.zeros(3)


def _pad_support(points_m: np.ndarray, pads_m: np.ndarray, thumb: int) -> tuple[np.ndarray, float]:
    delta_m = pads_m[:, None] - points_m
    gap_m = np.sqrt(np.einsum("ijk,ijk->ij", delta_m, delta_m).min(axis=1))
    other = np.arange(len(pads_m)) != thumb
    weights = np.clip((.014 - gap_m[other]) / .004, 0., 1.)
    if not np.any(weights):
        return gap_m, 0.
    support_m = np.average(pads_m[other], axis=0, weights=weights)
    midpoint_m = .5 * (pads_m[thumb] + support_m)
    center_m = np.sort(points_m, axis=0).mean(axis=0, dtype=float)
    return gap_m, float(np.linalg.norm(center_m[:2] - midpoint_m[:2]))


def _ease_lift(path: np.ndarray, lift: int, hold: int) -> int:
    extra = min(12, 360 - hold)
    if extra <= 0 or hold <= lift:
        return hold
    knots = path[lift - 1:hold]
    query = np.linspace(0., len(knots) - 1., len(knots) + extra)
    stretched = np.column_stack([np.interp(query, np.arange(len(knots)), row) for row in knots.T])
    path[lift - 1:hold + extra] = stretched
    return hold + extra


class _Retention:
    def __init__(self, hand: _Hand, pose: _Pose) -> None:
        self.hand = hand
        self.initial_m: np.ndarray | None = None
        self.bias_rad = np.zeros_like(hand.home)
        squeeze = pose.grip.closed_rad - pose.grip.touch_rad
        self.squeeze_rad = np.r_[np.zeros(hand.n), np.clip(squeeze, -.26, .26)][hand.output]
        self.offset_m = pose.center_m
        self.thin = pose.thin
        self.align_thumb = pose.align_thumb or pose.thin
        self.bounds = np.vstack((hand.limits[:hand.n], hand.bounds.T))[hand.output].T
        self.trim_rad = np.zeros(hand.body.hand_dof)
        self.preload_rad = np.zeros(hand.body.hand_dof)
        self.weak = False
        self.eccentric_m = 0.
        self.opposition = pose.frame[:, 0]

    def support(self, frame: CloudFrame, previous: np.ndarray, command: np.ndarray,
                lifting: bool) -> np.ndarray:
        if lifting and not self.weak:
            return command
        hand = self.hand
        order = np.argsort(hand.output)
        q = frame.q_rad[order]
        p, r = forward_kinematics(hand.chain, q[:hand.n])
        pads, _, jac, _ = hand.pads(q[hand.n:], r)
        cloud = frame.targets_m[0]
        gap_m, lever_m = _pad_support(cloud, pads + p, hand.thumb)
        across_m = np.sort(gap_m[hand.side < 0])
        supported = max(gap_m[hand.thumb], across_m[0]) < .012
        if not lifting:
            self.weak = bool(supported and (lever_m > .010 or across_m[1] > .010))
            return command
        if self.initial_m is None:
            return command
        center_m = np.sort(cloud, axis=0).mean(axis=0, dtype=float)
        slip_m = (self.initial_m - (center_m - p) @ r) @ r.T
        target_rad = np.zeros_like(self.preload_rad)
        if max(gap_m[hand.thumb], across_m[0]) < .017:
            lag_rad = abs(previous[order][hand.n:] - q[hand.n:])
            drop = np.clip(slip_m[2] / .009, 0., 1.)
            stroke_m = .0035 + .0045 * drop
            linear = jac.transpose(0, 2, 1).reshape(-1, len(target_rad))
            inward = -hand.side[:, None] * self.opposition
            move_m = stroke_m * inward * np.clip((.020 - gap_m[:, None]) / .008, 0., 1.)
            target_rad = np.linalg.solve(linear.T @ linear + .00030 * np.eye(len(target_rad)),
                                         linear.T @ move_m.ravel())
            target_rad = np.clip(target_rad, -.095, .095) * np.clip((.20 - lag_rad) / .10, 0., 1.)
        self.preload_rad += np.clip(target_rad - self.preload_rad, -.009, .009)
        return command + np.r_[np.zeros(hand.n), self.preload_rad][hand.output]

    def seat(self, frame: CloudFrame, previous: np.ndarray, command: np.ndarray) -> np.ndarray:
        hand = self.hand
        order = np.argsort(hand.output)
        q = frame.q_rad[order]
        actual = q[hand.n:]
        lag_rad = abs(previous[order][hand.n:] - actual)
        p, r = forward_kinematics(hand.chain, q[:hand.n])
        pads, _, dp, _ = hand.pads(actual, r)
        cloud = frame.targets_m[0]
        pads += p
        gaps, _ = _pad_support(cloud, pads, hand.thumb)
        nearest = int(np.argmin(np.where(hand.side < 0, gaps, np.inf)))
        digit = hand.thumb if gaps[hand.thumb] >= gaps[nearest] else nearest
        joints = hand.cols[hand.fingers == digit]
        step_m = _seat_step_m(cloud, pads, hand.thumb, digit, float(lag_rad[joints].max()))
        jac = dp[digit].T
        delta_rad = jac.T @ np.linalg.solve(jac @ jac.T + .00035 * np.eye(3), step_m)
        goal = np.clip(delta_rad, -.095, .095)
        self.trim_rad += np.clip(goal - self.trim_rad, -.012, .012)
        return command + np.r_[np.zeros(hand.n), self.trim_rad][hand.output]

    def adjust(self, frame: CloudFrame, command_rad: np.ndarray, phase: str) -> np.ndarray:
        if phase not in ("close", "lift", "hold"):
            return command_rad
        cloud = frame.targets_m[0]
        center_m = np.sort(cloud, axis=0).mean(axis=0, dtype=float)
        q = frame.q_rad[np.argsort(self.hand.output)]
        p, r = forward_kinematics(self.hand.chain, q[:self.hand.n])
        local_m = (center_m - p) @ r
        if phase == "close" or self.initial_m is None:
            self.initial_m = local_m
            self.eccentric_m = float(np.linalg.norm(center_m[:2] - self.offset_m[:2]))
            return command_rad
        slip_m = (self.initial_m - local_m) @ r.T
        lost_m = max(slip_m[2], .55 * np.linalg.norm(slip_m[:2]))
        eccentric = np.clip((self.eccentric_m - .006) / .018, 0., 1.)
        slip = np.clip((lost_m - .002) / .011, 0., 1.)
        resisted = np.maximum((command_rad - frame.q_rad) * np.sign(self.squeeze_rad), 0.)
        gain = (.12 + .25 * eccentric + .45 * slip) / (1. + resisted / .25)
        extra_rad = np.clip(gain * self.squeeze_rad, -.14, .14)
        self.bias_rad += np.clip(extra_rad - self.bias_rad, -.008, .008)
        return command_rad + self.bias_rad


def _upright_reserve_m(span_m: np.ndarray) -> float:
    return float(np.clip(.5 * span_m[2] - max(span_m[:2]), 0., .035))


def _plan(body: EmbodimentPublicSpec, frame: CloudFrame, speed: np.ndarray, retry: int = 0
          ) -> tuple[np.ndarray, list[str], _Retention | None]:
    points_m = np.asarray(frame.targets_m[0], dtype=float)
    bounds_m = np.quantile(points_m, [.002, .998], axis=0)
    box = _box(frame.environment_m, bounds_m)
    hand = _Hand(body, frame.q_rad)
    lift_m = box.rim_m - box.floor_m + .061 + min(.038, .30 * np.ptp(bounds_m[:, :2], axis=0).max())
    if retry:
        lift_m += .025
    short_m = box.rim_m - box.floor_m + (.074 if retry else .044)
    reserve_m = _upright_reserve_m(np.ptp(bounds_m, axis=0))
    choices = _proposals(hand, box, points_m, retry=bool(retry))
    if retry:
        center_m = np.median(points_m[:, :2], axis=0)
        offset_m = .012 if retry % 2 else -.012
        choices.sort(key=lambda p: p.score + 3. * abs((p.center_m[:2] - center_m) @ p.frame[:2, 1] - offset_m))
    for attempt in range(5):
        if attempt == 4:
            hand = _Hand(body, frame.q_rad)
            choices = _proposals(hand, box, points_m, focus=False, retry=True, compact=True)
        if attempt == 3:
            if choices and not choices[0].align_thumb:
                continue
            hand = _Hand(body, frame.q_rad)
            choices = _proposals(hand, box, points_m, focus=False, retry=bool(retry))
        height_m = lift_m if attempt == 0 else short_m
        pool = choices[:48]
        if attempt == 2:
            alternatives = choices[48:]
            pool = alternatives[::max(1, (len(alternatives) + 35) // 36)]
        best = None
        for index, option in enumerate(pool):
            if best is not None and (index >= 15 or best[0] <= option.score):
                break
            try:
                path, phases, penalty = _route(hand, box, option, height_m, speed)
                insertion = phases.index("insert")
                swing = abs(path[insertion, hand.output.index(hand.n - 1)] - hand.home[hand.n - 1])
                cost = option.score + .040 * max(0., swing - 1.70) + penalty
                if option.thin or retry:
                    cost += .35 * max(0., swing - 2.5)
                if best is None or cost < best[0]:
                    best = (cost, path, phases, option)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if best is not None:
            _, path, phases, option = best
            if reserve_m > 0.:
                for extension_m in (reserve_m, .5 * reserve_m):
                    try:
                        path, phases, _ = _route(hand, box, option, height_m + extension_m, speed)
                        break
                    except (ValueError, np.linalg.LinAlgError):
                        continue
            return path, phases, _Retention(hand, option) if option.shallow else None
    raise ValueError("no reachable opposed grasp within the extraction time")


class _InsertionGuard:
    def __init__(self, body: EmbodimentPublicSpec, path: np.ndarray, phases: list[str], thin: bool) -> None:
        self.chain = arm_hand_chain_from_embodiment(body)
        self.order = [body.joint_names.index(name) for name in self.chain.arm_joint_names]
        self.path = path
        self.n = body.arm_dof
        self.lower, self.upper = np.asarray(body.joint_limits_rad)[self.n:].T
        self.thumb = np.array([name[-4:].startswith("THJ") for name in body.joint_names[self.n:]])
        self.thin_thumb = thin & self.thumb
        self.margin = self.thumb * np.minimum(.040, .12 * (self.upper - self.lower))
        self.start = phases.index("insert")
        self.seat = phases.index("close") - 1
        self.lift = phases.index("lift")
        self.hold = phases.index("hold")
        self.anchor = self.seat
        self.last_height_m = -np.inf
        self.stopped = False
        self.recovery_tick: int | None = None
        self.retry_allowed = True
        self.settled = 0
        self.azimuth = np.zeros(path.shape[1])
        entry_rad = path[self.start, self.order]
        _, rotation = forward_kinematics(self.chain, entry_rad)
        for axis, column in enumerate(self.order[:3]):
            moved = entry_rad.copy()
            moved[axis] += .001
            relative = forward_kinematics(self.chain, moved)[1] @ rotation.T
            self.azimuth[column] = (relative[1, 0] - relative[0, 1]) / .002
        self.swing_rad = path @ self.azimuth
        self.last_rad: float | None = None
        self.velocity_rad_s = 0.
        self.brake_rad = 0.

    def brake(self, tick: int, measured: np.ndarray, desired: np.ndarray) -> None:
        angle_rad = float(measured @ self.azimuth)
        if self.last_rad is not None:
            rate_rad_s = (angle_rad - self.last_rad) * 120.
            self.velocity_rad_s += .16 * (rate_rad_s - self.velocity_rad_s)
        self.last_rad = angle_rad
        if tick < self.start - 45 or tick >= self.seat or self.stopped:
            return
        horizon = min(23, self.seat - tick)
        reference_rad_s = 120. * (self.swing_rad[tick + horizon] - self.swing_rad[tick]) / horizon
        excess_rad_s = self.velocity_rad_s - reference_rad_s
        trim_rad = 0.
        if excess_rad_s * self.velocity_rad_s > 0.:
            trim_rad = np.clip(.15 * excess_rad_s, -.135, .135)
        self.brake_rad += np.clip(trim_rad - self.brake_rad, -.009, .009)
        norm = max(1., self.azimuth @ self.azimuth)
        desired -= self.azimuth * (self.brake_rad * min(1., horizon / 18.) / norm)

    def adjust(self, tick: int, measured: np.ndarray, previous: np.ndarray, desired: np.ndarray) -> np.ndarray:
        if tick < self.seat:
            self.brake(tick, measured, desired)
        if tick < self.start:
            return desired
        desired[self.n:] = np.clip(desired[self.n:], self.lower + self.margin, self.upper - self.margin)
        if tick >= self.hold:
            return desired
        if tick < self.lift:
            actual = measured[self.n:]
            lag = abs(previous[self.n:] - actual)
            reserve = np.minimum(self.upper - actual, actual - self.lower)
            blocked = ((lag > .11) & (reserve < .045)) | (lag > .28)
            blocked |= self.thin_thumb & ((lag > .18) | ((reserve < .04) & (lag > .05)))
            if tick <= self.seat:
                blocked |= lag > .135
            if np.any(blocked & (reserve < .045)):
                self.retry_allowed = False
            actual_m = forward_kinematics(self.chain, measured[self.order])[0]
            target_m = forward_kinematics(self.chain, previous[self.order])[0]
            rise_m = actual_m[2] - target_m[2]
            descending = tick <= self.seat
            catching_up = descending and lag.max() < .020 and self.last_height_m - actual_m[2] > .002
            self.last_height_m = actual_m[2]
            hazard = bool(np.any(blocked) or (not catching_up and rise_m > (.060 if descending else .038)))
            if not self.stopped or self.recovery_tick is not None:
                if hazard:
                    self.recovery_tick = None
                    self.anchor = max(self.start, min(tick, self.seat) - 7)
                    while self.anchor > self.start:
                        palm_m = forward_kinematics(self.chain, self.path[self.anchor, self.order])[0]
                        if palm_m[2] >= actual_m[2] + .003:
                            break
                        self.anchor -= 1
                    self.stopped = True
            elif self.retry_allowed and tick <= self.seat:
                settled = not hazard and lag.max() < .065 and np.linalg.norm(actual_m - target_m) < .012
                self.settled = self.settled + 1 if settled else 0
                if self.settled >= 5 and self.lift - tick >= self.seat - self.anchor + 24:
                    self.recovery_tick = tick
                    self.retry_allowed = False
            if np.any(blocked):
                reserve_rad = np.maximum(self.margin, .035)
                relax = np.clip(actual, self.lower + reserve_rad, self.upper - reserve_rad)
                desired[self.n:] = np.where(blocked, relax, desired[self.n:])
        if self.recovery_tick is not None:
            cursor = self.anchor + tick - self.recovery_tick
            if cursor <= self.seat:
                return self.path[cursor].copy()
            if tick < self.lift:
                start = self.recovery_tick + self.seat - self.anchor
                phase = (tick - start) / (self.lift - start)
                index = self.seat + round(phase * (self.lift - self.seat))
                return self.path[index].copy()
            self.stopped = False
            self.recovery_tick = None
        if self.stopped:
            if tick <= self.seat:
                desired[:self.n] = self.path[self.anchor, :self.n]
            else:
                weight = min(1., (self.hold - tick) / (self.hold - self.lift))
                desired[:self.n] = self.path[tick, :self.n] + weight * (
                    self.path[self.anchor, :self.n] - self.path[self.seat, :self.n]
                )
        return desired


class Candidate(_BoxController):
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 22:
            raise ValueError("expected a single Shadow hand")
        super().__init__(bodies[0], 3.14, 5.)
        self.feedback = HandFeedback("T7_in_box", bodies)
        self.limits = np.asarray(self.body.joint_limits_rad).T
        self.speed = self.step_rad * 120.

    def _command(self, frame: CloudFrame) -> np.ndarray:
        assert self.previous is not None
        if frame.tick == 0:
            self.path, self.phases, self.retention = _plan(self.body, frame, self.speed, self.retry)
            self.guard = _InsertionGuard(self.body, self.path, self.phases,
                                         self.retention is not None and self.retention.thin)
        if (frame.tick == self.guard.lift and self.retention is not None and self.retention.weak
                and not self.guard.stopped):
            hold = _ease_lift(self.path, self.guard.lift, self.guard.hold)
            self.phases[self.guard.hold:hold] = ["lift"] * (hold - self.guard.hold)
            self.guard.hold = hold
        nominal = self.path[frame.tick]
        desired = self.feedback.adjust(frame, nominal, self.phases[frame.tick])
        if self.retention is not None:
            desired = self.retention.adjust(frame, desired, self.phases[frame.tick])
        if self.retention is not None and not self.guard.stopped:
            align = self.retry or self.retention.align_thumb
            if align and self.phases[frame.tick] == "close":
                desired = self.retention.seat(frame, self.previous, desired)
            if frame.tick >= self.guard.lift - 1 and (align or self.retention.eccentric_m > .012):
                desired = self.retention.support(frame, self.previous, desired, frame.tick >= self.guard.lift)
                desired = np.clip(desired, *self.retention.bounds)
        desired = self.guard.adjust(frame.tick, frame.q_rad, self.previous, desired)
        if self.retention is not None and self.retention.thin:
            desired = np.clip(desired, *self.retention.bounds)
        return desired

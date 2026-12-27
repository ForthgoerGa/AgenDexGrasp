"""Wuji side grasp and shelf withdrawal from unlabelled world-frame point clouds."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics,
    is_thumb_link, kinematic_tree_from_embodiment, trajectory_link_frames,
)

from ._motion import _finger_paths
from .cloud_policy import CloudFrame
from .opc_t7_in_cabinet_shadow import (
    Candidate as _Pinch,
    _LateralWrap,
    _Model,
    _advance,
    _bounded_step,
    _clear_entry,
    _exit_extension,
    _has_wrist_geometry,
    _opposed_pressure,
    _plan,
    _prefer_pinch,
    _rates,
    _scene,
    _seat_pressure,
    _slip_response,
    _timeline,
)


_CALIBRATED_FINISH = 448


def _bounds(xyz_m: np.ndarray) -> np.ndarray:
    return np.quantile(xyz_m, (.005, .995), axis=0)


def _planes(xyz_m: np.ndarray, axis: int) -> np.ndarray:
    coord = xyz_m[:, axis]
    levels, counts = np.unique(np.rint(coord / .002), return_counts=True)
    peaks = np.flatnonzero(counts >= max(8, min(.18 * counts.max(), .07 * len(coord))))
    planes = []
    for index in peaks[np.argsort(-counts[peaks])[:16]]:
        value = .002 * levels[index]
        if any(abs(p - value) < .005 for p in planes):
            continue
        points = xyz_m[np.abs(coord - value) <= .003]
        span = np.diff(np.quantile(points, (.08, .92), axis=0), axis=0)[0]
        middle = np.quantile(points, (.08, .92), axis=0).mean(axis=0)
        center = (np.abs(points - middle) < np.maximum(.004, .31 * span)).all(axis=1)
        if np.min(np.delete(span, axis)) > .075 and center.mean() > .095:
            planes.append(float(np.median(points[:, axis])))
    return np.sort(planes)


@dataclass(frozen=True)
class _Shelf:
    axes: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray
    target_m: np.ndarray
    clutter_m: np.ndarray

    @classmethod
    def detect(cls, frame: CloudFrame) -> "_Shelf | None":
        xyz = frame.environment_m
        low, high = _bounds(frame.targets_m[0])
        faces = [_planes(xyz, i) for i in range(3)]
        below = faces[2][faces[2] <= low[2] + .006]
        above = faces[2][faces[2] >= high[2] + .004]
        if not len(below) or not len(above):
            return None
        floor, roof = below[-1], above[0]
        roof_points = xyz[np.abs(xyz[:, 2] - roof) < .003]
        for depth, side in ((0, 1), (1, 0)):
            left = faces[side][faces[side] < low[side]]
            right = faces[side][faces[side] > high[side]]
            back = faces[depth][(faces[depth] < low[depth]) | (faces[depth] > high[depth])]
            if not (len(left) and len(right) and len(back)):
                continue
            if back[0] < low[depth] and back[-1] > high[depth]:
                middle = xyz[(xyz[:, 2] > floor + .2 * (roof - floor))
                             & (xyz[:, 2] < roof - .2 * (roof - floor))
                             & (xyz[:, side] > .8 * left[-1] + .2 * right[0])
                             & (xyz[:, side] < .2 * left[-1] + .8 * right[0])]
                back = np.array([v for v in back if np.count_nonzero(
                    np.abs(middle[:, depth] - v) < .003) >= 8])
                if not len(back) or (back[0] < low[depth] and back[-1] > high[depth]):
                    continue
            sign = 1 if back[0] > high[depth] else -1
            inward = sign * np.eye(3)[depth]
            vertical = np.array([0., 0., 1.])
            axes = np.column_stack((inward, np.cross(vertical, inward), vertical))
            walls = np.sort(np.array([left[-1], right[0]]) * axes[side, 1])
            front = np.quantile(sign * roof_points[:, depth], .005)
            lower = np.array([front, walls[0], floor])
            upper = np.array([min(sign * back), walls[1], roof])
            target = _bounds(frame.targets_m[0] @ axes)
            if front >= target[0, 0] or np.min(upper - lower) < .085:
                continue
            env = xyz @ axes
            interior = env[((env > lower + .006) & (env < upper - .006)).all(axis=1)]
            clutter = (np.unique(np.floor(interior / .012), axis=0) + .5) * .012
            return cls(axes, lower, upper, target, clutter)
        return None

    def lift_m(self, calibrated: bool, low_wrap: bool) -> float:
        cap_m = .007 if low_wrap else (.032 if calibrated else .012)
        return float(np.clip(self.high_m[2] - self.target_m[1, 2] - .018, 0., cap_m))

    def gap_m(self, points_m: np.ndarray, radii_m: np.ndarray) -> float:
        low, high = self.low_m, self.high_m
        result = np.inf
        for axis, direction in ((0, 1), (1, 1), (1, -1), (2, 1), (2, -1)):
            minimum, maximum = low.copy() - .012, high.copy() + .012
            if direction > 0:
                minimum[axis] = high[axis]
            else:
                maximum[axis] = low[axis]
            delta = points_m - np.clip(points_m, minimum, maximum)
            gap = np.sqrt(np.einsum("...i,...i->...", delta, delta)) - radii_m
            result = min(result, float(gap.min()))
        if not len(self.clutter_m):
            return result
        radii_m = np.broadcast_to(radii_m, points_m.shape[:-1])
        nearby = ((points_m > low - .08) & (points_m < high + .08)).all(axis=-1)
        if not nearby.any():
            return result
        points_m, radii_m = points_m[nearby], radii_m[nearby]
        lower = (points_m - radii_m[:, None]).min(axis=0) - .025
        upper = (points_m + radii_m[:, None]).max(axis=0) + .025
        nearby_cells = self.clutter_m[((self.clutter_m > lower) & (self.clutter_m < upper)).all(axis=1)]
        for cell in np.array_split(nearby_cells, max(1, len(nearby_cells) // 96)):
            if len(cell):
                delta = points_m[..., None, :] - cell
                nearest = np.sqrt(np.einsum("...i,...i->...", delta, delta).min(axis=-1))
                result = min(result, float(np.min(nearest - radii_m - .007)))
        return result


def _pinch_section(shelf: _Shelf, cloud_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, high = shelf.target_m
    front = cloud_m[cloud_m[:, 0] < min(low[0] + .055, .25 * low[0] + .75 * high[0])]
    if len(front) < 32:
        return np.eye(3), shelf.target_m
    angles = np.linspace(-.80, .80, 41)
    transverse = np.stack((-np.sin(angles), np.cos(angles)), axis=1)
    widths = np.ptp(np.quantile(front[:, :2] @ transverse.T, (.01, .99), axis=0), axis=0)
    yaw = angles[np.argmin(widths + .012 * angles ** 2)]
    basis = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    bounds = _bounds(front @ basis)
    bounds[:, 2] = shelf.target_m[:, 2]
    return basis, bounds


def _wrap_goals(cloud: np.ndarray, floor_m: float, radii_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, high = _bounds(cloud)
    center = (low + high) / 2
    center[2] = np.clip(center[2], floor_m + .015, floor_m + .026)
    goals = np.tile(center, (5, 1))
    goals[:, 1] += [0., .033, .011, -.011, -.033]
    for i, goal in enumerate(goals):
        band = cloud[np.abs(cloud[:, 1] - goal[1]) < .011]
        if len(band) < 12:
            band = cloud
        edge = np.quantile(band[:, 0], .02 if i == 0 else .98)
        goal[0] = edge + (-1 if i == 0 else 1) * (radii_m[i] - .008)
    open_goals = goals.copy()
    open_goals[0, 0] = low[0] - .023
    open_goals[1:, 0] = high[0] + .023
    open_goals[:, 2] += .010
    return goals, open_goals


def _normalize(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


@dataclass(frozen=True)
class _Grip:
    cost: float
    palm_m: np.ndarray
    rotation: np.ndarray
    open_rad: np.ndarray
    close_rad: np.ndarray
    overhead: bool
    reach_m: float


class _Digits:

    def __init__(self, body: EmbodimentPublicSpec, initial: np.ndarray):
        tree = kinematic_tree_from_embodiment(body)
        paths = np.asarray(_finger_paths(body))
        n = body.arm_dof
        limits = np.asarray(body.joint_limits_rad[n:])
        reserve = .12 if body.link_collision_spheres else .042
        margin = np.minimum(reserve, .20 * np.ptp(limits, axis=1))
        limits = limits + np.column_stack((margin, -margin))
        thumb = next((i for i, name in enumerate(body.fingertip_links) if is_thumb_link(name)), 0)
        if body.link_collision_spheres:
            for index, path in enumerate(paths):
                if index != thumb:
                    limits[path[1]] = np.clip(limits[path[1]], -.095, .095)
        neutral = np.clip(np.zeros(20), *limits.T)
        seq = np.arange(1, 769)[:, None] * np.sqrt([2., 3., 5., 7.]) % 1.
        angles = np.tile(neutral, (len(seq) + 1, 1))
        for path in paths:
            low, high = limits[path].T
            angles[1:, path] = low + seq * (high - low)
        batch = np.column_stack((np.tile(initial[:n], (len(angles), 1)), angles))
        frames = trajectory_link_frames(body, tree, batch)
        palm = frames[body.palm_link][0]

        def local(link: str, offset: np.ndarray | float = 0.) -> np.ndarray:
            pose = frames[link]
            origin = pose[:, :3, 3]
            if isinstance(offset, np.ndarray):
                origin = origin + pose[:, :3, :3] @ offset
            return (origin - palm[:3, 3]) @ palm[:3, :3]

        edges = {j.name: j.child for j in body.kinematic_joints}
        fingertips = []
        radii = []
        segments = []
        self.pad_offsets: list[tuple[str, np.ndarray, float]] = []
        self.shaft_links: set[str] = set()
        for path, tip in zip(paths, body.fingertip_links, strict=True):
            links = [edges[body.joint_names[n + index]] for index in path]
            joints = np.stack([local(link) for link in links], axis=1)
            distal = links[-1]
            self.shaft_links.update(links[1:-1])
            samples = [(local(link, np.array(offset)), r) for link, offset, r in body.link_collision_spheres
                       if link in (tip, distal)]
            if samples:
                pad, radius = max(samples, key=lambda pair: np.linalg.norm(pair[0][0] - joints[0, -1]))
            else:
                pad, radius = local(tip), .009
                offset = np.zeros(3)
                if np.linalg.norm(pad[0] - joints[0, -1]) < .005:
                    extension = .016 * _normalize(joints[0, -1] - joints[0, -2])
                    offset = frames[distal][0, :3, :3].T @ palm[:3, :3] @ extension
                    pad = local(distal, offset)
                    tip = distal
                self.pad_offsets.append((tip, offset, radius))
            fingertips.append(pad)
            radii.append(np.clip(radius, .006, .013))
            segments.append(joints[:, 1:])
        tips = np.array(fingertips)
        roots = np.array(segments)[:, 0, 0]
        thumb = next((i for i, name in enumerate(body.fingertip_links) if is_thumb_link(name)),
                     int(np.argmax(np.linalg.norm(roots - roots.mean(axis=0), axis=1))))
        order = [thumb] + sorted((i for i in range(5) if i != thumb),
                                 key=lambda i: np.linalg.norm(roots[i] - roots[thumb]))
        self.path = paths[order]
        self.tips = tips[order]
        self.radii = np.array(radii)[order]
        self.joints = np.array(segments)[order]
        self.angles = angles
        forward = _normalize((self.tips[1:, 0] - self.joints[1:, 0, 0]).mean(axis=0))
        curl = (self.tips[1:, 1:].mean(axis=1) - self.tips[1:, 0]).mean(axis=0)
        across = _normalize(np.cross(forward, curl))
        self.basis = np.column_stack((forward, np.cross(across, forward), across))

    def grasps(self, shelf: _Shelf, raised: bool = False) -> list[_Grip]:
        low, high = shelf.target_m
        center = (low + high) / 2
        center[2] = np.clip(center[2], shelf.low_m[2] + .034, shelf.low_m[2] + .042)
        center[0] = min(center[0], low[0] + .032)
        thin = high[2] - shelf.low_m[2] < .033
        wide = high[1] - low[1] > .075
        if wide:
            center[2] = max(center[2], shelf.low_m[2] + .043)
        span_m = (high[1] - low[1]) / 2
        reach = np.linalg.norm(np.mean(self.tips[1:4, 0], axis=0))
        candidates = []
        for sign in (1., -1.):
            direction = np.array([sign, -sign, -sign, -sign, -sign])
            offsets = np.zeros((5, 3))
            offsets[:, 0] = [.001, .007, .008, .006, .003]
            offsets[:, 1] = direction * (span_m + self.radii - .006)
            offsets[:, 2] = [0., -.009, .01, .029, .048]
            if thin:
                pad_height = shelf.low_m[2] + .015
                offsets[:, 2] = pad_height - center[2] + np.array([0., 0., .019, .039, .061])
            tilts = (.06, .22, .44, .65) if wide else (-.09, .06, .22, .34, .44, .65)
            yaws = (.03, .16, .28, .40, .52, .64, .85) if thin else (.16, .40, .64, .85)
            fractions = (.10, .15, .24, .33) if wide else (.15, .20, .24, .29, .33, .40)
            if raised:
                tilts = (.06, .22, .36, .50)
                yaws = (.10, .28, .46, .64, .82)
                fractions = (.15, .24, .33, .40)
            for tilt in tilts:
                for yaw in yaws:
                    forward = np.array([np.cos(yaw), -sign * np.sin(yaw), 0.])
                    forward = np.cos(tilt) * forward - [0., 0., np.sin(tilt)]
                    flex = np.array([np.sin(yaw), sign * np.cos(yaw), 0.])
                    rotation = np.column_stack((forward, flex, np.cross(forward, flex))) @ self.basis.T
                    tips = self.tips @ rotation.T
                    knuckles = self.joints @ rotation.T
                    anchor = knuckles[1:3, 0, 0].mean(axis=0)
                    for fraction in fractions:
                        palm = center - anchor - fraction * reach * forward - (span_m + .014) * flex
                        palm[2] = max(palm[2], shelf.low_m[2] + .046,
                                      shelf.low_m[2] + .015 - np.min(knuckles[:, 0, 0, 2]))
                        if raised:
                            for dz in (.010, .018):
                                candidates.append(self._fit(shelf, center + offsets, direction, rotation,
                                                            palm + [0., 0., dz], tips, knuckles))
                            continue
                        grip = self._fit(shelf, center + offsets, direction, rotation, palm, tips, knuckles)
                        candidates.append(grip)
                        if thin and yaw < .53:
                            lower = palm.copy()
                            lower[2] = max(lower[2] - .015, shelf.low_m[2] + .047)
                            candidates.append(self._fit(shelf, center + offsets, direction, rotation, lower,
                                                        tips, knuckles))
        if not raised and wide and high[0] - low[0] < high[1] - low[1]:
            center[0] = .5 * (low[0] + high[0])
            direction = np.array([-1., 1., 1., 1., 1.])
            center[2] = max((low[2] + high[2]) / 2, shelf.low_m[2] + .019)
            offsets = np.zeros((5, 3))
            offsets[:, 0] = direction * ((high[0] - low[0]) / 2 + self.radii - .005)
            offsets[:, 1] = [0., -.029, -.01, .01, .029]
            for tilt in (-.65, -.43, -.22, 0., .15, .36, .56, .78):
                forward = np.array([np.cos(tilt), 0., -np.sin(tilt)])
                flex = np.array([-np.sin(tilt), 0., -np.cos(tilt)])
                rotation = np.column_stack((forward, flex, np.cross(forward, flex))) @ self.basis.T
                tips = self.tips @ rotation.T
                knuckles = self.joints @ rotation.T
                goals = center + offsets
                goals[1:, 1] = np.sort(goals[1:, 1])[np.argsort(np.argsort(knuckles[1:, 0, 0, 1]))]
                for dx in (.016, .035, .052):
                    for dz in (.043, .06, .08):
                        palm = center - knuckles[1:, 0, 0].mean(axis=0) + [-dx, 0., dz]
                        candidates.append(self._fit(shelf, goals, direction, rotation, palm, tips, knuckles, 0))
        return sorted(candidates, key=lambda grip: grip.cost)

    def _fit(self, shelf: _Shelf, goals: np.ndarray, direction: np.ndarray, rotation: np.ndarray,
             palm: np.ndarray, tips: np.ndarray, knuckles: np.ndarray, axis: int = 1) -> _Grip:
        low, high = shelf.target_m
        row = np.arange(5)
        weights = np.array([1.6, 1., 1., .35, .2])
        edges = np.where(direction > 0, high[axis], low[axis])[:, None]
        pads = tips + palm
        joints = knuckles + palm
        floor = shelf.low_m[2]
        floor_gap = np.minimum(pads[:, :, 2] - self.radii[:, None], joints[..., 2].min(axis=2) - .011) - floor
        delta = joints - np.clip(joints, low, high)
        gap = np.sqrt(np.einsum("...i,...i->...", delta, delta)).min(axis=2)
        penalty = 8. * np.maximum(.004 - floor_gap, 0.) + 4. * np.maximum(.011 - gap, 0.)
        error = .8 * (pads - goals[:, None])
        error[..., axis] *= 2.
        if high[2] - floor < .033 and axis == 1:
            error[:2, :, 2] *= 2.5
        cost = np.linalg.norm(error, axis=2) + penalty
        closed = cost.argmin(axis=1)
        angle_samples = self.angles[:, self.path].transpose(1, 0, 2)
        goal_rad = angle_samples[row, closed]
        opening = goals.copy()
        opening[:, axis] += direction * .021
        opening[:, 0 if axis else 2] += .009
        travel = np.max(np.abs(angle_samples - goal_rad[:, None]), axis=2)
        gap_side = direction[:, None] * (pads[..., axis] - edges) - self.radii[:, None]
        joint_side = (direction[:, None, None] * (joints[..., axis] - edges[..., None])).min(axis=2)
        if axis == 0:
            joint_side = np.maximum(direction[:, None, None] * (joints[..., 0] - edges[..., None]),
                                    joints[..., 2] - high[2]).min(axis=2)
        opening_cost = (np.linalg.norm(pads - opening[:, None], axis=2) + penalty + .016 * travel
                        + 3. * np.maximum(.007 - gap_side, 0.) + 2. * np.maximum(.014 - joint_side, 0.))
        opened = opening_cost.argmin(axis=1)
        open_rad, close_rad = np.empty(20), np.empty(20)
        open_rad[self.path] = angle_samples[row, opened]
        close_rad[self.path] = goal_rad
        score = np.dot(weights, cost[row, closed] + .5 * opening_cost[row, opened])
        for grasp_error in (cost[0, closed[0]], np.min(cost[row, closed][1:])):
            score += 19. * max(0., grasp_error - .016)
        for indices in (opened, closed):
            tips = pads[row, indices]
            separation = np.linalg.norm(np.diff(tips[1:], axis=0), axis=1)
            score += 2. * np.maximum(self.radii[1:-1] + self.radii[2:] - separation, 0.).sum()
            segments = joints[row, indices][1:, 1:]
            distance = np.linalg.norm(np.diff(segments, axis=0), axis=2)
            score += 8. * np.maximum(.019 - distance, 0.).sum()
            points = np.vstack((joints[row, indices].reshape(-1, 3), tips, palm))
            radii = np.r_[np.full(15, .011), self.radii, .038]
            score += 6. * max(0., .003 - shelf.gap_m(points, radii))
        settled = pads[row, closed]
        reach = 0.
        if axis == 1:
            reach = float(np.clip(low[0] + .003 - settled[0, 0], 0., .016))
        settled[:, 0] += reach
        gap = np.linalg.norm(settled - np.clip(settled, low, high), axis=1) - self.radii
        score += 18. * max(0., gap[0], float(gap[1:].min()))
        if high[2] - floor < .033:
            score += 32. * max(0., float(settled[:2, 2].max()) - floor - .019)
            score += 30. * max(0., floor + .017 - float(settled[:, 2].min()))
        return _Grip(float(score), palm, rotation, open_rad, close_rad, axis == 0, reach)


def _shell_sum(offsets: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.stack([np.sort(points[keep], axis=0).sum(axis=0, dtype=np.float64)
                     for points, keep in zip(offsets, mask, strict=True)])


def _opposition_cost(pads_m: np.ndarray, radii_m: np.ndarray, surface_m: np.ndarray, thumb: int) -> float:
    offsets = surface_m[None] - pads_m[:, None]
    distances = np.sqrt(np.einsum("fpi,fpi->fp", offsets, offsets))
    minimum = distances.min(axis=1)
    shell = distances < minimum[:, None] + .002
    inward = _shell_sum(offsets, shell)
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-8)
    gap = minimum - radii_m
    span = pads_m - pads_m[thumb]
    span /= np.maximum(np.linalg.norm(span, axis=1, keepdims=True), 1e-8)
    oblique = np.maximum(.55 - span @ inward[thumb], 0.)
    oblique += np.maximum(.55 + np.einsum("ij,ij->i", span, inward), 0.)
    residual = np.maximum(gap + .005, 0.)
    cost = np.maximum(residual[thumb], residual) + .009 * oblique
    cost[thumb] = np.inf
    return float(cost.min())


def _segments(steps: np.ndarray, speed_rad_s: np.ndarray, finish: int) -> np.ndarray | None:
    durations = np.max(np.abs(np.diff(steps, axis=0)) * 120. / speed_rad_s, axis=1)
    ticks = np.maximum(1, np.ceil(durations * 1.2)).astype(int)
    if finish > 352:
        approach = np.max(np.abs(np.diff(steps[:3, :-20], axis=0)), axis=1)
        ticks[:2] = np.maximum(ticks[:2], np.ceil(approach * 120. / 1.69).astype(int))
    ticks[0] = max(ticks[0], 27)
    ticks[6] = max(ticks[6], 13)
    budget = finish - 18
    if finish > 352:
        preferred = np.maximum(ticks[6:], [26, 22, 22, 22, 20])
        extra = preferred - ticks[6:]
        available = max(0, budget - ticks.sum())
        ticks[6:] += np.floor(extra * min(1., available / max(1, extra.sum()))).astype(int)
    if ticks.sum() > budget:
        return None
    weights = [.04, .12, .05, .04, .12, .14, .09, .10, .10, .10, .10]
    ticks += np.floor((budget - ticks.sum()) * np.array(weights)).astype(int)
    return ticks


def _schedule(steps: np.ndarray, speed_rad_s: np.ndarray,
              finish: int = 352) -> tuple[np.ndarray, int, int] | None:
    ticks = _segments(steps, speed_rad_s, finish)
    if ticks is None:
        return None
    result = [steps[0]]
    i = 0
    while i < len(ticks):
        spans = ticks[7:10] if finish > 352 and i == 7 else ticks[i:i + 1]
        duration = spans.sum()
        t = np.arange(1, duration + 1) / duration
        u = np.where(t <= 1/6, 3.6 * t ** 2, np.where(t > 5/6, 1. - 3.6 * (1. - t) ** 2, 1.2 * t - .1))
        knots = np.r_[0, spans.cumsum()]
        progress = u * duration
        index = np.searchsorted(knots[1:], progress, side="left")
        fraction = (progress - knots[index]) / spans[index]
        start = steps[i + index]
        result.extend(start + fraction[:, None] * (steps[i + index + 1] - start))
        i += len(spans)
    closed = int(ticks[:6].sum())
    result[closed:closed] = [steps[6]] * 18
    path = np.vstack((result, np.tile(steps[-1], (481 - len(result), 1))))
    return path, int(ticks[:5].sum()), closed


def _overhead_pinch(target_m: np.ndarray) -> bool:
    depth_m, width_m, height_m = np.ptp(target_m, axis=0)
    long_body = depth_m > 1.55 * width_m
    upright = height_m > 1.35 * max(depth_m, width_m)
    if width_m < .070 and (long_body or upright):
        return True
    return _prefer_pinch(target_m, .012)


def _wuji_finger_reserve(m: _Model) -> np.ndarray:
    span = np.ptp(m.hl, axis=1)
    margin = np.minimum(.045, .085 * span)
    for index, link in enumerate(m.body.fingertip_links):
        path = m.paths[link]
        if len(path) >= 2 and index != m.opposing:
            lateral = path[1]
            margin[lateral] = min(.135, .18 * span[lateral])
    return m.hl + np.column_stack((margin, -margin))


def _rotate_xy(axes: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    out = axes.copy()
    out[:2] = axes[:2] @ rot.T
    return out


def _pinch_profile(model: _Model) -> tuple[float, float]:
    depth_m, width_m, height_m = model.high - model.low
    if height_m > max(depth_m, width_m):
        return .008, 0. if model.clutter else -.21
    if height_m < .030:
        if depth_m > width_m:
            return .008, -.20
        footprint_m = np.ptp(model.points @ model.axes[:2].T, axis=0)
        if footprint_m.min() > .78 * footprint_m.max():
            return .012, -.38
        return .012, 0.
    if model.clutter and width_m > depth_m:
        return .008, .38 if height_m < .050 else -.21
    if depth_m > width_m:
        return .008, .20 if height_m < .040 else 0.
    return .012, 0.


def _use_wuji_pinch(frame: CloudFrame) -> bool:
    target_m = np.asarray(frame.targets_m[0], dtype=float)
    if _overhead_pinch(target_m):
        return True
    depth_m, width_m, height_m = np.ptp(target_m, axis=0)
    if height_m < .058 or height_m > .072 or max(depth_m, width_m) > .056:
        return True
    ordered = target_m[np.lexsort(target_m.T)]
    box, _, clutter, _ = _scene(frame.environment_m, ordered)
    if clutter:
        return True
    return float(box[1][2] - ordered[:, 2].max() - .018) < .025


class _WujiPinch(_Pinch):
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...], *, pad_m: float = .012, retry: int = 0) -> None:
        self.body, = bodies
        self.pad_m = pad_m
        self.retry = min(retry, 2)
        self.limits = np.asarray(self.body.joint_limits_rad, dtype=float)
        self.rate = _rates(self.body)
        self.preload = 0.
        self.phase = 0.
        self.anchor_m: np.ndarray | None = None
        self.arm_stalled = np.zeros(self.body.arm_dof, dtype=int)
        self.last_arm_rad: np.ndarray | None = None
        self.unload_rad: np.ndarray | None = None

    def _build_plan(self, frame: CloudFrame) -> np.ndarray:
        base_model = _Model(self.body, frame)
        self.pad_m, yaw_rad = _pinch_profile(base_model)
        if not self.retry and yaw_rad:
            base_model.axes = _rotate_xy(base_model.axes, yaw_rad)
        base_model.pad_m = self.pad_m
        base_model.hl = _wuji_finger_reserve(base_model)
        if self.retry:
            offsets = (.38, -.38) if self.retry == 1 else (-.38, .38)
            for yaw_rad in offsets:
                trial = _Model(self.body, frame)
                trial.pad_m = self.pad_m
                trial.hl = _wuji_finger_reserve(trial)
                trial.axes = _rotate_xy(trial.axes, yaw_rad)
                if self.retry == 2:
                    trial.high_lane = True
                try:
                    path = _plan(trial)
                    self.model = trial
                    return path
                except ValueError:
                    continue
        self.model = base_model
        return _plan(base_model)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            path = self._build_plan(frame)
            m = self.model
            self.lateral = np.asarray([
                m.n + m.paths[link][1] for i, link in enumerate(m.body.fingertip_links)
                if i != m.opposing and len(m.paths[link]) >= 2
            ], dtype=int)
            self.rows, self.close = _timeline(path, self.rate, seat=m.shallow)
            if self.pad_m > .008 and self.close > 50:
                _clear_entry(m, self.rows[:self.close - 50])
            self.stroke = path[-5] - path[-6]
            if m.shallow:
                self.stroke = path[-6] - path[-7]
                self.seating = int(np.flatnonzero(
                    np.max(abs(self.rows[:, :m.n] - path[-5, :m.n]), axis=1) < .012
                ).min(initial=self.close))
            self.stroke[:m.n] = 0.
            self.pressure = np.clip(1.25 * _opposed_pressure(m, path[-5]), -.115, .115)
            self.command = np.where(np.isfinite(frame.q_rad), frame.q_rad, m.home).copy()
            self.extension = np.zeros(m.n)
            self.checked_exit = False
            self.extension_start = self.close + 25.
            self.reset_center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
            self.seat_ticks = 0
            self.contact = 0.
            self.preload = 0.
            self.anchor_m = None
            self.phase = 0.
            self.last_arm_rad = frame.q_rad[:m.n].copy()
            self.arm_stalled = np.zeros(m.n, dtype=int)
            margin = np.minimum(.024, .05 * np.ptp(self.limits, axis=1))
            self.lower = np.minimum(m.home, self.limits[:, 0] + margin)
            self.upper = np.maximum(m.home, self.limits[:, 1] - margin)
        m = self.model
        tick = frame.tick
        if tick > 355:
            return self.command.copy()
        lag = np.abs(self.command - frame.q_rad)
        arm = frame.q_rad[:m.n]
        arm_lag = float(lag[:m.n].max())
        finger_lag = float(lag[m.n:].max())
        arm_motion = np.abs(arm - self.last_arm_rad) if self.last_arm_rad is not None else np.zeros(m.n)
        self.last_arm_rad = arm.copy()
        stuck_arm = (lag[:m.n] > np.where(self.arm_stalled >= 6, .036, .085)) & (arm_motion < .0015)
        self.arm_stalled = np.where(
            stuck_arm,
            np.minimum(self.arm_stalled + 1, 24),
            np.maximum(self.arm_stalled - 1, 0),
        )
        lateral = frame.q_rad[self.lateral]
        forced = lateral * (lateral - self.command[self.lateral])
        wedged = self.phase < .70 * self.close and (
            np.any((abs(lateral) > .19) & (forced > .009)) or finger_lag > .115
        )
        if self.unload_rad is None and (wedged or arm_lag > .26 or finger_lag > .55):
            self.unload_rad = np.clip(frame.q_rad, self.lower, self.upper)
        if self.unload_rad is not None:
            self.command = _bounded_step(self.command, self.unload_rad, self.rate, self.limits)
            return self.command.copy()
        risk = arm_lag / .175
        if self.phase < self.close - 16:
            risk = max(risk, finger_lag / .30)
        if m.shallow and self.seating - 5 <= self.phase < self.seating + 6:
            risk = max(risk, min(.90, arm_lag / .075))
        loaded = False
        if self.phase >= self.close - 1:
            center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
            loaded = center[2] - self.reset_center[2] > .014
        if self.close <= self.phase < self.close + 1 and self.seat_ticks < 6:
            seating = _seat_pressure(
                self.stroke[m.n:],
                self.command[m.n:] - frame.q_rad[m.n:],
                float(center[2] - self.reset_center[2]),
            )
            self.contact = min(seating, self.contact + .18)
            self.seat_ticks += 1
            if seating > .1:
                risk = max(risk, 1.)
        if tick:
            self.phase = _advance(self.phase, tick, self.close, min(risk, .96), loaded)
        index = min(int(self.phase), len(self.rows) - 2)
        alpha = min(1., max(0., self.phase - index))
        nominal = self.rows[index] + alpha * (self.rows[index + 1] - self.rows[index])
        response = 0.
        if self.phase >= self.close:
            pos, rot = m.arm_fk(frame.q_rad[None, :m.n])[:2]
            if loaded and self.phase > self.close + 25 and not self.checked_exit:
                self.extension = _exit_extension(m, frame.q_rad, self.rows[-1], frame.targets_m[0])
                self.checked_exit = True
                self.extension_start = self.phase
            local = (center - pos[0]) @ rot[0]
            if self.anchor_m is None:
                self.anchor_m = local
            slip = np.linalg.norm(self.anchor_m - local)
            drop_m = float(rot[0, 2] @ (self.anchor_m - local))
            response = _slip_response(drop_m, min(finger_lag, .19), loaded)
            demand = .145 + .17 * np.clip((slip - .0025) / .014, 0., 1.) + .11 * response
            if m.shallow:
                demand += .050 * np.clip((slip - .002) / .008, 0., 1.)
            demand *= np.clip((.60 - finger_lag) / .25, 0., 1.)
            if m.shallow:
                squeeze = self.stroke[m.n:]
                lag_along = np.dot(squeeze, self.command[m.n:] - frame.q_rad[m.n:])
                resistance = lag_along / max(.001, squeeze @ squeeze)
                demand *= np.clip((.58 - resistance) / .30, 0., 1.)
            self.preload += float(np.clip(demand - self.preload, -.004, .010 + .016 * response))
        nominal += self.preload * self.stroke
        if self.phase >= self.close:
            fingers = frame.q_rad[m.n:]
            self.contact = max(0., self.contact - .015)
            steady = .36 if self.phase >= self.close + 2 else 0.
            pressure = self.pressure * max(steady, response, self.contact)
            resistance = (nominal[m.n:] - fingers) * np.sign(pressure)
            nominal[m.n:] += pressure * np.clip((.22 - resistance) / .11, 0., 1.)
        nominal[:m.n] += self.extension * np.clip((self.phase - self.extension_start) / 65., 0., 1.)
        lead = .255 if self.phase >= self.close else .135
        fingers = frame.q_rad[m.n:]
        nominal[m.n:] = np.clip(nominal[m.n:], fingers - lead, fingers + lead)
        blocked_arm = (self.arm_stalled >= 6) & ((nominal[:m.n] - arm) * (self.command[:m.n] - arm) > 0.)
        if np.any(blocked_arm):
            nominal[:m.n] = np.where(blocked_arm, np.clip(nominal[:m.n], arm - .044, arm + .044), nominal[:m.n])
        nominal = np.clip(nominal, self.lower, self.upper)
        self.command = _bounded_step(self.command, nominal, self.rate, self.limits)
        return self.command.copy()


class Candidate:
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]):
        self.body, = bodies
        self.retry = 0
        self.extraction: _LateralWrap | _Pinch | None = None
        if self.body.hand_dof != 20:
            raise ValueError("requires the 20-joint Wuji hand")
        self.n = self.body.arm_dof
        self.limits = np.asarray(self.body.joint_limits_rad, dtype=float)
        speeds = {j.name: j.velocity_limit_rad_s for j in self.body.kinematic_joints}
        self.speed = np.array([min(speeds.get(name) or cap, cap) for name, cap in zip(
            self.body.joint_names, [3.14] * self.n + [5.] * 20, strict=True)])
        self.plan: np.ndarray | None = None
        self.close_tick: int | None = None
        self.seated_tick: int | None = None
        self.lift_tick: int | None = None
        self.lift_m = 0.
        self.lift_origin_m: np.ndarray | None = None
        self.catch_rad = np.zeros(20)
        self.delay = 0
        self.entry_delay = 0
        self.grip_axis: np.ndarray | None = None
        self.bilateral_ticks = 0
        self.loaded_ticks = 0
        self.side_entry = False
        self.floor_m = -np.inf
        self.thin = False
        self.support_guard = False
        self.guarded = False
        self.recovery_ticks = 0
        self.arm_lag = np.zeros(self.n)
        self.previous: np.ndarray | None = None
        self.trim_rad = 0.
        self.peak_m = -np.inf
        self.arm_stalled = np.zeros(self.n, dtype=int)
        self.last_arm_rad: np.ndarray | None = None

    def _plan(self, shelf: _Shelf, initial: np.ndarray, target_m: np.ndarray) -> None:
        self.chain = arm_hand_chain_from_embodiment(self.body)
        self.floor_m = float(shelf.low_m[2])
        self.support_guard = True
        self.thin = shelf.target_m[1, 2] - self.floor_m < .033
        tree = kinematic_tree_from_embodiment(self.body)
        self.tree = tree
        self.paths = np.asarray(_finger_paths(self.body))
        self.tip_links = self.body.fingertip_links
        self.tip_offset = np.zeros((5, 3))
        self.tip_radius = np.full(5, .009)
        for i, tip in enumerate(self.tip_links):
            for link, offset, radius in self.body.link_collision_spheres:
                if link == tip:
                    self.tip_offset[i] = offset
                    self.tip_radius[i] = np.clip(radius, .006, .013)
        digits = _Digits(self.body, initial)
        self.thumb = next(i for i, path in enumerate(self.paths) if np.array_equal(path, digits.path[0]))
        extent = np.ptp(shelf.target_m, axis=0)
        if (self.body.link_collision_spheres and extent[1] > .040 and extent[0] < .090
                and shelf.target_m[1, 2] - shelf.low_m[2] < .045):
            wraps = self._wraps(shelf, target_m, initial, digits)
            self._choose(shelf, initial, target_m, digits, wraps, np.eye(3))
            if self.seated_tick is not None:
                return
            if self.thin and extent[0] < .048:
                wraps = self._low_wraps(shelf, target_m, initial, digits)
                self._choose(shelf, initial, target_m, digits, wraps, np.eye(3), True)
                if self.seated_tick is not None:
                    return
        self._choose(shelf, initial, target_m, digits, digits.grasps(shelf), np.eye(3))
        if self.seated_tick is not None:
            if self.side_entry and self.grip_axis is not None:
                self._compare_support(shelf, initial, target_m, digits)
            return
        basis, bounds = _pinch_section(shelf, target_m @ shelf.axes)
        span = np.ptp(shelf.target_m, axis=0)
        if np.ptp(bounds[:, 1]) < .82 * span[1]:
            local = _Shelf(np.eye(3), np.array([-1., -1., self.floor_m]),
                           np.array([1., 1., shelf.high_m[2]]), bounds, np.empty((0, 3)))
            rotated = [_Grip(g.cost, basis @ g.palm_m, basis @ g.rotation, g.open_rad, g.close_rad,
                             False, g.reach_m) for g in digits.grasps(local) if not g.overhead]
            self._choose(shelf, initial, target_m, digits, rotated, basis)
        if self.seated_tick is None and self.body.link_collision_spheres:
            self._choose(shelf, initial, target_m, digits, digits.grasps(shelf, raised=True), np.eye(3))

    def _compare_support(self, shelf: _Shelf, initial: np.ndarray, target_m: np.ndarray, digits: _Digits) -> None:
        assert self.plan is not None

        def contact_cost() -> float:
            assert self.plan is not None
            settled = self.plan[self.seated_tick + 18]
            pads = self._pads(settled[None])[0]
            return _opposition_cost(pads, self.tip_radius, target_m, self.thumb)

        baseline = contact_cost()
        if baseline <= .010:
            return
        lift = self.lift_tick, self.lift_m
        original = self.plan, self.close_tick, self.seated_tick, self.side_entry, self.grip_axis
        self.seated_tick, self.side_entry, self.grip_axis = None, False, None
        self._choose(shelf, initial, target_m, digits, digits.grasps(shelf, raised=True), np.eye(3))
        if self.seated_tick is None or contact_cost() >= baseline - .002:
            self.plan, self.close_tick, self.seated_tick, self.side_entry, self.grip_axis = original
            self.lift_tick, self.lift_m = lift

    def _wraps(self, shelf: _Shelf, target_m: np.ndarray, initial: np.ndarray,
               digits: _Digits) -> list[_Grip]:
        cloud = target_m @ shelf.axes
        low, high = _bounds(cloud)
        goals, open_goals = _wrap_goals(cloud, shelf.low_m[2], digits.radii)
        center = (low + high) / 2
        center[2] = goals[0, 2]
        variants = []
        row = np.arange(5)
        for tilt in (-.52, -.44, -.36, -.30, -.26, -.22, -.18):
            ct, st = np.cos(tilt), np.sin(tilt)
            rotation = np.array([[ct, -st, 0.], [0., 0., 1.], [-st, -ct, 0.]]) @ digits.basis.T
            tips = digits.tips @ rotation.T
            joints = digits.joints @ rotation.T
            for x_m in (.107, .116, .125, .134, .143):
                for z_m in (.035, .045, .055, .065, .075):
                    palm = center + [-x_m, 0., z_m]
                    error = tips + palm - goals[:, None]
                    error[..., 1] *= .55
                    clearance = joints[..., 2].min(axis=2) + palm[2] - shelf.low_m[2]
                    cost = np.linalg.norm(error, axis=2) + 3. * np.maximum(.025 - clearance, 0.)
                    closed = cost.argmin(axis=1)
                    score = cost[row, closed] @ [2., .4, 1., 1., .4] + .30 * abs(z_m - .052) + .12 * abs(x_m - .125)
                    q = np.empty(20)
                    q[digits.path] = digits.angles[closed[:, None], digits.path]
                    variants.append((score, palm, rotation, q))
        variants.sort(key=lambda variant: variant[0])
        return self._fit_wraps(initial, digits, variants[:116], goals, open_goals, shelf)

    def _low_wraps(self, shelf: _Shelf, target_m: np.ndarray, initial: np.ndarray,
                   digits: _Digits) -> list[_Grip]:
        cloud = target_m @ shelf.axes
        low, high = _bounds(cloud)
        goals, entry = _wrap_goals(cloud, shelf.low_m[2], digits.radii)
        center = .5 * (low + high)
        center[2] = goals[0, 2]
        entry[:, 2] = np.maximum(goals[:, 2] + .004, high[2] + .001)
        entry[:, 0] += np.array([.005, -.005, -.005, -.005, -.005])
        variants = []
        for tilt in (-.65, -.60, -.55, -.50, -.45, -.40):
            ct, st = np.cos(tilt), np.sin(tilt)
            rotation = np.array([[ct, -st, 0.], [0., 0., 1.], [-st, -ct, 0.]]) @ digits.basis.T
            tips = digits.tips @ rotation.T
            joints = digits.joints @ rotation.T
            for x_m in (.092, .101, .110, .119, .128):
                for z_m in (.032, .036, .040, .044, .048):
                    palm = center + [-x_m, 0., z_m]
                    error = tips + palm - goals[:, None]
                    error[..., 1] *= .45
                    clearance = joints[..., 2].min(axis=2) + palm[2] - shelf.low_m[2]
                    cost = np.linalg.norm(error, axis=2) + 3. * np.maximum(.023 - clearance, 0.)
                    closed = cost.argmin(axis=1)
                    q = np.empty(20)
                    q[digits.path] = digits.angles[closed[:, None], digits.path]
                    variants.append((0., palm, rotation, q))
        return self._fit_wraps(initial, digits, variants, goals, entry, shelf)

    def _fit_wraps(self, initial: np.ndarray, digits: _Digits,
                   variants: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
                   goals: np.ndarray, open_goals: np.ndarray, shelf: _Shelf) -> list[_Grip]:
        low, high = shelf.target_m
        _, palms, rotations, joints = zip(*variants)
        rotations = np.stack(rotations)
        palms = np.stack(palms)
        limits = self.limits[self.n:] + [.095, -.095]
        limits[digits.path[1:, 1]] = [-.095, .095]
        palm_m, palm_r = forward_kinematics(self.chain, initial[:self.n], self.body.base_pose_world)
        order = np.array([next(i for i, p in enumerate(self.paths) if np.array_equal(path, p))
                          for path in digits.path])

        def pads(q: np.ndarray) -> np.ndarray:
            arm = np.tile(initial[:self.n], (len(q), 1))
            return (self._pads(np.column_stack((arm, q)))[:, order] - palm_m) @ palm_r

        def fit(q: np.ndarray, destination: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            goals_local = (destination - palms[:, None]) @ rotations
            for _ in range(9):
                probe = np.tile(q, (5, 1, 1))
                for depth in range(4):
                    probe[depth + 1, :, digits.path[:, depth]] += .001
                tips = pads(probe.reshape(-1, 20)).reshape(5, len(q), 5, 3)
                jac = (tips[1:] - tips[0]).transpose(1, 2, 3, 0) * 1000.
                jac[:, 1:, :, 1] *= .35
                system = jac @ jac.swapaxes(2, 3) + np.eye(3) * .000065
                task = np.linalg.solve(system, (goals_local - tips[0])[..., None])
                delta = (jac.swapaxes(2, 3) @ task)[..., 0]
                delta[:, 1:, 1] *= .35
                q[:, digits.path] += np.clip(delta, -.12, .12)
                q = np.clip(q, *limits.T)
            actual = pads(q) @ rotations.transpose(0, 2, 1) + palms[:, None]
            return q, actual

        closed, contact = fit(np.stack(joints), goals)
        opened, entry = fit(closed.copy(), open_goals)
        result = []
        for i, pads_m in enumerate(contact):
            error = np.linalg.norm(pads_m - goals, axis=1)
            score = 3. * error[0] + error[1:].min() + error[1:].mean()
            score += .01 * np.max(np.abs(opened[i] - closed[i]))
            score += 5. * max(0., entry[i, 0, 0] - low[0] + .016, high[0] + .016 - entry[i, 1:, 0].min())
            for tips in (pads_m, entry[i]):
                separation = np.linalg.norm(np.diff(tips[1:], axis=0), axis=1)
                score += 4. * np.maximum(.019 - separation, 0.).sum()
                score += 10. * max(0., shelf.low_m[2] + .001 - (tips[:, 2] - digits.radii).min())
            result.append(_Grip(float(score), palms[i], rotations[i], opened[i], closed[i],
                                True, 0.))
        return sorted(result, key=lambda grip: grip.cost)

    def _choose(self, shelf: _Shelf, initial: np.ndarray, target_m: np.ndarray, digits: _Digits,
                grips: list[_Grip], basis: np.ndarray, low_wrap: bool = False) -> None:
        tree = self.tree
        envelope = _bounds(target_m @ shelf.axes @ basis)
        base = self.body.base_pose_world
        bounds = self.limits[:self.n]
        margin = np.minimum(.04, np.ptp(bounds, axis=1) * .1)
        limits = bounds + np.column_stack((margin, -margin))
        home = initial[:self.n]
        seeds = [home]
        if self.n == 7:
            for swivel in (0., 1.5, -1.5):
                seeds.append(np.clip([0., -.52, swivel, 1.15, 0., 1.25, 0.], *limits.T))
        withdrawal_m = shelf.target_m[1, 0] - shelf.low_m[0] + .040
        lift_m = shelf.lift_m(bool(self.body.link_collision_spheres), low_wrap)
        arm_goals = np.array([g.palm_m for g in grips])
        rotations = np.repeat(np.stack([shelf.axes @ g.rotation for g in grips]), len(seeds), axis=0)
        targets = np.repeat(arm_goals @ shelf.axes.T, len(seeds), axis=0)

        def solve(seed: np.ndarray, goal: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            q = inverse_kinematics(self.chain, seed, goal, rot, base, max_iters=48, damping=.015,
                                   joint_limits_rad=limits)
            p, r = forward_kinematics(self.chain, q, base)
            error = np.linalg.norm(p - goal, axis=1) + .12 * np.linalg.norm(r - rot, axis=(1, 2))
            return q, error

        home_point, home_rotation = forward_kinematics(self.chain, home, base)
        retracted = home_point @ shelf.axes
        retracted[0] = min(retracted[0], shelf.low_m[0] - .305)
        if self.body.link_collision_spheres:
            retracted[2] = min(retracted[2], shelf.high_m[2] - .052)
        retract, residual = solve(home[None], (shelf.axes @ retracted)[None], home_rotation[None])
        start = retract[0] if residual[0] < .008 else home
        contact, errors = solve(np.tile(seeds, (len(grips), 1)), targets, rotations)
        index = np.flatnonzero(errors < .006)
        if not len(index):
            return
        rot, target = rotations[index], targets[index]
        touch = contact[index]

        def offset(x_m: float, z_m: float) -> np.ndarray:
            return shelf.axes @ [x_m, 0., z_m]

        overhead = np.array([grips[i // len(seeds)].overhead for i in index])
        inset = min(.115, withdrawal_m)
        overhead_m = np.clip(shelf.target_m[1, 2] - shelf.low_m[2] + .003, .023, .055)
        if low_wrap:
            overhead_m = max(.010, shelf.target_m[1, 2] - shelf.low_m[2])
        approach = np.where(overhead[:, None], offset(0., overhead_m), offset(-inset, .031 if self.thin else .018))
        pre, pre_err = solve(touch, target + approach, rot)
        advance = np.array([grips[i // len(seeds)].reach_m for i in index])
        close_point = target + advance[:, None] * shelf.axes[:, 0]
        closed, close_err = solve(touch, close_point, rot)
        raised, lift_err = solve(closed, close_point + offset(0., lift_m), rot)
        first, first_err = solve(raised, target + offset(-withdrawal_m / 3., lift_m), rot)
        second, second_err = solve(first, target + offset(-2. * withdrawal_m / 3., lift_m), rot)
        pulled, pull_err = solve(second, target + offset(-withdrawal_m, lift_m), rot)
        held, hold_err = solve(pulled, target + offset(-withdrawal_m, .088), rot)
        stage_offset = np.where(overhead[:, None], offset(-withdrawal_m, .036 if low_wrap else .052), offset(-withdrawal_m, .042))
        staging, stage_err = solve(pulled, target + stage_offset, rot)
        entry, entry_err = solve(pre, target + (stage_offset + approach) / 2., rot)
        best = np.inf
        errors = np.maximum.reduce([pre_err, close_err, lift_err, first_err, second_err, pull_err, hold_err,
                                    stage_err, entry_err])
        collision_links = [(name, center, radius) for name, center, radius in
                           (*self.body.link_collision_spheres, *digits.pad_offsets) if name in tree.link_names]
        collision_links.extend((tip, (0., 0., 0.), .01) for tip in self.body.fingertip_links)
        collision_links.append((self.body.palm_link, (0., 0., 0.), .036))
        links, offsets, radii = zip(*collision_links)
        offsets = np.array(offsets)
        radii = np.array(radii)
        shaft = np.array([link in digits.shaft_links for link in links])
        eligible = np.flatnonzero(errors < .008)
        if not len(eligible):
            return
        preshapes = np.array([grips[index[i] // len(seeds)].open_rad for i in eligible])
        contact_frames = trajectory_link_frames(self.body, tree, np.column_stack((touch[eligible], preshapes)))
        transforms = np.stack([contact_frames[name] for name in links], axis=1)
        xyz = np.einsum("tnij,nj->tni", transforms[..., :3, :3], offsets) + transforms[..., :3, 3]
        local = xyz @ shelf.axes
        inside = (local[:, :, 0] > shelf.low_m[0]) & (local[:, :, 0] < shelf.high_m[0])
        for axis in (1, 2):
            bottom = local[:, :, axis] - shelf.low_m[axis]
            top = shelf.high_m[axis] - local[:, :, axis]
            crossed = (np.minimum(bottom, top) < radii) & inside
            errors[eligible[crossed.any(axis=1)]] = np.inf
        projected = local @ basis
        delta = projected - np.clip(projected, *envelope)
        widths = np.where(shaft, np.minimum(radii, .014), radii)
        collision = (np.linalg.norm(delta, axis=2) < widths - .004).any(axis=1)
        errors[eligible[collision]] = np.inf
        for i in np.flatnonzero(errors < .008):
            grip = grips[index[i] // len(seeds)]
            knots = np.vstack((initial, np.r_[start, initial[self.n:]],
                               np.r_[staging[i], grip.open_rad], np.r_[entry[i], grip.open_rad],
                               np.r_[pre[i], grip.open_rad], np.r_[touch[i], grip.open_rad],
                               np.r_[closed[i], grip.close_rad], np.r_[raised[i], grip.close_rad],
                               np.r_[first[i], grip.close_rad], np.r_[second[i], grip.close_rad],
                               np.r_[pulled[i], grip.close_rad], np.r_[held[i], grip.close_rad]))
            proposal = _schedule(knots, self.speed, _CALIBRATED_FINISH if self.body.link_collision_spheres else 352)
            if proposal is None:
                continue
            path, closing, seated = proposal
            score = grip.cost + .004 * np.abs(np.diff(knots[:, :self.n], axis=0)).sum()
            if grip.cost >= best:
                break
            if score >= best:
                continue
            samples = path[:450:3]
            frames = trajectory_link_frames(self.body, tree, samples)
            transforms = np.stack([frames[name] for name in links], axis=1)
            points = np.einsum("tnij,nj->tni", transforms[..., :3, :3], offsets) + transforms[..., :3, 3]
            positions = points @ shelf.axes
            widths = radii
            near = positions[:, :, 0].max(axis=0) + widths >= shelf.low_m[0] - .025
            if not near.any():
                continue
            positions = positions[:, near]
            widths = widths[near]
            entry_gap = shelf.gap_m(positions[:closing // 3 + 1], widths)
            clearance = shelf.gap_m(positions[closing // 3:], widths)
            corridor = positions[:closing // 3 + 1] @ basis
            diff = corridor - np.clip(corridor, *envelope)
            target_widths = np.where(shaft[near], np.minimum(widths, .014), widths)
            gap = float(np.min(np.linalg.norm(diff, axis=2) - target_widths))
            if entry_gap < .001 or clearance < -.002 or gap < -.004:
                continue
            score += 40. * max(0., .009 - entry_gap) + 12. * max(0., .004 - clearance)
            score += 55. * max(0., .003 - gap)
            if self.body.link_collision_spheres:
                transit_gap = shelf.gap_m(positions[:max(1, (closing - 30) // 3)], widths)
                score += 20. * max(0., .025 - transit_gap)
            if score < best:
                pads = self._pads(path[seated:seated + 1])[0]
                score += 45. * _opposition_cost(pads, self.tip_radius, target_m, self.thumb)
            if score < best:
                best = score
                self.plan, self.close_tick, self.seated_tick = path, closing, seated
                self.side_entry = not grip.overhead
                if self.body.link_collision_spheres:
                    ticks = _segments(knots, self.speed, _CALIBRATED_FINISH)
                    assert ticks is not None
                    self.lift_tick = seated + 18 + int(ticks[6])
                    self.lift_m = float(lift_m)
        if self.side_entry:
            section = _Shelf(shelf.axes @ basis, shelf.low_m, shelf.high_m, envelope, shelf.clutter_m)
            self._refine_contacts(section, target_m)
            self._align_palm(shelf, target_m)
        if self.seated_tick is not None and self.body.link_collision_spheres:
            self._seat_path(shelf, target_m)
            assert self.plan is not None
            pads = self._pads(self.plan[self.seated_tick + 18:self.seated_tick + 19])[0]
            axis = shelf.axes[:, 0] if not self.side_entry else (shelf.axes @ basis)[:, 1]
            spread = pads @ axis
            sign = np.sign(np.median(spread) - spread[self.thumb])
            self.grip_axis = sign * axis

    def _seat_path(self, shelf: _Shelf, target_m: np.ndarray) -> None:
        assert self.plan is not None
        start, end = self.close_tick, self.seated_tick
        current = self.plan[end]
        pads = self._pads(current[None])[0]
        offsets = target_m[None] - pads[:, None]
        distances = np.linalg.norm(offsets, axis=2)
        nearest = distances.min(axis=1)
        band = distances < nearest[:, None] + .003
        inward = _shell_sum(offsets, band)
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
        gap = nearest - self.tip_radius
        active = (gap > -.006) & (gap < .030)
        if not active.any():
            return
        travel = np.clip(gap + .009, 0., .028)
        goal = pads + travel[:, None] * inward
        if abs(shelf.target_m[0, 2] - self.floor_m) < .008:
            center_height = shelf.target_m[:, 2].mean()
            goal[:, 2] = np.minimum(goal[:, 2], center_height)
        goal[:, 2] = np.maximum(goal[:, 2], self.floor_m + self.tip_radius + .0015)
        if self.thin:
            goal[:, 2] = np.minimum(goal[:, 2], self.floor_m + self.tip_radius + .003)
        indices = self.paths + self.n
        trial = current.copy()
        lower, upper = self.limits.T
        margin = np.minimum(.080, .15 * (upper - lower))
        opening = self.plan[start]
        budget = (end - start + 9) * self.speed / 144.
        for _ in range(12):
            tips, jacobian = self._pad_jacobian(trial)
            jacobian[np.arange(5) != self.thumb, :, 1] = 0.
            system = jacobian @ jacobian.transpose(0, 2, 1) + np.eye(3) * .00008
            task = np.linalg.solve(system, (goal - tips)[..., None])
            delta = (jacobian.transpose(0, 2, 1) @ task)[..., 0]
            trial[indices] += np.clip(delta, -.055, .055)
            trial = np.clip(trial, current - .36, current + .36)
            trial = np.clip(trial, opening - budget, opening + budget)
            trial = np.clip(trial, lower + margin, upper - margin)
        trial[:self.n] = current[:self.n]
        proposed = self._pads(trial[None])[0]
        improved = np.linalg.norm(proposed - goal, axis=1) < np.linalg.norm(pads - goal, axis=1)
        selected = indices[active & improved].ravel()
        if not len(selected):
            return
        path = self.plan.copy()
        phase = np.minimum(1., np.arange(len(path) - start) / (end - start + 9))
        phase = np.where(phase < 1/6, 3.6 * phase ** 2,
                         np.where(phase > 5/6, 1. - 3.6 * (1. - phase) ** 2, 1.2 * phase - .1))
        path[start:, selected] = opening[selected] + phase[:, None] * (trial[selected] - opening[selected])
        if np.any(np.abs(np.diff(path, axis=0)) * 120. > self.speed + 1e-7):
            return
        check = path[start:end + 11]
        tips = self._pads(check)
        if shelf.gap_m(tips @ shelf.axes, self.tip_radius) < .0005:
            return
        error = _opposition_cost(tips[-1], self.tip_radius, target_m, self.thumb)
        if error > _opposition_cost(pads, self.tip_radius, target_m, self.thumb) + .0002:
            return
        frames = trajectory_link_frames(self.body, self.tree, check)
        centers, radii = [], []
        for link, offset, radius in self.body.link_collision_spheres:
            if link in frames:
                centers.append(frames[link][:, :3, 3] + frames[link][:, :3, :3] @ offset)
                radii.append(radius)
        if centers and shelf.gap_m(np.stack(centers, axis=1) @ shelf.axes, np.array(radii)) < -.001:
            return
        self.plan = path

    def _refine_contacts(self, shelf: _Shelf, target_m: np.ndarray) -> None:
        assert self.plan is not None
        close = self.plan[self.seated_tick].copy()
        tips = self._pads(close[None])[0] @ shelf.axes
        cloud = target_m @ shelf.axes
        low, high = shelf.target_m
        inset = min(.018, .35 * (high[0] - low[0]))
        x_m = float(np.clip(tips[self.thumb, 0], low[0] + inset, high[0] - .006))
        center = (low + high) / 2.
        z_m = float(np.clip(low[2] + .38 * (high[2] - low[2]), self.floor_m + .015, self.floor_m + .055))
        section = cloud[(np.abs(cloud[:, 0] - x_m) < .013) & (np.abs(cloud[:, 2] - z_m) < .015)]
        if len(section) < 20:
            section = cloud[np.abs(cloud[:, 0] - x_m) < .018]
        if len(section) < 20:
            return
        left, right = np.quantile(section[:, 1], (.035, .965))
        if right - left < .008:
            return
        thumb_side = 1. if tips[self.thumb, 1] > center[1] else -1.
        side = np.full(5, -thumb_side)
        side[self.thumb] = thumb_side
        desired = tips.copy()
        desired[:, 0] = np.clip(tips[:, 0], x_m - .005, x_m + .013)
        desired[:, 1] = np.where(side > 0, right, left) + side * np.maximum(.002, self.tip_radius - .007)
        desired[:, 2] = np.clip(tips[:, 2], self.floor_m + .015, max(self.floor_m + .015, high[2] - .008))
        desired[self.thumb, 2] = z_m
        active = (tips[:, 2] < high[2] + .019) & (np.abs(tips[:, 0] - x_m) < .048)
        active[self.thumb] = True
        others = np.arange(5) != self.thumb
        nearest = int(np.argmin(np.where(others, np.linalg.norm(tips - desired, axis=1), np.inf)))
        active[nearest] = True
        desired[nearest, 2] = z_m
        goal = desired @ shelf.axes.T
        trial = close.copy()
        indices = self.paths + self.n
        low_rad, high_rad = self.limits.T
        reserve = np.minimum(.095, .16 * (high_rad - low_rad))
        for _ in range(8):
            current, jacobian = self._pad_jacobian(trial)
            jacobian[others, :, 1] = 0.
            residual = goal - current
            system = jacobian @ jacobian.transpose(0, 2, 1) + np.eye(3) * .00015
            task = np.linalg.solve(system, residual[..., None])
            dq = (jacobian.transpose(0, 2, 1) @ task)[..., 0]
            dq[~active] = 0.
            trial[indices] += np.clip(dq, -.045, .045)
            trial = np.clip(trial, close - .24, close + .24)
            trial = np.clip(trial, low_rad + reserve, high_rad - reserve)
        final = self._pads(trial[None])[0]
        improve = np.linalg.norm(final - goal, axis=1) < np.linalg.norm(tips - desired, axis=1)
        change = np.zeros(20)
        change[self.paths[improve & active]] = (trial - close)[indices[improve & active]]
        start = self.close_tick
        span = self.seated_tick - start
        phase = np.clip((np.arange(481) - start) / max(1, span), 0., 1.)
        phase = phase * phase * (3. - 2. * phase)
        path = self.plan[:, self.n:]
        candidate = path + phase[:, None] * change
        cap = self.speed[self.n:] / 120.
        speeds = np.abs(np.diff(candidate, axis=0)).max(axis=0)
        valid = (speeds[self.paths] <= cap[self.paths] + 1e-8).all(axis=1)
        updated = self.plan[start:self.seated_tick + 1].copy()
        updated[:, self.n:] = candidate[start:self.seated_tick + 1]
        safe = (self._pads(updated)[:, :, 2] - self.tip_radius).min(axis=0) > self.floor_m + .001
        accepted = self.paths[valid & safe].ravel()
        path[:, accepted] = candidate[:, accepted]

    def _align_palm(self, shelf: _Shelf, target_m: np.ndarray) -> None:
        assert self.plan is not None
        goal = self.plan[self.seated_tick]
        pads = self._pads(goal[None])[0]
        baseline = _opposition_cost(pads, self.tip_radius, target_m, self.thumb)
        if baseline < .003:
            return
        offsets = np.array([(x, y, z) for x in (-.008, 0., .008, .016, .024)
                            for y in (-.012, -.006, 0., .006, .012) for z in (-.014, -.008, -.004, 0., .004)])
        shifts = offsets @ shelf.axes.T
        costs = np.full(len(shifts), np.inf)
        for i, shift in enumerate(shifts):
            trial = pads + shift
            if np.min(trial[:, 2] - self.tip_radius) < self.floor_m + .001:
                continue
            if shelf.gap_m(trial @ shelf.axes, self.tip_radius) < .001:
                continue
            costs[i] = _opposition_cost(trial, self.tip_radius, target_m, self.thumb) + .08 * np.linalg.norm(shift)
        selected = np.flatnonzero(costs < baseline - .001)
        if not len(selected):
            return
        selected = selected[np.argsort(costs[selected])[:6]]
        home = goal[:self.n]
        pos, rot = forward_kinematics(self.chain, home, self.body.base_pose_world)
        solutions = inverse_kinematics(self.chain, np.tile(home, (len(selected), 1)), pos + shifts[selected],
                                       np.tile(rot, (len(selected), 1, 1)), self.body.base_pose_world,
                                       damping=.015, max_iters=24, joint_limits_rad=self.limits[:self.n])
        start = max(0, self.close_tick - 24)
        end = self.seated_tick + 18
        t = np.arange(len(self.plan))
        phase = np.minimum(np.clip((t - start) / (self.close_tick - start), 0., 1.),
                           np.clip((end + 32 - t) / 32., 0., 1.))
        phase = phase ** 2 * (3. - 2. * phase)
        for solution in solutions:
            path = self.plan.copy()
            path[:, :self.n] += phase[:, None] * (solution - home)
            limits = self.limits[:self.n]
            if np.any(path[:, :self.n] < limits[:, 0]) or np.any(path[:, :self.n] > limits[:, 1]):
                continue
            if np.any(np.abs(np.diff(path[:, :self.n], axis=0)) * 120. > self.speed[:self.n] + 1e-7):
                continue
            samples = path[start:end + 33]
            wrist_m, _ = forward_kinematics(self.chain, path[self.close_tick:, :self.n],
                                             self.body.base_pose_world)
            if wrist_m[:, 2].min() < wrist_m[0, 2] - .001:
                continue
            tips = self._pads(samples)
            if shelf.gap_m(tips @ shelf.axes, self.tip_radius) < .0005:
                continue
            entry = tips[:self.close_tick - start] @ shelf.axes
            distance = np.linalg.norm(entry - np.clip(entry, *shelf.target_m), axis=2)
            if np.min(distance - self.tip_radius) < -.002:
                continue
            score = _opposition_cost(tips[self.seated_tick - start], self.tip_radius, target_m, self.thumb)
            if score >= baseline - .001:
                continue
            frames = trajectory_link_frames(self.body, self.tree, samples[::3])
            centers, radii = [], []
            for link, offset, radius in self.body.link_collision_spheres:
                if link in frames:
                    centers.append(frames[link][:, :3, 3] + frames[link][:, :3, :3] @ offset)
                    radii.append(radius)
            if centers and shelf.gap_m(np.stack(centers, axis=1) @ shelf.axes, np.array(radii)) < -.001:
                continue
            self.plan = path
            return

    def _pads(self, probe: np.ndarray) -> np.ndarray:
        frames = trajectory_link_frames(self.body, self.tree, probe)
        return np.stack([frames[link][:, :3, 3] + frames[link][:, :3, :3] @ offset
                         for link, offset in zip(self.tip_links, self.tip_offset, strict=True)], axis=1)

    def _pad_jacobian(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probe = np.tile(q_rad, (5, 1))
        for depth in range(4):
            probe[depth + 1, self.n + self.paths[:, depth]] += .001
        tips = self._pads(probe)
        return tips[0], (tips[1:] - tips[0]).transpose(1, 2, 0) * 1000.

    def _seat(self, frame: CloudFrame) -> None:
        tips, jacobian = self._pad_jacobian(frame.q_rad)
        offsets = frame.targets_m[0][None] - tips[:, None]
        distances = np.linalg.norm(offsets, axis=2)
        surface = distances.min(axis=1)
        close = distances <= surface[:, None] + .002
        normal = _shell_sum(offsets, close)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        gap = surface - self.tip_radius
        nearest = int(np.argmin(np.where(np.arange(5) == self.thumb, np.inf, gap)))
        opposed = normal[self.thumb] @ normal[nearest] < -.15
        seated = opposed and max(gap[self.thumb], gap[nearest]) < -.001
        self.bilateral_ticks = self.bilateral_ticks + 1 if seated else 0
        if self.grip_axis is not None:
            direction = np.tile(-self.grip_axis, (5, 1))
            direction[self.thumb] *= -1.
            supported = (gap < .010) & (np.sum(normal * direction, axis=1) > -.1)
            normal[supported] = direction[supported]
        gradient = np.einsum("ijk,ij->ik", jacobian, normal)
        gradient[np.arange(5) != self.thumb, 1] = 0.
        error = np.clip(gap + .008, -.001, .005)
        correction = gradient * (error / (.0002 + (gradient ** 2).sum(axis=1)))[:, None]
        correction[gap > (.035 if self.side_entry else .024)] = 0.
        if self.thin or self.grip_axis is not None:
            vertical = jacobian[:, 2].copy()
            vertical[np.arange(5) != self.thumb, 1] = 0.
            height = tips[:, 2] - self.floor_m
            expected = height + (vertical * correction).sum(axis=1)
            lower_m = self.tip_radius + .002
            if not self.thin:
                middle_m = float(np.mean(_bounds(frame.targets_m[0])[:, 2]) - self.floor_m)
                lower_m = np.maximum(lower_m, np.minimum(height, middle_m))
            dz = np.clip(lower_m - expected, -.0015, .003)
            dz[(gap > .022) & (dz < 0.)] = 0.
            correction += vertical * (dz / (.0003 + (vertical ** 2).sum(axis=1)))[:, None]
            correction[np.arange(5) != self.thumb, 1] = 0.
        if self.previous is not None and self.grip_axis is not None:
            tracking = self.previous[self.n:] - frame.q_rad[self.n:]
            blocked = np.abs(tracking[self.paths]) > .045
            correction[blocked & (tracking[self.paths] * correction > 0.)] = 0.
        self.catch_rad[self.paths] += np.clip(correction, -.009, .009)
        self.catch_rad = np.clip(self.catch_rad, -.19, .19)

    def _brace(self, frame: CloudFrame) -> None:
        assert self.grip_axis is not None and self.previous is not None
        tips, jac = self._pad_jacobian(frame.q_rad)
        cloud = frame.targets_m[0]
        low, high = _bounds(cloud)
        center = .5 * (low + high)
        across = self.grip_axis
        inward = np.tile(-across, (5, 1))
        inward[self.thumb] *= -1.
        delta = tips - center
        offsets = cloud[None] - tips[:, None]
        distances = np.linalg.norm(offsets, axis=2)
        nearest = distances.min(axis=1)
        gap = nearest - self.tip_radius
        side = np.einsum("ij,ij->i", delta, inward)
        active = (side < 0.) & (gap < .026)
        others = np.arange(5) != self.thumb
        if not active[self.thumb] or not np.any(others & active):
            self.loaded_ticks = 0
            return
        lateral = np.cross(across, [0., 0., 1.])
        depth = delta @ lateral
        far = int(np.argmin(np.where(active & others, gap + .5 * np.abs(depth - depth[self.thumb]), np.inf)))
        axis_m = .5 * (depth[self.thumb] + depth[far])
        height_m = max(self.floor_m + .015, low[2] + .38 * (high[2] - low[2]))
        local = cloud - center
        band = (np.abs(local @ lateral - axis_m) < .015) & (np.abs(cloud[:, 2] - height_m) < .018)
        if np.count_nonzero(band) < 16:
            self.loaded_ticks = 0
            return
        left, right = np.quantile(local[band] @ across, (.025, .975))
        if right - left < .006:
            self.loaded_ticks = 0
            return
        push = np.where(others, delta @ across - right, left - delta @ across)
        squeeze = np.clip(push - (self.tip_radius - .007), -.001, .004)
        correction = inward * squeeze[:, None]
        correction[:, 2] = np.clip(height_m - tips[:, 2], -.003, .002)
        correction[[self.thumb, far]] += np.clip(axis_m - depth[[self.thumb, far]], -.003, .003)[:, None] * lateral
        if max(gap[self.thumb], gap[far]) < -.001:
            self.loaded_ticks += 1
        else:
            self.loaded_ticks = 0
        if self.loaded_ticks >= 4:
            correction[:, 2] = .0008
        jac[others, :, 1] = 0.
        system = jac @ jac.transpose(0, 2, 1) + np.eye(3) * .00014
        dq = (jac.transpose(0, 2, 1) @ np.linalg.solve(system, correction[..., None]))[..., 0]
        shell = distances < nearest[:, None] + .002
        normal = _shell_sum(offsets, shell)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        near_floor = tips[:, 2] < self.floor_m + self.tip_radius + .004
        normal[near_floor, 2] = np.maximum(normal[near_floor, 2], 0.)
        gradient = np.einsum("ijk,ij->ik", jac, normal)
        separated = (gap > -.001) & (np.sum(normal * inward, axis=1) > 0.)
        travel = np.clip(gap + .003, 0., .004)
        travel -= np.sum(gradient * dq, axis=1)
        adjust = gradient * (np.maximum(travel, 0.) / (.0002 + np.sum(gradient ** 2, axis=1)))[:, None]
        dq[separated] += adjust[separated]
        bias = (self.previous[self.n:] - frame.q_rad[self.n:])[self.paths]
        dq[(np.abs(bias) > .040) & (bias * dq > 0.)] = 0.
        dq[~active] = 0.
        self.catch_rad[self.paths] += np.clip(dq, -.009, .009)
        self.catch_rad = np.clip(self.catch_rad, -.19, .19)

    def _hold(self, frame: CloudFrame, slip_m: float = 0.) -> bool:
        assert self.grip_axis is not None and self.previous is not None
        pads, jacobian = self._pad_jacobian(frame.q_rad)
        offsets = frame.targets_m[0][None] - pads[:, None]
        distance = np.linalg.norm(offsets, axis=2)
        nearest = distance.min(axis=1)
        gap = nearest - self.tip_radius
        separation_m = max(gap[self.thumb], np.min(np.delete(gap, self.thumb)))
        if separation_m > .008:
            return False
        gradient = jacobian.transpose(0, 2, 1) @ -self.grip_axis
        gradient[self.thumb] *= -1.
        gradient[np.arange(5) != self.thumb, 1] = 0.
        bias = (self.previous[self.n:] - frame.q_rad[self.n:])[self.paths]
        load = np.sum(gradient * bias, axis=1)
        slack = np.clip(.002 - load, -.0004, .0005)
        change = gradient * (slack / (.0003 + (gradient ** 2).sum(axis=1)))[:, None]
        if self.side_entry:
            shell = distance < nearest[:, None] + .002
            normal = _shell_sum(offsets, shell)
            normal[:, 2] = 0.
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            inward = np.tile(-self.grip_axis, (len(pads), 1))
            inward[self.thumb] *= -1.
            aligned = np.sum(normal * inward, axis=1) > 0.
            jacobian[np.arange(5) != self.thumb, :, 1] = 0.
            radial = np.einsum("ijk,ij->ik", jacobian, normal)
            deficit = np.clip(gap + .005, 0., .0005) - np.sum(radial * change, axis=1)
            advance = radial * (np.maximum(deficit, 0.) / (.0003 + np.sum(radial ** 2, axis=1)))[:, None]
            seeking = aligned & (load < .002) & (np.sum(radial * bias, axis=1) < .002)
            change[seeking] += advance[seeking]
            change[(np.abs(bias) > .040) & (change * bias > 0.)] = 0.
        across = (pads - pads[self.thumb]) @ self.grip_axis
        supported = bool(gap[self.thumb] < .002 and np.any((gap < .002) & (across > .010)))
        if supported and slip_m > .003:
            vertical = jacobian[:, 2].copy()
            vertical[np.arange(5) != self.thumb, 1] = 0.
            along = np.sum(vertical * gradient, axis=1) / np.maximum(np.sum(gradient ** 2, axis=1), 1e-10)
            tangent = vertical - along[:, None] * gradient
            rise_m = min(.0004, .08 * (slip_m - .003))
            curl = tangent * (rise_m / (.0003 + np.sum(tangent ** 2, axis=1)))[:, None]
            curl[(np.abs(bias) > .040) & (curl * bias > 0.)] = 0.
            change[gap < .002] += curl[gap < .002]
        change[gap > .005] = 0.
        self.catch_rad[self.paths] += np.clip(change, -.003, .003)
        self.catch_rad = np.clip(self.catch_rad, -.19, .19)
        return supported

    def _maintain_grip(self, frame: CloudFrame, phase: int, heights_m: np.ndarray) -> bool:
        if phase == self.seated_tick + 18:
            self.lift_origin_m = heights_m
        if self.lift_origin_m is None or not self.seated_tick + 18 < phase < self.seated_tick + 88:
            return False
        wrist_m, rise_m, clearance_m = heights_m - self.lift_origin_m
        supported = self._hold(frame, wrist_m - rise_m)
        coupled = supported and rise_m >= .4 * wrist_m and clearance_m >= .002
        probing = self.lift_tick is not None and self.lift_m >= .012 and phase <= self.lift_tick + 1
        return probing and (wrist_m >= .006 or phase > self.lift_tick) and not coupled

    def begin_retry(self, index: int) -> None:
        self.retry = min(index, 2)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0 and (self.retry or _has_wrist_geometry(self.body)):
            seed = np.r_[1.15, .45, .30, .1, np.tile([.23, 0., .4, .35], 4)]
            if _use_wuji_pinch(frame):
                pinch = _WujiPinch((self.body,), pad_m=.012, retry=self.retry)
                try:
                    first = pinch(frame)
                    self.extraction = pinch
                    return first
                except ValueError:
                    wrap = _LateralWrap(self.body, frame, seed, .012, self.retry)
                    if wrap.stage != "hold":
                        self.extraction = wrap
            else:
                wrap = _LateralWrap(self.body, frame, seed, .012, self.retry)
                if wrap.stage != "hold":
                    self.extraction = wrap
                else:
                    pinch = _WujiPinch((self.body,), pad_m=.012, retry=self.retry)
                    try:
                        first = pinch(frame)
                        self.extraction = pinch
                        return first
                    except ValueError:
                        self.extraction = None
        if self.extraction is not None:
            return self.extraction(frame)
        if self.plan is None:
            target = frame.targets_m[0]
            env = frame.environment_m
            frame = CloudFrame(frame.tick, (target[np.lexsort(target.T)],), env[np.lexsort(env.T)], frame.q_rad)
            initial = np.clip(frame.q_rad, *self.limits.T)
            self.previous = initial
            self.plan = np.tile(initial, (481, 1))
            shelf = _Shelf.detect(frame)
            if shelf is not None and self.body.kinematic_joints and len(self.body.fingertip_links) == 5:
                self._plan(shelf, initial, frame.targets_m[0])
        phase = min(480, frame.tick - self.delay - self.entry_delay)
        assert self.plan is not None
        if phase == self.close_tick and self.entry_delay < 12:
            tracking = np.abs(self.plan[phase, :self.n] - frame.q_rad[:self.n])
            if np.max(tracking) > .010:
                self.entry_delay += 1
                phase -= 1
        if self.seated_tick is not None and self.seated_tick - 6 <= phase <= self.seated_tick + 18:
            if self.side_entry and self.grip_axis is not None:
                self._brace(frame)
            else:
                self._seat(frame)
            loaded = max(self.bilateral_ticks, self.loaded_ticks) >= 4
            budget = 6
            if self.side_entry and self.grip_axis is not None:
                budget = len(self.plan) - 1 - _CALIBRATED_FINISH - self.entry_delay
                if self.lift_m >= .012:
                    budget -= 10
            if phase == self.seated_tick + 18 and not loaded and self.delay < budget:
                self.delay += 1
                phase -= 1
        reference = self.plan[phase].copy()
        assert self.previous is not None
        measured = frame.q_rad[self.n:]
        if self.close_tick is not None and phase >= self.close_tick:
            palm, _ = forward_kinematics(self.chain, frame.q_rad[:self.n], self.body.base_pose_world)
            bottom, top = _bounds(frame.targets_m[0])[:, 2]
            center = .5 * (bottom + top)
            height = float(center - palm[2])
            self.peak_m = max(self.peak_m, height)
            drift = self.peak_m - height
            seated_preload = .032 if self.seated_tick is not None and phase >= self.seated_tick else 0.
            amount = seated_preload + np.clip((drift - .0025) * 6., 0., .095)
            self.trim_rad += np.clip(amount - self.trim_rad, -.002, .004)
            heights_m = np.array([palm[2], center, bottom])
            if self.grip_axis is not None and self._maintain_grip(frame, phase, heights_m):
                if self.delay + self.entry_delay < len(self.plan) - 1 - _CALIBRATED_FINISH:
                    self.delay += 1
                    phase -= 1
                    reference = self.plan[phase].copy()
            goal = reference[self.n:]
            travel = goal - self.plan[self.close_tick, self.n:]
            goal += self.catch_rad + np.clip(travel / .14, -1., 1.) * self.trim_rad
            low, high = self.limits[self.n:].T
            reserve = np.minimum(.022, (high - low) * .04)
            goal[:] = np.clip(goal, low + reserve, high - reserve)
        arm = frame.q_rad[:self.n]
        approaching = self.close_tick is None or phase < self.close_tick
        stalled = np.abs(self.previous[:self.n] - arm) > np.where(self.arm_stalled >= 6, .026, .048)
        worsening = np.abs(reference[:self.n] - arm) > .055
        motion = np.abs(arm - self.last_arm_rad) if self.last_arm_rad is not None else np.zeros(self.n)
        self.last_arm_rad = arm.copy()
        stuck = stalled & worsening & (motion < .0015)
        self.arm_stalled = np.where(
            stuck,
            np.minimum(self.arm_stalled + 1, 24),
            np.maximum(self.arm_stalled - 1, 0),
        )
        lead = .145 if approaching else .235
        reference[self.n:] = np.clip(reference[self.n:], measured - lead, measured + lead)
        lead_rad = np.full(self.n, .055)
        if self.side_entry or self.support_guard:
            moving = (reference[:self.n] - arm) * (self.previous[:self.n] - arm) > 0.
            allowance = np.where(moving, np.minimum(.066, 3.7 * motion), 0.)
            self.arm_lag = np.where(moving, .45 * self.arm_lag + .55 * allowance, 0.)
            lead_rad += self.arm_lag
        if self.support_guard and (approaching or self.guarded):
            lateral = self.paths[np.arange(len(self.paths)) != self.thumb, 1]
            blocked = np.abs(measured[lateral] - reference[self.n + lateral]) > .025
            if np.any(blocked & (np.abs(measured[lateral]) > .16)):
                self.guarded = True
            if np.all(np.abs(measured[lateral]) < .12):
                self.guarded = False
            if not self.guarded:
                self.recovery_ticks = 0
            if self.guarded:
                self.recovery_ticks += 1
                lateral_lead = min(lead, .045)
                if self.recovery_ticks < 10:
                    lead_rad = np.minimum(lead_rad, .012)
                    reference[:self.n] = arm
                    reference[self.n + lateral] = np.clip(
                        .78 * measured[lateral],
                        measured[lateral] - lateral_lead,
                        measured[lateral] + lateral_lead,
                    )
                else:
                    lead_rad = np.minimum(lead_rad, .032)
                    reference[self.n + lateral] = measured[lateral]
        if self.grip_axis is not None and not self.guarded:
            delta = reference[:self.n] - arm
            bound = np.minimum(lead_rad, .074)
            scale = max(1., float(np.max(np.abs(delta) / bound)))
            reference[:self.n] = arm + delta / scale
        blocked_arm = (self.arm_stalled >= 6) & ((reference[:self.n] - arm) * (self.previous[:self.n] - arm) > 0.)
        lead_rad = np.where(blocked_arm, np.minimum(lead_rad, .032), lead_rad)
        reference[:self.n] = np.clip(reference[:self.n], arm - lead_rad, arm + lead_rad)
        step = self.speed / 120.
        self.previous = _bounded_step(self.previous, reference, step, self.limits)
        return self.previous.copy()

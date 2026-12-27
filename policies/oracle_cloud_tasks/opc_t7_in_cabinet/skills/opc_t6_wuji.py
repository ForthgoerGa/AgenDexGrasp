"""Two Wuji hands supporting opposite ends of a carrier from world-frame surface samples."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, is_thumb_link,
    kinematic_tree_from_embodiment, solve_independent_dls_ik,
)

from ._motion import _finger_paths, cubic_spline_eval
from .cloud_policy import CloudFrame
from .opc_t6_xhand import _command_limits, _flared_walls


_UP = np.array([0., 0., 1.])
_HOVER, _LOW, _GRIP, _TOP = 144, 191, 244, 350
_RISE_M = .153


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(1e-9, float(np.linalg.norm(v)))


def _ramp(t: np.ndarray) -> np.ndarray:
    return t * t * (3. - 2. * t)


@dataclass(frozen=True)
class _End:
    face_m: np.ndarray
    outward: np.ndarray
    ledge_m: float
    backoff_m: float = 0.
    slope: float = 0.
    floor_gap_m: float = .009
    compact: bool = False
    rounded: bool = False
    above_foot: bool = False


def _support(points_m: np.ndarray, along_m: np.ndarray, across_m: np.ndarray) -> tuple[float, float, float, float]:
    z_m = points_m[:, 2]
    low_m, high_m = z_m.min(), z_m.max()
    height_m = high_m - low_m
    center_m = .5 * (across_m.min() + across_m.max())
    outer_m = along_m.max()
    band_m = min(.040, .32 * np.ptp(across_m))
    middle = np.abs(across_m - center_m) <= band_m
    if middle.sum() < 6:
        middle = np.ones(len(points_m), dtype=bool)
    upper = middle & (z_m > low_m + max(.034, .46 * height_m))
    if upper.any():
        front_m = along_m[upper].max()
        rim = upper & (along_m > front_m - .008)
        rim_center_m = .5 * (across_m[rim].min() + across_m[rim].max())
        margin_m = min(.012, .06 * height_m)
        edges_m = np.linspace(rim_center_m - band_m, rim_center_m + band_m, 6)
        floors = []
        for left, right in zip(edges_m[:-1], edges_m[1:]):
            strip = rim & (across_m >= left) & (across_m < right)
            if strip.any():
                floors.append(z_m[strip].min())
        if floors and outer_m - front_m < .016:
            underside_m = float(np.median(floors))
            below = middle & (z_m < underside_m - margin_m)
            opening = below & (z_m >= underside_m - .049)
            backing = opening if opening.any() else below
            if backing.any():
                gap_m = front_m - along_m[backing].max()
                if gap_m > .012 and underside_m - low_m > .034:
                    return front_m, rim_center_m, underside_m, gap_m
    level_m = low_m + .43 * height_m
    wall = middle & (np.abs(z_m - level_m) < .016)
    surface_m = along_m[wall].max() if wall.any() else outer_m
    return surface_m, center_m, level_m, 0.


def _ends(points_m: np.ndarray, bases_m: np.ndarray) -> tuple[_End, _End]:
    xy_m = points_m[:, :2].astype(float)
    low_m, high_m = np.min(points_m[:, 2]), np.max(points_m[:, 2])
    lower = points_m[:, 2] <= low_m + .42 * (high_m - low_m)
    angle = 0.
    for step in (np.pi / 90., np.pi / 1800.):
        angles = angle + step * np.arange(-23, 24)
        axes = np.stack((np.cos(angles), np.sin(angles)))
        orthogonal = np.stack((-axes[1], axes[0]))
        areas = np.ptp(xy_m @ axes, axis=0) * np.ptp(xy_m @ orthogonal, axis=0)
        angle = angles[np.argmin(areas)]
    axes = np.array([[np.cos(angle), np.sin(angle), 0.], [-np.sin(angle), np.cos(angle), 0.]])
    delta = bases_m[0] - bases_m[1]
    sides_m = points_m @ axes.T
    width_m = np.ptp(sides_m, axis=0)
    extension_m = width_m - np.ptp(sides_m[lower], axis=0)
    score = .3 * width_m + np.minimum(extension_m, .08) + .1 * abs(axes @ _unit(delta))
    axis = axes[int(np.argmax(score))]
    if axis @ delta < 0.:
        axis = -axis

    def end(outward: np.ndarray) -> _End:
        tangent = np.cross(outward, _UP)
        across_m = points_m @ tangent
        along_m = points_m @ outward
        outer_m, center_m, height_m, depth_m = _support(points_m, along_m, across_m)
        return _End(outer_m * outward + center_m * tangent + height_m * _UP, outward, float(depth_m))

    pair = end(axis), end(-axis)
    baseline = _unit(delta * [1., 1., 0.])
    if abs(pair[0].face_m[2] - pair[1].face_m[2]) > .075 and axis @ baseline < .98:
        aligned = end(baseline), end(-baseline)
        if max(e.ledge_m for e in aligned) > max(e.ledge_m for e in pair):
            return aligned
    return pair


def _wall(points_m: np.ndarray, end: _End, floor_m: float) -> _End:
    if end.ledge_m:
        return end
    along_m = points_m @ end.outward
    tangent = np.cross(end.outward, _UP)
    x_m = (points_m - end.face_m) @ tangent
    region = abs(x_m) < .044
    z_m = points_m[:, 2]
    edge_m = end.face_m @ end.outward
    level_m = max(end.face_m[2], floor_m + .022)
    foot = region & (along_m > edge_m + .013) & (z_m < level_m)
    if np.any(foot):
        raised_m = max(level_m, z_m[foot].max() + .024)
        if np.any(region & (abs(z_m - raised_m) < .007) & (abs(along_m - edge_m) < .008)):
            level_m = raised_m
    strip = region & (abs(z_m - level_m) < .006)
    if strip.sum() < 8:
        return end
    near_m = np.max(along_m[strip])
    overhang = region & (along_m >= edge_m - .004) & (z_m >= level_m + .004)
    if edge_m - near_m > .004 and np.any(overhang):
        return end
    if edge_m - near_m > .004:
        shelves = []
        for z in level_m + np.arange(0., .024, .004):
            band = region & (abs(z_m - z) < .005)
            if band.sum() < 10 or z + .009 > z_m.max():
                continue
            back = region & (abs(z_m - z - .006) < .004)
            if not back.any():
                continue
            wall_m = along_m[band].max()
            slope = abs(wall_m - along_m[back].max())
            shelves.append((slope + .10 * (z - level_m), z, wall_m))
        if shelves:
            _, level_m, edge_m = min(shelves)
        else:
            edge_m = near_m
    face_m = end.face_m + (level_m - end.face_m[2]) * _UP + (edge_m - end.face_m @ end.outward) * end.outward
    face = region & (abs(along_m - edge_m) < .002)
    flat = face & (abs(z_m - level_m) < .027)
    backoff_m = 0.
    if flat.sum() >= 16 and np.ptp(z_m[flat]) > .032 and np.ptp(x_m[flat]) > .065:
        if all(np.any(flat & (abs(x_m - x) < .009)) for x in (-.036, -.012, .012, .036)):
            backoff_m = .0015
    return _End(face_m, end.outward, 0., backoff_m)


def _align_walls(points_m: np.ndarray, ends: tuple[_End, _End]) -> tuple[_End, _End]:
    a, b = ends
    if a.ledge_m or b.ledge_m or abs(a.face_m[2] - b.face_m[2]) > .020:
        return ends
    center_m = (a.face_m + b.face_m) * .5
    band = abs(points_m[:, 2] - center_m[2]) < .022
    if band.sum() < 64 or not np.any(abs(points_m[:, 2] - center_m[2]) < .007):
        return ends
    local_m = points_m[band] - center_m
    tangent = np.cross(a.outward, _UP)

    def profile(axis: np.ndarray, shift_m: float, dz_m: float) -> np.ndarray | None:
        lateral_m = local_m @ np.cross(axis, _UP) - shift_m
        axial_m = local_m @ axis
        squared_m2 = (local_m[:, 2] - dz_m) ** 2
        supports = []
        for pad_m in (-.038, -.013, .013, .038):
            radius_m2 = (lateral_m - pad_m) ** 2 + squared_m2
            strip = axial_m[radius_m2 < .010 ** 2]
            if len(strip) < 2:
                return None
            supports.append((strip.max(), -strip.min()))
        return np.array(supports)

    initial = profile(a.outward, 0., 0.)
    if initial is not None and np.max(np.ptp(initial, axis=0)) < .012:
        return ends
    best = ends
    best_m = .055 if initial is None else np.ptp(initial, axis=0).sum()
    for angle in np.deg2rad(np.arange(-40., 41., 5.)):
        axis = a.outward * np.cos(angle) + tangent * np.sin(angle)
        for shift_m in np.arange(-.045, .046, .015):
            for dz_m in (-.006, 0., .008):
                surfaces_m = profile(axis, shift_m, dz_m)
                if surfaces_m is None or surfaces_m.min() < .035:
                    continue
                cost_m = np.ptp(surfaces_m, axis=0).sum() + .3 * abs(shift_m) + .011 * abs(angle) + .4 * abs(dz_m)
                if cost_m < best_m:
                    best_m = cost_m
                    origin_m = center_m + np.cross(axis, _UP) * shift_m + dz_m * _UP
                    front_m, rear_m = surfaces_m.max(axis=0)
                    best = (_End(origin_m + axis * front_m, axis, 0.), _End(origin_m - axis * rear_m, -axis, 0.))
    return best


def _seat_wall(points_m: np.ndarray, end: _End) -> _End:
    if end.ledge_m:
        return end
    local_m = points_m - end.face_m
    band = local_m[abs(local_m[:, 2]) <= .010]
    if len(band) < 40:
        return end
    tangent = np.cross(end.outward, _UP)
    lateral_m = band @ tangent
    depth_m = band @ end.outward

    def depths(shift_m: float) -> np.ndarray:
        strips = [depth_m[abs(lateral_m - shift_m - x) < .009] for x in (-.037, -.013, .013, .037)]
        return np.array([strip.max() if len(strip) > 1 else -.080 for strip in strips])

    initial_m = depths(0.)
    if np.all(abs(initial_m) < .010):
        return end
    best = end
    best_cost = .047
    for shift_m in np.arange(-.042, .043, .006):
        profile_m = depths(shift_m)
        edge_m = profile_m.max()
        if not -.012 < edge_m < .012:
            continue
        gap_m = edge_m - profile_m
        if np.count_nonzero(gap_m < .012) < 3 or np.sum(gap_m < .012) <= np.sum(abs(initial_m) < .010):
            continue
        cost_m = np.minimum(gap_m, .018).sum() + .23 * abs(shift_m) + .2 * abs(edge_m)
        if cost_m < best_cost:
            best_cost = cost_m
            center_m = end.face_m + shift_m * tangent + edge_m * end.outward
            best = _End(center_m, end.outward, 0., end.backoff_m)
    return best


def _rim(points_m: np.ndarray, end: _End) -> _End | None:
    along_m = points_m @ end.outward
    edge_m = along_m.max()
    rim = points_m[along_m > edge_m - .016]
    tangent = np.cross(end.outward, _UP)
    across_m = rim @ tangent
    if len(rim) < 16 or np.ptp(across_m) < .062:
        return None
    center_m = .5 * (across_m.min() + across_m.max())
    x_m = across_m - center_m
    z_m = rim[:, 2].astype(float)
    x0_m = x_m - np.sort(x_m).mean()
    slope = np.sort(x0_m * (z_m - np.sort(z_m).mean())).sum() / np.sort(x0_m ** 2).sum()
    level_m = z_m - x_m * slope
    if np.ptp(level_m) > .026 or abs(slope) > .85:
        return None
    height_m = .5 * (level_m.min() + level_m.max())
    face_m = edge_m * end.outward + center_m * tangent + height_m * _UP
    return _End(face_m, end.outward, 0., slope=float(slope), floor_gap_m=.003)


def _supports(points_m: np.ndarray, bases_m: np.ndarray, floor_m: float) -> tuple[_End, _End]:
    a, b = _ends(points_m, bases_m)
    walls = _flared_walls(points_m, a.outward, floor_m)
    if walls is not None:
        return _End(walls[0], a.outward, 0.), _End(walls[1], b.outward, 0.)
    right, left = _rim(points_m, a), _rim(points_m, b)
    if right is not None and left is not None:
        slope = .5 * (right.slope - left.slope)
        tilted = abs(slope) > .15 and abs(right.slope + left.slope) < .15
        low = max(right.face_m[2], left.face_m[2]) < floor_m + .016
        if (tilted or low) and abs(right.face_m[2] - left.face_m[2]) < .012:
            return right, left
    levels = []
    for end in (a, b):
        along_m = points_m @ end.outward
        rim = points_m[along_m > along_m.max() - .006, 2]
        levels.append((rim.min(), rim.max()))
    if all(hi - lo < .032 for lo, hi in levels):
        centers_m = np.mean(levels, axis=1)
        underside_m = min(lo for lo, hi in levels) - floor_m
        single_hook = bool(a.ledge_m) != bool(b.ledge_m)
        low_pair = (underside_m < .016 and np.ptp(centers_m) > .012
                    and centers_m.max() < floor_m + .075)
        if (single_hook and underside_m > .006) or low_pair:
            left = a.face_m.copy()
            right = b.face_m.copy()
            left[2], right[2] = centers_m
            gap_m = .002 if low_pair else .009
            return (_End(left, a.outward, 0., floor_gap_m=gap_m),
                    _End(right, b.outward, 0., floor_gap_m=gap_m))
    walls = _wall(points_m, a, floor_m), _wall(points_m, b, floor_m)
    for end in walls:
        along_m = points_m @ end.outward
        rim = along_m > along_m.max() - .007
        if np.ptp(points_m[rim, 2]) < .032 and np.min(points_m[rim, 2]) > end.face_m[2] - .006:
            break
    else:
        walls = _align_walls(points_m, walls)
    left, right = walls
    fitted = _seat_wall(points_m, left), _seat_wall(points_m, right)
    skew_m = (fitted[0].face_m - fitted[1].face_m) @ np.cross(left.outward, _UP)
    return fitted if abs(skew_m) <= .043 else (left, right)


def _first_supports(points_m: np.ndarray, ends: tuple[_End, _End], floor_m: float) -> tuple[_End, _End]:
    if any(end.ledge_m or end.slope for end in ends):
        return ends
    tangent = np.cross(ends[0].outward, _UP)
    lateral_m = points_m @ tangent
    z_m = points_m[:, 2]
    if np.ptp(lateral_m) < .078 and z_m.max() < floor_m + .067:
        middle_m = .5 * (lateral_m.min() + lateral_m.max())
        pair = []
        for end in ends:
            height_m = np.clip(.5 * (z_m.max() - floor_m), .016, .030) + floor_m
            along_m = points_m @ end.outward
            band = abs(z_m - height_m) < .007
            if band.sum() < 12:
                return ends
            edge_m = along_m[band].max()
            patch = band & (along_m > edge_m - .012)
            if patch.sum() < 10 or np.ptp(lateral_m[patch]) < .032 or abs(edge_m - end.face_m @ end.outward) > .009:
                return ends
            face_m = edge_m * end.outward + middle_m * tangent + height_m * _UP
            pair.append(_End(face_m, end.outward, 0., end.backoff_m, floor_gap_m=.002, compact=True, rounded=True))
        return pair[0], pair[1]

    recess_m = [np.max((points_m - end.face_m) @ end.outward) for end in ends]

    def clear_base(end: _End) -> _End:
        face_m = end.face_m
        band = abs(lateral_m - face_m @ tangent) < .045
        depth_m = (points_m - face_m) @ end.outward
        foot = band & (depth_m > .006) & (z_m < face_m[2])
        if foot.sum() < 12 or np.ptp(lateral_m[foot]) < .044:
            rim = band & (depth_m > -.005)
            if (rim.sum() >= 20 and np.ptp(lateral_m[rim]) > .050
                    and z_m[rim].max() < face_m[2] - .003 and z_m[rim].max() > floor_m + .012):
                return _End(face_m + (z_m[rim].max() - face_m[2] - .004) * _UP, end.outward, 0.,
                            .001, floor_gap_m=.003)
            return end
        raised_m = z_m[foot].max() + .015
        if raised_m <= face_m[2] or raised_m > z_m.max() - .003:
            return end
        wall = band & (abs(z_m - raised_m) < .004) & (abs(depth_m) < .007)
        if wall.sum() < 10 or np.ptp(lateral_m[wall]) < .050:
            return end
        face_m = face_m + (raised_m - face_m[2]) * _UP
        return _End(face_m, end.outward, 0., max(.001, end.backoff_m), above_foot=True)

    pair = clear_base(ends[0]), clear_base(ends[1])
    if (min(recess_m) > .008 and max(recess_m) > .025 and z_m.max() < floor_m + .055
            and not all(end.above_foot for end in pair)):
        return _retry_supports(points_m, ends, floor_m)
    if any(end.above_foot or end.face_m[2] > floor_m + .030 for end in pair):
        return pair
    if not any(a.face_m[2] < min(floor_m + .016, b.face_m[2]) for a, b in zip(pair, ends)):
        return pair

    def low_rim(end: _End) -> _End:
        face_m = end.face_m - max(0., end.face_m[2] - floor_m - .018) * _UP
        return _End(face_m, end.outward, 0., end.backoff_m, floor_gap_m=.001, compact=True)

    return low_rim(pair[0]), low_rim(pair[1])


def _wall_clearance(points_m: np.ndarray, end: _End) -> tuple[float, bool]:
    local_m = points_m - end.face_m
    across_m = local_m @ np.cross(end.outward, _UP)
    strip = (abs(across_m) < .040) & (abs(local_m[:, 2]) < .040)
    projection_m = local_m @ end.outward
    face_m = projection_m[strip & (abs(local_m[:, 2]) <= .008)]
    if not face_m.size:
        return 0., False
    edge_m = max(0., face_m.max()) + .005
    protruding = strip & (projection_m > edge_m)
    foot = protruding & (local_m[:, 2] < 0.)
    clearance_m = 0. if end.above_foot else np.max(projection_m[foot], initial=edge_m) - edge_m
    return float(min(.6 * clearance_m, .0025)), bool(protruding.any())


def _retry_supports(points_m: np.ndarray, ends: tuple[_End, _End], floor_m: float) -> tuple[_End, _End]:
    axis = ends[0].outward
    tangent = np.cross(axis, _UP)
    along_m = points_m @ axis
    across_m = points_m @ tangent
    mid_m = .5 * (across_m.max() + across_m.min())
    z_m = points_m[:, 2]
    middle_m = .5 * (along_m.max() + along_m.min())
    levels_m = floor_m + np.arange(.018, min(.140, z_m.max() - floor_m + .003), .006)
    preferred_m = min(.025, .5 * (z_m.max() - floor_m))
    best_cost = np.inf
    selected = None
    for shift_m in (0., .012, -.012, .024, -.024, .036, -.036, .048, -.048):
        center_m = mid_m + shift_m
        x_m = across_m - center_m
        band = abs(x_m) < .044
        if band.sum() < 12:
            continue
        strips = abs(x_m[band, None] - np.array([-.030, -.010, .010, .030])) < .010
        axial_m = along_m[band]
        height_m = z_m[band]
        pair = []
        cost = .16 * abs(shift_m)
        for sign in (1., -1.):
            outward_m = sign * (axial_m - middle_m)
            edge_m = outward_m.max()
            best = None
            minimum = np.inf
            for level_m in levels_m:
                band_z = abs(height_m - level_m) <= .008
                profile_m = np.max(np.where(strips[band_z], outward_m[band_z, None], -.1), axis=0, initial=-.1)
                face_m = profile_m.max()
                if face_m < .03 or edge_m - face_m > .024:
                    continue
                gaps_m = face_m - profile_m
                if np.count_nonzero(gaps_m < .012) < 2:
                    continue
                score = (np.minimum(gaps_m, .016).sum() + .6 * (edge_m - face_m)
                         + .16 * abs(level_m - floor_m - preferred_m))
                if score < minimum:
                    minimum = score
                    origin_m = axis * (middle_m + sign * face_m) + center_m * tangent + level_m * _UP
                    best = _End(origin_m, sign * axis, 0., .0008, floor_gap_m=.004, compact=True)
            if best is None:
                break
            pair.append(best)
            cost += minimum
        if len(pair) == 2:
            cost += .22 * abs(pair[0].face_m[2] - pair[1].face_m[2])
            if cost < best_cost:
                selected = pair[0], pair[1]
                best_cost = cost
    if selected is not None:
        return selected

    def lower(end: _End) -> _End:
        height_m = max(floor_m + .019, end.face_m[2] - .010)
        if end.ledge_m:
            height_m = end.face_m[2] + .007
        face_m = end.face_m + (height_m - end.face_m[2]) * _UP
        return _End(face_m, end.outward, 0., max(.0008, end.backoff_m), end.slope, .004, True)

    return lower(ends[0]), lower(ends[1])


def _heights(points_m: np.ndarray, axis: np.ndarray) -> np.ndarray:
    along_m = points_m @ axis
    centered_m = along_m - .5 * (along_m.min() + along_m.max())
    weights = np.maximum(np.stack((centered_m, -centered_m)), 0.)
    numerator = np.sort(weights * points_m[:, 2]).sum(axis=1)
    return numerator / np.maximum(np.sort(weights).sum(axis=1), 1e-12)


class _Hand:
    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.body = body
        self.chain = arm_hand_chain_from_embodiment(body)
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(name) for name in self.tree.active_joint_names]
        self.arm = [body.joint_names.index(name) for name in self.chain.arm_joint_names]
        self.bounds_rad = np.array(body.joint_limits_rad)
        self.limits_rad = self.bounds_rad[self.arm]
        speed = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        caps = [3.14] * body.arm_dof + [5.] * body.hand_dof
        self.step_rad = np.array([min(cap, speed.get(name) or cap)
                                  for name, cap in zip(body.joint_names, caps, strict=True)]) / 120.
        paths = _finger_paths(body)
        fingers = body.fingertip_links
        lo, hi = self.bounds_rad[body.arm_dof:].T
        self.open_rad = np.clip(np.zeros(body.hand_dof), lo, hi)
        self.parents = {j.child: j for j in body.kinematic_joints}
        frames = self._frames(self.open_rad)
        thumb = next((i for i, tip in enumerate(fingers) if is_thumb_link(tip)), None)
        if thumb is None:
            thumb = int(np.argmin([np.linalg.norm(frames[t][:3, 3]) for t in fingers]))
        self.thumb = fingers[thumb]
        self.thumb_path = list(paths[thumb])
        self.tips = [t for i, t in enumerate(fingers) if i != thumb]
        self.paths = [p for i, p in enumerate(paths) if i != thumb]
        self.segments: dict[str, str] = {}
        for tip in self.tips:
            while self.parents[tip].parent != body.palm_link:
                parent = self.parents[tip].parent
                self.segments[parent] = tip
                tip = parent
        flex = np.where(hi > -lo, 1., -1.) * (abs(hi + lo) > .22 * (hi - lo))
        self.thumb_flex = flex[self.thumb_path]
        self.grip_rad = self.open_rad.copy()
        for path in self.paths:
            self.grip_rad[list(path)] += flex[list(path)] * np.linspace(.18, .30, len(path))
        self.grip_rad = np.clip(self.grip_rad, lo, hi)
        self.flex = np.sign(self.grip_rad - self.open_rad)
        self.pads = {link: (np.asarray(center), radius) for link, center, radius in body.link_collision_spheres
                     if link in self.tips}
        self.pad_radii_m = np.array([self.pads[t][1] if t in self.pads else .009 for t in self.tips])
        opened_m = self._pads(frames)
        bent_m = self._pads(self._frames(self.grip_rad))
        roots = []
        for tip in self.tips:
            while self.parents[tip].parent != body.palm_link:
                tip = self.parents[tip].parent
            roots.append(frames[tip][:3, 3])
        forward = _unit(np.mean(opened_m - roots, axis=0))
        lateral = _unit(np.cross(forward, np.mean(bent_m - opened_m, axis=0)))
        self.local = np.stack((np.cross(lateral, forward), lateral, forward))
        rest = bent_m @ self.local.T
        along = rest[:, 1] - rest[:, 1].mean()
        self.tilt_rad = np.arctan2(along @ rest[:, 2], along @ along)
        self.spheres = [(link, center, radius) for link, center, radius in body.link_collision_spheres
                        if self._hand_link(link)]
        arm_links = {j.child for j in body.kinematic_joints if j.name in self.chain.arm_joint_names}
        self.arm_spheres = [(link, center, radius) for link, center, radius in body.link_collision_spheres
                            if link in arm_links]

    def _clears_table(self, path: np.ndarray, floor_m: float) -> bool:
        if not self.arm_spheres:
            return True
        for tick in (_LOW, (_LOW + _GRIP) // 2, _GRIP):
            frames = self.tree.link_transforms(path[tick, self.order], self.body.base_pose_world)
            for link, center, radius in self.arm_spheres:
                z = frames[link][2]
                if z[:3] @ center + z[3] - radius < floor_m + .003:
                    return False
        return True

    def _hand_link(self, link: str) -> bool:
        while link != self.body.palm_link:
            if link not in self.parents:
                return False
            link = self.parents[link].parent
        return True

    def _frames(self, fingers_rad: np.ndarray) -> dict[str, np.ndarray]:
        q_rad = np.r_[np.zeros(self.body.arm_dof), fingers_rad]
        frames = self.tree.link_transforms(q_rad[self.order])
        inv = np.linalg.inv(frames[self.body.palm_link])
        return {k: inv @ v for k, v in frames.items()}

    def _pads(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        points = []
        for tip in self.tips:
            center = frames[tip][:3, 3]
            joint = self.parents[tip]
            if tip in self.pads:
                center = center + frames[tip][:3, :3] @ self.pads[tip][0]
            elif joint.joint_type != "fixed":
                center = center + .014 * _unit(center - frames[joint.parent][:3, 3])
            points.append(center)
        return np.stack(points)

    def _align(self, fingers_rad: np.ndarray, rotation: np.ndarray, inward: np.ndarray,
               ledge: bool, compact: bool = False) -> np.ndarray:
        if len({len(p) for p in self.paths}) != 1:
            return fingers_rad
        paths = np.array(self.paths)
        bounds = self.bounds_rad[self.body.arm_dof:]
        basis = rotation.T @ np.column_stack((inward, _UP, np.cross(inward, _UP)))
        start_m = self._pads(self._frames(fingers_rad)) @ basis
        desired_m = np.broadcast_to(np.median(start_m, axis=0), start_m.shape).copy()
        spread = .72 if compact else .92
        desired_m[:, 2] = np.mean(start_m[:, 2]) + (start_m[:, 2] - np.mean(start_m[:, 2])) * spread
        weights = np.array([1., 1.5 if ledge else .35, .35])
        for _ in range(3):
            pads_m = self._pads(self._frames(fingers_rad)) @ basis
            derivatives = []
            for column in paths.T:
                perturbed = fingers_rad.copy()
                perturbed[column] += .002
                derivatives.append((self._pads(self._frames(perturbed)) @ basis - pads_m) / .002)
            jacobian = np.stack(derivatives, axis=-1) * weights[None, :, None]
            transpose = jacobian.transpose(0, 2, 1)
            residual = ((desired_m - pads_m) * weights)[:, :, None]
            correction = transpose @ np.linalg.solve(jacobian @ transpose + .0001 * np.eye(3), residual)
            fingers_rad[paths] += np.clip(correction[:, :, 0], -.16, .16)
            fingers_rad = np.clip(fingers_rad, *bounds.T)
        return fingers_rad

    def _contact(self, end: _End, floor_m: float, pitch_deg: float, bank_deg: float) -> tuple[np.ndarray, ...]:
        inward = -end.outward
        c, s = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
        tangent = np.cross(inward, _UP)
        side = np.sign((end.face_m - self.body.base_pose_world.xyz_m) @ tangent)
        bank = np.deg2rad(bank_deg) * side + self.tilt_rad
        down = np.sin(bank) * tangent - np.cos(bank) * _UP
        forward = s * inward + c * down
        curl = c * inward - s * down
        rot = np.column_stack((curl, np.cross(forward, curl), forward)) @ self.local
        fingers_rad = self.grip_rad.copy()
        lo, hi = self.bounds_rad[self.body.arm_dof:].T
        if end.ledge_m:
            curl_deg = 84. if end.face_m[2] < floor_m + .043 else 99.
            for path in self.paths:
                flexion = [j for j in path if self.flex[j]]
                extra_rad = np.deg2rad(curl_deg - pitch_deg) - np.sum(np.abs(fingers_rad[flexion]))
                if len(flexion) >= 2:
                    distal = flexion[-2:]
                    fingers_rad[distal] += self.flex[distal] * np.clip(extra_rad, 0., 1.2) * [.70, .30]
            fingers_rad = np.clip(fingers_rad, lo, hi)
        fingers_rad = self._align(fingers_rad, rot, inward, bool(end.ledge_m), end.compact)
        if not end.ledge_m:
            proximal = [next((j for j in path if self.flex[j]), path[0]) for path in self.paths]
            depths_m = self._pads(self._frames(fingers_rad)) @ rot.T @ inward
            change = np.zeros_like(fingers_rad)
            change[proximal] = .005 * self.flex[proximal]
            moved_m = self._pads(self._frames(fingers_rad + change)) @ rot.T @ inward
            slope = (moved_m - depths_m) / .005
            error_m = np.max(depths_m) - depths_m
            correction = np.divide(error_m, slope, out=np.zeros_like(slope), where=abs(slope) > .01)
            fingers_rad[proximal] += self.flex[proximal] * np.clip(correction, -.18, .18)
            fingers_rad = np.clip(fingers_rad, lo, hi)
        frames = self._frames(fingers_rad)
        tips_m = self._pads(frames) @ rot.T
        if not end.ledge_m and (bank_deg == 0. or end.slope):
            lateral_m = tips_m @ tangent
            centered_m = lateral_m - lateral_m.mean()
            tilt = np.clip(np.arctan2(centered_m @ tips_m[:, 2], centered_m @ centered_m), -.27, .27)
            tilt += np.arctan(end.slope)
            skew = np.outer(tangent, _UP) - np.outer(_UP, tangent)
            rot = (np.eye(3) + np.sin(tilt) * skew + (1. - np.cos(tilt)) * (skew @ skew)) @ rot
            tips_m = self._pads(frames) @ rot.T
        if self.spheres:
            points_m = np.stack([frames[k][:3, :3] @ v + frames[k][:3, 3] for k, v, _ in self.spheres]) @ rot.T
            radii_m = np.array([r for _, _, r in self.spheres])
        else:
            points_m = np.vstack((tips_m, np.zeros(3)))
            radii_m = np.array([.009] * len(tips_m) + [.03])
        xy_m = end.face_m[:2] - np.mean(tips_m @ tangent) * tangent[:2]
        vertical_m = radii_m.copy()
        horizontal_m = radii_m.copy()
        for idx, (link, _, radius_m) in enumerate(self.spheres):
            if link in self.segments and radius_m > .016:
                axis = rot @ _unit(frames[self.segments[link]][:3, 3] - frames[link][:3, 3])
                vertical_m[idx] = .011 + (radius_m - .011) * abs(axis[2])
                horizontal_m[idx] = .011 + (radius_m - .011) * abs(axis @ inward)
        min_z_m = floor_m + (.004 if end.ledge_m else end.floor_gap_m) - np.min(points_m[:, 2] - vertical_m)
        min_z_m = max(min_z_m, floor_m + .001 - np.min(points_m[:, 2] - radii_m))
        front_m = points_m @ inward + horizontal_m
        if end.ledge_m:
            depth_m = min(.040, end.ledge_m - .003)
            ideal_m = depth_m - front_m.max()
            crossing = front_m + ideal_m > 0.
            top_m = points_m[:, 2] + vertical_m
            low_pad_m = max(np.max(tips_m[:, 2] + self.pad_radii_m) + .004, np.max(top_m[crossing]) + .003)
            z_m = max(min_z_m, end.face_m[2] - min(low_pad_m, np.max(tips_m[:, 2]) + .035))
            below = z_m + top_m < end.face_m[2] - .001
            advance_m = max(.0015 - front_m.max(), np.min(below * depth_m - front_m))
        else:
            z_m = max(min_z_m, end.face_m[2] - np.median(tips_m[:, 2]))
            pad_face_m = tips_m @ inward + np.minimum(self.pad_radii_m, .009)
            advance_m = min(.0045 - pad_face_m.max(), .009 - front_m.max()) - end.backoff_m
        palm_m = np.r_[xy_m, z_m] + advance_m * inward
        return palm_m, rot, fingers_rad

    def _fit_pads(self, fingers_rad: np.ndarray, xyz_m: np.ndarray, rotation: np.ndarray,
                  end: _End, points_m: np.ndarray) -> np.ndarray:
        if end.ledge_m or len({len(path) for path in self.paths}) != 1:
            return fingers_rad
        tangent = np.cross(end.outward, _UP)
        pads_m = self._pads(self._frames(fingers_rad)) @ rotation.T + xyz_m
        offsets_m = points_m[None, :, :] - pads_m[:, None, :]
        lateral_m = offsets_m @ tangent
        distance_m2 = lateral_m ** 2 + offsets_m[:, :, 2] ** 2
        radius_m = np.minimum(self.pad_radii_m, .009)
        overlap_m2 = radius_m[:, None] ** 2 - distance_m2
        depth_m = offsets_m @ -end.outward
        surface = (overlap_m2 > 0.) & (depth_m > -.012) & (depth_m < .033)
        entry_m = depth_m - np.sqrt(np.maximum(overlap_m2, 0.))
        gap_m = np.min(np.where(surface, entry_m, np.inf), axis=1)
        travel_m = np.where((surface.sum(axis=1) >= 3) & (gap_m > .001), np.minimum(gap_m + .002, .015), 0.)
        lateral_shift_m = np.zeros(len(pads_m))
        across_m = pads_m @ tangent
        for i in np.flatnonzero(gap_m > .007):
            reach = ((abs(offsets_m[i, :, 2]) < .007) & (depth_m[i] > -.003)
                     & (depth_m[i] < .016) & (abs(lateral_m[i]) < .024))
            if np.count_nonzero(reach) < 3:
                continue
            shifts_m = lateral_m[i, reach]
            if shifts_m.min() <= 0. <= shifts_m.max():
                continue
            direction = np.sign(shifts_m.min())
            spacing_m = direction * (across_m + lateral_shift_m - across_m[i])
            available_m = np.min(spacing_m[spacing_m > 0.], initial=.04)
            margin_m = .70 * (radius_m[i] + np.max(radius_m))
            shift_m = direction * np.clip(available_m - margin_m, 0., min(.015, np.min(abs(shifts_m)) + .003))
            local = reach & (abs(lateral_m[i] - shift_m) < radius_m[i])
            if np.any(local):
                lateral_shift_m[i] = shift_m
                travel_m[i] = np.clip(np.min(depth_m[i, local]) - .005, 0., .009)
                if end.rounded:
                    overlap_m2 = radius_m[i] ** 2 - (lateral_m[i] - shift_m) ** 2 - offsets_m[i, :, 2] ** 2
                    contact = local & (overlap_m2 > 0.)
                    if contact.any():
                        entry_m = depth_m[i, contact] - np.sqrt(overlap_m2[contact])
                        travel_m[i] = np.clip(entry_m.min() + .003, 0., .012)
        if not np.any(travel_m) and not np.any(lateral_shift_m):
            return fingers_rad
        target_m = pads_m - travel_m[:, None] * end.outward + lateral_shift_m[:, None] * tangent
        indices = np.asarray(self.paths)
        bounds = self.bounds_rad[self.body.arm_dof:]
        row = fingers_rad.copy()
        for _ in range(4):
            current_m = self._pads(self._frames(row)) @ rotation.T + xyz_m
            derivatives = []
            for column in indices.T:
                probe = row.copy()
                probe[column] += .002
                shifted_m = self._pads(self._frames(probe)) @ rotation.T + xyz_m
                derivatives.append((shifted_m - current_m) / .002)
            jac = np.stack(derivatives, axis=-1)
            dual = jac.transpose(0, 2, 1)
            displacement_m = (target_m - current_m)[:, :, None]
            update = dual @ np.linalg.solve(jac @ dual + .00008 * np.eye(3), displacement_m)
            row[indices] += np.clip(update[:, :, 0], -.10, .10)
            row = np.clip(row, *bounds.T)
            row = np.clip(row, fingers_rad - .23, fingers_rad + .23)
        corrected_m = self._pads(self._frames(row)) @ rotation.T + xyz_m
        delta_m = corrected_m - pads_m
        distances_m = np.linalg.norm(points_m[None, :, :] - corrected_m[:, None, :], axis=2)
        improved = distances_m.min(axis=1) < np.linalg.norm(offsets_m, axis=2).min(axis=1) - .0005
        along_m = delta_m @ end.outward
        normal_ok = np.where(lateral_shift_m != 0., along_m <= .002, along_m < 0.)
        good = (improved & (abs(delta_m[:, 2]) < .005) & normal_ok
                & (abs(delta_m @ tangent - lateral_shift_m) < .004))
        row[indices[~good]] = fingers_rad[indices[~good]]
        return row

    def _brace_thumb(self, grip: np.ndarray, palm_m: np.ndarray, rotation: np.ndarray,
                     end: _End, points_m: np.ndarray) -> np.ndarray:
        if end.ledge_m or not self.thumb_path:
            return grip
        above = points_m[points_m[:, 2] > end.face_m[2] + .012]
        if not len(above):
            return grip
        best = grip
        distance_m = np.inf
        for angle_rad in (0., .12, .24, .36, .48):
            probe = grip.copy()
            probe[self.thumb_path] += angle_rad * self.thumb_flex
            probe = np.clip(probe, *self.bounds_rad[self.body.arm_dof:].T)
            frame = self._frames(probe)[self.thumb]
            tip_m = palm_m + rotation @ frame[:3, 3]
            local = above - tip_m
            gap_m = np.linalg.norm(local, axis=1).min()
            if gap_m < .009 or (tip_m - end.face_m) @ end.outward < .003:
                break
            if gap_m < distance_m:
                distance_m = gap_m
                best = probe
        return best if distance_m < .021 else grip

    def _solve(self, seeds: np.ndarray, xyz_m: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = solve_independent_dls_ik(self.chain, seeds, xyz_m, rot, self.body.base_pose_world,
                                     joint_limits_rad=self.limits_rad, limit_margin_rad=.001, max_iters=45, tol=1e-6)
        p, r = forward_kinematics(self.chain, q, self.body.base_pose_world)
        error_m = np.linalg.norm(p - xyz_m, axis=1) + .16 * np.linalg.norm(r - rot, axis=(1, 2))
        return q, error_m

    def plan(self, start: np.ndarray, end: _End, floor_m: float, points_m: np.ndarray) -> np.ndarray | None:
        angles = ((14., 0.), (24., 0.), (36., 0.), (6., 0.), (46., 0.), (20., 16.), (36., 16.))
        poses = [self._contact(end, floor_m, pitch, bank) for pitch, bank in angles]
        xyz_m, rotations, grips = map(np.stack, zip(*poses))
        arm_start = start[self.arm]
        seeds = [arm_start]
        if self.body.arm_dof == 7:
            dx, dy, _ = end.face_m - self.body.base_pose_world.xyz_m
            yaw = np.arctan2(dy, dx)
            for a in (yaw, yaw - .65, yaw + .65):
                seeds.extend(([a, .35, 0., 1.25, 0., .9, 0.], [a, 1.8, 0., -1.3, 0., 2., 0.]))
        count = len(seeds)
        seat_cost = np.zeros(len(poses))
        if end.ledge_m:
            for index, (xyz, rot, grip) in enumerate(poses):
                pads = self._pads(self._frames(grip)) @ rot.T + xyz
                behind_m = (end.face_m - pads) @ end.outward
                seat_cost[index] = 75. * max(0., min(.022, end.ledge_m * .5) - np.median(behind_m))
        xyz_m = xyz_m.repeat(count, axis=0)
        rotations = rotations.repeat(count, axis=0)
        contact, err = self._solve(np.tile(seeds, (len(poses), 1)), xyz_m, rotations)
        offset_m = (.053 if end.ledge_m else .032) * end.outward
        low, e1 = self._solve(contact, xyz_m + offset_m, rotations)
        hover, e2 = self._solve(low, xyz_m + offset_m + .107 * _UP, rotations)
        top, e3 = self._solve(contact, xyz_m + _RISE_M * _UP, rotations)
        travel = np.stack([hover - arm_start, low - hover, contact - low, top - contact], axis=1)
        durations = np.diff([0, _HOVER, _LOW, _GRIP, _TOP])
        speeds = np.abs(travel) / self.step_rad[self.arm] / durations[None, :, None]
        errors = np.maximum.reduce((err, e1, e2, e3))
        costs = 400. * errors + np.max(speeds, axis=(1, 2)) + .06 * np.linalg.norm(travel, axis=(1, 2))
        costs += 4. * np.maximum(0., 1.5 * np.max(speeds, axis=(1, 2)) - 1.)
        preferred = 14. if end.ledge_m else 24.
        costs += np.repeat(seat_cost + [bank / 20. + abs(pitch - preferred) / 28.
                                        for pitch, bank in angles], count)
        for i in np.argsort(costs):
            if errors[i] > .003 or np.max(speeds[i]) > .98:
                continue
            pose = xyz_m[i]
            rot = rotations[i]
            path = np.tile(start, (_TOP + 1, 1))
            t = _ramp(np.linspace(0., 1., _HOVER + 1))[:, None]
            path[:_HOVER + 1, self.arm] = arm_start + t * (hover[i] - arm_start)
            path[:, self.body.arm_dof:] = grips[i // count]
            path[:_HOVER + 1, self.body.arm_dof:] = start[self.body.arm_dof:] + t * (
                grips[i // count] - start[self.body.arm_dof:])
            approach = path[:_HOVER + 1:8]
            palm_m, orientation = forward_kinematics(self.chain, approach[:, self.arm], self.body.base_pose_world)
            pads_m = self._pads(self._frames(grips[i // count]))
            actual_m = palm_m[:, None, :] + pads_m @ orientation.transpose(0, 2, 1)
            if np.min(actual_m[:, :, 2]) < floor_m + .011:
                continue
            hand_slice = slice(self.body.arm_dof, None)
            flex = .052 * self.flex
            tip_joints = [p[-1] for p in self.paths]
            flex[tip_joints] = 0.
            if not end.ledge_m:
                phase = _ramp(np.clip((np.arange(_GRIP + 1) - _LOW) / (_GRIP - _LOW), 0., 1.))
                taper = np.minimum(1., np.arange(_GRIP + 1) / _HOVER) * (1. - phase)
                path[:_GRIP + 1, hand_slice] = np.clip(path[:_GRIP + 1, hand_slice] - taper[:, None] * flex,
                                                       *self.bounds_rad[hand_slice].T)
            grip = grips[i // count]
            fitted = self._fit_pads(grip, pose, rot, end, points_m)
            fitted = self._brace_thumb(fitted, pose, rot, end, points_m)
            if np.any(fitted != grip):
                phase = _ramp(np.clip((np.arange(_TOP + 1) - _LOW) / (_GRIP - _LOW), 0., 1.))
                path[:, hand_slice] += phase[:, None] * (fitted - grip)
            knots = np.linspace(0., 1., 9)
            positions = (pose + offset_m + .107 * _UP, pose + offset_m, pose, pose + _RISE_M * _UP)
            times = (_HOVER, _LOW, _GRIP, _TOP)
            joints = (hover[i], low[i], contact[i], top[i])
            for j in range(3):
                a, b = times[j:j + 2]
                seed = joints[j] + knots[:, None] * (joints[j + 1] - joints[j])
                target_m = positions[j] + knots[:, None] * (positions[j + 1] - positions[j])
                q, error = self._solve(seed, target_m, rot)
                if error.max() > .002:
                    break
                path[a:b + 1, self.arm] = cubic_spline_eval(knots, q, _ramp(np.linspace(0., 1., b - a + 1)))
            else:
                contact_steps = np.diff(path[_HOVER:, self.arm], axis=0)
                if np.any(abs(contact_steps) > self.step_rad[self.arm]):
                    continue
                if self._clears_table(path, floor_m):
                    return path
        return None


class Candidate:

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 2 or any(b.hand_dof != 20 or len(b.fingertip_links) != 5 for b in bodies):
            raise ValueError("T6 requires two calibrated Wuji hands")
        self.hands = tuple(_Hand(body) for body in bodies)
        self.bases_m = np.array([b.base_pose_world.xyz_m for b in bodies])
        self.split = len(bodies[0].joint_names)
        self.bounds = _command_limits(bodies)
        self.step_rad = np.concatenate([h.step_rad for h in self.hands])
        self.trim_m = np.zeros((2, 2))
        self.bias_rad = np.zeros_like(self.step_rad)
        self.paths: list[np.ndarray] = []
        self.delay = 0
        self.probe_m = 0.
        self.touch_rad = np.zeros_like(self.step_rad)
        self.retry = False
        self.release: tuple[int, np.ndarray, np.ndarray] | None = None

    def begin_retry(self, index: int) -> None:
        if type(index) is not int or index < 1:
            raise ValueError("expected a positive retry index")
        self.retry = True

    def _start(self, frame: CloudFrame) -> None:
        self.previous = np.clip(frame.q_rad, *self.bounds.T)
        xyz = frame.targets_m[0]
        points = xyz[np.lexsort(xyz.T)]
        table = frame.environment_m[:, 2]
        near = table[table <= np.median(points[:, 2]) + .003]
        floor_m = float(np.min(points[:, 2]))
        if len(near):
            levels, counts = np.unique(np.round(near, 3), return_counts=True)
            floor_m = float(levels[counts >= .35 * counts.max()].max())
        self.stalls = 0
        self.release = None
        self.trim_m.fill(0.)
        self.bias_rad.fill(0.)
        self.delay = 0
        self.probe_m = 0.
        self.peak_m = 0.
        self.relief_m = 0.
        self.catch_m = np.zeros(2)
        self.best_relative_m = np.zeros(2)
        self.pressure_m = np.zeros(2)
        self.extension_m = 0.
        self.overloaded = False
        self.touch_rad.fill(0.)
        self.paths = []
        ends = _supports(points, self.bases_m, floor_m)
        self.ends = ends
        self.seating_rad = np.zeros_like(self.step_rad)
        self.balance_m = np.zeros(2)
        for pair in self._alternatives(points, ends, floor_m):
            paths = []
            walls = not any(end.ledge_m for end in pair)
            for hand, end, initial in zip(self.hands, pair, np.split(self.previous, [self.split])):
                if walls and _wall_clearance(points, end)[1]:
                    end = replace(end, backoff_m=end.backoff_m + .002)
                path = hand.plan(initial, end, floor_m, points)
                if path is None:
                    break
                paths.append(path)
            if len(paths) == 2:
                self.ends = pair
                self.paths = paths
                break
        self.initial_m = _heights(points, self.ends[0].outward)
        self.wall_clearance_m = np.zeros(2)
        self.guard_fingers = False
        if not any(end.ledge_m for end in self.ends):
            for i, end in enumerate(self.ends):
                clearance_m, protruding = _wall_clearance(points, end)
                self.wall_clearance_m[i] = clearance_m
                self.guard_fingers |= protruding
        along = points @ self.ends[0].outward
        self.origin_m = .5 * (along.min() + along.max())
        self.clear_tick: int | None = None
        self.clearance_m = [np.clip(np.max((points - end.face_m) @ end.outward) + .026, .026, .065)
                            for end in self.ends]

    def _alternatives(self, points_m: np.ndarray, ends: tuple[_End, _End],
                      floor_m: float) -> Iterator[tuple[_End, _End]]:
        if self.retry:
            yield _retry_supports(points_m, ends, floor_m)
        else:
            first = _first_supports(points_m, ends, floor_m)
            if any(a is not b for a, b in zip(first, ends)):
                yield first
        yield ends
        tangent = np.cross(ends[0].outward, _UP)
        center_m = .5 * (ends[0].face_m + ends[1].face_m)
        toward = np.sign((self.bases_m.mean(axis=0) - center_m) @ tangent)
        for shift_m in (.018, .036, -.018):
            delta_m = (toward or 1.) * shift_m * tangent
            candidates = []
            for end in ends:
                rise_m = end.slope * (delta_m @ np.cross(end.outward, _UP))
                face_m = end.face_m + delta_m + rise_m * _UP
                offset_m = points_m - face_m
                region = (abs(offset_m @ end.outward) < .010) & (abs(offset_m[:, 2]) < .018)
                span_m = offset_m[region] @ tangent
                if len(span_m) < 4 or span_m.min() > -.022 or span_m.max() < .022:
                    break
                candidates.append(_End(face_m, end.outward, end.ledge_m, end.backoff_m, end.slope,
                                       end.floor_gap_m, end.compact))
            if len(candidates) == 2:
                yield candidates[0], candidates[1]

    def _grip_delay(self, frame: CloudFrame) -> None:
        if not _GRIP < frame.tick <= _GRIP + 32 or any(end.ledge_m for end in self.ends):
            return
        height_m = _heights(frame.targets_m[0], self.ends[0].outward) - self.initial_m
        lag = np.split(abs(frame.q_rad - self.previous), [self.split])
        lag_rad = max(np.max(d[h.body.arm_dof:]) for d, h in zip(lag, self.hands))
        closing = (frame.tick - self.delay >= _GRIP + 12 and np.max(height_m) < .002 and lag_rad < .016)
        if (not self.retry and all(end.rounded for end in self.ends) and np.max(height_m) < .002
                and .016 <= lag_rad < .044 and self.delay < 7):
            pressure = [np.sort([np.max(row[hand.body.arm_dof:][list(path)]) for path in hand.paths])[-2]
                        for hand, row in zip(self.hands, lag)]
            if min(pressure) < .016:
                self.delay += 1
        if self.retry and frame.tick - self.delay >= _GRIP + 20 and height_m.max() < .003 and lag_rad < .030:
            closing = True
        if closing and self.delay < (18 if self.retry else 7):
            self.delay += 1
        self.probe_m += np.clip((.003 if closing else 0.) - self.probe_m, -.0003, .0003)

    def _unblock(self, frame: CloudFrame, goals: list[np.ndarray]) -> None:
        for i, (hand, measured, prior, goal) in enumerate(zip(self.hands, np.split(frame.q_rad, [self.split]),
                                                             np.split(self.previous, [self.split]), goals)):
            first = hand.body.arm_dof
            start = 0 if i == 0 else self.split
            bias = self.bias_rad[start + first:start + len(goal)]
            error = measured[first:] - prior[first:]
            desired = np.sign(error) * np.clip(abs(error) - .055, 0., .115)
            bias += np.clip(desired - bias, -.010, .010)
            goal[first:] += bias
            if self.guard_fingers:
                goal[first:] = measured[first:] + np.clip(goal[first:] - measured[first:], -.034, .034)
            if np.max(abs(error)) > .055:
                self.trim_m[i, 0] = max(-.006, self.trim_m[i, 0] - .0008)
            else:
                self.trim_m[i, 0] = min(0., self.trim_m[i, 0] + .00025)
            if self.trim_m[i, 0] < 0.:
                command = goal[hand.arm]
                xyz, rot = forward_kinematics(hand.chain, command, hand.body.base_pose_world)
                target = xyz - self.trim_m[i, 0] * self.ends[i].outward
                changed, err = hand._solve(command[None], target[None], rot)
                if err[0] < .001:
                    goal[hand.arm] = changed[0]

    def _seat(self, hand: _Hand, goal: np.ndarray, measured: np.ndarray,
              start: int, progress: float) -> float:
        first = hand.body.arm_dof
        local = self.bias_rad[start + first:start + len(goal)]
        proximal = np.array([path[:2] for path in hand.paths], dtype=int).ravel()
        error_rad = measured[first:] - goal[first:]
        excess_rad = np.sign(error_rad) * np.maximum(abs(error_rad) - .035, 0.)
        desired_rad = np.zeros_like(local)
        desired_rad[proximal] = (1. - progress) * np.clip(.78 * excess_rad[proximal], -.095, .095)
        local += np.clip(.28 * (desired_rad - local), -.006, .006)
        goal[first:] += local
        return float(np.max(abs(excess_rad[proximal]), initial=0.)) * (1. - progress)

    def _contact_search(self, hand: _Hand, goal: np.ndarray, measured: np.ndarray, prior: np.ndarray,
                        start: int, rise_m: float, lift_m: float) -> None:
        first = hand.body.arm_dof
        trim = self.touch_rad[start + first:start + len(goal)]
        peak_rad = np.max(abs(prior[first:] - measured[first:]))
        if .016 < peak_rad < .065 and .001 < lift_m < .042 and lift_m - rise_m > .004:
            for path in hand.paths:
                joints = np.asarray(path)
                lag_rad = np.max(abs(prior[first + joints] - measured[first + joints]))
                proximal = next((j for j in path if hand.flex[j]), None)
                if proximal is None:
                    continue
                if lag_rad < .012:
                    trim[proximal] += hand.flex[proximal] * .0025
                elif lag_rad > .046:
                    trim[proximal] *= .84
            np.clip(trim, -.055, .055, out=trim)
        goal[first:] += trim

    def _close_wall(self, hand: _Hand, goal: np.ndarray, measured: np.ndarray, prior: np.ndarray,
                    start: int, tick: int, rise_m: float, slip_m: float, compact: bool) -> None:
        first = hand.body.arm_dof
        extra = self.seating_rad[start + first:start + len(goal)]
        deflection = prior[first:] - measured[first:]
        peak_rad = np.max(abs(deflection))
        seating = _GRIP - 6 <= tick <= _GRIP + 24 and rise_m < .004 and .003 < peak_rad < .040
        partial = (compact and _GRIP - 6 <= tick <= _GRIP + 32 and rise_m < .015
                   and .014 < peak_rad < .065 and (tick < _GRIP or slip_m > .001))
        slipping = compact and rise_m > .015 and slip_m > .005 and .025 < peak_rad < .095
        if seating or partial or slipping:
            for path in hand.paths:
                index = next((j for j in path if hand.flex[j]), None)
                if index is None:
                    continue
                pressure = np.max(abs(deflection[list(path)]))
                if (partial and pressure < .012) or (slipping and pressure < .016):
                    extra[index] += .004 * hand.flex[index]
                elif seating and pressure < .021 and (tick < _GRIP or slip_m > .001):
                    extra[index] += .0025 * hand.flex[index]
            limit_rad = .11 if slipping else .075 if compact else .042
            np.clip(extra, -limit_rad, limit_rad, out=extra)
        if peak_rad > .065 and not slipping:
            extra *= .84
        goal[first:] += extra

    def _jammed(self, frame: CloudFrame, contact: list[float], rise_m: np.ndarray) -> bool:
        if self.retry or any(end.ledge_m for end in self.ends) or frame.tick > _GRIP + 22:
            return False
        if min(contact) < .055 or rise_m.max() > .004 or self.peak_m > .006:
            return False
        for hand, end, measured, prior in zip(self.hands, self.ends, np.split(frame.q_rad, [self.split]),
                                              np.split(self.previous, [self.split])):
            rows = np.stack((measured[hand.arm], prior[hand.arm]))
            palms_m, _ = forward_kinematics(hand.chain, rows, hand.body.base_pose_world)
            if (palms_m[0] - palms_m[1]) @ end.outward < .001:
                return False
        return True

    def _feedback(self, frame: CloudFrame, goals: list[np.ndarray]) -> None:
        rise_m = _heights(frame.targets_m[0], self.ends[0].outward) - self.initial_m
        level_m = np.clip(.7 * (rise_m.mean() - rise_m), -.012, .012)
        self.peak_m = max(self.peak_m, float(rise_m.mean()))
        drop_m = self.peak_m - rise_m.mean()
        along = frame.targets_m[0] @ self.ends[0].outward
        offset_m = .5 * (along.min() + along.max()) - self.origin_m
        follow_m = np.clip(.68 * offset_m, -.009, .009) * self.ends[0].outward
        measured_rows = np.split(frame.q_rad, [self.split])
        prior_rows = np.split(self.previous, [self.split])
        contact = []
        for hand, measured, previous in zip(self.hands, measured_rows, prior_rows):
            lag = abs(previous - measured)[hand.body.arm_dof:]
            contact.append(np.sort([np.max(lag[list(path)]) for path in hand.paths])[-2])
        jammed = self._jammed(frame, contact, rise_m)
        walls = not any(end.ledge_m for end in self.ends)
        if walls:
            lag_rad = np.array([np.max(abs(prior[hand.body.arm_dof:] - measured[hand.body.arm_dof:]))
                                for hand, measured, prior in zip(self.hands, measured_rows, prior_rows)])
            if frame.tick <= _GRIP + 4 and (not self.retry or self.guard_fingers) and lag_rad.max() > .065:
                self.overloaded = True
            if self.overloaded:
                ceiling_m = .007 if self.peak_m < .008 else .002
                relief_m = np.clip(.11 * (lag_rad - .045), 0., ceiling_m)
                if lag_rad.min() > .035:
                    relief_m = np.maximum(relief_m, min(.002, relief_m.max()))
                self.pressure_m += np.clip(relief_m - self.pressure_m, -.00007, .00065)
            phase = np.clip((frame.tick - self.delay - _GRIP) / (_TOP - _GRIP), 0., 1.)
            deficit_m = _RISE_M * _ramp(phase) - rise_m.mean()
            if (not self.retry and rise_m.min() > .015 and drop_m < .008
                    and deficit_m > .040 and phase > .60):
                self.extension_m += np.clip(deficit_m - .030 - self.extension_m, 0., .0012)
                self.extension_m = min(.037, self.extension_m)
        self.relief_m += np.clip((.004 if jammed else 0.) - self.relief_m, -.00012, .00045)
        options_m = self.extension_m * np.array([1., .7, .4, 0.]) if self.extension_m else np.zeros(1)
        reachable = np.ones(len(options_m), dtype=bool)
        adjusted = []
        for i, (hand, measured, goal) in enumerate(zip(self.hands, measured_rows, goals)):
            inward = -self.ends[i].outward
            command = goal[hand.arm]
            prior = prior_rows[i]
            q = np.stack((measured[hand.arm], command, self.paths[i][_GRIP, hand.arm], prior[hand.arm]))
            (actual, target, grip, prior_m), rot = forward_kinematics(hand.chain, q, hand.body.base_pose_world)
            deflection_m = (prior_m - actual) @ inward
            lag_rad = np.max((goal - measured)[hand.body.arm_dof:] * hand.flex)
            slip_m = actual[2] - grip[2] - rise_m[i]
            if frame.tick >= _GRIP:
                self.best_relative_m[i] = max(self.best_relative_m[i], -slip_m)
            loss_m = self.best_relative_m[i] + slip_m
            slack_m = .009 if self.ends[i].ledge_m else .003
            preload_m = np.clip(.45 * (slip_m - slack_m), 0., .006)
            if self.ends[i].ledge_m:
                reserve_m = max(0., self.ends[i].ledge_m - .041)
                preload_m = min(preload_m, reserve_m)
                relief_m = max(0., deflection_m - .006, .055 * (lag_rad - .075))
            else:
                bias_m = .0008 if self.retry else 0.
                preload_m = min(.006, preload_m + self.probe_m + bias_m)
                resistance = np.clip((lag_rad - .030) / .055, 0., 1.)
                preload_m *= 1. - resistance
                relief_m = max(0., deflection_m - .006, .055 * (lag_rad - .085))
            progress = np.clip((target[2] - grip[2] - .004) / .016, 0., 1.)
            blocked_rad = self._seat(hand, goal, measured, 0 if i == 0 else self.split, progress)
            recession_m = min(.0035, .085 * blocked_rad)
            relief_m = max(relief_m, recession_m)
            if not self.ends[i].ledge_m:
                start = 0 if i == 0 else self.split
                self._contact_search(hand, goal, measured, prior, start, rise_m[i], actual[2] - grip[2])
                slipping_guard = self.guard_fingers and self.peak_m > .080 and drop_m > .002
                compact = (self.ends[i].compact or slipping_guard) and not self.retry
                self._close_wall(hand, goal, measured, prior, start, frame.tick, rise_m[i], slip_m, compact)
            recover_m = 0.
            tracked_rad = np.max(abs(prior[hand.body.arm_dof:] - measured[hand.body.arm_dof:]))
            if not self.ends[i].ledge_m and tracked_rad < .075 and deflection_m < .005:
                if self.peak_m > .012 and rise_m.mean() > .005:
                    slip_loss_m = max(drop_m, loss_m) if walls else drop_m
                    recover_m = np.clip(.65 * (slip_loss_m - .002), 0., .0035)
                elif self.peak_m < .003 and .002 < slip_m < .027 and tracked_rad < .025:
                    recover_m = np.clip(.85 * (slip_m - .002), 0., .005)
            self.catch_m[i] += np.clip(recover_m - self.catch_m[i], -.0002, .0005)
            extra_m = self.catch_m[i] if self.peak_m > .012 else 0.
            press_m = np.clip(preload_m + self.catch_m[i] - relief_m, -.010, .006 + extra_m)
            seek_m = 0.
            if (not self.ends[i].ledge_m and _GRIP - 6 <= frame.tick <= _GRIP + 32
                    and self.peak_m < .009 and tracked_rad < .027 and deflection_m < .003):
                missing = np.clip((.014 - contact[i]) / .010, 0., 1.)
                opposite = np.clip((contact[1 - i] - .014) / .013, 0., 1.)
                seek_m = .004 * missing * opposite
            self.balance_m[i] += np.clip(seek_m - self.balance_m[i], -.00020, .00045)
            press_m = min(.006 + extra_m, press_m + self.balance_m[i])
            if self.relief_m:
                press_m = min(press_m, -self.relief_m - recession_m)
            if walls and self.ends[i].rounded:
                if tracked_rad < .045:
                    press_m = min(.008, press_m + .0025)
                elif rise_m[i] > .015:
                    grip_m = np.clip(.16 * (.095 - tracked_rad), 0., .005)
                    press_m = min(.009, press_m + grip_m)
            if walls and not self.retry and self.ends[i].compact and not self.ends[i].rounded:
                if self.peak_m < .010 and tracked_rad < .040:
                    press_m = min(.006, press_m + .003)
            if self.pressure_m[i] > 0.:
                press_m = min(press_m, -self.pressure_m[i])
                distal = hand.body.arm_dof + np.array([path[-2:] for path in hand.paths]).ravel()
                error_rad = goal[distal] - measured[distal]
                excess_rad = np.clip(error_rad - np.clip(error_rad, -.055, .055), -.045, .045)
                goal[distal] -= excess_rad
            carrying = self.peak_m >= .008
            if self.guard_fingers and carrying:
                press_m = min(press_m, .0035 + .5 * self.catch_m[i])
            correction = np.array([press_m + follow_m @ inward, level_m[i]])
            if self.guard_fingers:
                if not carrying and self.wall_clearance_m[i]:
                    correction[0] = min(correction[0], -self.wall_clearance_m[i])
                first = hand.body.arm_dof
                error_rad = goal[first:] - measured[first:]
                limit_rad = .043 if carrying else .034
                goal[first:] = measured[first:] + np.clip(error_rad, -limit_rad, limit_rad)
            change_m = .12 * (correction - self.trim_m[i])
            if recession_m or self.pressure_m[i]:
                change_m[0] = .32 * (correction[0] - self.trim_m[i, 0])
            if (recover_m > 0. or seek_m > 0.) and not recession_m:
                change_m[0] = .26 * (correction[0] - self.trim_m[i, 0])
            release_m = .00055 if recession_m or self.pressure_m[i] else .00025
            self.trim_m[i] += np.clip(change_m, [-release_m, -.00025],
                                      [.00055 if recover_m or seek_m else .00025, .00025])
            adjust_m = self.trim_m[i, 0] * inward + self.trim_m[i, 1] * _UP
            if self.extension_m or np.linalg.norm(adjust_m) > .0001:
                targets_m = target + adjust_m + options_m[:, None] * _UP
                seeds = np.tile(command, (len(options_m), 1))
                changed, err = hand._solve(seeds, targets_m, rot[1])
                if self.extension_m:
                    reachable &= err < .001
                    adjusted.append((goal, hand, changed))
                elif err[0] < .001:
                    goal[hand.arm] = changed[0]
        if adjusted and reachable.any():
            chosen = int(np.argmax(reachable))
            for goal, hand, joints in adjusted:
                goal[hand.arm] = joints[chosen]

    def _missed_wall(self, frame: CloudFrame) -> bool:
        if self.retry or frame.tick < _GRIP + 20 or any(end.ledge_m for end in self.ends):
            return False
        if self.peak_m > .010:
            return False
        points_m = frame.targets_m[0]
        rise_m = _heights(points_m, self.ends[0].outward) - self.initial_m
        if np.max(rise_m) > .005:
            return False
        for hand, row, prior in zip(self.hands, np.split(frame.q_rad, [self.split]),
                                    np.split(self.previous, [self.split])):
            lag_rad = abs(row - prior)[hand.body.arm_dof:]
            if np.max(lag_rad) > .016:
                return False
            frames = hand.tree.link_transforms(row[hand.order], hand.body.base_pose_world)
            if hand._pads(frames)[:, 2].min() < points_m[:, 2].max() + .002:
                return False
        return True

    def _clear_miss(self, frame: CloudFrame, goals: list[np.ndarray]) -> None:
        if self.clear_tick is None:
            if not self._missed_wall(frame):
                return
            self.clear_tick = frame.tick
            self.clear_trim_m = self.trim_m.copy()
            self.clear_fingers = self.previous.copy()
        phase = _ramp(np.clip((frame.tick - self.clear_tick + 1) / 42., 0., 1.))
        arms = []
        for i, (hand, end, goal) in enumerate(zip(self.hands, self.ends, goals)):
            command = goal[hand.arm]
            xyz_m, rotation = forward_kinematics(hand.chain, command, hand.body.base_pose_world)
            offset_m = phase * self.clearance_m[i] - (1. - phase) * self.clear_trim_m[i, 0]
            target_m = xyz_m + offset_m * end.outward + (1. - phase) * self.clear_trim_m[i, 1] * _UP
            joints, error = hand._solve(command[None], target_m[None], rotation)
            if not (error[0] < .001 and np.isfinite(joints[0]).all()):
                for goal, prior in zip(goals, np.split(self.previous, [self.split])):
                    goal[:] = prior
                return
            arms.append(joints[0])
        for goal, hand, arm, frozen in zip(goals, self.hands, arms, np.split(self.clear_fingers, [self.split])):
            goal[hand.arm] = arm
            digits = slice(hand.body.arm_dof, None)
            goal[digits] = (1. - phase) * frozen[digits] + phase * goal[digits]

    def _withdraw(self, frame: CloudFrame) -> np.ndarray | None:
        if self.release is None:
            if not _LOW - 12 <= frame.tick <= _GRIP + 22:
                return None
            lag = np.split(abs(frame.q_rad - self.previous), [self.split])
            blocked = all(sum(np.max(row[hand.body.arm_dof:][list(path)]) > .072 for path in hand.paths) >= 2
                          for hand, row in zip(self.hands, lag))
            self.stalls = self.stalls + 1 if blocked else 0
            if self.stalls < 3 or self.peak_m > .008:
                return None
            rise_m = _heights(frame.targets_m[0], self.ends[0].outward) - self.initial_m
            if rise_m.max() > .008:
                return None
            withdrawn = self.previous.copy()
            for row, hand, end in zip(np.split(withdrawn, [self.split]), self.hands, self.ends):
                xyz_m, rotation = forward_kinematics(hand.chain, row[hand.arm], hand.body.base_pose_world)
                retreat_m = xyz_m + .023 * end.outward + .002 * _UP
                joints, error = hand._solve(row[hand.arm][None], retreat_m[None], rotation)
                if not (error[0] < .001 and np.isfinite(joints[0]).all()):
                    withdrawn = self.previous.copy()
                    break
                row[hand.arm] = joints[0]
            self.release = (frame.tick, self.previous.copy(), withdrawn)
        tick, start, finish = self.release
        phase = np.clip((frame.tick - tick + 1) / 30., 0., 1.)
        return start + _ramp(phase) * (finish - start)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self._start(frame)
        if self.paths:
            withdrawn = self._withdraw(frame) if self.retry else None
            if withdrawn is not None:
                delta = np.clip(withdrawn - self.previous, -self.step_rad, self.step_rad)
                self.previous = np.clip(self.previous + delta, *self.bounds.T)
                return self.previous.copy()
            self._grip_delay(frame)
            goals = [path[min(frame.tick - self.delay, _TOP)].copy() for path in self.paths]
            if _LOW <= frame.tick < _GRIP - 12:
                self._unblock(frame, goals)
            elif frame.tick >= _GRIP - 12:
                if self.clear_tick is None:
                    self._feedback(frame, goals)
                self._clear_miss(frame, goals)
            delta = np.concatenate(goals) - self.previous
            self.previous = np.clip(self.previous + np.clip(delta, -self.step_rad, self.step_rad), *self.bounds.T)
        return self.previous.copy()

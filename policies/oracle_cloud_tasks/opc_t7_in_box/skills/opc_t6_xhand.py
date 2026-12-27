"""T6 XHand end grasps from segmented surfaces and calibrated joint positions."""

from dataclasses import dataclass, replace

import numpy as np

from dg_contracts import (
    EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, ObservationFrame,
    ObservationTrack, TaskId, TaskPublicSpec,
)
from dg_primitives import (
    forward_kinematics, grasp_approach_basis, quat_wxyz_to_matrix, smoothstep_quintic, solve_independent_dls_ik,
    xhand_collision_spheres,
)

from ._motion import Arm, arms_for, cubic_spline_eval, quintic, trajectory
from .bimanual_grasp import detect_bimanual_mode
from .cloud_grasp import _plan as _shared_plan, _plane, _timeline, _view
from .cloud_policy import CloudFrame
from .cloud_xhand import HandFeedback


_UP = np.array([0., 0., 1.])
_HZ = 120.


def _command_limits(bodies: tuple[EmbodimentPublicSpec, ...]) -> np.ndarray:
    limits = np.array([pair for body in bodies for pair in body.joint_limits_rad], dtype=float)
    limits += np.array([1e-4, -1e-4])
    if np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("joint range cannot accommodate command margin")
    return limits


def _table_height(points: np.ndarray, environment: np.ndarray) -> float:
    bottom_m = float(np.quantile(points[:, 2], .001))
    z = environment[:, 2]
    try:
        return _plane(z[z <= bottom_m + .020])
    except ValueError:
        return bottom_m


def _flared_walls(points: np.ndarray, axis: np.ndarray, floor_m: float) -> np.ndarray | None:
    tangent = np.cross(axis, _UP)
    across = points @ tangent
    center_m = .5 * (across.min() + across.max())
    strip = np.abs(across - center_m) < .036
    z = points[:, 2] - floor_m
    height_m = float(np.quantile(z, .995))
    if height_m < .040 or strip.sum() < 40:
        return None
    levels = height_m * np.linspace(.18, .90, 6)
    half_m = .081 * height_m
    along = points @ axis
    ends = []
    for sign in (1., -1.):
        depth = sign * along
        edge = depth.max()
        widths = []
        for level in levels:
            patch = strip & (np.abs(z - level) < half_m) & (depth > edge - .050)
            if patch.sum() < 3 or np.ptp(across[patch]) < .018:
                return None
            widths.append(float(depth[patch].max()))
        delta = np.diff(widths)
        if (np.count_nonzero(delta > .001) < 3 or delta.min() < -.003
                or delta.max() > .5 * sum(delta) + .001 or edge - widths[-1] > .006):
            return None
        level_m = max(.022, .38 * height_m)
        width_m = max(edge - .019, np.interp(level_m, levels, widths))
        ends.append(sign * width_m * axis + center_m * tangent + (floor_m + level_m) * _UP)
    return np.stack(ends)


@dataclass(frozen=True)
class _Carrier:
    axis: np.ndarray
    ends_m: np.ndarray
    floor_m: float
    handles: bool
    shallow: bool
    tray: bool
    low_edge: bool
    tapered: bool
    relief_m: float = 0.
    scoop: bool = False
    lip: bool = False
    retry: bool = False
    thin_end: int | None = None
    flared: bool = False
    recessed: bool = False


def _walls_above_feet(points_m: np.ndarray, ends_m: np.ndarray, axis: np.ndarray,
                      floor_m: float) -> np.ndarray | None:
    tangent = np.cross(axis, _UP)
    height_m = points_m[:, 2] - floor_m
    band = (height_m > .021) & (height_m < .038)
    contacts = ends_m.copy()
    setbacks_m = []
    for end, sign in zip(contacts, (1., -1.), strict=True):
        local = points_m - end
        depth_m = local @ (-sign * axis)
        lateral_m = local @ tangent
        foot = (depth_m < .006) & (abs(lateral_m) < .04)
        if foot.sum() < 8 or height_m[foot].max() > .020:
            return None
        wall = band & (depth_m < .050) & (abs(lateral_m) < .036)
        if wall.sum() < 16 or np.ptp(height_m[wall]) < .012:
            return None
        strips_m = []
        for pad_m in (-.024, 0., .024):
            patch = wall & (abs(lateral_m - pad_m) < .012)
            if patch.sum() < 3:
                return None
            strips_m.append(depth_m[patch].min())
        if np.ptp(strips_m) > .008 or min(strips_m) < .007:
            return None
        setback_m = float(np.median(strips_m))
        setbacks_m.append(setback_m)
        end -= sign * setback_m * axis
        end[2] = floor_m + .031
    return contacts if max(setbacks_m) > .026 else None


def _tilted_handles(points_m: np.ndarray, baseline: np.ndarray, floor_m: float) -> _Carrier | None:
    axis = baseline * [1., 1., 0.]
    axis /= np.linalg.norm(axis)
    tangent = np.cross(axis, _UP)
    ends = []
    for sign in (1., -1.):
        depth_m = points_m @ (sign * axis)
        edge_m = depth_m.max()
        strip = points_m[depth_m > edge_m - .008]
        across_m = strip @ tangent
        if len(strip) < 12 or np.ptp(across_m) < .060 or np.ptp(strip[:, 2]) > .035:
            return None
        center_m = .5 * (across_m.min() + across_m.max())
        height_m = max(floor_m + .009, strip[:, 2].min() - .015)
        ends.append(sign * edge_m * axis + center_m * tangent + height_m * _UP)
    contacts = np.stack(ends)
    if np.ptp(contacts[:, 2]) < .090 or abs((contacts[0] - contacts[1]) @ tangent) > .030:
        return None
    return _Carrier(axis, contacts, floor_m, True, False, False, False, False)


def _pad_bands(
    points: np.ndarray, ends_m: np.ndarray, axis: np.ndarray, tangent: np.ndarray,
) -> np.ndarray | None:
    bands = []
    for i, end_m in enumerate(ends_m):
        delta = points - end_m
        depth = (2 * i - 1) * (delta @ axis)
        side = delta @ tangent
        band = (depth < .020) & (depth > -.004) & (np.abs(side) < .032)
        if band.sum() < 8 or np.ptp(side[band]) < .025:
            return None
        bands.append((np.quantile(depth[band], .05), *np.quantile(points[band, 2], (.05, .95))))
    return np.array(bands)


def _rim_relief(
    points: np.ndarray, ends_m: np.ndarray, axis: np.ndarray, tangent: np.ndarray, floor_m: float,
) -> float:
    offsets = []
    for i, end in enumerate(ends_m):
        depth = (points - end) @ axis * (2 * i - 1)
        width = (points - end) @ tangent
        band = (depth > -.003) & (depth < .055)
        retreat = []
        for center_m in (-.020, 0., .020):
            strip = band & (np.abs(width - center_m) < .012)
            bottom = depth[strip & (np.abs(points[:, 2] - floor_m - .009) < .006)]
            above = depth[strip & (np.abs(points[:, 2] - floor_m - .028) < .007)]
            if len(bottom) >= 2 and len(above) >= 2:
                retreat.append(float(above.min() - bottom.min()))
        if len(retreat) < 2:
            return 0.
        offsets.append(float(np.median(retreat)))
    return float(np.clip(.5 * sum(offsets) - .004, 0., .012))


def _inner_faces(
    points: np.ndarray, ends_m: np.ndarray, normal: np.ndarray, tangent: np.ndarray, floor_m: float,
) -> np.ndarray | None:
    offsets = [(points - end) for end in ends_m]
    depths = [delta @ normal * sign for delta, sign in zip(offsets, (-1., 1.), strict=True)]
    transverse = [delta @ tangent for delta in offsets]
    lips = []
    for x, depth in zip(transverse, depths, strict=True):
        outer = points[(np.abs(x) < .035) & (depth < .007), 2]
        if len(outer) < 4:
            return None
        lips.append(outer.max())
    z_m = max(floor_m + .026, max(lips) + .012)
    for shift_m in (0., .010, -.010, .020, -.020, .030, -.030):
        contacts = ends_m + tangent * shift_m
        for i, (x, depth) in enumerate(zip(transverse, depths, strict=True)):
            wall = (np.abs(points[:, 2] - z_m) < .012) & (depth > .007) & (depth < .047)
            patch = wall & (np.abs(x - shift_m) < .032)
            if patch.sum() < 10 or np.ptp(points[patch, 2]) < .010:
                break
            reaches = []
            for offset in (-.020, 0., .020):
                local = patch & (np.abs(x - shift_m - offset) < .012)
                if local.sum() < 2:
                    break
                reaches.append(depth[local].min())
            if len(reaches) < 3 or np.ptp(reaches) > .016:
                break
            contacts[i] += (2 * i - 1) * normal * min(.030, np.median(reaches))
            contacts[i, 2] = z_m
        else:
            return contacts
    return None


def _rail_bases(
    points: np.ndarray, axis: np.ndarray, tangent: np.ndarray, floor_m: float,
) -> np.ndarray | None:
    across, depth = points @ tangent, points @ axis
    bases, slopes, centers = [], [], []
    for side in (1., -1.):
        inward = (side * depth).max() - side * depth
        band = inward < .010
        x, z = across[band], points[band, 2]
        if len(x) < 8 or np.ptp(x) < .045:
            return None
        center = .5 * (x.min() + x.max())
        middle = np.abs(across - center) < .016
        throat = middle & (inward > .027) & (inward < .043)
        if throat.any() or np.count_nonzero(middle & (inward < .020)) < 4:
            return None
        order = np.lexsort((z, x))
        x, z = x[order], z[order]
        centered = x - x.mean()
        slope = centered @ (z - z.mean()) / (centered @ centered)
        leveled = z - slope * (x - center)
        if not .006 <= np.ptp(leveled) <= .026 or leveled.min() < floor_m + .003:
            return None
        bases.append(leveled.min())
        slopes.append(slope)
        centers.append(center)
    if np.ptp(centers) > .015 or np.ptp(slopes) > .18 or np.ptp(bases) > .045:
        return None
    return np.array(bases)


def _opposed_strips(points: np.ndarray, carrier: _Carrier) -> _Carrier:
    if not carrier.low_edge or not carrier.shallow:
        return carrier
    axis = carrier.axis
    tangent = np.cross(axis, _UP)
    across = points @ tangent
    center = .5 * (np.min(across) + np.max(across))
    heights = points[:, 2] - carrier.floor_m
    depth = points @ axis
    edges = np.array([depth.max(), -depth.min()])
    best = np.inf
    selected = carrier
    for level_m in (.028, .038, .048):
        section = np.abs(heights - level_m) < .011
        if section.sum() < 16:
            continue
        x = across[section] - center
        y = depth[section]
        z = heights[section]
        for shift_m in np.arange(-.045, .046, .005):
            ends = []
            score = abs(shift_m) + .25 * abs(level_m - .030)
            for side, edge in zip((1., -1.), edges, strict=True):
                inward = edge - side * y
                patch = (inward < .036) & (np.abs(x - shift_m) < .038)
                if patch.sum() < 8 or np.ptp(z[patch]) < .012:
                    break
                depths = []
                for lane_m in (-.030, -.010, .010, .030):
                    local = patch & (np.abs(x - shift_m - lane_m) < .010)
                    lower = inward[local & (z < level_m - .004)]
                    upper = inward[local & (z > level_m + .004)]
                    if lower.size and upper.size and abs(lower.min() - upper.min()) < .004:
                        depths.append(float(np.min(inward[local])))
                if len(depths) < 3 or np.ptp(depths) > .013:
                    break
                retreat_m = float(np.median(depths))
                if not .008 <= retreat_m <= .026:
                    break
                score += .020 * (4 - len(depths)) + np.ptp(depths) + .4 * retreat_m
                end = (center + shift_m) * tangent + side * (edge - retreat_m) * axis
                end[2] = carrier.floor_m + level_m - .006
                ends.append(end)
            if len(ends) == 2 and score < best:
                best = score
                selected = replace(carrier, ends_m=np.array(ends), shallow=False, low_edge=False,
                                   scoop=False, tapered=False, relief_m=0.)
    return selected


def _carrier(points_m: np.ndarray, environment_m: np.ndarray, baseline: np.ndarray) -> _Carrier:
    points = np.asarray(points_m, dtype=float)
    lower, upper = np.quantile(points, (.001, .999), axis=0)
    region = points[((points >= lower - .003) & (points <= upper + .003)).all(axis=1)]
    if len(region) >= 32:
        points = region
    floor_m = _table_height(points, environment_m)
    heading = np.arctan2(baseline[1], baseline[0])
    best = np.inf
    for angle in np.deg2rad(np.arange(-60., 61., 1.)):
        yaw = heading + angle
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        lateral = np.cross(axis, _UP)
        x, y = points @ lateral, points @ axis
        center_x = (x.min() + x.max()) / 2
        ends = []
        score = .015 * abs(angle) + .1 * (np.ptp(x) + np.ptp(y))
        for side in (1., -1.):
            depth = y * side
            edge = depth.max()
            band = depth > edge - .010
            left, right = x[band].min(), x[band].max()
            bottom, top = points[band, 2].min(), points[band, 2].max()
            score += max(.056 - (right - left), 0.) + .5 * abs((left + right) / 2 - center_x)
            score += max(.014 - (top - bottom), 0.)
            center = np.clip(center_x, left, right)
            contact = (np.abs(x - center) < .032) & (points[:, 2] >= floor_m + .002)
            gap_m = edge - depth[contact].max(initial=edge - .08)
            score += 2. * max(0., gap_m - .015)
            ends.append((side * edge, left, right, bottom, top))
        if score < best:
            best = score
            normal, tangent, across_m, patches = axis, lateral, center_x, np.array(ends)
    depth_m, left_m, right_m, base_m, top_m = patches.T
    heights_m = top_m - base_m
    handles = bool(np.max(heights_m) <= .035 and np.min(right_m - left_m) >= .045
                   and np.min(base_m) >= floor_m + .008 and np.ptp(top_m) <= .018)
    shallow = bool(not handles and np.min(top_m) - floor_m < .044)
    height_m = upper[2] - floor_m
    tray = bool(height_m < .065 or height_m < .22 * np.ptp(depth_m))
    walls = _flared_walls(points, normal, floor_m)
    if walls is not None:
        return _Carrier(normal, walls, floor_m, False, False, tray, False, False, flared=True)
    if tray and not handles:
        bases = _rail_bases(points, normal, tangent, floor_m)
        if bases is not None:
            base_m, handles, shallow = bases, True, False
    low_edge = bool(not handles and np.max(base_m) <= floor_m + .010
                    and np.max(top_m) <= floor_m + .050)
    margin_m = np.minimum(.028, .5 * (right_m - left_m))
    left_pad_m, right_pad_m = left_m + margin_m, right_m - margin_m
    if not tray and left_pad_m.max() <= right_pad_m.min():
        cross_m = np.full(2, np.clip(across_m, left_pad_m.max(), right_pad_m.min()))
    else:
        cross_m = np.clip(across_m, left_pad_m, right_pad_m)
    if handles:
        contact_z_m = base_m - .014
    else:
        contact_z_m = np.minimum(top_m - .027, floor_m + .5 * (upper[2] - floor_m) - .012)
        if low_edge:
            contact_z_m[:] = floor_m
        elif not tray and base_m.max() + .012 <= top_m.min() - .027:
            contact_z_m[:] = np.clip(contact_z_m.min(), base_m.max() + .012, top_m.min() - .027)
    ends_m = depth_m[:, None] * normal + cross_m[:, None] * tangent + contact_z_m[:, None] * _UP
    if low_edge and not tray and height_m > .065:
        recessed = _inner_faces(points, ends_m, normal, tangent, floor_m)
        if recessed is not None:
            ends_m = recessed
            shallow = low_edge = False
    scoop = False
    bands = _pad_bands(points, ends_m, normal, tangent)
    if not handles and bands is not None:
        inset_m, bottom_m, upper_m = bands.T
        recessed = shallow and np.max(inset_m) > .008
        scoop = bool(not recessed and np.max(upper_m) < floor_m + .055
                     and np.min(upper_m) < floor_m + .032 and np.max(bottom_m) < floor_m + .012)
        if scoop:
            ends_m[:, 2] = floor_m
            shallow = low_edge = True
        if recessed:
            for i in range(2):
                ends_m[i] += (2 * i - 1) * normal * min(.012, max(0., inset_m[i] - .003))
                ends_m[i, 2] = max(floor_m, bottom_m[i] - .006)
    tapered = bool(low_edge and np.ptp(top_m) > .025 and np.min(top_m) < floor_m + .015)
    if tapered and tray:
        walls = _walls_above_feet(points, ends_m, normal, floor_m)
        if walls is not None:
            return _Carrier(normal, walls, floor_m, False, False, True, False, False, recessed=True)
    relief_m = _rim_relief(points, ends_m, normal, tangent, floor_m) if low_edge else 0.
    result = _Carrier(normal, ends_m, floor_m, handles, shallow, tray, low_edge, tapered, relief_m, scoop)
    result = _opposed_strips(points, result)
    if result.scoop:
        for side, end in enumerate(ends_m):
            inward = (2 * side - 1) * ((points - end) @ normal)
            patch = points[(inward < .007) & (np.abs((points - end) @ tangent) < .040)]
            if len(patch) < 8 or np.ptp(patch @ tangent) < .045 or patch[:, 2].max() > floor_m + .023:
                break
        else:
            result = replace(result, lip=True)
    return result


def _retry_faces(points: np.ndarray, carrier: _Carrier, baseline: np.ndarray) -> list[_Carrier]:
    lower, upper = np.quantile(points, (.001, .999), axis=0)
    region = points[((points >= lower - .003) & (points <= upper + .003)).all(axis=1)]
    if len(region) >= 32:
        points = region
    center = .5 * (points.min(axis=0) + points.max(axis=0))
    centered = points - center
    height = points[:, 2] - carrier.floor_m
    section = (height > .002) & (height < .046)
    ranked = []
    heading = np.arctan2(baseline[1], baseline[0])
    for angle in range(-90, 91, 5):
        yaw = heading + np.deg2rad(angle)
        axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
        tangent = np.cross(axis, _UP)
        across, depth = centered @ tangent, centered @ axis
        x, y = across[section], depth[section]
        z = height[section]
        for shift_m in (0., -.020, .020, -.040, .040):
            band = np.abs(x - shift_m) < .043
            if band.sum() < 12:
                continue
            obstacle = (np.abs(across - shift_m) < .043) & (height >= .046)
            contacts = []
            score = .35 * abs(shift_m) + .018 * abs(axis @ carrier.axis)
            for side in (1., -1.):
                outward = side * y
                edge_m = outward[band].max()
                support = band & (outward > edge_m - .012)
                if support.sum() < 5 or np.ptp(x[support]) < .035:
                    break
                lanes = np.unique(np.floor((x[support] - shift_m) / .020).clip(-2, 1))
                if len(lanes) < 3:
                    break
                overhang_m = (side * depth[obstacle]).max(initial=edge_m) - edge_m
                if overhang_m > .022:
                    break
                score += .020 * (4 - len(lanes)) + overhang_m
                score -= min(.025, np.ptp(z[support])) + .20 * np.ptp(x[support])
                p = center + shift_m * tangent + side * edge_m * axis
                p[2] = max(carrier.floor_m, carrier.floor_m + z[support].min() - .012)
                contacts.append(p)
            if len(contacts) != 2:
                continue
            span_m = (contacts[0] - contacts[1]) @ axis
            if span_m < .120:
                continue
            score += .25 * abs((contacts[0] + contacts[1] - 2 * center) @ axis)
            ranked.append((score, _Carrier(axis, np.array(contacts), carrier.floor_m, False, True,
                                           carrier.tray, True, False, retry=True)))
    proposals = []
    for _, choice in sorted(ranked, key=lambda pair: pair[0]):
        if all(abs(choice.axis @ current.axis) < .94 for current in proposals):
            proposals.append(choice)
            if len(proposals) == 3:
                break
    ends = carrier.ends_m.copy()
    if not carrier.handles:
        ends[:, 2] = np.maximum(carrier.floor_m, ends[:, 2] - .010)
    proposals.append(_Carrier(carrier.axis, ends, carrier.floor_m, carrier.handles, True,
                              carrier.tray, True, False, retry=True))
    return proposals


def _configuration(
    bodies: tuple[EmbodimentPublicSpec, ...], frame: CloudFrame, floor_m: float,
) -> tuple[TaskPublicSpec, ObservationFrame, tuple[Arm, ...]]:
    budget = ExecutionBudget(3600, 600, 240.)
    spec = TaskPublicSpec(
        TaskId.T6, "cloud", ("carrier",), (), (), tuple(b.side for b in bodies),
        tuple(n for b in bodies for n in b.joint_names),
        tuple(limit for b in bodies for limit in b.joint_limits_rad), _HZ,
        ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY, budget, bodies, table_height_m=floor_m,
    )
    blocks = np.split(frame.q_rad, (len(bodies[0].joint_names),))
    states = tuple(JointState(b.side, b.joint_names, tuple(q)) for b, q in zip(bodies, blocks, strict=True))
    obs = ObservationFrame(0, 0., spec.track, "cloud", True, {}, states, (), (), budget)
    return spec, obs, arms_for(spec, obs, 2)


def _hand(arm: Arm, carrier: _Carrier) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low, high = arm.limits[arm.arm_dof:].T
    opened = arm.opened()
    flexion = .55 * np.where(high >= -low, high, low)
    flexion[np.minimum(high, -low) >= .8 * np.maximum(high, -low)] = 0.
    if carrier.recessed and not carrier.retry:
        seated = opened + .09 * (flexion - opened)
        return opened, seated, seated.copy()
    if carrier.retry:
        loaded = opened + .16 * (flexion - opened)
        outer = [4, 5, 10, 11]
        loaded[outer] = opened[outer] + .05 * (flexion[outer] - opened[outer])
        lifted = loaded.copy()
        lifted[4:] = opened[4:] + np.array([.55, .31, .43, 1., .43, 1., .55, .31]) * (flexion - opened)[4:]
        return opened, np.clip(loaded, low, high), np.clip(lifted, low, high)
    loaded = opened + (.16 if carrier.handles else .19) * (flexion - opened)
    if carrier.lip and arm.tree is not None:
        loaded = opened + .10 * (flexion - opened)
        outer = [4, 5, 10, 11]
        loaded[outer] = opened[outer] + .04 * (flexion[outer] - opened[outer])
    elif carrier.scoop and arm.tree is not None:
        loaded[4::2] = opened[4::2] + .11 * (flexion[4::2] - opened[4::2])
        loaded[5::2] = opened[5::2] + .09 * (flexion[5::2] - opened[5::2])
    lifted = loaded.copy()
    distal = arm.distal_local_indices() - arm.arm_dof
    curl = .66 if carrier.shallow else .48 if carrier.handles else .32
    lifted[distal] += curl * (flexion[distal] - loaded[distal])
    if carrier.lip and arm.tree is not None:
        lifted[4:] = opened[4:] + np.array([.24, .15, .24, .49, .24, .49, .24, .15]) * (flexion - opened)[4:]
    elif carrier.scoop and arm.tree is not None:
        lifted[4::2] = opened[4::2] + .26 * (flexion[4::2] - opened[4::2])
    return opened, np.clip(loaded, low, high), np.clip(lifted, low, high)


def _approach(arm: Arm, carrier: _Carrier, side: int) -> tuple[np.ndarray, ...]:
    outward = (1 - 2 * side) * carrier.axis
    yaw = np.arctan2(-outward[1], -outward[0])
    opened, loaded, lifted = _hand(arm, carrier)
    if arm.tree is None:
        points, radii = xhand_collision_spheres(opened)
        curled, sizes = xhand_collision_spheres(loaded)
        center = np.array([.036, 0., .066])
    else:
        points, radii = arm.collision_spheres(opened)
        curled, sizes = arm.collision_spheres(loaded)
        tips = np.asarray(arm.open_tips_palm_m)
        long = (tips @ arm.canonical_to_palm[2]) > .7 * arm.finger_reach_m
        center = np.mean(tips[long] if long.any() else tips, axis=0)
    travel_m = .035 if carrier.shallow else .039 if carrier.handles else .041
    if carrier.flared:
        travel_m = .039
    if carrier.recessed and not carrier.retry:
        travel_m = .039
    elif carrier.handles and np.ptp(carrier.ends_m[:, 2]) > .090:
        travel_m += .014
    preferred_pitch_deg = 12. if carrier.shallow and not carrier.low_edge else 0.
    lip = carrier.lip and arm.tree is not None
    if carrier.retry:
        preferred_pitch_deg = 8.
        travel_m = .045
    elif carrier.thin_end == side:
        preferred_pitch_deg = -6.
        travel_m = .035 if lip else .045
    elif lip:
        preferred_pitch_deg = 20.
        travel_m = .029
    elif carrier.scoop and arm.tree is not None:
        preferred_pitch_deg = -8.
        travel_m = .047
    elif carrier.tapered and arm.tree is not None:
        preferred_pitch_deg = -6.
        travel_m = .041
    pitches = (preferred_pitch_deg,) if lip else dict.fromkeys((preferred_pitch_deg, 0., 8., 18.))
    sweep = [(points, radii), (curled, sizes)]
    spheres = arm.collision_spheres if arm.tree is not None else xhand_collision_spheres
    sweep.extend(spheres(opened + t * (loaded - opened)) for t in (.25, .5, .75))
    for pitch_deg in pitches:
        rotation = grasp_approach_basis(yaw, pitch_deg)[0] @ arm.canonical_to_palm
        start = carrier.ends_m[side] + (.012 if lip else .035) * outward - rotation @ center
        lowest = min((xyz @ rotation[2] - radius).min() for xyz, radius in sweep)
        gap_m = .0015 if carrier.low_edge else .0025
        start[2] = max(start[2], carrier.floor_m + gap_m - lowest)
        grasp, error = arm.solve(start, rotation)
        if error > .004:
            continue
        pinch = start - travel_m * outward
        try:
            pre = arm.waypoint(start + .08 * _UP, rotation, grasp)
            close = arm.waypoint(pinch, rotation, grasp)
            try:
                reach = arm.waypoint(start + .15 * _UP, rotation, pre)
            except ValueError:
                reach = arm.waypoint(start + .11 * _UP, rotation, pre)
            destination = pinch - .032 * outward if lip else pinch
            if carrier.retry:
                raised_edge = np.max(carrier.ends_m[:, 2]) > carrier.floor_m + .002
                retreat_m = .016 if raised_edge and carrier.low_edge and not carrier.tray else .032
                destination = pinch + retreat_m * outward
            try:
                lift = arm.waypoint(destination + .16 * _UP, rotation, close)
            except ValueError:
                lift = arm.waypoint(destination + .14 * _UP, rotation, close)
        except ValueError:
            continue
        return (np.r_[reach, opened], np.r_[pre, opened], np.r_[grasp, opened],
                np.r_[close, loaded], np.r_[lift, lifted])
    raise ValueError("unreachable carrier end")


def _motion(
    carrier: _Carrier, arms: tuple[Arm, ...], spec: TaskPublicSpec, obs: ObservationFrame,
) -> tuple[np.ndarray, list[str]]:
    paths = [_approach(arm, carrier, side) for side, arm in enumerate(arms)]
    rises_m = []
    for arm, waypoints in zip(arms, paths, strict=True):
        pair = np.asarray(waypoints[-2:])[:, :arm.arm_dof]
        positions, _ = forward_kinematics(arm.chain, pair, arm.base)
        rises_m.append(positions[1, 2] - positions[0, 2])
    if min(rises_m) < .12:
        raise ValueError("insufficient wrist rise")
    names = ("reach", "pregrasp", "grasp", "close", "lift")
    phases = [(name, np.concatenate(rows)) for name, rows in zip(names, zip(*paths))]
    chunks = list(trajectory(spec, obs, arms, phases))
    for index, min_ticks in ((3, 172 if carrier.shallow or carrier.handles else 120), (4, 165)):
        chunk = chunks[index]
        start = np.asarray(chunks[index - 1].targets_rad[-1])
        goal = np.asarray(chunk.targets_rad[-1])
        n = max(min_ticks, len(chunk.targets_rad))
        u = smoothstep_quintic(n)
        rows = start + u[:, None] * (goal - start)
        knots = np.linspace(0., 1., 15)
        for arm, rise_m in zip(arms, rises_m, strict=True):
            idx = arm.indices[:arm.arm_dof]
            seeds = start[idx] + knots[:, None] * (goal[idx] - start[idx])
            p, r = forward_kinematics(arm.chain, start[idx], arm.base)
            end, _ = forward_kinematics(arm.chain, goal[idx], arm.base)
            targets = p + knots[:, None] * (end - p)
            path = solve_independent_dls_ik(
                arm.chain, seeds, targets, r, arm.base, joint_limits_rad=arm.limits[:arm.arm_dof],
                limit_margin_rad=0., tol=1e-7,
            )
            path[0], path[-1] = start[idx], goal[idx]
            actual, rotation = forward_kinematics(arm.chain, path, arm.base)
            if np.max(abs(actual - targets)) > .003 or np.max(abs(rotation - r)) > .025:
                raise ValueError("inaccurate straight lift")
            fraction = min(rises_m) / rise_m if index == 4 and np.ptp(rises_m) > .003 else 1.
            rows[:, idx] = cubic_spline_eval(knots, path, u * fraction)
            if index == 4 and (carrier.shallow or carrier.handles):
                distal = arm.indices[arm.distal_local_indices()]
                duration = 1. if carrier.scoop or carrier.retry else .72
                curl = quintic(np.minimum(np.arange(1, n + 1) / (duration * n), 1.))
                rows[:, distal] = start[distal] + curl[:, None] * (goal[distal] - start[distal])
        rows = np.clip(rows, *np.asarray(spec.joint_limits_rad).T)
        chunks[index] = replace(chunk, targets_rad=tuple(map(tuple, rows)), duration_s=n / _HZ)
    return _timeline(chunks, np.concatenate([arm.current for arm in arms]), spec.embodiments)


def _sensitivity(arms: tuple[Arm, ...], path: np.ndarray, axis: np.ndarray) -> np.ndarray:
    gain = np.zeros_like(path)
    for side, arm in enumerate(arms):
        idx = arm.indices[:arm.arm_dof]
        q = path[:, idx]
        p, r = forward_kinematics(arm.chain, q, arm.base)
        target = p + (2 * side - 1) * axis * .001
        adjusted = solve_independent_dls_ik(
            arm.chain, q, target, r, arm.base, joint_limits_rad=arm.limits[:arm.arm_dof],
            limit_margin_rad=0., tol=1e-7,
        )
        actual, _ = forward_kinematics(arm.chain, adjusted, arm.base)
        delta = adjusted - q
        if np.max(abs(actual - target)) >= .0003:
            return np.zeros_like(path)
        gain[:, idx] = delta
    scale = np.maximum(1., np.max(abs(gain), axis=1, keepdims=True) / .01)
    gain /= scale
    return gain


def _long_ends(points: np.ndarray, carrier: _Carrier, baseline: np.ndarray) -> _Carrier | None:
    normal = np.cross(carrier.axis, _UP)
    if normal @ baseline < 0.:
        normal = -normal
    tangent = np.cross(normal, _UP)
    x, y = points @ tangent, points @ normal
    if np.ptp(y) < 2. * np.ptp(x):
        return None
    center_m = .5 * sum(np.quantile(x, (.001, .999)))
    low = points[:, 2] < carrier.floor_m + .024
    best = np.inf
    selected = None
    for shift_m in (0., -.012, .012, -.024, .024):
        cross_m = center_m + shift_m
        band = np.abs(x - cross_m) < .035
        if np.count_nonzero(low & band) < 16:
            continue
        ends = []
        score = abs(shift_m)
        for side in (1., -1.):
            depth = side * y
            edge_m = np.quantile(depth[low & band], .995)
            support = low & band & (depth >= edge_m - .015)
            if support.sum() < 5 or np.ptp(x[support]) < .014:
                break
            if depth[band].max() > edge_m + .020:
                break
            score -= np.ptp(x[support])
            end = side * normal * edge_m + tangent * cross_m
            end[2] = carrier.floor_m
            ends.append(end)
        if len(ends) == 2 and score < best:
            best = score
            selected = replace(carrier, axis=normal, ends_m=np.array(ends), lip=False,
                               tapered=False, thin_end=None, relief_m=0.)
    return selected


def _pad_center(arm: Arm, row: np.ndarray) -> np.ndarray:
    q = row[arm.indices]
    palm, rotation = forward_kinematics(arm.chain, q[:arm.arm_dof], arm.base)
    if arm.tree is None:
        raise ValueError("missing calibrated fingertip geometry")
    transforms = arm.tree.link_transforms(q[list(arm.active_order)])
    inv = np.linalg.inv(transforms[arm.palm_link])
    tips = [(inv @ transforms[link])[:3, 3] for link in arm.fingertip_links[1:]]
    return palm + rotation @ np.mean(tips, axis=0)


class Candidate:

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 2 or any(b.hand_dof != 12 for b in bodies):
            raise ValueError("expected two XHands")
        self.bodies = bodies
        self.limits = np.asarray([limit for b in bodies for limit in b.joint_limits_rad])
        self.command_limits = _command_limits(bodies)
        rates = []
        for body in bodies:
            velocity = {joint.name: joint.velocity_limit_rad_s for joint in body.kinematic_joints}
            for i, name in enumerate(body.joint_names):
                cap = 3.14 if i < body.arm_dof else 5.
                rates.append(min(cap, velocity.get(name) or cap))
        self.step_rad = np.asarray(rates) / _HZ
        self.retry = False
        self.planned = False
        self.shared_feedback: HandFeedback | None = None
        self.hold_squeeze_mm = 0.
        self.peak_rise_m = 0.
        self.lateral_mm = 0.
        self.lateral_gain: np.ndarray | None = None
        self.peak_relative_m = 0.
        self.early_loss_m = 0.
        self.clear_ticks = 0
        self.open_fraction = 0.
        self.support_rad = np.zeros((2, 4))
        self.squeeze_mm = 0.
        self.extra_rad = 0.
        self.reference_m: float | None = None
        self.lift_origin_m: float | None = None

    def begin_retry(self, index: int) -> None:
        if type(index) is not int or index < 1 or self.retry or self.planned:
            raise ValueError("expected a positive retry index on a fresh candidate")
        self.retry = True

    def _wrap(self, frame: CloudFrame) -> None:
        chunks = _shared_plan("T6", self.bodies, frame)
        self.path, self.labels = _timeline(chunks, frame.q_rad, self.bodies)
        self.lift_tick = self.labels.index("lift")
        offsets = (0, len(self.bodies[0].joint_names))
        self.flexion = np.concatenate([
            offset + body.arm_dof + np.arange(4, body.hand_dof)
            for offset, body in zip(offsets, self.bodies, strict=True)
        ])
        self.initial_height_m = float(np.quantile(frame.targets_m[0][:, 2], .85))
        _, _, self.arms = _configuration(self.bodies, frame, self.carrier.floor_m)
        self.gain = _sensitivity(self.arms, self.path[self.lift_tick:361], self.carrier.axis)
        self.shared_feedback = HandFeedback("T6", self.bodies)

    def _plan(self, frame: CloudFrame) -> None:
        baseline = np.subtract(*(body.base_pose_world.xyz_m for body in self.bodies))
        points = frame.targets_m[0]
        stable = replace(frame, targets_m=(points[np.lexsort(points.T)],))
        self.carrier = _carrier(stable.targets_m[0], frame.environment_m, baseline)
        view = _view("carrier", stable.targets_m[0], "target", carrier=True)
        width_m = np.ptp(points @ np.cross(self.carrier.axis, _UP))
        span_m = np.ptp(points @ self.carrier.axis)
        height_m = np.ptp(points[:, 2])
        upright = height_m >= .70 * min(width_m, span_m, np.ptp(points[:, 0]), np.ptp(points[:, 1]))
        raised = self.carrier.handles or detect_bimanual_mode(view) == "handles"
        shared_axis = quat_wxyz_to_matrix(view.pose_world.quat_wxyz)[:, 1]
        aligned = abs(shared_axis @ self.carrier.axis) > .94
        wrap = aligned and not self.carrier.flared and not self.carrier.tray and (raised or upright)
        self.oblique = abs(self.carrier.axis @ baseline) < .96 * np.linalg.norm(baseline)
        if wrap and self.oblique and not self.retry and not self.carrier.handles:
            table_m = _plane(frame.environment_m[:, 2])
            tilted = _tilted_handles(points, baseline, table_m)
            if tilted is not None:
                self.carrier = tilted
                wrap = False
        self.compact_tray = self.carrier.tray and height_m > .20 * span_m
        self.last = np.clip(frame.q_rad, *self.limits.T)
        self.finger_pairs = np.stack([
            np.arange(offset + body.arm_dof + 4, offset + body.arm_dof + 12).reshape(4, 2)
            for offset, body in zip((0, len(self.bodies[0].joint_names)), self.bodies, strict=True)
        ])
        if self.carrier.shallow and not self.carrier.tray and not self.carrier.low_edge:
            if np.ptp(self.carrier.ends_m[:, 2]) > .010:
                ends = self.carrier.ends_m.copy()
                ends[:, 2] = np.maximum(self.carrier.floor_m, ends[:, 2] - .016)
                self.carrier = replace(self.carrier, ends_m=ends, low_edge=True, scoop=True)
                wrap = False
        if self.retry:
            original = self.carrier
            for proposal in _retry_faces(stable.targets_m[0].astype(float), original, baseline):
                self.carrier = proposal
                try:
                    self._pinch(stable)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                return
            self.carrier = original
        if not self.retry and self.carrier.tapered and not wrap:
            tangent = np.cross(self.carrier.axis, _UP)
            bands = _pad_bands(points, self.carrier.ends_m, self.carrier.axis, tangent)
            if bands is not None and np.ptp(bands[:, 2]) > .015:
                self.carrier = replace(self.carrier, thin_end=int(np.argmin(bands[:, 2])))
        first, second = (self._wrap, self._pinch) if wrap else (self._pinch, self._wrap)
        try:
            first(stable)
        except (ValueError, np.linalg.LinAlgError):
            if not self.retry and not wrap and self.carrier.scoop:
                alternate = _long_ends(points, self.carrier, baseline)
                if alternate is not None:
                    original = self.carrier
                    self.carrier = alternate
                    try:
                        self._pinch(stable)
                    except (ValueError, np.linalg.LinAlgError):
                        self.carrier = original
                    else:
                        return
            second(stable)

    def _pinch(self, frame: CloudFrame) -> None:
        spec, obs, self.arms = _configuration(self.bodies, frame, self.carrier.floor_m)
        if self.carrier.lip and any(arm.tree is None for arm in self.arms):
            self.carrier = replace(self.carrier, lip=False)
        try:
            self.path, labels = _motion(self.carrier, self.arms, spec, obs)
        except ValueError:
            if not self.carrier.lip:
                raise
            self.carrier = replace(self.carrier, lip=False)
            self.path, labels = _motion(self.carrier, self.arms, spec, obs)
        self.lift_tick = labels.index("lift")
        self.start_tick = self.lift_tick - 18
        self.gain = _sensitivity(self.arms, self.path[self.start_tick:361], self.carrier.axis)
        if self.carrier.relief_m > 0. and not self.carrier.lip:
            self._seat_rim()
        if not self.retry and self.carrier.low_edge and all(a.tree is not None and len(a.fingertip_links) == 5
                                                        for a in self.arms):
            self._align_row(frame.targets_m[0])
        self.distal = np.concatenate([arm.indices[arm.distal_local_indices()] for arm in self.arms])
        if self.retry:
            self.flexion = np.concatenate([arm.indices[arm.arm_dof + 4:] for arm in self.arms])

    def _align_row(self, points: np.ndarray) -> None:
        axis = self.carrier.axis
        self.tangent = np.cross(axis, _UP)
        centers = []
        for i, (arm, end) in enumerate(zip(self.arms, self.carrier.ends_m, strict=True)):
            inward = (2 * i - 1) * ((points - end) @ axis)
            band = (inward < .010) & (inward > -.005)
            across = points[band] @ self.tangent
            tips = np.asarray(arm.open_tips_palm_m)[1:] @ arm.canonical_to_palm[1]
            if len(across) < 8 or np.ptp(across) > np.ptp(tips) + .008:
                return
            centers.append(.5 * (across.min() + across.max()))
        if np.ptp(centers) > .015:
            return
        self.row_center_m = float(np.mean(centers))
        self.row_origin_m = float(.5 * (np.min(points @ self.tangent) + np.max(points @ self.tangent)))
        self.align_tick = self.lift_tick - 30
        window = self.path[self.align_tick:361]
        gain = _sensitivity(self.arms, window, self.tangent)
        gain[:, self.arms[0].indices] *= -1.
        if all(np.max(np.abs(gain[:, a.indices])) > 0. for a in self.arms):
            self.lateral_gain = gain

    def _align(self, frame: CloudFrame, row: np.ndarray) -> None:
        if self.lateral_gain is None or frame.tick < self.align_tick:
            return
        if frame.tick <= self.lift_tick:
            centers = [_pad_center(a, frame.q_rad) @ self.tangent for a in self.arms]
            across = frame.targets_m[0] @ self.tangent
            shift_m = .5 * (across.min() + across.max()) - self.row_origin_m
            error_mm = (self.row_center_m + np.clip(shift_m, -.010, .010) - np.mean(centers)) * 1000.
            lag_rad = np.max(self.last[self.distal] - frame.q_rad[self.distal])
            if lag_rad < .10 and abs(error_mm) > 1.:
                self.lateral_mm += np.clip(.10 * error_mm, -.45, .45)
                self.lateral_mm = float(np.clip(self.lateral_mm, -10., 10.))
        row += self.lateral_mm * self.lateral_gain[min(frame.tick, 360) - self.align_tick]

    def _seat_free_fingers(self, frame: CloudFrame, row: np.ndarray) -> None:
        fingers = self.finger_pairs
        lag = np.max(self.last[fingers] - frame.q_rad[fingers], axis=2)
        peak = lag.max(axis=1, keepdims=True)
        free = (lag < .025) & (peak > .045) & (peak < .14)
        advance = np.where(free & (frame.tick < self.lift_tick + 12), .005, 0.)
        release = (lag > .065) | (peak >= .14)
        self.support_rad = np.clip(self.support_rad + np.where(release, -.006, advance), 0., .080)
        row[fingers[:, :, 0]] += self.support_rad

    def _prepare_exit(self, frame: CloudFrame, row: np.ndarray) -> None:
        if self.retry or frame.tick < 380:
            return
        cloud = frame.targets_m[0]
        high_m = float(cloud[:, 2].max())
        grounded = np.quantile(cloud[:, 2], .05) <= self.carrier.floor_m + .012
        fingers = self.finger_pairs
        unloaded = np.max(np.abs(self.last[fingers] - frame.q_rad[fingers])) < .035
        clear = grounded and unloaded
        if clear:
            for arm in self.arms:
                idx = arm.indices[:arm.arm_dof]
                pair = np.stack((frame.q_rad[idx], row[idx]))
                palms, _ = forward_kinematics(arm.chain, pair, arm.base)
                reach_m = arm.finger_reach_m if arm.tree is not None else .095
                if palms[:, 2].min() < high_m + reach_m + .035:
                    clear = False
                    break
        self.clear_ticks = self.clear_ticks + 1 if clear else 0
        if self.clear_ticks >= 8:
            self.open_fraction = min(.8, self.open_fraction + .012)
        if self.open_fraction:
            row[fingers] *= 1. - self.open_fraction

    def _seat_rim(self) -> None:
        ticks = np.arange(self.start_tick, 361)
        fraction = np.clip((ticks - self.start_tick) / max(1., .4 * (360 - self.lift_tick)), 0., 1.)
        correction = self.carrier.relief_m * 1000. * quintic(fraction)[:, None] * self.gain
        delta = np.diff(self.path[ticks], axis=0)
        extra = np.diff(correction, axis=0)
        slack = self.step_rad - np.sign(extra) * delta
        scale = float(np.clip(np.min(slack / np.maximum(1e-12, np.abs(extra))), 0., 1.))
        self.path[ticks] += scale * correction
        self.path[361:] = self.path[360]
        self.path = np.clip(self.path, *self.limits.T)

    def _rise(self, frame: CloudFrame, height_m: float) -> tuple[float, float]:
        palms = [forward_kinematics(a.chain, frame.q_rad[a.indices[:a.arm_dof]], a.base)[0]
                 for a in self.arms]
        palm_m = float(np.mean([p[2] for p in palms]))
        if self.lift_origin_m is None or self.reference_m is None or frame.tick <= self.lift_tick:
            self.lift_origin_m = palm_m
            self.reference_m = height_m - palm_m
        wrist_rise_m = palm_m - self.lift_origin_m
        return wrist_rise_m, self.reference_m - (height_m - palm_m)

    def _early_slip(self, wrist_m: float, lost_m: float) -> float:
        self.peak_relative_m = max(self.peak_relative_m, -lost_m)
        loss_m = max(0., self.peak_relative_m + lost_m)
        self.early_loss_m += .30 * (loss_m - self.early_loss_m)
        if wrist_m < .005:
            return 0.
        return float(np.clip((self.early_loss_m - .004) / .010, 0., 1.))

    def _feedback(self, frame: CloudFrame, row: np.ndarray) -> None:
        height_m = float(np.quantile(frame.targets_m[0][:, 2], .85))
        wrist_rise_m, drop_m = self._rise(frame, height_m)
        slip = np.clip((drop_m - .003) / .012, 0., 1.)
        lag_rad = np.max(self.last[self.distal] - frame.q_rad[self.distal])
        load = np.clip((lag_rad - .10) / .14, 0., 1.)
        brace = self.carrier.low_edge or self.compact_tray
        max_extra_mm = max(4., 14. - 700. * self.carrier.relief_m) if brace else 9.
        preload_mm = 1. if self.carrier.handles else 4. if self.retry else 2.5
        target_mm = (preload_mm + max_extra_mm * slip) * (1. - load) - 4. * load
        early = .006 < wrist_rise_m < .055 and drop_m > .005 and frame.tick < 360
        slipping = wrist_rise_m >= .055 and drop_m > .015 and frame.tick < 360
        rate_mm = .30 if brace else .16
        if not self.carrier.tray and not self.carrier.handles and (early or slipping) and load < .3:
            rate_mm = .55
            target_mm += 3. * slip
        if self.retry and early and wrist_rise_m - drop_m < .003 and lag_rad < .10:
            rate_mm = .75
            target_mm += 5. * slip
        if not self.retry and self.carrier.low_edge and frame.tick < 360:
            loss = self._early_slip(wrist_rise_m, drop_m)
            if loss > 0. and load < .30:
                rate_mm = .60
                target_mm = min(1. + max_extra_mm, target_mm + 4. * loss)
        self.squeeze_mm += np.clip(target_mm - self.squeeze_mm, -.25, rate_mm)
        self.extra_rad += np.clip(.12 * slip * (1. - load) - self.extra_rad, -.004, .004)
        index = min(frame.tick, 360) - self.start_tick
        row += self.squeeze_mm * self.gain[index]
        row[self.distal] += self.extra_rad

    def _wrap_feedback(self, frame: CloudFrame, feedback: HandFeedback) -> np.ndarray:
        phase = self.labels[frame.tick]
        row = feedback.adjust(frame, self.path[frame.tick], phase)
        if phase in ("close", "lift", "hold"):
            fingers = self.flexion
            measured = frame.q_rad[fingers]
            limited = np.minimum(row[fingers], measured + .60)
            previous = self.last[fingers]
            step = self.step_rad[fingers]
            clipped = np.clip(limited, previous - step, previous + step)
            row[fingers] = np.where((limited < row[fingers]) | (row[fingers] > previous + 1.25 * step),
                                    clipped, row[fingers])
            if phase in ("lift", "hold"):
                height_m = float(np.quantile(frame.targets_m[0][:, 2], .85))
                rise_m = height_m - self.initial_height_m
                self.peak_rise_m = max(self.peak_rise_m, rise_m)
                wrist_rise_m, lost_m = self._rise(frame, height_m)
                blocked = np.max(row[fingers] - measured) > .40
                falling_m = self.peak_rise_m - rise_m if self.peak_rise_m > .05 else 0.
                desired_mm = np.clip((falling_m - .015) * 350., 0., 6.)
                if wrist_rise_m > .025 and rise_m < .025:
                    desired_mm = max(desired_mm, np.clip((lost_m - .025) * 400., 0., 6.))
                if not self.retry and phase == "lift":
                    loss = self._early_slip(wrist_rise_m, lost_m)
                    load = np.max(self.last[fingers] - measured)
                    if loss > 0. and load < .14 and (falling_m > .004 or rise_m < .012):
                        desired_mm = max(desired_mm, 6. * loss)
                high_rail = (self.carrier.handles
                             and np.min(self.carrier.ends_m[:, 2]) > self.carrier.floor_m + .090)
                opening = self.oblique and not self.carrier.handles and wrist_rise_m > .015 and lost_m > .012
                if high_rail and not blocked:
                    desired_mm = max(desired_mm, 6.)
                    distal = self.finger_pairs[:, :, 1]
                    lag_rad = self.last[distal] - frame.q_rad[distal]
                    curl_rad = np.clip(.12 - lag_rad, 0., .065)
                    row[distal] += curl_rad * min(1., (frame.tick - self.lift_tick) / 20.)
                elif opening and rise_m < .045:
                    desired_mm = max(desired_mm, np.clip(500. * (lost_m - .012), 0., 10.))
                if blocked:
                    desired_mm = 0.
                falling = falling_m > .015 and self.peak_rise_m > .10 and not blocked
                step_mm = .30 if phase == "lift" else .15
                if phase == "lift" and (high_rail or opening):
                    step_mm = .55
                if falling:
                    step_mm = min(.45, .0018 / max(.001, np.max(np.abs(self.gain[-1]))))
                self.hold_squeeze_mm += np.clip(desired_mm - self.hold_squeeze_mm, -.18, step_mm)
                index = min(frame.tick, 360) - self.lift_tick
                row += self.hold_squeeze_mm * self.gain[index]
        self._prepare_exit(frame, row)
        if self.retry or np.any(abs(row - self.last) > self.step_rad):
            row = self.last + np.clip(row - self.last, -self.step_rad, self.step_rad)
        self.last = np.clip(row, *self.command_limits.T)
        return self.last.copy()

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self.planned = True
            self._plan(frame)
        if frame.tick == 480:
            return self.last.copy()
        if self.shared_feedback is not None:
            return self._wrap_feedback(frame, self.shared_feedback)
        row = self.path[frame.tick].copy()
        self._align(frame, row)
        if not self.retry and self.carrier.lip and frame.tick >= self.lift_tick - 15:
            self._seat_free_fingers(frame, row)
        if frame.tick >= self.start_tick:
            self._feedback(frame, row)
        if self.retry:
            fingers = self.flexion
            row[fingers] = np.minimum(row[fingers], frame.q_rad[fingers] + .60)
        self._prepare_exit(frame, row)
        command = self.last + np.clip(row - self.last, -self.step_rad, self.step_rad)
        self.last = np.clip(command, *self.command_limits.T)
        return self.last.copy()

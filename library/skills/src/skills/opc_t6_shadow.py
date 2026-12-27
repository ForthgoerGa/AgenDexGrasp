"""Opposed Shadow pad grasps inferred from a single carrier surface."""

from dataclasses import dataclass, replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    forward_kinematics,
    grasp_approach_basis,
    hand_kinematic_frame,
    kinematic_tree_from_embodiment,
    solve_independent_dls_ik,
)

from ._motion import Arm, _default_closed, _finger_paths, cubic_spline_eval
from .cloud_grasp import _plane
from .cloud_policy import CloudFrame
from .opc_t6_xhand import _command_limits, _walls_above_feet


_UP = np.array([0., 0., 1.])


@dataclass(frozen=True)
class _Grasp:
    normal: np.ndarray
    contacts_m: np.ndarray
    rails: bool
    low: bool
    floor_m: float
    thin: bool
    slots_m: tuple[float, ...]
    retry: bool = False
    recessed: bool = False

    @property
    def steep(self) -> bool:
        return not self.rails and np.ptp(self.contacts_m[:, 2]) > .095

    def shallow_hook(self, i: int) -> bool:
        underside_m = self.contacts_m[i, 2] + .019 - self.floor_m
        return self.rails and not self.retry and not self.slots_m and underside_m < .030


def _fit(points_m: np.ndarray, baseline: np.ndarray, floor_m: float) -> _Grasp:
    yaw = np.arctan2(baseline[1], baseline[0])
    best = np.inf
    for theta in np.deg2rad(np.arange(-60, 61)):
        normal = np.array([np.cos(yaw + theta), np.sin(yaw + theta), 0.])
        tangent = np.cross(normal, _UP)
        along = points_m @ normal
        across = points_m @ tangent
        center_m = .5 * (across.min() + across.max())
        ends = []
        bars = True
        score = .016 * abs(theta)
        for sign in (1., -1.):
            depth = (sign * along).max() - sign * along
            edge = depth < .006
            x = across[edge]
            z = points_m[edge, 2]
            lo, hi = np.quantile(x, [.02, .98])
            mid = .5 * (lo + hi)
            score += max(.070 - (hi - lo), 0.) + .5 * abs(mid - center_m)
            score -= .012 * min(1., np.count_nonzero(depth < .001) / (.02 * len(along)))
            void = (depth < .026) & (np.abs(across - mid) < .023) & (points_m[:, 2] < z.min() - .006)
            gap = (depth > .020) & (depth < .036) & (np.abs(across - mid) < .019)
            thin_bar = np.ptp(z) < .027 and z.min() > floor_m + .008 and not gap.any()
            bars &= (hi - lo > .038 and np.ptp(z) < .052 and (z.min() > floor_m + .027 or thin_bar)
                     and np.count_nonzero(void) < 3)
            offset = np.clip(center_m, lo + .025, hi - .025) if hi - lo >= .050 else mid
            ends.append(((sign * along).max() * sign, offset, z.min(), z.max()))
        score += abs(ends[0][1] - ends[1][1])
        if bars:
            score -= .035
        if score < best:
            best = score
            axis, lateral, caps, rails = normal, tangent, ends, bool(bars)
    shallow = max(cap[3] for cap in caps) - floor_m < .065
    contacts = []
    for radius, offset, bottom, top in caps:
        if rails:
            height_m = bottom - .019
        elif shallow:
            height_m = floor_m
        else:
            height_m = min(top - .028, max(bottom - .009, floor_m + .5 * (top - floor_m) - .016))
        contacts.append(axis * radius + lateral * offset + _UP * height_m)
    thin = not rails and shallow and min(cap[3] for cap in caps) - floor_m < .052
    if thin:
        walls = _walls_above_feet(points_m, np.array(contacts), axis, floor_m)
        if walls is not None:
            return _Grasp(axis, walls, False, False, floor_m, False, (), recessed=True)
        if min(cap[2] for cap in caps) < floor_m + .008:
            for contact, (_, _, bottom, top) in zip(contacts, caps, strict=True):
                if bottom > floor_m + .012 and top - bottom < .030:
                    contact[2] = .5 * (bottom + top) - .012
    slots = []
    if rails and max(cap[2] for cap in caps) - floor_m < .018:
        for sign, contact in zip((1., -1.), contacts, strict=True):
            depth = (contact - points_m) @ (sign * axis)
            center = np.abs((points_m - contact) @ lateral) < .022
            strip = depth[center & (depth < .075)]
            outer = strip[strip < .021]
            inner = strip[strip >= .021]
            if len(outer) < 4 or not inner.size or inner.min() - outer.max() < .018:
                break
            slots.append(float((outer.max() + inner.min()) * .5))
    return _Grasp(axis, np.array(contacts), rails, shallow, floor_m, thin,
                  tuple(slots) if len(slots) == 2 else ())


def _retry_grasp(points_m: np.ndarray, first: _Grasp) -> _Grasp:
    floor_m = first.floor_m
    if first.rails and np.min(first.contacts_m[:, 2]) + .019 > floor_m + .032:
        return replace(first, contacts_m=first.contacts_m + .005 * _UP, retry=True)
    tangent = np.cross(first.normal, _UP)
    contacts_m = first.contacts_m.copy()
    for contact, sign in zip(contacts_m, (1., -1.), strict=True):
        outward = sign * first.normal
        local_m = points_m - contact
        depth_m = -(local_m @ outward)
        height_m = points_m[:, 2] - floor_m
        edge = depth_m < .014
        top_m = np.max(height_m[edge])
        level_m = np.clip(.20 * top_m - .012, 0., .026)
        band = (height_m >= level_m) & (height_m < level_m + .035) & (depth_m < .045)
        if not band.any():
            continue
        across_m = local_m[band] @ tangent
        shift_m = np.linspace(-.030, .030, 11)
        centers_m = shift_m[:, None] + np.array([-.033, -.011, .011, .033])
        miss_m = np.maximum(0., np.abs(across_m - centers_m[:, :, None]) - .008)
        gap_m = np.min(depth_m[band] + miss_m, axis=2)
        score = np.mean(np.minimum(gap_m, .030), axis=1) + .12 * np.abs(shift_m)
        best = int(np.argmin(score))
        inset_m = np.clip(gap_m[best].min(), 0., .008)
        contact += tangent * shift_m[best] - outward * inset_m
        contact[2] = floor_m + level_m
    low = first.low or first.rails
    return replace(first, contacts_m=contacts_m, rails=False, slots_m=(), low=low, thin=low,
                   retry=True, recessed=False)


def _calibrate(body: EmbodimentPublicSpec, offset: int, q_rad: np.ndarray) -> Arm:
    tree = kinematic_tree_from_embodiment(body)
    order = tuple(body.joint_names.index(n) for n in tree.active_joint_names)
    hand_order = tuple(body.joint_names.index(n) - body.arm_dof for n in tree.hand_joint_names)
    paths = _finger_paths(body)
    limits = np.asarray(body.joint_limits_rad)
    hand_limits = limits[body.arm_dof:]
    opened = np.clip(np.zeros(body.hand_dof), *hand_limits.T)
    closed = _default_closed("generic", hand_limits, paths)
    frame = hand_kinematic_frame(tree, body.palm_link, body.fingertip_links,
                                 q_open=opened[list(hand_order)], q_closed=closed[list(hand_order)])
    idx = np.arange(offset, offset + len(limits))
    return Arm(
        arm_hand_chain_from_embodiment(body), body.base_pose_world, idx, q_rad[idx], limits,
        body.arm_dof, body.hand_dof, tree, body.palm_link, body.fingertip_links,
        canonical_to_palm=frame["canonical_to_palm_rot"],
        open_tips_palm_m=tuple(frame["fingertip_open_palm_m"].values()),
        finger_reach_m=frame["finger_reach_m"], hand_order=hand_order, active_order=order,
        link_collision_spheres=body.link_collision_spheres, profile="generic", finger_paths=paths,
    )


def _solve(arm: Arm, seeds: np.ndarray, goals_m: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    path = solve_independent_dls_ik(
        arm.chain, seeds, goals_m, rotation, arm.base, joint_limits_rad=arm.limits[:arm.arm_dof],
        limit_margin_rad=0., tol=1e-7, max_iters=48,
    )
    actual_m, actual_rot = forward_kinematics(arm.chain, path, arm.base)
    error = np.linalg.norm(actual_m - goals_m, axis=1) + .16 * np.linalg.norm(actual_rot - rotation, axis=(1, 2))
    if not np.isfinite(error).all() or error.max() > .005:
        raise ValueError("unreachable Shadow palm path")
    return path


@dataclass(frozen=True)
class _Path:
    stages: tuple[np.ndarray, ...]
    pinch_lift: np.ndarray | None
    normal: np.ndarray
    grip_rad_m: np.ndarray
    lift_rad_m: np.ndarray


def _hook(arm: Arm, row: np.ndarray, opened: np.ndarray, flexed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hook = opened + .12 * flexed
    for active, path in zip(row, arm.finger_paths, strict=True):
        if active and path:
            for joint, fraction in zip(path[-3:], (.38, .82, .77), strict=False):
                hook[joint] = opened[joint] + fraction * flexed[joint]
    q = np.r_[arm.current[:arm.arm_dof], hook]
    frames = arm.tree.link_transforms(q[list(arm.active_order)])
    inv = np.linalg.inv(frames[arm.palm_link])
    tips = np.array([(inv @ frames[link])[:3, 3] for link in arm.fingertip_links])
    return hook, tips[row]


def _fit_wall_pads(arm: Arm, grasp: _Grasp, i: int, xyz_m: np.ndarray, row: np.ndarray,
                   center_m: np.ndarray, outward: np.ndarray, yaw: float) -> np.ndarray:
    extra_rad = np.zeros(arm.hand_dof)
    if grasp.low or grasp.rails:
        return extra_rad
    tangent = np.cross(outward, _UP)
    rotation = grasp_approach_basis(yaw, 0.)[0] @ arm.canonical_to_palm
    local = xyz_m - grasp.contacts_m[i]
    depth = -(local @ outward)
    across = local @ tangent
    dz = np.maximum(0., np.abs(local[:, 2] - .012) - .020)
    flexed = arm.closed() - arm.opened()
    for active, tip, path in zip(row, arm.open_tips_palm_m, arm.finger_paths, strict=True):
        if not active or len(path) < 3:
            continue
        lateral = (rotation @ (tip - center_m)) @ tangent
        miss = np.maximum(0., np.abs(across - lateral) - .008)
        recess_m = np.min(depth + 1.35 * np.hypot(miss, dz))
        if not np.any((miss < .007) & (dz < .008) & (depth < .040)):
            continue
        fraction = np.clip((recess_m - .006) / .105, 0., .16)
        for joint, weight in zip(path[-3:], (1., .70, .28), strict=True):
            extra_rad[joint] = weight * fraction * flexed[joint]
    return extra_rad


def _support_shape(arm: Arm, row: np.ndarray, closed: np.ndarray, lifted: np.ndarray,
                   flexed: np.ndarray, thin: bool) -> np.ndarray:
    supported = lifted.copy()
    for active, path in zip(row, arm.finger_paths, strict=True):
        if active and len(path) >= 3:
            idx = list(path[-3:])
            curl = np.array([.015, .42, .60] if thin else [.025, .24, .39])
            supported[idx] = closed[idx] + curl * flexed[idx]
    return np.clip(supported, *arm.limits[arm.arm_dof:].T)


def _pad_positions(arm: Arm, hand: np.ndarray, row: np.ndarray) -> np.ndarray:
    q = np.r_[arm.current[:arm.arm_dof], hand]
    frames = arm.tree.link_transforms(q[list(arm.active_order)])
    palm_inv = np.linalg.inv(frames[arm.palm_link])
    return np.array([(palm_inv @ frames[tip])[:3, 3]
                     for tip, active in zip(arm.fingertip_links, row, strict=True) if active])


class _SlotUnavailable(ValueError):
    pass


def _plan_arm(arm: Arm, grasp: _Grasp, i: int, xyz_m: np.ndarray) -> _Path:
    low_end = grasp.steep and i == np.argmin(grasp.contacts_m[:, 2])
    if grasp.steep and not low_end:
        grasp = replace(grasp, rails=True)
    outward = (1. if i == 0 else -1.) * grasp.normal
    yaw = np.arctan2(-outward[1], -outward[0])
    tips = np.asarray(arm.open_tips_palm_m)
    row = (tips @ arm.canonical_to_palm[2]) > .70 * arm.finger_reach_m
    if not row.any():
        raise ValueError("missing extended Shadow fingertips")
    center_m = tips[row].mean(axis=0)
    opened = arm.opened()
    flexed = arm.closed() - opened
    scoop = grasp.low and not grasp.rails
    underside_m = grasp.contacts_m[i, 2] + .019 - grasp.floor_m
    shallow_hook = grasp.shallow_hook(i)
    closed = opened + (.215 if scoop else .18) * flexed
    lifted = closed.copy()
    distal = arm.distal_local_indices() - arm.arm_dof
    lifted[distal] += (.55 if scoop else .31 if grasp.rails else .22) * flexed[distal]
    if low_end:
        lifted[distal] += .07 * flexed[distal]
    if scoop:
        lifted += .12 * flexed
    if grasp.retry and grasp.thin:
        closed = opened + .20 * flexed
        lifted = opened + .28 * flexed
        lifted[distal] += .39 * flexed[distal]
    elif grasp.thin:
        closed = opened + .18 * flexed
        lifted = opened + .285 * flexed
        lifted[distal] += .51 * flexed[distal]
        for tip, active, path in zip(tips, row, arm.finger_paths, strict=True):
            if active and abs((tip - center_m) @ arm.canonical_to_palm[1]) > .021:
                idx = list(path)
                closed[idx] = opened[idx] + .72 * (closed[idx] - opened[idx])
                lifted[idx] = opened[idx] + .85 * (lifted[idx] - opened[idx])
    if grasp.slots_m:
        lateral = (tips - center_m) @ arm.canonical_to_palm[1]
        middle = row & (np.abs(lateral) < .021)
        if np.count_nonzero(middle) != 2:
            raise _SlotUnavailable("slot entry requires two central fingers on each hand")
        depth_m = (grasp.contacts_m[i] - xyz_m) @ outward
        across_m = (xyz_m - grasp.contacts_m[i]) @ np.cross(outward, _UP)
        bar = xyz_m[(depth_m < .020) & (np.abs(across_m) < .022)]
        if not len(bar):
            raise _SlotUnavailable("missing central rail surface")
        rail_top_m = bar[:, 2].max()
        for active, path in zip(row & ~middle, arm.finger_paths, strict=True):
            if active:
                for idx, fraction in zip(path[-3:], (.55, 1.35, 1.28), strict=False):
                    opened[idx] += fraction * flexed[idx]
        opened = np.clip(opened, *arm.limits[arm.arm_dof:].T)
        closed, lifted = opened.copy(), opened.copy()
        center_m = tips[middle].mean(axis=0)
    elif grasp.rails:
        if shallow_hook:
            closed = opened + .17 * flexed
            hooked = _pad_positions(arm, closed, row)
            lifted = closed.copy()
            lifted[distal] += .34 * flexed[distal]
        else:
            closed, hooked = _hook(arm, row, opened, flexed)
            lifted = closed.copy()
            lifted[distal] += .09 * flexed[distal]
    if grasp.recessed:
        closed = opened + .08 * flexed
        lifted = closed.copy()
    else:
        extra_rad = _fit_wall_pads(arm, grasp, i, xyz_m, row, center_m, outward, yaw)
        closed += extra_rad
        lifted += extra_rad
    knots = np.linspace(0., 1., 13)
    support = not grasp.rails and not grasp.recessed
    if support:
        curled = _support_shape(arm, row, closed, lifted, flexed, scoop)
        progress = np.clip(knots / .53, 0., 1.)
        progress = progress ** 2 * (3. - 2. * progress)
        lift_hand = closed + progress[:, None] * (curled - closed)
        pads_m = np.stack([_pad_positions(arm, hand, row) for hand in lift_hand])
    spheres = [arm.collision_spheres(q) for q in (opened, closed)]
    close_spheres = [arm.collision_spheres(opened + u * (closed - opened)) for u in knots]
    for pitch in (0., 8., -8., 15., 22.):
        rotation = grasp_approach_basis(yaw, pitch)[0] @ arm.canonical_to_palm
        palm = grasp.contacts_m[i] + .035 * outward - rotation @ center_m
        travel_m = .039 if scoop else .041
        if low_end:
            palm -= .012 * outward
        elif grasp.recessed:
            travel_m = .038
        if grasp.retry and not grasp.low and not grasp.rails:
            travel_m = .037
        height_compensation_m = 0.
        if grasp.slots_m:
            palm = grasp.contacts_m[i] - grasp.slots_m[i] * outward - rotation @ center_m
            palm[2] = grasp.floor_m + .004 - (tips[middle] @ rotation[2]).min()
            travel_m = -min(.041, grasp.slots_m[i] - .001)
        elif grasp.rails:
            displacement = (hooked - center_m) @ rotation.T
            advance_m = np.median(displacement @ -outward)
            clearance_m = np.clip(advance_m - .017, .024, .036 if grasp.retry else .040)
            travel_m = .013
            if shallow_hook:
                clearance_m = np.clip(advance_m - .018, .006, .018)
                travel_m = .035 - clearance_m
            palm = grasp.contacts_m[i] + (clearance_m + travel_m) * outward - rotation @ center_m
            height_compensation_m = np.quantile(displacement[:, 2], .65)
            palm[2] -= height_compensation_m
        lowest = min((points @ rotation[2] - radii).min() for points, radii in spheres)
        margin_m = .0015 if grasp.slots_m else .001 if scoop else .0025
        palm[2] = max(palm[2], grasp.floor_m + margin_m - lowest)
        if grasp.slots_m:
            overlap_m = rail_top_m - (palm[2] + tips[middle] @ rotation[2])
            if overlap_m.min() < .005:
                continue
        pinch = palm - travel_m * outward
        if low_end:
            pinch -= .004 * outward
        elif grasp.thin:
            pinch = palm - (.036 if grasp.retry else .032) * outward
            local_m = xyz_m - grasp.contacts_m[i]
            edge = local_m @ outward > -.005
            if edge.any() and local_m[edge, 2].max() < .010:
                band = ((local_m[:, 2] > .011) & (local_m[:, 2] < .020)
                        & (abs(local_m @ np.cross(outward, _UP)) < .040))
                if band.any():
                    pinch -= np.clip(-(local_m[band] @ outward).max(), 0., .010) * outward
        if grasp.thin or low_end:
            points, radii = spheres[1]
            low_m = (points @ rotation[2] - radii).min()
            pinch[2] = max(palm[2] - .009, grasp.floor_m + .0015 - low_m)
        if grasp.rails and not grasp.slots_m:
            points, radii = spheres[1]
            bottom_m = (points @ rotation[2] - radii).min()
            seat_m = grasp.contacts_m[i, 2] - rotation[2] @ center_m - height_compensation_m
            low_bar_m = float(np.clip(.020 - underside_m, 0., .006))
            pinch[2] = max(seat_m, grasp.floor_m + .0025 - bottom_m)
            pinch -= .5 * low_bar_m * outward
        lift_m = .155 if grasp.thin else .162
        retreat_m = .010 if scoop and not grasp.retry else 0.
        top = pinch + lift_m * _UP + retreat_m * outward
        if support:
            delta_m = (pads_m - pads_m[0]) @ rotation.T
            advance_m = np.median(delta_m @ -outward, axis=1)
            vertical_m = np.median(delta_m[:, :, 2], axis=1)
            retract_m = np.maximum(0., advance_m - .010 * progress)
            gain_m = lift_m * knots + .014 * knots - vertical_m
            goals_m = pinch + gain_m[:, None] * _UP + retract_m[:, None] * outward
        reach = palm + .145 * _UP
        try:
            q, error = arm.solve(palm, rotation)
            if error > .004:
                continue
            corners = _solve(arm, np.tile(q, (4, 1)), np.array([reach, palm, pinch, top]), rotation)
            starts_m, ends_m = np.array([reach, palm, pinch]), np.array([palm, pinch, top])
            seeds = corners[:-1, None] + knots[None, :, None] * np.diff(corners, axis=0)[:, None]
            goals = starts_m[:, None] + knots[None, :, None] * (ends_m - starts_m)[:, None]
            clearance_m = .00025 if scoop else .0015
            for k, (points, radii) in enumerate(close_spheres[1:-1], start=1):
                floor_z = grasp.floor_m + clearance_m - (points @ rotation[2] - radii).min()
                goals[1, k, 2] = max(goals[1, k, 2], floor_z)
            path = _solve(arm, seeds.reshape(-1, arm.arm_dof), goals.reshape(-1, 3), rotation)
            path = path.reshape(3, len(knots), arm.arm_dof)
            if np.max(np.abs(np.diff(path, axis=1))) > .30:
                continue
            offsets = []
            for pos, anchor in zip((pinch, top), path[1:, -1], strict=True):
                closing = outward if grasp.slots_m else -outward
                basis = np.array([closing, _UP, np.cross(grasp.normal, _UP)])
                goals = pos + .003 * basis
                solved = _solve(arm, np.tile(anchor, (3, 1)), goals, rotation)
                offsets.append((solved - anchor) / .003)
        except (ValueError, np.linalg.LinAlgError):
            continue
        stages = [np.array([arm.current, np.r_[path[0, 0], opened]])]
        for segment, start, end in zip(path, (opened, opened, closed), (opened, closed, lifted), strict=True):
            stages.append(np.column_stack((segment, start + knots[:, None] * (end - start))))
        pinch_lift = None
        if support:
            try:
                curl_path = _solve(arm, path[2].copy(), goals_m, rotation)
            except (ValueError, np.linalg.LinAlgError):
                pass
            else:
                if np.max(np.abs(curl_path - path[2])) < .20:
                    pinch_lift = stages[-1]
                    stages[-1] = np.column_stack((curl_path, lift_hand))
        return _Path(tuple(stages), pinch_lift, -closing, offsets[0], offsets[1])
    if grasp.slots_m:
        raise _SlotUnavailable("unreachable slot or insufficient rail overlap")
    raise ValueError("carrier outside bimanual reach")


def _timeline(paths: tuple[_Path, ...], step_rad: np.ndarray,
              slots: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = 348
    knots = np.linspace(0., 1., 81)
    u = knots ** 3 * (10. + knots * (-15. + 6. * knots))
    blocks = []
    for parts in zip(*(path.stages for path in paths), strict=True):
        q = np.column_stack(parts)
        blocks.append(cubic_spline_eval(np.linspace(0., 1., len(q)), q, u))
    curled = blocks[-1]
    pinch = np.column_stack([p.stages[-1] if p.pinch_lift is None else p.pinch_lift for p in paths])
    blocks[-1] = cubic_spline_eval(np.linspace(0., 1., len(pinch)), pinch, u)
    path = np.vstack([blocks[0], *(q[1:] for q in blocks[1:])])
    minimum = np.max(np.abs(np.diff(path, axis=0)) / step_rad, axis=1)
    if minimum.sum() > steps:
        raise ValueError("Shadow approach exceeds common transport budget")
    costs = np.repeat([.8, 2.4 if slots else 1., 2.1, 2.2], len(knots) - 1)
    settle = min(8., .12 * (steps - minimum.sum()))
    durations = minimum + costs * ((steps - minimum.sum() - settle) / costs.sum())
    durations[-len(knots) + 1] += settle
    times = np.r_[0., durations.cumsum()]
    query = np.arange(1., 482.)
    rows = np.column_stack([np.interp(query, times, x) for x in path.T])
    lift = np.interp(query, times[-len(u):], u)
    if any(p.pinch_lift is None for p in paths):
        return rows, lift, np.zeros_like(rows)
    delta = curled - blocks[-1]
    extra = np.column_stack([np.interp(query, times[-len(u):], x, left=0.) for x in delta.T])
    return rows, lift, extra


def _sample(rows: np.ndarray, phase: float) -> np.ndarray:
    start = int(phase)
    alpha = phase - start
    if alpha == 0.:
        return rows[start].copy()
    return rows[start] + alpha * (rows[start + 1] - rows[start])


def _heights(points_m: np.ndarray, normal: np.ndarray) -> np.ndarray:
    projection = points_m @ normal
    center = .5 * (projection.min() + projection.max())
    outer = .25 * np.ptp(projection)
    levels = []
    for sign in (1., -1.):
        cap = points_m[sign * (projection - center) >= outer, 2]
        levels.append(.5 * (float(cap.min()) + float(cap.max())))
    return np.array(levels)


class Candidate:

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 2 or any(b.hand_dof != 22 or not b.kinematic_joints for b in bodies):
            raise ValueError("expected two calibrated Shadow hands")
        self.bodies = bodies
        self.limits = _command_limits(bodies).T
        rates = []
        for body in bodies:
            speed = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
            for j, name in enumerate(body.joint_names):
                cap = 3.14 if j < body.arm_dof else 5.
                rates.append(min(speed.get(name) or cap, cap))
        self.step_rad = np.array(rates) / 120.
        self.adjust_m = np.zeros((2, 3))
        self.retry = False

    def begin_retry(self, index: int) -> None:
        self.retry = index > 0

    def _plan(self, grasp: _Grasp, xyz_m: np.ndarray) -> None:
        paths = tuple(_plan_arm(arm, grasp, i, xyz_m) for i, arm in enumerate(self.arms))
        self.rows, self.lift, self.curl_delta = _timeline(paths, self.step_rad, bool(grasp.slots_m))
        self.grasp = grasp
        self.paths = paths
        self.low_retry = grasp.retry and grasp.thin and np.ptp(xyz_m[:, 2]) < .035
        self.narrow_wall = grasp.thin and np.ptp(xyz_m @ np.cross(grasp.normal, _UP)) < .078
        if self.low_retry:
            self._extend_lift(.025)
        elif grasp.steep:
            self._extend_lift(.015)

    def _extend_lift(self, extra_m: float) -> None:
        moving = np.flatnonzero(self.lift > 0.)
        if not len(moving):
            return
        indices = moving[:np.argmax(self.lift[moving]) + 1]
        extended = self.rows[indices].copy()
        for arm in self.arms:
            idx = arm.indices[:arm.arm_dof]
            seeds = extended[:, idx]
            xyz_m, rotation = forward_kinematics(arm.chain, seeds, arm.base)
            targets_m = xyz_m + extra_m * self.lift[indices, None] * _UP
            try:
                solved = _solve(arm, seeds, targets_m, rotation)
            except (ValueError, np.linalg.LinAlgError):
                return
            if np.max(abs(solved - seeds)) > .18:
                return
            extended[:, idx] = solved
        self.rows[indices] = extended
        self.rows[indices[-1]:] = extended[-1]

    def _start(self, frame: CloudFrame) -> None:
        xyz = frame.targets_m[0]
        z = frame.environment_m[:, 2]
        floor_m = _plane(z[z <= np.median(xyz[:, 2])])
        self.previous = np.clip(frame.q_rad, *self.limits)
        self.arms = (_calibrate(self.bodies[0], 0, self.previous),
                     _calibrate(self.bodies[1], len(self.bodies[0].joint_names), self.previous))
        baseline = np.subtract(self.arms[0].base.xyz_m, self.arms[1].base.xyz_m)
        first = _fit(xyz, baseline, floor_m)
        planned = False
        if self.retry:
            try:
                self._plan(_retry_grasp(xyz, first), xyz)
                planned = True
            except (ValueError, np.linalg.LinAlgError):
                pass
        if not planned:
            try:
                self._plan(first, xyz)
            except _SlotUnavailable:
                self._plan(replace(first, slots_m=()), xyz)
        self.pinch_z_m = np.zeros(2)
        self.delay_ticks = 0.
        self.brake = 0.
        self.down_ticks = 0
        self.release = 0.
        self.support_ticks = 0
        self.curl_weight = 0.
        self.z_m = _heights(xyz, self.grasp.normal)
        self.tangent = np.cross(self.grasp.normal, _UP)
        self.center_m = np.median(xyz @ self.tangent)
        self.adjust_m.fill(0.)
        self.peak_rise_m = 0.
        self.best_height_m = np.full(2, -np.inf)
        self.regrip_m = np.zeros(2)
        self.brace_m = 0.
        self.extension_m = 0.
        self.uneven_wall = (np.ptp(self.grasp.contacts_m[:, 2]) > .015 and not self.grasp.rails
                            and np.ptp(xyz[:, 2]) > .10)
        self.low_wall = self.grasp.thin and not self.retry and not np.any(
            self.grasp.contacts_m[:, 2] > floor_m + .005)
        self.close_tick = int(np.argmax(self.lift > 0.))

    def _follow(self, xyz: np.ndarray) -> float:
        drift_m = np.median(xyz @ self.tangent) - self.center_m
        return float(np.sign(drift_m) * np.clip(.78 * (abs(drift_m) - .006), 0., .025))

    def _correct(self, frame: CloudFrame, row: np.ndarray, rise: float) -> None:
        heights_m = _heights(frame.targets_m[0], self.grasp.normal) - self.z_m
        mean_m = heights_m.mean()
        self.peak_rise_m = max(self.peak_rise_m, float(mean_m))
        drop_m = self.peak_rise_m - mean_m
        lift_m = .155 if self.grasp.thin else .162
        slip_m = np.clip(lift_m * rise - mean_m - .014, 0., .035)
        follow_m = self._follow(frame.targets_m[0])
        positions = []
        for arm in self.arms:
            idx = arm.indices[:arm.arm_dof]
            pair = np.array([frame.q_rad[idx], self.previous[idx]])
            positions.append(forward_kinematics(arm.chain, pair, arm.base)[0])
        if frame.tick == self.close_tick:
            self.pinch_z_m = np.array([p[0, 2] for p in positions])
        lag_m = np.array([(p[0] - p[1]) @ path.normal for p, path in zip(positions, self.paths, strict=True)])
        wrist_rise_m = np.array([p[0, 2] for p in positions]) - self.pinch_z_m
        phase = frame.tick - self.delay_ticks
        if self.retry and rise < .35 and wrist_rise_m.min() > .010 and heights_m.max() < .003:
            lag_rad = np.abs(self.previous - frame.q_rad)
            if any(lag_rad[arm.indices[arm.arm_dof:]].max() < .025 for arm in self.arms):
                self.delay_ticks = min(14., self.delay_ticks + 1.)
                self.brace_m = min(.009, self.brace_m + .0006)
        if not self.retry and not self.grasp.slots_m:
            loss_m = wrist_rise_m - np.maximum(0., heights_m)
            low = self.grasp.thin or self.grasp.steep or any(self.grasp.shallow_hook(i) for i in range(2))
            if low and rise < .78 and self.delay_ticks < 12.:
                target = np.clip((loss_m.max() - .005) / .010, 0., .8)
                self.brake += np.clip(target - self.brake, -.15, .15)
                self.delay_ticks = min(12., self.delay_ticks + self.brake)
            clear = low and rise > .65 and np.min(wrist_rise_m) > .080 and np.max(heights_m) < .010
            self.down_ticks = self.down_ticks + 1 if clear else 0
            if self.down_ticks >= 8:
                self.release = min(1., self.release + .025)
        if not self.grasp.rails:
            if self.support_ticks < 4 and rise < .18:
                tracking = (np.all(heights_m > .006) and np.all(wrist_rise_m > .006)
                            and np.max(np.abs(heights_m - wrist_rise_m)) < .005
                            and np.max(np.abs(lag_m)) < .006)
                self.support_ticks = self.support_ticks + 1 if tracking else 0
            if self.support_ticks == 4:
                self.curl_weight = min(1., self.curl_weight + .05)
                row += self.curl_weight * _sample(self.curl_delta, phase)
        wrist_lead_m = wrist_rise_m - heights_m
        supported = (not self.retry and not self.grasp.thin and not self.grasp.slots_m
                     and not self.grasp.steep and heights_m.min() > .090)
        slipping = supported and wrist_lead_m.max() > .018 and (drop_m > .010 or np.ptp(heights_m) > .018)
        if supported and not self.grasp.rails and not self.uneven_wall and drop_m < .012:
            deficit_m = lift_m * rise - mean_m
            self.extension_m += np.clip(deficit_m - .045 - self.extension_m, 0., .00065)
            self.extension_m = min(self.extension_m, .024)
        if slipping or (self.peak_rise_m > .10 and mean_m > .05 and drop_m > .016 and not self.grasp.slots_m):
            self.brace_m = min(.009, self.brace_m + .0006)
        elif self.narrow_wall and heights_m.min() > .003:
            self.brace_m = min(.009, self.brace_m + .00048)
        elif (self.low_retry or self.uneven_wall or self.low_wall) and heights_m.min() > .010:
            differential_m = np.max(wrist_rise_m - heights_m)
            loss_m = max(differential_m, .5 * np.ptp(heights_m))
            reserve_m = np.clip(.65 * (loss_m - .015), 0., .007)
            if self.low_retry or self.low_wall:
                reserve_m = max(reserve_m, .004 * np.clip((mean_m - .012) / .035, 0., 1.))
            self.brace_m += np.clip(reserve_m - self.brace_m, 0., .00048)
        for i, (arm, path) in enumerate(zip(self.arms, self.paths, strict=True)):
            idx = arm.indices[:arm.arm_dof]
            distal = arm.indices[arm.distal_local_indices()]
            flex_error_rad = np.median(self.previous[distal] - frame.q_rad[distal])
            preload_m = (.002 if self.grasp.rails else .004) + .34 * slip_m
            relief_m = max(0., lag_m[i] - .008) + .04 * max(0., flex_error_rad - .18)
            relative_m = heights_m[i] - positions[i][0, 2]
            if mean_m > .025:
                self.best_height_m[i] = max(self.best_height_m[i], relative_m)
            loss_m = max(0., self.best_height_m[i] - relative_m - .002)
            low_edge = self.grasp.low and not self.grasp.rails
            if not self.retry and rise < .5 and (low_edge or self.grasp.shallow_hook(i)):
                wrist_m = positions[i][0, 2] - self.pinch_z_m[i]
                lagging_m = wrist_m - max(0., heights_m[i]) - .004
                if lag_m[i] < .026 and flex_error_rad < .12:
                    loss_m = max(loss_m, min(.010, lagging_m))
            target_m = np.clip(.70 * loss_m, 0., .009)
            self.regrip_m[i] += np.clip(target_m - self.regrip_m[i], -.00010, .00055)
            reserve_m = self.regrip_m[i]
            if not self.grasp.rails:
                blocked_m = max(0., lag_m[i] - self.adjust_m[i, 0])
                if blocked_m > .012 and flex_error_rad < .15:
                    relief_m = min(relief_m, .004 + .45 * max(0., blocked_m - .020))
            brace_m = self.brace_m * np.clip((.13 - flex_error_rad) / .06, 0., 1.)
            compression_m = np.clip(preload_m + reserve_m + brace_m - relief_m, -.012, .019 + brace_m)
            low_end = self.grasp.steep and i == np.argmin(self.grasp.contacts_m[:, 2])
            if low_end:
                edge_m = np.max((frame.targets_m[0] - self.grasp.contacts_m[i]) @ path.normal)
                unloaded = np.clip((.12 - flex_error_rad) / .08, 0., 1.)
                compression_m += unloaded * np.clip(-edge_m - .003, 0., .045)
            local = arm.distal_local_indices()
            curl_rad = 11. * max(0., reserve_m - .35 * relief_m) + 13. * brace_m
            if self.release > 0.:
                compression_m = min(compression_m, (1. - self.release) * .019)
                curl_rad *= 1. - self.release
            if not self.grasp.slots_m:
                row[distal] += arm.tightening_delta(local, row[distal], curl_rad)
            tilt_m = mean_m - heights_m[i]
            balance_m = np.clip(tilt_m, -.028, .028) if self.grasp.steep else np.clip(.52 * tilt_m, -.012, .012)
            desired = np.array([compression_m, balance_m + .3 * slip_m + self.extension_m, follow_m])
            rates_m = np.array([.00055 if reserve_m > 0. else .00036, .00036, .00036])
            if self.grasp.steep:
                rates_m[1] = .00085
            if low_end and compression_m > self.adjust_m[i, 0]:
                rates_m[0] = .0009 + .0009 * unloaded
            self.adjust_m[i] += np.clip(desired - self.adjust_m[i], -rates_m, rates_m)
            response = path.grip_rad_m + rise * (path.lift_rad_m - path.grip_rad_m)
            row[idx] += self.adjust_m[i] @ response

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self._start(frame)
        phase = frame.tick - self.delay_ticks
        row = _sample(self.rows, phase)
        rise = float(_sample(self.lift, phase))
        if frame.tick < 120:
            self.z_m = _heights(frame.targets_m[0], self.grasp.normal)
        if rise > 0.:
            self._correct(frame, row, rise)
        elif not self.grasp.rails and self.close_tick - 28 <= frame.tick < self.close_tick:
            follow_m = np.clip(self._follow(frame.targets_m[0]), -.008, .008)
            self.adjust_m[:, 2] += np.clip(follow_m - self.adjust_m[:, 2], -.00036, .00036)
            for arm, path in zip(self.arms, self.paths, strict=True):
                row[arm.indices[:arm.arm_dof]] += self.adjust_m[0, 2] * path.grip_rad_m[2]
        command = self.previous + np.clip(row - self.previous, -self.step_rad, self.step_rad)
        self.previous = np.clip(command, *self.limits)
        return self.previous.copy()

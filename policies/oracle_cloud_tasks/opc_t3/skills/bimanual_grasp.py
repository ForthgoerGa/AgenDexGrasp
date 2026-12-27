from dataclasses import replace

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, Pose7D, TaskPublicSpec
from dg_primitives import (
    euler_xyz_to_matrix, forward_kinematics, matrix_to_quat_wxyz, solve_independent_dls_ik,
    compute_bounds, grasp_approach_basis, quat_wxyz_to_matrix, smoothstep_quintic,
)

from ._motion import (
    _ARM_ACCEL_RAD_S2, _ARM_JERK_RAD_S3, _HAND_ACCEL_RAD_S2, _HAND_JERK_RAD_S3,
    Arm, arms_for, cubic_spline_eval, motion_scale, tighten_lift, trajectory,
)


def detect_bimanual_mode(target: ObjectGeometryView) -> str:
    if not target.vertices_local_m:
        return "walls"
    points = np.asarray(target.vertices_local_m)
    low, high = compute_bounds(points)
    height = high[2] - low[2]
    width = high[1] - low[1]
    if height <= 0 or width <= 0:
        return "walls"
    top = points[:, 2] >= low[2] + .6 * height
    overhang = np.ptp(points[top, 1]) - np.ptp(points[~top, 1])
    outer = np.abs(points[:, 1] - (low[1] + high[1]) / 2) >= .47 * width
    rail = points[outer, 2]
    if overhang > max(.004, .04 * width) or (rail.min() > low[2] + .5 * height
                                             and np.ptp(rail) < .35 * height):
        return "handles"
    return "walls"


def _contact_path(arm, direction, contact, walls, table_height_m=None):
    yaw = np.arctan2(-direction[1], -direction[0])
    for pitch in (28., 35., 22.):
        canonical_rot, _, _ = grasp_approach_basis(yaw, pitch)
        palm_pos, rotation, opened = arm.preshape_for_grasp(
            contact, canonical_rot, table_height_m=table_height_m, min_tip_clearance_m=0.012,
        )
        grasp, error = arm.solve(palm_pos, rotation)
        if error > .004:
            continue
        try:
            pre = arm.waypoint(palm_pos + np.array([0., 0., .08]), rotation, grasp)
            reach = arm.waypoint(palm_pos + np.array([0., 0., .16]), rotation, pre)
            inward_pinch = .032 if arm.tree is not None else .057
            inward_support = .020 if arm.tree is not None else .030
            pinch = palm_pos - inward_pinch * direction if walls else palm_pos
            close = arm.waypoint(pinch, rotation, grasp) if walls else grasp
            # INVARIANT: Distal curl takes up the lateral preload as the support span widens.
            support = palm_pos - inward_support * direction if walls else palm_pos
            lift = arm.waypoint(support + np.array([0., 0., .16]), rotation, close)
        except ValueError:
            continue
        closed = arm.closed()
        return (np.r_[reach, opened], np.r_[pre, opened], np.r_[grasp, opened],
                np.r_[close, closed], np.r_[lift, closed])
    raise ValueError("unreachable bimanual contact")


def _straight_wall_path(chunks: tuple[ActionChunk, ...], arms: tuple[Arm, ...],
                        hz: float) -> tuple[ActionChunk, ...]:
    result = list(chunks)
    for index, nodes in ((3, 13), (4, 21)):
        chunk = chunks[index]
        rows = np.array(chunk.targets_rad)
        phase = smoothstep_quintic(len(rows))
        knots = np.linspace(0., 1., nodes)
        for arm in arms:
            indices = arm.indices[:arm.arm_dof]
            start = np.array(chunks[index-1].targets_rad[-1])[indices]
            end = rows[-1, indices]
            p, r = forward_kinematics(arm.chain, start, arm.base)
            goal, _ = forward_kinematics(arm.chain, end, arm.base)
            targets = p + knots[:, None]*(goal-p)
            seeds = start + knots[:, None]*(end-start)
            path = solve_independent_dls_ik(arm.chain, seeds, targets, r, arm.base,
                                            joint_limits_rad=arm.limits[:arm.arm_dof], limit_margin_rad=0.)
            path[0], path[-1] = start, end
            actual, _ = forward_kinematics(arm.chain, path, arm.base)
            if np.max(np.linalg.norm(actual-targets, axis=1)) > .003:
                return chunks
            samples = cubic_spline_eval(knots, path, phase)
            if (motion_scale(samples, start, hz, arm.arm_speed_rad_s(constrained=True),
                             _ARM_ACCEL_RAD_S2, _ARM_JERK_RAD_S3) > 1.
                    or np.any(samples != np.clip(samples, *arm.limits[:arm.arm_dof].T))):
                return chunks
            rows[:, indices] = samples
        result[index] = replace(chunk, targets_rad=tuple(map(tuple, rows)))
    return tuple(result)


def plan_bimanual_grasp(
    spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
) -> tuple[ActionChunk, ...]:
    if target.handle_id not in spec.target_handles or target.pose_world is None:
        raise ValueError("invalid target")
    arms = arms_for(spec, obs, 2)
    walls = detect_bimanual_mode(target) == "walls"
    if target.vertices_local_m:
        low, high = compute_bounds(target.vertices_local_m)
    elif target.bbox_extents_m:
        high = np.asarray(target.bbox_extents_m) / 2
        low = -high
    else:
        raise ValueError("missing target geometry")
    rotation = quat_wxyz_to_matrix(target.pose_world.quat_wxyz)
    center = target.pose_world.xyz_m + rotation @ ((low + high) / 2)
    axis = rotation[:, 1]
    hy = (high[1] - low[1]) / 2
    distance = max(.06, hy - .035) if walls else hy
    sign = 1 if (np.subtract(arms[0].base.xyz_m, arms[1].base.xyz_m) @ axis) >= 0 else -1
    paths = []
    for arm, direction in zip(arms, (sign * axis, -sign * axis)):
        contact = center + distance * direction
        if not walls:
            vertices = np.asarray(target.vertices_local_m)
            side = vertices[:, 1] if direction @ axis > 0 else -vertices[:, 1]
            rail = vertices[side > side.max() - .01]
            contact = target.pose_world.xyz_m + rotation @ rail.mean(axis=0)
        paths.append(_contact_path(arm, direction, contact, walls, spec.table_height_m))
    names = ("reach", "pregrasp", "grasp", "close", "lift")
    phases = [(name, np.concatenate(rows)) for name, rows in zip(names, zip(*paths))]
    chunks = trajectory(spec, obs, arms, phases)
    if walls:
        chunks = _straight_wall_path(chunks, arms, spec.control_hz)
        return tighten_lift(chunks, arms, 12, .095)
    return chunks


def apply_bimanual_catch_up(
    spec: TaskPublicSpec, obs: ObservationFrame, initial_z_m: float, hold_chunk: ActionChunk,
) -> ActionChunk:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    target = next((o for o in obs.objects if o.handle_id in spec.target_handles), None)
    if (target is None or target.pose_world is None
            or target.pose_world.xyz_m[2] >= initial_z_m + .009):
        return hold_chunk
    arms = arms_for(spec, obs, 2)
    rows = np.array(hold_chunk.targets_rad, dtype=float)
    phase = smoothstep_quintic(len(rows))
    for arm in arms:
        local = arm.distal_local_indices()
        distal = arm.indices[local]
        if not len(local):
            continue
        delta = arm.tightening_delta(local, rows[-1, distal], .07)
        rows[:, distal] += phase[:, None] * delta
        if motion_scale(rows[:, distal], np.asarray(hold_chunk.targets_rad[0])[distal], spec.control_hz,
                        arm.hand_speed_rad_s(local), _HAND_ACCEL_RAD_S2, _HAND_JERK_RAD_S3) > 1.:
            return hold_chunk
    return replace(hold_chunk, targets_rad=tuple(map(tuple, rows)))


def apply_bimanual_pitch_follow(
    spec: TaskPublicSpec, obs: ObservationFrame, initial_pose: Pose7D, hold_chunk: ActionChunk,
) -> ActionChunk:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    target = next((o for o in obs.objects if o.handle_id in spec.target_handles), None)
    if target is None or target.pose_world is None or detect_bimanual_mode(target) != "walls":
        return hold_chunk
    measured = target.pose_world
    rotation = quat_wxyz_to_matrix(measured.quat_wxyz)
    rise = measured.xyz_m[2] - initial_pose.xyz_m[2]
    if rise >= .035:
        pitch = np.arctan2(rotation[0, 2], rotation[2, 2])
        if not .09 <= abs(pitch) <= .85:
            return hold_chunk
        correction = np.clip(-.62*pitch, -.24, .24)
    else:
        quat = matrix_to_quat_wxyz(rotation)
        norm = np.linalg.norm(quat[1:])
        pitch = 2*np.arctan2(norm, quat[0])*quat[2]/max(norm, 1e-15)
        correction = np.clip(-.48*pitch, -.37, .37)
        if abs(correction) < .025:
            return hold_chunk
    rows = np.array(hold_chunk.targets_rad, dtype=float)
    if len(rows) < 2:
        return hold_chunk
    phase = smoothstep_quintic(len(rows))
    knots = np.linspace(0., 1., 9)
    angles = correction * knots
    turns = np.array([euler_xyz_to_matrix(0., angle, 0.) for angle in angles])
    for arm in arms_for(spec, obs, 2):
        indices = arm.indices[:arm.arm_dof]
        if not np.all(rows[:, indices] == rows[0, indices]):
            return hold_chunk
        reference = np.tile(rows[0, indices], (len(knots), 1))
        positions, rotations = forward_kinematics(arm.chain, reference, arm.base)
        centers = np.tile(np.asarray(measured.xyz_m, dtype=float), (len(knots), 1))
        centers[:, 2] += positions[:, 2] - positions[0, 2]
        goals = centers + np.einsum("ijk,ik->ij", turns, positions-centers)
        orientations = turns @ rotations
        path = solve_independent_dls_ik(arm.chain, reference, goals, orientations, arm.base,
                                        joint_limits_rad=arm.limits[:arm.arm_dof], limit_margin_rad=0.)
        path[0] = reference[0]
        actual, frames = forward_kinematics(arm.chain, path, arm.base)
        samples = cubic_spline_eval(knots, path, phase)
        if (motion_scale(samples, reference[0], spec.control_hz, arm.arm_speed_rad_s(constrained=True),
                         _ARM_ACCEL_RAD_S2, _ARM_JERK_RAD_S3) > 1.
                or np.any(samples != np.clip(samples, *arm.limits[:arm.arm_dof].T))
                or np.max(np.abs(np.diff(samples, axis=0))) > .014
                or np.max(np.linalg.norm(actual-goals, axis=1)) > .003
                or np.max(np.linalg.norm(frames-orientations, axis=(1, 2))) > .01):
            return hold_chunk
        rows[:, indices] = samples
    return replace(hold_chunk, targets_rad=tuple(map(tuple, rows)))

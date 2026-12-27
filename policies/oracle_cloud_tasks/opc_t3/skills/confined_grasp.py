import time

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import (
    compute_bounds, euler_xyz_to_matrix, forward_kinematics, grasp_approach_basis,
    inverse_kinematics, top_clearance_blocked,
)

from ._motion import Arm, arms_for, palmar_grasp_basis, single_plan, trajectory
from .general_grasp import plan_general_grasp


def _robot_spheres_world(
    arm: Arm,
    q_robot: np.ndarray,
    *,
    finger_radius_m: float = 0.011,
    palm_radius_m: float = 0.032,
    wrist_radius_m: float = 0.038,
    arm_radius_m: float = 0.056,
) -> tuple[np.ndarray, np.ndarray]:
    if arm.tree is None:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float)
    q = np.asarray(q_robot, dtype=float)
    q_active = q[list(arm.active_order)] if arm.active_order else q
    frames = arm.tree.link_transforms(q_active, arm.base)
    if arm.link_collision_spheres:
        grouped: dict[str, tuple[list[tuple[float, float, float]], list[float]]] = {}
        for link_name, center_local, radius in arm.link_collision_spheres:
            if link_name in frames:
                c_list, r_list = grouped.setdefault(link_name, ([], []))
                c_list.append(center_local)
                r_list.append(float(radius))
        if grouped:
            pts_chunks = []
            rad_chunks = []
            for link_name, (c_list, r_list) in grouped.items():
                t_link = frames[link_name]
                pts_chunks.append(np.asarray(c_list, dtype=float) @ t_link[:3, :3].T + t_link[:3, 3])
                rad_chunks.append(np.asarray(r_list, dtype=float))
            return np.vstack(pts_chunks), np.concatenate(rad_chunks)
    palm_desc = {arm.palm_link}
    hand_edges: list[tuple[str, str]] = []
    arm_joints = []
    for joint in arm.tree._ordered:
        if joint.parent in palm_desc:
            palm_desc.add(joint.child)
            hand_edges.append((joint.parent, joint.child))
        else:
            arm_joints.append(joint)
    last_arm_name = arm.chain.arm_joint_names[-1] if arm.chain.arm_joint_names else ""
    last_arm_idx = max(
        (i for i, j in enumerate(arm_joints) if j.name == last_arm_name),
        default=max(0, len(arm_joints) - 2),
    )
    pts: list[np.ndarray] = []
    radii: list[float] = []
    palm_t = frames[arm.palm_link]
    palm_p = palm_t[:3, 3]
    palm_r = palm_t[:3, :3]
    pts.append(palm_p)
    radii.append(palm_radius_m)
    for local_off in ((0.0, 0.0, 0.045), (0.0, 0.0, 0.075)):
        pts.append(palm_p + palm_r @ np.array(local_off, dtype=float))
        radii.append(0.030)
    for parent, child in hand_edges:
        p0, p1 = frames[parent][:3, 3], frames[child][:3, 3]
        seg = float(np.linalg.norm(p1 - p0))
        if seg < 1e-4:
            continue
        is_back = "back" in child.lower() or "ee" in child.lower()
        r = 0.028 if is_back else finger_radius_m
        for alpha in (0.35, 0.7, 1.0):
            pts.append(p0 + alpha * (p1 - p0))
            radii.append(r)
    for edge_idx, joint in enumerate(arm_joints):
        p0 = frames[joint.parent][:3, 3]
        p1 = frames[joint.child][:3, 3]
        seg = float(np.linalg.norm(p1 - p0))
        is_mount = edge_idx > last_arm_idx or joint.child == arm.palm_link
        if is_mount:
            r = wrist_radius_m
        elif edge_idx in (last_arm_idx - 1, last_arm_idx):
            r = 0.066
        else:
            r = arm_radius_m
        if seg < 1e-4:
            pts.append(p1)
            radii.append(r)
            continue
        alphas = (0.0, 0.25, 0.5, 0.75, 1.0) if r > arm_radius_m else (0.0, 0.35, 0.7, 1.0)
        for alpha in alphas:
            pts.append(p0 + alpha * (p1 - p0))
            radii.append(r)
    return np.asarray(pts, dtype=float), np.asarray(radii, dtype=float)


def _min_robot_fixture_clearance(
    arm: Arm,
    q_robot: np.ndarray,
    fixture_boxes: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    if not fixture_boxes or arm.tree is None:
        return np.inf
    world, radii = _robot_spheres_world(arm, q_robot)
    best = np.inf
    for lo, hi in fixture_boxes:
        clamped = np.clip(world, lo, hi)
        gaps = np.linalg.norm(world - clamped, axis=1) - radii
        best = min(best, float(gaps.min()))
    return float(best)


def _fixture_box_penalty(arm: Arm, palm_pos: np.ndarray, palm_rot: np.ndarray,
                         q_hand: np.ndarray, fixtures: tuple[ObjectGeometryView, ...]) -> float:
    if not fixtures or arm.tree is None:
        return 0.0
    pts, radii = arm.collision_spheres(q_hand, finger_radius_m=0.018, palm_radius_m=0.042)
    world = pts @ palm_rot.T + palm_pos
    penalty = 0.0
    for fx in fixtures:
        lo, hi = compute_bounds(fx)
        clamped = np.clip(world, lo, hi)
        dist = np.linalg.norm(world - clamped, axis=1) - radii
        min_gap = float(dist.min())
        if min_gap < 0.012:
            penalty += float(np.clip((0.012 - dist) / 0.015, 0.0, 3.0).sum()) + 25.0 * max(0.0, 0.005 - min_gap)
    return penalty


def _trajectory_clears_fixtures(
    arm: Arm,
    chunks: tuple[ActionChunk, ...],
    fixtures: tuple[ObjectGeometryView, ...],
    *,
    margin_m: float = 0.002,
) -> bool:
    if not fixtures or arm.tree is None:
        return True
    boxes = [compute_bounds(fx) for fx in fixtures]
    init_gap = _min_robot_fixture_clearance(arm, arm.current, boxes)
    escaped = init_gap >= margin_m
    for chunk_idx, chunk in enumerate(chunks):
        rows = np.asarray(chunk.targets_rad, dtype=float)
        if len(rows) == 0:
            continue
        check_indices = (len(rows) // 2, len(rows) - 1) if (chunk_idx == 0 and not escaped) else (0, len(rows) // 2, len(rows) - 1)
        for idx in check_indices:
            if _min_robot_fixture_clearance(arm, rows[idx, arm.indices], boxes) < margin_m:
                return False
    prev_gap = init_gap
    prev_q = arm.current
    for chunk_idx, chunk in enumerate(chunks):
        rows = np.asarray(chunk.targets_rad, dtype=float)
        if len(rows) == 0:
            continue
        phase = chunk.action_id.split(":")[-1]
        sample_indices = (0, len(rows) - 1) if phase == "hold" else range(len(rows))
        for idx in sample_indices:
            q_cur = rows[idx, arm.indices]
            if escaped:
                mid = 0.5 * (prev_q + q_cur)
                if _min_robot_fixture_clearance(arm, mid, boxes) < margin_m:
                    return False
            gap = _min_robot_fixture_clearance(arm, q_cur, boxes)
            if not escaped:
                if chunk_idx > 0 or idx >= max(1, len(rows) // 2):
                    if gap < margin_m:
                        return False
                    escaped = True
                elif gap >= margin_m:
                    escaped = True
                elif gap < prev_gap - 5e-4:
                    return False
                prev_gap = max(prev_gap, gap)
            elif gap < margin_m:
                return False
            prev_q = q_cur
    return True


def _hand_z_bounds(arm: Arm, palm_pos: np.ndarray, palm_rot: np.ndarray, q_hand: np.ndarray) -> tuple[float, float]:
    if arm.tree is None:
        return float(palm_pos[2]), float(palm_pos[2])
    pts, radii = arm.collision_spheres(q_hand, finger_radius_m=0.018, palm_radius_m=0.042)
    z = (pts @ palm_rot.T + palm_pos)[:, 2]
    return float(np.min(z - radii)), float(np.max(z + radii))


def _solve_arm_pose(arm: Arm, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray, tol: float = 0.012) -> np.ndarray | None:
    q = inverse_kinematics(arm.chain, seed, pos, rot, arm.base, joint_limits_rad=arm.limits[:arm.arm_dof])
    p, r = forward_kinematics(arm.chain, q, arm.base)
    if float(np.linalg.norm(p - pos) + 0.25 * np.linalg.norm(r - rot)) <= tol:
        return q
    return None


def _solve_best_contact(
    arm: Arm,
    grasp: np.ndarray,
    rotation: np.ndarray,
    opened: np.ndarray,
    closed: np.ndarray,
    fx_boxes: list[tuple[np.ndarray, np.ndarray]],
    min_gap_m: float = 0.004,
) -> np.ndarray | None:
    q_cur = arm.current[:arm.arm_dof]
    q_center = q_cur.copy()
    if len(q_center) > 0:
        q_center[0] = 0.0
    seeds = [q_center, q_cur]
    if arm.arm_dof == 7:
        for j3 in (0.0, 1.4, -1.4, 2.2, -2.2):
            neutral = np.clip(
                np.array([0.0, -0.52, j3, 1.15, 0.0, 1.25, 0.0], dtype=float),
                *arm.limits[:7].T,
            )
            seeds.append(neutral)
    best_q = None
    best_gap = -np.inf
    for seed in seeds:
        q = _solve_arm_pose(arm, grasp, rotation, seed, tol=0.008)
        if q is None:
            continue
        if not fx_boxes or arm.tree is None:
            return q
        gap = min(
            _min_robot_fixture_clearance(arm, np.r_[q, opened], fx_boxes),
            _min_robot_fixture_clearance(arm, np.r_[q, closed], fx_boxes),
        )
        if gap >= min_gap_m and gap > best_gap:
            best_gap = gap
            best_q = q
            if gap >= 0.008:
                return q
    if best_q is not None:
        return best_q
    contact, err = arm.solve(grasp, rotation)
    if err > 0.008:
        return None
    if not fx_boxes or arm.tree is None:
        return contact
    gap = min(
        _min_robot_fixture_clearance(arm, np.r_[contact, opened], fx_boxes),
        _min_robot_fixture_clearance(arm, np.r_[contact, closed], fx_boxes),
    )
    return contact if gap >= min_gap_m else None


def _plan_cabinet(
    spec: TaskPublicSpec, obs: ObservationFrame, arm: Arm,
    target: ObjectGeometryView, blockers: tuple[ObjectGeometryView, ...],
) -> tuple[ActionChunk, ...]:
    deadline = time.monotonic() + min(18.0, 0.60 * obs.remaining_budget.max_wall_s)
    low, high = compute_bounds(target)
    center = (low + high) / 2.0
    if spec.extraction_aabb_m is not None:
        aabb_lo = np.asarray(spec.extraction_aabb_m[0], dtype=float)
        aabb_hi = np.asarray(spec.extraction_aabb_m[1], dtype=float)
    else:
        fx_bounds = [compute_bounds(fx) for fx in spec.fixtures]
        aabb_lo = np.array([min(b[0][0] for b in fx_bounds), -0.22, spec.table_height_m + 0.02], dtype=float)
        aabb_hi = np.array([max(b[1][0] for b in fx_bounds), 0.22, max(b[1][2] for b in fx_bounds) - 0.02], dtype=float)
    x_front = float(aabb_lo[0])
    z_floor = float(aabb_lo[2])
    z_roof = float(aabb_hi[2])
    withdraw_dx = max(0.18, float(high[0] - x_front) + 0.07)
    closed = arm.closed()
    all_obstacles = blockers + spec.fixtures
    fx_boxes = [compute_bounds(fx) for fx in spec.fixtures]
    home_p, home_r = forward_kinematics(arm.chain, arm.current[:arm.arm_dof], arm.base)
    stage_q = None
    if arm.tree is not None and min(spec.budget.max_actions, obs.remaining_budget.max_actions) >= 8:
        best_stage_gap = -np.inf
        for y_cand in (float(home_p[1]), 0.0):
            for z_cand in (min(float(home_p[2]), z_roof - 0.045), float(home_p[2]), max(float(home_p[2]) + 0.04, z_roof + 0.05)):
                pull_pos = np.array([
                    min(float(home_p[0]) - 0.08, x_front - 0.22),
                    y_cand,
                    z_cand,
                ], dtype=float)
                cand_q = _solve_arm_pose(arm, pull_pos, home_r, arm.current[:arm.arm_dof], tol=0.020)
                if cand_q is None:
                    continue
                if not fx_boxes:
                    stage_q = cand_q
                    break
                q_end = np.r_[cand_q, arm.current[arm.arm_dof:]]
                mid_gap = min(
                    _min_robot_fixture_clearance(arm, arm.current + a * (q_end - arm.current), fx_boxes)
                    for a in (0.35, 0.7, 1.0)
                )
                if mid_gap > best_stage_gap:
                    best_stage_gap = mid_gap
                    stage_q = cand_q
    candidates = []
    rolls = (-120.0, 120.0, -105.0, 105.0, -90.0, 90.0, -135.0, 135.0, -75.0, 75.0, -60.0, 60.0, -45.0, 45.0, 0.0) if arm.tree is not None else (0.0,)
    for roll_deg in rolls:
        roll_mat = euler_xyz_to_matrix(0.0, 0.0, np.deg2rad(roll_deg))
        for tilt in (6.0, 14.0):
            for yaw in (0.0, -0.22, 0.22, -0.38, 0.38):
                for dx in (0.0, -0.018):
                    for dz in (0.018, 0.032):
                        base_rot = (
                            palmar_grasp_basis(yaw, tilt)
                            if arm.tree is not None
                            else grasp_approach_basis(yaw, 90.0 - tilt)[0]
                        )
                        canonical_rot = base_rot @ roll_mat
                        goal = center + np.array([dx, 0.0, dz], dtype=float)
                        palm_pos, palm_rot, opened = arm.preshape_for_grasp(
                            goal, canonical_rot, table_height_m=z_floor, min_tip_clearance_m=0.016,
                            target_bounds=(low, high),
                        )
                        lo_open, hi_open = _hand_z_bounds(arm, palm_pos, palm_rot, opened)
                        lo_closed, hi_closed = _hand_z_bounds(arm, palm_pos, palm_rot, closed)
                        hi_hand = max(hi_open, hi_closed)
                        lo_hand = min(lo_open, lo_closed)
                        max_z = z_roof - 0.018
                        if hi_hand > max_z:
                            shift = hi_hand - max_z
                            if lo_hand - shift >= z_floor + 0.010:
                                palm_pos = palm_pos.copy()
                                palm_pos[2] -= shift
                                hi_hand -= shift
                                lo_hand -= shift
                        score = _fixture_box_penalty(arm, palm_pos, palm_rot, opened, all_obstacles)
                        score += _fixture_box_penalty(arm, palm_pos, palm_rot, closed, spec.fixtures)
                        candidates.append((score + 0.4 * abs(yaw) + 0.01 * abs(tilt - 6.0) + 1.0 * abs(dz - 0.020) + 1.5 * abs(dx),
                                           palm_pos, palm_rot, opened, hi_hand))
    tried = 0
    for _, grasp, rotation, opened, hi_hand in sorted(candidates, key=lambda item: item[0]):
        if tried >= 48 or time.monotonic() >= deadline:
            break
        contact = _solve_best_contact(arm, grasp, rotation, opened, closed, fx_boxes, min_gap_m=0.0002)
        if contact is None:
            continue
        tried += 1
        shelf_lift = float(np.clip(min(z_roof - 0.026 - hi_hand, z_roof - 0.028 - high[2]), 0.0, 0.022))
        reach_x = min(grasp[0] - 0.20, x_front - max(0.14, arm.finger_reach_m + 0.04))
        pre_x = min(grasp[0] - 0.07, x_front - 0.06)
        pre_pos = np.array([pre_x, grasp[1], grasp[2]], dtype=float)
        reach_pos = np.array([reach_x, grasp[1], grasp[2]], dtype=float)
        retract_pos = grasp + np.array([-max(withdraw_dx, 0.24), 0.0, shelf_lift])
        lift_pos = retract_pos + np.array([0.0, 0.0, 0.04])
        try:
            pre_q = arm.waypoint(pre_pos, rotation, contact)
            reach_q = _solve_arm_pose(arm, reach_pos, rotation, pre_q, tol=0.010)
            if reach_q is None:
                reach_q = arm.raised(reach_pos, rotation, pre_q)
            retract_q = arm.waypoint(retract_pos, rotation, contact)
            lift_q = arm.raised(lift_pos, rotation, retract_q)
            phases = []
            if stage_q is not None:
                phases.append(("stage", np.r_[stage_q, arm.current[arm.arm_dof:]]))
            phases.extend([
                ("reach", np.r_[reach_q, opened]),
                ("pregrasp", np.r_[pre_q, opened]),
                ("grasp", np.r_[contact, opened]),
                ("close", np.r_[contact, closed]),
                ("retract", np.r_[retract_q, closed]),
                ("lift", np.r_[lift_q, closed]),
            ])
            chunks = trajectory(spec, obs, (arm,), phases)
        except ValueError:
            continue
        if _trajectory_clears_fixtures(arm, chunks, spec.fixtures, margin_m=0.0002 if arm.link_collision_spheres else 0.002):
            return chunks
    raise ValueError("no collision-free cabinet extraction trajectory")


def _plan_box(
    spec: TaskPublicSpec, obs: ObservationFrame, arm: Arm,
    target: ObjectGeometryView, blockers: tuple[ObjectGeometryView, ...],
) -> tuple[ActionChunk, ...]:
    deadline = time.monotonic() + min(18.0, 0.60 * obs.remaining_budget.max_wall_s)
    low, high = compute_bounds(target)
    center = (low + high) / 2.0
    z_floor = spec.table_height_m + 0.015
    rim_z = spec.table_height_m + 0.22
    box_center_xy = center[:2].copy()
    box_x_min = float(center[0]) - 0.16
    if spec.fixtures:
        bounds = [compute_bounds(fx) for fx in spec.fixtures]
        tops = [float(hi[2]) for _, hi in bounds]
        z_floor = min(tops)
        rim_z = max(tops)
        box_x_min = min(float(lo[0]) for lo, _ in bounds)
        box_center_xy = np.array([
            0.5 * (box_x_min + max(float(hi[0]) for _, hi in bounds)),
            0.5 * (min(float(lo[1]) for lo, _ in bounds) + max(float(hi[1]) for _, hi in bounds)),
        ], dtype=float)
    min_extract_z = float(spec.extraction_min_z_m) if spec.extraction_min_z_m is not None else rim_z + 0.02
    lift_m = max(0.24, float(min_extract_z + 0.055 - low[2]))
    closed = arm.closed()
    all_obstacles = blockers + spec.fixtures
    fx_boxes = [compute_bounds(fx) for fx in spec.fixtures]
    home_p, home_r = forward_kinematics(arm.chain, arm.current[:arm.arm_dof], arm.base)
    stage_q = None
    if arm.tree is not None and min(spec.budget.max_actions, obs.remaining_budget.max_actions) >= 7:
        y_away = float(home_p[1]) + (-0.04 if home_p[1] < box_center_xy[1] else 0.04)
        best_stage_gap = -np.inf
        for cand_pos in (
            np.array([min(float(home_p[0]) - 0.06, box_x_min - 0.09), y_away, max(float(home_p[2]) + 0.16, rim_z + 0.20)], dtype=float),
            np.array([min(float(home_p[0]), box_center_xy[0] - 0.10), float(home_p[1]), max(float(home_p[2]) + 0.16, rim_z + 0.18)], dtype=float),
        ):
            cand_q = _solve_arm_pose(arm, cand_pos, home_r, arm.current[:arm.arm_dof], tol=0.025)
            if cand_q is None:
                continue
            if not fx_boxes:
                stage_q = cand_q
                break
            q_end = np.r_[cand_q, arm.current[arm.arm_dof:]]
            mid_gap = min(
                _min_robot_fixture_clearance(arm, arm.current + a * (q_end - arm.current), fx_boxes)
                for a in (0.35, 0.7, 1.0)
            )
            if mid_gap > best_stage_gap:
                best_stage_gap = mid_gap
                stage_q = cand_q
    inward_xy = box_center_xy - center[:2]
    inward_norm = float(np.linalg.norm(inward_xy))
    inward_dir = inward_xy / inward_norm if inward_norm > 1e-4 else np.zeros(2, dtype=float)
    candidates = []
    for nudge in (0.0, 0.025, 0.055, 0.085, 0.115):
        goal_xy = center[:2] + nudge * inward_dir
        for dz in (0.0, 0.025, 0.050):
            goal = np.array([goal_xy[0], goal_xy[1], center[2] + dz], dtype=float)
            for tilt in (80.0, 90.0, 68.0, 54.0):
                for yaw in np.arange(12) * (np.pi / 6.0):
                    canonical_rot = (
                        palmar_grasp_basis(float(yaw), tilt)
                        if arm.tree is not None
                        else grasp_approach_basis(float(yaw), 90.0 - tilt)[0]
                    )
                    palm_pos, palm_rot, opened = arm.preshape_for_grasp(
                        goal, canonical_rot, table_height_m=z_floor, min_tip_clearance_m=0.010,
                    )
                    score = _fixture_box_penalty(arm, palm_pos, palm_rot, opened, all_obstacles)
                    score += _fixture_box_penalty(arm, palm_pos, palm_rot, closed, spec.fixtures)
                    candidates.append((score + 0.003 * abs(tilt - 80.0) + 0.35 * nudge + 0.6 * dz, palm_pos, palm_rot, opened))
    tried = 0
    for _, grasp, rotation, opened in sorted(candidates, key=lambda item: item[0]):
        if tried >= 48 or time.monotonic() >= deadline:
            break
        contact = _solve_best_contact(arm, grasp, rotation, opened, closed, fx_boxes, min_gap_m=0.0002)
        if contact is None:
            continue
        tried += 1
        lo_open_at_zero, _ = _hand_z_bounds(arm, np.zeros(3, dtype=float), rotation, opened)
        above_rim_z = max(grasp[2] + 0.16, rim_z + 0.075 - lo_open_at_zero)
        pre_z = max(grasp[2] + 0.08, 0.5 * (grasp[2] + above_rim_z))
        entry_shift = min(0.035, 0.35 * inward_norm) * inward_dir
        pre_pos = np.array([grasp[0] + 0.5 * entry_shift[0], grasp[1] + 0.5 * entry_shift[1], pre_z], dtype=float)
        reach_pos = np.array([grasp[0] + entry_shift[0], grasp[1] + entry_shift[1], above_rim_z], dtype=float)
        lift_pos = np.array([grasp[0] + entry_shift[0], grasp[1] + entry_shift[1], grasp[2] + lift_m], dtype=float)
        chunks = None
        try:
            pre_q = arm.waypoint(pre_pos, rotation, contact)
            reach_q = arm.raised(reach_pos, rotation, pre_q)
            lift_q = arm.raised(lift_pos, rotation, contact)
            phases = []
            if stage_q is not None:
                phases.append(("stage", np.r_[stage_q, arm.current[arm.arm_dof:]]))
            phases.extend([
                ("reach", np.r_[reach_q, opened]),
                ("pregrasp", np.r_[pre_q, opened]),
                ("grasp", np.r_[contact, opened]),
                ("close", np.r_[contact, closed]),
                ("lift", np.r_[lift_q, closed]),
            ])
            chunks = trajectory(spec, obs, (arm,), phases)
        except ValueError:
            try:
                chunks = single_plan(
                    spec, obs, arm, rotation, grasp, contact, closed,
                    preshape=opened, lift_m=lift_m,
                )
            except ValueError:
                continue
        if _trajectory_clears_fixtures(arm, chunks, spec.fixtures, margin_m=0.0002 if arm.link_collision_spheres else 0.002):
            return chunks
    raise ValueError("no collision-free box extraction trajectory")


def plan_confined_grasp(
    spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
    blockers: tuple[ObjectGeometryView, ...],
) -> tuple[ActionChunk, ...]:
    if not obs.valid or obs.track != spec.track or target.handle_id not in spec.target_handles:
        raise ValueError("invalid observation or target")
    if not spec.fixtures and spec.extraction_aabb_m is None and spec.extraction_min_z_m is None:
        return plan_general_grasp(spec, obs, target, blockers)
    arm, = arms_for(spec, obs)
    if spec.extraction_aabb_m is not None:
        return _plan_cabinet(spec, obs, arm, target, blockers)
    if spec.extraction_min_z_m is not None:
        return _plan_box(spec, obs, arm, target, blockers)
    if top_clearance_blocked(target, spec.fixtures):
        return _plan_cabinet(spec, obs, arm, target, blockers)
    return _plan_box(spec, obs, arm, target, blockers)

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import compute_bounds, corridor_clearance_m, top_clearance_blocked

from ._motion import arms_for, palmar_grasp_basis, single_plan


def _approach(target, blockers, base):
    low, high = compute_bounds(target)
    center = (low + high) / 2
    up = np.array([0., 0., 1.])
    blocked = top_clearance_blocked(target, blockers)
    if blocked:
        toward_base = np.asarray(base.xyz_m) - center
        directions = np.array([[0., -1., 0.], [0., 1., 0.], [1., 0., 0.], [-1., 0., 0.]])
        for outward in sorted(directions, key=lambda d: -d @ toward_base):
            surface = center + outward * (np.abs(outward) @ (high - center))
            reach = surface + .20 * outward
            if corridor_clearance_m(surface, reach, blockers, .035) > 0:
                x = np.cross(up, outward)
                break
        else:
            raise ValueError("all approaches blocked")
    else:
        outward = up
        surface = center + up * (high[2] - center[2])
        x = np.array([1., 0., 0.]) if high[0]-low[0] <= high[1]-low[1] else np.array([0., 1., 0.])
    z = -outward
    rotation = np.column_stack((x, np.cross(z, x), z))
    grasp = surface + .045 * outward
    retract = grasp + .16 * outward + .015 * up
    return rotation, grasp, retract if blocked else None, center, outward


def plan_general_grasp(
    spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
    blockers: tuple[ObjectGeometryView, ...],
) -> tuple[ActionChunk, ...]:
    if not obs.valid or obs.track != spec.track or target.handle_id not in spec.target_handles:
        raise ValueError("invalid observation or target")
    arm, = arms_for(spec, obs)
    all_blockers = blockers + spec.fixtures
    low, high = compute_bounds(target)
    rotation, grasp, retract, center, outward = _approach(target, all_blockers, arm.base)
    preshape = None
    approach_dir = None
    if arm.tree is not None:
        if outward[2] > 0.5:
            dx, dy = float(center[0] - arm.base.xyz_m[0]), float(center[1] - arm.base.xyz_m[1])
            base_yaw = float(np.arctan2(dy, dx))
            best_tuple = None
            for yaw in (base_yaw, base_yaw + 0.4, base_yaw - 0.4, 0.0, np.pi / 2, -np.pi / 2):
                cand_rot = palmar_grasp_basis(yaw, 22.0)
                cand_grasp, cand_palm_rot, cand_pre = arm.preshape_for_grasp(
                    center, cand_rot, table_height_m=spec.table_height_m, min_tip_clearance_m=0.006,
                    target_bounds=(low, high),
                )
                q_c, err = arm.solve(cand_grasp, cand_palm_rot, arm.current[:arm.arm_dof])
                if err <= 0.008:
                    best_tuple = (cand_grasp, cand_palm_rot, cand_pre, q_c)
                    break
            if best_tuple is not None:
                grasp, rotation, preshape, contact = best_tuple
                approach_dir = np.array([0.0, 0.0, -1.0], dtype=float)
                return single_plan(
                    spec, obs, arm, rotation, grasp, contact, arm.closed(),
                    retract=None, preshape=preshape, approach_dir=approach_dir,
                )
        grasp, rotation, preshape = arm.preshape_for_grasp(
            center, rotation, table_height_m=spec.table_height_m, min_tip_clearance_m=0.006,
            target_bounds=(low, high),
        )
        if retract is not None:
            retract = grasp + .16 * outward + np.array([0., 0., .015])
    contact = arm.waypoint(grasp, rotation, arm.current[:arm.arm_dof])
    return single_plan(spec, obs, arm, rotation, grasp, contact, arm.closed(), retract=retract, preshape=preshape)

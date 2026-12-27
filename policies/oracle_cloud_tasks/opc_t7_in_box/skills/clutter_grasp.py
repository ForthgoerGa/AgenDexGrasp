from itertools import product

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import (
    compute_bounds, corridor_clearance_m, forward_kinematics, grasp_approach_basis,
    top_clearance_blocked,
    quat_wxyz_to_matrix, transform_points, xhand_collision_spheres,
)

from ._motion import arms_for, palmar_grasp_basis, single_plan, tighten_lift


def _yaws(target):
    angles = list(np.arange(8) * np.pi / 4)
    if target.vertices_local_m:
        xy = transform_points(target.vertices_local_m, target.pose_world)[:, :2]
        centered = xy - xy.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        angles.extend(np.arctan2(axes[1], axes[0]))
    else:
        axes = quat_wxyz_to_matrix(target.pose_world.quat_wxyz)[:2, :2]
        angles.extend(np.arctan2(axes[1], axes[0]))
    return tuple(dict.fromkeys(angles))


def _samples(obj: ObjectGeometryView) -> np.ndarray:
    low, high = compute_bounds(obj)
    grid = low + np.array(list(product(np.linspace(0., 1., 5), repeat=3))) * (high - low)
    if not obj.vertices_local_m:
        return grid
    points = transform_points(obj.vertices_local_m, obj.pose_world)
    center = points.mean(axis=0)
    return np.vstack((grid, points, .6*points + .4*center, .3*points + .7*center))


def _gaps(world: np.ndarray, radii: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    samples = world.reshape(-1, 3)
    nearest = np.full(len(samples), np.inf)
    for start in range(0, len(cloud), 512):
        delta = samples[:, None] - cloud[start:start+512]
        nearest = np.minimum(nearest, np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))
    return np.sqrt(nearest).reshape(-1, len(radii)).min(axis=0) - radii


def _spheres(arm, hand_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if arm is not None and arm.tree is not None:
        return arm.collision_spheres(hand_q)
    return xhand_collision_spheres(hand_q)


def _risk(grasp, rotation, obstacles, opened, closed, upper, late, *, arm=None):
    if not obstacles:
        return 0.
    points, radii = _spheres(arm, opened)
    sweep = points + np.linspace([0., 0., -.075], [0., 0., 0.], 6)[:, None]
    partial, _ = _spheres(arm, .65*opened + .35*closed)
    early = np.concatenate((sweep, partial[None])) @ rotation.T + grasp
    arc = []
    if late:
        for phase in (.70, 1.):
            q = opened + phase*(closed-opened)
            if arm is None or arm.profile == "xhand":
                reserve = np.maximum(0., upper[4::2] - .01 - q[4::2])
                q[4::2] += np.minimum(reserve, .038*phase)
            else:
                local = arm.distal_local_indices()
                distal = local - arm.arm_dof
                q[distal] += arm.tightening_delta(local, q[distal], .038 * phase)
            arc.append(_spheres(arm, q)[0] @ rotation.T + grasp)
    cost = 0.
    for cloud, weight in obstacles:
        gaps = _gaps(early, radii, cloud)
        penalty = .08*np.clip((.008-gaps)/.015, 0., 2.).sum() + 18*max(0., .004-gaps.min())
        if late:
            gap = _gaps(np.asarray(arc), radii, cloud).min()
            penalty += .32*np.clip((.003-gap)/.012, 0., 1.)
        cost += weight*penalty
    return float(cost)


def plan_clutter_grasp(
    spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
    distractors: tuple[ObjectGeometryView, ...],
) -> tuple[ActionChunk, ...]:
    if target.handle_id not in spec.target_handles:
        raise ValueError("invalid target")
    arm, = arms_for(spec, obs)
    all_obstacles = distractors + spec.fixtures
    low, high = compute_bounds(target)
    center = (low + high) / 2
    height = high[2] - low[2]
    blocked = top_clearance_blocked(target, all_obstacles)
    sensitive = set(spec.forbidden_handles + spec.protected_handles)
    clouds = [(_samples(obj), 3 if obj.handle_id in sensitive else 1) for obj in all_obstacles]
    closed = arm.closed()
    options = []
    for yaw in _yaws(target):
        for pitch in ((0, 22, 90) if blocked else (0, 22)):
            canonical_rot, forward, _ = grasp_approach_basis(yaw, pitch)
            outward = -canonical_rot[:, 2]
            opened = arm.opened()
            if arm.tree is not None:
                grasp_point = center.copy()
                if height < .055 and pitch < 60:
                    grasp_point[2] = max(spec.table_height_m + 0.012, center[2] - min(.004, .1 * height))
                use_rot = palmar_grasp_basis(yaw, 22.0 if pitch < 60 else 12.0)
                grasp, rotation, opened = arm.preshape_for_grasp(
                    grasp_point, use_rot, table_height_m=spec.table_height_m, min_tip_clearance_m=0.006,
                    target_bounds=(low, high),
                )
                outward = np.array([0.0, 0.0, 1.0], dtype=float) if pitch < 60 else -canonical_rot[:, 2]
            else:
                rotation = canonical_rot
                distance = (.04 + np.abs(forward) @ (high - center) if pitch == 90
                            else .035 + height / 2)
                grasp = center + distance * outward
                if height < .055 and pitch < 60:
                    grasp[2] -= min(.004, .1 * height)
                    opened[:3] = [.14, .18, .08]
                    opened[4::2], opened[5::2] = .11, .06
            reach = grasp + .15 * outward
            if corridor_clearance_m(grasp, reach, all_obstacles, .028) <= 0:
                continue
            retract = reach if blocked and pitch == 90 else None
            start = grasp if retract is None else retract
            if corridor_clearance_m(start, start + [0., 0., .196], all_obstacles, .028) <= 0:
                continue
            opened = np.clip(opened, *arm.limits[arm.arm_dof:].T)
            risk = _risk(grasp, rotation, clouds, opened, closed, arm.limits[arm.arm_dof:, 1],
                         height < .045 and pitch < 60, arm=arm)
            if blocked and pitch < 60:
                risk += .16
            options.append((risk, rotation, grasp, opened, retract))
    best = None
    cost = np.inf
    for risk, rotation, grasp, opened, retract in sorted(options, key=lambda item: item[0]):
        if risk >= cost:
            break
        contact, residual = arm.solve(grasp, rotation)
        if residual > .005 or risk + residual >= cost:
            continue
        try:
            plan = single_plan(
                spec, obs, arm, rotation, grasp, contact, closed,
                retract=retract, preshape=opened, snug=True,
                approach_dir=np.array([0.0, 0.0, -1.0]) if (arm.tree is not None and retract is None) else None,
            )
        except ValueError:
            continue
        reached = [np.asarray(chunk.targets_rad[-1])[arm.indices[:arm.arm_dof]] for chunk in plan
                   if chunk.action_id.endswith((":reach", ":lift"))]
        actual, _ = forward_kinematics(arm.chain, reached, arm.base)
        if (corridor_clearance_m(grasp, actual[0], all_obstacles, .028) <= 0
                or corridor_clearance_m(grasp if retract is None else retract,
                                        actual[1], all_obstacles, .028) <= 0):
            continue
        if -rotation[2, 2] > .5:
            plan = tighten_lift(plan, (arm,), 11, .038)
        best, cost = plan, risk + residual
        if residual < 1e-6:
            break
    if best is None:
        raise ValueError("no reachable clear approach within budget")
    return best

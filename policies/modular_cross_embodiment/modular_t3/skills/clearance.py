"""Signed sphere clearances in each object's own coordinates."""

import numpy as np
from dg_primitives import (
    batch_grasp_sweep,
    quat_wxyz_to_matrix,
    swept_clearance_profile,
)


def boxes(objects, sensitive):
    result = []
    for obj in objects:
        if obj.pose_world is None:
            raise ValueError("missing obstacle pose")
        basis = quat_wxyz_to_matrix(obj.pose_world.quat_wxyz)
        center = np.array(obj.pose_world.xyz_m)
        if obj.vertices_local_m:
            v = np.asarray(obj.vertices_local_m)
            center = center + basis @ (0.5 * (v.min(0) + v.max(0)))
            half = 0.5 * np.ptp(v, axis=0)
        else:
            half = 0.5 * np.array(obj.bbox_extents_m)
        result.append((center, basis, half, 5.0 if obj.handle_id in sensitive else 1.0))
    return result


def signed_gap(local, half):
    d = abs(local) - half
    return np.linalg.norm(d.clip(min=0), axis=-1) + np.minimum(d.max(axis=-1), 0.0)


def line_gap(p, delta, half):
    """Minimize squared distance on each interval bounded by a box face."""
    fractions = (np.stack([-half - p, half - p], axis=1) / np.where(abs(delta) > 1e-12, delta, 1.0)).reshape(
        len(p), -1
    )
    cuts = np.sort(np.column_stack((np.zeros(len(p)), fractions.clip(0.0, 1.0), np.ones(len(p)))), axis=1)
    lo, hi = cuts[:, :-1], cuts[:, 1:]
    mid = p[:, None] + (0.5 * (lo + hi))[:, :, None] * delta
    velocity = delta * (abs(mid) > half)
    numer = np.sum((np.clip(mid, -half, half) - p[:, None]) * velocity, axis=2)
    t = np.clip(numer / np.maximum(1.0e-15, np.sum(velocity**2, axis=2)), lo, hi)
    gap = signed_gap(p[:, None] + t[:, :, None] * delta, half).min(1)
    inside = gap < 1.0e-10
    if inside.any():
        # INVARIANT: In the box the signed distance is the maximum of six affine face values.
        # INVARIANT: Its minimum occurs at an endpoint or at a crossing of two face values.
        intercept = np.column_stack((p[inside] - half, -p[inside] - half))
        slope = np.r_[delta, -delta]
        i, j = np.triu_indices(6, 1)
        valid = abs(slope[i] - slope[j]) > 1.0e-13
        i, j = i[valid], j[valid]
        t_cross = (intercept[:, j] - intercept[:, i]) / (slope[i] - slope[j])
        times = np.column_stack((np.zeros(len(intercept)), t_cross.clip(0.0, 1.0), np.ones(len(intercept))))
        best = (intercept[:, None, :] + times[:, :, None] * slope).max(2).min(1)
        gap[inside] = np.minimum(gap[inside], best)
    return gap


def safest_approach(world, radii, obstacles, across):
    vertical = np.array([0.0, 0.0, 1.0])
    tangent = np.cross(vertical, across)
    paths = np.stack(
        [
            vertical,
            vertical + 0.24 * across,
            vertical - 0.24 * across,
            vertical + 0.24 * tangent,
            vertical - 0.24 * tangent,
        ]
    )
    costs = np.array([0.0, 0.09, 0.09, 0.09, 0.09])
    risk = 0.0
    for center, basis, half, weight in obstacles:
        local = (world - center) @ basis
        # INVARIANT: Distance to an enclosing sphere lower-bounds box clearance.
        shell = np.linalg.norm(half)
        near = np.linalg.norm(
            local[0] - np.clip(-local[0] @ basis[2], 0, 0.15)[:, None] * (-basis[2]), axis=1
        )
        nearby = near < shell + radii + 0.049
        if nearby.any():
            for k, direction in enumerate(paths):
                gaps = line_gap(local[0, nearby], 0.15 * direction @ basis, half) - radii[nearby]
                costs[k] += weight * (
                    25 * max(0.006 - gaps.min(), 0.0) + 4 * np.maximum(0.005 - gaps, 0.0).sum()
                )
        gaps = signed_gap(local, half) - radii
        early = gaps[:6].min(0)
        risk += weight * (
            20 * max(0.0, 0.004 - early.min())
            + 5 * np.maximum(0.006 - early, 0.0).sum()
            + 15 * max(0.0, 0.003 - gaps.min())
            + 2 * np.maximum(0.002 - gaps.min(0), 0.0).sum()
        )
    i = int(costs.argmin())
    return risk + costs[i], -paths[i]


def full_sweep(spec, arm, plan, obstacles, target):
    (body,) = spec.embodiments
    rows = np.vstack([arm.current] + [np.asarray(c.targets_rad)[:, arm.indices] for c in plan[:-1]])
    report = swept_clearance_profile(
        body, rows, table_height_m=spec.table_height_m, obstacle_boxes=obstacles, sample_stride=5
    )
    keyframes = np.array([c.targets_rad[-1] for c in plan if c.action_id.endswith((":grasp", ":close"))])
    close = batch_grasp_sweep(
        body,
        keyframes[:, arm.indices],
        target_pose_world=target.pose_world,
        target_extents_m=target.bbox_extents_m,
        table_height_m=spec.table_height_m,
        obstacle_boxes=obstacles,
    )
    return report, close[-1]

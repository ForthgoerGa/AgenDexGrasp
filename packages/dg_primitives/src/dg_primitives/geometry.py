from typing import Any
from collections.abc import Iterable, Sequence
from itertools import product

import numpy as np
from numpy.typing import ArrayLike

from dg_contracts import ObjectGeometryView, Pose7D

from .kinematics import UrdfKinematicTree, forward_kinematics, solve_independent_dls_ik
from .math3d import pose7d_to_matrix, transform_points


def _cloud(points: ArrayLike) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError("expected nonempty finite Nx3 point cloud")
    return pts


def point_cloud_extents(points: ArrayLike) -> np.ndarray:
    return np.ptp(_cloud(points), axis=0)


def compute_bounds(points: ArrayLike | ObjectGeometryView) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(points, ObjectGeometryView):
        obj = points
        if obj.pose_world is None:
            raise ValueError("missing world pose")
        if obj.vertices_local_m:
            local = obj.vertices_local_m
        elif obj.bbox_extents_m:
            local = np.array(list(product((-0.5, 0.5), repeat=3))) * obj.bbox_extents_m
        else:
            raise ValueError("missing target geometry")
        points = transform_points(local, obj.pose_world)
    pts = _cloud(points)
    return pts.min(axis=0), pts.max(axis=0)


def chord_depth_flatness(points: ArrayLike) -> tuple[float, float, float]:
    x, y, depth = point_cloud_extents(points)
    chord = np.hypot(x, y)
    return float(chord), float(depth), float(1 - depth / max(chord + depth, 1e-12))


def _segment_box_distance(start: np.ndarray, delta: np.ndarray, low: np.ndarray,
                          high: np.ndarray) -> float:
    moving = delta != 0
    crossings = (np.stack([low, high]) - start)[:, moving] / delta[moving]
    times = np.unique(np.clip(np.r_[0, crossings.ravel(), 1], 0, 1))
    best = np.inf
    for a, b in zip(times, times[1:]):
        mid = start + delta * ((a + b) / 2)
        nearest = np.clip(mid, low, high)
        velocity = delta * (mid != nearest)
        speed_sq = velocity @ velocity
        t = np.clip((nearest - start) @ velocity / speed_sq, a, b) if speed_sq else a
        point = start + t * delta
        best = min(best, np.linalg.norm(point - np.clip(point, low, high)))
    return best


def corridor_clearance_m(start_m: ArrayLike, end_m: ArrayLike,
                         blockers: Iterable[ObjectGeometryView], radius_m: float = 0.0) -> float:
    start, end = _cloud([start_m, end_m])
    distances = (_segment_box_distance(start, end-start, *compute_bounds(obj)) for obj in blockers)
    return float(min(distances, default=np.inf) - radius_m)


def top_clearance_blocked(target: ObjectGeometryView, blockers: Iterable[ObjectGeometryView],
                          clearance_m: float = 0.20, radius_m: float = 0.04) -> bool:
    low, high = compute_bounds(target)
    start = (low + high) / 2
    start[2] = high[2]
    end = start + [0, 0, clearance_m]
    return corridor_clearance_m(start, end, blockers, radius_m) <= 0


def xhand_collision_spheres(
    hand_q_rad: ArrayLike, palm_frame: Pose7D | ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(hand_q_rad, dtype=float)
    if q.shape != (12,) or not np.isfinite(q).all():
        raise ValueError("expected twelve finite hand angles")
    points = [np.array([0., y, 0.]) for y in (-.024, 0., .024)]
    radii = [.021] * 3
    digits = (
        (-.036, .019, .029, .026, q[0], q[1], q[2], 1.),
        (.036, .030, .034, .028, q[3], q[4], q[5], -1.),
        (.036, .010, .037, .030, 0., q[6], q[7], -1.),
        (.036, -.010, .034, .028, 0., q[8], q[9], -1.),
        (.036, -.030, .028, .024, 0., q[10], q[11], -1.),
    )
    for x, y, proximal, distal, spread, mcp, pip, sign in digits:
        pivot = np.array([x, y, .014])
        closing = np.array([sign*np.cos(spread), -np.sin(spread), 0.])
        for length, angle, radius in ((proximal, mcp, .010), (distal, mcp + pip, .009)):
            axis = np.sin(angle)*closing + [0., 0., np.cos(angle)]
            points.extend(pivot + d*axis for d in (radius, length/2, length-radius))
            radii.extend([radius]*3)
            pivot = pivot + length*axis
    xyz = np.asarray(points)
    if palm_frame is not None:
        if isinstance(palm_frame, Pose7D) or np.shape(palm_frame) == (7,):
            palm_frame = pose7d_to_matrix(palm_frame)
        xyz = transform_points(xyz, palm_frame)
    return xyz, np.array(radii)


def _hand_full_q(tree: UrdfKinematicTree, q_hand: ArrayLike | None, *, close_fraction: float) -> np.ndarray:
    n_active = len(tree.active_joint_names)
    limits = np.asarray(tree.joint_limits_rad, dtype=float)
    q = np.zeros(n_active, dtype=float)
    for idx, (lo, hi) in enumerate(limits):
        low = -np.pi if not np.isfinite(lo) else lo
        high = np.pi if not np.isfinite(hi) else hi
        q[idx] = float(np.clip(0.0, low, high))
    hand_indices = [tree.active_joint_names.index(n) for n in tree.hand_joint_names]
    if q_hand is not None:
        vals = np.asarray(q_hand, dtype=float)
        if vals.shape != (len(hand_indices),) or not np.isfinite(vals).all():
            raise ValueError("expected one finite hand joint vector")
        for idx, val in zip(hand_indices, vals, strict=True):
            q[idx] = float(val)
    elif close_fraction > 0.0:
        for idx in hand_indices:
            lo, hi = limits[idx]
            low = 0.0 if not np.isfinite(lo) else lo
            high = 1.2 if not np.isfinite(hi) else hi
            if high > 0.0:
                q[idx] = float(np.clip(close_fraction * high, low, high))
    return q


def _is_thumb_link(name: str) -> bool:
    low = name.lower()
    if "thumb" in low:
        return True
    bare = low.removeprefix("left_").removeprefix("right_")
    return bare.startswith("th")


def hand_kinematic_frame(
    tree: UrdfKinematicTree,
    palm_link: str,
    fingertip_links: Sequence[str],
    q_open: ArrayLike | None = None,
    q_closed: ArrayLike | None = None,
) -> dict[str, Any]:
    if palm_link not in tree.link_names:
        raise ValueError(f"unknown palm link {palm_link!r}")
    tips = tuple(fingertip_links)
    if not tips or any(tip not in tree.link_names for tip in tips):
        raise ValueError("fingertip_links must be non-empty links in tree")
    q0 = _hand_full_q(tree, q_open, close_fraction=0.0)
    q1 = _hand_full_q(tree, q_closed, close_fraction=0.55)
    f0 = tree.link_transforms(q0)
    f1 = tree.link_transforms(q1)
    inv0 = np.linalg.inv(f0[palm_link])
    inv1 = np.linalg.inv(f1[palm_link])
    open_tips = {tip: (inv0 @ f0[tip])[:3, 3].copy() for tip in tips}
    closed_tips = {tip: (inv1 @ f1[tip])[:3, 3].copy() for tip in tips}
    thumb_tips = [tip for tip in tips if _is_thumb_link(tip)]
    finger_tips = [tip for tip in tips if tip not in thumb_tips]
    if not finger_tips or not thumb_tips:
        thumb_tips = [tips[0]]
        finger_tips = list(tips[1:]) or [tips[0]]
    open_f = np.mean([open_tips[tip] for tip in finger_tips], axis=0)
    closed_f = np.mean([closed_tips[tip] for tip in finger_tips], axis=0)
    closed_t = np.mean([closed_tips[tip] for tip in thumb_tips], axis=0)
    curl_xy = closed_f[:2] - open_f[:2]
    curl_norm = float(np.linalg.norm(curl_xy))
    if curl_norm > 1e-6:
        curl_axis = np.array([curl_xy[0] / curl_norm, curl_xy[1] / curl_norm, 0.0], dtype=float)
        cardinals = (
            np.array([1.0, 0.0, 0.0]),
            np.array([-1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
        )
        best_card = max(cardinals, key=lambda c: float(c @ curl_axis))
        if float(best_card @ curl_axis) >= float(np.cos(np.deg2rad(10.0))):
            curl_axis = best_card
    else:
        curl_axis = np.array([1.0, 0.0, 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    lateral_axis = np.cross(z_axis, curl_axis)
    # INVARIANT: Rows [curl, z x curl, z] form an SO(3) map from palm coordinates to canonical (+X curl, +Z distal).
    canonical_to_palm_rot = np.vstack((curl_axis, lateral_axis, z_axis))
    finger_reach_m = float(max(0.02, max(open_tips[tip][2] for tip in finger_tips)))
    grasp_center_palm_m = 0.5 * (closed_t + closed_f)
    return {
        "fingertip_open_palm_m": open_tips,
        "fingertip_closed_palm_m": closed_tips,
        "finger_reach_m": finger_reach_m,
        "grasp_center_palm_m": grasp_center_palm_m,
        "curl_axis_palm": curl_axis,
        "canonical_to_palm_rot": canonical_to_palm_rot,
    }


def hand_collision_spheres(
    tree: UrdfKinematicTree,
    q_hand: ArrayLike,
    *,
    palm_link: str,
    palm_frame: Pose7D | ArrayLike | None = None,
    finger_radius_m: float = 0.010,
    palm_radius_m: float = 0.028,
) -> tuple[np.ndarray, np.ndarray]:
    if palm_link not in tree.link_names:
        raise ValueError(f"unknown palm link {palm_link!r}")
    if not np.isfinite(finger_radius_m) or finger_radius_m <= 0.0 or not np.isfinite(palm_radius_m) or palm_radius_m <= 0.0:
        raise ValueError("sphere radii must be positive")
    q = _hand_full_q(tree, q_hand, close_fraction=0.0)
    frames = tree.link_transforms(q)
    inv_palm = np.linalg.inv(frames[palm_link])
    descendants = {palm_link}
    edges: list[tuple[str, str]] = []
    for joint in tree._ordered:
        if joint.parent in descendants:
            descendants.add(joint.child)
            edges.append((joint.parent, joint.child))
    local_pos = {name: (inv_palm @ frames[name])[:3, 3] for name in descendants}
    points = [np.zeros(3, dtype=float)]
    radii = [float(palm_radius_m)]
    for parent, child in edges:
        p0, p1 = local_pos[parent], local_pos[child]
        seg = float(np.linalg.norm(p1 - p0))
        if seg < 1e-4:
            continue
        r = float(palm_radius_m * 0.75 if parent == palm_link and seg < 0.04 else finger_radius_m)
        for alpha in (0.35, 0.7, 1.0):
            points.append(p0 + alpha * (p1 - p0))
            radii.append(r)
    xyz = np.asarray(points, dtype=float)
    if palm_frame is not None:
        if isinstance(palm_frame, Pose7D) or np.shape(palm_frame) == (7,):
            palm_frame = pose7d_to_matrix(palm_frame)
        xyz = transform_points(xyz, palm_frame)
    return xyz, np.asarray(radii, dtype=float)


def screen_six_yaw_reachability(
    tree: UrdfKinematicTree, sample_points_world_m: ArrayLike, palm_height_m: float = .146,
    joint_limits_rad: ArrayLike | None = None,
) -> dict[str, Any]:
    points = _cloud(sample_points_world_m)
    mid = (points.min(0) + points.max(0)) / 2
    mid[2] = palm_height_m
    limits = np.asarray(tree.joint_limits_rad if joint_limits_rad is None else joint_limits_rad,
                        dtype=float)
    count = len(tree.active_joint_names)
    if not count and not limits.size:
        limits = limits.reshape(0, 2)
    if (limits.shape != (count, 2) or not np.all(limits[:, 0] <= limits[:, 1])
            or not np.isfinite(palm_height_m)):
        raise ValueError("invalid screening limits or height")
    chain = tree.arm_hand_chain() if tree.arm_joint_names else None
    arm = [tree.active_joint_names.index(n) for n in tree.arm_joint_names]
    hand = [tree.active_joint_names.index(n) for n in tree.hand_joint_names]
    q = np.clip(np.zeros(count), *limits.T)
    if len(hand) == 12:
        thumb_bend = 1.58 if limits[hand[0], 0] >= -1e-6 else -1.58
        q[hand] = np.clip([thumb_bend, .49, .9, 0.] + [.83, 1.02]*4, *limits[hand].T)
    yaws = np.arange(6)*np.pi/3
    costs = [None] * 6
    s, c = np.sin(np.deg2rad(22)), np.cos(np.deg2rad(22))
    for i, yaw in enumerate(yaws):
        u = np.array([np.cos(yaw), np.sin(yaw), 0.])
        v = np.array([-u[1], u[0], 0.])
        rotation = np.column_stack((-s*u-[0., 0., c], v, c*u-[0., 0., s]))
        pos = mid - .069*u - .006*v
        base = np.eye(4)
        if chain is not None:
            seed = np.array([0., .35, 0., 1.25, 0., .9, 0.])[:chain.arm_dof]
            q[arm] = solve_independent_dls_ik(chain, seed, pos, rotation,
                                              joint_limits_rad=limits[arm], limit_margin_rad=0.)
            actual, orientation = forward_kinematics(chain, q[arm])
            if np.linalg.norm(actual-pos) + .25*np.linalg.norm(orientation-rotation) > .005:
                continue
        else:
            base[:3, :3], base[:3, 3] = rotation, pos
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            continue
        frames = tree.link_transforms(q, base)
        near = {}
        floor = 0.
        for name in tree.leaf_links:
            tip = frames[name][:3, 3]
            thumb = "thumb" in name.lower()
            distance = np.linalg.norm(points-tip, axis=1).min()
            near[thumb] = min(near.get(thumb, np.inf), distance)
            floor = min(floor, tip[2])
        costs[i] = float(max(near.values()) - 2*floor)
    valid = [cost for cost in costs if cost is not None]
    return dict(yaws_rad=tuple(map(float, yaws)), proxy_m=tuple(costs), reachable=len(valid),
                best_yaw_rad=float(yaws[costs.index(min(valid))]) if valid else None,
                median_proxy_mm=float(np.median(valid)*1000) if valid else None,
                within_12mm=sum(cost < .012 for cost in valid))

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike

from dg_contracts import EmbodimentPublicSpec, ObjectGeometryView, Pose7D

from .geometry import compute_bounds
from .kinematics import UrdfKinematicTree, kinematic_tree_from_embodiment
from .math3d import pose7d_to_matrix


# INVARIANT: Tolerate float32 serialization rounding on archived joint-limit boundaries.
_JOINT_LIMIT_EPS_RAD = 1e-6


@dataclass(frozen=True)
class TrajectoryDryRunReport:
    ok: bool
    violations: tuple[str, ...]
    max_arm_vel_rad_s: float
    max_arm_accel_rad_s2: float
    max_arm_jerk_rad_s3: float
    max_hand_vel_rad_s: float
    min_joint_margin_rad: float
    min_table_clearance_m: float
    min_fixture_clearance_m: float
    min_tip_to_target_m: float
    worst_tick: int


@dataclass(frozen=True)
class SweptClearanceReport:
    min_clearance_m: float
    worst_tick: int
    worst_link: str
    worst_obstacle: str
    witness_robot_m: tuple[float, float, float]
    witness_obstacle_m: tuple[float, float, float]
    separation_normal: tuple[float, float, float]
    per_tick_min_m: tuple[float, ...]


_tree = lru_cache(maxsize=16)(kinematic_tree_from_embodiment)


def _frames(emb: EmbodimentPublicSpec, tree: UrdfKinematicTree, q: np.ndarray) -> dict[str, np.ndarray]:
    values = dict(zip(emb.joint_names, q.T, strict=True))
    if values.keys() != set(tree.active_joint_names):
        raise ValueError("joint names do not match kinematic tree")
    base = pose7d_to_matrix(emb.base_pose_world)
    frames = {tree.root_link: np.broadcast_to(base, (len(q), 4, 4))}
    for joint in tree._ordered:
        frame = frames[joint.parent] @ joint.origin
        if joint.kind != "fixed":
            angle = (values[joint.name] if joint.mimic_joint is None else
                     values[joint.mimic_joint] * joint.mimic_multiplier + joint.mimic_offset)
            rotation = frame[:, :3, :3]
            if joint.kind == "prismatic":
                frame[:, :3, 3] += (rotation @ joint.axis) * angle[:, None]
            else:
                x, y, z = joint.axis
                skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                a = angle[:, None, None]
                rotation[:] = rotation @ (np.eye(3) + np.sin(a)*skew + (1-np.cos(a))*(skew @ skew))
        frames[joint.child] = frame
    return frames


def _table_mask(tree, frames, groups) -> np.ndarray:
    base = {tree.root_link}
    pivots = {}
    for joint in tree._ordered:
        if joint.parent in base:
            if joint.kind == "fixed":
                base.add(joint.child)
            elif joint.kind in ("revolute", "continuous"):
                pivots[joint.child] = joint.axis
    fixed = [(*((frames[link][0, :3, :3] @ sphere[:3]) + frames[link][0, :3, 3]), sphere[3])
             for link in base for sphere in groups.get(link, ())]
    mask = []
    for link, group in groups.items():
        if link not in pivots or not fixed:
            mask.extend([link not in base] * len(group))
            continue
        # INVARIANT: A sphere swept entirely inside a fixed mount sphere adds no exposed surface.
        axis = pivots[link]
        frame = frames[link][0]
        mount = np.asarray(fixed)
        local = (mount[:, :3] - frame[:3, 3]) @ frame[:3, :3]
        centers = np.asarray(group)[:, :3]
        def cylindrical(xyz):
            return xyz @ axis, np.linalg.norm(np.cross(xyz, axis), axis=1)
        z, r = cylindrical(centers)
        base_z, base_r = cylindrical(local)
        farthest = np.hypot(z[:, None] - base_z, r[:, None] + base_r)
        contained = farthest + np.asarray(group)[:, 3:4] <= mount[:, 3]
        mask.extend(~contained.any(axis=1))
    return np.asarray(mask)


def _spheres(emb: EmbodimentPublicSpec, tree: UrdfKinematicTree,
             frames: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if emb.link_collision_spheres:
        groups = {}
        for link, center, radius in emb.link_collision_spheres:
            if link not in frames:
                raise ValueError("unknown collision sphere link")
            groups.setdefault(link, []).append((*center, radius))
        points, radii = [], []
        for link, group in groups.items():
            transform = frames[link]
            spheres = np.asarray(group)
            points.append(spheres[:, :3] @ transform[:, :3, :3].transpose(0, 2, 1)
                          + transform[:, None, :3, 3])
            radii.append(spheres[:, 3])
        names = [link for link, group in groups.items() for _ in group]
        return np.concatenate(points, axis=1), np.concatenate(radii), _table_mask(tree, frames, groups), names
    palm = frames[emb.palm_link][:, :3, 3]
    names = [emb.palm_link]
    points = [palm]
    radii = [np.full(len(palm), .028)]
    hand = {emb.palm_link}
    for joint in tree._ordered:
        if joint.parent not in hand:
            continue
        hand.add(joint.child)
        start = frames[joint.parent][:, :3, 3]
        delta = frames[joint.child][:, :3, 3] - start
        length = np.linalg.norm(delta, axis=1)
        radius = np.where((joint.parent == emb.palm_link) & (length < .04), .021, .010)
        for fraction in (.35, .7, 1.):
            names.append(joint.child)
            points.append(start + fraction * delta)
            radii.append(np.where(length < 1e-4, -np.inf, radius))
    return np.stack(points, axis=1), np.stack(radii, axis=1), np.ones(len(points), dtype=bool), names


def _boxes(fixtures, obstacle_boxes):
    for obj in fixtures:
        yield obj.handle_id, *compute_bounds(obj)
    for i, box in enumerate(obstacle_boxes):
        name = f"obstacle_{i}"
        if isinstance(box, ObjectGeometryView):
            yield box.handle_id, *compute_bounds(box)
            continue
        if isinstance(box, dict):
            name = str(box.get("handle_id", box.get("name", name)))
            if "center_m" in box:
                center = np.asarray(box["center_m"], dtype=float)
                half = np.asarray(box.get("size_m", box.get("bbox_extents_m")), dtype=float) / 2
                box = center - half, center + half
            else:
                box = box.get("min_m"), box.get("max_m")
        bounds = np.asarray(box, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError("expected finite ordered obstacle box bounds")
        yield name, *bounds


def _scene_gaps(emb, q, table, boxes, hull=()):
    tree = _tree(emb)
    frames = _frames(emb, tree, q)
    centers, radii, moving, names = _spheres(emb, tree, frames)
    radii = np.broadcast_to(radii, centers.shape[:2])
    points = np.asarray(hull, dtype=float)
    if points.shape != (0,):
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("expected finite Nx3 palm-local hull vertices")
        palm = frames[emb.palm_link]
        world = points @ palm[:, :3, :3].transpose(0, 2, 1) + palm[:, None, :3, 3]
        centers = np.concatenate((centers, world), axis=1)
        radii = np.pad(radii, ((0, 0), (0, len(points))))
        moving = np.append(moving, np.ones(len(points), dtype=bool))
        names.extend(["carried_hull"] * len(points))
    table_gaps = np.where(moving, centers[:, :, 2] - radii - table, np.inf)
    table_gap = table_gaps.min(axis=1)
    links = table_gaps.argmin(axis=1)
    fixture_gap = np.full(len(q), np.inf)
    obstacles = np.full(len(q), -1)
    for index, (_, low, high) in enumerate(boxes):
        dx, dy, dz = (np.maximum(lo - axis, axis - hi)
                      for lo, hi, axis in zip(low, high, np.moveaxis(centers, -1, 0), strict=True))
        inside = np.minimum(np.maximum(np.maximum(dx, dy), dz), 0.)
        outside = np.sqrt(np.maximum(dx, 0.)**2 + np.maximum(dy, 0.)**2 + np.maximum(dz, 0.)**2)
        gaps = inside + outside - radii
        nearest = gaps.min(axis=1)
        better = nearest < np.minimum(table_gap, fixture_gap)
        links[better] = gaps.argmin(axis=1)[better]
        obstacles[better] = index
        fixture_gap = np.minimum(fixture_gap, nearest)
    return frames, table_gap, fixture_gap, names, links, obstacles, centers, radii


def _rows(embodiment, values, table_height_m):
    q = np.asarray(values, dtype=float)
    if (q.ndim != 2 or not len(q) or q.shape[1] != len(embodiment.joint_names)
            or not np.isfinite(q).all() or not np.isfinite(table_height_m)):
        raise ValueError("expected nonempty finite joint rows and a finite table height")
    return q


def _clearances(emb: EmbodimentPublicSpec, q: np.ndarray, table: float,
                fixtures: Iterable[ObjectGeometryView], targets: ArrayLike) -> tuple[np.ndarray, ...]:
    q = _rows(emb, q, table)
    frames, table_gap, fixture_gap, *_ = _scene_gaps(emb, q, table, _boxes(fixtures, ()))
    xyz = np.asarray(targets, dtype=float)
    if xyz.shape == (0,):
        xyz = xyz.reshape(0, 3)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite Nx3 target centers")

    def distance(link: str) -> np.ndarray:
        if link not in frames:
            raise ValueError("unknown fingertip link")
        offset = frames[link][:, None, :3, 3] - xyz
        return np.linalg.norm(offset, axis=2).min(axis=1, initial=np.inf)

    tip_gap = np.full(len(q), np.inf)
    for tip in emb.fingertip_links:
        tip_gap = np.minimum(tip_gap, distance(tip))
    return table_gap, fixture_gap, tip_gap, distance(emb.palm_link)


def check_pose_clearance(
    embodiment: EmbodimentPublicSpec, q: ArrayLike, *, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (), target_centers_m: ArrayLike = (),
) -> dict[str, float]:
    """Signed sphere clearances and link-origin distances. Empty minima are infinite.

    Fixed base spheres count against fixtures only.
    Without declared collision spheres the approximation covers only the palm and fingers.
    """
    values = _clearances(embodiment, np.asarray(q, dtype=float)[None], table_height_m,
                         fixtures, target_centers_m)
    keys = ("min_table_clearance_m", "min_fixture_clearance_m", "min_tip_to_target_m",
            "min_palm_to_target_m")
    return {key: float(value[0]) for key, value in zip(keys, values, strict=True)}


def _sample_ticks(n: int, sample_stride: int) -> np.ndarray:
    if isinstance(sample_stride, bool) or not isinstance(sample_stride, (int, np.integer)) or sample_stride < 1:
        raise ValueError("expected positive integer sample stride")
    ticks = np.arange(0, n, sample_stride)
    if ticks[-1] != n - 1:
        ticks = np.append(ticks, n - 1)
    return ticks


def verify_waypoints_kinematics(
    embodiment: EmbodimentPublicSpec, q_trajectory: ArrayLike, *, dt_s: float = 1.0 / 120.0,
    table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    target_centers_m: ArrayLike = (), arm_vel_limit_rad_s: float = 8.0,
    arm_accel_limit_rad_s2: float = 120.0, arm_jerk_limit_rad_s3: float = 5000.0,
    hand_vel_limit_rad_s: float = 20.0, clearance_margin_m: float = 0.0, sample_stride: int = 4,
) -> TrajectoryDryRunReport:
    """Check every joint row and difference, sampling geometry at stride and the last tick.

    Include the initial pose in row zero. Worst tick prioritizes the deepest clearance
    breach, then joint limits, then relative rate excess. Zero indicates no breach or
    a violation at the first waypoint.
    Missing sphere geometry uses the hand-only approximation of check_pose_clearance.
    """
    limits = (arm_vel_limit_rad_s, arm_accel_limit_rad_s2, arm_jerk_limit_rad_s3, hand_vel_limit_rad_s)
    if (not np.isfinite([dt_s, clearance_margin_m, *limits]).all() or dt_s <= 0
            or min(clearance_margin_m, *limits) < 0):
        raise ValueError("invalid timing or limits")
    q = _rows(embodiment, q_trajectory, table_height_m)
    ticks = _sample_ticks(len(q), sample_stride)
    table, fixture, tips, _ = _clearances(embodiment, q[ticks], table_height_m, fixtures, target_centers_m)
    lo, hi = np.asarray(embodiment.joint_limits_rad).T
    margin = np.minimum(q - lo, hi - q).min(axis=1)
    arm = embodiment.arm_dof
    vel = np.diff(q, axis=0) / dt_s
    accel = np.diff(vel[:, :arm], axis=0) / dt_s
    jerk = np.diff(accel, axis=0) / dt_s
    peaks = []
    violations = []
    worst, severity = 0, 0.
    for name, data, limit in zip(("arm_velocity", "arm_acceleration", "arm_jerk", "hand_velocity"),
                                 (vel[:, :arm], accel, jerk, vel[:, arm:]), limits, strict=True):
        curve = np.abs(data).max(axis=1, initial=0.)
        peak = float(curve.max(initial=0.))
        peaks.append(peak)
        if peak > limit + 1e-9:
            violations.append(name)
            ratio = peak / max(limit, 1e-12)
            if ratio > severity:
                severity, worst = ratio, int(curve.argmax()) + len(q) - len(curve)
    if margin.min() < -_JOINT_LIMIT_EPS_RAD:
        violations.append("joint_limit")
        worst = int(margin.argmin())
    for name, gap in (("table_clearance", table), ("fixture_clearance", fixture)):
        if gap.min() < clearance_margin_m:
            violations.append(name)
            if gap.min() <= min(table.min(), fixture.min()):
                worst = int(ticks[gap.argmin()])
    return TrajectoryDryRunReport(not violations, tuple(violations), *peaks, float(margin.min()),
                                  float(table.min()), float(fixture.min()), float(tips.min()), worst)


def _box_witness(center, low, high):
    point = center.clip(low, high)
    delta = center - point
    distance = np.linalg.norm(delta)
    if distance:
        return point, delta / distance
    faces = np.stack((center - low, high - center))
    side, axis = np.unravel_index(faces.argmin(), faces.shape)
    point[axis] = (low, high)[side][axis]
    return point, np.eye(3)[axis] * (2 * side - 1)


def swept_clearance_profile(
    embodiment: EmbodimentPublicSpec, q_trajectory: ArrayLike, *, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (), obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    carried_hull_local_m: ArrayLike = (), sample_stride: int = 2,
) -> SweptClearanceReport:
    """Sample every stride and the final row. Worst tick indexes the original trajectory.

    Boxes use world (min, max) bounds or center_m and size_m. Hull vertices are
    sampled in the palm frame. The normal points out of the limiting obstacle.
    """
    q = _rows(embodiment, q_trajectory, table_height_m)
    ticks = _sample_ticks(len(q), sample_stride)
    boxes = list(_boxes(fixtures, obstacle_boxes))
    _, table, fixture, names, links, obstacles, centers, radii = _scene_gaps(
        embodiment, q[ticks], table_height_m, boxes, carried_hull_local_m)
    gaps = np.minimum(table, fixture)
    row = gaps.argmin()
    link, obstacle = links[row], obstacles[row]
    center = centers[row, link]
    if not np.isfinite(gaps[row]):
        zero = (0., 0., 0.)
        return SweptClearanceReport(float("inf"), 0, "", "", zero, zero, zero, tuple(gaps.tolist()))
    if obstacle < 0:
        name = "table"
        point = np.array([*center[:2], table_height_m])
        normal = np.array([0., 0., 1.])
    else:
        name, low, high = boxes[obstacle]
        point, normal = _box_witness(center, low, high)
    robot = center - radii[row, link] * normal
    return SweptClearanceReport(float(gaps[row]), int(ticks[row]), names[link], name,
                                tuple(robot.tolist()), tuple(point.tolist()), tuple(normal.tolist()),
                                tuple(gaps.tolist()))


def batch_grasp_sweep(
    embodiment: EmbodimentPublicSpec, q_candidates: ArrayLike, *, target_pose_world: Pose7D | ArrayLike,
    target_extents_m: ArrayLike, table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
) -> list[dict]:
    """Screen joint limits and signed table and box clearances in one FK batch.

    Span is the widest tip pair subtending at least 90 degrees at the target
    center. Feasibility checks nonpenetration and joint limits, not force closure.
    """
    q = _rows(embodiment, q_candidates, table_height_m)
    pose = pose7d_to_matrix(target_pose_world)
    extents = np.asarray(target_extents_m, dtype=float)
    if extents.shape != (3,) or not np.isfinite(extents).all() or (extents <= 0).any():
        raise ValueError("expected positive finite target extents")
    frames, table, fixture, names, links, *_ = _scene_gaps(
        embodiment, q, table_height_m, _boxes(fixtures, obstacle_boxes))
    tips = np.stack([frames[name][:, :3, 3] for name in embodiment.fingertip_links], axis=1)
    local = (tips - pose[:3, 3]) @ pose[:3, :3]
    gaps = np.linalg.norm((abs(local) - extents / 2).clip(min=0), axis=2).min(axis=1)
    a, b = np.triu_indices(local.shape[1], 1)
    opposing = (local[:, a] * local[:, b]).sum(axis=2) <= 0
    span = np.linalg.norm(local[:, a] - local[:, b], axis=2).max(axis=1, where=opposing, initial=0.)
    low, high = np.asarray(embodiment.joint_limits_rad).T
    within_limits = (q >= low - _JOINT_LIMIT_EPS_RAD) & (q <= high + _JOINT_LIMIT_EPS_RAD)
    feasible = within_limits.all(axis=1) & (table >= 0) & (fixture >= 0)
    return [dict(index=i, min_tip_to_surface_gap_m=float(gaps[i]), opposing_span_m=float(span[i]),
                 min_fixture_clearance_m=float(fixture[i]), min_table_clearance_m=float(table[i]),
                 limiting_link=names[links[i]] if np.isfinite(min(table[i], fixture[i])) else "",
                 feasible=bool(feasible[i])) for i in range(len(q))]

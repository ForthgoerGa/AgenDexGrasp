from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from dg_contracts import EmbodimentPublicSpec, ObjectGeometryView

from .dry_run import SweptClearanceReport, _frames, _spheres, _tree, swept_clearance_profile
from .kinematics import (
    UrdfKinematicTree, _pose_error, arm_hand_chain_from_embodiment, smoothstep_quintic,
    solve_independent_dls_ik,
)


def _count(value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")


def _finite(values: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"expected finite values of shape {shape}")
    return data


def _points(values: ArrayLike, minimum: int) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if (data.ndim != 2 or data.shape[1] != 3 or len(data) < minimum
            or not np.isfinite(data).all()):
        raise ValueError(f"expected at least {minimum} finite 3D points")
    return data


def _neighbors(queries: np.ndarray, points: np.ndarray, k: int) -> np.ndarray:
    indices = np.empty((len(queries), k), dtype=np.intp)
    batch = max(1, 262144 // len(points))
    for start in range(0, len(queries), batch):
        rows = slice(start, start + batch)
        delta = queries[rows, None] - points
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        if k == 1:
            indices[rows, 0] = squared.argmin(axis=1)
        else:
            indices[rows] = np.argpartition(squared, k - 1, axis=1)[:, :k]
    return indices


def _local_normals(queries: np.ndarray, points: np.ndarray, center: np.ndarray, k: int) -> np.ndarray:
    local = points[_neighbors(queries, points, min(k, len(points)))]
    local -= local.mean(axis=1, keepdims=True)
    covariance = local.transpose(0, 2, 1) @ local
    eigenvalues, axes = np.linalg.eigh(covariance)
    normals = axes[:, :, 0]
    radial = queries - center
    # INVARIANT: An isotropic neighborhood admits every unit vector as a minimum eigenvector.
    lengths = np.linalg.norm(radial, axis=1)
    isotropic = (eigenvalues[:, 2] - eigenvalues[:, 0] <= 1e-12 * eigenvalues[:, 2]) & (lengths > 0)
    normals[isotropic] = radial[isotropic] / lengths[isotropic, None]
    normals[np.sum(normals * radial, axis=1) < 0] *= -1
    return normals


def estimate_point_cloud_normals(
    points_m: ArrayLike, *, k: int = 12, outward_center_m: ArrayLike | None = None,
) -> np.ndarray:
    """Fit local planes using up to k samples including the point itself."""
    _count(k, 3)
    points = _points(points_m, 3)
    center = points.mean(axis=0) if outward_center_m is None else _finite(outward_center_m, (3,))
    return _local_normals(points, points, center, k)


def query_point_cloud_sdf(
    query_points_m: ArrayLike, surface_points_m: ArrayLike, *, surface_normals: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signed nearest-sample distances, witnesses and outward unit normals.

    The first nearest sample breaks distance ties. Zero normal projection gives zero sign.
    """
    queries = np.asarray(query_points_m, dtype=float)
    if queries.shape == (3,):
        queries = queries[None]
    queries = _points(queries, 0)
    points = _points(surface_points_m, 1)
    if surface_normals is None:
        normals = estimate_point_cloud_normals(points)
    else:
        normals = _finite(surface_normals, points.shape)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("zero surface normal")
        normals = normals / lengths
    nearest = _neighbors(queries, points, 1)[:, 0]
    closest, outward = points[nearest], normals[nearest]
    delta = queries - closest
    sign = np.sign(np.sum(delta * outward, axis=1))
    return sign * np.linalg.norm(delta, axis=1), closest, outward


def _contact_samples(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    if len(points) <= 96:
        return points
    indices = np.empty(96, dtype=np.intp)
    nearest = np.full(len(points), np.inf)
    index = np.argmax(np.sum((points - center)**2, axis=1))
    for i in range(len(indices)):
        indices[i] = index
        nearest = np.minimum(nearest, np.sum((points - points[index])**2, axis=1))
        nearest[index] = -1
        index = nearest.argmax()
    return points[indices]


def _palm_rotations(axis: np.ndarray) -> list[np.ndarray]:
    down = np.array([0., 0., -1.])
    approach = np.cross(axis, np.cross(down, axis))
    if np.linalg.norm(approach) == 0:
        approach = np.array([1., 0., 0.])
    approach /= np.linalg.norm(approach)
    lateral = np.cross(approach, axis)
    rotations = []
    for roll in (0., np.pi / 6, -np.pi / 6):
        z = np.cos(roll) * approach + np.sin(roll) * lateral
        rotations.append(np.column_stack((axis, np.cross(z, axis), z)))
    return rotations


def sample_antipodal_grasp_candidates(
    points_world_m: ArrayLike, *, max_aperture_m: float = 0.12, min_aperture_m: float = 0.006,
    table_height_m: float = 0.0, min_table_clearance_m: float = 0.003,
    friction_mu: float = 0.6, max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Rank opposing contacts using the cloud centroid as a proxy for center of mass.

    Palm rotation columns are world axes. +X pinches from p1_m to p2_m, +Z approaches
    the object from above or horizontally, so retreat along -Z never lowers the palm.
    Negative friction_cone_margin values mark near misses down to -0.15.
    """
    _count(max_candidates, 0)
    if (not np.isfinite([max_aperture_m, min_aperture_m, table_height_m,
                         min_table_clearance_m, friction_mu]).all()
            or min(min_aperture_m, min_table_clearance_m, friction_mu) < 0
            or max_aperture_m < min_aperture_m):
        raise ValueError("invalid aperture, clearance or friction")
    points = _points(points_world_m, 0)
    eligible = points[points[:, 2] >= table_height_m + min_table_clearance_m]
    if len(points) < 3 or len(eligible) < 2 or not max_candidates:
        return []
    centroid = points.mean(axis=0)
    samples = _contact_samples(eligible, centroid)
    normals = _local_normals(samples, points, centroid, 12)
    i, j = np.triu_indices(len(samples), 1)
    widths = np.linalg.norm(samples[j] - samples[i], axis=1)
    valid = (widths > 0) & (widths >= min_aperture_m) & (widths <= max_aperture_m)
    i, j, widths = i[valid], j[valid], widths[valid]
    axes = (samples[j] - samples[i]) / widths[:, None]
    cosines = np.minimum(-np.sum(normals[i] * axes, axis=1), np.sum(normals[j] * axes, axis=1))
    margins = cosines - 1. / np.hypot(1., friction_mu)
    centers = (samples[i] + samples[j]) / 2
    offsets = np.linalg.norm(np.cross(centers - centroid, axes), axis=1)
    quality = (1. + np.tanh(8 * margins)) / (2 * (1. + (2 * offsets / widths)**2))
    plausible = np.flatnonzero((cosines > 0) & (margins >= -.15))
    order = plausible[np.argsort(-quality[plausible], kind="stable")[:max_candidates]]
    candidates = []
    for index in order:
        a, b = i[index], j[index]
        candidates.append(dict(
            p1_m=samples[a].copy(), p2_m=samples[b].copy(), n1=normals[a].copy(), n2=normals[b].copy(),
            center_m=centers[index], grasp_axis=axes[index], width_m=float(widths[index]),
            antipodal_cos=float(cosines[index]), friction_cone_margin=float(margins[index]),
            com_offset_m=float(offsets[index]),
            table_clearance_m=float(min(samples[a, 2], samples[b, 2]) - table_height_m),
            palm_rot_candidates=_palm_rotations(axes[index]), quality_score=float(quality[index]),
        ))
    return candidates


def _jacobian(tree: UrdfKinematicTree, frames: dict[str, np.ndarray], link: str,
              point: np.ndarray) -> np.ndarray:
    """World linear and angular velocities of a point fixed to a link."""
    columns = {name: i for i, name in enumerate(tree.arm_joint_names)}
    jac = np.zeros((6, len(columns)))
    for joint in reversed(tree._ordered):
        if joint.child != link:
            continue
        link = joint.parent
        name = joint.mimic_joint or joint.name
        if name not in columns or joint.kind == "fixed":
            continue
        frame = frames[joint.child][0]
        axis = frame[:3, :3] @ joint.axis
        if joint.mimic_joint is not None:
            axis *= joint.mimic_multiplier
        column = columns[name]
        if joint.kind == "prismatic":
            jac[:3, column] += axis
        else:
            jac[:3, column] += np.cross(axis, point - frame[:3, 3])
            jac[3:, column] += axis
    return jac


def _clearance_gradient(tree: UrdfKinematicTree, frames: dict[str, np.ndarray],
                        report: SweptClearanceReport) -> np.ndarray:
    link = tree.palm_link if report.worst_link == "carried_hull" else report.worst_link
    velocity = _jacobian(tree, frames, link, np.asarray(report.witness_robot_m))[:3]
    return np.asarray(report.separation_normal) @ velocity


def solve_collision_avoiding_ik(
    embodiment: EmbodimentPublicSpec, q_init: ArrayLike, target_pos_m: ArrayLike, target_rot: ArrayLike,
    *, q_hand: ArrayLike | None = None, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    safety_margin_m: float = 0.015, obstacle_weight: float = 1.5, nullspace_weight: float = 0.15,
    max_iters: int = 48, damping: float = 0.02, step_limit_rad: float = 0.18,
    limit_margin_rad: float = 0.01, tol: float = 1e-4,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve a world palm target with a fixed hand and a one-sided clearance constraint.

    An explicit hand overrides the initial hand, which defaults to the nearest legal
    pose to zero. Convergence requires both pose tolerances and the safety margin.
    """
    _count(max_iters, 1)
    if (not np.isfinite([safety_margin_m, obstacle_weight, nullspace_weight, damping,
                         step_limit_rad, limit_margin_rad, tol]).all()
            or min(safety_margin_m, obstacle_weight, nullspace_weight, limit_margin_rad) < 0
            or min(damping, step_limit_rad, tol) <= 0):
        raise ValueError("invalid IK parameters")
    n = embodiment.arm_dof
    low, high = np.asarray(embodiment.joint_limits_rad, dtype=float).T
    initial = np.asarray(q_init, dtype=float)
    if initial.shape == (n,):
        hand = np.clip(np.zeros(embodiment.hand_dof), low[n:], high[n:])
    else:
        initial = _finite(initial, low.shape)
        hand = initial[n:]
    if q_hand is not None:
        hand = _finite(q_hand, (embodiment.hand_dof,))
    low, high = low[:n] + limit_margin_rad, high[:n] - limit_margin_rad
    if np.any(low > high):
        raise ValueError("empty joint range")
    q = np.clip(_finite(initial[:n], (n,)), low, high)
    position = _finite(target_pos_m, (3,))
    rotation = _finite(target_rot, (3, 3))
    tree = _tree(embodiment)
    fixtures, obstacle_boxes = tuple(fixtures), tuple(obstacle_boxes)
    best_score = (True, np.inf)
    for iteration in range(max_iters + 1):
        row = np.concatenate((q, hand))[None]
        frames = _frames(embodiment, tree, row)
        palm = frames[embodiment.palm_link][0]
        error = _pose_error(position, rotation, palm[:3, 3], palm[:3, :3])
        report = swept_clearance_profile(embodiment, row, table_height_m=table_height_m,
                                         fixtures=fixtures, obstacle_boxes=obstacle_boxes)
        deficit = max(0., safety_margin_m - report.min_clearance_m)
        pos_err, rot_err = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
        converged = max(pos_err, rot_err) <= tol and deficit <= 1e-10
        penetration = obstacle_weight > 0 and report.min_clearance_m < 0
        score = (penetration, error @ error + obstacle_weight * deficit**2)
        if iteration == 0 or score < best_score or converged:
            best_score = score
            best = q, dict(pos_err_m=float(pos_err), rot_err_rad=float(rot_err),
                           min_clearance_m=report.min_clearance_m, converged=float(converged))
        if converged or iteration == max_iters:
            break
        jac = _jacobian(tree, frames, embodiment.palm_link, palm[:3, 3])
        u, singular, vt = np.linalg.svd(jac, full_matrices=False)
        step = vt.T @ ((singular / (singular**2 + damping**2)) * (u.T @ error))
        basis = vt[singular > 1e-9]
        nullspace = np.eye(n) - basis.T @ basis
        centering = ((low + high) / 2 - q) / np.maximum(high - low, 1e-9)
        step += nullspace_weight * (nullspace @ centering)
        if report.min_clearance_m < safety_margin_m + 1e-6 and obstacle_weight > 0:
            gradient = _clearance_gradient(tree, frames, report)
            free = nullspace @ gradient
            direction = free if np.linalg.norm(free) > 1e-6 else gradient
            correction = max(0., safety_margin_m + 1e-6 - report.min_clearance_m - gradient @ step)
            step += min(1., obstacle_weight) * correction * direction / max(gradient @ direction, 1e-10)
        updated = np.clip(q + step / max(1., np.max(abs(step)) / step_limit_rad), low, high)
        if np.max(abs(updated - q)) < 1e-12:
            break
        q = updated
    return best


def _resample_paths(nodes: np.ndarray, steps: int) -> np.ndarray:
    """Each quintic segment has zero endpoint velocity and acceleration."""
    intervals = np.linspace(0, steps - 1, nodes.shape[1], dtype=int)
    pieces = [nodes[:, :1]]
    for i, count in enumerate(np.diff(intervals)):
        phase = smoothstep_quintic(count)[None, :, None]
        pieces.append((1 - phase) * nodes[:, i:i+1] + phase * nodes[:, i+1:i+2])
    return np.concatenate(pieces, axis=1)


def _detour_offsets(emb: EmbodimentPublicSpec, worst: np.ndarray, report: SweptClearanceReport,
                    travel: np.ndarray, clearance_m: float, seed: int) -> Iterator[np.ndarray]:
    tree = _tree(emb)
    frames = _frames(emb, tree, worst[None])
    n = emb.arm_dof
    normal = _clearance_gradient(tree, frames, report)
    palm = frames[emb.palm_link][0, :3, 3]
    jac = _jacobian(tree, frames, emb.palm_link, palm)[:3]
    retreat = np.asarray(emb.base_pose_world.xyz_m) - palm
    retreat[2] = 0.
    directions = [normal, jac[2], jac[0], jac[1], retreat @ jac]
    along = travel[:n] / max(np.linalg.norm(travel[:n]), 1e-12)
    directions = [v - (v @ along) * along for v in directions]
    directions = [v / np.linalg.norm(v) for v in directions if np.linalg.norm(v) > 1e-8]
    rng = np.random.default_rng(seed)
    radius = max(.04, 2.5 * (clearance_m - report.min_clearance_m),
                 .2 * np.linalg.norm(travel[:n]))
    for scale in (1., 2., 4.):
        for v in directions:
            yield scale * radius * v
            yield -scale * radius * v
        for _ in range(4):
            yield rng.normal(0., scale * radius / np.sqrt(n), n)
    while True:
        yield rng.normal(0., rng.uniform(.1, 1.), n)


def plan_collision_free_joint_path(
    embodiment: EmbodimentPublicSpec, q_start: ArrayLike, q_goal: ArrayLike, *,
    table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    carried_hull_local_m: ArrayLike = (), min_clearance_m: float = 0.004,
    steps: int = 64, max_samples: int = 96, seed: int = 0,
) -> tuple[np.ndarray, SweptClearanceReport]:
    """Plan full joint rows, including both endpoints, and check every returned tick.

    If the budget is exhausted, return the highest-clearance path found. Callers
    must check the report against their threshold before executing the path.
    """
    _count(steps, 2)
    _count(max_samples, 0)
    if not np.isfinite(min_clearance_m) or min_clearance_m < 0:
        raise ValueError("invalid clearance")
    low, high = np.asarray(embodiment.joint_limits_rad, dtype=float).T
    start = np.clip(_finite(q_start, low.shape), low, high)
    goal = np.clip(_finite(q_goal, low.shape), low, high)
    fixtures, obstacle_boxes = tuple(fixtures), tuple(obstacle_boxes)

    def profile(rows: np.ndarray) -> SweptClearanceReport:
        return swept_clearance_profile(
            embodiment, rows, table_height_m=table_height_m, fixtures=fixtures,
            obstacle_boxes=obstacle_boxes, carried_hull_local_m=carried_hull_local_m, sample_stride=1)

    best = _resample_paths(np.array([[start, goal]]), steps)[0].clip(low, high)
    report = profile(best)
    if (report.min_clearance_m >= min_clearance_m or not max_samples or steps == 2
            or report.worst_tick in (0, steps - 1)):
        return best, report

    def screen(nodes: np.ndarray) -> tuple[np.ndarray, float]:
        paths = _resample_paths(nodes, steps).clip(low, high)
        batch = profile(paths.reshape(-1, len(low)))
        gaps = np.asarray(batch.per_tick_min_m).reshape(len(paths), steps).min(axis=1)
        feasible = np.flatnonzero(gaps >= min_clearance_m)
        if len(feasible):
            lengths = np.linalg.norm(np.diff(nodes[feasible], axis=1), axis=2).sum(axis=1)
            index = feasible[lengths.argmin()]
        else:
            index = gaps.argmax()
        return paths[index], float(gaps[index])

    n = embodiment.arm_dof
    offsets = _detour_offsets(embodiment, best[report.worst_tick], report, goal - start,
                              min_clearance_m, seed)
    best_gap = report.min_clearance_m
    remaining = max_samples
    while remaining:
        size = min(6, remaining)
        delta = np.stack([next(offsets) for _ in range(size)])
        nodes = np.broadcast_to([start, (start + goal) / 2, goal], (size, 3, len(low))).copy()
        nodes[:, 1, :n] += delta
        path, gap = screen(nodes.clip(low, high))
        remaining -= size
        if gap > best_gap:
            best, best_gap = path, gap
        if gap >= min_clearance_m:
            break
        if steps < 4 or not remaining:
            continue
        size = min(size, remaining)
        nodes = np.broadcast_to([start, start, goal, goal], (size, 4, len(low))).copy()
        nodes[:, 1:3, :n] += delta[:size, None]
        nodes = nodes.clip(low, high)
        path, gap = screen(nodes)
        remaining -= size
        if gap > best_gap:
            best, best_gap = path, gap
        if gap >= min_clearance_m:
            corners = path[np.linspace(0, steps - 1, 4, dtype=int)]
            shortcut, short_gap = screen(corners[[[0, 1, 3], [0, 2, 3]]])
            if short_gap >= min_clearance_m:
                best = shortcut
            break
    return best, profile(best)


def _hand_floor(emb: EmbodimentPublicSpec, rows: np.ndarray) -> np.ndarray:
    tree = _tree(emb)
    frames = _frames(emb, tree, rows)
    centers, radii, _, names = _spheres(emb, tree, frames)
    hand = {emb.palm_link}
    for joint in tree._ordered:
        if joint.parent in hand:
            hand.add(joint.child)
    mask = np.asarray([name in hand for name in names])
    heights = (centers[:, :, 2] - radii)[:, mask]
    floor = heights.min(axis=1, initial=np.inf)
    for tip in emb.fingertip_links:
        floor = np.minimum(floor, frames[tip][:, 2, 3])
    return floor


def _smooth_knots(values: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Uniform cubic B-spline with extrapolated controls to preserve both endpoints."""
    controls = np.vstack((2 * values[0] - values[1], values, 2 * values[-1] - values[-2]))
    x = phase * (len(values) - 1)
    i = np.minimum(x.astype(int), len(values) - 2)
    t = (x - i)[:, None]
    return ((1 - t)**3 * controls[i] + (4 - 6*t**2 + 3*t**3) * controls[i+1]
            + (1 + 3*t + 3*t**2 - 3*t**3) * controls[i+2] + t**3 * controls[i+3]) / 6


def solve_surface_compensated_closure(
    embodiment: EmbodimentPublicSpec, q_arm_open: ArrayLike, q_hand_open: ArrayLike,
    q_hand_closed: ArrayLike, *, support_height_m: float = 0.0, min_tip_clearance_m: float = 0.0025,
    knots: int = 7, steps: int = 48,
) -> np.ndarray:
    """Raise the palm along world Z to clear the support during a smooth hand closure.

    Only palm descendants and fingertip origins determine the lift. As with other
    DLS solves, unreachable lifts are best effort and require a final dry run.
    """
    _count(knots, 2)
    _count(steps, 2)
    if not np.isfinite([support_height_m, min_tip_clearance_m]).all() or min_tip_clearance_m < 0:
        raise ValueError("invalid support or tip clearance")
    n, h = embodiment.arm_dof, embodiment.hand_dof
    low, high = np.asarray(embodiment.joint_limits_rad, dtype=float).T
    arm = np.clip(_finite(q_arm_open, (n,)), low[:n], high[:n])
    opened = np.clip(_finite(q_hand_open, (h,)), low[n:], high[n:])
    closed = np.clip(_finite(q_hand_closed, (h,)), low[n:], high[n:])
    phases = np.linspace(0., 1., knots)
    ticks = np.r_[0., smoothstep_quintic(steps - 1)]

    def joint_rows(s: np.ndarray) -> np.ndarray:
        hands = (1 - s[:, None]) * opened + s[:, None] * closed
        return np.column_stack((np.broadcast_to(arm, (len(s), n)), hands))

    samples = joint_rows(phases)
    path = joint_rows(ticks)
    target_floor = support_height_m + min_tip_clearance_m
    required = np.maximum(target_floor - _hand_floor(embodiment, path), 0.)
    lifts = np.maximum(target_floor - _hand_floor(embodiment, samples), 0.)
    if not (lifts.any() or required.any()):
        return path
    tree = _tree(embodiment)
    palm = _frames(embodiment, tree, samples[:1])[embodiment.palm_link][0]
    rotary = n <= 7 and all(j.kind != "prismatic" and j.mimic_joint is None for j in tree._trunk)
    chain = arm_hand_chain_from_embodiment(embodiment) if rotary else None

    def raised_arms(rows: np.ndarray, dz: np.ndarray) -> np.ndarray:
        targets = np.broadcast_to(palm[:3, 3], (len(rows), 3)).copy()
        targets[:, 2] += dz + np.where(dz > 0, 1e-5, 0.)
        if chain is not None:
            return solve_independent_dls_ik(
                chain, rows[:, :n], targets, palm[:3, :3], joint_limits_rad=embodiment.joint_limits_rad,
                limit_margin_rad=0., damping=1e-5, tol=1e-6)
        return np.stack([solve_collision_avoiding_ik(
            embodiment, row, target, palm[:3, :3], nullspace_weight=0., obstacle_weight=0.,
            safety_margin_m=0., limit_margin_rad=0., damping=.003, tol=1e-6)[0]
            for row, target in zip(rows, targets, strict=True)])

    arms = raised_arms(samples, lifts)
    path[:, :n] = _smooth_knots(arms, ticks).clip(low[:n], high[:n])
    # INVARIANT: A fingertip arc can pass below the chord between adjacent knots.
    interpolated = _smooth_knots(lifts[:, None], ticks)[:, 0]
    path[:, :n] = raised_arms(path, np.maximum(interpolated, required))
    return path

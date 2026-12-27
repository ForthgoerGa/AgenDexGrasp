"""URDF arm model, clearance checks and joint-space trajectory generation."""

import math
from dataclasses import dataclass, field

import numpy as np
from dg_contracts import (
    EmbodimentPublicSpec,
    Pose7D,
)
from dg_primitives import (
    UrdfArmHandChain,
    UrdfKinematicTree,
    forward_kinematics,
    inverse_kinematics,
    smoothstep_quintic,
)


def palmar_grasp_basis(yaw_rad: float, tilt_deg: float = 22.0) -> np.ndarray:
    u = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=float)
    v = np.array([-u[1], u[0], 0.0], dtype=float)
    s, c = np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))
    # INVARIANT: Canonical +X curls downward (-Z_world) while +Z extends forward (+u) pitched down by tilt_deg.
    return np.column_stack((-s * u - np.array([0.0, 0.0, c]), v, c * u - np.array([0.0, 0.0, s])))


def _finger_paths(body: EmbodimentPublicSpec) -> tuple[tuple[int, ...], ...]:
    parents = {j.child: j for j in body.kinematic_joints}
    indices = {name: i for i, name in enumerate(body.joint_names)}
    paths = []
    for tip in body.fingertip_links:
        link = tip
        path = {}
        seen = set()
        if link == body.palm_link:
            raise ValueError("fingertip must be distal to the palm")
        while link != body.palm_link:
            if link in seen or link not in parents:
                raise ValueError(f"invalid fingertip path from {tip!r} to palm")
            seen.add(link)
            edge = parents[link]
            if edge.joint_type != "fixed":
                idx = indices.get(edge.mimic_joint or edge.name)
                if idx is None:
                    raise ValueError(f"missing actuator for {edge.name!r}")
                if idx >= body.arm_dof:
                    path[edge.name] = idx - body.arm_dof
            link = edge.parent
        paths.append(path)
    # INVARIANT: A common physical edge moves every tip rigidly, but distinct mimic edges can oppose each other.
    shared = set.intersection(*map(set, paths)) if len(paths) > 1 else set()
    return tuple(
        tuple(dict.fromkeys(path[name] for name in reversed(path) if name not in shared)) for path in paths
    )


@dataclass(frozen=True)
class Arm:
    chain: UrdfArmHandChain
    base: Pose7D
    indices: np.ndarray
    current: np.ndarray
    limits: np.ndarray
    arm_dof: int
    hand_dof: int
    tree: UrdfKinematicTree
    kinematic_joints: tuple
    palm_descendants: frozenset[str]
    palm_link: str = ""
    fingertip_links: tuple[str, ...] = ()
    velocity_limits: np.ndarray | None = None
    hand_order: tuple[int, ...] = ()
    active_order: tuple[int, ...] = ()
    link_collision_spheres: tuple[tuple[str, tuple[float, float, float], float], ...] = ()

    finger_paths: tuple[tuple[int, ...], ...] = ()

    solutions: dict = field(default_factory=dict, compare=False, repr=False)

    def solve(self, goal, rotation, seed=None):
        key = (np.asarray(goal).tobytes(), np.asarray(rotation).tobytes(),
               None if seed is None else np.asarray(seed)[:self.arm_dof].tobytes())
        if key not in self.solutions:
            self.solutions[key] = self._solve(goal, rotation, seed)
        q, error = self.solutions[key]
        # Pick an equivalent turn nearest the live arm, provided its FK is
        # identical and the new branch has room for the vertical approach.
        ref = self.current[:self.arm_dof] if seed is None else np.asarray(seed)[:self.arm_dof]
        turns = np.rint((ref - q) / (2. * np.pi))
        if np.any(turns):
            alt = q + turns * (2. * np.pi)
            low, high = self.limits[:self.arm_dof].T
            alt = np.where((alt > low + 0.12) & (alt < high - 0.12), alt, q)
            p, r = forward_kinematics(self.chain, np.stack([q, alt]), self.base)
            if np.linalg.norm(p[1] - p[0]) + np.linalg.norm(r[1] - r[0]) < 1.e-7:
                return alt, error
        return q.copy(), error

    def _solve(self, goal, rotation, seed=None):
        dof = self.arm_dof
        start = self.current[:dof] if seed is None else np.asarray(seed, dtype=float)[:dof]
        dx, dy, _ = np.asarray(goal, dtype=float) - np.asarray(self.base.xyz_m, dtype=float)
        yaw = float(np.arctan2(dy, dx))
        templates = (
            start,
            np.array([0.6, 0.35, 0.0, 1.25, 0.0, 0.9, 0.0])[:dof],
            np.array([-0.6, 0.35, 0.0, 1.25, 0.0, 0.9, 0.0])[:dof],
            np.array([yaw, 0.35, 0.0, 1.25, 0.0, 0.9, 0.0])[:dof],
            np.array([yaw, 1.8, 0.0, -1.3, 0.0, 2.0, 0.0])[:dof],
        )
        seeds = tuple(np.pad(s, (0, max(0, dof - len(s))))[:dof] for s in templates)
        # Most approach and contact poses are close to the measured pose.
        # Avoid a full multistart search when this branch already fits.
        q = inverse_kinematics(self.chain, start, goal, rotation, self.base,
                               max_iters=32, joint_limits_rad=self.limits[:dof])
        p, r = forward_kinematics(self.chain, q, self.base)
        err = np.linalg.norm(p - goal) + 0.25 * np.linalg.norm(r - rotation)
        if err < 0.0004:
            return q, float(err)
        candidates = inverse_kinematics(
            self.chain, seeds, goal, rotation, self.base, max_iters=36, joint_limits_rad=self.limits[:dof]
        )
        positions, rotations = forward_kinematics(self.chain, candidates, self.base)
        residual = np.linalg.norm(positions - goal, axis=1) + 0.25 * np.linalg.norm(
            rotations - rotation, axis=(1, 2)
        )
        travel = np.max(np.abs(candidates - start), axis=1)
        best = int(np.argmin(residual + 0.002 * travel))
        return candidates[best], float(residual[best])

    def waypoint(self, goal, rotation, seed):
        q, error = self.solve(goal, rotation, seed)
        if error > 0.008:
            raise ValueError("unreachable palm waypoint")
        return q

    def raised(self, goal, rotation, seed):
        q, error = self.solve(goal, rotation, seed)
        if error <= 0.003:
            return q
        inward = np.asarray(self.base.xyz_m, dtype=float) - np.asarray(goal, dtype=float)
        inward[2] = 0.0
        return self.waypoint(
            np.asarray(goal, dtype=float) + 0.055 * inward / max(float(np.linalg.norm(inward)), 0.055),
            rotation,
            seed,
        )

    def opened(self) -> np.ndarray:
        low, high = self.limits[self.arm_dof :].T
        return np.clip(np.zeros(self.hand_dof, dtype=float), low, high)


def motion_scale(
    rows: np.ndarray,
    start: np.ndarray | float,
    hz: float,
    velocity: float | np.ndarray,
    accel: float | np.ndarray,
    jerk: float | np.ndarray,
) -> float:
    padded = np.concatenate((np.broadcast_to(start, (3, *rows.shape[1:])), rows, rows[[-1, -1]]))
    v = np.diff(padded, axis=0) * hz
    a = np.diff(v, axis=0) * hz
    j = np.diff(a, axis=0) * hz
    return float(
        max(np.max(abs(v) / velocity), np.sqrt(np.max(abs(a) / accel)), np.cbrt(np.max(abs(j) / jerk)))
    )


def cubic_spline_eval(knots: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    x = np.asarray(knots, dtype=float)
    y = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if (
        x.ndim != 1
        or y.ndim < 1
        or len(x) < 2
        or len(x) != len(y)
        or not all(np.isfinite(a).all() for a in (x, y, query))
        or not np.all(np.diff(x) > 0)
    ):
        raise ValueError("expected increasing spline knots paired with values")
    h = np.diff(x)
    points = y.reshape(len(x), -1)
    second = np.zeros_like(points)
    if len(x) > 2:
        off = np.diag(h[1:-1], 1)
        matrix = np.diag(2 * (h[:-1] + h[1:])) + off + off.T
        slopes = np.diff(points, axis=0) / h[:, None]
        second[1:-1] = np.linalg.solve(matrix, 6 * np.diff(slopes, axis=0))
    t = np.clip(query, x[0], x[-1])
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(h) - 1)
    b = ((t - x[i]) / h[i])[..., None]
    a = 1.0 - b
    curve = (a**3 - a) * second[i] + (b**3 - b) * second[i + 1]
    result = a * points[i] + b * points[i + 1] + curve * h[i][..., None] ** 2 / 6.0
    return result.reshape(t.shape + y.shape[1:])


def segment(spec, arm, start, end, duration=0.0, middle=None):
    """Retimed quintic with optional intermediate IK samples on a C2 spline."""
    hz = spec.control_hz
    mask = np.arange(len(start)) < arm.arm_dof
    v = np.minimum(arm.velocity_limits, np.where(mask, 1.07, 2.12))
    acc = np.where(mask, 4.7, 11.0)
    jerk = np.where(mask, 33.0, 91.0)
    delta = np.abs(end - start)
    t = max(
        duration,
        1.875 * np.max(delta / v),
        np.sqrt(5.78 * np.max(delta / acc)),
        np.cbrt(60.0 * np.max(delta / jerk)),
    )
    n = max(3, math.ceil(hz * t))
    for _ in range(6):
        phase = smoothstep_quintic(n)
        if middle is None:
            rows = start + phase[:, None] * (end - start)
        else:
            knots = np.vstack([start, *middle, end])
            rows = cubic_spline_eval(np.linspace(0.0, 1.0, len(knots)), knots, phase)
        if (rows < arm.limits[:, 0] - 0.025).any() or (rows > arm.limits[:, 1] + 0.025).any():
            raise ValueError("joint limits")
        rows = np.clip(rows, *arm.limits.T)
        scale = motion_scale(rows, start, hz, v, acc, jerk)
        if scale <= 1.0:
            return rows
        n = math.ceil(n * scale * 1.01)
    raise ValueError("motion limits")


def clear(arm, path, obstacles, table):
    """Check all collision spheres against protected volumes and the arm against the table."""
    links, centers, radii = zip(*arm.link_collision_spheres)
    radius = np.array(radii)
    trunk = np.array([k not in arm.palm_descendants for k in links])

    def points(q):
        frames = arm.tree.link_transforms(q[list(arm.active_order)], arm.base)
        tf = np.array([frames[k] for k in links])
        return np.einsum("nij,nj->ni", tf[:, :3, :3], centers) + tf[:, :3, 3]

    floor = np.minimum(table + 0.003, points(arm.current)[:, 2] - radius - 0.001)
    for q in path:
        p = points(q)
        if np.any((p[:, 2] - radius < floor) & trunk):
            return False
        for low, high in obstacles:
            if np.any(np.linalg.norm(p - np.clip(p, low, high), axis=1) < radius + 0.007):
                return False
    return True


def make_path(spec, arm, poses, obstacles, slow=False, close_s=1.30):
    """Descend vertically, close at the table, then test the load before carrying it."""
    (p0, rot, opened), (p1, _, closed) = poses
    q0, err = arm.solve(p0, rot)
    if err > 0.003:
        raise ValueError("unreachable")

    def waypoint(p, seed, tolerance=0.003):
        q = inverse_kinematics(
            arm.chain, seed, p, rot, arm.base, max_iters=30, joint_limits_rad=arm.limits[: arm.arm_dof]
        )
        xyz, mat = forward_kinematics(arm.chain, q, arm.base)
        if np.linalg.norm(xyz - p) + 0.2 * np.linalg.norm(mat - rot) > tolerance:
            raise ValueError("unreachable path")
        return q

    up = np.array([0.0, 0.0, 1.0])
    q1 = waypoint(p1, q0)
    reach = waypoint(p0 + 0.127 * up, q0, 0.028)
    test = waypoint(p1 + 0.034 * up, q1, 0.006)
    lift = waypoint(p1 + 0.158 * up, test, 0.032)
    down_mid = [np.r_[waypoint(p0 + z * up, q0, 0.015), opened] for z in (0.085, 0.042)]
    lift_mid = [np.r_[waypoint(p1 + z * up, q1, 0.025), closed] for z in (0.075, 0.117)]
    a, b, c, d, e = (
        np.r_[reach, opened],
        np.r_[q0, opened],
        np.r_[q1, closed],
        np.r_[test, closed],
        np.r_[lift, closed],
    )
    paths = [
        segment(spec, arm, arm.current, a),
        segment(spec, arm, a, b, 2.2 if slow else 1.46, down_mid),
        segment(spec, arm, b, c, close_s),
        segment(spec, arm, c, d, 0.48),
        segment(spec, arm, d, e, 1.14, lift_mid),
    ]
    # Fit a second scoop into the episode. Resample the same IK path,
    # retaining the slower last part of the descent to reduce lateral drift.
    for i, seconds in enumerate((1.48, 1.85, 1.30, 0.49, 1.14)):
        limit = round(seconds * spec.control_hz)
        if len(paths[i]) > limit:
            paths[i] = paths[i][np.rint(np.linspace(0, len(paths[i]) - 1, limit)).astype(int)]
    if slow:
        paths[0] = np.vstack([paths[0], np.tile(a, (round(0.4 * spec.control_hz), 1))])
    if sum(map(len, paths)) + round(1.15 * spec.control_hz) > spec.budget.max_steps:
        raise ValueError("budget")
    if not clear(arm, np.vstack([p[::8] for p in paths] + [e]), obstacles, spec.table_height_m):
        raise ValueError("collision")
    return paths


def stop_probe(spec, arm, paths):
    """Integrate a Hermite velocity curve to bring a moving probe to rest."""
    probe = paths[3]
    # INVARIANT: Six samples determine the local quintic and its endpoint derivatives.
    coeff = np.linalg.solve(np.vander(np.arange(-5.0, 1.0), increasing=True), probe[-6:] - probe[-1])
    v = coeff[1]
    a = 2.0 * coeff[2]
    mask = np.arange(len(v)) < arm.arm_dof
    velocity = np.minimum(arm.velocity_limits, np.where(mask, 1.09, 2.16))
    for duration in (0.20, 0.27, 0.36, 0.45):
        n = round(duration * spec.control_hz)
        t = np.arange(1, n + 1)[:, None] / n
        rows = (
            probe[-1]
            + n * (t - t**3 + 0.5 * t**4) * v
            + n * n * (0.5 * t**2 - 2.0 / 3.0 * t**3 + 0.25 * t**4) * a
        )
        if np.any(rows < arm.limits[:, 0]) or np.any(rows > arm.limits[:, 1]):
            continue
        scale = motion_scale(
            np.vstack([probe, rows]),
            paths[2][-1],
            spec.control_hz,
            velocity,
            np.where(mask, 5.0, 12.0),
            np.where(mask, 38.0, 100.0),
        )
        if scale <= 1.0:
            return rows
    raise ValueError("cannot brake within motion limits")


def recage(spec, arm, paths, obstacles, offset, preload, available):
    """Partly unload the digits, return to the table and close at a corrected center."""
    opened, closed, probe, final = [path[-1].copy() for path in paths[1:]]
    n = arm.arm_dof

    def shifted(row, change):
        pos, rot = forward_kinematics(arm.chain, row[:n], arm.base)
        q = inverse_kinematics(
            arm.chain, row[:n], pos + change, rot, arm.base, max_iters=25, joint_limits_rad=arm.limits[:n]
        )
        p, r = forward_kinematics(arm.chain, q, arm.base)
        if np.linalg.norm(p - pos - change) + 0.25 * np.linalg.norm(r - rot) > 0.0006:
            raise ValueError("retry IK")
        return np.r_[q, row[n:]]

    stroke = closed[n:] - opened[n:]
    relief = min(0.36, 0.13 / max(0.01, np.max(abs(stroke))))
    release = shifted(closed + relief * (opened - closed), offset * 0.5 + [0.0, 0.0, 0.0012])
    adjust = np.clip(preload * stroke, -0.040, 0.040)
    clamp = shifted(closed, offset)
    clamp[n:] = np.clip(closed[n:] + adjust, *arm.limits[n:].T)
    check = shifted(probe, offset)
    check[n:] = clamp[n:]
    finish = shifted(final, offset)
    finish[n:] = clamp[n:]
    moving = np.max(np.abs(paths[3][-1] - paths[3][-2])) > 0.0001
    brake = stop_probe(spec, arm, paths) if moving else []
    start = brake[-1] if moving else probe
    paths = [
        segment(spec, arm, start, release, 0.45),
        segment(spec, arm, release, clamp, 0.49),
        segment(spec, arm, clamp, check, 0.42),
        segment(spec, arm, check, finish, 1.12),
    ]
    if moving:
        paths[0] = np.vstack([brake, paths[0]])
    if sum(map(len, paths)) > available:
        raise ValueError("retry exceeds remaining time")
    if not clear(arm, np.vstack([p[::5] for p in paths] + [finish]), obstacles, spec.table_height_m):
        raise ValueError("retry clearance")
    return paths


def yield_to_load(spec, arm, paths, sent, obstacles):
    """Ease the remaining curl for loaded digits without introducing a step in velocity."""
    opened = paths[1][-1]
    close = paths[2]
    remaining = len(close) - sent
    if remaining < 3:
        return False
    n = arm.arm_dof
    delta = np.clip(0.55 * (close[sent - 1, n:] - close[-1, n:]), -0.045, 0.045)
    v = np.minimum(arm.velocity_limits[n:], 2.12)
    for factor in (1.0, 0.5, 0.25):
        ramp = smoothstep_quintic(remaining)
        adjusted = close.copy()
        adjusted[sent:, n:] += factor * ramp[:, None] * delta
        if motion_scale(adjusted[:, n:], opened[n:], spec.control_hz, v, 11.0, 91.0) > 1.0:
            continue
        future = [adjusted]
        for chunk in paths[3:]:
            q = chunk.copy()
            q[:, n:] += factor * delta
            future.append(q)
        test = np.vstack(future)
        if (test < arm.limits[:, 0]).any() or (test > arm.limits[:, 1]).any():
            continue
        if not clear(arm, np.vstack([test[::6], test[-1]]), obstacles, spec.table_height_m):
            continue
        paths[2:] = future
        return True
    return False


def audit_path(spec, arm, paths, poses, targets, debug, available):
    """Screen sampled FK and signed outer bounds. A near-table pad is intentional."""
    from dg_primitives import (batch_grasp_sweep, check_pose_clearance, swept_clearance_profile,
                               verify_waypoints_kinematics)

    body, = spec.embodiments
    kwargs = dict(table_height_m=spec.table_height_m, fixtures=spec.fixtures)
    centers = [t.pose_world.xyz_m for t in targets]
    rows = np.vstack(paths)
    check = verify_waypoints_kinematics(body, rows, dt_s=1 / spec.control_hz,
                                       sample_stride=24, target_centers_m=centers, **kwargs)
    sweep = swept_clearance_profile(body, rows, sample_stride=20, **kwargs)
    ends = np.array([path[-1] for path in paths[1:3]])
    gap = check_pose_clearance(body, ends[-1], target_centers_m=centers, **kwargs)
    p, _ = forward_kinematics(arm.chain, ends[:, :arm.arm_dof], arm.base)
    residual = np.max(np.linalg.norm(p - np.array([pose[0] for pose in poses]), axis=1))
    distances = [batch_grasp_sweep(body, ends, target_pose_world=t.pose_world,
                                   target_extents_m=t.bbox_extents_m, **kwargs)[-1]["min_tip_to_surface_gap_m"]
                 for t in targets if t.bbox_extents_m and min(t.bbox_extents_m) > 0]
    debug("dry_run", True, "path", dict(ik_mm=float(1000 * residual),
          clearance_mm=float(sweep.min_clearance_m * 1000), table_mm=float(gap["min_table_clearance_m"] * 1000),
          margin_rad=float(check.min_joint_margin_rad), gap_mm=float(max(distances, default=0) * 1000),
          remaining=float(available - len(rows) - round(1.15 * spec.control_hz))))


def rejection_margins(spec, arm, poses, remaining):
    """Report endpoint IK and signed clearance even when the path failed to build."""
    from dg_primitives import swept_clearance_profile

    endpoints = []
    residual = 0.0
    for p, rot, hand in poses:
        q, err = arm.solve(p, rot)
        residual = max(residual, err)
        endpoints.append(np.r_[q, hand])
    bounds = swept_clearance_profile(
        spec.embodiments[0], endpoints, table_height_m=spec.table_height_m,
        fixtures=spec.fixtures, sample_stride=1
    )
    return dict(ik_mm=float(residual * 1000), clearance_mm=float(bounds.min_clearance_m * 1000),
                remaining=float(remaining - round(1.15 * spec.control_hz)))


def orient_at_contact(arm, poses, center):
    """Relax wrist orientation while keeping the grasp center fixed at a joint limit."""
    p, r, _ = poses[0]
    q, err = arm.solve(p, r)
    if err > 0.085:
        raise ValueError("outside wrist adjustment range")
    low, high = arm.limits[:arm.arm_dof].T
    pivot = r.T @ (center - p)

    def residual(joints):
        xyz, rot = forward_kinematics(arm.chain, joints, arm.base)
        offset = xyz + rot @ pivot - center
        offset[..., 2] *= 2.
        return np.column_stack([offset, 0.024 * (rot - r).reshape(-1, 9)])

    unit = np.eye(len(q))
    for _ in range(12):
        diff = residual(np.vstack([q, q + 1.e-5 * unit]))
        jac = (diff[1:] - diff[0]).T * 1.e5
        step = np.zeros_like(q)
        free = np.ones_like(q, bool)
        for _ in range(4):
            j = jac[:, free]
            step[free] = np.linalg.solve(j.T @ j + 0.0001 * unit[free][:, free],
                                         -j.T @ (diff[0] + jac[:, ~free] @ step[~free]))
            hit = free & ((q + step < low) | (q + step > high))
            if not hit.any():
                break
            step[hit] = np.clip(q + step, low, high)[hit] - q[hit]
            free[hit] = False
        q = np.clip(q + np.clip(step, -0.14, 0.14), low, high)
        if np.max(abs(step)) < 0.0002:
            break
    xyz, rot = forward_kinematics(arm.chain, q, arm.base)
    turn = rot @ r.T
    if np.linalg.norm(xyz + rot @ pivot - center) > 0.009 or np.linalg.norm(turn - np.eye(3)) > 0.32:
        raise ValueError("wrist pivot residual")
    return [(xyz + turn @ (pos - p), rot, hand) for pos, _, hand in poses]

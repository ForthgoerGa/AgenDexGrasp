"""Plan one arm and a variable set of opposing fingers in public joint order."""

from dataclasses import dataclass, field
from time import process_time

import numpy as np
from dg_contracts import (
    EmbodimentPublicSpec,
    Pose7D,
)
from dg_primitives import (
    UrdfArmHandChain,
    UrdfKinematicTree,
    euler_xyz_to_matrix,
    hand_collision_spheres,
    pose7d_to_matrix,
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
        tuple(dict.fromkeys(path[name] for name in reversed(path) if name not in shared))
        for path in paths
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
    tree: UrdfKinematicTree | None = None
    palm_link: str = ""
    fingertip_links: tuple[str, ...] = ()
    velocity_limits: np.ndarray | None = None
    hand_order: tuple[int, ...] = ()
    active_order: tuple[int, ...] = ()
    link_collision_spheres: tuple[tuple[str, tuple[float, float, float], float], ...] = ()

    finger_paths: tuple[tuple[int, ...], ...] = ()
    sphere_cache: dict = field(default_factory=dict, compare=False, repr=False)

    def opened(self) -> np.ndarray:
        low, high = self.limits[self.arm_dof :].T
        return np.clip(np.zeros(self.hand_dof, dtype=float), low, high)

    def collision_spheres(
        self,
        hand_q: np.ndarray,
        *,
        finger_radius_m: float = 0.010,
        palm_radius_m: float = 0.028,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.tree is None:
            raise ValueError("arm has no kinematic tree")
        q = np.asarray(hand_q, dtype=float)
        ordered = q[list(self.hand_order)] if self.hand_order else q
        key = (ordered.tobytes(), finger_radius_m, palm_radius_m)
        if key in self.sphere_cache:
            return self.sphere_cache[key]
        points, radii = [], []
        if self.link_collision_spheres:
            full = np.concatenate((self.current[: self.arm_dof], q))
            frames = self.tree.link_transforms(
                full[list(self.active_order)] if self.active_order else full
            )
            inv_palm = np.linalg.inv(frames[self.palm_link])
            hand_links = {self.palm_link}
            for joint in self.tree._ordered:
                if joint.parent in hand_links:
                    hand_links.add(joint.child)
            for link, center, radius in self.link_collision_spheres:
                if link in hand_links:
                    local = inv_palm @ frames[link]
                    points.append(local[:3, :3] @ center + local[:3, 3])
                    radii.append(radius)
        if points:
            result = np.asarray(points), np.asarray(radii)
        else:
            result = hand_collision_spheres(
                self.tree,
                ordered,
                palm_link=self.palm_link,
                finger_radius_m=finger_radius_m,
                palm_radius_m=palm_radius_m,
            )

        if len(self.sphere_cache) < 32:
            self.sphere_cache[key] = result
        return result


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


class PalmIK:
    """Parallel damped IK on the public arm chain, including the adapter."""

    def __init__(self, arm, deadline):
        self.deadline = deadline
        c = arm.chain
        self.base = pose7d_to_matrix(arm.base)
        self.origins = np.array(c.origins)
        self.fixed = np.array([euler_xyz_to_matrix(v) for v in c.origin_rpys])
        self.axes = np.array(c.axes)
        if not self.axes.size or np.any(np.linalg.norm(self.axes, axis=1) < 1e-9):
            raise ValueError("invalid kinematic axes")
        self.axes /= np.linalg.norm(self.axes, axis=1)[:, None]
        self.cross = np.cross(self.axes[:, None], np.eye(3)).transpose(0, 2, 1)
        self.square = self.cross @ self.cross
        self.offset = np.array(c.palm_offset)
        self.palm = euler_xyz_to_matrix(c.palm_rpy)
        self.limits = arm.limits[: arm.arm_dof].T

    def solve(self, q, goals, rotations, steps=42):
        if not q.size or not np.isfinite(q).all():
            raise ValueError("invalid IK seeds")
        q = np.clip(q, *self.limits)
        best = q.copy()
        residual = np.full(len(q), np.inf)
        for step in range(steps):
            if process_time() >= self.deadline:
                if not step:
                    raise ValueError("IK time budget exhausted")
                break
            t = q[:, :, None, None]
            movable = np.eye(3) + np.sin(t) * self.cross + (1 - np.cos(t)) * self.square
            turns = self.fixed @ movable
            p, r = self.base[:3, 3], self.base[:3, :3]
            origins, axes = [], []
            for i, offset in enumerate(self.origins):
                p = p + r @ offset
                r = r @ turns[:, i]
                origins.append(np.broadcast_to(p, (len(q), 3)))
                axes.append(r @ self.axes[i])
            p = p + r @ self.offset
            r = r @ self.palm
            diff = rotations @ r.transpose(0, 2, 1)
            w = (diff[:, [2, 0, 1], [1, 2, 0]] - diff[:, [1, 2, 0], [2, 0, 1]]) * 0.5
            sine = np.linalg.norm(w, axis=1)
            angle = np.arctan2(sine, (np.trace(diff, axis1=1, axis2=2) - 1) * 0.5)
            w *= (angle / np.maximum(sine, 1e-10))[:, None]
            e = np.column_stack([goals - p, w])
            error = np.linalg.norm(goals - p, axis=1) + 0.2 * angle
            mask = error < residual
            best[mask], residual[mask] = q[mask], error[mask]
            if residual.max() < 1e-5:
                break
            J = np.concatenate((np.cross(axes, p - np.stack(origins)), axes), axis=2).transpose(1, 0, 2)
            for _ in range(2):
                JT = J.transpose(0, 2, 1)
                dq = (J @ np.linalg.solve(JT @ J + 0.00045 * np.eye(6), e[:, :, None]))[:, :, 0]
                blocked = ((q < self.limits[0] + 1e-5) & (dq < 0)) | (
                    (q > self.limits[1] - 1e-5) & (dq > 0)
                )
                if not blocked.any():
                    break
                J[blocked] = 0.0
            q = np.clip(q + dq / np.maximum(1, abs(dq).max(1)[:, None] / 0.42), *self.limits)
        return best, residual

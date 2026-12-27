import math
from dataclasses import dataclass, field, replace

import numpy as np

from dg_contracts import ActionChunk, EmbodimentPublicSpec, ObservationFrame, Pose7D, TaskPublicSpec
from dg_primitives import (
    is_thumb_link,
    UrdfArmHandChain, UrdfKinematicTree, arm_hand_chain_from_embodiment,
    default_xarm7_xhand_chain, forward_kinematics, hand_collision_spheres,
    hand_kinematic_frame, inverse_kinematics, kinematic_tree_from_embodiment,
    phase_ramp, smoothstep_quintic,
)

_ARM_VEL_RAD_S = .85
_DUAL_OR_CONFINED_ARM_VEL_RAD_S = .75
_ARM_ACCEL_RAD_S2 = 3.5
_ARM_JERK_RAD_S3 = 25.
_HAND_VEL_RAD_S = 1.8
_HAND_ACCEL_RAD_S2 = 8.
_HAND_JERK_RAD_S3 = 60.


_SHADOW_CLOSED = np.array(
    [0.0, 0.92, 1.02, 0.72] * 3
    + [0.30, 0.0, 0.92, 1.02, 0.72]
    + [0.62, 1.08, 0.15, 0.42, 0.68],
    dtype=float,
)


def palmar_grasp_basis(yaw_rad: float, tilt_deg: float = 22.0) -> np.ndarray:
    u = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=float)
    v = np.array([-u[1], u[0], 0.0], dtype=float)
    s, c = np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))
    # INVARIANT: Canonical +X curls downward (-Z_world) while +Z extends forward (+u) pitched down by tilt_deg.
    return np.column_stack((-s * u - np.array([0.0, 0.0, c]), v, c * u - np.array([0.0, 0.0, s])))


_XHAND = ("thumb_bend_joint", "thumb_rota_joint1", "thumb_rota_joint2", "index_bend_joint") + tuple(
    f"{digit}_joint{i}" for digit in ("index", "mid", "ring", "pinky") for i in (1, 2)
)
_SHADOW = tuple(f"{digit}J{i}" for digit in ("FF", "MF", "RF", "LF", "TH")
                for i in range(5 if digit in ("LF", "TH") else 4, 0, -1))


def default_hand_closure(body: EmbodimentPublicSpec) -> np.ndarray:
    hand = slice(body.arm_dof, None)
    return _default_closed(_profile(body.joint_names[hand]), np.asarray(body.joint_limits_rad[hand]),
                           _finger_paths(body))


def _profile(names: tuple[str, ...]) -> str:
    for label, suffixes in (("xhand", _XHAND), ("shadow", _SHADOW)):
        if len(names) == len(suffixes) and all(n.endswith(s) for n, s in zip(names, suffixes)):
            return label
    return "generic"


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
    return tuple(tuple(dict.fromkeys(path[name] for name in reversed(path) if name not in shared))
                 for path in paths)


def _default_closed(profile: str, hand_limits: np.ndarray, paths: tuple[tuple[int, ...], ...]) -> np.ndarray:
    low, high = hand_limits.T
    if profile == "xhand":
        raw = np.array([1.58, 0.49, 0.90, 0.0] + [0.83, 1.02] * 4, dtype=float)
    elif profile == "shadow":
        raw = _SHADOW_CLOSED.copy()
    else:
        raw = np.zeros_like(low)
        for path in paths:
            for i in path:
                if high[i] > 0 and low[i] < 0 and min(high[i], -low[i]) >= .8 * max(high[i], -low[i]):
                    continue
                raw[i] = .55 * (high[i] if high[i] >= -low[i] else low[i])
    return np.clip(raw, low, high)


@dataclass(frozen=True)
class Arm:
    chain: UrdfArmHandChain
    base: Pose7D
    indices: np.ndarray
    current: np.ndarray
    limits: np.ndarray
    arm_dof: int = 7
    hand_dof: int = 12
    tree: UrdfKinematicTree | None = None
    palm_link: str = ""
    fingertip_links: tuple[str, ...] = ()
    canonical_to_palm: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    grasp_center_palm_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    finger_reach_m: float = 0.0
    open_tips_palm_m: tuple[np.ndarray, ...] = ()
    velocity_limits: np.ndarray | None = None
    hand_order: tuple[int, ...] = ()
    active_order: tuple[int, ...] = ()
    link_collision_spheres: tuple[tuple[str, tuple[float, float, float], float], ...] = ()

    profile: str = "xhand"
    finger_paths: tuple[tuple[int, ...], ...] = ()
    sphere_cache: dict = field(default_factory=dict, compare=False, repr=False)

    def arm_speed_rad_s(self, *, constrained: bool) -> float | np.ndarray:
        cap = _DUAL_OR_CONFINED_ARM_VEL_RAD_S if constrained else _ARM_VEL_RAD_S
        return cap if self.velocity_limits is None else np.minimum(cap, self.velocity_limits[:self.arm_dof])

    def hand_speed_rad_s(self, indices: int | np.ndarray) -> float | np.ndarray:
        if self.velocity_limits is None:
            return _HAND_VEL_RAD_S
        return np.minimum(_HAND_VEL_RAD_S, self.velocity_limits[indices])

    def solve(self, goal, rotation, seed=None):
        dof = self.arm_dof
        start = self.current[:dof] if seed is None else np.asarray(seed, dtype=float)[:dof]
        dx, dy, _ = np.asarray(goal, dtype=float) - np.asarray(self.base.xyz_m, dtype=float)
        yaw = float(np.arctan2(dy, dx))
        templates = (
            start,
            np.array([.6, .35, 0., 1.25, 0., .9, 0.])[:dof],
            np.array([-.6, .35, 0., 1.25, 0., .9, 0.])[:dof],
            np.array([yaw, .35, 0., 1.25, 0., .9, 0.])[:dof],
            np.array([yaw, 1.8, 0., -1.3, 0., 2., 0.])[:dof],
        )
        seeds = tuple(
            np.pad(s, (0, max(0, dof - len(s))))[:dof]
            for s in templates
        )
        candidates = inverse_kinematics(self.chain, seeds, goal, rotation, self.base,
                                        joint_limits_rad=self.limits[:dof])
        positions, rotations = forward_kinematics(self.chain, candidates, self.base)
        residual = (np.linalg.norm(positions - goal, axis=1)
                    + .25 * np.linalg.norm(rotations - rotation, axis=(1, 2)))
        travel = np.max(np.abs(candidates - start), axis=1)
        best = int(np.argmin(residual + .002 * travel))
        return candidates[best], float(residual[best])

    def waypoint(self, goal, rotation, seed):
        q, error = self.solve(goal, rotation, seed)
        if error > .008:
            raise ValueError("unreachable palm waypoint")
        return q

    def raised(self, goal, rotation, seed):
        q, error = self.solve(goal, rotation, seed)
        if error <= .003:
            return q
        inward = np.asarray(self.base.xyz_m, dtype=float) - np.asarray(goal, dtype=float)
        inward[2] = 0.
        return self.waypoint(np.asarray(goal, dtype=float) + .055 * inward / max(float(np.linalg.norm(inward)), .055),
                             rotation, seed)

    def opened(self) -> np.ndarray:
        low, high = self.limits[self.arm_dof:].T
        return np.clip(np.zeros(self.hand_dof, dtype=float), low, high)

    def closed(self, minimum=.55):
        if self.tree is None:
            hand = np.array([.62, .73, .65, .25] + [.85, .8] * 4, dtype=float)
            return self.ensure_closure(hand, minimum)
        hand = _default_closed(self.profile, self.limits[self.arm_dof:], self.finger_paths)
        if self.profile == "xhand":
            return self.ensure_closure(hand, minimum)
        return hand

    def ensure_closure(self, hand: np.ndarray, minimum: float = .55) -> np.ndarray:
        low, high = self.limits[self.arm_dof:].T
        hand = np.clip(hand, low, high)
        if self.profile == "generic":
            target = _default_closed(self.profile, self.limits[self.arm_dof:], self.finger_paths)
            delta = target - self.opened()
            span = float(np.abs(delta).sum())
            if span:
                progress = float(np.clip((hand - self.opened()) * np.sign(delta), 0., np.abs(delta)).sum()) / span
                if progress < min(1., minimum):
                    hand += min(1., (minimum - progress) / (1. - progress)) * (target - hand)
            return hand
        deficit = minimum * len(hand) - float(np.maximum(hand, 0.).sum())
        if deficit > 0:
            reserve = np.maximum(high, 0.) - np.maximum(hand, 0.)
            if reserve.sum() > 0:
                flex = np.maximum(hand, 0.) + min(1., deficit / float(reserve.sum())) * reserve
                hand = np.minimum(flex, high)
        return hand

    def distal_local_indices(self) -> np.ndarray:
        if self.tree is None:
            return np.array([self.arm_dof + i for i in (2, 5, 7, 9, 11)], dtype=int)
        return np.array(sorted({self.arm_dof + path[-1] for path in self.finger_paths if path}), dtype=int)

    def tightening_delta(self, local: np.ndarray, q: np.ndarray, amount_rad: float | np.ndarray) -> np.ndarray:
        low, high = self.limits[local].T
        negative = (self.profile == "generic") & (-low > high)
        direction = np.where(negative, -1., 1.)
        reserve = np.maximum(0., direction * (np.where(negative, low, high) - q) - .01)
        return direction * np.minimum(reserve, amount_rad)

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
            full = np.concatenate((self.current[:self.arm_dof], q))
            frames = self.tree.link_transforms(full[list(self.active_order)] if self.active_order else full)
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
                self.tree, ordered, palm_link=self.palm_link,
                finger_radius_m=finger_radius_m, palm_radius_m=palm_radius_m,
            )

        if len(self.sphere_cache) < 32:
            self.sphere_cache[key] = result
        return result

    def _preflex_preshape(self, alpha: float) -> np.ndarray:
        q_open = self.opened()
        if alpha <= 0.0:
            return q_open
        q = q_open.copy()
        if self.profile == "xhand":
            q[0] = alpha * 1.58
            q[1] = -0.35 * alpha
            q[2] = 0.45 * alpha
            q[4::2] = 0.05 * alpha
            q[5::2] = 0.35 * alpha
        elif self.profile == "shadow":
            for base in (0, 4, 8):
                q[base + 1] = 0.05 * alpha
                q[base + 2] = 0.25 * alpha
                q[base + 3] = 0.20 * alpha
            q[12] = 0.0
            q[14] = 0.05 * alpha
            q[15] = 0.25 * alpha
            q[16] = 0.20 * alpha
            q[17] = 0.0
            q[18] = 0.25 * alpha
            q[20] = -0.35 * alpha
            q[21] = 0.0
        else:
            q_closed = self.closed()
            q = q_open + 0.35 * alpha * (q_closed - q_open)
        return np.clip(q, *self.limits[self.arm_dof:].T)

    def preshape_for_grasp(
        self,
        grasp_point_world: np.ndarray,
        canonical_rotation: np.ndarray,
        *,
        table_height_m: float | None = None,
        min_tip_clearance_m: float = 0.005,
        target_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        palm_rot = np.asarray(canonical_rotation, dtype=float) @ self.canonical_to_palm
        target = np.asarray(grasp_point_world, dtype=float)
        if self.tree is None:
            return target.copy(), palm_rot, self.opened()
        ideal_palm = target - palm_rot @ self.grasp_center_palm_m
        if table_height_m is None and target_bounds is None:
            return ideal_palm, palm_rot, self._preflex_preshape(1.0)
        floor_z = float(table_height_m) + min_tip_clearance_m if table_height_m is not None else -np.inf
        best_q = self._preflex_preshape(1.0)
        best_palm = ideal_palm.copy()
        best_score = np.inf
        for alpha in (1.0, 0.7, 0.35, 0.0):
            q_pre = self._preflex_preshape(alpha)
            pts, radii = self.collision_spheres(q_pre, finger_radius_m=0.010, palm_radius_m=0.028)
            world = pts @ palm_rot.T + ideal_palm
            lowest_z = float(np.min(world[:, 2] - radii))
            shift_z = max(0.0, floor_z - lowest_z)
            cand_palm = ideal_palm + np.array([0.0, 0.0, shift_z], dtype=float)
            pen = 0.0
            if target_bounds is not None:
                lo_t, hi_t = target_bounds
                w_cand = world + np.array([0.0, 0.0, shift_z], dtype=float)
                clamped = np.clip(w_cand, lo_t, hi_t)
                gaps = np.linalg.norm(w_cand - clamped, axis=1) - radii
                pen = float(max(0.0, -float(gaps.min())))
            score = 4.0 * shift_z + 10.0 * pen + 0.001 * (1.0 - alpha)
            if score < best_score:
                best_score = score
                best_q = q_pre
                best_palm = cand_palm
        return best_palm, palm_rot, best_q

    def palm_pose_for_grasp(
        self,
        grasp_point_world: np.ndarray,
        canonical_rotation: np.ndarray,
        *,
        table_height_m: float | None = None,
        min_tip_clearance_m: float = 0.010,
    ) -> tuple[np.ndarray, np.ndarray]:
        palm_pos, palm_rot, _ = self.preshape_for_grasp(
            grasp_point_world, canonical_rotation,
            table_height_m=table_height_m, min_tip_clearance_m=min_tip_clearance_m,
        )
        return palm_pos, palm_rot


def arms_for(spec: TaskPublicSpec, obs: ObservationFrame, count=1) -> tuple[Arm, ...]:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    if len(spec.robot_names) != count or (spec.embodiments and len(spec.embodiments) != count):
        raise ValueError("unexpected robot count")
    limits = np.asarray(spec.joint_limits_rad, dtype=float)
    total_dof = len(spec.joint_names)
    if (limits.shape != (total_dof, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] > limits[:, 1])):
        raise ValueError("invalid joint limits")
    has_kin = bool(spec.embodiments) and all(bool(b.kinematic_joints) for b in spec.embodiments)
    if not has_kin and total_dof != count * 19:
        raise ValueError("expected one 19-joint chain per robot")
    arms = []
    offset = 0
    for i, robot in enumerate(spec.robot_names):
        state = next((s for s in obs.robot_joints if s.robot_id == robot), None)
        if state is None:
            raise ValueError("missing robot state")
        body = next((b for b in spec.embodiments if robot in (b.embodiment_id, b.side)), None)
        if body is None and spec.embodiments:
            body = spec.embodiments[i]
        side = body.side if body else robot
        if body is not None and body.kinematic_joints:
            tree = kinematic_tree_from_embodiment(body)
            chain = arm_hand_chain_from_embodiment(body)
            base = body.base_pose_world
            arm_dof = body.arm_dof
            hand_dof = body.hand_dof
            width = arm_dof + hand_dof
            names = body.joint_names
        else:
            tree = None
            chain = default_xarm7_xhand_chain("left" if side == "left" else "right")
            base = body.base_pose_world if body else chain.base_pose
            arm_dof, hand_dof, width = 7, 12, 19
            block = spec.joint_names[offset:offset + width]
            names = body.joint_names if body else block
            if set(names) == set(chain.joint_names):
                names = chain.joint_names
            if len(names) != 19 or (body and (body.arm_dof, body.hand_dof) != (7, 12)):
                raise ValueError("unsupported embodiment")
        block = spec.joint_names[offset:offset + width]
        if len(set(spec.joint_names)) == total_dof and set(names) <= set(spec.joint_names):
            indices = np.array([spec.joint_names.index(n) for n in names], dtype=int)
        elif set(names) == set(block):
            indices = np.array([offset + block.index(n) for n in names], dtype=int)
        else:
            indices = np.arange(offset, offset + width, dtype=int)
        offset += width
        positions = dict(zip(state.joint_names, state.positions_rad, strict=True))
        if not positions.keys() >= set(names):
            names = tuple(spec.joint_names[j] for j in indices)
        if not positions.keys() >= set(names):
            raise ValueError("incomplete joint observation")
        current = np.asarray([positions[n] for n in names], dtype=float)
        if not np.isfinite(current).all():
            raise ValueError("invalid joint positions")
        bounds = limits[indices]
        canonical = np.eye(3, dtype=float)
        grasp_center = np.zeros(3, dtype=float)
        finger_reach = 0.0
        open_tips: tuple[np.ndarray, ...] = ()
        hand_order: tuple[int, ...] = ()
        active_order: tuple[int, ...] = ()
        vel_limits = np.array([3.14] * arm_dof + [3.0] * hand_dof, dtype=float)
        profile = "xhand"
        paths = ()
        if tree is not None and body is not None:
            vel_map = dict(zip(tree.active_joint_names, tree.joint_velocity_limits_rad_s, strict=True))
            vel_limits = np.array(
                [
                    min(3.14 if k < arm_dof else 3.0, float(vel_map.get(n) or (3.14 if k < arm_dof else 3.0)))
                    for k, n in enumerate(names)
                ],
                dtype=float,
            )
            q_open = np.clip(np.zeros(hand_dof, dtype=float), bounds[arm_dof:, 0], bounds[arm_dof:, 1])
            profile = _profile(names[arm_dof:])
            paths = _finger_paths(body)
            q_closed = _default_closed(profile, bounds[arm_dof:], paths)
            hand_order = tuple(names.index(n) - arm_dof for n in tree.hand_joint_names)
            active_order = tuple(names.index(n) for n in tree.active_joint_names)
            frame = hand_kinematic_frame(
                tree,
                body.palm_link,
                body.fingertip_links,
                q_open=q_open[list(hand_order)],
                q_closed=q_closed[list(hand_order)],
            )
            canonical = frame["canonical_to_palm_rot"]
            grasp_center = frame["grasp_center_palm_m"]
            finger_reach = float(frame["finger_reach_m"])
            open_tips = tuple(frame["fingertip_open_palm_m"].values())
        arms.append(
            Arm(
                chain, base, indices, np.clip(current, *bounds.T), bounds,
                profile=profile, finger_paths=paths,
                arm_dof=arm_dof, hand_dof=hand_dof, tree=tree,
                palm_link=body.palm_link if body else "",
                fingertip_links=body.fingertip_links if body else (),
                canonical_to_palm=canonical, grasp_center_palm_m=grasp_center,
                finger_reach_m=finger_reach, open_tips_palm_m=open_tips,
                velocity_limits=vel_limits, hand_order=hand_order, active_order=active_order,
                link_collision_spheres=body.link_collision_spheres if body else (),
            )
        )
    if len(set(np.concatenate([a.indices for a in arms]))) != total_dof:
        raise ValueError("overlapping joint assignments")
    return tuple(arms)


def _approach_curve(start: np.ndarray, pre: np.ndarray, end: np.ndarray, max_ticks: int, hz: float,
                    limits: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray,
                    jerk: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    distances = np.max(np.abs(np.diff([start, pre, end], axis=0)) / velocity, axis=1)
    if min(distances) == 0:
        return None
    fraction = distances[0] / distances.sum()
    n = max(2, math.ceil(hz * 1.875 * distances.sum()))
    while n <= max_ticks:
        phase = smoothstep_quintic(n)
        split = 1 + int(np.argmin(np.abs(phase[:-1] - fraction)))
        knots = np.array([0., phase[split - 1], 1.])
        rows = cubic_spline_eval(knots, np.stack((start, pre, end)), phase)
        rows[split - 1], rows[-1] = pre, end
        if (rows < limits[:, 0]).any() or (rows > limits[:, 1]).any():
            return None
        scale = motion_scale(rows, start, hz, velocity, acceleration, jerk)
        if scale <= 1.:
            return rows[:split], rows[split:]
        n = max(n + 1, math.ceil(n * scale))
    return None


def trajectory(spec, obs, arms, phases, *, thumb_lead=False):
    hz = spec.control_hz
    steps = min(spec.budget.max_steps, obs.remaining_budget.max_steps)
    actions = min(spec.budget.max_actions, obs.remaining_budget.max_actions)
    hold = math.ceil(1.15 * hz)
    if not phases or actions < len(phases) or steps < len(phases):
        raise ValueError("insufficient action budget")
    if phases[-1][0] != "hold" and actions > len(phases) and steps >= len(phases) + hold:
        phases = [*phases, ("hold", phases[-1][1])]
    indices = np.concatenate([a.indices for a in arms])
    limits = np.asarray(spec.joint_limits_rad)[indices]
    constrained = len(arms) > 1 or bool(spec.fixtures)
    is_arm = np.concatenate([np.arange(len(a.indices)) < a.arm_dof for a in arms])
    velocity = np.empty(len(indices))
    offset = 0
    for a in arms:
        split = offset + a.arm_dof
        velocity[offset:split] = a.arm_speed_rad_s(constrained=constrained)
        velocity[split:split + a.hand_dof] = a.hand_speed_rad_s(np.arange(a.arm_dof, len(a.indices)))
        offset += len(a.indices)
    acceleration = np.where(is_arm, _ARM_ACCEL_RAD_S2, _HAND_ACCEL_RAD_S2)
    jerk = np.where(is_arm, _ARM_JERK_RAD_S3, _HAND_JERK_RAD_S3)
    arm = arms[0]
    thumb = next((path for tip, path in zip(arm.fingertip_links, arm.finger_paths)
                  if is_thumb_link(tip)), (0,) if arm.tree is None else ())
    thumb_idx = arm.arm_dof + thumb[0] if thumb_lead and thumb else None
    start = np.concatenate([a.current for a in arms])
    segments = []
    for phase, goal in phases:
        end = np.clip(goal, *limits.T)
        travel = np.abs(end - start)
        n = max(1, math.ceil(hz * 1.875 * np.max(travel / velocity)),
                math.ceil(hz * np.sqrt((10.0 / math.sqrt(3.0)) * np.max(travel / acceleration))),
                math.ceil(hz * np.cbrt(60. * np.max(travel / jerk))))
        if phase == "hold":
            n = max(n, hold)
        if phase == "lift":
            n = max(n, math.ceil(.5 * hz))
        lead = None
        if phase == "close" and thumb_idx is not None:
            while n <= steps:
                t = phase_ramp(n)
                lead = quintic(t + .20 * np.sin(np.pi * t)**2)
                scale = motion_scale(lead * travel[thumb_idx], 0., hz, velocity[thumb_idx],
                                     _HAND_ACCEL_RAD_S2, _HAND_JERK_RAD_S3)
                if scale <= 1.:
                    break
                n = math.ceil(n * scale)
        segments.append((phase, start, end, n, lead))
        start = end
    total = sum(segment[3] for segment in segments)
    approach = None
    if (total > steps and not spec.fixtures and len(arms) == 1
            and [s[0] for s in segments[:3]] == ["reach", "pregrasp", "grasp"]):
        _, reach, pre, first, _ = segments[1]
        _, _, grasp, second, _ = segments[2]
        approach = _approach_curve(reach, pre, grasp, first + second - 1, hz,
                                   limits, velocity, acceleration, jerk)
        if approach is not None:
            total += sum(map(len, approach)) - first - second
    if total > steps and segments[-1][0] == "hold" and len(segments) > 1:
        phase, start, end, n, lead = segments[-1]
        if np.array_equal(start, end):
            total -= n
            segments.pop()
            if steps > total:
                segments.append((phase, start, end, steps - total, lead))
    if total > steps:
        raise ValueError("insufficient steps for smooth motion")
    chunks = []
    for i, (phase, start, end, n, lead) in enumerate(segments):
        if approach is not None and i in (1, 2):
            rows = approach[i - 1]
            n = len(rows)
        else:
            rows = start + smoothstep_quintic(n)[:, None] * (end - start)
        if lead is not None:
            rows[:, thumb_idx] = start[thumb_idx] + lead * (end[thumb_idx] - start[thumb_idx])
        rows[-1] = end
        rows = np.clip(rows, *limits.T)[:, np.argsort(indices)]
        chunks.append(ActionChunk(f"{obs.obs_seq}:{phase}", obs.obs_seq, tuple(map(tuple, rows)),
                                  n / hz, spec.robot_names, spec.joint_names))
    return tuple(chunks)


def single_plan(spec, obs, arm, rotation, grasp, contact, closed, *, retract=None,
                preshape=None, snug=False, thumb_lead=False, lift_m: float = .16,
                lift_goal: np.ndarray | None = None, approach_dir: np.ndarray | None = None):
    approach = rotation[:, 2] if approach_dir is None else np.asarray(approach_dir, dtype=float)
    pre = arm.waypoint(grasp - .075 * approach, rotation, contact)
    reach = arm.raised(grasp - .15 * approach, rotation, pre)
    opened = arm.opened() if preshape is None else preshape
    phases = [("reach", np.r_[reach, opened]), ("pregrasp", np.r_[pre, opened]),
              ("grasp", np.r_[contact, opened]), ("close", np.r_[contact, closed])]
    seed = contact
    if retract is not None:
        seed = arm.waypoint(retract, rotation, contact)
        if min(spec.budget.max_actions, obs.remaining_budget.max_actions) >= 6:
            phases.append(("retract", np.r_[seed, closed]))
    lift = (
        np.asarray(lift_goal, dtype=float)
        if lift_goal is not None
        else (grasp if retract is None else retract) + np.array([0., 0., lift_m])
    )
    if snug:
        if retract is not None:
            closed = closed.copy()
            if arm.profile == "xhand":
                prox = arm.arm_dof + 4
                reserve = np.maximum(0., arm.limits[prox::2, 1] - .01 - closed[4::2])
                closed[4::2] += np.minimum(.038, reserve)
            else:
                local = arm.distal_local_indices()
                distal = local - arm.arm_dof
                closed[distal] += arm.tightening_delta(local, closed[distal], .038)
        lift_q, error = arm.solve(lift + np.array([0., 0., .036]), rotation, seed)
        if error > .004:
            lift_q = arm.raised(lift, rotation, seed)
    else:
        lift_q = arm.raised(lift, rotation, seed)
    phases.append(("lift", np.r_[lift_q, closed]))
    try:
        return trajectory(spec, obs, (arm,), phases, thumb_lead=thumb_lead)
    except ValueError:
        if arm.tree is not None or snug or thumb_lead or approach_dir is not None:
            raise
        reverse = rotation @ np.diag([-1., -1., 1.])
        alternate = arm.waypoint(grasp, reverse, arm.current)
        return single_plan(spec, obs, arm, reverse, grasp, alternate, closed, retract=retract,
                           preshape=preshape, lift_m=lift_m, lift_goal=lift_goal, approach_dir=approach)


def quintic(t: np.ndarray) -> np.ndarray:
    return t**3 * (10. - 15.*t + 6.*t**2)


def motion_scale(rows: np.ndarray, start: np.ndarray | float, hz: float,
                 velocity: float | np.ndarray, accel: float | np.ndarray, jerk: float | np.ndarray) -> float:
    padded = np.concatenate((np.broadcast_to(start, (3, *rows.shape[1:])), rows, rows[[-1, -1]]))
    v = np.diff(padded, axis=0) * hz
    a = np.diff(v, axis=0) * hz
    j = np.diff(a, axis=0) * hz
    return float(max(np.max(abs(v) / velocity), np.sqrt(np.max(abs(a) / accel)),
                     np.cbrt(np.max(abs(j) / jerk))))


def cubic_spline_eval(knots: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    x = np.asarray(knots, dtype=float)
    y = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if (x.ndim != 1 or y.ndim < 1 or len(x) < 2 or len(x) != len(y)
            or not all(np.isfinite(a).all() for a in (x, y, query)) or not np.all(np.diff(x) > 0)):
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
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(h)-1)
    b = ((t - x[i]) / h[i])[..., None]
    a = 1. - b
    curve = (a**3-a)*second[i] + (b**3-b)*second[i+1]
    result = a*points[i] + b*points[i+1] + curve*h[i][..., None]**2 / 6.
    return result.reshape(t.shape + y.shape[1:])


def tighten_lift(chunks: tuple[ActionChunk, ...], arms: tuple[Arm, ...],
                 first: int, amount_rad: float) -> tuple[ActionChunk, ...]:
    result = []
    for chunk in chunks:
        phase = chunk.action_id.split(":")[-1]
        if phase in ("lift", "hold"):
            rows = np.array(chunk.targets_rad)
            ramp = smoothstep_quintic(len(rows)) if phase == "lift" else np.ones(len(rows))
            for arm in arms:
                if arm.profile == "xhand":
                    hand_offset = max(0, first - 7)
                    local = np.arange(arm.arm_dof + hand_offset, arm.arm_dof + arm.hand_dof, 2)
                else:
                    local = arm.distal_local_indices()
                indices = arm.indices[local]
                rows[:, indices] += ramp[:, None] * arm.tightening_delta(local, rows[-1, indices], amount_rad)
            chunk = replace(chunk, targets_rad=tuple(map(tuple, rows)))
        result.append(chunk)
    return tuple(result)

"""Kinematics and jerk-limited joint trajectories for a shelf."""

import numpy as np
from dg_primitives import (
    hand_kinematic_frame,
    arm_hand_chain_from_embodiment,
    hand_collision_spheres,
    kinematic_tree_from_embodiment,
    pose7d_to_matrix,
    smoothstep_quintic,
)


def palmar_grasp_basis(yaw_rad: float, tilt_deg: float = 22.0) -> np.ndarray:
    u = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=float)
    v = np.array([-u[1], u[0], 0.0], dtype=float)
    s, c = np.sin(np.deg2rad(tilt_deg)), np.cos(np.deg2rad(tilt_deg))
    # INVARIANT: Canonical +X curls downward (-Z_world) while +Z extends forward (+u) pitched down by tilt_deg.
    return np.column_stack(
        (-s * u - np.array([0.0, 0.0, c]), v, c * u - np.array([0.0, 0.0, s]))
    )


def skew(v):
    x, y, z = np.moveaxis(v, -1, 0)
    zero = x * 0
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(v.shape + (3,))


class Model:
    def __init__(self, spec, obs, include_backs=True):
        (body,) = spec.embodiments
        if not body.fingertip_links[1:] or not body.kinematic_joints:
            raise ValueError("missing opposing contacts or kinematics")
        self.body = body
        self.tree = tree = kinematic_tree_from_embodiment(body)
        self.base = body.base_pose_world
        (state,) = obs.robot_joints
        self.robot = state.robot_id
        positions = dict(zip(state.joint_names, state.positions_rad))
        self.order = [body.joint_names.index(n) for n in spec.joint_names]
        self.active = [body.joint_names.index(n) for n in tree.active_joint_names]
        self.chain = arm_hand_chain_from_embodiment(body)
        self.n = n = self.chain.arm_dof
        self.limits = limits = np.asarray(body.joint_limits_rad) + [1.e-6, -1.e-6]
        self.home = np.clip([positions[nm] for nm in body.joint_names], *limits.T)
        self.hl = limits[n:]
        if not self.hl.size or not limits[:n].size:
            raise ValueError("empty active limits")
        speeds = dict(zip(tree.active_joint_names, tree.joint_velocity_limits_rad_s))
        self.velocity_limits = np.array([speeds.get(nm) or np.inf for nm in body.joint_names])
        self.vel = np.minimum(self.velocity_limits, 0.895)
        self.horder = [body.joint_names.index(nm) - n for nm in tree.hand_joint_names]
        self.neutral = np.clip(np.zeros(body.hand_dof), *self.hl.T)
        lo, hi = self.hl.T
        self.flex = np.where(
            abs(lo + hi) < 0.15 * (hi - lo), 0.0, np.where(hi > -lo, hi, lo)
        )
        frame = hand_kinematic_frame(
            tree,
            body.palm_link,
            body.fingertip_links,
            self.neutral[self.horder],
            (0.56 * self.flex)[self.horder],
        )
        self.basis = frame["canonical_to_palm_rot"]
        tips = np.array(list(frame["fingertip_open_palm_m"].values()))
        self.opposing = np.argmin((tips @ self.basis.T)[:, 2])
        self.tips = tips
        self.rays = np.array(list(frame["fingertip_closed_palm_m"].values())) - tips
        # Resolve similar-length digits by their relative motion and separation.
        reach = tips @ self.basis[2]
        if reach.mean() - reach.min() < 0.012:
            spread = np.linalg.norm(tips - tips.mean(0), axis=1)
            divergence = np.linalg.norm(self.rays - self.rays.mean(0), axis=1)
            self.opposing = int(np.argmax(spread + 0.5 * divergence))
        # Palm origins and axes vary. Estimate the common extension axis
        # from the aligned open digits when it differs from palm +Z.
        if np.mean(tips[:,2]) < .55 * np.mean(np.linalg.norm(tips,axis=1)):
            axis = tips.mean(0)
            self.opposing = int(np.argmin(tips @ axis))
            others = np.arange(len(tips)) != self.opposing
            axis = tips[others].mean(0)
            axis /= max(1.e-8,np.linalg.norm(axis))
            curl = self.rays[others].mean(0)
            curl -= (curl @ axis)*axis
            if np.linalg.norm(curl) > .001:
                curl /= np.linalg.norm(curl)
                self.basis = np.stack([curl,np.cross(axis,curl),axis])
        centers, radii = hand_collision_spheres(
            tree, self.neutral[self.horder], palm_link=body.palm_link
        )
        self.hand_reach = (np.max(np.linalg.norm(centers, axis=1) + radii)
                           if len(centers) else np.max(np.linalg.norm(tips, axis=1)))
        # Label spheres by the fingertip whose path contains their link.
        parents = {j.child: j.parent for j in body.kinematic_joints}
        owners = {}
        for i, tip in enumerate(body.fingertip_links):
            while tip != body.palm_link:
                owners.setdefault(tip, []).append(i)
                tip = parents[tip]
        links = {body.palm_link}
        self.edges = []
        self.paths = {body.palm_link: []}
        for edge in tree._ordered:
            if edge.parent not in links:
                continue
            links.add(edge.child)
            index = None
            if edge.kind != "fixed":
                index = body.joint_names.index(edge.mimic_joint or edge.name) - n
            self.edges.append((edge, index))
            self.paths[edge.child] = self.paths[edge.parent] + (
                [] if index is None else [index]
            )
        # Fixed covers follow the bending segment of their parent.
        for edge, _ in self.edges:
            if edge.kind == "fixed" and edge.parent in owners:
                owners.setdefault(edge.child, owners[edge.parent])
        self.spheres = [
            item for item in body.link_collision_spheres if item[0] in links
        ]
        incoming = {e.child: e for e in tree._ordered}
        self.pads = []
        self.backs = []
        for tip in body.fingertip_links:
            e = incoming[tip]
            direction = e.origin[:3, :3].T @ e.origin[:3, 3]
            direction /= max(1e-7, np.linalg.norm(direction))
            # Some terminal frames are virtual end markers. Others sit
            # at the proximal hinge of a solid distal phalanx. Locate that
            # phalanx's centerline and put the pad near its distal end.
            solid = [(np.array(x), r) for link, x, r in body.link_collision_spheres
                     if link == tip and r > .007]
            end = np.zeros(3)
            if solid:
                center, radius = max(solid, key=lambda v: np.linalg.norm(v[0]))
                size = np.linalg.norm(center)
                if size > .005:
                    direction = center / size
                    end = center + direction * min(size, radius - .004)
            self.pads.append(len(self.spheres))
            self.spheres.append((tip, end - .008 * direction, .008))
            if include_backs:
                self.backs.append(len(self.spheres))
                self.spheres.append((tip, end - .024 * direction, .008))
        self.backs = np.array(self.backs)
        self.pads = np.array(self.pads)
        self.labels = np.array(
            [
                owners[link][0] if len(owners.get(link, [])) == 1 else -1
                for link, _, _ in self.spheres
            ]
        )
        self.groups = {}
        for i, (link, p, r) in enumerate(self.spheres):
            self.groups.setdefault(link, []).append(i)
        self.local = np.array([p for _, p, _ in self.spheres])
        self.r = np.array([r for _, _, r in self.spheres])

        self.arm = []
        link = body.palm_link
        while link in incoming:
            e = incoming[link]
            K = skew(e.axis)
            idx = None if e.kind == "fixed" else body.joint_names.index(e.name)
            self.arm.insert(0, (e, idx, K, K @ K))
            link = e.parent
        self.root = pose7d_to_matrix(self.base)
        f = self.tree.link_transforms(self.home[self.active], self.base)
        wrist = next((e for e, i, _, _ in reversed(self.arm) if i is not None), None)
        if wrist is None:
            raise ValueError("unreachable palm")
        to_hand = np.linalg.inv(f[body.palm_link])
        pivot = (to_hand @ f[wrist.child])[:3, 3]
        axis = (to_hand @ f[wrist.child])[:3, :3] @ wrist.axis
        wrist_points = [
            (to_hand @ f[l] @ np.r_[point, 1.0])[:3]
            for l, point, r in body.link_collision_spheres
            if l == wrist.parent
        ]
        if wrist_points:
            self.wrist = pivot + axis * np.median(
                (np.array(wrist_points) - pivot) @ axis
            )
        else:
            self.wrist = pivot

    def hand(self, q, rotation, derivatives=True):
        """Batched palm-relative FK and spatial derivatives of each collision center."""
        k, m = q.shape
        frames = {self.body.palm_link: (np.zeros((k, 3)), rotation)}
        jac = {self.body.palm_link: np.zeros((k, 6, m))}
        for edge, index in self.edges:
            p, R = frames[edge.parent]
            p = p + R @ edge.origin[:3, 3]
            R = R @ edge.origin[:3, :3]
            J = jac[edge.parent]
            if index is not None:
                J = J.copy()
                a = edge.mimic_multiplier if edge.mimic_joint is not None else 1.0
                angle = (a * q[:, index] + edge.mimic_offset)[:, None]
                axis = R @ edge.axis
                if edge.kind == "prismatic":
                    p += axis * angle
                    J[:, :3, index] += a * axis
                else:
                    J[:, :3, index] += a * np.cross(p, axis)
                    J[:, 3:, index] += a * axis
                    K = skew(edge.axis)
                    R = R @ (
                        np.eye(3)
                        + np.sin(angle)[:, :, None] * K
                        + (1 - np.cos(angle))[:, :, None] * (K @ K)
                    )
            frames[edge.child] = p, R
            jac[edge.child] = J
        points = np.empty((k, len(self.r), 3))
        D = np.empty(points.shape + (m,)) if derivatives else None
        for link, ids in self.groups.items():
            p, R = frames[link]
            s = self.local[ids] @ R.transpose(0, 2, 1) + p[:, None]
            points[:, ids] = s
            if derivatives:
                D[:, ids] = jac[link][:, None, :3] - skew(s) @ jac[link][:, None, 3:]
        return points, D

    def arm_fk(self, q, frames=None):
        p = self.root[:3, 3]
        R = np.broadcast_to(self.root[:3, :3], (len(q), 3, 3))
        pivots = np.empty((len(q), self.n, 3))
        axes = np.empty_like(pivots)
        for edge, i, K, KK in self.arm:
            p = p + R @ edge.origin[:3, 3]
            R = R @ edge.origin[:3, :3]
            if i is not None:
                axes[:, i] = R @ edge.axis
                pivots[:, i] = p
                t = q[:, i, None, None]
                R = R @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * KK)
            if frames is not None:
                frames[edge.child] = p, R
        return p, R, pivots, axes

    def solve(self, initial, goal, rot, local, iters=18, weight=0.16):
        """Damped least squares with a pivot at the object center."""
        if not initial.size:
            raise ValueError("no IK seeds")
        q = initial.copy()
        for _ in range(iters):
            if self.expired():
                break
            p, R, pivots, axes = self.arm_fk(q)
            x = p + (R @ local[:, :, None])[:, :, 0]
            W = rot @ R.transpose(0, 2, 1)
            omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
            Jt = np.concatenate(
                (np.cross(axes, x[:, None] - pivots), weight * axes), axis=2
            )
            err = np.column_stack((goal - x, weight * omega))
            dq = np.linalg.solve(
                Jt @ Jt.transpose(0, 2, 1) + 0.00024 * np.eye(self.n),
                Jt @ err[:, :, None],
            )[:, :, 0]
            q = np.clip(
                q + dq / np.maximum(1.0, abs(dq).max(1, keepdims=True) / 0.28),
                *self.limits[: self.n].T,
            )
            if abs(dq).max() < 0.0001:
                break
        return q

    def lower_elbow(self, arm):
        """Use the redundant arm motion to lower the median pivot at fixed palm pose."""
        q = arm[None].copy()
        goal, rot, pivots, _ = self.arm_fk(q)
        links = np.linalg.norm(np.diff(pivots[0], axis=0), axis=1)
        length = np.r_[0.0, np.cumsum(links)]
        elbow = int(np.argmin(abs(length - 0.5 * length[-1])))
        if pivots[0, elbow, 2] < 0.195:
            return None
        for _ in range(24):
            if self.expired():
                return None
            p, r, j, axis = self.arm_fk(q)
            err = rot @ r.transpose(0, 2, 1)
            omega = 0.5 * (err - err.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
            A = np.column_stack((np.cross(axis[0], p[0] - j[0]), 0.16 * axis[0]))
            B = np.cross(axis[0], j[0, elbow] - j[0])[:, 2]
            B[elbow:] = 0.0
            J = np.column_stack((A, 0.3 * B))
            dz = np.clip(0.187 - j[0, elbow, 2], -0.045, 0.045)
            dq = np.linalg.solve(
                J @ J.T + 0.00016 * np.eye(self.n),
                J @ np.r_[goal[0] - p[0], 0.16 * omega[0], 0.3 * dz],
            )
            q = np.clip(
                q + dq / max(1.0, abs(dq).max() / 0.11), *self.limits[: self.n].T
            )
        p, r, j, _ = self.arm_fk(q)
        if (
            max(j[0, elbow, 2], j[0, -1, 2]) < 0.20
            and max(j[0, elbow, 0], j[0, -1, 0]) < 0.44
            and np.linalg.norm(goal - p) < 0.001
            and np.linalg.norm(r - rot) < 0.008
        ):
            return q[0]

    def segment(self, a, b, hz, minimum=0.0):
        """Quintic end caps join a cruise with continuous acceleration."""
        travel = abs(b - a)
        vtime = np.max(travel / self.vel)
        d = travel.max()
        basic = max(1.875 * vtime, np.sqrt(5.78 * d / 4.9), np.cbrt(60 * d / 39.0))
        ramp = 0.395
        cruise = max(2 * ramp, vtime + 0.996 * ramp)
        n = int(np.ceil(hz * max(minimum, min(basic, cruise), 0.05)))
        if n / hz >= basic:
            phase = smoothstep_quintic(n)
        else:
            t = np.arange(1, n + 1) / hz
            u = np.minimum(t, n / hz - t)
            z = u / ramp
            eased = ramp * z**3 * (1.02 - 0.53 * z + 0.012 * z * z)
            phase = np.where(u < ramp, eased, u - 0.498 * ramp) / (
                n / hz - 0.996 * ramp
            )
            phase = np.where(t < n / hz / 2, phase, 1.0 - phase)
        return a + phase[:, None] * (b - a)

    def blend(self, polyline, hz, interval):
        """Apply quintic easing to velocity transitions on a joint polyline."""
        path = np.asarray(polyline)
        if len(path) < 2 or not path.size:
            raise ValueError("no motion segments")
        velocity = np.diff(path, axis=0)
        duration = np.maximum(np.max(abs(velocity) / self.vel, axis=1), 0.285 if self.fast and self.high_lane else .39)
        duration = np.maximum(duration, interval)
        for _ in range(16):
            rate = velocity / duration[:, None]
            jump = np.diff(np.vstack((0 * rate[0], rate, 0 * rate[0])), axis=0)
            speed = abs(jump).max(axis=1)
            width = np.maximum(np.sqrt(6.15 * speed / 39.0), 1.55 * speed / 4.9)
            needed = 0.5 * (width[:-1] + width[1:])
            if np.all(duration >= needed):
                break
            duration = np.maximum(duration, 1.02 * needed)
        else:
            raise ValueError("timing failed to converge")
        # The symmetric through-point uses quintic Hermite boundary conditions
        # with zero curvature. For these symmetric endpoints the fifth term cancels.
        times = np.r_[0.0, np.cumsum(duration)] + 0.5 * width[0]
        ticks = int(np.ceil((times[-1] + 0.5 * width[-1]) * hz))
        width = np.maximum(width, 0.0001)
        t = np.arange(1, ticks + 1)[:, None] / hz - times
        u = np.clip(0.5 + t / width, 0.0, 1.0)
        curve = width * u**3 * (1.0 - 0.5 * u)
        ramp = np.where(t > 0.5 * width, t, curve)
        return path[0] + ramp @ jump

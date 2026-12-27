"""Solve a tip-to-surface squeeze at a common wrist pose."""

from time import process_time

import numpy as np
from dg_primitives import euler_xyz_to_matrix

from ._motion import palmar_grasp_basis


class Fingertips:
    def __init__(self, arm, body, deadline):
        self.deadline = deadline
        self.cache = {}
        self.arm = arm
        edges = {j.child: j for j in body.kinematic_joints}

        def links(n):
            path = []
            while n != body.palm_link:
                if n not in edges or len(path) >= len(edges):
                    return None
                path.append(edges[n])
                n = edges[n].parent
            return path

        spheres = [(n, c, r) for n, c, r in body.link_collision_spheres if links(n) is not None]
        self.r = np.array([0.0] * len(body.fingertip_links) + [r for n, c, r in spheres])
        self.xyz = np.array(
            [[0.0, 0.0, 0.0]] * len(body.fingertip_links) + [list(c) for n, c, r in spheres]
        )
        self.names = list(body.fingertip_links) + [n for n, c, r in spheres]
        # A fingertip frame may sit at a distal joint. For a moving
        # phalanx estimate the fleshy end from its sphere's local offset.
        for i, name in enumerate(body.fingertip_links):
            centers = [np.array(c) for link, c, r in spheres if link == name]
            if centers and edges[name].joint_type != "fixed":
                self.xyz[i] = 1.65 * max(centers, key=np.linalg.norm)
        paths = [links(n) for n in self.names]
        if any(path is None for path in paths) or len(body.fingertip_links) < 2:
            raise ValueError("incomplete opposing geometry")
        self.axes = []
        for edge in body.kinematic_joints:
            if edge.joint_type == "fixed":
                continue
            mask = np.array([edge in p for p in paths])
            if mask.any():
                index = body.joint_names.index(edge.mimic_joint or edge.name) - arm.arm_dof
                if index >= 0:
                    self.axes.append((edge, index, mask))
        self.n = len(body.fingertip_links)
        self.lb, self.ub = arm.limits[arm.arm_dof :].T
        rest = self.fk(arm.opened(), np.eye(3))[0][: self.n]
        self.opp = np.argmax(np.linalg.norm(rest - np.median(rest, axis=0), axis=1))
        self.sign = np.where(np.arange(self.n) == self.opp, -1.0, 1.0)

    def fk(self, q, rot):
        key = (q.tobytes(), rot.tobytes())
        if key in self.cache:
            p, jac = self.cache[key]
            return p.copy(), jac
        a = self.arm
        full = np.r_[a.current[: a.arm_dof], q]
        frames = a.tree.link_transforms(full[list(a.active_order)])
        origin = frames[a.palm_link][:3, 3]
        basis = rot @ frames[a.palm_link][:3, :3].T
        F = np.array([frames[k][:3] for k in self.names])
        p = (F[:, :, 3] - origin + np.einsum("ijk,ik->ij", F[:, :, :3], self.xyz)) @ basis.T
        jac = np.zeros((len(p), 3, len(q)))
        for edge, k, mask in self.axes:
            child = frames[edge.child]
            axis = basis @ child[:3, :3] @ edge.axis
            delta = (
                axis
                if edge.joint_type == "prismatic"
                else np.cross(axis, p[mask] - basis @ (child[:3, 3] - origin))
            )
            jac[mask, :, k] += delta * (edge.mimic_multiplier if edge.mimic_joint else 1.0)
        if len(self.cache) < 192:
            self.cache[key] = (p.copy(), jac)
        return p, jac

    def solve(self, q, rot, origin, goals, free, floor, weight_z, upright=False):
        """Bounded fingertip IK, optionally freeing the six palm coordinates."""
        if not q.size or not goals.size:
            raise ValueError("empty pad solve")
        rest = q.copy()
        scale = 0.065
        weights = np.ones_like(goals)
        weights[:, 1] = 0.36
        weights[:, 2] = weight_z
        weights[self.opp] *= np.sqrt(self.n - 1)
        for _ in range(14):
            if process_time() >= self.deadline:
                break
            p, jac = self.fk(q, rot)
            p += origin
            if free:
                # Rotate around the intended grip.
                motion = np.cross(np.eye(3)[None], p[:, None]).transpose(0, 2, 1)
                shift = np.broadcast_to(scale * np.eye(3), motion.shape)
                jac = np.concatenate((jac, motion, shift), axis=2)
            gap = floor - p[:, 2]
            active = gap > 0
            J = np.vstack(
                ((jac[: self.n] * weights[:, :, None]).reshape(-1, jac.shape[2]), jac[active, 2] * 1.3)
            )
            e = np.r_[((goals - p[: self.n]) * weights).ravel(), gap[active] * 1.3]
            if upright:
                # Discourage a low, flared middle phalanx from landing
                # on adjacent clutter before the pads enter the gap.
                x = p[:, 0]
                lateral = abs(x) - np.max(abs(goals[:, 0])) - 0.005
                below = 0.043 - p[:, 2]
                near = (lateral > 0) & (below > 0) & (self.r > 0.0)
                if near.any():
                    outward = jac[near, 0] * np.sign(x[near, None])
                    jwall = np.where((lateral[near] < below[near])[:, None], outward, -jac[near, 2])
                    J = np.vstack((J, 0.48 * jwall))
                    e = np.r_[e, -0.48 * np.minimum(below[near], lateral[near])]
                if free:
                    wrist = np.zeros((3, J.shape[1]))
                    wrist[:, -6:-3] = np.cross(np.eye(3), origin).T
                    wrist[:, -3:] = scale * np.eye(3)
                    J = np.vstack((J, 0.18 * wrist[:2]))
                    e = np.r_[e, -0.18 * origin[:2]]
            A = J.T @ J + np.eye(J.shape[1]) * 0.007**2
            rhs = J.T @ e
            rhs[: len(q)] += 0.004**2 * (rest - q)
            for _ in range(4):
                step = np.linalg.solve(A, rhs)
                dq = step[: len(q)]
                blocked = ((q <= self.lb + 1e-5) & (dq < 0)) | ((q >= self.ub - 1e-5) & (dq > 0))
                ids = np.flatnonzero(blocked)
                if not len(ids):
                    break
                A[ids, ids] += 1.0
            step /= max(1.0, abs(step).max() / 0.24)
            q = np.clip(q + step[: len(q)], self.lb, self.ub)
            if free:
                dr = euler_xyz_to_matrix(step[-6:-3])
                rot = dr @ rot
                origin = dr @ origin + scale * step[-3:]
            if abs(step).max() < 0.00045:
                break
        return q, rot, origin

    def seat(self, frame, opened, closed, width, height, z, tilt, upright=False, level=False):
        rot = palmar_grasp_basis(0.0, tilt) @ frame["canonical_to_palm_rot"]
        q = opened + np.clip(0.68 - 4.4 * width, 0.10, 0.58) * (closed - opened)
        first = self.fk(q, rot)[0][: self.n]
        y = first[:, 1] - first[self.sign > 0, 1].mean()
        y[self.opp] = 0
        y *= min(1.0, 0.061 / max(0.001, np.ptp(y)))
        # The outer sphere envelope overhangs the physical pad near the table.
        floor = self.r - np.minimum(0.015, 0.68 * self.r)
        floor[: self.n] = 0.001
        goals = np.column_stack((self.sign * (width / 2 + 0.006), y, np.full(self.n, z)))
        origin = (goals - first).mean(0)
        q, rot, origin = self.solve(q, rot, origin, goals, True, floor, 1.1, upright)
        pre = goals.copy()
        pre[:, 0] += self.sign * 0.013
        pre[:, 2] += 0.003
        press = goals.copy()
        press[:, 0] -= self.sign * np.clip(0.35 * width, 0.016, 0.025)
        press[:, 2] -= 0.003
        if level:
            # Keep both pads beside a shallow edge through closure. A low
            # initial landing alone cannot prevent an upward curling stroke.
            pre[:, 2] = z + 0.001
            press[:, 2] = z
        u = self.solve(q, rot, origin, pre, False, floor, 1.25 if level else 0.48, upright)[0]
        end_weight = 1.6 if level else (0.60 if upright else 0.34)
        v = self.solve(q, rot, origin, press, False, floor - 0.004, end_weight, upright)[0]
        arc = np.array([self.fk(h, rot)[0] + origin for h in (u, q, v)])
        # Penalize a low wrist and unstable approaches. A virtual squeeze
        # endpoint inside the object is intentional for elastic preload.
        err = arc[:, : self.n] - np.stack([pre, goals, press])
        err[:, :, 1] *= 0.32
        err[[0, 2], :, 2] *= 0.4
        error = np.linalg.norm(err, axis=2)
        score = (error.mean(1) + error[:, self.opp]) @ [0.7, 1.2, 0.65]
        score += max(0.0, height + 0.012 - origin[2])
        score += max(0.0, 0.004 - (arc[0, : self.n, 0] * self.sign - width / 2).min())
        if level:
            score += np.max(abs(arc[2, :self.n, 2] - z))
            score += abs(arc[2, self.opp, 2] - z)
        return score, u, v, rot, origin, arc[:, : self.n]

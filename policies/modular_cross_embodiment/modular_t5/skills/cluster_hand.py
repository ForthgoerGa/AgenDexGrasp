"""Fit two postures to the same palm pose using the public collision model."""

from time import process_time

import numpy as np
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    hand_collision_spheres,
    hand_kinematic_frame,
    kinematic_tree_from_embodiment,
)

from .cluster_fit import span_limits
from ._motion import Arm, _finger_paths, palmar_grasp_basis


def cluster_arm(spec, obs):
    (body,) = spec.embodiments
    (state,) = obs.robot_joints
    tree = kinematic_tree_from_embodiment(body)
    chain = arm_hand_chain_from_embodiment(body)
    names = body.joint_names
    indices = np.array([spec.joint_names.index(n) for n in names])
    bounds = np.asarray(spec.joint_limits_rad)[indices]
    positions = dict(zip(state.joint_names, state.positions_rad))
    current = np.clip([positions[n] for n in names], *bounds.T)
    active = tuple(names.index(n) for n in tree.active_joint_names)
    hand = tuple(names.index(n) - body.arm_dof for n in tree.hand_joint_names)
    speeds = np.array([v or np.inf for v in tree.joint_velocity_limits_rad_s])
    descendants = {body.palm_link}
    while True:
        extended = descendants.union(e.child for e in body.kinematic_joints if e.parent in descendants)
        if descendants == extended:
            break
        descendants = extended
    return Arm(
        chain,
        body.base_pose_world,
        indices,
        current,
        bounds,
        body.arm_dof,
        body.hand_dof,
        tree,
        body.kinematic_joints,
        frozenset(descendants),
        body.palm_link,
        body.fingertip_links,
        velocity_limits=speeds[np.argsort(active)],
        hand_order=hand,
        active_order=active,
        link_collision_spheres=body.link_collision_spheres,
        finger_paths=_finger_paths(body),
    )


class ContactModel:
    """Infer opposition and pad order in the public palm frame and differentiate pad motion."""

    def __init__(self, arm, deadline=float("inf")):
        if not arm.fingertip_links or not arm.hand_order or not arm.link_collision_spheres:
            raise ValueError("missing public hand geometry")
        self.arm = arm
        self.deadline = deadline
        self._frames = {}
        tree = arm.tree
        low, high = arm.limits[arm.arm_dof :].T
        extent = np.where(high >= -low, high, low)
        neutral = arm.opened()
        self.bent = np.clip(
            np.where(np.minimum(-low, high) > 0.75 * abs(extent), neutral, 0.52 * extent), low, high
        )
        frame = hand_kinematic_frame(
            tree, arm.palm_link, arm.fingertip_links,
            neutral[list(arm.hand_order)], self.bent[list(arm.hand_order)]
        )
        tips = np.array([frame["fingertip_open_palm_m"][k] for k in arm.fingertip_links])
        opposing = np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1))
        bank = np.delete(np.arange(len(tips)), opposing)
        if not bank.size:
            raise ValueError("no opposing pads")
        curved = frame["fingertip_closed_palm_m"]
        direction = np.median([curved[arm.fingertip_links[k]] - tips[k] for k in bank], axis=0)
        # Recover the long axis from the open digit rays. The URDF palm
        # origin may be on a connector, with any of its axes pointing distal.
        edges = {j.child: j for j in arm.kinematic_joints}
        frames = self.frames(neutral)
        rays = []
        for i in bank:
            link = root = arm.fingertip_links[i]
            while link != arm.palm_link:
                if edges[link].joint_type != "fixed":
                    root = link
                link = edges[link].parent
            rays.append(tips[i] - frames[root][:3, 3])
        z = np.median(rays, axis=0)
        z /= max(1.e-9, np.linalg.norm(z))
        if np.max(abs(z)) > 0.97:
            axis = np.argmax(abs(z))
            z = np.sign(z[axis]) * np.eye(3)[axis]
        direction -= z * (z @ direction)
        if np.linalg.norm(direction) < 1e-8:
            raise ValueError("no palm-plane curl direction")
        direction /= np.linalg.norm(direction)
        self.basis = np.stack((direction, np.cross(z, direction), z))
        tips = tips @ self.basis.T
        gaps = np.diff(np.sort(tips[bank, 1]))
        self.spacing = np.median(gaps) if gaps.size else np.linalg.norm(tips[opposing] - tips[bank[0]])
        order = np.r_[opposing, bank[np.argsort(tips[bank, 1])]]
        self.sign = np.ones(len(tips))
        self.sign[0] = -1.0
        self.paths = [arm.finger_paths[i] for i in order]
        descendants = arm.palm_descendants
        self.links, centers, radii = zip(*(s for s in arm.link_collision_spheres if s[0] in descendants))
        self.local = np.asarray(centers)
        self.radius = np.asarray(radii)
        self.owner = np.full(len(radii), -1, int)
        pads = []
        frames = self.frames(neutral)
        points = self.points(frames)
        for i, k in enumerate(order):
            link = arm.fingertip_links[k]
            pad = None
            while link != arm.palm_link:
                group = np.flatnonzero(np.array(self.links) == link)
                self.owner[group] = i
                if group.size and pad is None:
                    distance = np.linalg.norm(points[group] - frames[link][:3, 3], axis=1)
                    pad = group[np.argmax(distance + self.radius[group])]
                link = edges[link].parent
            if pad is None:
                raise ValueError("missing distal collision geometry")
            pads.append(pad)
        self.pads = np.array(pads)
        for j, link in enumerate(self.links):
            while link != arm.palm_link and self.owner[j] < 0:
                link = edges[link].parent
                if link in self.links:
                    self.owner[j] = self.owner[self.links.index(link)]
        self.tip_links = [arm.fingertip_links[k] for k in order]
        # INVARIANT: The distal sphere encloses the shaft as well as the rounded pad.
        tips = np.array([frames[k][:3, 3] for k in self.tip_links])
        offset = np.linalg.norm(tips - points[self.pads], axis=1)
        self.pad_size = np.clip(offset, 0.48 * self.radius[self.pads], self.radius[self.pads])
        # Some tip frames are the distal hinge. The collision center is
        # then downstream from the hinge, halfway along the last phalanx.
        # Fixed terminal frames already mark its end.
        movable = np.array([edges[k].joint_type != "fixed" for k in self.tip_links])
        self.end_offset = np.zeros_like(tips)
        self.pad_radius = np.minimum(0.48 * self.radius[self.pads], min(0.013, 0.42 * self.spacing))
        for i, name in enumerate(self.tip_links):
            if movable[i]:
                self.end_offset[i] = 2. * frames[name][:3, :3].T @ (points[self.pads[i]] - tips[i])
        self.pad_size = np.where(movable, self.pad_radius, self.pad_size)
        self.reach_extra = max(0., np.median(np.linalg.norm(self.end_points(frames)[1:], axis=1)) - 0.215) / 0.06
        terms = []
        for i, link in enumerate(self.links):
            while link != arm.palm_link:
                edge = edges[link]
                if edge.joint_type != "fixed":
                    idx = tree.hand_joint_names.index(edge.mimic_joint or edge.name)
                    terms.append((i, arm.hand_order[idx], edge))
                link = edge.parent
        if not terms:
            raise ValueError("no moving contact frames")
        self.row, self.col, self.edges = zip(*terms)
        self.row, self.col = np.array(self.row), np.array(self.col)
        axes = np.array([e.axis for e in self.edges], dtype=float)
        self.axes = axes / np.linalg.norm(axes, axis=1)[:, None]
        self.mult = np.array([e.mimic_multiplier if e.mimic_joint else 1.0 for e in self.edges])
        self.slide = np.array([e.joint_type == "prismatic" for e in self.edges])
        _, jac = self.evaluate(neutral, np.zeros(3), (0.0, 0.0, 0.0), ends=True)
        self.abduction = np.median(np.abs(jac[self.pads[1:], 1, :-6]) @ (high - low))
        skeleton, radii = hand_collision_spheres(
            tree, self.bent[list(arm.hand_order)], palm_link=arm.palm_link
        )
        if not len(skeleton):
            raise ValueError("empty hand collision geometry")
        self.spans = span_limits(self)
        self.height = np.max((skeleton @ self.rotation(0.36).T)[:, 2] * -1 + radii)

    def frames(self, hand):
        # Each model belongs to one episode. Reuse repeated preshapes
        # and the two endpoint frames while fitting the contact trajectories.
        key = np.asarray(hand, dtype=float).tobytes()
        if key in self._frames:
            return self._frames[key]
        a = self.arm
        q = np.r_[a.current[: a.arm_dof], hand]
        world = a.tree.link_transforms(q[list(a.active_order)])
        inv = np.linalg.inv(world[a.palm_link])
        if len(self._frames) >= 32:
            self._frames.clear()
        self._frames[key] = {k: inv @ v for k, v in world.items()}
        return self._frames[key]

    def points(self, frames):
        transforms = np.array([frames[k] for k in self.links])
        return np.einsum("nij,nj->ni", transforms[:, :3, :3], self.local) + transforms[:, :3, 3]

    def end_points(self, frames):
        tf = np.array([frames[k] for k in self.tip_links])
        return tf[:, :3, 3] + np.einsum("nij,nj->ni", tf[:, :3, :3], self.end_offset)

    def pad_centers(self, frames):
        # Fit a rounded end inside the conservative elongated link bound.
        end = self.end_points(frames)
        inward = self.points(frames)[self.pads] - end
        length = np.linalg.norm(inward, axis=1)
        return end + inward * (self.pad_radius / np.maximum(length, self.pad_radius))[:, None]

    def rotation(self, pitch, roll=0.0, yaw=0.0):
        c, s = np.cos(roll), np.sin(roll)
        tilt = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return turn @ tilt @ palmar_grasp_basis(0.0, np.rad2deg(pitch)) @ self.basis

    def evaluate(self, hand, palm, angles, ends=False):
        frames = self.frames(hand)
        xyz = self.points(frames)
        if ends:
            xyz[self.pads] = self.end_points(frames)
        origin = np.array([frames[e.child][:3, 3] for e in self.edges])
        axis = np.array([frames[e.child][:3, :3] @ u for e, u in zip(self.edges, self.axes)])
        dp = np.cross(axis, xyz[self.row] - origin)
        dp[self.slide] = axis[self.slide]
        rot = self.rotation(*angles)
        points = xyz @ rot.T
        jac = np.zeros((len(xyz), self.arm.hand_dof + 6, 3))
        np.add.at(jac, (self.row, self.col), (dp * self.mult[:, None]) @ rot.T)
        jac[:, -6:-3] = 0.06 * np.eye(3)
        _, roll, yaw = angles
        c, s = np.cos(yaw), np.sin(yaw)
        jac[:, -3] = np.cross([-s * np.cos(roll), c * np.cos(roll), np.sin(roll)], points)
        jac[:, -2] = np.cross([c, s, 0.0], points)
        jac[:, -1] = np.cross([0.0, 0.0, 1.0], points)
        return points + palm, jac.transpose(0, 2, 1)

    def lateral_fit(self, opened, closed, top, paired=False, lanes=False, distal=False):
        """Jointly solve for preshape, squeeze, palm translation and orientation."""
        n = self.arm.hand_dof
        lo, hi = self.arm.limits[self.arm.arm_dof :].T
        pad = self.pads
        seed = self.bent.copy()
        idx = list(self.paths[0])
        seed[idx] = np.maximum(seed[idx], 0.48 * hi[idx])
        if paired:
            seed *= 0.5
        palm = np.mean(closed - self.points(self.frames(seed))[pad] @ self.rotation(0.36).T, axis=0)
        palm[2] = max(palm[2], self.height)
        x = np.r_[seed * 0.8, seed, palm / 0.06, 0.36, 0.0, 0.0]
        lower = np.r_[lo, lo, -3.0 - self.reach_extra, -2.0, 0.6, -0.15, -0.48, -0.78]
        upper = np.r_[hi, hi, 3.0, 2.0, 3.5 + self.reach_extra, 0.85, 0.48, 0.78]
        x = np.clip(x, lower, upper)
        reference = x.copy()
        reference[-4:-2] = [0.14 / 0.06, 0.48] if paired else [0.075 / 0.06, 0.21]
        reg = np.r_[np.full(n * 2, 0.0025), 0.003, 0.003, 0.012, 0.016, 0.014, 0.012]
        columns = [np.r_[np.arange(n) + k * n, np.arange(2 * n, 2 * n + 6)] for k in range(2)]
        best = np.inf
        tip_floor = min(0.008, np.median(self.pad_size))
        for iteration in range(32):
            if iteration and process_time() >= self.deadline:
                break
            h = np.diag(reg**2)
            g = reg**2 * (x - reference)
            cost = np.sum((reg * (x - reference)) ** 2)
            for cols, goal in zip(columns, (opened, closed)):
                pts, jac = self.evaluate(x[cols[:-6]], x[-6:-3] * 0.06, x[-3:], ends=distal)
                w = np.tile([1.2, 1.0, 1.6], (len(pad), 1))
                if paired:
                    w *= [1.0, 2.0, 1.6]
                    w[goal[:, 2] > top + 0.025] *= 0.05
                else:
                    w[0] *= 1.7
                if distal:
                    w[1:] *= [1.5, 1.0, 1.5]
                residual = ((pts[pad] - goal) * w).ravel()
                deriv = (jac[pad] * w[:, :, None]).reshape(-1, n + 6)
                floor = pts[:, 2] - self.radius - 0.0015
                floor[self.owner < 0] -= top
                if distal:
                    floor[pad] = pts[pad, 2] - tip_floor
                hit = floor < 0.0
                digit = self.owner
                edge = self.sign[digit] * (pts[:, 0] - goal[digit, 0])
                edge += self.radius[pad[digit]] - self.radius + 0.002
                near = (digit >= 0) & (edge < 0.0) & (pts[:, 2] < top + self.radius)
                if paired:
                    near[:] = False
                residual = np.r_[residual, 4.0 * floor[hit], 0.45 * edge[near]]
                deriv = np.vstack(
                    (deriv, 4.0 * jac[hit, 2], 0.45 * self.sign[digit[near], None] * jac[near, 0])
                )
                if lanes and not distal:
                    # INVARIANT: The shaft-to-tip offset is constant in the link frame.
                    ends, tip_jac = self.evaluate(x[cols[:-6]], x[-6:-3] * 0.06, x[-3:], ends=True)
                    tilt = (ends - pts)[pad[1:]]
                    tilt[:, 2] += np.linalg.norm(tilt, axis=1)
                    scale = 0.95 if goal is closed else 0.55
                    residual = np.r_[residual, scale * tilt.ravel()]
                    dtilt = (tip_jac - jac)[pad[1:]].reshape(-1, n + 6)
                    deriv = np.vstack((deriv, scale * dtilt))
                h[np.ix_(cols, cols)] += deriv.T @ deriv
                g[cols] += deriv.T @ residual
                cost += residual @ residual
            t = 0.75
            mid, jac = self.evaluate((1 - t) * x[:n] + t * x[n : 2 * n], x[-6:-3] * 0.06, x[-3:], ends=distal)
            midgoal = (1 - t) * opened + t * closed
            if not paired:
                midgoal[:, 2] = self.radius[pad] + 0.0012
            weight = np.array([0.65, 0.65, 2.0])
            if paired:
                weight = np.tile(weight, (len(pad), 1))
                weight[midgoal[:, 2] > top + 0.025] *= 0.05
            residual = ((mid[pad] - midgoal) * weight).ravel()
            deriv = (jac[pad] * weight[..., None]).reshape(-1, n + 6)
            floor = mid[:, 2] - self.radius - 0.0016
            if distal:
                floor[pad] = mid[pad, 2] - tip_floor
            hit = floor < 0.0
            residual = np.r_[residual, 4.0 * floor[hit]]
            deriv = np.vstack((deriv, 4.0 * jac[hit, 2]))
            d = deriv[:, :n]
            deriv = np.column_stack(((1 - t) * d, t * d, deriv[:, n:]))
            h += deriv.T @ deriv
            g += deriv.T @ residual
            cost += residual @ residual
            if cost < best:
                best, solution = cost, x.copy()
            h += np.eye(len(x)) * 0.007**2
            free = np.ones(len(x), bool)
            step = np.zeros_like(x)
            for _ in range(4):
                step[free] = np.linalg.solve(
                    h[np.ix_(free, free)], -g[free] - h[free][:, ~free] @ step[~free]
                )
                limit = free & ((x + step < lower) | (x + step > upper))
                if not limit.any():
                    break
                step[limit] = (np.clip(x + step, lower, upper) - x)[limit]
                free[limit] = False
            x = np.clip(x + step / max(1.0, abs(step).max() / 0.22), lower, upper)
            if abs(step).max() < 0.0003:
                break
        if not np.isfinite(best):
            raise ValueError("no finite lateral fit")
        a, b, pose = np.split(solution, [n, 2 * n])
        rot = self.rotation(*pose[-3:])
        palm = pose[:3] * 0.06
        if distal:
            return palm, rot, a, b
        if paired:
            clearance = min(self.pad_clearance(a + t * (b - a), rot) for t in np.linspace(0.0, 1.0, 9))
            palm[2] = (0.002 if lanes else 0.0025) - clearance
            return palm, rot, a, b
        for t in np.linspace(0.0, 1.0, 13):
            p = self.points(self.frames(a + t * (b - a)))
            r = self.radius
            palm[2] = max(palm[2], 0.00105 + np.max(r - p @ rot[2]))
        return palm, rot, a, b

    def pad_floor(self, centers_z, ends_z):
        radius = self.radius[self.pads]
        bottom = centers_z - radius
        cap = ends_z - 0.65 * self.pad_size
        upright = centers_z - ends_z >= 0.8 * self.pad_size
        return np.where(upright, np.maximum(bottom, np.minimum(cap, bottom + 0.3 * radius)), bottom)

    def pad_clearance(self, q, rot):
        """Floor distance in palm coordinates using distal end frames."""
        frames = self.frames(q)
        p = self.points(frames)
        gap = p @ rot[2] - self.radius
        ends = self.end_points(frames)
        gap[self.pads] = self.pad_floor(p[self.pads] @ rot[2], ends @ rot[2])
        return gap.min()

    def enclosure(self, goals, top, alternate=False, high_stop=False, surround=False):
        """Solve two contact configurations jointly with a translating wrist."""
        n = self.arm.hand_dof
        low, high = self.arm.limits[self.arm.arm_dof :].T
        seed = self.bent.copy()
        opp = list(self.paths[0])
        seed[opp] = 0.6 * seed[opp] + 0.4 * self.arm.current[self.arm.arm_dof :][opp]
        pitch = 0.39
        tips = self.evaluate(seed, np.zeros(3), (pitch, 0.0, 0.0), True)[0][self.pads]
        palm = np.mean(goals[1] - tips, axis=0)
        palm[2] = max(0.125, palm[2])
        x = np.r_[seed * 0.83, palm / 0.06, seed, palm / 0.06, pitch, 0.0, 0.0]
        lo = np.r_[low, -3.0 - self.reach_extra, -1.0, 1.2]
        hi = np.r_[high, 1.0, 1.0, 3.4 + self.reach_extra]
        lower = np.r_[lo, lo, 0.05, -0.43, -0.52]
        upper = np.r_[hi, hi, 0.91, 0.43, 0.52]
        reg = np.r_[np.full(n, 0.003), 0.004, 0.008, 0.004]
        reg = np.r_[reg, reg, 0.014, 0.019, 0.018]
        ref = x.copy()
        if alternate:
            ref[-1] = x[-1] = 0.48
            reg[-1] = 0.14
        elif high_stop:
            ref[-3] = x[-3] = 0.495
            reg[-3] = 0.15
        x = np.clip(x, lower, upper)
        shared = np.arange(len(x) - 3, len(x))
        idx = [np.r_[np.arange(n + 3) + i * (n + 3), shared] for i in (0, 1)]
        best = np.inf
        for iteration in range(28):
            if iteration and process_time() >= self.deadline:
                break
            g = reg**2 * (x - ref)
            h = np.diag(reg**2)
            cost = g @ (x - ref)
            for k, cols in enumerate(idx):
                q = x[cols[:-6]]
                palm = x[cols[-6:-3]] * 0.06
                pts, jac = self.evaluate(q, palm, x[-3:], True)
                w = np.tile([1.6, 0.6, 2.4], (len(self.pads), 1))
                w[0] *= [1.45, 1.65, 1.2]
                if surround:
                    w[1:, 1] = 1.8
                if alternate:
                    w[1:, 1] = 1.5
                w *= 0.8 if k == 0 else 1.2
                residual = ((pts[self.pads] - goals[k]) * w).ravel()
                mat = (jac[self.pads] * w[:, :, None]).reshape(-1, n + 6)
                floor = pts[:, 2] - np.minimum(self.radius, 0.010) - 0.001
                floor[self.owner < 0] = (pts[:, 2] - self.radius)[self.owner < 0] - top - 0.003
                floor[self.pads] = pts[self.pads, 2] - 0.003
                under = floor < 0
                residual = np.r_[residual, 3.0 * floor[under]]
                mat = np.vstack([mat, 3.0 * jac[under, 2]])
                g[cols] += mat.T @ residual
                h[np.ix_(cols, cols)] += mat.T @ mat
                cost += residual @ residual
            diff = x[idx[1][:-3]] - x[idx[0][:-3]]
            weight = np.r_[np.full(n, 0.004), 0.018, 0.019, 0.018] ** 2
            for a, b in (idx, idx[::-1]):
                h[a[:-3], a[:-3]] += weight
                h[a[:-3], b[:-3]] -= weight
                g[a[:-3]] += weight * (x[a[:-3]] - x[b[:-3]])
            cost += weight @ diff**2
            if cost < best:
                solution, best = x.copy(), cost
            h += np.eye(len(x)) * 0.006**2
            free = np.ones(len(x), bool)
            step = np.zeros(len(x))
            for _ in range(5):
                step[free] = np.linalg.solve(
                    h[np.ix_(free, free)], -g[free] - h[free][:, ~free] @ step[~free]
                )
                hit = free & ((x + step < lower) | (x + step > upper))
                if not hit.any():
                    break
                step[hit] = (np.clip(x + step, lower, upper) - x)[hit]
                free[hit] = False
            x = np.clip(x + step / max(1.0, np.max(abs(step)) / 0.24), lower, upper)
            if np.max(abs(step)) < 0.0003:
                break
        if not np.isfinite(best):
            raise ValueError("no finite enclosure fit")
        rot = self.rotation(*solution[-3:])
        poses = [(solution[c[-6:-3]] * 0.06, rot, solution[c[:-6]]) for c in idx]
        heights = []
        for t in np.linspace(0.0, 1.0, 11):
            p = (1.0 - t) * poses[0][0] + t * poses[1][0]
            q = (1.0 - t) * poses[0][2] + t * poses[1][2]
            pts = self.evaluate(q, p, solution[-3:], True)[0]
            heights.append(pts[self.pads, 2].min())
        for p, _, q in poses:
            p[2] += max(0.0, 0.0048 - min(heights))
        return poses

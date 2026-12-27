"""Fit the T5 XHand enclosure to two segmented surfaces and hold both ends during transfer."""

from dataclasses import dataclass

import numpy as np
from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, euler_xyz_to_matrix, forward_kinematics,
    inverse_kinematics, kinematic_tree_from_embodiment, smoothstep_quintic,
)

from ._motion import Arm, cubic_spline_eval, palmar_grasp_basis
from .cloud_policy import CloudFrame


_UP = np.array([0., 0., 1.])
_CARRY_TICKS = 355


def _bounds(points: np.ndarray, min_cut: int = 0) -> np.ndarray:
    cut = max(min_cut, int(len(points) * .002))
    return np.partition(points, (cut, len(points) - cut - 1), axis=0)[[cut, -cut - 1]]


@dataclass(frozen=True)
class _Pair:
    surfaces: tuple[np.ndarray, ...]
    center_m: np.ndarray
    axis: np.ndarray
    obstacle_m: np.ndarray | None

    @classmethod
    def observe(cls, frame: CloudFrame) -> "_Pair":
        surfaces = tuple(sorted((np.asarray(p, float) for p in frame.targets_m),
                                key=lambda p: tuple(_bounds(p).mean(0)[[2, 0, 1]])))
        a, b = (_bounds(p).mean(0) for p in surfaces)
        center = (a + b) / 2.
        axis = (b - a) * [1., 1., 0.]
        if np.linalg.norm(axis) < .001:
            raise ValueError("coincident target footprints")
        env = frame.environment_m
        # INVARIANT: Repeated views of one small patch contribute only one vote for a support level.
        # INVARIANT: The common support may intersect the visual shell but lies below both mid-heights.
        floor_limit = min(a[2], b[2])
        below = env[env[:, 2] <= floor_limit]
        cells = np.round(below * [40., 40., 1000.])
        levels, counts = np.unique(np.unique(cells, axis=0)[:, 2], return_counts=True)
        if not levels.size:
            raise ValueError("missing support plane")
        supported = levels[counts >= .4 * counts.max()] * .001
        bottoms = np.array([_bounds(p)[0, 2] for p in surfaces])
        center[2] = supported[np.argmin(np.max(abs(supported[:, None] - bottoms), axis=1))]
        raised = env[(env[:, 2] > center[2] + .004) & (np.abs(env[:, :2] - center[:2]) < .30).all(1)]
        obstacle = _bounds(raised, int(len(raised) >= 32)) if len(raised) else None
        return cls(surfaces, center, axis / np.linalg.norm(axis), obstacle)

    def goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
        local = sorted(((p - self.center_m) @ basis for p in self.surfaces),
                       key=lambda p: _bounds(p)[0, 0])
        lo, hi = np.stack([_bounds(p) for p in local], axis=1)
        gap_m = max(0., lo[1, 0] - hi[0, 0])
        seam_m = .5 * (hi[0, 0] + lo[1, 0])
        mid_y = .5 * (hi[:, 1] + lo[:, 1])
        half_width = .5 * (hi[:, 1].max() - lo[:, 1].min())
        # INVARIANT: Low parts can still intercept adjacent pads during vertical descent.
        front = local[1][local[1][:, 2] <= min(.018, .8 * hi[1, 2])]
        front_width = np.ptp(_bounds(front)[:, 1]) if len(front) >= 12 else hi[1, 1] - lo[1, 1]
        low_pair = hi[:, 2].max() < .023
        centered = 2 * half_width < 1.35 * spacing_m or (low_pair and front_width < 1.45 * spacing_m)
        rim = np.clip(.28 * hi[:, 2], .005, .018)
        shallow = hi[:, 2].min() < .8 * spacing_m
        broad = 2 * half_width > 3. * spacing_m or hi[1, 0] - lo[0, 0] > 5.5 * spacing_m
        if shallow:
            rim = np.minimum(rim, np.clip(.32 * hi[:, 2], .003, .008))
        # INVARIANT: Unequal opposing contact heights generate a couple about the shorter object's rim.
        imbalance = np.clip((hi[:, 2].max() / max(.004, hi[:, 2].min()) - 1.5) / .5, 0., 1.)
        rim -= imbalance * np.maximum(0., rim - rim.min() - .002)
        lanes = (np.arange(4) - (2. if centered else 1.5)) * spacing_m + mid_y[1]
        if (broad or low_pair) and not centered:
            width = min(spacing_m, .6 * (hi[1, 1] - lo[1, 1]))
            lanes[1:3] = mid_y[1] + np.array([-.5, .5]) * width
        goals = np.empty((2, 5, 3))
        deep = broad and hi[1, 1] - lo[1, 1] >= 3. * spacing_m
        for i, inset in enumerate((-.018 if deep else -.014 if broad else -.017, .5 * gap_m + .007)):
            rear = lo[0, 0]
            if broad or shallow:
                section = local[0]
                band = section[(abs(section[:, 1] - mid_y[0]) < .009) &
                               (section[:, 2] < rim[0] + .011 if i else True)]
                if len(band) >= 8:
                    rear = min(rear + .012, _bounds(band)[0, 0])
            goals[i, 0] = (rear + inset, mid_y[0], rim[0])
            for j, y in enumerate(lanes, 1):
                if centered and j != 3:
                    x = .5 * (hi[1, 0] + lo[1, 0]) + (.012 if not i else -.005)
                    goals[i, j] = (x, y, .008)
                elif j in (1, 4):
                    side = np.sign(j - 2.5)
                    goals[i, j] = (seam_m + (.022 if not i else .006),
                                   side * (half_width + (.017 if not i else .005)), .009)
                    if broad and (hi[1, 1] - lo[1, 1] >= 3. * spacing_m or abs(mid_y[0] - mid_y[1]) > .5 * spacing_m):
                        y = mid_y[1] + side * 1.5 * spacing_m
                        band = local[1][abs(local[1][:, 1] - y) < .009]
                        if len(band) >= 8:
                            edge = _bounds(band)[1, 0]
                            goals[i, j] = (edge - inset, y, rim[1])
                else:
                    section = local[1]
                    band = section[(abs(section[:, 1] - y) < .009) &
                                   (section[:, 2] < rim[1] + .011 if i else True)]
                    edge = hi[1, 0]
                    if (i or broad or shallow) and len(band) >= 8:
                        edge = max(edge - .012, _bounds(band)[1, 0])
                    goals[i, j] = (edge - inset, y, rim[1])
        if low_pair:
            # INVARIANT: Every descending lane must pass the outer rim before curling beneath its midpoint.
            for j in (1, 2, 4):
                y = goals[0, j, 1]
                strip = local[1][abs(local[1][:, 1] - y) < .008]
                if len(strip) < 8:
                    continue
                edge = _bounds(strip)[1, 0]
                goals[0, j, 0] = max(goals[0, j, 0], edge + .014)
                if centered or j in (1, 4):
                    goals[1, j, 0] = max(goals[1, j, 0], edge - .5 * gap_m - .009)
                    goals[1, j, 2] = rim[1]
        if shallow:
            # INVARIANT: The short face offers little vertical travel before the pad loses its purchase.
            extra_m = np.clip(.25 * (.8 * spacing_m - hi[:, 2].min()), 0., .003)
            goals[1, 0, 0] += extra_m
            goals[1, 3 if centered else slice(2, 4), 0] -= extra_m
        if deep:
            # INVARIANT: A broad face bears on all four fingers, so the lower rim must enter below its midpoint.
            goals[1, 1:, 2] = np.minimum(goals[1, 1:, 2], np.clip(.21 * hi[1, 2], .006, .011))
            goals[1, 0, 2] = min(goals[1, 0, 2], np.clip(.21 * hi[0, 2], .006, .011))
            goals[1, 0, 0] += .002
            goals[1, 1:, 0] -= .002
        return goals

    def retry_goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
        """Rebuild opposition from the lower faces exposed after a failed lift."""
        goals = self.goals(basis, spacing_m)
        local = sorted(((p - self.center_m) @ basis for p in self.surfaces),
                       key=lambda p: tuple(_bounds(p).mean(0)))
        height_m = min(_bounds(p)[1, 2] for p in local)
        rim_m = np.clip(.21 * height_m, .0055, .009)
        low = [p[p[:, 2] < rim_m + .009] for p in local]
        if min(map(len, low)) < 8:
            return goals
        # INVARIANT: Upper overhangs limit descent, while the lower section determines the pinch stroke.
        bounds = np.stack([_bounds(p) for p in low])
        gap_m = max(0., bounds[1, 0, 0] - bounds[0, 1, 0])
        depth_m = .5 * gap_m + .010
        for digit in (0, 2, 3):
            side = int(digit != 0)
            y_m = goals[1, digit, 1]
            section = low[side]
            strip = section[abs(section[:, 1] - y_m) < .5 * spacing_m]
            if len(strip) < 4:
                continue
            sign = 1. if digit == 0 else -1.
            edge_m = _bounds(strip)[side, 0]
            inset_m = sign * (goals[1, digit, 0] - edge_m)
            goals[1, digit, 0] += sign * np.clip(depth_m - inset_m, 0., .009)
            goals[1, digit, 2] = rim_m
        return goals

    def transverse_goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
        """Place two separate finger lanes against a shared thumb at the seam."""
        local = sorted(((p - self.center_m) @ basis for p in self.surfaces),
                       key=lambda p: _bounds(p)[:, 1].mean())
        lo, hi = np.stack([_bounds(p) for p in local], axis=1)
        seam = .5 * (hi[0, 1] + lo[1, 1])
        if lo[1, 1] - hi[0, 1] > spacing_m or hi[1, 1] - lo[0, 1] > 6. * spacing_m:
            raise ValueError("pair exceeds shared thumb span")
        goals = np.empty((2, 5, 3))
        height = np.clip(.26 * hi[:, 2], .005, .014)
        lanes = seam + np.arange(-1.5, 2., 1.) * spacing_m
        for i, inset in enumerate((-.014, .007)):
            goals[i, 0] = (lo[:, 0].min() + inset, seam, height.min())
            for j, lane in enumerate(lanes):
                side = int(j >= 2)
                y = np.clip(lane, lo[side, 1] + .004, hi[side, 1] - .004)
                strip = local[side][abs(local[side][:, 1] - y) < .009]
                edge = _bounds(strip)[1, 0] if len(strip) >= 8 else hi[side, 0]
                goals[i, j + 1] = (edge - inset, y, height[side])
        return goals

    def fit_error_m(self, start: np.ndarray, end: np.ndarray, goals: np.ndarray, basis: np.ndarray) -> float:
        """Balance clearance of the descending pads against errors at the two contact faces."""
        local = [(p - self.center_m) @ basis for p in self.surfaces]
        lo, hi = np.stack([_bounds(p) for p in local], axis=1)
        height = hi[:, 2].min()
        span = hi.max(0) - lo.min(0)
        if height >= .016 and span[0] <= .110 and span[1] <= .060:
            return 0.
        pads = (start - self.center_m) @ basis
        hits = (end - self.center_m) @ basis
        bank = np.flatnonzero(goals[0, 1:, 0] >= hi[:, 0].max() + .005) + 1
        if not len(bank):
            bank = np.array([3])
        pinch = np.r_[0, bank]
        deficit = np.linalg.norm((hits - goals[1])[pinch], axis=1)
        # INVARIANT: Descending pads must clear all higher points along their vertical path.
        clearance = []
        for pad in pads:
            gap = .009
            for points in local:
                high = points[points[:, 2] >= pad[2] - .005]
                if len(high):
                    gap = min(gap, np.linalg.norm(high[:, :2] - pad[:2], axis=1).min())
            clearance.append(.009 - gap)
        return float(max(clearance) + np.mean(clearance) + max(deficit[0], deficit[1:].min()))


class _Pads:
    """Model distal endpoints and their derivatives in the calibrated palm frame."""

    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(j) for j in self.tree.active_joint_names]
        self.limits = np.array(body.joint_limits_rad)
        low, high = self.limits[7:].T
        self.seed = np.clip(np.where(np.minimum(-low, high) > .75 * np.maximum(-low, high),
                                     0., .52 * np.where(-low > high, low, high)), low, high)
        edges = {e.child: e for e in body.kinematic_joints}
        neutral = self.frames(np.clip(np.zeros(12), low, high))
        bent = self.frames(self.seed)
        tips = body.fingertip_links
        if len(set(tips)) != 5 or any(tip not in edges for tip in tips):
            raise ValueError("expected five distinct calibrated fingertips")
        paths = []
        offsets = []
        pads = []
        for tip in tips:
            links = []
            link = tip
            while link != body.palm_link:
                if link not in edges:
                    raise ValueError("fingertip outside calibrated hand")
                edge = edges[link]
                if edge.joint_type != "fixed":
                    links.append(edge)
                link = edge.parent
            if not links:
                raise ValueError("missing movable fingertip path")
            paths.append(links)
            pads.append([(c, r) for k, c, r in body.link_collision_spheres if k == tip])
            offset = np.zeros(3)
            if edges[tip].joint_type != "fixed" and pads[-1]:
                center, _ = max(pads[-1], key=lambda sphere: np.linalg.norm(sphere[0]) + sphere[1])
                offset = 2. * np.asarray(center)
            offsets.append(offset)
        xyz = np.array([neutral[t][:3, 3] for t in tips])
        thumb = int(np.argmax(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)))
        bank = np.delete(np.arange(5), thumb)
        z = np.median([xyz[i] - neutral[paths[i][-1].child][:3, 3] for i in bank], axis=0)
        if np.linalg.norm(z) < 1e-6:
            raise ValueError("missing calibrated finger length")
        z /= np.linalg.norm(z)
        if abs(z).max() > .97:
            k = np.argmax(abs(z))
            z = np.sign(z[k]) * np.eye(3)[k]
        x = np.median([bent[tips[i]][:3, 3] - xyz[i] for i in bank], axis=0)
        x -= z * (x @ z)
        if np.linalg.norm(x) < 1e-6:
            raise ValueError("missing calibrated finger curl")
        x /= np.linalg.norm(x)
        self.basis = np.stack((x, np.cross(z, x), z))
        y = xyz @ self.basis[1]
        order = np.r_[thumb, bank[np.argsort(y[bank])]]
        self.spacing_m = float(np.median(np.diff(y[order[1:]])))
        self.tips = [tips[i] for i in order]
        self.offset = np.asarray(offsets)[order]
        self.spheres = [pads[i] for i in order]
        rows, cols, joints = zip(*[(j, body.joint_names.index(e.mimic_joint or e.name) - 7, e)
                                   for j, i in enumerate(order) for e in paths[i]])
        self.rows, self.cols = np.asarray(rows), np.asarray(cols)
        self.links = [e.child for e in joints]
        axes = np.asarray([e.axis for e in joints], float)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        self.axes = axes * np.array([e.mimic_multiplier if e.mimic_joint else 1. for e in joints])[:, None]

    def frames(self, hand: np.ndarray) -> dict[str, np.ndarray]:
        world = self.tree.link_transforms(np.r_[np.zeros(7), hand][self.order])
        inv = np.linalg.inv(world[self.body.palm_link])
        return {k: inv @ v for k, v in world.items()}

    def evaluate(self, hand: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frames = self.frames(hand)
        tips = np.array([frames[k] for k in self.tips])
        points = tips[:, :3, 3] + np.einsum("nij,nj->ni", tips[:, :3, :3], self.offset)
        edges = np.array([frames[k] for k in self.links])
        axes = np.einsum("nij,nj->ni", edges[:, :3, :3], self.axes)
        jac = np.zeros((5, 12, 3))
        deriv = np.cross(axes, points[self.rows] - edges[:, :3, 3])
        np.add.at(jac, (self.rows, self.cols), deriv @ rot.T)
        return points @ rot.T, jac.transpose(0, 2, 1)

    def rotation(self, angles: np.ndarray) -> np.ndarray:
        pitch, roll, yaw = angles
        return euler_xyz_to_matrix(roll, 0., yaw) @ palmar_grasp_basis(0., np.rad2deg(pitch)) @ self.basis

    def lowest_pad_m(self, hand: np.ndarray, rot: np.ndarray) -> float:
        frames = self.frames(hand)
        floor = np.inf
        for link, end, spheres in zip(self.tips, self.offset, self.spheres, strict=True):
            tf = frames[link]
            up = rot[2] @ tf[:3, :3]
            origin = rot[2] @ tf[:3, 3]
            floor = min(floor, origin + up @ end)
            for center, radius in spheres:
                # INVARIANT: An elongated shaft bound contains the rounded pad at its distal end.
                if radius > .65 * self.spacing_m:
                    radius = min(.48 * radius, .42 * self.spacing_m, .013)
                    delta = np.asarray(center) - end
                    center = end + delta * min(1., radius / max(1e-9, np.linalg.norm(delta)))
                floor = min(floor, origin + up @ center - radius)
        return float(floor)

    def fit(self, goals: np.ndarray, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit the two postures jointly, sharing orientation and penalizing wrist travel."""
        seed = self.seed.copy()
        thumb = self.cols[self.rows == 0]
        seed[thumb] = .6 * seed[thumb] + .4 * initial[thumb]
        angles = np.array([.39, 0., 0.])
        palm = np.mean(goals[1] - self.evaluate(seed, self.rotation(angles))[0], axis=0)
        palm[2] = max(.125, palm[2])
        ref = np.r_[.83 * seed, palm / .06, seed, palm / .06, angles]
        low, high = self.limits[7:].T
        lo = np.r_[np.tile(np.r_[low, -3., -1., 1.2], 2), .05, -.43, -.52]
        hi = np.r_[np.tile(np.r_[high, 1., 1., 3.4], 2), .91, .43, .52]
        reg = np.r_[np.tile(np.r_[np.full(12, .003), .004, .008, .004], 2), .014, .019, .018]
        travel = np.diag(np.r_[np.full(12, .004), .018, .019, .018])
        penalty = np.column_stack((travel, -travel, np.zeros((15, 3))))
        x = np.clip(ref, lo, hi)
        best = np.inf
        solution = x
        for _ in range(28):
            rot = self.rotation(x[-3:])
            _, roll, yaw = x[-3:]
            c, s = np.cos(yaw), np.sin(yaw)
            axes = np.array([[-s * np.cos(roll), c * np.cos(roll), np.sin(roll)], [c, s, 0.], _UP])
            jac = np.zeros((2, 5, 3, 33))
            residual = np.empty((2, 5, 3))
            for i, k in enumerate((0, 15)):
                points, j = self.evaluate(x[k:k + 12], rot)
                residual[i] = points + .06 * x[k + 12:k + 15] - goals[i]
                jac[i, :, :, k:k + 12] = j
                jac[i, :, :, k + 12:k + 15] = .06 * np.eye(3)
                jac[i, :, :, -3:] = np.cross(axes, points[:, None, :]).transpose(0, 2, 1)
            weights = np.tile([1.6, .6, 2.4], (2, 5, 1))
            weights[:, 0] *= [1.45, 1.65, 1.2]
            weights[0] *= .8
            weights[1] *= 1.2
            err = np.r_[(weights * residual).ravel(), penalty @ x, reg * (x - ref)]
            mat = np.vstack(((jac * weights[..., None]).reshape(-1, 33), penalty, np.diag(reg)))
            if err @ err < best:
                best, solution = err @ err, x
            h = mat.T @ mat + .006**2 * np.eye(33)
            g = mat.T @ err
            free = np.ones(33, bool)
            step = np.zeros(33)
            for _ in range(5):
                step[free] = np.linalg.solve(h[np.ix_(free, free)], -g[free]
                                             - h[np.ix_(free, ~free)] @ step[~free])
                hit = free & ((x + step < lo) | (x + step > hi))
                if not hit.any():
                    break
                step[hit] = (np.clip(x + step, lo, hi) - x)[hit]
                free[hit] = False
            x = np.clip(x + step / max(1., abs(step).max() / .24), lo, hi)
            if abs(step).max() < .0003:
                break
        poses = solution[:30].reshape(2, 15)
        return poses[:, :12], .06 * poses[:, 12:], self.rotation(solution[-3:])


@dataclass(frozen=True)
class _Motion:
    rows: np.ndarray
    lift_tick: int
    pressure: np.ndarray
    basis: np.ndarray
    brace: np.ndarray
    fit_error_m: float


class Candidate:
    """One XArm7 and XHand, one pair, one four-second attempt."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or (bodies[0].arm_dof, bodies[0].hand_dof, len(bodies[0].fingertip_links)) != (7, 12, 5):
            raise ValueError("T5 XHand requires one calibrated arm with five tips")
        self.body = bodies[0]
        self.pads = _Pads(self.body)
        self.chain = arm_hand_chain_from_embodiment(self.body)
        self.base = self.body.base_pose_world
        self.limits = self.pads.limits
        speeds = {j.name: j.velocity_limit_rad_s for j in self.body.kinematic_joints}
        self.step = np.array([min(cap, speeds.get(j) or cap) for j, cap in
                              zip(self.body.joint_names, [3.14] * 7 + [5.] * 12, strict=True)]) / 120.
        self.motion: _Motion | None = None
        self.extra = np.zeros(12)
        self.levels: np.ndarray | None = None
        self.axes = np.eye(3)
        self.anchor_m = np.zeros(2)
        self.drift_m = np.zeros(2)
        self.takeup = np.zeros(12)
        self.contact_m: np.ndarray | None = None
        self.probe_m: tuple[float, float] | None = None
        self.reseat: np.ndarray | None = None
        self.squeeze = np.zeros(12)
        self.retry = 0
        self.approach_error_m: np.ndarray | None = None
        self.approach_rad = np.zeros(12)
        self.scene: _Pair | None = None

    def begin_retry(self, index: int) -> None:
        """Select a new opposing face on a fresh, safely retreated controller."""
        if type(index) is not int or index < 1 or self.motion is not None or self.retry:
            raise ValueError("retry requires a fresh controller and positive index")
        self.retry = index

    def _guard_descent(self, frame: CloudFrame, motion: _Motion, row: np.ndarray) -> None:
        """Open the threatened lane while the wrist drifts across the descending pair."""
        if self.scene is None:
            return
        previous = motion.rows[frame.tick - 1]
        target = np.zeros(12)
        remaining = motion.lift_tick - frame.tick
        if remaining >= 55:
            arm = np.stack((previous[:7], frame.q_rad[:7]))
            pos, rot = forward_kinematics(self.chain, arm, self.base)
            basis = motion.basis
            local, jac = self.pads.evaluate(previous[7:], np.eye(3))
            nominal = (pos[0] + local @ rot[0].T) @ basis
            actual = (pos[1] + local @ rot[1].T) @ basis
            error_m = actual[:, 0] - nominal[:, 0]
            prior = self.approach_error_m
            self.approach_error_m = error_m
            # INVARIANT: The wrist crosses the rim during the finger tracking delay.
            lead_m = np.zeros(5) if prior is None else np.clip(4. * (error_m - prior), -.006, .006)
            predicted_m = error_m + lead_m
            if np.max(abs(predicted_m)) > .8 * self.pads.spacing_m:
                surfaces = sorted((p @ basis for p in frame.targets_m), key=lambda p: tuple(_bounds(p).mean(0)))
                for digit in (0, 2, 3):
                    side = int(digit != 0)
                    sign = 1. if side else -1.
                    drift_m = -sign * predicted_m[digit]
                    if drift_m < .8 * self.pads.spacing_m:
                        continue
                    points = surfaces[side]
                    lane = points[abs(points[:, 1] - actual[digit, 1]) < .009]
                    if len(lane) < 4:
                        continue
                    bounds = _bounds(lane)
                    if actual[digit, 2] > bounds[1, 2] + .025:
                        continue
                    gap_m = sign * (nominal[digit, 0] - bounds[side, 0])
                    if gap_m < .008 or gap_m > drift_m:
                        continue
                    outward_m = np.clip(.008 + drift_m - gap_m, 0., .012)
                    mat = basis.T @ rot[1] @ jac[digit]
                    # INVARIANT: Penalizing vertical displacement keeps the pad low enough to join the pinch.
                    target += mat.T @ np.linalg.solve(mat @ mat.T + .00025 * np.eye(3),
                                                      [sign * outward_m, 0., 0.])
        if not (np.any(target) or np.any(self.approach_rad)):
            return
        rate = np.minimum(.018, self.step[7:])
        correction = self.approach_rad + np.clip(target - self.approach_rad, -rate, rate)
        # INVARIANT: Each planned joint step consumes part of the travel available to unwind a correction.
        path = motion.rows[frame.tick:motion.lift_tick - 30, 7:]
        room = np.sum(np.clip(self.step[7:] - abs(np.diff(path, axis=0)), 0., rate), axis=0)
        correction = np.clip(correction, -room, room)
        low, high = self.limits[7:].T
        prior_hand = previous[7:] + self.approach_rad
        step = self.step[7:]
        hand = np.clip(row[7:] + np.clip(correction, -.14, .14), low, high)
        trial = np.r_[row[:7], np.clip(hand, prior_hand - step, prior_hand + step)]
        palm, rotation = forward_kinematics(self.chain, row[:7], self.base)
        height_m = palm[2] + self.pads.lowest_pad_m(trial[7:], rotation)
        if height_m < self.scene.center_m[2] + .001 or not self._clear(trial[None], self.scene):
            trial[7:] = np.clip(row[7:], prior_hand - step, prior_hand + step)
        self.approach_rad = trial[7:] - row[7:]
        row[7:] = trial[7:]

    def _probe(self, frame: CloudFrame, motion: _Motion, height_m: float, rotation: np.ndarray) -> None:
        """Check the bottom of the pair once, as the wrist takes its weight."""
        rise_m = height_m - self.probe_m[0] if self.probe_m is not None else 0.
        if self.probe_m is not None and rise_m < .003:
            return
        # INVARIANT: Both outer rims can rise while the inner edges remain supported by the table.
        bottom_m = float(np.mean([np.quantile(p[:, 2], .03) for p in frame.targets_m]))
        if self.probe_m is None:
            self.probe_m = height_m, bottom_m
            return
        _, initial_m = self.probe_m
        self.probe_m = None
        start = frame.tick - 1
        command = np.clip(motion.rows[start, 7:] + self.extra, *self.limits[7:].T)
        error = command - frame.q_rad[7:]
        if bottom_m - initial_m >= .4 * rise_m or not .003 < max(abs(error)) < .26:
            return
        # INVARIANT: The normal load on the thumb opposes the sum of the two central finger loads.
        _, jac = self.pads.evaluate(frame.q_rad[7:], rotation)
        normals = motion.basis[:, 0] @ jac
        closing = normals[0] - normals[2:4].mean(0)
        deflection_m = closing @ error
        depth_m = np.clip(.012 - .30 * deflection_m, .004, .010)
        self.squeeze = depth_m * (motion.brace[0] + motion.brace[1]) + .55 * closing

        # INVARIANT: Retracing the first part of the lift keeps the wrist above the contact plane.
        back = max(motion.lift_tick, start - 6)
        u = np.arange(1, 17) / 16.
        settle = start + 16. * u * (1. - u)**2 + (back - start) * u**2 * (3. - 2. * u)
        finish = _CARRY_TICKS - 1
        dt = np.arange(1, finish - start - len(settle) + 1)
        if len(dt) < 16:
            return
        # INVARIANT: Zero speed on both sides of the turn avoids a velocity step under load.
        phase = dt**2 / (dt + 8.)
        resume = back + (finish - back) * phase / phase[-1]
        ticks = np.r_[np.arange(frame.tick), settle, resume]
        arm = motion.rows[:, :7]
        trial = np.stack([np.interp(ticks, np.arange(len(arm)), q) for q in arm.T], axis=1)
        if np.all(abs(np.diff(trial[start:], axis=0)) <= self.step[:7]):
            self.reseat = trial

    def _take_up_gap(self, frame: CloudFrame, motion: _Motion) -> None:
        """Update each opposing digit from its low, live surface section during gathering."""
        if self.contact_m is None:
            closed = motion.rows[motion.lift_tick]
            pos, rot = forward_kinematics(self.chain, closed[:7], self.base)
            self.contact_m = (pos + self.pads.evaluate(closed[7:], rot)[0]) @ motion.basis
        points = sorted((cloud @ motion.basis for cloud in frame.targets_m),
                        key=lambda p: tuple(_bounds(p).mean(0)))
        for digit in (0, 2, 3):
            end = self.contact_m[digit]
            cloud = points[int(digit != 0)]
            # INVARIANT: Only the surface within a pad width and below the shaft can oppose this finger.
            delta = cloud - end
            band = delta[(abs(delta[:, 1]) < .010) & (abs(delta[:, 2]) < .012)]
            amount = 0.
            if len(band) >= 4 and cloud[:, 2].min() < end[2] + .003:
                sign = 1. if digit == 0 else -1.
                gap_m = float(np.quantile(sign * band[:, 0], .03))
                amount = float(np.clip((gap_m + .004) / .009, 0., 1.))
            joints = self.pads.cols[self.pads.rows == digit]
            self.takeup[joints] += .4 * (amount - self.takeup[joints])

    def _clear(self, rows: np.ndarray, pair: _Pair) -> bool:
        if pair.obstacle_m is None:
            return True
        for row in rows:
            frames = self.pads.tree.link_transforms(row[self.pads.order], self.base)
            if self.body.link_collision_spheres:
                links, local, radii = zip(*self.body.link_collision_spheres)
                transforms = np.array([frames[link] for link in links])
                xyz = transforms[:, :3, 3] + np.einsum("nij,nj->ni", transforms[:, :3, :3], local)
            else:
                xyz = np.array([frames[t][:3, 3] for t in self.pads.tips])
                radii = np.full(5, .010)
            distance = np.linalg.norm(xyz - np.clip(xyz, *pair.obstacle_m), axis=1)
            if np.any(distance < np.asarray(radii) + .007):
                return False
        return True

    def _tuck(self, rows: np.ndarray, q: np.ndarray, pair: _Pair, basis: np.ndarray) -> np.ndarray:
        """Fold the obstructed outer digit above the pair while preserving the central pinch."""
        if pair.obstacle_m is None:
            raise ValueError("missing obstacle geometry")
        offset = (pair.obstacle_m.mean(0) - pair.center_m) @ basis
        if abs(offset[1]) < self.pads.spacing_m:
            raise ValueError("blocked opposition")
        guard = 4 if offset[1] > 0. else 1
        indices = np.unique(self.pads.cols[self.pads.rows == guard])
        flex = indices[abs(self.pads.seed[indices]) > .3] + 7
        if len(flex) < 2:
            raise ValueError("outer finger cannot fold")
        limit = np.where(self.pads.seed[flex - 7] > 0., self.limits[flex, 1], self.limits[flex, 0])
        high = max(_bounds(p)[1, 2] for p in pair.surfaces)
        for ratio in (.90, .75):
            trial = rows.copy()
            target = ratio * limit
            ticks = int(np.ceil(1.9 * np.max(abs(target - q[flex]) / self.step[flex])))
            if ticks > 140 or ticks == 0:
                continue
            trial[:, flex] = target
            trial[:ticks, flex] = q[flex] + smoothstep_quintic(ticks)[:, None] * (target - q[flex])
            if not self._clear(trial[:356:4], pair):
                continue
            sample = trial[:356:8]
            pos, rot = forward_kinematics(self.chain, sample[:, :7], self.base)
            for row, palm, mat in zip(sample, pos, rot, strict=True):
                ends = self.pads.evaluate(row[7:], mat)[0]
                if palm[2] + ends[guard, 2] < high + .010:
                    break
            else:
                rows[:] = trial
                return indices
        raise ValueError("blocked folded guard")

    def _synchronize(self, pair: _Pair, basis: np.ndarray, rot: np.ndarray,
                     positions: np.ndarray, close: np.ndarray) -> None:
        """Advance the lagging side near first contact without changing either endpoint."""
        local = sorted(((p - pair.center_m) @ basis for p in pair.surfaces),
                       key=lambda p: tuple(_bounds(p).mean(0)))
        mid = (positions[2] + self.pads.evaluate(close[2], rot)[0] - pair.center_m) @ basis
        gaps = []
        for digit in (0, 2, 3):
            side = int(digit != 0)
            spread = local[side] - mid[digit]
            across = abs(spread[:, 1]) < .010
            band = spread[across & (abs(spread[:, 2]) < .012)]
            if len(band) < 4:
                gaps.append(np.inf)
            else:
                gaps.append(float(np.quantile((1 - 2 * side) * band[:, 0], .02)))
        rear, front = gaps[0], min(gaps[1:])
        if not np.isfinite([rear, front]).all():
            return
        error_m = abs(rear - front) - .002
        if error_m <= 0. or max(rear, front) <= .005:
            return
        digit = 0 if rear > front else 2 + int(gaps[2] < gaps[1])
        chosen = np.array([0]) if digit == 0 else np.array([2, 3])
        joints = np.unique(self.pads.cols[np.isin(self.pads.rows, chosen)])
        stroke = close[-1] - close[0]
        jac = self.pads.evaluate(close[2], rot)[1]
        travel = abs(basis[:, 0] @ jac[digit] @ stroke)
        lead = min(.17, .85 * error_m / max(.008, travel))
        # INVARIANT: A bell-shaped phase change retains a monotone stroke at each joint.
        phase = np.array([.5, 1., .5])[:, None]
        close[1:4, joints] += lead * phase * stroke[joints]

    def _plan(self, pair: _Pair, q: np.ndarray, axis: np.ndarray, *, transverse: bool = False) -> _Motion:
        basis = np.column_stack((axis, np.cross(_UP, axis), _UP))
        contact_goals = pair.transverse_goals if transverse else pair.goals
        if self.retry and not transverse:
            contact_goals = pair.retry_goals
        goals = contact_goals(basis, self.pads.spacing_m)
        hands, palms, local_rot = self.pads.fit(goals, q[7:])
        rot = basis @ local_rot
        close = np.linspace(*hands, 5)
        positions = pair.center_m + np.linspace(*palms, 5) @ basis.T
        if not transverse:
            self._synchronize(pair, basis, rot, positions, close)
        for i, hand in enumerate(close):
            tips, _ = self.pads.evaluate(hand, rot)
            min_z = pair.center_m[2] + (.008 if i == 0 else .005)
            floor = pair.center_m[2] + (.004 if i == 0 else .0015)
            positions[i, 2] = max(positions[i, 2], min_z - tips[:, 2].min(),
                                  floor - self.pads.lowest_pad_m(hand, rot))
        arm = Arm(self.chain, self.base, np.arange(19), q, self.limits)
        contact, error = arm.solve(positions[0], rot)
        turns = 2. * np.pi * np.rint((q[:7] - contact) / (2. * np.pi))
        equivalent = contact + turns
        low, high = self.limits[:7].T
        contact = np.where((equivalent > low + .12) & (equivalent < high - .12), equivalent, contact)
        if error > .004:
            raise ValueError("unreachable contact")

        def waypoint(pos_m: np.ndarray, start: np.ndarray) -> np.ndarray:
            result = inverse_kinematics(self.chain, start, pos_m, rot, self.base, max_iters=35,
                                        joint_limits_rad=self.limits[:7], damping=.012)
            actual, orientation = forward_kinematics(self.chain, result, self.base)
            if np.linalg.norm(actual - pos_m) + .2 * np.linalg.norm(orientation - rot) > .005:
                raise ValueError("unreachable approach or lift")
            return result

        down = [contact]
        for z in (.042, .085):
            down.append(waypoint(positions[0] + _UP * z, down[-1]))
        try:
            down.append(waypoint(positions[0] + _UP * .127, down[-1]))
        except ValueError:
            if any(_bounds(p)[1, 2] > pair.center_m[2] + .065 for p in pair.surfaces):
                raise
        closed = [contact]
        for pos in positions[1:]:
            closed.append(waypoint(pos, closed[-1]))
        lift = [closed[-1]]
        heights = np.array([0., .034, .075, .117, .158])
        for z in heights[1:-1]:
            lift.append(waypoint(positions[-1] + _UP * z, lift[-1]))
        try:
            lift.append(waypoint(positions[-1] + _UP * heights[-1], lift[-1]))
        except ValueError:
            heights[-1] = .135
            lift.append(waypoint(positions[-1] + _UP * heights[-1], lift[-1]))

        def spline(points: np.ndarray, n: int) -> np.ndarray:
            return cubic_spline_eval(np.linspace(0., 1., len(points)), points, smoothstep_quintic(n))

        approach = np.column_stack((down[::-1], np.tile(hands[0], (len(down), 1))))
        ascent = np.column_stack((lift, np.tile(hands[1], (5, 1))))
        # INVARIANT: One continuous vertical stroke avoids a second inertial load after liftoff.
        carry = cubic_spline_eval(heights, ascent, heights[-1] * smoothstep_quintic(194))
        phases = [spline(np.stack([q, approach[0]]), 120), spline(approach, 138),
                  spline(np.column_stack((closed, close)), 156), carry]
        path = np.clip(np.vstack([q, *phases]), *self.limits.T)
        minimum = (abs(np.diff(path, axis=0)) / self.step).max(axis=1)
        if minimum.sum() > _CARRY_TICKS:
            raise ValueError("motion exceeds velocity limits")
        durations = minimum + (_CARRY_TICKS - minimum.sum()) / len(minimum)
        times = np.r_[0., np.cumsum(durations)]
        tick = np.arange(1, 482)
        rows = np.stack([np.interp(tick, times, col) for col in path.T], axis=1)
        lift_tick = int(np.ceil(times[120 + 138 + 156]))
        tucked = np.array([], dtype=int)
        if not self._clear(rows[:356:4], pair):
            try:
                tucked = self._tuck(rows, q, pair, basis)
            except ValueError as exc:
                raise ValueError("blocked approach") from exc
        start, _ = self.pads.evaluate(hands[0], rot)
        end, jac = self.pads.evaluate(hands[1], rot)
        inward = end - start + positions[-1] - positions[0]
        inward[:, 2] = 0.
        inward /= np.maximum(.006, np.linalg.norm(inward, axis=1, keepdims=True))
        mat = jac.reshape(-1, 12)
        inverse = np.linalg.solve(mat.T @ mat + .00024 * np.eye(12), mat.T)
        pressure = inverse @ (.009 * inward).ravel()
        # INVARIANT: Only the pad beyond an escaping surface can push it back into the grasp.
        push = np.zeros((4, 5, 3))
        push[0, 0] = basis[:, 0]
        push[1, 2:4] = -basis[:, 0]
        push[2, 1] = basis[:, 1]
        push[3, 4] = -basis[:, 1]
        brace = push.reshape(4, 15) @ inverse.T
        pressure[tucked] = 0.
        brace[:, tucked] = 0.
        fit_error = pair.fit_error_m(start + positions[0], end + positions[-1], goals, basis)
        return _Motion(rows, lift_tick, np.clip(pressure, -.12, .12), basis, brace, fit_error)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if self.motion is None:
            pair = _Pair.observe(frame)
            self.scene = pair
            q = np.clip(frame.q_rad, *self.limits.T)
            turns = [0., np.pi, .15, -.15, np.pi + .15, np.pi - .15]
            if self.retry:
                # INVARIANT: A raised underside can still be carried by the hand and must not be swept.
                if any(_bounds(p)[0, 2] > pair.center_m[2] + .006 for p in pair.surfaces):
                    raise ValueError("retry requires two grounded targets")
                offset = (np.pi, .24, -.24)[(self.retry - 1) % 3]
                turns = [offset, offset + .15, offset - .15, *turns]
            forward = pair.center_m - self.base.xyz_m
            for tilt in (.32, .48, .62):
                alternatives = (tilt, -tilt, np.pi + tilt, np.pi - tilt)
                turns.extend(sorted(alternatives,
                                    key=lambda t: -forward @ (euler_xyz_to_matrix(0., 0., t) @ pair.axis)))
            feasible = 0
            for turn in turns:
                axis = euler_xyz_to_matrix(0., 0., turn) @ pair.axis
                try:
                    candidate = self._plan(pair, q, axis)
                except ValueError:
                    continue
                feasible += 1
                if self.motion is None or candidate.fit_error_m < self.motion.fit_error_m:
                    self.motion = candidate
                if self.motion.fit_error_m < .005 or feasible == 5:
                    break
            if self.motion is None:
                for turn in (0., np.pi, .20, -.20, np.pi + .20, np.pi - .20):
                    axis = euler_xyz_to_matrix(0., 0., turn) @ np.cross(_UP, pair.axis)
                    try:
                        self.motion = self._plan(pair, q, axis, transverse=True)
                        break
                    except ValueError:
                        continue
            if self.motion is None:
                raise ValueError("no clear reachable T5 XHand grasp")
        row = self.motion.rows[frame.tick].copy()
        remaining = self.motion.lift_tick - frame.tick
        if not self.retry and 30 < remaining <= 138 and frame.tick > 0:
            self._guard_descent(frame, self.motion, row)
        if 0 < remaining <= 30:
            if remaining % 3 == 0:
                self._take_up_gap(frame, self.motion)
            # INVARIANT: A pad still following its unloaded path offers little resistance to gravity at liftoff.
            delta = self.motion.pressure
            lag = (row[7:] - frame.q_rad[7:]) * np.sign(delta)
            spare = np.clip((.040 - lag) / .030, 0., 1.)
            preload = .6 * max(0, 19 - remaining) / 18.
            catch_up = .70 * self.takeup * (31 - remaining) / 30.
            target = delta * (preload + catch_up) * spare
            previous = self.motion.rows[frame.tick - 1, 7:] + self.extra
            rate = np.minimum(self.step[7:], .005)
            desired = row[7:] + self.extra + np.clip(target - self.extra, -rate, rate)
            row[7:] = previous + np.clip(desired - previous, -self.step[7:], self.step[7:])
            self.extra = row[7:] - self.motion.rows[frame.tick, 7:]
        if frame.tick >= self.motion.lift_tick:
            position, rotation = forward_kinematics(self.chain, frame.q_rad[:7], self.base)
            if self.levels is None:
                self.axes = rotation.T @ self.motion.basis
            if self.levels is None or (self.probe_m is not None and remaining >= -30):
                self._probe(frame, self.motion, float(position[2]), rotation)
            if self.reseat is not None and frame.tick < len(self.reseat):
                row[:7] = self.reseat[frame.tick]
            local = [(p - position) @ (rotation @ self.axes) for p in frame.targets_m]
            levels = np.sort([np.quantile(p[:, 2], .97) for p in local])
            center = np.mean([_bounds(p[:, :2]).mean(0) for p in local], axis=0)
            if self.levels is None:
                self.levels = levels
                self.anchor_m = center
            self.drift_m += .3 * (center - self.anchor_m - self.drift_m)
            travel = np.clip(np.repeat(self.drift_m, 2) * [-1., 1., -1., 1.] - .002, 0., .006)
            slip = np.clip((np.max(self.levels - levels) - .002) / .008, 0., 1.)
            support = np.clip(travel @ self.motion.brace, -.08, .08)
            demand = np.maximum(.85 + .65 * slip, 1.30 * self.takeup)
            desired = np.clip(self.motion.pressure * demand + support + self.squeeze, -.18, .18)
            # INVARIANT: Resistance limits further closing but does not imply a loss of contact.
            lag = (row[7:] + self.extra - frame.q_rad[7:]) * np.sign(desired)
            room = np.maximum(.23 - lag, 0.)
            retained = np.maximum(self.extra * np.sign(desired), 0.)
            desired = np.sign(desired) * np.minimum(abs(desired), retained + room)
            desired *= np.clip((.32 - lag) / .06, 0., 1.)
            rate = np.minimum(self.step[7:], .006 + np.minimum(.006, abs(self.squeeze)))
            self.extra += np.clip(desired - self.extra, -rate, rate)
            row[7:] += self.extra
        return np.clip(row, *self.limits.T)

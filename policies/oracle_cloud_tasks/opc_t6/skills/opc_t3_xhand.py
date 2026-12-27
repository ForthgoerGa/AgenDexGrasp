"""T3 XHand grasping from an unordered target mask and an unlabelled scene."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    forward_kinematics,
    inverse_kinematics,
    kinematic_tree_from_embodiment,
    smoothstep_quintic,
)

from ._motion import Arm, _finger_paths, cubic_spline_eval, palmar_grasp_basis
from .cloud_policy import CloudFrame


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.quantile(points, (.003, .997), axis=0)


def _floor(environment: np.ndarray, bottom_m: float) -> float:
    samples = environment[environment[:, 2] <= bottom_m + .008]
    if len(samples) < 12:
        return bottom_m
    z_mm = np.rint(samples[:, 2] * 1000)
    levels, counts = np.unique(z_mm, return_counts=True)
    candidates = levels[counts >= max(12, .16 * counts.max())]
    if not len(candidates):
        return bottom_m
    # INVARIANT: Support spans a larger horizontal area than the tops of nearby objects.
    areas = [np.prod(np.ptp(samples[z_mm == value, :2], axis=0)) for value in candidates]
    plausible = candidates[np.asarray(areas) >= .55 * max(areas)]
    support = plausible[np.argmin(abs(plausible - 1000 * bottom_m))] / 1000
    return float(np.clip(support, bottom_m - .06, bottom_m + .008))


def _footprint(points: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    angles = np.arange(90) * (np.pi / 90)
    axes = np.stack((np.cos(angles), np.sin(angles)))
    xy = np.asarray(points[:, :2], dtype=float)
    lo, hi = _bounds(xy @ axes)
    index = int(np.argmin(hi - lo))
    axis = axes[:, index]
    basis = np.array([axis, [-axis[1], axis[0]]])
    uv = xy @ basis.T
    lo, hi = _bounds(uv)
    center = .5 * (lo + hi)
    width, length = hi - lo
    band = uv[np.abs(uv[:, 1] - center[1]) <= np.clip(.32 * length, .014, .037), 0]
    if len(band) >= 12:
        a, b = _bounds(band)
        if b - a > .65 * width:
            center[0] = (a + b) * .5
    return center @ basis, float(angles[index]), float(width), float(length)


class _Columns:
    """Keep the highest return per occupied XY cell along a vertical descent."""

    def __init__(self, points: np.ndarray, center: np.ndarray, floor_m: float) -> None:
        mask = (points[:, 2] > floor_m + .004) & (abs(points[:, :2] - center) < .24).all(1)
        xy, z = points[mask, :2], points[mask, 2]
        cells, indices = np.unique(np.floor(xy / .006), axis=0, return_inverse=True)
        self.xy = .006 * (cells.astype(float) + .5)
        self.height = np.full(len(cells), -np.inf)
        np.maximum.at(self.height, indices.reshape(-1), z)

    def clearance(self, world: np.ndarray) -> np.ndarray:
        if not len(self.height):
            return np.full(world.shape[:-1], np.inf)
        # INVARIANT: A vertical sweep from above a column has no vertical gap below its top.
        samples = world.reshape(-1, 3)
        gaps = np.full(len(samples), np.inf)
        for start in range(0, len(samples), 256):
            x, y, z = samples[start:start + 256].T
            distance = (x[:, None] - self.xy[:, 0]) ** 2 + (y[:, None] - self.xy[:, 1]) ** 2
            distance += np.maximum(z[:, None] - self.height, 0.) ** 2
            gaps[start:start + len(x)] = np.sqrt(distance.min(1))
        return gaps.reshape(world.shape[:-1])

    def penalty(self, world: np.ndarray, radii: np.ndarray) -> float:
        if not len(self.height):
            return 0.
        gaps = self.clearance(world)
        intrusion = np.maximum(.007 + radii - gaps.reshape(-1, len(radii)), 0.)
        return float(70 * intrusion.max() + 4 * intrusion.max(0).sum() + 25 * intrusion[0].max())


@dataclass(frozen=True)
class _Grip:
    opened: np.ndarray
    closed: np.ndarray
    origin_m: np.ndarray
    rotation: np.ndarray
    sweep_m: np.ndarray
    cost: float
    contact: np.ndarray | None


def _closing_arc(opened: np.ndarray, contact: np.ndarray | None, closed: np.ndarray,
                 t: np.ndarray) -> np.ndarray:
    if contact is None:
        return opened + t * (closed - opened)
    # INVARIANT: The two opposing pads reach the sidewalls at the same interpolation knot.
    return cubic_spline_eval(np.array([0., .5, 1.]), np.stack((opened, contact, closed)), t[:, 0])


def _ridge_walls(local_m: np.ndarray, lateral_m: np.ndarray, sides: np.ndarray,
                 height_m: float) -> np.ndarray | None:
    """Map each opposing fingertip to its own overhang and lower sidewall."""
    goals = []
    for center, side in zip(lateral_m, sides, strict=True):
        strip = local_m[abs(local_m[:, 1] - center) <= .008]
        if len(strip) < 10:
            return None
        projected = strip[:, 0] * side
        outer = np.quantile(projected, .985)
        bottom = projected[strip[:, 2] < .60 * height_m]
        if len(bottom) < 5:
            return None
        lower = np.clip(np.quantile(bottom, .985), outer - .012, outer)
        if lower <= .002:
            return None
        intrusion = min(.011, .30 * lower)
        goals.append((outer + .016, lower + .005, lower - intrusion))
    return np.asarray(goals).T * sides


class _Pads:
    """Fit opposition and finger extension in the calibrated palm frame."""

    def __init__(self, arm: Arm, body: EmbodimentPublicSpec) -> None:
        self.arm = arm
        self.lo, self.hi = arm.limits[arm.arm_dof:].T
        parents = {j.child: j for j in body.kinematic_joints}

        def path(link: str) -> tuple[str, ...] | None:
            ancestors = []
            while link != body.palm_link:
                if link not in parents:
                    return None
                ancestors.append(link)
                link = parents[link].parent
            return tuple(ancestors)

        tips = body.fingertip_links
        self.count = len(tips)
        spheres = [(n, p, r) for n, p, r in body.link_collision_spheres if path(n) is not None]
        nodes = [(name, (0., 0., 0.), 0. if spheres else .009) for name in tips] + spheres
        self.names = [name for name, _, _ in nodes]
        self.offsets = np.array([p for _, p, _ in nodes])
        self.radii_m = np.array([r for _, _, r in nodes])
        paths = [path(n) for n in self.names]
        self.edges = []
        for joint in body.kinematic_joints:
            if joint.joint_type == "fixed":
                continue
            mask = np.array([joint.child in route for route in paths])
            if mask.any():
                index = body.joint_names.index(joint.mimic_joint or joint.name) - arm.arm_dof
                self.edges.append((joint, mask, index))
        rest = self._fk(arm.opened(), np.eye(3))[0][:self.count]
        self.thumb = int(np.argmax(np.linalg.norm(rest - np.median(rest, axis=0), axis=1)))
        self.sign = np.where(np.arange(self.count) == self.thumb, -1., 1.)
        self.pre, self.flex = self._postures()
        other = self.sign > 0
        distal = rest[other].mean(0)
        distal /= np.linalg.norm(distal)
        if distal[2] > .75:
            distal = np.array([0., 0., 1.])
        bend = self._fk(self.flex, np.eye(3))[0][:self.count][other].mean(0) - rest[other].mean(0)
        bend -= distal * (distal @ bend)
        bend /= np.linalg.norm(bend)
        self.basis = np.stack((bend, np.cross(distal, bend), distal))

    def _postures(self) -> tuple[np.ndarray, np.ndarray]:
        pre, flex = self.arm.opened(), self.arm.opened()
        extent = np.where(self.hi > -self.lo, self.hi, self.lo)
        for i, path in enumerate(self.arm.finger_paths):
            if i == self.thumb:
                pivot, *path = path
                pre[pivot] = flex[pivot] = np.sign(extent[pivot]) * np.pi / 2
                arc_deg, tilt_deg, weights = 80., (-20., 26.), (1., 1.8)
            else:
                path = [j for j in path if min(self.hi[j], -self.lo[j]) < .65 * abs(extent[j])]
                arc_deg, tilt_deg, weights = 106., (3., 20.), (1., 1.24)
            if path:
                sign = np.sign(extent[path])
                ratios = np.linspace(*weights, len(path))
                flex[path] = sign * np.deg2rad(arc_deg) * ratios / ratios.sum()
                pre[path] = sign * np.deg2rad(np.linspace(*tilt_deg, len(path)))
        return np.clip(pre, self.lo, self.hi), np.clip(flex, self.lo, self.hi)

    def _fk(self, q: np.ndarray, rot: np.ndarray, *, jacobian: bool = False) -> tuple[np.ndarray, np.ndarray]:
        arm = self.arm
        joints = np.r_[arm.current[:arm.arm_dof], q]
        frames = arm.tree.link_transforms(joints[list(arm.active_order)])
        palm = frames[arm.palm_link]
        basis = rot @ palm[:3, :3].T
        links = np.stack([frames[name][:3] for name in self.names])
        xyz = links[:, :, 3] + np.einsum("ijk,ik->ij", links[:, :, :3], self.offsets)
        points = (xyz - palm[:3, 3]) @ basis.T
        jac = np.zeros((len(points), 3, len(q)))
        if jacobian:
            for joint, mask, index in self.edges:
                link = frames[joint.child]
                axis = basis @ link[:3, :3] @ joint.axis
                lever = (xyz[mask] - link[:3, 3]) @ basis.T
                scale = joint.mimic_multiplier if joint.mimic_joint else 1.
                jac[mask, :, index] += scale * np.cross(axis, lever)
        return points, jac

    def _fit(self, q: np.ndarray, rot: np.ndarray, origin: np.ndarray, goals: np.ndarray,
             free: bool = False, clearance_m: float = .0008) -> tuple[np.ndarray, np.ndarray]:
        weights = np.ones_like(goals)
        weights[:, 1] = .5
        weights[self.thumb] *= 1.65
        rest = q.copy()
        for _ in range(16):
            points, jac = self._fk(q, rot, jacobian=True)
            points += origin
            if free:
                jac = np.concatenate((jac, np.broadcast_to(.07 * np.eye(3), (len(points), 3, 3))), axis=2)
            gaps = self.radii_m + clearance_m - points[:, 2]
            below = gaps > 0
            system = np.vstack(((weights[:, :, None] * jac[:self.count]).reshape(-1, jac.shape[2]),
                                2. * jac[below, 2]))
            error = np.r_[((goals - points[:self.count]) * weights).ravel(), 2. * gaps[below]]
            lhs = system.T @ system + .006**2 * np.eye(jac.shape[2])
            rhs = system.T @ error
            rhs[:len(q)] += .0025**2 * (rest - q)
            for _ in range(3):
                step = np.linalg.solve(lhs, rhs)
                direction = step[:len(q)]
                blocked = ((q < self.lo + .0001) & (direction < 0)) | ((q > self.hi - .0001) & (direction > 0))
                fixed = np.flatnonzero(blocked)
                if not len(fixed):
                    break
                lhs[fixed, fixed] += 1.
            step /= max(1., abs(step).max() / .23)
            q = np.clip(q + step[:len(q)], self.lo, self.hi)
            if free:
                origin = origin + .07 * step[-3:]
            if np.max(abs(step)) < .0003:
                break
        return q, origin

    def split(self, width_m: float, height_m: float, pitch_deg: float,
              local_m: np.ndarray | None = None) -> _Grip | None:
        """Place the two inner and two outer fingers on opposite sides of a low ridge."""
        rot = palmar_grasp_basis(0., pitch_deg) @ self.basis
        neutral = self.arm.opened()
        rest = self._fk(neutral, rot)[0][:self.count]
        fingers = np.flatnonzero(self.sign > 0.)
        fingers = fingers[np.argsort(rest[fingers, 1])]
        paths = [self.arm.finger_paths[i] for i in fingers]
        if any(len(path) < 2 for path in paths):
            return None
        hinges = [path[-2] for path in paths]
        if len(set(hinges)) != 4:
            return None
        for path in paths[1:3]:
            neutral[path[-1]] = np.clip(.50, self.lo[path[-1]], self.hi[path[-1]])
        flex = neutral.copy()
        flex[hinges] = np.minimum(1.7, self.hi[hinges])
        samples = np.linspace(neutral, flex, 35)
        curve = np.array([self._fk(h, rot)[0][fingers] for h in samples])
        if np.any(np.diff(curve[:, :, 0], axis=0) >= 0.):
            return None
        bottom = curve[curve[:, :, 2].argmin(0), np.arange(4), 0]
        sides = np.array([-1., 1., 1., -1.])
        apertures = np.array([width_m + .031, width_m + .010, max(.012, .68 * width_m)])
        offsets = .5 * sides * apertures[:, None]
        lateral = rest[fingers, 1] - rest[fingers, 1].mean()
        if local_m is not None:
            walls = _ridge_walls(local_m, lateral, sides, height_m)
            if walls is not None:
                offsets = walls
        # INVARIANT: Every pad must reach both ends of its stroke from a common palm position.
        lower = np.max(curve[-1, :, 0] - offsets)
        upper = np.min(curve[0, :, 0] - offsets)
        if lower > upper:
            return None
        pivot = np.clip(bottom.mean() - .009, lower, upper)
        positions = []
        for goal in pivot + offsets:
            posture = neutral.copy()
            for i, hinge in enumerate(hinges):
                posture[hinge] = np.interp(-goal[i], -curve[:, i, 0], samples[:, hinge])
            positions.append(posture)
        if local_m is not None:
            # INVARIANT: A fingertip above the rim cannot establish a lateral normal on a vertical wall.
            rims_m = []
            for y, side in zip(lateral, sides, strict=True):
                strip = local_m[(abs(local_m[:, 1] - y) < .010) & (side * local_m[:, 0] > 0.)]
                if len(strip) >= 8:
                    wall = side * strip[:, 0]
                    rims_m.append(strip[wall > wall.max() - .006, 2].max())
            rim_m = np.quantile(rims_m, .25) if len(rims_m) == 4 else height_m
            target_z = np.clip(min(.48 * height_m, .54 * rim_m), .006, .010)
            level = self._fk(positions[1], rot)[0][fingers, 2].mean()
            for j, posture in enumerate(positions):
                level_goal = level + (.0025 if j == 0 else 0.)
                for _ in range(6):
                    points, jac = self._fk(posture, rot, jacobian=True)
                    for i, (finger, path) in enumerate(zip(fingers, paths, strict=True)):
                        joints = list(path[-2:])
                        J = jac[finger][[0, 2]][:, joints]
                        goal = [pivot + offsets[j, i], level_goal]
                        error = goal - points[finger, [0, 2]]
                        delta = np.linalg.solve(J.T @ J + .006**2 * np.eye(2), J.T @ error)
                        posture[joints] = np.clip(posture[joints] + np.clip(delta, -.10, .10),
                                                  self.lo[joints], self.hi[joints])
        opened, contact, closed = positions
        arc_q = _closing_arc(opened, contact, closed, np.linspace(0., 1., 9)[:, None])
        arc = np.array([self._fk(h, rot)[0] for h in arc_q])
        floor = np.min(arc[:, :, 2] - self.radii_m)
        rise = max(-.0025 - floor, .0048 - arc[:, fingers, 2].min())
        if local_m is not None:
            rise = max(rise, target_z - np.mean(arc[4, fingers, 2]))
        origin = np.array([-pivot, -np.mean(rest[fingers, 1]), rise])
        arc += origin
        heights = arc[4, fingers, 2]
        if max(heights) > height_m:
            return None
        cost = np.mean(abs(heights - .55 * height_m)) + np.ptp(heights)
        cost += np.mean(abs(arc[4, fingers, 0] - offsets[1]))
        return _Grip(opened, closed, origin, rot, arc, float(cost), contact)

    def seat(self, width_m: float, height_m: float, pitch_deg: float,
             seed: np.ndarray | None = None, spread_m: float = .016) -> _Grip:
        rotation = palmar_grasp_basis(0., pitch_deg) @ self.basis
        q = .48 * self.pre + .52 * self.flex if seed is None else seed
        tips = self._fk(q, rotation)[0][:self.count]
        y = tips[:, 1] - tips[self.sign > 0, 1].mean()
        y[self.thumb] = 0.
        z = np.clip(.38 * height_m, .006, .024)
        goals = np.column_stack((self.sign * (.5 * width_m + .005), y, np.full(len(y), z)))
        shallow = height_m < min(.026, .58 * width_m)
        clearance_m = .0008
        if shallow:
            clearance_m = -.003 if height_m < .016 or pitch_deg < 22. else -.0015
        q, origin = self._fit(q, rotation, (goals - tips).mean(0), goals,
                              free=True, clearance_m=clearance_m)
        pre, press = goals.copy(), goals.copy()
        pre[:, 0] += spread_m * self.sign
        pre[:, 2] += .003
        press[:, 0] -= self.sign * min(.020, .36 * width_m)
        press[:, 2] -= .001
        opened = self._fit(q, rotation, origin, pre)[0]
        closed = self._fit(q, rotation, origin, press, clearance_m=clearance_m)[0]
        if height_m < .026 and width_m < .075 and not shallow:
            closed = np.clip(closed + .23 * (closed - opened), self.lo, self.hi)
        contact = q if shallow else None
        angles = _closing_arc(opened, contact, closed, np.linspace(0., 1., 7)[:, None])
        arc = np.array([self._fk(h, rotation)[0] for h in np.clip(angles, self.lo, self.hi)])
        gap = np.min(arc[:, :, 2] + origin[2] - self.radii_m)
        margin_m = min(.0006, clearance_m)
        if shallow:
            excess = float(np.median(arc[3, :self.count, 2]) + origin[2] - .55 * height_m)
            origin[2] += max(margin_m - gap, -max(0., excess))
        else:
            origin[2] += max(0., margin_m - gap)
        arc += origin
        pads = arc[:, :self.count]
        error = np.linalg.norm(pads[0] - pre, axis=1) + np.linalg.norm(pads[-1] - press, axis=1)
        cost = error.mean() + 2. * max(0., pads[3, :, 2].max() - z)
        return _Grip(opened, closed, origin, rotation, arc, float(cost), contact)


@dataclass(frozen=True)
class _Motion:
    rows: np.ndarray
    close_tick: int
    lift_tick: int
    stroke: np.ndarray


def _timeline(arm: Arm, vertical: np.ndarray, grip: _Grip, step_rad: np.ndarray,
              *, compact: bool = False) -> _Motion:
    t = smoothstep_quintic(120)[:, None]
    lift = cubic_spline_eval(np.linspace(0., 1., len(vertical)), vertical, t[:, 0])
    close = _closing_arc(grip.opened, grip.contact, grip.closed, t)

    def stack(q: np.ndarray) -> np.ndarray:
        return np.broadcast_to(q, (len(t), len(q)))

    if compact:
        descent = cubic_spline_eval(np.linspace(0., 1., len(vertical)), vertical, .75 * (1. - t[:, 0]))
    else:
        descent = lift[::-1]
    top = np.r_[descent[0] if compact else vertical[-1], grip.opened]
    stroke = grip.closed - grip.opened
    path = np.vstack((
        arm.current,
        arm.current + t * (top - arm.current),
        np.column_stack((descent, stack(grip.opened))),
        np.column_stack((stack(vertical[0]), close)),
        np.column_stack((lift, stack(grip.closed))),
    ))
    path = np.clip(path, *arm.limits.T)
    # INVARIANT: Interpolation in cumulative joint travel preserves each actuator's velocity bound.
    minimum = np.max(abs(np.diff(path, axis=0)) / step_rad, axis=1)
    spare = 354. - minimum.sum()
    if spare < 0.:
        raise ValueError("insufficient time for approach and lift")
    allocation = [1.1, 1.2, 2.3, 1.65, 2.] if compact else [1.35, 1.55, 2.45, 1.45, 1.65]
    weights = np.repeat(allocation, [120, 60, 60, 120, 120])
    settle = min(8., .10 * spare) if grip.contact is not None else 0.
    times = np.r_[0., np.cumsum(minimum + (spare - settle) * weights / weights.sum())]
    if settle > 0.:
        times[361:] += settle
        times = np.insert(times, 361, times[360] + settle)
        path = np.insert(path, 361, path[360], axis=0)
    rows = np.column_stack([np.interp(np.arange(1, 482), times, q) for q in path.T])
    return _Motion(rows, int(times[240]), int(times[360] + settle), stroke)


def _vertical(arm: Arm, origin: np.ndarray, rotation: np.ndarray, *, inward: bool = False) -> np.ndarray:
    contact, residual = arm.solve(origin, rotation)
    if residual > .003:
        raise ValueError("unreachable contact")
    path = [contact]
    radial = origin[:2] - arm.base.xyz_m[:2]
    radial /= max(np.linalg.norm(radial), .001)
    heights = (.035, .070, .105, .140) if inward else (.04, .08, .12, .16)
    for height in heights:
        goal = origin + [0., 0., height]
        if inward:
            goal[:2] -= radial * (.30 * height + .3 * max(0., height - .020))
        q = inverse_kinematics(arm.chain, path[-1], goal, rotation, arm.base,
                               joint_limits_rad=arm.limits[:arm.arm_dof])
        xyz, axes = forward_kinematics(arm.chain, q, arm.base)
        if np.linalg.norm(xyz - goal) + .25 * np.linalg.norm(axes - rotation) > .004:
            if height == .16:
                break
            raise ValueError("unreachable vertical path")
        path.append(q)
    return np.stack(path)


def _grasp_section(target: np.ndarray, floor_m: float, height_m: float) -> tuple[np.ndarray, float]:
    """Separate a raised graspable block from a thin, wide flange."""
    if height_m >= .030:
        shoulder_m = floor_m + .30 * height_m
        upper = target[target[:, 2] >= shoulder_m]
        if len(upper) >= max(32, .08 * len(target)):
            _, _, width, length = _footprint(target)
            _, _, span, reach = _footprint(upper)
            if .018 <= span < .75 * width and .045 <= reach and span * reach < .55 * width * length:
                return upper, shoulder_m
    return target, floor_m


def _retry_score(sweep: np.ndarray, pads: _Pads, target: np.ndarray, floor_m: float,
                 rotation: np.ndarray, seat: np.ndarray, columns: _Columns) -> float:
    """Require opposing walls at the new station and free space around the open hand."""
    count = pads.count
    active = sweep[0, :count, 2] <= target[:, 2].max() + .035
    tips = (sweep[:, :count][:, active] - seat) @ rotation
    walls = (target - seat) @ rotation
    sides = np.sign(tips[0, :, 0])
    seated = []
    error = 0.
    for side, tip in zip(sides, tips[-1], strict=True):
        strip = walls[abs(walls[:, 1] - tip[1]) < .010]
        if len(strip) < 5:
            continue
        across = strip[:, 0] * side
        outer = np.quantile(across, .98)
        band = strip[across >= outer - .006]
        gap = side * tip[0] - outer
        miss = max(0., gap - .002, tip[2] + .002 - band[:, 2].max(), band[:, 2].min() - tip[2])
        error += min(.015, miss)
        if miss < .006 and outer > .001:
            seated.append(side)
    if -1. not in seated or 1. not in seated:
        return np.inf
    if np.min(sweep[:, :, 2] - pads.radii_m) < floor_m - .003:
        return np.inf
    if columns.clearance(sweep[:, :count]).min() < .009:
        return np.inf
    return 30. * error + .24 * (len(sides) - len(seated))


def _retry_clear(arm: Arm, pads: _Pads, motion: _Motion, columns: _Columns, floor_m: float) -> bool:
    """Inspect the synchronized wrist and finger motion from the measured retreat posture."""
    ticks = np.unique(np.r_[np.arange(0, 355, 10), motion.close_tick, motion.lift_tick, 354])
    rows = motion.rows[ticks]
    xyz, rot = forward_kinematics(arm.chain, rows[:, :arm.arm_dof], arm.base)
    if np.min(xyz[:, 2]) < floor_m + .045 or columns.clearance(xyz).min() < .045:
        return False
    points = np.array([pads._fk(row[arm.arm_dof:], r)[0] for row, r in zip(rows, rot, strict=True)])
    points += xyz[:, None, :]
    if np.min(points[:, :, 2] - pads.radii_m) < floor_m - .0035:
        return False
    return bool(columns.clearance(points[:, :pads.count]).min() >= .008)


def _opposition_cost(sweep: np.ndarray, pads: _Pads, target: np.ndarray, seat: np.ndarray,
                     rotation: np.ndarray, columns: _Columns) -> float:
    """Find two clear approaches to opposing sidewalls when the thumb is obstructed."""
    tips = sweep[:, :pads.count]
    gaps = columns.clearance(tips[:len(sweep) // 2 + 1]).min(axis=0)
    usable = gaps >= .009
    if not usable[pads.thumb]:
        return np.inf
    cloud = (target - seat) @ rotation
    local = (tips - seat) @ rotation
    for i, side in enumerate(pads.sign):
        strip = cloud[abs(cloud[:, 1] - local[-1, i, 1]) < .011]
        if len(strip) < 6:
            usable[i] = False
            continue
        across = strip[:, 0] * side
        edge = np.quantile(across, .985)
        wall = strip[across >= edge - .006, 2]
        usable[i] &= bool(local[0, i, 0] * side >= edge + .004
                          and local[-1, i, 0] * side <= edge + .003
                          and wall.min() - .003 < local[-1, i, 2] < wall.max() + .001)
    if not usable[pads.thumb] or usable.sum() < 2:
        return np.inf
    return .32 * (pads.count - usable.sum()) + 55. * max(0., .018 - gaps[pads.thumb])


def _lateral_drift(measured: np.ndarray, planned: np.ndarray, target_delta_m: np.ndarray,
                   axis: np.ndarray, columns: _Columns) -> float:
    """Project tracking error onto the long axis of a ridge, preserving pad clearance."""
    tangent = np.array([-axis[1], axis[0], 0.])
    drift = np.median((measured - planned - target_delta_m) @ tangent)
    if abs(drift) < .012 or abs(drift) > .045:
        return 0.
    correction = -np.sign(drift) * min(.006, abs(drift) - .012)
    sweep = measured + np.linspace(0., correction, 4)[:, None, None] * tangent
    clearance = columns.clearance(sweep)
    if np.any(clearance.min(0) < np.minimum(.010, clearance[0]) - .0001):
        return 0.
    return float(correction)


def _plan(arm: Arm, body: EmbodimentPublicSpec, frame: CloudFrame, step_rad: np.ndarray,
          section: np.ndarray, support: float, floor: float, retry: int = 0) -> _Motion:
    target, = frame.targets_m
    lo, hi = _bounds(target[:, 2])
    center, yaw, width, length = _footprint(section)
    height = hi - max(lo, support)
    columns = _Columns(frame.environment_m, center, floor)
    silhouette = _Columns(target, center, floor)
    pads = _Pads(arm, body)
    radial = center - arm.base.xyz_m[:2]
    outward = np.arctan2(radial[1], radial[0])
    headings = [yaw, yaw + np.pi, yaw - .15, yaw + .15, yaw + np.pi - .15, yaw + np.pi + .15]
    if length < 1.35 * width:
        headings.extend(np.arange(12) * np.pi / 6)
    headings.extend((outward, outward - .45, outward + .45))
    ring = False
    if width > .108 and height > .04 and length < 1.12 * width:
        rim = target[target[:, 2] > hi - .015]
        ring = len(rim) >= 12 and np.quantile(np.linalg.norm(rim[:, :2] - center, axis=1), .05) > .30 * width
    span = .020 if ring else width
    depth = .036 if ring else min(height, .066)
    pitches = (15., 20., 25., 30., 35., 40.)
    fits = [pads.seat(span, depth, pitch) for pitch in pitches]
    ordered = sorted(fits, key=lambda g: g.cost)

    def choose(fits: list[_Grip], headings: list[float], retreat: bool = False,
               fitted_width: float = span, fixed_heading: bool = False,
               clear_thumb: bool = False) -> _Motion | None:
        options = []
        for index, grip in enumerate(fits):
            for angle in ([headings[index]] if fixed_heading else dict.fromkeys(headings)):
                x, y = np.cos(angle), np.sin(angle)
                rotation = np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]])
                seat = np.r_[center, max(support, hi - .092)]
                if ring:
                    seat = np.r_[center + (.5 * width - .008) * np.array([x, y]), hi - .040]
                elif height > .065:
                    seat[2] += .005
                alignment = (0. if ring else np.clip(12 * (length / max(.001, width) - 1.), 0., 25.))
                if clear_thumb:
                    for shift in (0., -.14, .14, -.25, .25):
                        displaced = seat + shift * length * rotation[:, 1]
                        sweep = grip.sweep_m @ rotation.T + displaced
                        cost = _opposition_cost(sweep, pads, target, displaced, rotation, columns)
                        if not np.isfinite(cost):
                            continue
                        cost += 20 * grip.cost + columns.penalty(sweep, pads.radii_m)
                        cost += silhouette.penalty(sweep[:1], pads.radii_m)
                        cost += .7 * abs(shift) + .5 * np.sin(angle - yaw) ** 2
                        options.append((cost, grip, displaced + rotation @ grip.origin_m, rotation @ grip.rotation))
                    continue
                if retry:
                    shift = np.clip(.15 * length, .008, .021)
                    if retry % 2 == 0:
                        shift *= .65
                    for direction in (1., -1.):
                        displaced = seat + direction * shift * rotation[:, 1]
                        sweep = grip.sweep_m @ rotation.T + displaced
                        quality = _retry_score(sweep, pads, target, floor, rotation, displaced, columns)
                        if not np.isfinite(quality):
                            continue
                        risk = columns.penalty(sweep, pads.radii_m)
                        if not ring:
                            risk += silhouette.penalty(sweep[:1], pads.radii_m)
                        score = quality + 24 * grip.cost + risk + alignment * np.sin(angle - yaw) ** 2
                        score += .05 * (1. - np.cos(angle - outward))
                        options.append((score, grip, displaced + rotation @ grip.origin_m, rotation @ grip.rotation))
                    continue
                sweep = grip.sweep_m @ rotation.T + seat
                risk = columns.penalty(sweep, pads.radii_m)
                if not ring:
                    risk += silhouette.penalty(sweep[:1], pads.radii_m)
                    projection = (section[:, :2] - center) @ np.array([x, y])
                    bounds = _bounds(projection)
                    risk += 85 * max(0., float(np.ptp(bounds)) - fitted_width - .008)
                score = 28 * grip.cost + risk + alignment * np.sin(angle - yaw) ** 2
                score += .03 * (1. - np.cos(angle - outward))
                options.append((score, grip, seat + rotation @ grip.origin_m, rotation @ grip.rotation))
        best, cost = None, np.inf
        for score, grip, origin, rotation in sorted(options, key=lambda x: x[0]):
            if score >= cost:
                break
            try:
                path = _vertical(arm, origin, rotation, inward=retreat)
                motion = _timeline(arm, path, grip, step_rad, compact=retreat)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if retry and not _retry_clear(arm, pads, motion, columns, floor):
                continue
            home_arc = np.linspace(arm.current[:arm.arm_dof], path[-2] if retreat else path[-1], 15)
            pos, rot = forward_kinematics(arm.chain, home_arc, arm.base)
            local = (grip.sweep_m[0] - grip.origin_m) @ grip.rotation
            world = local @ rot.transpose(0, 2, 1) + pos[:, None, :]
            if (world[:, :, 2] - pads.radii_m).min() < floor - .002:
                continue
            if retreat:
                samples = cubic_spline_eval(np.linspace(0., 1., len(path)), path, np.linspace(0., 1., 17))
                pos, rot = forward_kinematics(arm.chain, samples, arm.base)
                descent = local @ rot[:13].transpose(0, 2, 1) + pos[:13, None, :]
                closed = (grip.sweep_m[-1] - grip.origin_m) @ grip.rotation
                ascent = closed @ rot.transpose(0, 2, 1) + pos[:, None, :]
                if np.min(np.vstack((descent, ascent))[:, :, 2] - pads.radii_m) < floor - .0035:
                    continue
                score += columns.penalty(descent, pads.radii_m) + columns.penalty(ascent, pads.radii_m)
                score += silhouette.penalty(descent, pads.radii_m)
            score += columns.penalty(world, pads.radii_m)
            score += .12 * np.max(abs(home_arc[-1] - home_arc[0]))
            if score < cost:
                best, cost = motion, score
        return best

    best = None
    slender = width < .052 and length > max(.074, 1.75 * width)
    extended_reach = np.linalg.norm(radial) > .70 and width < .080 and length > 1.45 * width
    if height < .038 and (slender or extended_reach):
        split, directions = [], []
        for angle in (yaw, yaw + np.pi):
            x, y = np.cos(angle), np.sin(angle)
            uv = (section[:, :2] - center) @ np.array([[x, -y], [y, x]])
            local = np.column_stack((uv, section[:, 2] - support))
            split_pitches = (40., 34., 27., 21., 17., 13., 9.) if slender else (21., 17., 13., 9., 5.)
            for pitch in split_pitches:
                grip = pads.split(width, height, pitch, local)
                if grip is not None:
                    split.append(grip)
                    directions.append(angle)
        if split:
            best = choose(split, directions, fixed_heading=True)
            if best is None:
                best = choose(split, directions, retreat=True, fixed_heading=True)
    if best is None:
        palms = ordered[:2]
        if len(columns.height) and width > .045 and not ring:
            palms = palms + [pads.seat(span, depth, pitch, spread_m=.008) for pitch in (25., 35., 40.)]
        best = choose(palms, headings)
    if best is None:
        aligned = yaw if np.cos(yaw - outward) >= 0. else yaw + np.pi
        extension_width = span
        if not ring and abs(np.sin(aligned - outward)) > .55:
            radial_axis = np.array([np.cos(outward), np.sin(outward)])
            projected = _bounds(target[:, :2] @ radial_axis)
            extension_width = max(span, min(.110, float(np.ptp(projected))))
        seed = .5 * (ordered[0].opened + ordered[0].closed)
        extended = []
        for pitch in (26., 23., 20., 18., 17., 16., 15., 14., 12., 10., 8., 5.):
            grip = pads.seat(extension_width, depth, pitch, seed=seed)
            seed = grip.contact if grip.contact is not None else .5 * (grip.opened + grip.closed)
            extended.append(grip)
        best = choose(extended, [aligned, outward, outward + .22, outward - .22],
                      retreat=True, fitted_width=extension_width)
    if best is None and width > .085 and height < .045:
        narrow = min(.098, .87 * width)
        alternatives = [pads.seat(narrow, depth, pitch) for pitch in (30., 22., 17., 10., 5.)]
        best = choose(alternatives, [outward, outward + .28, outward - .28],
                      retreat=True, fitted_width=narrow)
    if best is not None and not retry and not ring and len(columns.height):
        opened = best.rows[best.close_tick]
        palm, rotation = forward_kinematics(arm.chain, opened[:arm.arm_dof], arm.base)
        thumb = palm + pads._fk(opened[arm.arm_dof:], rotation)[0][pads.thumb]
        if thumb[2] < hi + .015 and columns.clearance(thumb[None])[0] < .004:
            compact = [pads.seat(span, depth, pitch, spread_m=.008) for pitch in (24., 35., 42.)]
            angles = [yaw + flip + delta for flip in (0., np.pi) for delta in (0., -.24, .24, -.52, .52)]
            alternative = choose(compact, angles, clear_thumb=True)
            if alternative is not None:
                best = alternative
    if best is None and retry and retry % 2:
        return _plan(arm, body, frame, step_rad, section, support, floor, retry + 1)
    if best is None:
        raise ValueError("no reachable XHand grasp within three seconds")
    return best


def _shift_map(arm: Arm, q: np.ndarray) -> np.ndarray:
    """Local joint corrections for a translation at fixed palm orientation."""
    perturbed = np.vstack((q, q + .0001 * np.eye(len(q))))
    xyz, rot = forward_kinematics(arm.chain, perturbed, arm.base)
    delta = np.column_stack((xyz[1:] - xyz[0], .15 * (rot[1:] - rot[0]).reshape(len(q), -1)))
    jac = delta.T / .0001
    return np.linalg.solve(jac.T @ jac + .012**2 * np.eye(len(q)), jac.T[:, :3])


def _center(points: np.ndarray) -> np.ndarray:
    return np.mean(np.quantile(points, (.01, .99), axis=0), axis=0)


def _wall_offsets(target_m: np.ndarray, tips_m: np.ndarray, axis: np.ndarray,
                  sides: np.ndarray) -> np.ndarray:
    """Estimate opposing sidewall gaps in a strip under each active finger."""
    axes = np.array([axis, [-axis[1], axis[0]]])
    uv = target_m[:, :2] @ axes.T
    fingers = tips_m[:, :2] @ axes.T
    gaps = np.full(len(tips_m), np.inf)
    offsets = np.zeros_like(tips_m)
    for i, side in enumerate(sides):
        if not side:
            continue
        band = target_m[abs(uv[:, 1] - fingers[i, 1]) <= .012]
        if len(band) < 6:
            continue
        across = side * (band[:, :2] @ axis)
        wall = np.max(across)
        if np.ptp(across) < .006:
            continue
        surface = band[across >= wall - .005]
        if len(surface) < 3:
            continue
        gap = side * fingers[i, 0] - wall
        top = float(surface[:, 2].max())
        bottom = float(surface[:, 2].min())
        if gap < -.009 or tips_m[i, 2] > top + .006 or tips_m[i, 2] < bottom - .006:
            continue
        gaps[i] = gap
        offsets[i, :2] = -side * axis * np.clip(gap - .004, 0., .010)
        if gap >= .002 and top - bottom >= .007:
            offsets[i, 2] = np.clip(bottom + .58 * (top - bottom) - tips_m[i, 2], -.004, 0.)
    for side in (-1., 1.):
        other = gaps[sides == -side]
        if not len(other) or np.min(other) > .008:
            offsets[sides == side] = 0.
    offsets[(gaps < .006) | (gaps > .032)] = 0.
    return offsets


def _limit_trim(trim: np.ndarray, lag: np.ndarray, stroke: np.ndarray,
                carried: bool) -> np.ndarray:
    """Retain a supporting preload and yield when a loaded joint falls behind."""
    # INVARIANT: A correction opposite the closing stroke increases aperture under load.
    safe = np.where(trim * stroke > 0., trim, 0.)
    limit = np.minimum(.095, .20 * abs(stroke))
    safe = np.clip(safe, -limit, limit)
    loaded = lag * safe > 0.
    excess = np.where(loaded, np.maximum(0., abs(lag) - (.16 if carried else .12)), 0.)
    return np.sign(safe) * np.maximum(0., abs(safe) - np.minimum(.006, excess))


class Candidate:
    """One attempt with a new motion and slip estimate for each reset."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 12 or len(bodies[0].fingertip_links) != 5:
            raise ValueError("expected one calibrated XHand")
        self.body = body = bodies[0]
        self.chain = arm_hand_chain_from_embodiment(body)
        self.tree = kinematic_tree_from_embodiment(body)
        self.limits = np.asarray(body.joint_limits_rad, dtype=float)
        speeds = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        caps = [3.14] * body.arm_dof + [5.] * body.hand_dof
        self.step_rad = np.array([min(cap, speeds.get(name) or cap)
                                  for name, cap in zip(body.joint_names, caps, strict=True)]) / 120.
        self.motion: _Motion | None = None
        self.extra_rad = np.zeros(12)
        self.peak_m: float | None = None
        self.retry = 0

    def begin_retry(self, index: int) -> None:
        """Choose a fresh contact region after a grounded miss and retreat."""
        if type(index) is not int or index < 1 or self.motion is not None or self.retry:
            raise ValueError("expected a positive retry index on a fresh controller")
        self.retry = index

    def _start(self, frame: CloudFrame) -> _Motion:
        body = self.body
        self.previous = np.clip(frame.q_rad, *self.limits.T)
        arm = Arm(
            self.chain, body.base_pose_world, np.arange(len(frame.q_rad)), self.previous, self.limits,
            body.arm_dof, body.hand_dof, self.tree, body.palm_link, body.fingertip_links,
            active_order=tuple(body.joint_names.index(n) for n in self.tree.active_joint_names),
            finger_paths=_finger_paths(body),
        )
        self.start_m = _center(frame.targets_m[0])
        self.shift_m = np.zeros(3)
        lo, hi = _bounds(frame.targets_m[0][:, 2])
        self.floor_m = _floor(frame.environment_m, lo)
        self.height_m = hi - self.floor_m
        section, support = _grasp_section(frame.targets_m[0], self.floor_m, hi - max(lo, self.floor_m))
        motion = _plan(arm, body, frame, self.step_rad, section, support, self.floor_m, self.retry)
        self.shift_map = _shift_map(arm, motion.rows[motion.lift_tick, :body.arm_dof])
        self.pads = _Pads(arm, body)
        self.columns = _Columns(frame.environment_m, self.start_m[:2], self.floor_m)
        self.trim_rad = np.zeros(body.hand_dof)
        self.lower_m = 0.
        self.lateral_m = 0.
        self.blocked_thumb = False
        self.carried = False
        opened = motion.rows[motion.close_tick]
        pos, rot = forward_kinematics(self.chain, opened[:body.arm_dof], arm.base)
        self.axis = (rot @ self.pads.basis[2])[:2]
        self.axis /= max(1.e-8, np.linalg.norm(self.axis))
        tips = self.pads._fk(opened[body.arm_dof:], rot)[0][:self.pads.count] + pos
        self.thumb_exposed = self.columns.clearance(tips)[self.pads.thumb] < .018
        self.sides = np.sign((tips[:, :2] - _center(section)[:2]) @ self.axis)
        self.sides[tips[:, 2] > frame.targets_m[0][:, 2].max() + .04] = 0.
        return motion

    def _track(self, frame: CloudFrame, row: np.ndarray, motion: _Motion) -> None:
        n = self.body.arm_dof
        progress = (frame.tick - motion.close_tick) / (motion.lift_tick - motion.close_tick)
        if progress < .72 and frame.tick % 2 == 0:
            delta = (_center(frame.targets_m[0]) - self.start_m)[:2]
            travel = np.linalg.norm(delta)
            if travel < .045:
                goal = delta * (np.clip(travel - .002, 0., .016) / max(.0001, travel))
                self.shift_m[:2] += np.clip(.25 * (goal - self.shift_m[:2]), -.0012, .0012)
        if frame.tick > .72 * motion.close_tick and progress < .6:
            lag = abs(self.previous - frame.q_rad)
            blocked = max(lag[n:].max() / .12, lag[:n].max() / .08)
            relief = .006 * np.clip((blocked - 1.) / .6, 0., 1.)
            self.shift_m[2] += np.clip(relief - self.shift_m[2], -.0002, .0006)
        elif progress >= 1.:
            self.shift_m[2] = max(0., self.shift_m[2] - .0003)
        gain = np.clip((frame.tick / motion.close_tick - .48) / .42, 0., 1.)
        translation = self.shift_m.copy()
        if self.height_m < .040:
            if .06 <= progress < .78 and not self.carried:
                pos, rot = forward_kinematics(self.chain, frame.q_rad[:n], self.body.base_pose_world)
                measured = self.pads._fk(frame.q_rad[n:], rot)[0][:, 2] + pos[2]
                clearance = np.min(measured - self.pads.radii_m) - self.floor_m
                active = measured[:self.pads.count][self.sides != 0.]
                if len(active):
                    # INVARIANT: A high fingertip can descend only as far as the lowest link's table gap.
                    above = np.median(active) - self.floor_m - .54 * self.height_m
                    spare = min(clearance - .0005, above)
                    if self.shift_m[2] > .001:
                        spare = min(-.0005, spare)
                    self.lower_m = np.clip(self.lower_m + np.clip(.20 * spare, -.0006, .00035), 0., .008)
            elif progress >= 1.:
                self.lower_m = max(0., self.lower_m - .0004)
            translation[2] -= self.lower_m
        if not self.retry and self.sides[self.pads.thumb] == 0.:
            if .16 <= progress < .52 and frame.tick % 2 == 0 and not self.carried:
                measured = frame.q_rad
                lag = np.max(abs(self.previous[n:] - measured[n:]))
                if lag < .075 and self.shift_m[2] < .001:
                    pose, axes = forward_kinematics(self.chain, np.stack((measured[:n], row[:n])), self.body.base_pose_world)
                    actual = self.pads._fk(measured[n:], axes[0])[0] + pose[0]
                    nominal = self.pads._fk(row[n:], axes[1])[0] + pose[1]
                    active = np.flatnonzero(self.sides)
                    delta = _center(frame.targets_m[0]) - self.start_m
                    if len(active) >= 3 and abs(delta[2]) < .003 and np.linalg.norm(delta[:2]) < .015:
                        goal = _lateral_drift(actual[active], nominal[active], delta, self.axis, self.columns)
                        self.lateral_m += np.clip(goal - self.lateral_m, -.0008, .0008)
            if progress >= 1.:
                self.lateral_m -= np.clip(self.lateral_m, -.00025, .00025)
            translation[:2] += self.lateral_m * np.array([-self.axis[1], self.axis[0]])
        correction = np.clip(self.shift_map @ translation, -.05, .05)
        row[:n] += gain * correction

    def _balance(self, frame: CloudFrame, row: np.ndarray, motion: _Motion) -> None:
        n = self.body.arm_dof
        progress = (frame.tick - motion.close_tick) / (motion.lift_tick - motion.close_tick)
        if progress < .30:
            return
        lag_rad = self.previous[n:] - frame.q_rad[n:]
        if not self.carried:
            rise_m = _center(frame.targets_m[0][:, 2]) - self.start_m[2]
            self.carried = bool(rise_m > .004)
        if progress < .91 and not self.carried and frame.tick % 3 == 0:
            pos, rot = forward_kinematics(self.chain, frame.q_rad[:n], self.body.base_pose_world)
            points, jac = self.pads._fk(frame.q_rad[n:], rot, jacobian=True)
            points += pos
            count = self.pads.count
            offsets = _wall_offsets(frame.targets_m[0], points[:count], self.axis, self.sides)
            step = np.zeros(self.body.hand_dof)
            for i, delta in enumerate(offsets):
                if not np.any(delta):
                    continue
                stroke = points[i] + np.linspace(0., 1., 3)[:, None] * delta
                if self.columns.penalty(stroke[:, None, :], np.array([.004])) > 0.:
                    continue
                J = jac[i]
                step += J.T @ np.linalg.solve(J @ J.T + .018**2 * np.eye(3), delta)
            step *= np.clip((.12 - abs(lag_rad)) / .07, 0., 1.)
            # INVARIANT: The linearized downward displacement cannot consume more than the spare table gap.
            step = np.clip(.40 * step, -.018, .018)
            down = -(jac[:, 2] @ step)
            clearance = points[:, 2] - self.pads.radii_m - self.floor_m + .003
            moving = down > .00001
            if moving.any():
                step *= np.clip(np.min(clearance[moving] / down[moving]), 0., 1.)
            self.trim_rad += step
        self.trim_rad = _limit_trim(self.trim_rad, lag_rad, motion.stroke, self.carried)
        row[n:] += self.trim_rad

    def _tighten(self, frame: CloudFrame, row: np.ndarray, motion: _Motion) -> None:
        n = self.body.arm_dof
        pos, rot = forward_kinematics(self.chain, frame.q_rad[:n], self.body.base_pose_world)
        xyz = frame.targets_m[0]
        if self.peak_m is None:
            self.vertical = rot[2]
        level = float(_center((xyz - pos) @ (rot @ self.vertical)))
        self.peak_m = level if self.peak_m is None else max(self.peak_m, level)
        slip = np.clip((self.peak_m - level - .002) / .008, 0., 1.)
        lag = (self.previous[n:] - frame.q_rad[n:]) * np.sign(motion.stroke)
        gain = (.13 + .26 * slip) * np.clip((.16 - lag) / .12, 0., 1.)
        extra = np.clip(gain * motion.stroke, -.14, .14)
        self.extra_rad += np.clip(extra - self.extra_rad, -.006, .006)
        row[n:] += self.extra_rad

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if self.motion is None:
            self.motion = self._start(frame)
        motion = self.motion
        row = motion.rows[frame.tick].copy()
        self._track(frame, row, motion)
        self._balance(frame, row, motion)
        if frame.tick > motion.lift_tick and (not self.retry or self.carried):
            self._tighten(frame, row, motion)
        n = self.body.arm_dof
        progress = (frame.tick - motion.close_tick) / (motion.lift_tick - motion.close_tick)
        finger_limit = .18 + .06 * np.clip(progress, 0., 1.)
        if not self.retry and self.thumb_exposed and self.sides[self.pads.thumb] and frame.tick >= motion.close_tick - 12:
            thumb = n + np.asarray(self.pads.arm.finger_paths[self.pads.thumb], dtype=int)
            lag = abs(self.previous[thumb] - frame.q_rad[thumb])
            if progress < .15 and lag.max() > .14:
                self.blocked_thumb = True
            if self.blocked_thumb and lag.max() > .12:
                row[thumb] = frame.q_rad[thumb] + np.clip(row[thumb] - frame.q_rad[thumb], -.12, .12)
        if self.retry:
            finger_limit = .14
            if progress >= 0.:
                lag = self.previous[n:] - frame.q_rad[n:]
                for path in self.pads.arm.finger_paths:
                    joints = n + np.asarray(path, dtype=int)
                    if np.any(abs(lag[list(path)]) > .12):
                        # INVARIANT: A stalled digit cannot accept additional closure through its other joints.
                        deeper = (row[joints] - self.previous[joints]) * motion.stroke[list(path)] > 0.
                        row[joints[deeper]] = self.previous[joints[deeper]]
        row[n:] = frame.q_rad[n:] + np.clip(row[n:] - frame.q_rad[n:], -finger_limit, finger_limit)
        if frame.tick > .72 * motion.close_tick:
            row[:n] = frame.q_rad[:n] + np.clip(row[:n] - frame.q_rad[:n], -.10, .10)
        step = np.clip(row - self.previous, -self.step_rad, self.step_rad)
        self.previous = np.clip(self.previous + step, *self.limits.T)
        return self.previous.copy()

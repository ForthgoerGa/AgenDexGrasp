"""Independent lateral pinches for two anonymous Shadow targets."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics,
    kinematic_tree_from_embodiment,
)

from ._motion import Arm, _finger_paths, palmar_grasp_basis
from .cloud_grasp import _plane
from .cloud_policy import CloudFrame
from .opc_t5_xhand import (
    _Attempt, _Enclosure, _NoPlan, _Recovery, _alternative, _narrow_waist, _pinch_band, _rim_edges, _short_axis,
)


_UP = np.array([0., 0., 1.])


def _bounds(points_m: np.ndarray) -> np.ndarray:
    return np.quantile(points_m, [.002, .998], axis=0)


def _centers(targets_m: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.array([_bounds(p).mean(axis=0) for p in targets_m])


def _support(env_m: np.ndarray, center_z_m: float) -> float:
    z = env_m[env_m[:, 2] <= center_z_m, 2]
    if len(z) >= 32:
        return _plane(np.sort(z))
    band = np.abs(z[:, None] - z) <= .0015
    if len(z) < 8 or band.sum(axis=1).max() < 8:
        raise _NoPlan("insufficient support surface")
    count = band.sum(axis=1)
    mode = np.argmax(np.where(count == count.max(), z, -np.inf))
    return float(np.median(z[band[mode]]))


class _Bank:
    def __init__(self, body: EmbodimentPublicSpec, initial_rad: np.ndarray) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(j) for j in self.tree.active_joint_names]
        self.limits = np.asarray(body.joint_limits_rad, dtype=float) + [1.e-4, -1.e-4]
        self.n = body.arm_dof
        self.spread_limits = self.limits[self.n:].copy()
        fingers = self.spread_limits
        spread = (fingers[:, 0] < 0.) & (fingers[:, 1] > 0.) & (np.ptp(fingers, axis=1) < 1.)
        room = (initial_rad[self.n:, None] - fingers) * [1., -1.]
        margin = np.minimum(.020, .05 * np.ptp(fingers, axis=1))
        fingers[spread] += np.clip(room, 0., margin[:, None])[spread] * [1., -1.]
        self.start = np.clip(initial_rad, *self.limits.T)
        self.arm = Arm(arm_hand_chain_from_embodiment(body), body.base_pose_world,
                       np.arange(len(self.start)), self.start, self.limits, self.n, body.hand_dof)
        speeds = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        self.step = np.array([min(speeds.get(name) or cap, cap) / 120.
                              for name, cap in zip(body.joint_names, [3.14] * self.n + [5.] * 22, strict=True)])
        edges = {j.child: j for j in body.kinematic_joints}
        names = body.joint_names[self.n:]
        neutral = self.arm.opened()
        frames = self.frames(neutral)
        tips, offsets, radii, roots, terms, ends = [], [], [], [], [], []
        for link, path in zip(body.fingertip_links, _finger_paths(body), strict=True):
            if not any(names[i][-4:-2] in ("FF", "MF", "RF", "LF") for i in path):
                continue
            tip = link
            root = link
            while link != body.palm_link:
                edge = edges[link]
                if edge.joint_type != "fixed":
                    root = link
                    terms.append((len(tips), names.index(edge.mimic_joint or edge.name), edge))
                link = edge.parent
            roots.append(frames[root][:3, 3])
            tips.append(tip)
            offset = np.zeros(3)
            radius = .0085
            if edges[tip].joint_type != "fixed":
                distal = [(np.linalg.norm(c) + r, c, r) for k, c, r in body.link_collision_spheres if k == tip]
                if distal:
                    _, center, scale = max(distal, key=lambda entry: entry[0])
                    radius = np.clip(.48 * scale, .007, .010)
                    offset = np.array(center) * np.clip(2. - radius / max(np.linalg.norm(center), .001), 1., 2.)
            else:
                offset = frames[tip][:3, :3].T @ (frames[edges[tip].parent][:3, 3] - frames[tip][:3, 3])
                offset *= radius / max(radius, np.linalg.norm(offset))
            offsets.append(offset)
            if edges[tip].joint_type == "fixed":
                ends.append(np.zeros(3))
            else:
                ends.append(offset + radius * offset / max(1.e-8, np.linalg.norm(offset)))
            radii.append(radius)
        if len(tips) != 4:
            raise ValueError("expected four calibrated Shadow fingers")
        self.tips, self.offsets, self.radii = tips, np.array(offsets), np.array(radii)
        self.ends = np.array(ends)
        row, col, self.edges = zip(*terms)
        self.row, self.col = np.array(row), np.array(col)
        self.axes = np.array([e.axis for e in self.edges], dtype=float)
        self.axes /= np.linalg.norm(self.axes, axis=1)[:, None]
        self.axes *= np.array([e.mimic_multiplier if e.mimic_joint else 1. for e in self.edges])[:, None]
        self.seed = np.clip([.42 if j[-2:] in ("J1", "J2", "J3") and j[-4:-2] != "TH" else 0.
                             for j in names], *self.limits[self.n:].T)
        open_m = self.pads(frames)
        axis = np.median(open_m - roots, axis=0)
        axis /= np.linalg.norm(axis)
        curl = np.median(self.pads(self.frames(self.seed)) - open_m, axis=0)
        curl -= axis * (curl @ axis)
        curl /= np.linalg.norm(curl)
        lateral = np.cross(axis, curl)
        self.basis = np.array([curl, lateral, axis])
        self.rank = np.argsort(open_m @ lateral)
        self.radii = self.radii[self.rank]

    def frames(self, hand_rad: np.ndarray) -> dict[str, np.ndarray]:
        poses = self.tree.link_transforms(np.r_[self.start[:self.n], hand_rad][self.order])
        inv = np.linalg.inv(poses[self.body.palm_link])
        return {k: inv @ v for k, v in poses.items()}

    def pads(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        return np.array([frames[k][:3, :3] @ offset + frames[k][:3, 3]
                         for k, offset in zip(self.tips, self.offsets, strict=True)])

    def evaluate(self, hand_rad: np.ndarray, rotation: np.ndarray, *,
                 distal: bool = False) -> tuple[np.ndarray, np.ndarray]:
        frames = self.frames(hand_rad)
        pads = self.pads(frames)
        if distal:
            pads = np.array([frames[k][:3, 3] + frames[k][:3, :3] @ d
                             for k, d in zip(self.tips, self.ends, strict=True)])
        axes = np.array([frames[e.child][:3, :3] @ u for e, u in zip(self.edges, self.axes, strict=True)])
        origins = np.array([frames[e.child][:3, 3] for e in self.edges])
        jac = np.zeros((4, self.body.hand_dof, 3))
        np.add.at(jac, (self.row, self.col), np.cross(axes, pads[self.row] - origins) @ rotation.T)
        return pads[self.rank] @ rotation.T, jac[self.rank].transpose(0, 2, 1)


@dataclass(frozen=True)
class _Grip:
    center_m: np.ndarray
    palm_m: np.ndarray
    rotation: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    lanes: np.ndarray
    inward: np.ndarray
    sensitivity: np.ndarray
    clearance_m: float
    score: float
    lead: np.ndarray
    independent: bool


def _section(points: np.ndarray, strength: float) -> np.ndarray:
    best = np.inf
    basis = np.eye(3)
    for angle in np.linspace(-.68, .68, 13) * strength:
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s, 0.], [s, c, 0.], _UP])
        local = points @ axes
        lo, hi = _bounds(local)
        width = hi[1] - lo[1]
        cost = width + .20 * abs(s) * (width + .017) + .004 * abs(angle)
        if cost < best:
            best, basis = cost, axes
    return basis


def _fit(bank: _Bank, clouds: list[np.ndarray], center: np.ndarray, layout: np.ndarray,
         adjacent: bool) -> _Grip:
    local = [(p - center) @ layout for p in clouds]
    bounds = np.array([_bounds(p) for p in local])
    mid = bounds.mean(axis=1)
    lanes = np.repeat(np.argsort(mid[:, 1]), 2) if adjacent else np.tile(np.argsort(-mid[:, 0]), 2)
    side = np.array([-1., 1., -1., 1.] if adjacent else [-1., -1., 1., 1.])
    opened, closed = np.empty((4, 3)), np.empty((4, 3))
    sensitivity = np.zeros(2)
    radius = float(np.median(bank.radii))
    thin = np.clip((2.5 * radius - bounds[:, 1, 2]) / radius, 0., 1.)
    widths = np.ptp(bounds[:, :, 1], axis=1)
    asymmetry = np.clip((1. - widths / max(1.e-6, widths.max()) - .25) / .40, 0., 1.)
    shallow = np.clip((3. * radius - bounds[:, 1, 2]) / (1.8 * radius), 0., 1.)
    depths = np.ptp(bounds[:, :, 0], axis=1)
    separation_m = abs(mid[0, 0] - mid[1, 0]) - .5 * depths.sum()
    clearance_m = radius if (widths > depths).all() and not thin.any() else 2. * radius
    independent = not adjacent and separation_m > clearance_m and widths.min() > 4. * radius
    alignment = np.maximum(shallow, .42 * asymmetry)[lanes]
    heights = np.maximum(bounds[:, 1, 2], .001)
    split = float(np.clip((heights.max() / heights.min() - 1.70) / .45, 0., 1.))
    low_lane = int(np.argmin(heights))
    if widths[low_lane] > 6. * radius:
        split = max(split, float(np.clip((heights.max() / heights.min() - 1.35) / .35, 0., 1.)))
    lead = np.zeros(len(bank.seed))
    inward = np.zeros((4, 3))
    waist = not adjacent and _narrow_waist(tuple(local), bounds, radius)
    bands = [_pinch_band(p, radius) for p in local] if waist else []
    axes = [_section(p, split) if split and not waist else np.eye(3) for p in local]
    flat = bool((thin == 1.).all())
    if not adjacent and not flat and not waist and not independent:
        for points, width_m in zip(local, widths, strict=True):
            normal = _short_axis(points, np.array([0., 1., 0.]))
            if abs(normal[0]) * width_m > 2. * radius and np.ptp(_bounds(points @ normal)) < 2. * radius:
                independent = True
                break
    if flat and not waist:
        for i, p in enumerate(local):
            normal = _short_axis(p, np.array([0., 1., 0.]))
            basis = np.column_stack((np.cross(normal, _UP), normal, _UP))
            limits = _bounds(p @ basis)
            opening = limits[:, 1] + np.array([-1., 1.]) * 1.5 * radius
            tips = limits[:, 0].mean() * basis[:, 0] + opening[:, None] * normal
            gap_m = np.linalg.norm(tips[:, None, :2] - local[1 - i][:, :2], axis=2).min()
            if gap_m > radius:
                axes[i] = basis
    mixed = split > 0. and thin.any() and not flat and not waist and separation_m > 0.
    constrained = np.zeros(2, dtype=bool)
    if mixed:
        seam_m = .5 * mid[:, 0].sum()
        for i, basis in enumerate(axes):
            limits = _bounds(local[i] @ basis)
            edges = limits[:, 1] + np.array([-1., 1.]) * 2. * radius
            tips = basis[:, 0] * limits[:, 0].mean() + edges[:, None] * basis[:, 1]
            if np.min((tips[:, 0] - seam_m) * np.sign(mid[i, 0] - seam_m)) < radius:
                axes[i] = np.eye(3)
                constrained[i] = True
    for i, (obj, sign) in enumerate(zip(lanes, side, strict=True)):
        basis = axes[obj]
        p = local[obj] @ basis
        limits = _bounds(p) if split or flat else bounds[obj]
        x = limits[:, 0].mean()
        top = bounds[obj, 1, 2]
        lower = obj == low_lane
        if split:
            columns = bank.col[bank.row == bank.rank[i]]
            lead[columns] = split * (.22 if lower else -.16)
        depth = .39 + split * (-.11 if lower else .13)
        z = np.clip(depth * top, bank.radii[i] + .0018 - .0012 * thin[obj], .048)
        band = (abs(p[:, 0] - x) < .009) & (abs(p[:, 2] - z) < .013)
        edges = _bounds(p[band])[:, 1] if band.sum() >= 12 else limits[:, 1]
        if bands:
            x, z, edges = bands[obj]
        elif split and not thin[obj]:
            strip = p[band & (abs(p[:, 0] - x) < radius / 3.)]
            if len(strip) >= 12 and np.ptp(_bounds(strip)[:, 1]) < .5 * np.ptp(edges):
                x, z, edges = _pinch_band(p, radius)
        if thin[obj] and not bands:
            edges = _rim_edges(p, x, z, bank.radii[i], edges)
        edge = edges[int(sign > 0)]
        width = np.ptp(edges)
        narrow = np.clip((2.65 * radius - width) / radius, 0., 1.)
        short = np.clip((2.65 * radius - np.ptp(bounds[obj, :, 0])) / radius, 0., 1.)
        sensitivity[obj] = max(sensitivity[obj], thin[obj], narrow, short)
        preload = np.clip((.28 + .13 * narrow) * width, .004, .009)
        margin = .005 + .002 * thin[obj] + split * (.004 if not lower else -.001)
        edge_open = sign * limits[int(sign > 0), 1]
        if waist:
            margin = .008
            preload = min(.010, .38 * width)
        elif flat:
            preload = min(preload, .75 * radius, .35 * width)
            if abs(basis[0, 1]) > 1.e-6:
                margin = min(margin, .5 * radius)
        elif not adjacent and not independent:
            neighbor = local[1 - obj] @ basis
            reach_m = 1.5 * radius if constrained[obj] else .035
            nearby = neighbor[(abs(neighbor[:, 0] - x) < reach_m) & (neighbor[:, 2] > z - radius)]
            if len(nearby) >= 8:
                edge_open = max(edge_open, np.quantile(sign * nearby[:, 1], .998))
            margin += .002
        opened[i] = basis @ [x, sign * (edge_open + bank.radii[i] + margin), z]
        closed[i] = basis @ [x, edge + sign * (bank.radii[i] - preload), z]
        inward[i] = -sign * basis[:, 1]
    n = len(bank.seed)
    basis = palmar_grasp_basis(0., 29.) @ bank.basis
    palm = (opened - bank.evaluate(bank.seed, basis)[0]).mean(axis=0)
    q = np.r_[bank.seed, bank.seed, palm / .06, np.zeros(3)]
    ref = q.copy()
    low, high = bank.limits[bank.n:].T
    low = np.r_[low, low, -4., -2., .5, -.45, -.69, -.58]
    high = np.r_[high, high, 4., 2., 5., .45, .45, .58]
    reg = np.r_[np.full(2 * n, .003), .003, .003, .007, .014, .014, .011]
    best = np.inf
    for _ in range(26):
        roll, pitch, yaw = q[-3:]
        c, s = np.cos([roll, yaw]), np.sin([roll, yaw])
        turn = np.array([[c[1], -s[1], 0.], [s[1], c[1], 0.], _UP])
        tilt = np.array([[1., 0., 0.], [0., c[0], -s[0]], [0., s[0], c[0]]])
        rot = turn @ tilt @ palmar_grasp_basis(0., 29. + np.rad2deg(pitch)) @ bank.basis
        axes = np.array([turn[:, 0], (turn @ tilt)[:, 1], _UP])
        residuals, derivatives = [reg * (q - ref)], [np.diag(reg)]
        for i, goal in enumerate((opened, closed)):
            hand = slice(i * n, (i + 1) * n)
            tips, jac = bank.evaluate(q[hand], rot)
            deriv = np.zeros((4, 3, len(q)))
            deriv[:, :, hand] = jac
            deriv[:, :, -6:-3] = .06 * np.eye(3)
            deriv[:, :, -3:] = np.cross(axes, tips[:, None]).transpose(0, 2, 1)
            weight = np.array([.86, 1.5, 1.25])
            residuals.append(((tips + q[-6:-3] * .06 - goal) * weight).ravel())
            derivatives.append((deriv * weight[:, None]).reshape(12, -1))
            if alignment.any():
                ends, end_jac = bank.evaluate(q[hand], rot, distal=True)
                offset = ends - tips
                slope = np.zeros_like(deriv)
                slope[:, :, hand] = end_jac - jac
                slope[:, :, -3:] = np.cross(axes, offset[:, None]).transpose(0, 2, 1)
                aim = (.16 * inward - .987 * _UP) * bank.radii[:, None]
                strength = (.25 if i == 0 else .80) * alignment
                residuals.append(((offset - aim) * strength[:, None]).ravel())
                derivatives.append((slope * strength[:, None, None]).reshape(12, -1))
        err, mat = np.concatenate(residuals), np.vstack(derivatives)
        if err @ err < best:
            best = float(err @ err)
            solution, rotation = q.copy(), rot
        h = mat.T @ mat + .007 ** 2 * np.eye(len(q))
        g = mat.T @ err
        free, step = np.ones(len(q), bool), np.zeros_like(q)
        for _ in range(5):
            step[free] = np.linalg.solve(h[np.ix_(free, free)], -g[free] - h[free][:, ~free] @ step[~free])
            hit = free & ((q + step < low) | (q + step > high))
            if not hit.any():
                break
            step[hit] = (np.clip(q + step, low, high) - q)[hit]
            free[hit] = False
        q = np.clip(q + step / max(1., abs(step).max() / .22), low, high)
        if np.max(abs(step)) < .0003:
            break
    palm = solution[-6:-3] * .06
    clearance = .0017 - .0012 * thin.max()
    return _Grip(center, center + layout @ palm, layout @ rotation, solution[:n], solution[n:2*n],
                 lanes, inward @ layout.T, sensitivity, float(clearance), float(np.sqrt(best)), lead, independent)


def _timed(parts: list[np.ndarray], step: np.ndarray, settle: int, independent: bool) -> tuple[np.ndarray, int]:
    path = np.vstack([parts[0][:1]] + [p[1:] for p in parts])
    durations = (abs(np.diff(path, axis=0)) / step).max(axis=1)
    extra = 354. - durations.sum()
    if extra < 0.:
        raise ValueError("trajectory exceeds calibrated joint speeds")
    settle = min(settle, int(.20 * extra))
    extra -= settle
    weights = [.26, .23, .21, .30] if independent else [.29, .26, .18, .27]
    durations += extra * np.concatenate([np.full(len(p)-1, w / (len(p)-1))
                                         for p, w in zip(parts, weights, strict=True)])
    edges = np.r_[0., np.cumsum(durations)]
    if settle:
        cut = len(path) - len(parts[-1])
        edges[cut+1:] += settle
        edges = np.insert(edges, cut + 1, edges[cut] + settle)
        path = np.insert(path, cut + 1, path[cut], axis=0)
    lift = int(np.ceil(edges[-len(parts[-1])]))
    out = np.column_stack([np.interp(np.arange(1, 482), edges, joint) for joint in path.T])
    return out, lift


def _segment(waypoints: list[np.ndarray]) -> np.ndarray:
    t = np.linspace(0., 1., 81)
    u = t ** 3 * (10. - 15. * t + 6. * t ** 2)
    knots = np.linspace(0., 1., len(waypoints))
    return np.column_stack([np.interp(u, knots, v) for v in np.array(waypoints).T])


def _path(bank: _Bank, grip: _Grip) -> tuple[np.ndarray, int]:
    arm, rot = bank.arm, grip.rotation
    q, err = arm.solve(grip.palm_m, rot)
    if err > .004:
        raise ValueError("unreachable contact")

    def height(z_m: float, seed: np.ndarray) -> np.ndarray:
        goal = grip.palm_m + _UP * z_m
        q_rad = inverse_kinematics(arm.chain, seed, goal, rot, arm.base, max_iters=30,
                                   joint_limits_rad=bank.limits[:bank.n])
        pos, mat = forward_kinematics(arm.chain, q_rad, arm.base)
        if np.linalg.norm(pos - goal) + .2 * np.linalg.norm(mat - rot) > (.003 if z_m < .05 else .013):
            raise ValueError("unreachable vertical path")
        return q_rad

    close = []
    for alpha in np.linspace(0., 1., 5):
        fraction = alpha + 4. * alpha * (1. - alpha) * grip.lead
        hand = grip.opened + fraction * (grip.closed - grip.opened)
        pads = bank.evaluate(hand, rot)[0]
        gap = grip.palm_m[2] - grip.center_m[2] + np.min(pads[:, 2] - bank.radii)
        offset = max(0., grip.clearance_m + .003 * (1. - alpha) ** 3 - gap)
        close.append(np.r_[height(offset, q), hand])
    descend = [close[0]]
    for dz in (.036, .074, .112):
        descend.append(np.r_[height(dz, descend[-1][:bank.n]), grip.opened])
    lift = [close[-1]]
    for dz in (.038, .076, .114, .152):
        lift.append(np.r_[height(dz, lift[-1][:bank.n]), grip.closed])
    settle = max(0 if grip.independent else 6, round(12 * grip.sensitivity.max()))
    return _timed([_segment([bank.start, descend[-1]]), _segment(descend[::-1]),
                   _segment(close), _segment(lift)], bank.step, settle, grip.independent)


def _clear(bank: _Bank, rows: np.ndarray, blockers: np.ndarray, floor_m: float) -> bool:
    for row in rows[:355:6]:
        frames = bank.tree.link_transforms(row[bank.order], bank.body.base_pose_world)
        palm = frames[bank.body.palm_link]
        pads = bank.pads(frames)[bank.rank]
        if min(pads[:, 2] - bank.radii) < floor_m - .0005 or palm[2, 3] < floor_m + .035:
            return False
        if len(blockers):
            points = [*pads, palm[:3, 3]]
            radii = [*bank.radii, .043]
            for link, center, radius in bank.body.link_collision_spheres:
                points.append(frames[link][:3, :3] @ center + frames[link][:3, 3])
                radii.append(radius)
            delta = np.maximum(blockers[0] - points, np.array(points) - blockers[1]).clip(min=0.)
            if np.any(np.linalg.norm(delta, axis=1) < np.array(radii) + .003):
                return False
    return True


def _plan(bank: _Bank, frame: CloudFrame) -> tuple[_Grip, np.ndarray, int]:
    clouds = list(frame.targets_m)
    centers = _centers(frame.targets_m)
    center = centers.mean(axis=0)
    env = frame.environment_m
    floor = _support(env, center[2])
    center[2] = floor
    above = env[env[:, 2] > floor + .004]
    obstacle = np.array([above.min(0), above.max(0)]) if len(above) else np.empty((0, 3))
    axis = centers[1] - centers[0]
    axis[2] = 0.
    if np.linalg.norm(axis) < .012:
        raise _NoPlan("insufficient room for independent finger pairs")
    axis /= np.linalg.norm(axis)
    grips = []
    if tuple(axis[:2]) < (0., 0.):
        axis = -axis
    for x in (axis, -axis, np.cross(axis, _UP), np.cross(_UP, axis)):
        adjacent = abs(x @ axis) < .5
        layout = np.column_stack((x, np.cross(_UP, x), _UP))
        if adjacent:
            a, b = sorted((_bounds(p @ layout[:, 1]) for p in clouds), key=lambda w: w[0])
            if b[0] - a[1] < .038:
                continue
        grips.append(_fit(bank, clouds, center, layout, adjacent))
    options = []
    for grip in sorted(grips, key=lambda g: g.score):
        try:
            rows, lift = _path(bank, grip)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if _clear(bank, rows, obstacle, floor):
            cost = grip.score + .002 * np.max(np.abs(rows[:, :bank.n] - bank.start[:bank.n]))
            options.append((cost, grip, rows, lift))
    if not options:
        for yaw in (.22, -.22, .45, -.45):
            direction = np.cos(yaw) * axis + np.sin(yaw) * np.cross(_UP, axis)
            for x in (direction, -direction):
                layout = np.column_stack((x, np.cross(_UP, x), _UP))
                grip = _fit(bank, clouds, center, layout, False)
                try:
                    rows, lift = _path(bank, grip)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if _clear(bank, rows, obstacle, floor):
                    return grip, rows, lift
        raise _NoPlan("no clear reachable double pinch")
    _, grip, rows, lift = min(options, key=lambda o: o[0])
    return grip, rows, lift


class Candidate(_Attempt):
    """Retain pressure on each lateral pair according to its own measured lag and slip."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 22:
            raise ValueError("T5 Shadow requires one calibrated 22-DOF hand")
        super().__init__(bodies[0])
        self.enclosure: _Enclosure | None = None
        self.bias = np.zeros(22)
        self.shift = np.zeros((2, 3))
        self.reach_m = np.zeros((4, 3))
        self.follow_m = np.zeros((4, 3))
        self.reference: np.ndarray | None = None
        self.stalled: int | None = None
        self.rescue_m = np.zeros((4, 3))
        self.rescue_rad = np.zeros(22)
        self.acquire_rad = np.zeros(22)
        self.acquire_m = np.zeros((4, 3))
        self.wrist_offset_m = np.zeros(3)

    def _center_wrist(self, frame: CloudFrame, row: np.ndarray) -> None:
        bank, grip = self.bank, self.grip
        arm = bank.arm
        if frame.tick < self.lift - 18:
            joints = np.stack((self.rows[frame.tick - 1, :bank.n], frame.q_rad[:bank.n]))
            positions, rotations = forward_kinematics(arm.chain, joints, arm.base)
            center = self.target.mean(0) @ grip.rotation
            planned, measured = positions + rotations @ center
            error_m = planned - measured
            error_m[2] = 0.
            normal = grip.inward[0]
            miss_m = np.hypot(error_m @ normal, .5 * error_m @ np.cross(normal, _UP))
            if not self.wrist_offset_m.any() and miss_m <= 1.25 * np.median(bank.radii):
                return
            offset = self.wrist_offset_m + .15 * error_m
            self.wrist_offset_m = offset * min(1., self.travel_m / max(.001, np.linalg.norm(offset)))
        if not self.wrist_offset_m.any():
            return
        pos, rot = forward_kinematics(arm.chain, row[:bank.n], arm.base)
        weight = np.clip((self.lift + 48 - frame.tick) / 40., 0., 1.)
        goal = pos + weight * self.wrist_offset_m
        row[:bank.n] = inverse_kinematics(arm.chain, row[:bank.n], goal, rot, arm.base,
                                         max_iters=8, joint_limits_rad=bank.limits[:bank.n])

    def _acquire(self, frame: CloudFrame) -> None:
        bank, grip = self.bank, self.grip
        measured = np.clip(frame.q_rad, *bank.limits.T)
        frames = bank.tree.link_transforms(measured[bank.order], bank.body.base_pose_world)
        palm = frames[bank.body.palm_link]
        pads = bank.pads(frames)[bank.rank]
        clouds = frame.targets_m
        local = (_centers(clouds) - palm[:3, 3]) @ palm[:3, :3]
        if np.sum((local[::-1] - self.initial) ** 2) < np.sum((local - self.initial) ** 2):
            local, clouds = local[::-1], clouds[::-1]
        drift = (local - self.initial) @ grip.rotation.T
        lag = self.inward_jac @ (self.previous[bank.n:] - measured[bank.n:])
        for lane in (0, 1):
            pair = np.flatnonzero(grip.lanes == lane)
            inward = grip.inward[pair]
            across = np.cross(inward[0], _UP)
            slide = drift[lane] @ across
            if np.sum(np.maximum(lag[pair], 0.)) > .012:
                continue
            offsets = clouds[lane][None] - pads[pair, None]
            dist2 = np.sum(offsets ** 2, axis=2)
            gap = np.sqrt(dist2.min(axis=1)) - bank.radii[pair]
            rays = np.array([np.median(d[r <= r.min() + .006 ** 2], axis=0)
                             for d, r in zip(offsets, dist2, strict=True)])
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), .001)
            alignment = np.mean(rays @ across) * np.sign(slide)
            if rays[0] @ rays[1] < -.55 or gap.min() > .014:
                continue
            displaced = abs(slide) > .009 and alignment > .22
            above = np.mean(rays[:, 2]) < -.55 and np.min(rays[:, 2]) < -.65
            if not (displaced or above):
                continue
            shift = np.sign(slide) * np.clip(.70 * (abs(slide) - .004), 0., .007) if displaced else 0.
            preload = np.clip(.003 + gap - lag[pair], .0005, .006)
            desired = shift * across + preload[:, None] * inward
            length = np.linalg.norm(desired, axis=1)
            desired *= np.minimum(1., self.travel_m / length)[:, None]
            self.acquire_m[pair] += .25 * (desired - self.acquire_m[pair])

    def _seat(self, pads_m: np.ndarray, toward: np.ndarray, gap_m: np.ndarray,
              lag_m: np.ndarray, reach_m: np.ndarray) -> None:
        grip = self.grip
        directions = toward / np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), .001)
        for lane in (0, 1):
            pair = np.flatnonzero(grip.lanes == lane)
            gap = gap_m[pair]
            lag = lag_m[pair]
            if gap.min() > .008 or gap.max() > .013 or (lag.min() > .004 and lag.sum() > .011):
                continue
            inward = grip.inward[pair]
            rays = directions[pair]
            alignment = np.sum(rays * inward, axis=1).min()
            agreement = rays[0] @ rays[1]
            if grip.sensitivity[lane] < 1. and gap.min() > .5 * self.bank.radii[pair].max() and alignment > .05:
                across = np.cross(inward[0], _UP)
                shift = np.clip(np.mean(toward[pair] @ across), -.006, .006)
                move = inward * np.clip(gap - lag, 0., .006)[:, None] + shift * across
                length = np.maximum(.001, np.linalg.norm(move, axis=1))
                reach_m[pair] = move * np.minimum(1., self.travel_m / length)[:, None]
                continue
            if agreement < -.35 or not .05 < alignment < .75:
                continue
            across = np.cross(inward[0], _UP)
            drift = rays.mean(axis=0)
            shift = across * np.clip(.015 * (drift @ across), -.007, .007)
            preload = np.clip(.004 + gap - .5 * lag, .001, .006)
            adjust = shift + preload[:, None] * inward
            target_z = grip.palm_m[2] + self.target[pair, 2]
            clearance = np.minimum(pads_m[pair, 2], target_z) - self.bank.radii[pair] - grip.center_m[2]
            adjust[:, 2] = -np.minimum(np.clip(-.010 * drift[2], 0., .005),
                                      np.maximum(clearance - .0015, 0.))
            strength = np.clip((agreement + .35) / .45, 0., 1.) * np.clip((.75 - alignment) / .20, 0., 1.)
            length = np.maximum(np.linalg.norm(adjust, axis=1), .001)
            limited = adjust * np.minimum(1., self.travel_m / length)[:, None]
            reach_m[pair] += strength * (limited - reach_m[pair])

    def _balance(self, frame: CloudFrame, row: np.ndarray) -> None:
        bank, grip = self.bank, self.grip
        measured = np.clip(frame.q_rad, *bank.limits.T)
        frames = bank.tree.link_transforms(measured[bank.order], bank.body.base_pose_world)
        pads = bank.pads(frames)[bank.rank]
        clouds = frame.targets_m
        centers = _centers(clouds)
        if np.sum((centers[::-1] - self.centers_m) ** 2) < np.sum((centers - self.centers_m) ** 2):
            clouds = clouds[::-1]
        offsets = [clouds[lane] - pad for lane, pad in zip(grip.lanes, pads, strict=True)]
        squares = [np.sum(delta ** 2, axis=1) for delta in offsets]
        distances = np.array([dist2.min() for dist2 in squares])
        gap = np.sqrt(distances) - bank.radii
        desired = np.zeros_like(pads)
        for lane in (0, 1):
            left, right = np.flatnonzero(grip.lanes == lane)
            far, near = (left, right) if gap[left] > gap[right] else (right, left)
            if gap[near] > .004 or gap[far] > .016:
                continue
            missing = gap[far] - max(0., gap[near]) - .0035
            if missing <= 0.:
                continue
            delta = offsets[far]
            dist2 = squares[far]
            toward = np.median(delta[dist2 <= dist2.min() + .006 ** 2], axis=0)
            inward = grip.inward[far]
            if toward @ inward < .002:
                continue
            across = np.cross(inward, _UP)
            direction = inward + .6 * np.clip((toward @ across) / (toward @ inward), -1., 1.) * across
            length = min(self.travel_m, 2. * missing)
            desired[far] = direction * (length / np.linalg.norm(direction))
            above = pads[far, 2] - grip.center_m[2] - bank.radii[far]
            desired[far, 2] = -min(.4 * length, max(0., above - .002))
        rays = np.array([np.median(delta[dist2 <= minimum + .004 ** 2], axis=0)
                         for delta, dist2, minimum in zip(offsets, squares, distances, strict=True)])
        lag = self.inward_jac @ (self.previous[bank.n:] - measured[bank.n:])
        self._seat(pads, rays, gap, lag, desired)
        if self.wrist_offset_m.any():
            for lane, cloud in enumerate(clouds):
                pair = grip.lanes == lane
                if gap[pair].min() > .008 or lag[pair].max() > .010:
                    continue
                height_m = np.quantile(cloud[:, 2], .995) - grip.center_m[2]
                depth_m = np.maximum(.28 * height_m, bank.radii[pair] + .0015)
                clearance_m = np.minimum(pads[pair, 2], grip.palm_m[2] + self.target[pair, 2]) - grip.center_m[2]
                desired[pair, 2] = np.minimum(desired[pair, 2], np.clip(depth_m - clearance_m, -.004, 0.))
                preload_m = np.clip(.004 + gap[pair] - lag[pair], 0., .005)
                inward = grip.inward[pair]
                existing_m = np.sum(desired[pair] * inward, axis=1)
                desired[pair] += np.maximum(0., preload_m - existing_m)[:, None] * inward
            length_m = np.maximum(.001, np.linalg.norm(desired, axis=1))
            desired *= np.minimum(1., self.travel_m / length_m)[:, None]
        self.reach_m += .25 * (desired - self.reach_m)
        if np.any(self.reach_m):
            correction = self.projection @ self.reach_m.ravel()
            delta_rad = np.clip(correction, *self.bias_limits) - self.bias
            self.bias += np.clip(.25 * delta_rad, -self.bias_step, self.bias_step)
            row[bank.n:] += self.bias

    def _follow(self, lag: np.ndarray, drop_m: np.ndarray, pads: np.ndarray,
                clouds: tuple[np.ndarray, ...]) -> None:
        grip = self.grip
        deflection = np.bincount(grip.lanes, weights=np.clip(lag, 0., .009))
        weak = int(np.argmin(deflection))
        strong = 1 - weak
        contrast = np.clip((deflection[strong] - deflection[weak] - .003) / .005, 0., 1.)
        if not contrast or deflection[weak] > .008 or deflection[strong] < .007:
            return
        pair = np.flatnonzero(grip.lanes == weak)
        delta = clouds[weak][None] - pads[pair, None]
        gaps = np.sqrt(np.min(np.sum(delta ** 2, axis=2), axis=1)) - self.bank.radii[pair]
        if np.min(gaps) > .005 or np.max(gaps) > .015:
            return
        slip = np.clip((drop_m[weak] - max(.0, drop_m[strong]) - .0007) / .0025, 0., 1.)
        separation = np.clip((np.max(gaps) - .004) / .005, 0., 1.)
        strength = contrast * max(slip, separation)
        if not strength:
            return
        top = float(np.quantile(clouds[weak][:, 2], .995))
        clearance = pads[pair, 2] - self.bank.radii[pair] - grip.center_m[2]
        descent = np.clip(pads[pair, 2] - grip.center_m[2] - .40 * (top - grip.center_m[2]), 0., .005)
        travel = np.minimum(self.travel_m, np.clip(.003 + gaps, .002, .006))
        desired = grip.inward[pair] * travel[:, None]
        desired[:, 2] = -np.minimum(descent, np.clip(clearance - .002, 0., self.travel_m))
        self.follow_m[pair] += .25 * (strength * desired - self.follow_m[pair])

    def _recover(self, bottom_m: np.ndarray, pads_m: np.ndarray, measured_rad: np.ndarray,
                 clouds: tuple[np.ndarray, ...]) -> None:
        grip, bank = self.grip, self.bank
        rise = bottom_m - self.initial_bottom_m
        weak = int(np.argmin(rise))
        if self.stalled is not None and self.stalled != weak:
            return
        deficit = rise[1 - weak] - max(0., rise[weak])
        if deficit <= .002 or bottom_m[weak] > grip.center_m[2] + .006:
            return
        pair = np.flatnonzero(grip.lanes == weak)
        lag = self.inward_jac[pair] @ (self.previous[bank.n:] - measured_rad[bank.n:])
        if lag.sum() >= .005:
            if rise[weak] > .0015 or rise[1 - weak] < .0025:
                return
        elif rise[weak] > .0035:
            return
        delta = clouds[weak][None] - pads_m[pair, None]
        gaps = np.sqrt(np.min(np.sum(delta ** 2, axis=2), axis=1)) - bank.radii[pair]
        if gaps.min() > .008 or gaps.max() > .018:
            return
        self.stalled = weak
        severity = np.clip((deficit - .0015) / .0025, 0., 1.)
        clearance = pads_m[pair, 2] - bank.radii[pair] - grip.center_m[2]
        correction = grip.inward[pair] * np.clip(.003 + gaps, .002, .006)[:, None]
        correction[:, 2] = -np.minimum(np.clip(clearance - .002, 0., .006), deficit)
        length = np.maximum(np.linalg.norm(correction, axis=1), .001)
        correction *= np.minimum(1., self.travel_m / length)[:, None]
        self.rescue_m[pair] += .45 * (severity * correction - self.rescue_m[pair])

    def _project(self, desired: np.ndarray, correction_m: np.ndarray | None = None) -> np.ndarray:
        low, high = self.bias_limits - desired
        delta = np.zeros_like(desired)
        correction = self.rescue_m if correction_m is None else correction_m
        for pad in np.flatnonzero(np.any(correction, axis=1)):
            cols = np.unique(self.bank.col[self.bank.row == self.bank.rank[pad]])
            weight = np.array([1., 1., 4.]) if correction_m is not None else np.ones(3)
            mat = self.jac[pad][:, cols] * weight[:, None]
            step = np.zeros(len(cols))
            free = np.ones(len(cols), dtype=bool)
            for _ in cols:
                jac = mat[:, free]
                goal = correction[pad] * weight - mat[:, ~free] @ step[~free]
                step[free] = jac.T @ np.linalg.solve(jac @ jac.T + .00008 * np.eye(3), goal)
                violation = step - np.clip(step, low[cols], high[cols])
                if not np.any(violation):
                    break
                blocked = np.argmax(abs(violation))
                step[blocked] = np.clip(step[blocked], low[cols][blocked], high[cols][blocked])
                free[blocked] = False
            step = np.clip(step, low[cols], high[cols])
            displacement = (mat @ step) / weight
            if correction_m is not None:
                clearance = self.grip.palm_m[2] + self.target[pad, 2] - self.grip.center_m[2] - self.bank.radii[pad]
                step *= np.clip((clearance - .0006) / max(.0001, -displacement[2]), 0., 1.)
            if displacement @ self.grip.inward[pad] >= 0. and displacement[2] <= .0005:
                delta[cols] = step
        return delta

    def _command(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self.bank = _Bank(self.body, frame.q_rad)
            self.enclosure = _alternative(self.body, frame, self.retry, reserve_rad=.025)
        if self.enclosure is not None:
            return self.enclosure(frame)
        if frame.tick == 0:
            self.grip, self.rows, self.lift = _plan(self.bank, frame)
            self.finger = np.zeros(22, dtype=int)
            self.finger[self.bank.col] = np.argsort(self.bank.rank)[self.bank.row]
            fingers = self.bank.limits[self.bank.n:]
            safe = self.bank.spread_limits
            saturated = self.grip.closed != np.clip(self.grip.closed, *safe.T)
            if np.unique(self.grip.lanes[self.finger[saturated]]).size == 2:
                fingers[:] = safe
                self.grip, self.rows, self.lift = _plan(self.bank, frame)
            self.previous = self.bank.start
            self.centers_m = _centers(frame.targets_m)
            self.initial = (self.centers_m - self.grip.palm_m) @ self.grip.rotation
            self.target, jac = self.bank.evaluate(self.grip.closed, self.grip.rotation)
            self.jac = jac
            travel = self.bank.limits[self.bank.n:] - self.grip.closed[:, None]
            self.bias_limits = np.clip(travel, -.095, .095).T
            self.bias_step = np.minimum(.004, self.bank.step[self.bank.n:])
            mat = jac.reshape(-1, 22)
            self.inward_jac = np.einsum("ij,ijk->ik", self.grip.inward, jac)
            self.projection = np.linalg.solve(mat.T @ mat + .00016 * np.eye(22), mat.T)
            env = frame.environment_m
            raised = env[env[:, 2] > self.grip.center_m[2] + .004]
            self.travel_m = .008
            if len(raised):
                bounds = np.vstack((raised.min(0), raised.max(0)))
                for hand in (self.grip.opened, self.grip.closed):
                    xyz = self.grip.palm_m + self.bank.evaluate(hand, self.grip.rotation)[0]
                    distances = np.linalg.norm(np.clip(xyz, *bounds) - xyz, axis=1)
                    margin = np.min(distances - self.bank.radii) - .006
                    self.travel_m = min(self.travel_m, max(0., float(margin)))
            bank = self.bank
            wrist_m, _ = forward_kinematics(bank.arm.chain, self.rows[self.lift:, :7], bank.arm.base)
            opening = np.linalg.norm(self.rows[:self.lift, bank.n:] - self.grip.opened, axis=1)
            closing = self.lift - 1 - int(np.argmin(opening[::-1]))
            self.recovery = _Recovery(frame, self.rows, closing, self.lift, bank.step, bank.limits, wrist_m[:, 2])
        if self.recovery.active(frame):
            return self.recovery.advance(frame)
        bank = self.bank
        row = self.rows[frame.tick].copy()
        if self.lift - 66 <= frame.tick < self.lift + 48:
            self._center_wrist(frame, row)
        if self.lift - 52 <= frame.tick < self.lift - 18:
            self._acquire(frame)
        if self.lift - 18 <= frame.tick < self.lift:
            self._balance(frame, row)
        if frame.tick >= self.lift:
            grip = self.grip
            measured = np.clip(frame.q_rad, *bank.limits.T)
            frames = bank.tree.link_transforms(measured[bank.order], bank.body.base_pose_world)
            transform = frames[bank.body.palm_link]
            palm, rot = transform[:3, 3], transform[:3, :3]
            clouds = frame.targets_m
            centers = _centers(clouds)
            local = (centers - palm) @ rot
            reference = self.initial if self.reference is None else self.reference
            if np.sum((local[::-1] - reference) ** 2) < np.sum((local - reference) ** 2):
                local = local[::-1]
                clouds = clouds[::-1]
            if self.reference is None:
                self.reference = local
                self.lift_z_m = palm[2]
                self.initial_bottom_m = np.array([np.quantile(p[:, 2], .03) for p in clouds])
            drop_m = (self.reference - local) @ rot[2]
            slip = np.clip((drop_m - .002) / .005, 0., 1.)
            pads = bank.pads(frames)[bank.rank]
            actual = (pads - palm) @ rot @ grip.rotation.T
            lag = np.sum((self.target - actual) * grip.inward, axis=1)
            if frame.tick < self.lift + 35 and palm[2] < self.lift_z_m + .012:
                self._follow(lag, drop_m, pads, clouds)
            if .001 < palm[2] - self.lift_z_m < .022:
                bottom_m = np.array([np.quantile(p[:, 2], .03) for p in clouds])
                self._recover(bottom_m, pads, measured, clouds)
            preload = .004 + .0015 * np.clip(1. - lag / .006, 0., 1.)
            if self.wrist_offset_m.any():
                preload += .002 * np.clip(1. - lag / .009, 0., 1.)
            extra = np.clip(.0025 + preload * slip[grip.lanes] - .42 * lag, -.003, .007)
            if grip.sensitivity.any():
                drift = (local - self.initial) @ grip.rotation.T
                drift[:, 2] = 0.
                length = np.linalg.norm(drift, axis=1)
                distance = grip.sensitivity * np.clip(.58 * (length - .001), 0., .005)
                if palm[2] < grip.palm_m[2] + .020:
                    self.shift += .20 * (drift * (distance / np.maximum(length, .001))[:, None] - self.shift)
            retention = np.clip(1. - np.maximum(lag, 0.) / .012, 0., 1.)
            desired_m = (extra[:, None] * grip.inward + self.shift[grip.lanes]
                         + self.reach_m * retention[:, None]).ravel()
            correction = self.projection @ desired_m
            desired = np.clip(correction, *self.bias_limits)
            gain = np.full(22, .15)
            step = self.bias_step
            if np.any(self.follow_m):
                follow = self.projection @ (self.follow_m * retention[:, None]).ravel()
                change = np.clip(desired + follow, *self.bias_limits) - desired
                desired += np.where((self.inward_jac @ change)[self.finger] >= 0., change, 0.)
                active = np.linalg.norm(self.follow_m, axis=1)[self.finger] > .001
                gain[active] = .38
                step = np.minimum(bank.step[bank.n:], np.where(active, .010, step))
            self.bias += np.clip(gain * (desired - self.bias), -step, step)
            if self.stalled is not None:
                delta = self._project(self.bias) - self.rescue_rad
                self.rescue_rad += delta * min(.50, .010 / max(.001, np.max(abs(delta))))
            row[bank.n:] += np.clip(self.bias + self.rescue_rad, *self.bias_limits)
        if np.any(self.acquire_m):
            nominal = np.clip(self.bias + self.rescue_rad, *self.bias_limits)
            delta = self._project(nominal, self.acquire_m) - self.acquire_rad
            per_pad = np.zeros(4)
            np.maximum.at(per_pad, self.finger, abs(delta))
            self.acquire_rad += delta * np.minimum(.25, .005 / np.maximum(.001, per_pad[self.finger]))
            row[bank.n:] += np.clip(nominal + self.acquire_rad, *self.bias_limits) - nominal
        self.previous = np.clip(self.previous + np.clip(row - self.previous, -bank.step, bank.step), *bank.limits.T)
        self.recovery.previous = self.previous
        return self.previous.copy()

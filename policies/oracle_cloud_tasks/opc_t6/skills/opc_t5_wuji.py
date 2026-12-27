"""Two simultaneous Wuji pinches fitted to anonymous world-frame surface clouds."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics,
    kinematic_tree_from_embodiment, smoothstep_quintic,
)

from ._motion import _finger_paths, cubic_spline_eval, palmar_grasp_basis
from .cloud_policy import CloudFrame

_UP = np.array([0., 0., 1.])


def _bounds(points_m: np.ndarray) -> np.ndarray:
    return np.quantile(points_m, (.005, .995), axis=0)


def _centers(clouds: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.array([_bounds(p).mean(0) for p in clouds])


def _support(environment_m: np.ndarray, bottom_m: float) -> float:
    z_m = environment_m[:, 2]
    around_m = z_m[(z_m <= bottom_m + .012) & (z_m > bottom_m - .065)]
    if not len(around_m):
        return bottom_m
    levels, counts = np.unique(np.rint(around_m * 1000), return_counts=True)
    return float(levels[counts >= .45 * counts.max()].max()) * .001


@dataclass(frozen=True)
class _Contacts:
    axis: np.ndarray
    owners: np.ndarray
    goals_m: np.ndarray
    active: np.ndarray
    thin: np.ndarray
    low: np.ndarray


def _support_cost(cloud_m: np.ndarray, center_m: np.ndarray, inward: np.ndarray,
                  radius_m: float) -> float:
    """Estimate the steepest downward force component at first contact of two spherical pads."""
    delta_m = cloud_m - center_m
    transverse_m = delta_m @ np.cross(inward, _UP)
    chord_sq = radius_m**2 - transverse_m**2 - delta_m[:, 2]**2
    valid = chord_sq > 0.
    if valid.sum() < 12:
        return np.inf
    chord_m = np.sqrt(chord_sq[valid])
    axial_m = delta_m[valid] @ inward
    slopes = []
    for side in (-1., 1.):
        # INVARIANT: The outermost displaced surface point arrests the pad before any point behind it.
        rim_m = side * axial_m + chord_m
        patch = rim_m >= rim_m.max() - .0006
        down_m = -np.median(delta_m[valid, 2][patch])
        shear_m = abs(np.median(transverse_m[valid][patch]))
        slopes.append(max(0., down_m + .4 * shear_m) / max(.001, np.median(chord_m[patch])))
    return float(max(slopes) + .35 * np.mean(slopes))


def _opposed(cloud_m: np.ndarray, goals_m: np.ndarray, floor_m: float,
             radii_m: np.ndarray) -> tuple[np.ndarray, float]:
    """Seek an adjacent section with steeper opposing walls for a shallow grasp."""
    radius_m = 1.25 * np.median(radii_m)
    center_m = goals_m[1].mean(0)
    center_m[2] = max(floor_m + radius_m + .002, center_m[2] + .0009)
    inward = goals_m[0, 1] - goals_m[0, 0]
    inward[2] = 0.
    inward /= max(.001, np.linalg.norm(inward))
    original = _support_cost(cloud_m, center_m, inward, radius_m)
    if original < .8 or not np.isfinite(original):
        return goals_m, 0.
    tangent = np.cross(inward, _UP)
    best, selected_m = original, goals_m
    for angle in np.deg2rad([0., 15., -15., 30., -30., 45., -45.]):
        normal = np.cos(angle) * inward + np.sin(angle) * tangent
        axis = np.cross(normal, _UP)
        for offset_m in (0., -.004, .004, -.008, .008):
            origin_m = center_m + offset_m * axis
            score = _support_cost(cloud_m, origin_m, normal, radius_m)
            score += 16. * abs(offset_m) + .25 * abs(angle)
            if score >= best:
                continue
            band_m = cloud_m[abs((cloud_m - origin_m) @ axis) < .008]
            edges_m = np.quantile((band_m - origin_m) @ normal, (.005, .995))
            if np.ptp(edges_m) < .006:
                continue
            candidate_m = goals_m.copy()
            opened_m = edges_m + np.array([-1., 1.]) * (radii_m + .006)
            preload_m = min(.008, .40 * np.ptp(edges_m))
            closed_m = edges_m + np.array([-1., 1.]) * (radii_m - preload_m)
            candidate_m[:, :, :2] = origin_m[:2] + np.stack((opened_m, closed_m))[:, :, None] * normal[:2]
            if np.max(np.linalg.norm(goals_m - candidate_m, axis=2)) > .018:
                continue
            best, selected_m = score, candidate_m
    return selected_m, original - best


def _short_axis(points_m: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Compare horizontal section widths with the common pinch direction."""
    tangent = np.cross(normal, _UP)
    angles = np.linspace(-np.pi / 2., np.pi / 2., 31)
    axes = np.outer(np.cos(angles), normal) + np.outer(np.sin(angles), tangent)
    widths_m = np.diff(_bounds(points_m @ axes.T), axis=0)[0]
    i = int(np.argmin(widths_m))
    return axes[i] if widths_m[i] < .78 * widths_m[len(angles) // 2] else normal


def _pinches(clouds: tuple[np.ndarray, ...], center_m: np.ndarray,
             radii_m: np.ndarray) -> Iterator[_Contacts]:
    centers_m = _centers(clouds)
    row = centers_m[1] - centers_m[0]
    row[2] = 0.
    if np.linalg.norm(row) < 1.e-5:
        return
    row /= np.linalg.norm(row)
    z_m = np.array([_bounds(p)[:, 2] for p in clouds])
    heights_m = z_m[:, 1] - center_m[2]
    thickness_m = np.ptp(z_m, axis=1)
    radius_m = np.median(radii_m[1:])
    thin = thickness_m < 2.1 * radius_m
    low_weight = np.clip(2. - .5 * thickness_m / radius_m, 0., 1.)
    for along in (True, False):
        for turn in (1., -1.):
            x = turn * (row if along else np.cross(row, _UP))
            mat = np.column_stack((x, np.cross(_UP, x), _UP))
            local = [(p - center_m) @ mat for p in clouds]
            low, high = np.array([_bounds(p) for p in local]).transpose(1, 0, 2)
            mid = .5 * (low + high)
            if along:
                order = np.argsort(-mid[:, 0])
                slots = ((1, 3), (2, 4))
            else:
                order = np.argsort(mid[:, 1])
                if low[order[1], 1] - high[order[0], 1] < 2. * radii_m[2:4].sum() + .005:
                    continue
                slots = ((1, 2), (3, 4))
            owners = np.zeros(5, dtype=int)
            goals_m = np.zeros((2, 5, 3))
            goals_m[:, 0] = [-.055, .069, max(.068, heights_m.max() + .025)]
            for i, pair in zip(order, slots, strict=True):
                ids = np.array(pair)
                owners[ids] = i
                goals_m[:, ids] = _pair_goals(local[i], radii_m[ids], thin[i], along)
            active = np.arange(5) != 0
            yield _Contacts(x, owners, goals_m @ mat.T + center_m, active, thin[owners] & active, low_weight[owners] * active)
    if low_weight.max() > .5:
        yield from _crossed(clouds, row, center_m, radii_m, thin, heights_m, low_weight)


def _pair_goals(local_m: np.ndarray, radii_m: np.ndarray, thin: bool, along: bool) -> np.ndarray:
    low, high = _bounds(local_m)
    line_m = .5 * (low[0] + high[0])
    height_m = np.clip(.45 * high[2], max(radii_m) + .0018, .065)
    band = local_m[np.abs(local_m[:, 0] - line_m) < .008]
    if len(band) < 6:
        band = local_m
    section = band[np.abs(band[:, 2] - height_m) < .011]
    if len(section) < 6 or np.ptp(section[:, 1]) < .004:
        section = band
    edges_m = _bounds(section)[:, 1]
    envelope_m = _bounds(band)[:, 1]
    # INVARIANT: A tall narrow projection rotates about its foot if a descending finger clips its upper end.
    narrow = max((high - low)[:2]) < min(.4 * high[2], 4. * max(radii_m))
    opening_m = .010 if narrow else (.006 if along else .002)
    waist = band[np.abs(band[:, 2] - height_m) < .5 * max(radii_m)]
    if len(waist) >= 12 and np.ptp(waist[:, 1]) < .65 * np.ptp(edges_m):
        # INVARIANT: A narrow stem cannot carry a wide pinch fitted to a lower flange.
        height_m = max(max(radii_m) + .001, height_m - max(radii_m))
    sign = np.array([-1., 1.])
    width_m = np.ptp(edges_m)
    preload_m = min(.008, .30 * width_m)
    if width_m < 4. * max(radii_m):
        preload_m = min(.008, .40 * width_m)
    goals_m = np.empty((2, 2, 3))
    goals_m[:, :, 0] = line_m
    goals_m[:, :, 2] = radii_m + .00055 if thin else height_m
    goals_m[0, :, 1] = envelope_m + sign * (radii_m + opening_m)
    goals_m[1, :, 1] = edges_m + sign * (radii_m - preload_m)
    return goals_m


def _crossed(clouds: tuple[np.ndarray, ...], row: np.ndarray, center_m: np.ndarray, radii_m: np.ndarray,
             thin: np.ndarray, heights_m: np.ndarray, low_weight: np.ndarray) -> Iterator[_Contacts]:
    """Pinch each thin or crossed target across its own narrow section."""
    side = np.cross(_UP, row)
    frames = []
    for cloud in clouds:
        normal = _short_axis(cloud - center_m, side)
        frames.append(np.column_stack((np.cross(normal, _UP), normal, _UP)))
    if all(abs(m[:, 1] @ side) > .99 for m in frames):
        return
    active = np.arange(5) != 0
    sections = [(p - center_m) @ m for p, m in zip(clouds, frames, strict=True)]
    reference = np.array([_pair_goals(p, np.full(2, .008), thin[i], True)[0] @ frames[i].T
                          for i, p in enumerate(sections)]).reshape(4, 3)
    for x in (row, -row, side, -side):
        y = np.cross(_UP, x)
        sequence = np.lexsort((reference @ x, np.round(reference @ y, 6)))
        owners = np.r_[0, sequence // 2]
        goals_m = np.empty((2, 5, 3))
        goals_m[:, 0] = -.055 * x + .069 * y + max(.068, heights_m.max() + .025) * _UP
        for i, section in enumerate(sections):
            ids = np.argsort(sequence)[2 * i:2 * i + 2] + 1
            goals_m[:, ids] = _pair_goals(section, radii_m[ids], thin[i], True) @ frames[i].T
            opposite = clouds[1 - i] - center_m
            diff_m = goals_m[0, ids, None, :2] - opposite[:, :2]
            clearance_m = np.linalg.norm(diff_m, axis=2).min(1) - radii_m[ids]
            reduce_m = np.clip(.0015 - clearance_m.min(), 0., .0045)
            goals_m[0, ids] += np.outer([reduce_m, -reduce_m], frames[i][:, 1])
        yield _Contacts(x, owners, goals_m + center_m, active, thin[owners] & active, low_weight[owners] * active)


class _Hand:
    """Infer the flexion frame and differentiate rounded pad locations in the palm."""

    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(n) for n in self.tree.active_joint_names]
        self.limits = np.array(body.joint_limits_rad[body.arm_dof:])
        lo, hi = self.limits.T
        extent = np.where(hi > -lo, hi, lo)
        self.bent = np.clip(np.where(np.minimum(hi, -lo) > .75 * abs(extent), 0., .48 * extent), lo, hi)
        neutral = np.clip(np.zeros(body.hand_dof), lo, hi)
        frames = self._frames(neutral)
        tips = np.array([frames[t][:3, 3] for t in body.fingertip_links])
        thumb = int(np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1)))
        bank = np.delete(np.arange(5), thumb)
        paths = _finger_paths(body)
        joints = {j.name: j for j in body.kinematic_joints}
        roots = [joints[body.joint_names[body.arm_dof + path[0]]].child for path in paths]
        distal = np.median([tips[i] - frames[roots[i]][:3, 3] for i in bank], axis=0)
        distal /= max(1.e-9, np.linalg.norm(distal))
        curved = self._frames(self.bent)
        curl = np.median([curved[body.fingertip_links[i]][:3, 3] - tips[i] for i in bank], axis=0)
        curl -= (curl @ distal) * distal
        if np.linalg.norm(curl) < 1.e-8:
            raise ValueError("cannot infer Wuji finger flexion from calibration")
        curl /= np.linalg.norm(curl)
        self.basis = np.stack((curl, np.cross(distal, curl), distal))
        order = np.r_[thumb, bank[np.argsort(tips[bank] @ self.basis[1])]]
        self.links = [body.fingertip_links[i] for i in order]
        self.distal = np.array([paths[i][-1] for i in order])
        self.extension_m = tips[order] @ distal
        self.offsets_m = np.zeros((5, 3))
        self.radii_m = np.full(5, .008)
        self.surface_m = np.zeros((5, 3))
        self.clearance_m = np.zeros(5)
        if sorted(k for path in paths for k in path) != list(range(body.hand_dof)):
            raise ValueError("expected five independent Wuji finger chains")
        self.owner = np.empty(body.hand_dof, dtype=int)
        self.moving = []
        self.axes = []
        edges = {j.child: j for j in body.kinematic_joints}
        for digit, i in enumerate(order):
            self.owner[list(paths[i])] = digit
            tip = self.links[digit]
            hinge = joints[body.joint_names[body.arm_dof + paths[i][-1]]].child
            tip_from_hinge = np.linalg.inv(frames[tip]) @ frames[hinge]
            ray_m = tip_from_hinge[:3, 3]
            spheres = [(np.array(c), r) for name, c, r in body.link_collision_spheres if name == hinge]
            if spheres:
                offset_m, radius_m = max(spheres, key=lambda s: np.linalg.norm(s[0]) + s[1])
                self.radii_m[digit] = np.clip(.48 * radius_m, .006, .010)
            if edges[tip].joint_type == "fixed" and np.linalg.norm(ray_m) > 1.e-6:
                self.offsets_m[digit] = ray_m * min(1., self.radii_m[digit] / np.linalg.norm(ray_m))
            elif spheres:
                # INVARIANT: A fixed frame coincident with the hinge still needs the distal link offset.
                scale = np.clip(2. - self.radii_m[digit] / max(.001, np.linalg.norm(offset_m)), 1., 2.)
                self.offsets_m[digit] = ray_m + tip_from_hinge[:3, :3] @ (scale * offset_m)
            tip_spheres = [(np.array(c), r) for name, c, r in body.link_collision_spheres if name == tip]
            if len(tip_spheres) == 1 and edges[tip].joint_type == "fixed":
                center_m, cap_m = tip_spheres[0]
                if .001 < np.linalg.norm(center_m) < np.linalg.norm(ray_m) and center_m @ ray_m > 0.:
                    self.surface_m[digit] = center_m
                    self.clearance_m[digit] = min(.80 * cap_m, 1.75 * self.radii_m[digit])
        for name in body.joint_names[body.arm_dof:]:
            self.moving.append(joints[name].child)
            self.axes.append(joints[name].axis)
        self.axes = np.asarray(self.axes) / np.linalg.norm(self.axes, axis=1, keepdims=True)

    def _frames(self, hand_rad: np.ndarray) -> dict[str, np.ndarray]:
        joints = np.r_[np.zeros(self.body.arm_dof), hand_rad]
        world = self.tree.link_transforms(joints[self.order])
        inverse = np.linalg.inv(world[self.body.palm_link])
        return {k: inverse @ v for k, v in world.items()}

    def pads(self, hand_rad: np.ndarray, rotation: np.ndarray,
             low: np.ndarray | None = None, *, ends: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frames = self._frames(hand_rad)
        links = np.array([frames[k] for k in self.links])
        offsets_m = self.offsets_m
        if low is not None:
            offsets_m = offsets_m + low[:, None] * (self.surface_m - offsets_m)
        if ends:
            offsets_m = np.zeros_like(offsets_m)
        tips_m = links[:, :3, 3] + np.einsum("nij,nj->ni", links[:, :3, :3], offsets_m)
        hinges = np.array([frames[k] for k in self.moving])
        axes = np.einsum("nij,nj->ni", hinges[:, :3, :3], self.axes)
        shifts = np.cross(axes, tips_m[self.owner] - hinges[:, :3, 3])
        jac = np.zeros((5, 3, self.body.hand_dof))
        jac[self.owner, :, np.arange(self.body.hand_dof)] = shifts @ rotation.T
        return tips_m @ rotation.T, jac, hinges[:, :3, 3] @ rotation.T


def _orientation(basis: np.ndarray, angles_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pitch, roll, yaw = angles_rad
    c, s = np.cos(roll), np.sin(roll)
    tilt = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    a, b = np.cos(yaw), np.sin(yaw)
    turn = np.array([[a, -b, 0.], [b, a, 0.], [0., 0., 1.]])
    rotation = turn @ tilt @ palmar_grasp_basis(0., np.rad2deg(pitch)) @ basis
    return rotation, np.array([[-b * c, a * c, s], [a, b, 0.], _UP])


@dataclass(frozen=True)
class _Fit:
    contacts: _Contacts
    position_m: np.ndarray
    rotation: np.ndarray
    opened_rad: np.ndarray
    closed_rad: np.ndarray
    score: float
    low: np.ndarray | None


def _fit(hand: _Hand, contacts: _Contacts, floor_m: float, top_m: float) -> _Fit:
    """Fit open and loaded pad positions with one shared wrist and bounded actuators."""
    yaw = np.arctan2(contacts.axis[1], contacts.axis[0])
    angles = np.array([.46, 0., yaw])
    seed = .72 * hand.bent
    active = contacts.active
    origin_m = contacts.goals_m[1, active].mean(0)
    seated = contacts.low * (np.linalg.norm(hand.surface_m, axis=1) > 0.)
    inward = contacts.goals_m[1] - contacts.goals_m[0]
    inward /= np.maximum(.001, np.linalg.norm(inward, axis=1, keepdims=True))
    calibrated = seated.any()
    low = seated if calibrated else None
    position_m = -hand.pads(seed, _orientation(hand.basis, angles)[0])[0][active].mean(0)
    ref = np.r_[seed, seed, position_m / .06, angles]
    lo, hi = hand.limits.T
    lower = np.r_[lo, lo, [-5.] * 2, .5, -.1, -.50, yaw - .65]
    upper = np.r_[hi, hi, [5.] * 3, 1., .50, yaw + .65]
    x = np.clip(ref, lower, upper)
    reg = np.r_[np.full(40, .003), .003, .003, .007, .014, .014, .012] ** 2
    best_cost = np.inf
    for _ in range(24):
        rotation, axes = _orientation(hand.basis, x[-3:])
        palm_m = origin_m + .06 * x[-6:-3]
        normal = np.diag(reg + .005**2)
        gradient = reg * (x - ref)
        cost = float(gradient @ (x - ref))
        for k, goal_m in enumerate(contacts.goals_m):
            cols = np.r_[np.arange(20) + k * 20, 40:46]
            pads_m, jac, _ = hand.pads(x[cols[:20]], rotation, low)
            weights = np.where(active[:, None], [1.2, 1.2, 1.65], [.09, .09, .15])
            residual = pads_m + palm_m - goal_m
            if calibrated:
                residual[:, 2] += seated * np.clip(goal_m[:, 2] - floor_m - hand.radii_m - .0006, 0., .0018)
            residual *= weights
            deriv = np.empty((5, 3, 26))
            deriv[:, :, :20] = jac
            deriv[:, :, 20:23] = .06 * np.eye(3)
            deriv[:, :, 23:] = np.cross(axes, pads_m[:, None]).transpose(0, 2, 1)
            mat = (deriv * weights[:, :, None]).reshape(-1, 26)
            z_min = np.where(active, floor_m + hand.radii_m + .001, top_m + .013)
            z_min[contacts.thin] -= .00065
            if calibrated:
                z_min[active] -= .00055 * seated[active] * ~contacts.thin[active]
            gap = pads_m[:, 2] + palm_m[2] - z_min
            hit = gap < 0.
            mat = np.vstack((mat, 3. * deriv[hit, 2]))
            error = np.r_[residual.ravel(), 3. * gap[hit]]
            if calibrated and k == 1:
                ends_m, ends_jac, _ = hand.pads(x[cols[:20]], rotation, ends=True)
                tip_m = ends_m - pads_m
                turn_jac = np.cross(axes, tip_m[:, None]).transpose(0, 2, 1)
                tilt_jac = np.concatenate((ends_jac - jac, np.zeros((5, 3, 3)), turn_jac), axis=2)
                target_m = .0015 * inward - np.linalg.norm(tip_m, axis=1, keepdims=True) * _UP
                error = np.r_[error, ((tip_m - target_m) * seated[:, None]).ravel()]
                mat = np.vstack((mat, (tilt_jac * seated[:, None, None]).reshape(-1, 26)))
            gradient[cols] += mat.T @ error
            normal[np.ix_(cols, cols)] += mat.T @ mat
            cost += float(error @ error)
        if cost < best_cost:
            best_cost, solution = cost, x.copy()
        step = np.zeros_like(x)
        free = np.ones(len(x), dtype=bool)
        for _ in range(4):
            step[free] = np.linalg.solve(normal[np.ix_(free, free)],
                                         -gradient[free] - normal[free][:, ~free] @ step[~free])
            limited = free & ((x + step < lower) | (x + step > upper))
            if not limited.any():
                break
            step[limited] = (np.clip(x + step, lower, upper) - x)[limited]
            free[limited] = False
        x = np.clip(x + step / max(1., abs(step).max() / .24), lower, upper)
        if abs(step).max() < .0004:
            break
    opened_rad, closed_rad = solution[:20], solution[20:40]
    palm_m = origin_m + .06 * solution[-6:-3]
    rotation, _ = _orientation(hand.basis, solution[-3:])
    error_m = []
    floor_gap_m = .00035 if contacts.thin.any() else .0015 - .001 * seated.max()
    for q_rad in np.linspace(opened_rad, closed_rad, 11 if calibrated or contacts.thin.any() else 5):
        pads_m, _, hinges_m = hand.pads(q_rad, rotation, low)
        lowest_m = min((pads_m[:, 2] - hand.radii_m).min(), hinges_m[:, 2].min() - .008)
        palm_m[2] = max(palm_m[2], floor_m + floor_gap_m - lowest_m)
        if calibrated:
            ends_m = hand.pads(q_rad, rotation, ends=True)[0]
            palm_m[2] = max(palm_m[2], floor_m + .00055 - ends_m[active, 2].min())
    for q_rad, goal_m in zip((opened_rad, closed_rad), contacts.goals_m, strict=True):
        pads_m = hand.pads(q_rad, rotation, low)[0] + palm_m
        error_m.append(np.linalg.norm((pads_m - goal_m)[active], axis=1).max())
    if calibrated:
        ends_m = hand.pads(closed_rad, rotation, ends=True)[0] + palm_m
        error_m.append(.5 * np.max(seated * (ends_m[:, 2] - floor_m)))
    if contacts.thin.any() or seated.max() > .5:
        spans_m = [np.linalg.norm(np.diff(contacts.goals_m[0, active & (contacts.owners == i)], axis=0))
                   for i in range(2)]
        error_m.append(.15 * max(spans_m))
    return _Fit(contacts, palm_m, rotation, opened_rad, closed_rad, sum(error_m), low)


@dataclass(frozen=True)
class _Plan:
    fit: _Fit
    rows_rad: np.ndarray
    closing: int
    lifting: int
    score: float


def _retime(segments: list[np.ndarray], step_rad: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    path = np.vstack(segments)
    ticks = np.max(abs(np.diff(path, axis=0)) / step_rad, axis=1)
    total = ticks.sum()
    if total > 350.:
        return None
    # INVARIANT: Each edge needs at least its longest joint travel divided by the joint rate.
    edges = np.r_[0., np.cumsum(ticks + (352. - total) / len(ticks))]
    durations = np.cumsum([len(segment) for segment in segments])
    rows = np.stack([np.interp(np.arange(1, 482), edges, col) for col in path.T], axis=1)
    return rows, int(edges[durations[1] - 1]), int(edges[durations[2] - 1])


class Candidate:
    """Fit two opposed finger pairs, then retain their loads independently."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 20 or len(bodies[0].fingertip_links) != 5:
            raise ValueError("expected one calibrated Wuji hand")
        self.body = bodies[0]
        self.hand = _Hand(self.body)
        self.chain = arm_hand_chain_from_embodiment(self.body)
        self.n = self.body.arm_dof
        self.limits = np.asarray(self.body.joint_limits_rad)
        self.base = self.body.base_pose_world
        rates = {j.name: j.velocity_limit_rad_s for j in self.body.kinematic_joints}
        self.step_rad = np.array([min(rates.get(k) or cap, cap) for k, cap in zip(
            self.body.joint_names, [3.14] * self.n + [5.] * 20, strict=True)]) / 120.
        self.plan: _Plan | None = None
        self.trim_rad = np.zeros(20)
        self.preload_m = np.zeros(2)
        self.retained_m = np.zeros(2)
        self.catch_m = np.zeros(2)
        self.seat_m = np.zeros(2)
        self.initial_lag_m = np.zeros(2)
        self.release_m = np.zeros(2)
        self.previous_rad: np.ndarray | None = None
        self.reference_m: np.ndarray | None = None
        self.filtered_m: np.ndarray | None = None
        self.loaded_pads: tuple[np.ndarray, np.ndarray] | None = None

    def _clear(self, rows_rad: np.ndarray, floor_m: float, obstacles_m: np.ndarray,
               low: np.ndarray | None) -> bool:
        sample = rows_rad[::9]
        positions_m, rotations = forward_kinematics(self.chain, sample[:, :self.n], self.base)
        radii_m = np.r_[self.hand.radii_m, np.full(20, .008), .035]
        for row, palm_m, rotation in zip(sample, positions_m, rotations, strict=True):
            tips_m, _, shafts_m = self.hand.pads(row[self.n:], rotation, low)
            points_m = np.vstack((tips_m, shafts_m, np.zeros(3))) + palm_m
            if (points_m[:, 2] - radii_m).min() < floor_m - .001:
                return False
            if len(obstacles_m):
                diff_m = points_m[:, None] - obstacles_m
                if np.any(np.sum(diff_m**2, axis=2) < (radii_m[:, None] + .006)**2):
                    return False
        return True

    def _closure_clearance(self, fit: _Fit, floor_m: float) -> float:
        """Reserve pad clearance until the opposing fingertips reach the sides."""
        if fit.low is None:
            return 0.
        active = fit.contacts.active & (self.hand.clearance_m > 0.)
        if not active.any():
            return 0.
        required_m = self.hand.clearance_m[active] + floor_m - fit.position_m[2]
        rise_m = 0.
        for phase in (0., .25, .5, .7):
            fingers_rad = fit.opened_rad + phase * (fit.closed_rad - fit.opened_rad)
            pads_m = self.hand.pads(fingers_rad, fit.rotation, active.astype(float))[0]
            rise_m = max(rise_m, float(np.max(required_m - pads_m[active, 2])))
        return min(rise_m, .004)

    def _path(self, fit: _Fit, start_rad: np.ndarray, floor_m: float,
              obstacles_m: np.ndarray) -> _Plan | None:
        arm_rad = start_rad[:self.n]
        limits = self.limits[:self.n]
        x, y, _ = fit.position_m - self.base.xyz_m
        yaw = np.arctan2(y, x)
        seeds = [arm_rad]
        if self.n == 7:
            seeds.extend([[angle, .35, 0., 1.25, 0., .9, 0.] for angle in (yaw, -.6, .6)])
            seeds.append([yaw, 1.8, 0., -1.3, 0., 2., 0.])
        solutions = inverse_kinematics(self.chain, np.stack(seeds), fit.position_m, fit.rotation, self.base,
                                       joint_limits_rad=limits)
        turns = solutions + 2. * np.pi * np.rint((arm_rad - solutions) / (2. * np.pi))
        solutions = np.where((turns > limits[:, 0] + .06) & (turns < limits[:, 1] - .06), turns, solutions)
        xyz_m, rotations = forward_kinematics(self.chain, solutions, self.base)
        error_m = np.linalg.norm(xyz_m - fit.position_m, axis=1) + .2 * np.linalg.norm(
            rotations - fit.rotation, axis=(1, 2))
        travel = np.max(abs(solutions - arm_rad), axis=1)
        for index in np.argsort(error_m + .002 * travel):
            if error_m[index] > .004:
                continue
            knots = [solutions[index]]
            for height_m in (.034, .075, .117, .158):
                goal_m = fit.position_m + height_m * _UP
                q = inverse_kinematics(self.chain, knots[-1], goal_m, fit.rotation, self.base,
                                       max_iters=32, joint_limits_rad=limits)
                pos_m, rot = forward_kinematics(self.chain, q, self.base)
                error = np.linalg.norm(pos_m - goal_m) + .2 * np.linalg.norm(rot - fit.rotation)
                if error > (.006 if height_m < .1 else .020) or np.max(abs(q - knots[-1])) > .65:
                    break
                knots.append(q)
            if len(knots) != 5:
                continue
            opening = fit.opened_rad
            closing = fit.closed_rad
            reach = np.r_[knots[-2], opening]
            approach = start_rad + np.r_[0., smoothstep_quintic(100)][:, None] * (reach - start_rad)
            reserve_m = self._closure_clearance(fit, floor_m)
            approach_m = reserve_m + (.117 - reserve_m) * (1. - smoothstep_quintic(64))
            down = cubic_spline_eval(np.array([0., .034, .075, .117]), np.array(knots[:-1]), approach_m)
            descend = np.column_stack((down, np.tile(opening, (len(down), 1))))
            squeeze = opening + smoothstep_quintic(82)[:, None] * (closing - opening)
            squeeze[-1] = closing
            close_arm = np.tile(knots[0], (len(squeeze), 1))
            if reserve_m > 0.:
                # INVARIANT: Loading the support plane before lateral contact can arrest one finger by friction.
                settle = np.r_[np.zeros(42), smoothstep_quintic(32), np.ones(8)]
                close_arm = cubic_spline_eval(np.array([0., .034, .075, .117]), np.array(knots[:-1]),
                                              reserve_m * (1. - settle))
            close = np.column_stack((close_arm, squeeze))
            lift = cubic_spline_eval(np.array([0., .034, .075, .117, .158]), np.array(knots),
                                     .158 * smoothstep_quintic(100))
            carry = np.column_stack((lift, np.tile(closing, (len(lift), 1))))
            timed = _retime([approach, descend, close, carry], self.step_rad)
            if timed is None:
                continue
            rows, first, last = timed
            rows = np.clip(rows, *self.limits.T)
            if self._clear(rows[:353], floor_m, obstacles_m, fit.low):
                score = fit.score + error_m[index] + .002 * travel[index]
                return _Plan(fit, rows, first, last, float(score))
        return None

    def _reach_penalty(self, fit: _Fit) -> float:
        """Prefer a pair that can reach the lower side without extending its shortest digit."""
        if not self.short_weight.any():
            return 0.
        short = int(np.argmax(self.short_weight))
        bank = fit.contacts.active
        lower = bank & (fit.contacts.owners == short)
        reach_m = self.hand.extension_m
        # INVARIANT: Both pads must reach the low rim, so the shorter digit limits a pair's extension.
        deficit_m = max(0., float(np.median(reach_m[bank]) - reach_m[lower].min()))
        return .75 * self.short_weight[short] * deficit_m

    def _descent_penalty(self, fit: _Fit, targets_m: np.ndarray) -> float:
        """Penalize an open distal link that would brush a target during descent."""
        pads_m, _, shafts_m = self.hand.pads(fit.opened_rad, fit.rotation, fit.low)
        active = fit.contacts.active
        points_m = np.linspace(pads_m, shafts_m[self.hand.distal], 5)[:, active] + fit.position_m
        closest_m = np.full(active.sum(), np.inf)
        for row_m in points_m:
            diff_m = row_m[:, None] - targets_m
            diff_m[:, :, 2] = np.maximum(0., diff_m[:, :, 2])
            closest_m = np.minimum(closest_m, np.sqrt(np.min(np.sum(diff_m**2, axis=2), axis=1)))
        return float(np.maximum(0., self.hand.radii_m[active] - closest_m).sum())

    def _clear_opening(self, fit: _Fit, clouds: tuple[np.ndarray, ...],
                       floor_m: float, top_m: float) -> _Fit | None:
        """Back obstructed pads away along their own pinch axis before descent."""
        contacts = fit.contacts
        goals_m = contacts.goals_m.copy()
        silhouette_m = np.vstack(clouds)[:, :2]
        for attempt in range(2):
            pads_m = self.hand.pads(fit.opened_rad, fit.rotation, fit.low)[0] + fit.position_m
            clear = True
            for k in np.flatnonzero(contacts.active):
                diff_m = pads_m[k, :2] - silhouette_m
                radius_m = self.hand.radii_m[k]
                if np.min(np.sum(diff_m**2, axis=1)) >= (radius_m + .0005)**2:
                    continue
                if attempt:
                    return None
                clear = False
                outward = goals_m[0, k, :2] - goals_m[1, k, :2]
                outward /= max(.001, np.linalg.norm(outward))
                for extension_m in (.003, .006, .009):
                    gap_m = diff_m + extension_m * outward
                    if np.min(np.sum(gap_m**2, axis=1)) > (radius_m + .0015)**2:
                        goals_m[0, k, :2] += extension_m * outward
                        break
                else:
                    return None
            if clear:
                return fit
            fit = _fit(self.hand, replace(contacts, goals_m=goals_m), floor_m, top_m)
        return None

    def _plan(self, frame: CloudFrame) -> _Plan | None:
        clouds = tuple(sorted(frame.targets_m, key=lambda p: tuple(_bounds(p).mean(0))))
        self.centers_m = _centers(clouds)
        self.initial_m = self.centers_m.copy()
        thickness_m = np.array([np.ptp(_bounds(p)[:, 2]) for p in clouds])
        ratio = thickness_m.max() / np.maximum(.001, thickness_m)
        self.short_weight = np.clip((ratio - 1.5) / .8, 0., 1.)
        center_m = self.centers_m.mean(0)
        bottom_m = min(_bounds(p)[0, 2] for p in clouds)
        top_m = max(_bounds(p)[1, 2] for p in clouds)
        floor_m = _support(frame.environment_m, bottom_m)
        center_m[2] = floor_m
        env_m = frame.environment_m
        mask = (env_m[:, 2] > floor_m + .004) & (abs(env_m[:, :2] - center_m[:2]) < .33).all(1)
        obstacles_m = np.unique(np.rint(env_m[mask] / .005), axis=0) * .005
        fits = []
        for contacts in _pinches(clouds, center_m, self.hand.radii_m):
            fit = _fit(self.hand, contacts, floor_m, top_m)
            if contacts.thin.any() or (fit.low is not None and fit.low.max() > .5):
                fit = self._clear_opening(fit, clouds, floor_m, top_m)
                if fit is None:
                    continue
            fits.append(fit)
        best = None
        best_score = np.inf
        targets_m = np.vstack(clouds)
        ranked = [(fit.score + self._reach_penalty(fit) + self._descent_penalty(fit, targets_m), fit)
                  for fit in fits]
        for estimate, fit in sorted(ranked, key=lambda item: item[0]):
            if estimate > best_score:
                break
            proposal = self._path(fit, np.clip(frame.q_rad, *self.limits.T), floor_m, obstacles_m)
            if proposal is not None:
                score = proposal.score + (estimate - fit.score)
                if score < best_score:
                    best, best_score = proposal, score
        if best is None or best.fit.low is None:
            return best
        contacts = best.fit.contacts
        goals_m = contacts.goals_m.copy()
        changed = False
        for i, cloud_m in enumerate(clouds):
            ids = np.flatnonzero(contacts.active & (contacts.owners == i))
            if contacts.low[ids].min() < .5:
                continue
            selected_m, gain = _opposed(cloud_m, goals_m[:, ids], floor_m, self.hand.radii_m[ids])
            if gain > .25:
                goals_m[:, ids] = selected_m
                changed = True
        if changed:
            new_contacts = replace(contacts, goals_m=goals_m)
            revised = _fit(self.hand, new_contacts, floor_m, top_m)
            revised = self._clear_opening(revised, clouds, floor_m, top_m)
            if revised is not None and revised.score < best.fit.score + .003:
                alternate = self._path(revised, np.clip(frame.q_rad, *self.limits.T), floor_m, obstacles_m)
                if alternate is not None:
                    return alternate
        return best

    def _reseat(self, contacts: _Contacts, lag_m: np.ndarray, loss_m: np.ndarray,
                rise_m: float, lifting: bool) -> None:
        """Follow a slipping target while its opposing pads are still beside it."""
        loads_m = np.array([lag_m[contacts.active & (contacts.owners == i)].mean() for i in range(2)])
        if not lifting:
            self.initial_lag_m = loads_m
            return
        # INVARIANT: Moving both masks together cannot create a difference in their palm-relative rise.
        split_m = loss_m - np.maximum(0., loss_m[::-1])
        unloading_m = np.maximum(0., self.initial_lag_m - loads_m)
        low = np.array([contacts.low[contacts.active & (contacts.owners == i)].mean() for i in range(2)])
        # INVARIANT: A shallow pinch loses its vertical overlap as soon as its pads climb over the rim.
        evidence_m = split_m + low * np.minimum(.002, unloading_m)
        stalled = (evidence_m > .003) & (loss_m > .55 * rise_m)
        stalled &= ((low > .5) & (unloading_m > .00035)) | (loss_m > .85 * rise_m)
        held = (self.seat_m > 0.) & (split_m > .001)
        # INVARIANT: Once both pads lose resistance, following the table cannot restore an opposing grasp.
        separated = (self.initial_lag_m > .003) & (loads_m < .45 * self.initial_lag_m)
        stalled &= ~separated
        held &= ~separated
        window = np.clip((.055 - rise_m) / .020, 0., 1.)
        depth_m = np.minimum(.013, np.maximum(0., rise_m - .001))
        target_m = np.where(stalled | held, np.clip(loss_m, 0., depth_m) * window, 0.)
        self.seat_m += np.clip(target_m - self.seat_m, -.00045, .0014)
        self.seat_m = np.minimum(self.seat_m, depth_m)

    def _unweight(self, contacts: _Contacts, lag_m: np.ndarray, vertical_m: np.ndarray,
                  before_lift: int) -> None:
        """Ease a shallow pair off the support plane while the wrist is still stationary."""
        for i in range(2):
            pair = contacts.active & (contacts.owners == i)
            if contacts.low[pair].min() < .45:
                continue
            load_m = lag_m[pair]
            blocked_m = vertical_m[pair]
            # INVARIANT: Simultaneous upward pad deflection can indicate support by the table rather than the sides.
            opposed = load_m.min() > .002 and load_m.max() < .008
            if 0 < before_lift <= 10 and opposed and blocked_m.min() > .0005:
                excess_m = max(0., float(blocked_m.mean()) - .00085)
                self.release_m[i] = min(.0015, self.release_m[i] + min(.0002, .5 * excess_m))
            elif before_lift <= 0 or not opposed:
                self.release_m[i] = max(0., self.release_m[i] - .00012)

    def _adjust(self, frame: CloudFrame, plan: _Plan, nominal_rad: np.ndarray) -> None:
        fit = plan.fit
        contacts = fit.contacts
        centers_m = _centers(frame.targets_m)
        counts = np.array([len(p) for p in frame.targets_m])
        if np.sum((centers_m - self.centers_m)**2) > np.sum((centers_m[::-1] - self.centers_m)**2):
            centers_m = centers_m[::-1]
            counts = counts[::-1]
        self.centers_m = centers_m
        palm_m, rotation = forward_kinematics(self.chain, frame.q_rad[:self.n], self.base)
        # INVARIANT: Filtering displacement relative to the palm preserves rigid lift without vertical lag.
        local_m = centers_m - palm_m
        if self.filtered_m is None:
            self.filtered_m = local_m.copy()
        gain = np.clip(counts[:, None] / 160., .25, 1.)
        self.filtered_m += gain * (local_m - self.filtered_m)
        relative_m = self.filtered_m
        if self.reference_m is None or frame.tick < plan.lifting:
            self.reference_m = relative_m.copy()
            self.reference_m[:, :2] = self.initial_m[:, :2] - plan.fit.position_m[:2]
        slip_m = np.maximum(0., self.reference_m[:, 2] - relative_m[:, 2] - .002)
        if np.array_equal(nominal_rad[self.n:], fit.closed_rad):
            if self.loaded_pads is None:
                self.loaded_pads = self.hand.pads(fit.closed_rad, np.eye(3), fit.low)[:2]
            pads_m, local_jac = self.loaded_pads
            nominal_m, jac = pads_m @ rotation.T, rotation @ local_jac
        else:
            nominal_m, jac, _ = self.hand.pads(nominal_rad[self.n:], rotation, fit.low)
        actual_m, _, _ = self.hand.pads(frame.q_rad[self.n:], rotation, fit.low)
        direction = contacts.goals_m[1] - contacts.goals_m[0]
        direction /= np.maximum(.001, np.linalg.norm(direction, axis=1, keepdims=True))
        # INVARIANT: Previous trim is part of the commanded posture, so it cannot count as negative lag.
        commanded_m = nominal_m + jac @ self.trim_rad
        lag_m = np.maximum(0., np.sum((commanded_m - actual_m) * direction, axis=1))
        stroke_m = np.clip(.002 + .55 * slip_m[contacts.owners] - .5 * lag_m, 0., .010)
        rise_m = max(0., float(palm_m[2] - fit.position_m[2]))
        self._reseat(contacts, lag_m, self.reference_m[:, 2] - relative_m[:, 2],
                     rise_m, frame.tick >= plan.lifting)
        self._unweight(contacts, lag_m, actual_m[:, 2] - commanded_m[:, 2], plan.lifting - frame.tick)
        if frame.tick >= plan.lifting - 12:
            resisted_m = np.sum((nominal_m - actual_m) * direction, axis=1)
            for i in range(2):
                pair = contacts.active & (contacts.owners == i)
                loads_m = lag_m[pair]
                # INVARIANT: Both sides must resist closure before a pinch can support the target by friction.
                if loads_m.max() > .009:
                    self.preload_m[i] = max(0., self.preload_m[i] - .0004)
                elif rise_m < .010 and resisted_m[pair].min() > .0005:
                    added_m = np.clip(.20 * (.0058 - loads_m.mean()), 0., .00045)
                    self.preload_m[i] = min(.0045, self.preload_m[i] + added_m)
                stroke_m[pair] = np.maximum(stroke_m[pair], self.preload_m[i])
        if fit.low is not None:
            # INVARIANT: Each opposing pair shares the slip of its own target, even during asymmetric transfer.
            unloaded = np.clip(1. - lag_m / .004, 0., 1.)
            stroke_m = np.minimum(.010, stroke_m + fit.low * unloaded * .0015)
        if frame.tick >= plan.lifting:
            # INVARIANT: A supported target loses wrist-relative height before its opposed pads leave the sides.
            deficit_m = np.minimum(slip_m, .014)
            self.retained_m = np.maximum(.996 * self.retained_m, .42 * deficit_m)
            pressure_m = self.retained_m[contacts.owners]
            extra_m = np.minimum(.008, .002 + pressure_m - .12 * lag_m)
            stroke_m = np.where(pressure_m > .0005, np.maximum(stroke_m, extra_m), stroke_m)
            available_m = max(0., rise_m - .001)
            transfer = np.clip((.045 - rise_m) / .020, 0., 1.)
            desired_m = np.minimum(.009, .9 * deficit_m) * transfer
            self.catch_m += np.clip(desired_m - self.catch_m, -.00035, .00085)
            self.catch_m = np.minimum(self.catch_m, available_m)
        if self.short_weight.any():
            # INVARIANT: Equal wrist translation cannot correct a difference between opposite pad deflections.
            short = int(np.argmax(self.short_weight))
            ids = np.flatnonzero(contacts.active & (contacts.owners == short))
            pair_m = lag_m[ids]
            transfer = np.clip(1. - rise_m / .025, 0., 1.)
            balance_m = np.clip(.30 * (pair_m.mean() - pair_m), -.0018, .0018)
            light_m = np.clip(.005 - pair_m.max(), 0., .003)
            stroke_m[ids] += self.short_weight[short] * transfer * (balance_m + light_m)
            stroke_m[ids] = np.clip(stroke_m[ids], -.0018, .010)
        # INVARIANT: Continued wrist-relative slip cannot justify loading a finger already near its travel limit.
        stroke_m = np.minimum(stroke_m, np.maximum(0., .012 - lag_m))
        drift_m = (relative_m - self.reference_m)[contacts.owners]
        drift_m[:, 2] = 0.
        delta_m = stroke_m[:, None] * direction + .5 * np.clip(drift_m, -.008, .008)
        delta_m[:, 2] += (self.release_m - self.catch_m)[contacts.owners]
        delta_m[~contacts.active] = 0.
        seat_m = self.seat_m[contacts.owners] * contacts.active
        weight = np.clip(seat_m / .003, 0., 1.)
        release = self.release_m[contacts.owners] * contacts.active
        if release.any():
            factor = 1. + np.minimum(2., release / .0005)
            jac = jac.copy()
            jac[:, 2] *= factor[:, None]
            delta_m[:, 2] *= factor
        if weight.any():
            # INVARIANT: A pad must descend far enough to overlap the side before more compression can help.
            delta_m[:, 2] = np.minimum(delta_m[:, 2], -seat_m)
            vertical = 1. + 2. * weight
            jac = jac.copy()
            jac[:, 2] *= vertical[:, None]
            delta_m[:, 2] *= vertical
        mat = jac.reshape(-1, 20)
        joint_weight = weight[self.hand.owner]
        damping = .00024 - .00020 * joint_weight
        trim = np.linalg.solve(mat.T @ mat + np.diag(damping), mat.T @ delta_m.ravel())
        rate_rad = .004 + .008 * np.clip(self.catch_m[contacts.owners[self.hand.owner]] / .003, 0., 1.)
        rate_rad = np.maximum(rate_rad, .018 * joint_weight)
        limit_rad = .14 + .07 * joint_weight
        next_rad = self.trim_rad + np.clip(np.clip(trim, -limit_rad, limit_rad) - self.trim_rad, -rate_rad, rate_rad)
        if weight.any():
            # INVARIANT: Clipping each joint separately can reverse the intended vertical motion of a curved chain.
            lower_rad = np.maximum(self.trim_rad - rate_rad, -limit_rad)
            upper_rad = np.minimum(self.trim_rad + rate_rad, limit_rad)
            for digit in np.flatnonzero(weight > 0.):
                vertical_jac = jac[digit, 2]
                error_m = delta_m[digit, 2] - vertical_jac @ next_rad
                correction = .14 * vertical_jac * error_m / (.00004 + vertical_jac @ vertical_jac)
                next_rad = np.clip(next_rad + correction, lower_rad, upper_rad)
        self.trim_rad = next_rad
        nominal_rad[self.n:] += self.trim_rad

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if self.previous_rad is None:
            self.previous_rad = np.clip(frame.q_rad, *self.limits.T)
            self.plan = self._plan(frame)
        if self.plan is None:
            return self.previous_rad.copy()
        plan = self.plan
        row = plan.rows_rad[frame.tick].copy()
        if frame.tick >= plan.closing + round(.61 * (plan.lifting - plan.closing)):
            self._adjust(frame, plan, row)
        velocity = np.clip(row - self.previous_rad, -self.step_rad, self.step_rad)
        self.previous_rad = np.clip(self.previous_rad + velocity, *self.limits.T)
        return self.previous_rad.copy()

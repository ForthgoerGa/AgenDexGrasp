"""Shadow grasping of one segmented target among unlabelled tabletop surfaces."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    forward_kinematics,
    inverse_kinematics,
    kinematic_tree_from_embodiment,
)

from ._motion import cubic_spline_eval, default_hand_closure, palmar_grasp_basis, quintic
from .cloud_policy import CloudFrame
from .opc_t3_wuji import _low_edge, _opposition_error, _pinch_axes
from .opc_t3_xhand import _Columns, _Strip, _command_limits, _exposed_strip, _footprint


_HZ = 120
_SETTLE = 14
_MOVE = 340 + _SETTLE


def _surface(points_m: np.ndarray) -> np.ndarray:
    return .0015 * np.unique(np.rint(points_m.astype(float) / .0015), axis=0)


def _bounds(points_m: np.ndarray) -> np.ndarray:
    k = len(points_m) // 150
    end = len(points_m) - k - 1
    return np.partition(points_m, (k, end), axis=0)[[k, end]].astype(float)


def _support(environment_m: np.ndarray, low_m: float) -> float:
    band = environment_m[(environment_m[:, 2] < low_m + .010) & (environment_m[:, 2] > low_m - .18)]
    if not len(band):
        return low_m
    cells = np.rint(band / [.035, .035, .002]).astype(np.int64)
    z, areas = np.unique(np.unique(cells, axis=0)[:, 2], return_counts=True)
    level_m = .002 * z[areas >= .45 * areas.max()].max()
    return float(level_m)


class _Clutter:

    def __init__(self, xyz_m: np.ndarray, center_m: np.ndarray, floor_m: float) -> None:
        self.origin_m = center_m[:2] - .36
        self.top_m = np.full((121, 121), -np.inf)
        xyz_m = xyz_m[xyz_m[:, 2] > floor_m + .004]
        cells = np.rint((xyz_m[:, :2] - self.origin_m) / .006).astype(int)
        keep = ((cells > 0) & (cells < 120)).all(axis=1)
        np.maximum.at(self.top_m, tuple(cells[keep].T), xyz_m[keep, 2])
        angles = np.arange(8) * np.pi / 4.
        self.disk = np.vstack(([0., 0., 1.], np.column_stack(
            (.8 * np.cos(angles), .8 * np.sin(angles), np.full(8, .6)))))

    def gap(self, sweep_m: np.ndarray, radii_m: np.ndarray) -> np.ndarray:
        footprint = sweep_m[..., None, :2] + self.disk[:, :2] * radii_m[:, None, None]
        cells = np.clip(np.rint((footprint - self.origin_m) / .006).astype(int), 0, 120)
        height = self.top_m[cells[..., 0], cells[..., 1]]
        bottom = sweep_m[..., 2, None] - radii_m[:, None] * self.disk[:, 2]
        return (bottom - height).min(axis=-1)


@dataclass(frozen=True)
class _Section:
    center_m: np.ndarray
    yaw_rad: float
    width_m: float
    cost: float


def _sections(target_m: np.ndarray, height_m: float) -> list[_Section]:
    angles = np.arange(60) * np.pi / 60.
    xy = target_m[:, :2].astype(float)
    axes = np.array([np.cos(angles), np.sin(angles)])
    lo, hi = _bounds(xy @ axes)
    k = int(np.argmin(hi - lo))
    width = hi[k] - lo[k]
    length = (hi - lo)[(k + 30) % 60]
    center = _bounds(xy).mean(0)
    if width > .113 and .035 < height_m < .72 * width and length < 1.17 * width:
        upper = target_m[:, 2] > _bounds(target_m)[1, 2] - .022
        radial = np.linalg.norm(xy[upper] - center, axis=1)
        if len(radial) >= 16 and np.quantile(radial, .08) > .29 * width:
            wall = float(np.clip(np.ptp(_bounds(radial)), .013, .027))
            return [_Section(center + np.median(radial) * axes[:, j] * sign,
                             angles[j] + (np.pi if sign < 0 else 0.), wall, 0.)
                    for j in range(0, 60, 10) for sign in (1., -1.)]
    sections = []
    for delta in (0, -3, 3, -8, 8, -15, 15, 30):
        j = (k + delta) % 60
        across = axes[:, j]
        along = np.array([-across[1], across[0]])
        u, v = xy @ across, xy @ along
        a, b = _bounds(v)
        shift = min(.032, .23 * (b - a))
        for offset in (0., shift, -shift):
            y = .5 * (a + b) + offset
            local = u[np.abs(v - y) < .023]
            if len(local) < 8:
                if offset:
                    continue
                local = u
            left, right = _bounds(local)
            span = right - left
            if offset and span < .62 * width:
                continue
            if span > width + .025 and delta:
                continue
            mid = across * (.5 * (left + right)) + along * y
            cost = .37 * abs(offset) + .72 * abs(span - width) + .012 * np.sin(angles[j] - angles[k]) ** 2
            for yaw in (angles[j], angles[j] + np.pi):
                sections.append(_Section(mid, yaw, max(.009, span), float(cost)))
    return sections


@dataclass(frozen=True)
class _Arc:
    rotation: np.ndarray
    wrist_m: np.ndarray
    open_rad: np.ndarray
    closed_rad: np.ndarray
    sweep_m: np.ndarray
    cost: float
    rounded: bool


def _clearance(xyz_m: np.ndarray, radii_m: np.ndarray, width_m: float,
               height_m: float) -> tuple[np.ndarray, np.ndarray]:
    radius = np.linalg.norm(xyz_m[:, :2], axis=1)
    lateral = radius - .5 * width_m
    above = xyz_m[:, 2] - height_m
    normal = np.zeros_like(xyz_m)
    on_side = lateral >= above
    normal[on_side, :2] = xyz_m[on_side, :2] / np.maximum(radius[on_side, None], 1e-6)
    normal[~on_side, 2] = 1.
    return np.maximum(lateral, above) - radii_m, normal


class _Pads:

    def __init__(self, body: EmbodimentPublicSpec, home_rad: np.ndarray, *, wrist: bool = False) -> None:
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(n) for n in self.tree.active_joint_names]
        self.home_rad = home_rad[:body.arm_dof]
        self.lower, self.upper = np.asarray(body.joint_limits_rad[body.arm_dof:]).T
        self.palm = body.palm_link
        parents = {j.child: j for j in body.kinematic_joints}

        def path(link: str) -> set[str] | None:
            chain = set()
            while link != self.palm:
                if link not in parents:
                    return None
                chain.add(parents[link].name)
                link = parents[link].parent
            return chain

        spheres = [(n, c, r) for n, c, r in body.link_collision_spheres if path(n) is not None]
        if wrist and self.palm in parents and parents[self.palm].joint_type == "fixed":
            mount = parents[self.palm].parent
            spheres.extend((n, c, r) for n, c, r in body.link_collision_spheres if n == mount)
        tips = body.fingertip_links
        points = [(n, (0., 0., 0.), 0. if spheres else .008) for n in tips] + spheres
        names, offsets, radii = zip(*points, strict=True)
        self.names = names
        self.offsets_m = np.asarray(offsets)
        self.radii_m = np.asarray(radii)
        paths = [path(n) or set() for n in names]
        self.pad_radii_m = np.where([bool(p) for p in paths], np.minimum(self.radii_m, .010), self.radii_m)
        self.axes = []
        self.drives = np.zeros((5, body.hand_dof), dtype=bool)
        for edge in body.kinematic_joints:
            if edge.joint_type == "fixed":
                continue
            selected = np.array([edge.name in p for p in paths])
            if selected.any():
                idx = body.joint_names.index(edge.mimic_joint or edge.name) - body.arm_dof
                self.axes.append((edge, idx, selected))
                self.drives[:, idx] |= selected[:5]
        self.curl_rad = default_hand_closure(body)
        rest = self._fk(np.clip(np.zeros(body.hand_dof), self.lower, self.upper), np.eye(3))[0][:5]
        bent = self._fk(self.curl_rad, np.eye(3))[0][:5]
        self.thumb = int(np.argmax(np.linalg.norm(rest - np.median(rest, axis=0), axis=1)))
        self.sign = np.where(np.arange(5) == self.thumb, -1., 1.)
        self.opposed = np.array([bool(p & paths[self.thumb]) for p in paths])
        self.parallel = np.array([bool(p) for p in paths]) & ~self.opposed
        fingers = self.sign > 0.
        distal = rest[fingers].mean(0)
        if distal[2] > .75 * np.linalg.norm(distal):
            distal = np.array([0., 0., 1.])
        distal /= np.linalg.norm(distal)
        curl = (bent - rest)[fingers].mean(0)
        curl -= distal * (curl @ distal)
        if np.linalg.norm(curl) < 1e-6:
            raise ValueError("Shadow calibration has no measurable flexion")
        curl /= np.linalg.norm(curl)
        self.basis = np.stack((curl, np.cross(distal, curl), distal))

    def _fk(self, q_rad: np.ndarray, rot: np.ndarray, *, differentiate: bool = False) -> tuple[np.ndarray, np.ndarray]:
        links = self.tree.link_transforms(np.r_[self.home_rad, q_rad][self.order])
        palm = links[self.palm]
        local = rot @ palm[:3, :3].T
        frames = np.array([links[name][:3] for name in self.names])
        p = (frames[:, :, 3] - palm[:3, 3] + np.einsum("ijk,ik->ij", frames[:, :, :3], self.offsets_m)) @ local.T
        if not differentiate:
            return p, np.empty(0)
        jac = np.zeros((len(p), 3, len(q_rad)))
        for edge, idx, selected in self.axes:
            transform = links[edge.child]
            axis = local @ transform[:3, :3] @ edge.axis
            pivot = local @ (transform[:3, 3] - palm[:3, 3])
            delta = axis if edge.joint_type == "prismatic" else np.cross(axis, p[selected] - pivot)
            jac[selected, :, idx] += delta * (edge.mimic_multiplier if edge.mimic_joint else 1.)
        return p, jac

    def _fit(self, seed_rad: np.ndarray, rot: np.ndarray, origin_m: np.ndarray,
             goals_m: np.ndarray, free_wrist: bool,
             opening_m: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        weights = np.ones_like(goals_m)
        weights[:, 1] = .55
        weights[self.thumb] *= 1.65
        q = seed_rad.copy()
        for _ in range(18 if opening_m else 13):
            xyz, jac = self._fk(q, rot, differentiate=True)
            xyz += origin_m
            if free_wrist:
                jac = np.concatenate((jac, np.broadcast_to(.07 * np.eye(3), (len(jac), 3, 3))), axis=2)
            deficit = self.radii_m + .0007 - xyz[:, 2]
            into_table = deficit > 0
            matrix = np.vstack(((weights[:, :, None] * jac[:5]).reshape(15, -1), 2. * jac[into_table, 2]))
            error = np.r_[((goals_m - xyz[:5]) * weights).ravel(), 2. * deficit[into_table]]
            if opening_m:
                gap, direction = _clearance(xyz, self.pad_radii_m, *opening_m)
                blocked = gap < .005
                slope = np.einsum("ij,ijk->ik", direction[blocked], jac[blocked])
                matrix = np.vstack((matrix, 2.8 * slope))
                error = np.r_[error, 2.8 * (.005 - gap[blocked])]
            normal = matrix.T @ matrix + .006 ** 2 * np.eye(matrix.shape[1])
            rhs = matrix.T @ error
            rhs[:len(q)] += .003 ** 2 * (seed_rad - q)
            step = np.linalg.solve(normal, rhs)
            d = step[:len(q)]
            fixed = np.flatnonzero(((q <= self.lower + .0001) & (d < 0)) | ((q >= self.upper - .0001) & (d > 0)))
            if len(fixed):
                normal[fixed, fixed] += 1.
                step = np.linalg.solve(normal, rhs)
            step /= max(1., np.max(np.abs(step)) / .23)
            q = np.clip(q + step[:len(q)], self.lower, self.upper)
            if free_wrist:
                origin_m = origin_m + .07 * step[-3:]
            if np.max(np.abs(step)) < .0005:
                break
        return q, origin_m

    def squeeze(self, closed_rad: np.ndarray, rotation: np.ndarray, origin_m: np.ndarray) -> np.ndarray:
        xyz, jac = self._fk(closed_rad, rotation, differentiate=True)
        xyz += origin_m
        target = np.zeros((5, 3))
        target[:, 0] = -.006 * self.sign
        weights = np.array([1., .65, 2.4])
        matrix = (jac[:5] * weights[None, :, None]).reshape(15, -1)
        rhs = target.ravel()
        clearance = xyz[:, 2] - self.radii_m
        near = clearance < .004
        matrix = np.vstack((matrix, 1.5 * jac[near, 2]))
        rhs = np.r_[rhs, np.zeros(near.sum())]
        lo = np.maximum(-.10, self.lower - closed_rad)
        hi = np.minimum(.10, self.upper - closed_rad)
        delta = np.zeros_like(closed_rad)
        free = np.ones(len(delta), dtype=bool)
        for _ in range(5):
            active = matrix[:, free]
            normal = active.T @ active + np.eye(active.shape[1]) * .010 ** 2
            proposal = delta.copy()
            proposal[free] = np.linalg.solve(normal, active.T @ (rhs - matrix[:, ~free] @ delta[~free]))
            delta = np.clip(proposal, lo, hi)
            clipped = proposal != delta
            if not clipped.any():
                break
            free &= ~clipped
        predicted = jac[:5] @ delta
        for ray, indices in enumerate(self.drives):
            if predicted[ray, 0] * self.sign[ray] > -.0005:
                delta[indices] = 0.
            delta[indices] *= .0014 / max(.0014, abs(predicted[ray, 2]))
        for _ in range(4):
            revised = self._fk(closed_rad + delta, rotation)[0] + origin_m
            if (revised[:, 2] - self.radii_m).min() >= -.0005:
                return delta
            delta *= .5
        return np.zeros_like(delta)

    def seat(self, width_m: float, height_m: float, pitch_deg: float, rounded: bool = False,
             *, compact: bool = False) -> _Arc:
        rot = palmar_grasp_basis(0., pitch_deg) @ self.basis
        seed = self.curl_rad * .66
        start = self._fk(seed, rot)[0][:5]
        y = start[:, 1] - start[self.sign > 0., 1].mean()
        y[self.thumb] = 0.
        if rounded:
            y *= .82
        if compact:
            y *= .72
        z = np.clip(.38 * height_m, .006, .023) + .72 * max(0., height_m - .062)
        goals = np.column_stack((self.sign * (.5 * width_m + .005), y, np.full(5, z)))
        q, origin = self._fit(seed, rot, (goals - start).mean(0), goals, True)
        pre, press = goals.copy(), goals.copy()
        pre[:, 0] += self.sign * (.009 if compact else .015)
        pre[:, 2] += .003
        press[:, 0] -= self.sign * np.clip(.36 * width_m, .010, .021)
        press[:, 2] -= .001
        if rounded:
            radius = .5 * width_m
            inset = radius - np.sqrt(np.maximum(0., radius ** 2 - y ** 2))
            press[:, 0] -= self.sign * np.minimum(inset, .008)
        opening = (width_m, height_m) if rounded else None
        opened, origin = self._fit(q, rot, origin, pre, rounded, opening)
        closed = self._fit(q, rot, origin, press, False)[0]
        sweep = np.stack([self._fk(row, rot)[0] for row in np.linspace(opened, closed, 9)]) + origin
        edge_cost = 0.
        if height_m < min(.029, .55 * width_m) and not rounded:
            gaps = _clearance_edge(sweep, self.pad_radii_m, width_m, height_m)
            opposing = gaps[:, self.opposed].min(1)
            parallel = gaps[:, self.parallel].min(1)
            loss = np.maximum(opposing, parallel)
            if loss[-1] > -.002 and loss[-2] < loss[-1] - .0008:
                closed = opened + .875 * (closed - opened)
                sweep = np.stack([self._fk(row, rot)[0] for row in np.linspace(opened, closed, 9)]) + origin
                loss[-1] = loss[-2]
            edge_cost = 1.8 * max(.002 + loss[-1], 0.) + max(0., -.002 - gaps[0].min())
        floor_gap = (sweep[:, :, 2] - self.radii_m).min()
        raise_m = max(0., .0005 - floor_gap)
        if compact and height_m < .016:
            pad_gap = (sweep[:, :, 2] - self.pad_radii_m).min()
            rise = np.median(sweep[4, :5, 2]) - .5 * height_m
            raise_m = max(-.003 - floor_gap, .0005 - pad_gap, -max(0., rise))
        sweep[:, :, 2] += raise_m
        origin[2] += raise_m
        errors = np.linalg.norm(sweep[[0, -1], :5] - [pre, press], axis=2)
        cost = errors.mean() + .5 * errors[:, self.thumb].mean() + 1.5 * raise_m + edge_cost
        if rounded:
            gap = _clearance(sweep[0], self.pad_radii_m, width_m, height_m)[0]
            cost += 2. * max(0., .004 - gap.min())
            cost += np.ptp(sweep[-1, :5, 2])
        return _Arc(rot, origin, opened, closed, sweep, float(cost), rounded)


@dataclass(frozen=True)
class _Pose:
    arc: _Arc
    xyz_m: np.ndarray
    rotation: np.ndarray
    sweep_m: np.ndarray
    cost: float


def _clearance_edge(sweep_m: np.ndarray, radii_m: np.ndarray, width_m: float, height_m: float) -> np.ndarray:
    side = abs(sweep_m[:, :, 0]) - .5 * width_m
    top = sweep_m[:, :, 2] - height_m
    return np.maximum(side, top) - radii_m


def _near_sections(target_m: np.ndarray, base_m: np.ndarray) -> list[_Section]:
    xy = target_m[:, :2]
    center = _bounds(xy).mean(0)
    heading = np.arctan2(*(center - base_m[:2])[::-1])
    sections = []
    for yaw in heading + np.deg2rad([0., -18., 18., -36., 36., -54., 54.]):
        across = np.array([np.cos(yaw), np.sin(yaw)])
        along = np.array([-across[1], across[0]])
        x, y = (xy - center) @ across, (xy - center) @ along
        shift = np.sign((base_m[:2] - center) @ along) * min(.033, .28 * np.ptp(_bounds(y)))
        for offset in (shift, 0.):
            band = x[abs(y - offset) < .025]
            if len(band) < 6:
                continue
            lo, hi = _bounds(band)
            width = hi - lo
            if not .009 <= width <= .14:
                continue
            mid = center + along * offset + across * ((lo + hi) / 2.)
            sections.append(_Section(mid, yaw, float(width), .2 * abs(offset) + .3 * width))
    return sections


def _contact_fit(local_m: np.ndarray, tips_m: np.ndarray, sign: np.ndarray) -> tuple[float, float]:
    middle = tips_m[5, :5]
    near = ((abs(local_m[:, None, 1] - middle[:, 1]) <= .011)
            & (abs(local_m[:, None, 2] - middle[:, 2]) <= .012))
    walls = np.full(5, np.nan)
    for k in range(5):
        points = local_m[near[:, k], 0] * sign[k]
        if len(points) >= 5:
            walls[k] = _bounds(points)[1]
    parallel = (sign > 0.) & np.isfinite(walls)
    thumb = int(np.argmin(sign))
    if np.count_nonzero(parallel) < 2 or not np.isfinite(walls[thumb]):
        return 0., .025 if np.isfinite(walls).any() else 0.
    gaps = tips_m[:, :5, 0] * sign - walls
    fingers = np.partition(gaps[:, parallel], 1, axis=1)[:, 1]
    opposed = gaps[:, thumb]
    shifts = np.arange(-8, 9) * .001
    thumb_gap = opposed[:, None] - shifts
    finger_gap = fingers[:, None] + shifts
    early = np.maximum(0., .007 - np.minimum(thumb_gap[0], finger_gap[0]))
    late = np.maximum(0., np.maximum(thumb_gap[-1], finger_gap[-1]) + .005)
    imbalance = abs(thumb_gap[4] - finger_gap[4])
    prices = 1.5 * early + 1.8 * late + .38 * np.maximum(0., imbalance - .004) + .35 * abs(shifts)
    lateral = middle[parallel, 1] - middle[thumb, 1]
    prices += max(0., lateral.min(), -lateral.max())
    choice = int(np.argmin(prices))
    return float(shifts[choice]), float(prices[choice])


def _poses(pads: _Pads, target_m: np.ndarray, field: _Clutter, floor_m: float,
           base_m: np.ndarray | None = None, *, compact: bool = False, strip: _Strip | None = None) -> list[_Pose]:
    low, high = _bounds(target_m)
    height = max(.009, high[2] - floor_m)
    sections = _sections(target_m, height)
    width = sections[0].width_m
    rim = width < .03 and np.min(high[:2] - low[:2]) > .11
    bottom = high[2] - .04 if rim else max(floor_m, low[2] - .012)
    radius = np.linalg.norm(target_m[:, :2] - .5 * (low[:2] + high[:2]), axis=1)
    outer = np.quantile(radius, .96)
    rounded = bool(not rim and outer < .56 * width and height > .32 * width)
    if strip is not None:
        width = strip.width_m
        along = np.array([-np.sin(strip.yaw_rad), np.cos(strip.yaw_rad)])
        offsets = (0., -.009, .009) if strip.wall_height_m is not None else (0.,)
        sections = [_Section(strip.center_m + offset * along, strip.yaw_rad + flip + turn,
                             width, .02 * abs(turn) + abs(offset))
                    for offset in offsets for flip in (0., np.pi)
                    for turn in (0., -.10, .10, -.30, .30, -.45, .45)]
        compact = True
    elif base_m is not None:
        sections = _near_sections(target_m, base_m)
        if not sections:
            return []
        width = float(np.median([s.width_m for s in sections]))
        bottom = max(floor_m, low[2] - .012)
        pitches = (4., 9., 17., 27.)
    elif height < min(.029, .55 * width) and not rounded:
        pitches = (12., 17., 22., 27., 32., 40.)
    else:
        pitches = (12., 22., 32., 40.)
    if compact:
        pitches = (5., 15., 25., 36.)
    if strip is None and not rim and base_m is None and (compact or width > .085 or height < .033):
        centers, rotations, widths = _pinch_axes(target_m, bottom, height < .033)
        for center, rot, span in zip(centers, rotations, widths, strict=True):
            if abs(span - width) <= .012:
                angle = float(np.arctan2(rot[1, 0], rot[0, 0]))
                sections.append(_Section(center[:2], angle, float(span), .72 * abs(span - width)))
    depth = high[2] - bottom
    if strip is not None and strip.wall_height_m is not None:
        depth = min(depth, strip.wall_height_m)
    if _low_edge(target_m, bottom, _footprint(target_m)):
        depth = min(depth, .028)
    fits = [pads.seat(width, depth, pitch, rounded, compact=compact) for pitch in pitches]
    options = []
    for section in sections:
        c, s = np.cos(section.yaw_rad), np.sin(section.yaw_rad)
        turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        origin = np.r_[section.center_m, bottom]
        local = (target_m - origin) @ turn
        for arc in fits:
            shift, contact = (0., 0.) if rim else _contact_fit(local, arc.sweep_m, pads.sign)
            seat = origin + shift * turn[:, 0]
            sweep = arc.sweep_m @ turn.T + seat
            gap = field.gap(sweep, pads.radii_m).min(axis=0)
            overlap = np.clip(.007 - gap, 0., .035)
            risk = 1.6 * overlap.max() + .12 * overlap.sum()
            if strip is not None and strip.wall_height_m is not None:
                risk += max(0., -gap.min())
            score = section.cost + arc.cost + risk + contact + .55 * abs(section.width_m - width)
            options.append(_Pose(arc, seat + turn @ arc.wrist_m, turn @ arc.rotation, sweep, float(score)))
    return sorted(options, key=lambda o: o.cost)


@dataclass(frozen=True)
class _Motion:
    path_rad: np.ndarray
    close: int
    lift: int
    grip: _Pose


def _alternatives(poses: list[_Pose], pads: _Pads, field: _Clutter, surface: _Clutter,
                  reference: _Pose | None, index: int) -> list[_Pose]:
    options = []
    for pose in poses:
        sweep = pose.sweep_m
        space = field.gap(sweep, pads.radii_m).min()
        if space < .002:
            continue
        opening = surface.gap(sweep[0], pads.pad_radii_m).min()
        if opening < .001:
            continue
        contact = surface.gap(sweep[3:, :5], np.full(5, .010)).min(0)
        if contact[pads.thumb] > .003 or not np.any(contact[pads.sign > 0.] < .003):
            continue
        price = pose.cost + .6 * max(0., .016 - space) + .5 * max(0., .007 - opening)
        if reference is not None:
            axis = (reference.rotation @ reference.arc.rotation.T)[:, 0]
            other = (pose.rotation @ pose.arc.rotation.T)[:, 0]
            shift = (sweep[4, :5] - reference.sweep_m[4, :5]).mean(0)
            side = float(shift @ np.array([-axis[1], axis[0], 0.]))
            turn = float(axis @ other)
            if abs(side) < .012 and turn > .91:
                continue
            price += .55 * max(0., .020 - abs(side))
            if side * (-1 if index % 2 else 1) > 0.:
                price += .004
        options.append(_Pose(pose.arc, pose.xyz_m, pose.rotation, sweep, float(price)))
    return sorted(options, key=lambda pose: pose.cost)


def _retime(home_rad: np.ndarray, knots_rad: np.ndarray, grip: _Pose,
            step_rad: np.ndarray, limits_rad: np.ndarray) -> _Motion | None:
    arc = grip.arc
    pre, post = arc.open_rad, arc.closed_rad
    reach = np.r_[knots_rad[-1], pre]
    rows = [home_rad + quintic(np.linspace(0., 1., 96))[:, None] * (reach - home_rad)]
    grid = np.linspace(0., 1., len(knots_rad))
    for hand, count, descending in ((pre, 72, True), (post, 98, False)):
        phase = quintic(np.linspace(0., 1., count + 1)[1:])
        arm = cubic_spline_eval(grid, knots_rad, 1. - phase if descending else phase)
        rows.append(np.column_stack((arm, np.broadcast_to(hand, (count, len(hand))))))
        if descending:
            closing = quintic(np.linspace(0., 1., 61)[1:])[:, None]
            rows.append(np.column_stack((np.tile(knots_rad[0], (len(closing), 1)), pre + closing * (post - pre))))
    path = np.clip(np.vstack(rows), *limits_rad.T)
    ticks = np.max(np.abs(np.diff(path, axis=0)) / step_rad, axis=1)
    budget = _MOVE - _SETTLE
    if ticks.sum() >= budget:
        return None
    time = np.r_[0., np.cumsum(ticks + (budget - ticks.sum()) / len(ticks))]
    end = len(rows[0]) + len(rows[1])
    phase = np.clip((np.arange(len(path)) - end + 1) / len(rows[1]) + 1., 0., 1.)
    time += _SETTLE * quintic(np.clip((phase - .40) / .60, 0., 1.))
    sampled = np.stack([np.interp(np.arange(1, _MOVE + 1), time, joint) for joint in path.T], axis=1)
    close, lift = np.ceil(time[np.cumsum([len(v) for v in rows[:3]])[1:] - 1]).astype(int)
    return _Motion(sampled, int(close), int(lift), grip)


class Candidate:

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        self.body, = bodies
        body = self.body
        if body.hand_dof != 22 or len(body.fingertip_links) != 5 or not body.kinematic_joints:
            raise ValueError("expected calibrated 22-joint Shadow hand with five fingertips")
        self.chain = arm_hand_chain_from_embodiment(body)
        self.base = body.base_pose_world
        self.n = body.arm_dof
        self.limits, self.step_rad = _command_limits(self.body)
        thumb = np.array([name[-4:-1] == "THJ" for name in body.joint_names])
        margin = np.where(thumb, .027, .013)
        margin[:self.n] = 0.
        margin = np.minimum(margin, .08 * np.ptp(self.limits, axis=1))
        self.safe_rad = self.limits + np.column_stack((margin, -margin))
        flexion = np.array([name.endswith(("FFJ2", "MFJ2", "RFJ2", "LFJ2", "THJ5"))
                            for name in body.joint_names])
        reserve = np.minimum(np.where(thumb, 2., 3.) * self.step_rad, .10 * np.ptp(self.limits, axis=1))
        self.safe_rad[flexion, 1] -= np.maximum(0., reserve[flexion] - margin[flexion])
        self.lag_cap_rad = np.where(thumb, .12, .18)
        self.lag_cap_rad[:self.n] = .075
        self.bias_rad = np.zeros(body.hand_dof)
        self.balance_rad = np.zeros(body.hand_dof)
        self.reserve_rad = np.zeros(body.hand_dof)
        self.takeup_rad = np.zeros(body.hand_dof)
        self.loaded = False
        self.relief = np.zeros(body.hand_dof, dtype=bool)
        self.anchor_m: np.ndarray | None = None
        self.previous_m: np.ndarray | None = None
        self.velocity_m_s = np.zeros(3)
        self.motion: _Motion | None = None
        self.retry_index = 0
        self.jammed = np.zeros(5, dtype=bool)
        self.stalled = np.zeros(body.hand_dof, dtype=int)
        self.approach_rad = np.zeros(body.hand_dof)

    def begin_retry(self, index: int) -> None:
        if type(index) is not int or index < 1 or self.retry_index or hasattr(self, "last_rad"):
            raise ValueError("expected one positive retry index before tick zero")
        self.retry_index = index

    def _ik(self, seed: np.ndarray, xyz: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = inverse_kinematics(self.chain, seed, xyz, rot, self.base, joint_limits_rad=self.limits[:self.n])
        actual, rotation = forward_kinematics(self.chain, q, self.base)
        error = np.linalg.norm(actual - xyz, axis=1) + .25 * np.linalg.norm(rotation - rot, axis=(1, 2))
        return q, error

    def _plan(self, frame: CloudFrame) -> _Motion | None:
        target = _surface(frame.targets_m[0])
        lo, hi = _bounds(target)
        self.center_m = (lo + hi) / 2.
        self.extent_m = hi - lo
        self.floor_m = max(_support(frame.environment_m, lo[2]), lo[2] - .003)
        self.field = _Clutter(frame.environment_m, self.center_m, self.floor_m)
        columns = _Columns(frame.environment_m, self.center_m[:2], self.floor_m)
        strip = _exposed_strip(target, columns, self.floor_m, _footprint(target))
        route = self._select(target, self.retry_index, strip)
        if route is None and self.retry_index:
            route = self._select(target, 0, strip)
        if route is not None:
            arc = route.grip.arc
            self.reserve_rad = self.pads.squeeze(arc.closed_rad, arc.rotation, arc.wrist_m)
        return route

    def _select(self, target: np.ndarray, retry: int, strip: _Strip | None) -> _Motion | None:
        self.pads = _Pads(self.body, self.last_rad, wrist=bool(retry))
        if strip is not None and not retry:
            poses = _poses(self.pads, target, self.field, self.floor_m, strip=strip)
            route = self._search(poses, target, True)
            if route is not None:
                return route
        reference = None
        nominal = None
        searches = [(None, False), (np.asarray(self.base.xyz_m), False)]
        if retry:
            searches.insert(1 if retry % 2 else 0, (None, True))
        elif self.extent_m[2] < min(.040, .55 * _footprint(target)[2]):
            searches.insert(0, (None, True))
        for base, compact in searches:
            poses = _poses(self.pads, target, self.field, self.floor_m, base, compact=compact)
            if retry and poses:
                if reference is None:
                    nominal = self._search(poses, target, base is not None)
                    reference = nominal.grip if nominal else poses[0]
                surface = _Clutter(target, self.center_m, self.floor_m)
                poses = _alternatives(poses, self.pads, self.field, surface, reference, retry)
            if poses:
                route = self._search(poses, target, base is not None, retry=bool(retry))
                if route is not None:
                    return route
        return nominal

    def _search(self, poses: list[_Pose], target: np.ndarray, extended: bool, *, retry: bool = False) -> _Motion | None:
        check = poses[0].arc.rounded or extended or retry
        target_field = _Clutter(target, self.center_m, self.floor_m) if check else None
        xyz = np.stack([p.xyz_m for p in poses])
        rot = np.stack([p.rotation for p in poses])
        home = self.last_rad[:self.n]
        seeds = [np.tile(home, (len(poses), 1))]
        if self.n == 7:
            delta = xyz[:, :2] - self.base.xyz_m[:2]
            for angles in ((.35, 0., 1.25, 0., .9, 0.), (1.8, 0., -1.3, 0., 2., 0.)):
                seeds.append(np.column_stack((np.arctan2(delta[:, 1], delta[:, 0]),
                                              np.tile(angles, (len(poses), 1)))))
        xyz = np.tile(xyz, (len(seeds), 1))
        rot = np.tile(rot, (len(seeds), 1, 1))
        land, residual = self._ik(np.vstack(seeds), xyz, rot)
        cost = np.tile([p.cost for p in poses], len(seeds))
        if not retry:
            contacts = np.stack([pose.sweep_m[5, :5] for pose in poses])
            error = _opposition_error(target, contacts, self.pads.thumb)
            cost += np.tile(np.maximum(error - .004, 0.), len(seeds))
        cost += 2. * residual + .00008 * np.max(np.abs(land - home) / self.step_rad[:self.n], axis=1)
        viable = np.flatnonzero(residual < .004)
        ranked = viable[np.argsort(cost[viable], kind="stable")]
        if not len(ranked):
            return None
        for ids, retreat_m in ((ranked[:36], 0.), (ranked[36:], 0.), (ranked, .055)):
            if not len(ids):
                continue
            route = self._route(ids, land, xyz, rot, cost, poses, target_field, retreat_m, retry)
            if route is not None:
                return route
        if extended:
            return self._route(ranked, land, xyz, rot, cost, poses, target_field, .095, retry)
        return None

    def _route(self, ids: np.ndarray, land: np.ndarray, xyz: np.ndarray, rot: np.ndarray,
               cost: np.ndarray, poses: list[_Pose], target_field: _Clutter | None,
               retreat_m: float, retry: bool) -> _Motion | None:
        knots = [land[ids]]
        active = np.ones(len(ids), dtype=bool)
        routes = []
        inward = self.base.xyz_m[:2] - xyz[ids, :2]
        inward *= retreat_m / np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), .055)
        for i in range(1, 6):
            goal = xyz[ids] + [0., 0., .036 * i]
            goal[:, :2] += inward * (i / 5. if retreat_m > .055 else max(0., (i - 1) / 4.))
            q, error = self._ik(knots[-1], goal, rot[ids])
            active &= (error < .003) & (np.max(abs(q - knots[-1]), axis=1) < .57)
            if not active.any():
                break
            knots.append(q)
            if i < 4:
                continue
            for k in np.flatnonzero(active):
                idx = ids[k]
                if routes and cost[idx] + .012 * (5 - i) >= min(price for price, _ in routes):
                    break
                grip = poses[idx % len(poses)]
                motion = _retime(self.last_rad, np.array([row[k] for row in knots]), grip, self.step_rad, self.limits)
                if motion is None:
                    continue
                reach = motion.path_rad[:motion.close:8]
                p, r = forward_kinematics(self.chain, reach[:, :self.n], self.base)
                hand = np.stack([self.pads._fk(v[self.n:], orientation)[0]
                                 for v, orientation in zip(reach, r, strict=True)]) + p[:, None, :]
                if (hand[:, :, 2] - self.pads.radii_m).min() < self.floor_m - .003:
                    continue
                gap = self.field.gap(hand, self.pads.radii_m).min()
                if retry and gap < .002:
                    continue
                score = cost[idx] + .012 * (5 - i) + np.clip(.003 - gap, 0., .04)
                if target_field is not None:
                    clearance = target_field.gap(hand, self.pads.pad_radii_m).min()
                    if retry and clearance < 0.:
                        continue
                    score += np.clip(.002 - clearance, 0., .008)
                routes.append((score, motion))
                if gap >= 0.:
                    break
        if not routes:
            return None
        return min(routes, key=lambda item: item[0])[1]

    def _track(self, measured_rad: np.ndarray, goal_rad: np.ndarray) -> np.ndarray:
        error = self.last_rad - measured_rad
        window = self.lag_cap_rad
        blocked = np.abs(error) >= .95 * window
        drive = np.clip(goal_rad - measured_rad, -window, window)
        drive[blocked] = np.clip(drive[blocked], -.7 * window[blocked], .7 * window[blocked])
        if np.any(blocked[:self.n]):
            drive[:self.n] = np.clip(error[:self.n], -.5 * window[:self.n], .5 * window[:self.n])
        bounded = np.clip(measured_rad + drive, *self.safe_rad.T)
        margin = np.minimum(measured_rad - self.limits[:, 0], self.limits[:, 1] - measured_rad)
        pushed = (margin < .008) & (np.abs(error) > .02)
        pushed[:self.n] = False
        if pushed.any():
            interior = np.mean(self.limits[pushed], axis=1)
            away = measured_rad[pushed] + .038 * np.sign(interior - measured_rad[pushed])
            bounded[pushed] = np.where(interior > measured_rad[pushed], np.maximum(away, bounded[pushed]),
                                       np.minimum(away, bounded[pushed]))
            bounded = np.clip(bounded, *self.safe_rad.T)
        self.last_rad += np.clip(bounded - self.last_rad, -self.step_rad, self.step_rad)
        return np.clip(self.last_rad, *self.limits.T)

    def _settle(self, frame: CloudFrame, motion: _Motion, command: np.ndarray) -> None:
        grip = motion.grip
        center_m = grip.sweep_m[0, :5].mean(0)
        offset_m = grip.rotation.T @ (center_m - grip.xyz_m)
        arm = frame.q_rad[:self.n]
        delta_rad = .0001 * np.eye(self.n)
        probe = np.vstack((arm, command[:self.n], command[:self.n] + delta_rad))
        palm, rotation = forward_kinematics(self.chain, probe, self.base)
        tips = palm + rotation @ offset_m
        if self.previous_m is not None:
            self.velocity_m_s += .35 * (_HZ * (tips[0] - self.previous_m) - self.velocity_m_s)
        self.previous_m = tips[0]
        remaining = motion.close - frame.tick
        envelope = np.clip(min((72. - remaining) / 16., (remaining + 14.) / 14.), 0., 1.)
        if envelope == 0.:
            return
        velocity = self.velocity_m_s / _HZ
        drift = tips[1] - tips[0]
        correction = .45 * drift - 6. * velocity
        correction[:2] *= min(1., .020 / max(np.linalg.norm(correction[:2]), 1e-9))
        height = tips[0, 2] - center_m[2]
        correction[2] = np.clip(-6. * velocity[2] - .54 * max(0., height), 0., .014)
        jac = (tips[2:] - tips[1]).T / .0001
        normal = jac @ jac.T + .055 ** 2 * np.eye(3)
        step = jac.T @ np.linalg.solve(normal, correction)
        command[:self.n] += envelope * step / max(1., np.max(abs(step)) / .038)

    def _recenter(self, frame: CloudFrame, motion: _Motion, observed_m: np.ndarray) -> None:
        offset = observed_m - self.center_m
        offset[2] = 0.
        distance = np.linalg.norm(offset)
        if not .0025 < distance < .05:
            return
        until = max(motion.close - frame.tick, min(18, motion.lift - frame.tick))
        delta = offset * min(1., .008 / distance, .00065 * until / distance)
        field = _Clutter(frame.environment_m, observed_m, self.floor_m)
        sweep = motion.grip.sweep_m + self.center_m - self.initial_m
        if self.retry_index and field.gap(sweep + delta, self.pads.radii_m).min() < .002:
            return
        if field.gap(sweep + delta, self.pads.radii_m).min() < min(0., field.gap(sweep, self.pads.radii_m).min()):
            return
        path = motion.path_rad[frame.tick:, :self.n]
        select = np.unique(np.r_[np.arange(0, len(path), 12), until, motion.lift - frame.tick, len(path) - 1])
        xyz, rot = forward_kinematics(self.chain, path[select], self.base)
        shifted, err = self._ik(path[select], xyz + delta, rot)
        if err.max() > .0015:
            return
        ramp = quintic(np.minimum(np.arange(len(path)) / until, 1.))
        corrected = path + ramp[:, None] * cubic_spline_eval(select, shifted - path[select], np.arange(len(path)))
        if (np.abs(np.diff(corrected, axis=0)) <= self.step_rad[:self.n]).all():
            path[:] = np.clip(corrected, *self.limits[:self.n].T)
            self.center_m += delta

    def _balance(self, frame: CloudFrame, motion: _Motion, center_m: np.ndarray, command: np.ndarray) -> None:
        arc = motion.grip.arc
        across = (motion.grip.rotation @ arc.rotation.T)[:, 0]
        delta = float((center_m - self.center_m) @ across)
        direction = np.clip((abs(delta) - .002) / .010, 0., 1.) * np.sign(delta)
        stroke = arc.closed_rad - arc.open_rad
        side = np.sign(self.pads.sign @ self.pads.drives)
        lag = (self.last_rad[self.n:] - frame.q_rad[self.n:]) * np.sign(stroke)
        correction = .17 * direction * side
        correction *= np.where(correction > 0., np.clip(1. - lag / .10, 0., 1.), 1.)
        target = np.clip(correction * stroke, -.10, .10)
        if frame.tick < motion.lift:
            self.balance_rad += np.clip(.25 * (target - self.balance_rad), -.009, .009)
        else:
            self.balance_rad *= .94
        command[self.n:] += self.balance_rad

    def _acquire(self, frame: CloudFrame, motion: _Motion, center_m: np.ndarray, command: np.ndarray) -> None:
        grip = motion.grip
        basis = grip.rotation @ grip.arc.rotation.T
        stroke = grip.arc.closed_rad - grip.arc.open_rad
        measured = frame.q_rad[self.n:]
        error = self.last_rad[self.n:] - measured
        lag = np.max(self.pads.drives * abs(error), axis=1)
        goal = np.zeros_like(measured)
        if frame.tick < motion.lift:
            palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
            hand = self.pads._fk(measured, rotation[0])[0] + palm[0]
            tips = hand[:5] @ basis
            surface = _surface(frame.targets_m[0]) @ basis
            gap = np.full(5, np.inf)
            for k, tip in enumerate(tips):
                near = (abs(surface[:, 1] - tip[1]) < .012) & (abs(surface[:, 2] - tip[2]) < .012)
                if near.sum() >= 5:
                    wall = _bounds(self.pads.sign[k] * surface[near, 0])[1]
                    gap[k] = self.pads.sign[k] * tip[0] - wall
            thumb = self.pads.thumb
            fingers = self.pads.sign > 0.
            parallel = np.partition(gap[fingers], 1)[1]
            other = np.where(fingers, gap[thumb], parallel)
            drift = float((center_m - self.center_m) @ basis[:, 0])
            pushed = self.pads.sign * drift < -.003
            missing = other > .013
            stalled = (lag > .085) & (pushed | missing | (lag > .13))
            free = (lag < .044) & (gap > .010) & (gap < .035) & (other < .011)
            if free.any():
                field = _Clutter(frame.environment_m, center_m, self.floor_m)
                gap_m = field.gap(hand, self.pads.radii_m).min()
                if gap_m >= .005 and self.field.gap(grip.sweep_m, self.pads.radii_m).min() >= .005:
                    advance = np.any(self.pads.drives[free], axis=0)
                    travel = grip.arc.closed_rad - command[self.n:]
                    goal[advance] = np.sign(stroke[advance]) * np.minimum(
                        np.maximum(travel[advance] * np.sign(stroke[advance]), 0.), .09 * abs(stroke[advance]))
            brake = np.any(self.pads.drives[stalled], axis=0)
            goal[brake] = -.25 * np.clip(error[brake], -.14, .14)
        self.approach_rad += np.clip(goal - self.approach_rad, -.006, .006)
        blocked = np.any(self.pads.drives[lag >= .044], axis=0)
        advance = self.approach_rad * stroke > 0.
        self.approach_rad[advance & (blocked | (goal * stroke <= 0.))] = 0.
        drive = command[self.n:] - measured
        self.approach_rad[blocked] = np.clip(self.approach_rad[blocked],
                                             np.minimum(-drive[blocked], 0.), np.maximum(-drive[blocked], 0.))
        command[self.n:] += self.approach_rad

    def _unload(self, frame: CloudFrame, motion: _Motion, command: np.ndarray) -> None:
        measured = frame.q_rad[self.n:]
        lag = np.max(self.pads.drives * abs(self.last_rad[self.n:] - measured), axis=1)
        self.jammed = (lag > .092) | (self.jammed & (lag > .045))
        held = np.any(self.pads.drives[self.jammed], axis=0)
        if held.any():
            self.bias_rad[held] = 0.
            self.balance_rad[held] = 0.
            self.takeup_rad[held] = 0.
            arc = motion.grip.arc
            stroke = arc.closed_rad - arc.open_rad
            direction = np.sign(stroke[held])
            drive = command[self.n:][held] - measured[held]
            cap = .055 if self.loaded else .026
            drive = np.clip(drive, -cap, cap)
            if not self.loaded:
                drive = np.where(direction * drive > 0., 0., drive)
            command[self.n:][held] = measured[held] + drive

    def _load(self, frame: CloudFrame, motion: _Motion, center_m: np.ndarray, command: np.ndarray) -> None:
        palm, rotation = forward_kinematics(self.chain, frame.q_rad[None, :self.n], self.base)
        local = (center_m - palm[0]) @ rotation[0]
        if self.anchor_m is None or frame.tick < motion.lift:
            self.anchor_m = local
        slip_m = (self.anchor_m - local) @ rotation[0].T
        slip = float(np.clip((slip_m[2] - .003) / .014, 0., 1.))
        arc = motion.grip.arc
        stroke = arc.closed_rad - arc.open_rad
        lag = (command[self.n:] - frame.q_rad[self.n:]) * np.sign(stroke)
        pressure = np.clip((lag - .055) / .12, 0., 1.)
        preload = np.clip((frame.tick - motion.lift + 5.) / 25., 0., 1.)
        gain = preload * (.085 + .22 * slip) * (1. - pressure) - .12 * pressure
        if frame.tick >= motion.lift and frame.tick % 6 == 0:
            field = _Clutter(frame.environment_m, self.initial_m, self.floor_m)
            rising = np.isfinite(self.field.top_m) & (field.top_m > self.field.top_m + .012)
            field.top_m[~rising] = -np.inf
            tips = self.pads._fk(frame.q_rad[self.n:], rotation[0])[0][:5] + palm[0]
            occupied = field.gap(tips, np.full(5, .017)) < .003
            occupied[self.pads.thumb] = False
            self.relief = np.any(self.pads.drives[occupied], axis=0)
        if self.loaded and center_m[2] > self.initial_m[2] + .006:
            holding = abs(self.last_rad[self.n:] - frame.q_rad[self.n:]) < .9 * self.lag_cap_rad[self.n:]
            gain[holding] = np.maximum(gain[holding], .085)
        gain[self.relief] = -.16
        desired = np.clip(gain * stroke, -.115, .115)
        self.bias_rad += np.clip(.18 * (desired - self.bias_rad), -.005, .005)
        command[self.n:] += self.bias_rad
        measured_lag = abs(self.last_rad[self.n:] - frame.q_rad[self.n:])
        ray_lag = np.max(self.pads.drives * measured_lag, axis=1)
        free = np.clip((.065 - ray_lag) / .045, 0., 1.)
        available = np.min(np.where(self.pads.drives, free[:, None], 1.), axis=0)
        ramp = np.clip((frame.tick - motion.lift + 20.) / 25., 0., 1.)
        reserve = self.reserve_rad * ramp * available * (.78 + .22 * slip)
        rise_m = center_m[2] - self.initial_m[2]
        if frame.tick >= motion.lift and rise_m > .012 and abs(slip_m[2]) < .018:
            self.loaded = True
        if self.loaded and rise_m > .006:
            keep = (measured_lag < .9 * self.lag_cap_rad[self.n:]) & (abs(self.takeup_rad) > abs(reserve))
            reserve[keep] = self.takeup_rad[keep]
        reserve[self.relief] = 0.
        self.takeup_rad += np.clip(reserve - self.takeup_rad, -.006, .004)
        command[self.n:] += self.takeup_rad

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self.last_rad = np.clip(frame.q_rad, *self.limits.T)
            self.motion = self._plan(frame)
            self.initial_m = self.center_m.copy()
        motion = self.motion
        if motion is None:
            return self.last_rad.copy()
        rounded = motion.grip.arc.rounded
        closing = frame.tick >= (motion.close if rounded else (motion.close + motion.lift) // 2)
        late = rounded and frame.tick >= motion.close - 30
        stop = motion.lift - 20 if rounded else motion.close - 26
        recenter = 18 <= frame.tick < stop and frame.tick % (9 if late else 18) == 0
        if recenter or closing:
            low, high = _bounds(_surface(frame.targets_m[0]))
            center = (low + high) / 2.
            if recenter and np.max(abs(high - low - self.extent_m)) < .012:
                self._recenter(frame, motion, center)
        goal = motion.path_rad[min(frame.tick, _MOVE - 1)].copy()
        if motion.close - 72 <= frame.tick < motion.close + 14:
            self._settle(frame, motion, goal)
        if closing:
            if rounded:
                self._balance(frame, motion, center, goal)
            self._load(frame, motion, center, goal)
            if not self.retry_index and frame.tick < motion.lift + 18:
                self._acquire(frame, motion, center, goal)
        if not self.retry_index and motion.close <= frame.tick < motion.lift and not self.loaded:
            lag = self.last_rad[self.n:] - frame.q_rad[self.n:]
            self.stalled = np.where(abs(lag) > .9 * self.lag_cap_rad[self.n:], self.stalled + 1, 0)
            blocked = (self.stalled >= 6) & (lag * (goal[self.n:] - frame.q_rad[self.n:]) > 0.)
            if blocked.any():
                drive = goal[self.n:] - frame.q_rad[self.n:]
                goal[self.n:][blocked] = frame.q_rad[self.n:][blocked] + np.clip(drive[blocked], -.075, .075)
        if self.retry_index and frame.tick >= motion.close - 16:
            self._unload(frame, motion, goal)
        return self._track(frame.q_rad, goal)

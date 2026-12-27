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


class _NoPlan(ValueError):
    pass


class _Attempt:
    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.body = body
        self.retry = 0
        self.started = False
        self.holding = False
        self.last_rad: np.ndarray | None = None

    def begin_retry(self, index: int) -> None:
        if type(index) is not int or index < 1 or self.started or self.retry:
            raise ValueError("retry requires a fresh controller and positive index")
        self.retry = index

    def _validate_frame(self, frame: CloudFrame) -> None:
        if type(frame.tick) is not int or not 0 <= frame.tick <= 480:
            raise ValueError("invalid T5 frame tick")
        if frame.q_rad.shape != (len(self.body.joint_names),) or not np.isfinite(frame.q_rad).all():
            raise ValueError("invalid T5 joint frame")
        for cloud in (*frame.targets_m, frame.environment_m):
            if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
                raise ValueError("invalid T5 point cloud")
        self.started = True

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        self._validate_frame(frame)
        if self.last_rad is None:
            limits = np.asarray(self.body.joint_limits_rad)
            self.last_rad = np.clip(frame.q_rad, *limits.T)
            self.holding = frame.tick != 0 or not len(frame.environment_m)
        if len(frame.targets_m) != 2 or any(len(p) < 4 for p in frame.targets_m):
            self.holding = True
        if not self.holding and frame.tick == 0:
            bounds = np.stack([_bounds(p) for p in frame.targets_m])
            spans_m = np.ptp(bounds, axis=1)
            separation_m = np.linalg.norm(bounds[1, :, :2].mean(0) - bounds[0, :, :2].mean(0))
            self.holding = bool(separation_m < .001 or (spans_m < 1.e-6).any())
        if not self.holding:
            try:
                row = self._command(frame)
            except (_NoPlan, np.linalg.LinAlgError):
                self.holding = True
            else:
                if np.isfinite(row).all():
                    self.last_rad = row
                else:
                    self.holding = True
        return self.last_rad.copy()

    def _command(self, frame: CloudFrame) -> np.ndarray:
        raise NotImplementedError


def _bounds(points: np.ndarray, min_cut: int = 0) -> np.ndarray:
    cut = max(min_cut, int(len(points) * .002))
    return np.partition(points, (cut, len(points) - cut - 1), axis=0)[[cut, -cut - 1]]


def _lane_gap_m(cloud: np.ndarray, pad: np.ndarray, sign: float) -> float | None:
    delta = cloud - pad
    band = delta[(abs(delta[:, 1]) < .009) & (abs(delta[:, 2]) < .010)]
    if len(band) < 4:
        return None
    return float(np.quantile(sign * band[:, 0], .01))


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
            raise _NoPlan("coincident target footprints")
        env = frame.environment_m
        floor_limit = min(a[2], b[2])
        below = env[env[:, 2] <= floor_limit]
        cells = np.round(below * [40., 40., 1000.])
        levels, counts = np.unique(np.unique(cells, axis=0)[:, 2], return_counts=True)
        if not levels.size:
            raise _NoPlan("missing support plane")
        supported = levels[counts >= .4 * counts.max()] * .001
        bottoms = np.array([_bounds(p)[0, 2] for p in surfaces])
        center[2] = supported[np.argmin(np.max(abs(supported[:, None] - bottoms), axis=1))]
        raised = env[(env[:, 2] > center[2] + .004) & (np.abs(env[:, :2] - center[:2]) < .30).all(1)]
        obstacle = _bounds(raised, int(len(raised) >= 32)) if len(raised) else None
        return cls(surfaces, center, axis / np.linalg.norm(axis), obstacle)

    def flat(self) -> bool:
        return all(_bounds(p)[1, 2] < self.center_m[2] + .014 for p in self.surfaces)

    def needs_alignment(self, spacing_m: float) -> bool:
        basis = np.column_stack((self.axis, np.cross(_UP, self.axis), _UP))
        local = [(p - self.center_m) @ basis for p in self.surfaces]
        lo, hi = np.stack([_bounds(p) for p in local], axis=1)
        gap_m = lo[1, 0] - hi[0, 0]
        broad = np.max(hi[:, 1] - lo[:, 1]) > 2.5 * spacing_m
        return bool(gap_m < -.5 * spacing_m or hi[:, 2].min() < .8 * spacing_m
                    or (broad and hi[:, 2].max() > 1.5 * hi[:, 2].min()))

    def goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
        local = sorted(((p - self.center_m) @ basis for p in self.surfaces),
                       key=lambda p: _bounds(p)[0, 0])
        lo, hi = np.stack([_bounds(p) for p in local], axis=1)
        gap_m = max(0., lo[1, 0] - hi[0, 0])
        seam_m = .5 * (hi[0, 0] + lo[1, 0])
        mid_y = .5 * (hi[:, 1] + lo[:, 1])
        half_width = .5 * (hi[:, 1].max() - lo[:, 1].min())
        front = local[1][local[1][:, 2] <= min(.018, .8 * hi[1, 2])]
        front_width = np.ptp(_bounds(front)[:, 1]) if len(front) >= 12 else hi[1, 1] - lo[1, 1]
        low_pair = hi[:, 2].max() < .023
        centered = 2 * half_width < 1.35 * spacing_m or (low_pair and front_width < 1.45 * spacing_m)
        rim = np.clip(.28 * hi[:, 2], .005, .018)
        shallow = hi[:, 2].min() < .8 * spacing_m
        broad = 2 * half_width > 3. * spacing_m or hi[1, 0] - lo[0, 0] > 5.5 * spacing_m
        if shallow:
            rim = np.minimum(rim, np.clip(.32 * hi[:, 2], .003, .008))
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
                                   side * (half_width + (.017 if not i else .002)), .009)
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
            extra_m = np.clip(.25 * (.8 * spacing_m - hi[:, 2].min()), 0., .003)
            goals[1, 0, 0] += extra_m
            goals[1, 3 if centered else slice(2, 4), 0] -= extra_m
        if deep:
            goals[1, 1:, 2] = np.minimum(goals[1, 1:, 2], np.clip(.21 * hi[1, 2], .006, .011))
            goals[1, 0, 2] = min(goals[1, 0, 2], np.clip(.21 * hi[0, 2], .006, .011))
            goals[1, 0, 0] += .002
            goals[1, 1:, 0] -= .002
        return goals

    def seat_goals(self, goals: np.ndarray, basis: np.ndarray, spacing_m: float, retry: bool) -> bool:
        local = sorted(((p - self.center_m) @ basis for p in self.surfaces),
                       key=lambda p: tuple(_bounds(p).mean(0)))
        height_m = min(_bounds(p)[1, 2] for p in local)
        thumb_gap_m = _lane_gap_m(local[0], goals[1, 0], 1.)
        shallow = height_m < .8 * spacing_m
        if not retry and not shallow and (thumb_gap_m is None or thumb_gap_m <= -.006):
            return False
        rim_m = np.clip(.21 * height_m, .004 if shallow else .0055, .009)
        low = [p[p[:, 2] < rim_m + .009] for p in local]
        if min(map(len, low)) < 8:
            return False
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
        return True

    def shared_edge(self, basis: np.ndarray, spacing_m: float) -> tuple[np.ndarray, float] | None:
        clouds = [(p - self.center_m) @ basis for p in self.surfaces]
        rear = [p[p[:, 2] < .6 * spacing_m] for p in clouds]
        if min(map(len, rear)) < 12:
            return None
        lo, hi = np.stack([_bounds(p) for p in rear], axis=1)
        seam_m = .5 * (hi[:, 1].min() + lo[:, 1].max())
        best_m = np.inf
        selected = None
        radius_m = .4 * spacing_m
        for y_m in seam_m + np.linspace(-radius_m, radius_m, 9):
            offsets = []
            for p in rear:
                square_m2 = radius_m**2 - (p[:, 1] - y_m)**2 - (p[:, 2] - .25 * spacing_m)**2
                patch = square_m2 > 0.
                if patch.sum() < 4:
                    break
                offsets.append(np.min(p[patch, 0] - np.sqrt(square_m2[patch])))
            if len(offsets) != 2:
                continue
            cost_m = abs(offsets[0] - offsets[1]) + .25 * abs(y_m - seam_m)
            if cost_m < best_m:
                best_m = cost_m
                selected = np.array([min(offsets) + radius_m, y_m, .25 * spacing_m])
        if selected is None or best_m > radius_m:
            return None
        return selected, float(best_m)

    def parallel_faces(self) -> np.ndarray | None:
        normals = np.array([_short_axis(p - self.center_m, self.axis) for p in self.surfaces])
        if normals[0] @ normals[1] < .95:
            return None
        axis = normals.mean(0)
        axis /= np.linalg.norm(axis)
        side = np.cross(_UP, axis)
        for cloud in self.surfaces:
            widths = np.ptp(_bounds((cloud - self.center_m) @ np.column_stack((axis, side))), axis=0)
            if widths[0] * 2. > widths[1]:
                return None
        return axis

    def parallel_goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
        rear, front = sorted((_bounds((p - self.center_m) @ basis) for p in self.surfaces),
                             key=lambda b: b[:, 0].mean())
        low_m = max(rear[0, 1], front[0, 1])
        high_m = min(rear[1, 1], front[1, 1])
        if high_m - low_m < spacing_m or rear[1, 0] > front[0, 0]:
            raise ValueError("insufficient parallel face overlap")
        center_m = .5 * (low_m + high_m)
        gap_m = max(0., front[0, 0] - rear[1, 0])
        goals = np.zeros((2, 5, 3))
        goals[:, :, 2] = .004
        goals[:, 0, 1] = center_m
        goals[:, 1:, 1] = center_m + np.arange(-1.5, 2., 1.) * spacing_m
        for i, depth_m in enumerate((-.75 * spacing_m, .5 * gap_m + .1 * spacing_m)):
            goals[i, 0, 0] = rear[0, 0] + depth_m
            goals[i, 1:, 0] = front[1, 0] - depth_m
        return goals

    def transverse_goals(self, basis: np.ndarray, spacing_m: float) -> np.ndarray:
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
        gather_m = np.clip(.5 * (lo[1, 1] - hi[0, 1]), 0., .003)
        goals[1, 1:3, 1] += gather_m
        goals[1, 3:, 1] -= gather_m
        return goals

    def overhang_m(self, axis: np.ndarray) -> float:
        rear, front = sorted((p - self.center_m for p in self.surfaces),
                             key=lambda p: _bounds(p @ axis).mean())
        lower = rear[rear[:, 2] < .015]
        if len(lower) < 12:
            return 0.
        seam_m = max(_bounds(lower @ axis)[1], _bounds(front @ axis)[0])
        return max(0., float(_bounds(rear @ axis)[1] - seam_m))

    def fit_error_m(self, start: np.ndarray, end: np.ndarray, goals: np.ndarray, basis: np.ndarray) -> float:
        local = [(p - self.center_m) @ basis for p in self.surfaces]
        hi = np.stack([_bounds(p)[1] for p in local])
        pads = (start - self.center_m) @ basis
        hits = (end - self.center_m) @ basis
        bank = np.flatnonzero(goals[0, 1:, 0] >= hi[:, 0].max() + .005) + 1
        if not len(bank):
            bank = np.array([3])
        pinch = np.r_[0, bank]
        deficit = np.linalg.norm((hits - goals[1])[pinch], axis=1)
        clearance = []
        for pad in pads:
            gap = .009
            for points in local:
                high = points[points[:, 2] >= pad[2] - .005]
                if len(high):
                    gap = min(gap, np.linalg.norm(high[:, :2] - pad[:2], axis=1).min())
            clearance.append(.009 - gap)
        cost = max(clearance) + np.mean(clearance) + max(deficit[0], deficit[1:].min())
        if abs(self.axis @ basis[:, 0]) >= .5:
            rear, front = sorted(local, key=lambda p: _bounds(p)[:, 0].mean())
            cost += max(0., self.overhang_m(basis[:, 0]) - .002)
            for digit in (0, 2, 3):
                gap_m = _lane_gap_m(front, hits[digit], -1.) if digit else _lane_gap_m(rear, hits[0], 1.)
                if gap_m is not None and gap_m > .010:
                    cost += gap_m
        else:
            for points in local:
                gap_m = np.min(np.linalg.norm(points - hits[0], axis=1))
                cost += max(0., gap_m - .007)
            cost += .003
        return float(cost)


class _Recovery:
    def __init__(self, frame: CloudFrame, rows: np.ndarray, closing: int, lift: int,
                 step: np.ndarray, limits: np.ndarray, wrist_z_m: np.ndarray) -> None:
        self.bottom_m = self._bottom(frame)
        self.rows = rows
        self.open_rad = rows[closing, 7:]
        self.step = step
        self.limits = limits
        self.cursor = _CARRY_TICKS
        self.lift = lift
        self.rise_m = wrist_z_m - wrist_z_m[0]
        self.release = lift + int(np.searchsorted(self.rise_m, .018))
        self.stalled_ticks = 0
        self.reseated = False
        self.phase = "hold"
        self.partial = False
        self.previous = rows[-1].copy()

    @staticmethod
    def _bottom(frame: CloudFrame) -> np.ndarray:
        return np.sort([np.quantile(p[:, 2], .03) for p in frame.targets_m])

    def reseat_enclosure(self, frame: CloudFrame) -> None:
        if self.reseated or not self.lift < frame.tick < _CARRY_TICKS:
            return
        if not .005 < self.rise_m[frame.tick - self.lift] < .035:
            return
        gain_m = self._bottom(frame) - self.bottom_m
        stalled = gain_m.min() < .0015 and gain_m.max() > .004
        self.stalled_ticks = self.stalled_ticks + 1 if stalled else 0
        if self.stalled_ticks < 3:
            return
        start = frame.tick - 1
        finish = _CARRY_TICKS - 1
        back = np.arange(start, self.lift - 1, -1)
        path = self.rows[np.r_[back, self.lift:finish + 1], :7]
        minimum = (abs(np.diff(path, axis=0)) / self.step[:7]).max(axis=1)
        spare = finish - start - minimum.sum()
        if spare < 8.:
            return
        weights = np.ones(len(minimum))
        weights[:len(back)] = 1.5
        weights[len(back) - 1] = 6.
        durations = minimum + spare * weights / weights.sum()
        times = np.r_[start, start + np.cumsum(durations)]
        indices = np.arange(frame.tick, finish)
        self.rows[indices, :7] = np.column_stack([np.interp(indices, times, q) for q in path.T])
        self.release = start + int(np.ceil(durations[:len(back) - 1 + self.release - self.lift].sum()))
        self.reseated = True

    def active(self, frame: CloudFrame) -> bool:
        if self.phase != "hold":
            return True
        if _CARRY_TICKS < frame.tick <= 400 and frame.tick % 4 == 0:
            gain_m = self._bottom(frame) - self.bottom_m
            partial = gain_m.min() < .035 and gain_m.max() > .085
            if self.partial and partial:
                self.phase = "lower"
                return True
            self.partial = partial
        return False

    def advance(self, frame: CloudFrame) -> np.ndarray:
        row = self.previous.copy()
        if self.phase == "retreat":
            self.cursor = min(self.cursor + 1, _CARRY_TICKS)
            row[:7] = self.rows[self.cursor, :7]
        elif (self.phase == "lower" and self.cursor > self.release
              and (self._bottom(frame) - self.bottom_m).max() > .012):
            self.cursor -= 1
            row[:7] = self.rows[self.cursor, :7]
        else:
            room = np.minimum(.012, self.step[7:])
            row[7:] += np.clip(self.open_rad - row[7:], -room, room)
            self.phase = "retreat" if np.max(abs(row[7:] - self.open_rad)) < 1.e-6 else "open"
        self.previous = np.clip(self.previous + np.clip(row - self.previous, -self.step, self.step), *self.limits.T)
        return self.previous.copy()


class _Pads:
    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.order = [body.joint_names.index(j) for j in self.tree.active_joint_names]
        self.limits = np.array(body.joint_limits_rad) + [1.e-4, -1.e-4]
        low, high = self.limits[7:].T
        self.seed = np.clip(np.where(np.minimum(-low, high) > .75 * np.maximum(-low, high),
                                     0., .52 * np.where(-low > high, low, high)), low, high)
        edges = {e.child: e for e in body.kinematic_joints}
        neutral = self.frames(np.clip(np.zeros(body.hand_dof), low, high))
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
        jac = np.zeros((5, self.body.hand_dof, 3))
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
                if radius > .65 * self.spacing_m:
                    radius = min(.48 * radius, .42 * self.spacing_m, .013)
                    delta = np.asarray(center) - end
                    center = end + delta * min(1., radius / max(1e-9, np.linalg.norm(delta)))
                floor = min(floor, origin + up @ center - radius)
        return float(floor)

    def fit(self, goals: np.ndarray, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.body.hand_dof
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
        reg = np.r_[np.tile(np.r_[np.full(n, .003), .004, .008, .004], 2), .014, .019, .018]
        travel = np.diag(np.r_[np.full(n, .004), .018, .019, .018])
        penalty = np.column_stack((travel, -travel, np.zeros((n + 3, 3))))
        x = np.clip(ref, lo, hi)
        best = np.inf
        solution = x
        for _ in range(28):
            rot = self.rotation(x[-3:])
            _, roll, yaw = x[-3:]
            c, s = np.cos(yaw), np.sin(yaw)
            axes = np.array([[-s * np.cos(roll), c * np.cos(roll), np.sin(roll)], [c, s, 0.], _UP])
            jac = np.zeros((2, 5, 3, len(x)))
            residual = np.empty((2, 5, 3))
            for i, k in enumerate((0, n + 3)):
                points, j = self.evaluate(x[k:k + n], rot)
                residual[i] = points + .06 * x[k + n:k + n + 3] - goals[i]
                jac[i, :, :, k:k + n] = j
                jac[i, :, :, k + n:k + n + 3] = .06 * np.eye(3)
                jac[i, :, :, -3:] = np.cross(axes, points[:, None, :]).transpose(0, 2, 1)
            weights = np.tile([1.6, .6, 2.4], (2, 5, 1))
            weights[:, 0] *= [1.45, 1.65, 1.2]
            weights[0] *= .8
            weights[1] *= 1.2
            err = np.r_[(weights * residual).ravel(), penalty @ x, reg * (x - ref)]
            mat = np.vstack(((jac * weights[..., None]).reshape(-1, len(x)), penalty, np.diag(reg)))
            if err @ err < best:
                best, solution = err @ err, x
            h = mat.T @ mat + .006**2 * np.eye(len(x))
            g = mat.T @ err
            free = np.ones(len(x), bool)
            step = np.zeros_like(x)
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
        poses = solution[:-3].reshape(2, n + 3)
        return poses[:, :n], .06 * poses[:, n:], self.rotation(solution[-3:])


@dataclass(frozen=True)
class _Motion:
    rows: np.ndarray
    lift_tick: int
    pressure: np.ndarray
    basis: np.ndarray
    brace: np.ndarray
    fit_error_m: float
    closing: int
    transverse: bool
    seated: bool


class _Enclosure(_Attempt):
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        super().__init__(bodies[0])
        self.pads = _Pads(self.body)
        self.chain = arm_hand_chain_from_embodiment(self.body)
        self.base = self.body.base_pose_world
        self.limits = self.pads.limits
        speeds = {j.name: j.velocity_limit_rad_s for j in self.body.kinematic_joints}
        self.step = np.array([min(cap, speeds.get(j) or cap) for j, cap in
                              zip(self.body.joint_names, [3.14] * 7 + [5.] * self.body.hand_dof, strict=True)]) / 120.
        self.motion: _Motion | None = None
        self.extra = np.zeros(self.body.hand_dof)
        self.levels: np.ndarray | None = None
        self.axes = np.eye(3)
        self.anchor_m = np.zeros(2)
        self.drift_m = np.zeros(2)
        self.takeup = np.zeros(self.body.hand_dof)
        self.contact_m: np.ndarray | None = None
        self.probe_m: tuple[float, float] | None = None
        self.reseat: np.ndarray | None = None
        self.squeeze = np.zeros(self.body.hand_dof)
        self.approach_error_m: np.ndarray | None = None
        self.approach_rad = np.zeros(self.body.hand_dof)
        self.scene: _Pair | None = None
        self.overhung = False

    def _guard_descent(self, frame: CloudFrame, motion: _Motion, row: np.ndarray) -> None:
        if self.scene is None:
            return
        previous = motion.rows[frame.tick - 1]
        target = np.zeros(self.body.hand_dof)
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
            lead_m = np.zeros(5) if prior is None else np.clip(4. * (error_m - prior), -.006, .006)
            predicted_m = error_m + lead_m
            if np.max(abs(predicted_m)) > .8 * self.pads.spacing_m:
                surfaces = sorted((p @ basis for p in frame.targets_m), key=lambda p: tuple(_bounds(p).mean(0)))
                if motion.transverse:
                    surfaces = [np.vstack(surfaces)] * 2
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
                    target += mat.T @ np.linalg.solve(mat @ mat.T + .00025 * np.eye(3),
                                                      [sign * outward_m, 0., 0.])
        if not (np.any(target) or np.any(self.approach_rad)):
            return
        rate = np.minimum(.018, self.step[7:])
        correction = self.approach_rad + np.clip(target - self.approach_rad, -rate, rate)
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
        rise_m = height_m - self.probe_m[0] if self.probe_m is not None else 0.
        if self.probe_m is not None and rise_m < .003:
            return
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
        _, jac = self.pads.evaluate(frame.q_rad[7:], rotation)
        normals = motion.basis[:, 0] @ jac
        closing = normals[0] - normals[2:4].mean(0)
        deflection_m = closing @ error
        depth_m = np.clip(.012 - .30 * deflection_m, .004, .010)
        self.squeeze = depth_m * (motion.brace[0] + motion.brace[1]) + .55 * closing

        back = max(motion.lift_tick, start - 6)
        u = np.arange(1, 17) / 16.
        settle = start + 16. * u * (1. - u)**2 + (back - start) * u**2 * (3. - 2. * u)
        finish = _CARRY_TICKS - 1
        dt = np.arange(1, finish - start - len(settle) + 1)
        if len(dt) < 16:
            return
        phase = dt**2 / (dt + 8.)
        resume = back + (finish - back) * phase / phase[-1]
        ticks = np.r_[np.arange(frame.tick), settle, resume]
        arm = motion.rows[:, :7]
        trial = np.stack([np.interp(ticks, np.arange(len(arm)), q) for q in arm.T], axis=1)
        if np.all(abs(np.diff(trial[start:], axis=0)) <= self.step[:7]):
            self.reseat = trial

    def _take_up_gap(self, frame: CloudFrame, motion: _Motion) -> None:
        if self.contact_m is None:
            closed = motion.rows[motion.lift_tick]
            pos, rot = forward_kinematics(self.chain, closed[:7], self.base)
            self.contact_m = (pos + self.pads.evaluate(closed[7:], rot)[0]) @ motion.basis
        contacts_m = self.contact_m
        if motion.seated:
            pos, rot = forward_kinematics(self.chain, frame.q_rad[:7], self.base)
            measured_m = (pos + self.pads.evaluate(frame.q_rad[7:], rot)[0]) @ motion.basis
            contacts_m = self.contact_m + np.clip(measured_m - self.contact_m, -.006, .006)
        points = sorted((cloud @ motion.basis for cloud in frame.targets_m),
                        key=lambda p: tuple(_bounds(p).mean(0)))
        if motion.transverse:
            points.sort(key=lambda p: _bounds(p)[:, 1].mean())
        for digit in (range(5) if motion.transverse else (0, 2, 3)):
            end = contacts_m[digit]
            if motion.transverse:
                cloud = points[int(digit >= 3)] if digit else np.vstack(points)
            else:
                cloud = points[int(digit != 0)]
            delta = cloud - end
            band = delta[(abs(delta[:, 1]) < .010) & (abs(delta[:, 2]) < .012)]
            amount = 0.
            if len(band) >= 4 and cloud[:, 2].min() < end[2] + .003:
                sign = 1. if digit == 0 else -1.
                gap_m = float(np.quantile(sign * band[:, 0], .03))
                preload_m = .006 if motion.seated else .004
                amount = float(np.clip((gap_m + preload_m) / .009, 0., 1.))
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
        phase = np.array([.5, 1., .5])[:, None]
        close[1:4, joints] += lead * phase * stroke[joints]

    def _plan(self, pair: _Pair, q: np.ndarray, axis: np.ndarray, *, transverse: bool = False,
              parallel: bool = False) -> _Motion:
        basis = np.column_stack((axis, np.cross(_UP, axis), _UP))
        flat = pair.flat()
        spacing_m = self.pads.spacing_m
        heights_m = np.array([_bounds(p)[1, 2] for p in pair.surfaces]) - pair.center_m[2]
        shallow = not self.retry and heights_m.min() < .7 * spacing_m
        rim_cost_m = None
        if parallel:
            goals = pair.parallel_goals(basis, self.pads.spacing_m)
            seated = True
        else:
            contact_goals = pair.transverse_goals if transverse else pair.goals
            goals = contact_goals(basis, self.pads.spacing_m)
            if shallow and transverse:
                edge = pair.shared_edge(basis, spacing_m)
                if edge is not None:
                    thumb_m, rim_cost_m = edge
                    goals[0, 0, 1:] = thumb_m[1:]
                    goals[1, 0] = thumb_m + [.25 * spacing_m, 0., 0.]
                    goals[1, 1:, 2] = thumb_m[2]
            seated = not transverse and pair.seat_goals(goals, basis, spacing_m, bool(self.retry))
        if flat and not parallel:
            goals[0, 0, 0] -= .007
            goals[0, 2:4, 0] += .007
            goals[1, :, 2] = np.minimum(goals[1, :, 2], .004)
        rim_m = float(np.clip(.5 * heights_m.min(), .003, .005))
        if shallow and rim_m < .005:
            goals[1, :, 2] = np.minimum(goals[1, :, 2], rim_m)
        hands, palms, local_rot = self.pads.fit(goals, q[7:])
        rot = basis @ local_rot
        close = np.linspace(*hands, 5)
        positions = pair.center_m + np.linspace(*palms, 5) @ basis.T
        if not transverse:
            self._synchronize(pair, basis, rot, positions, close)
        for i, hand in enumerate(close):
            tips, _ = self.pads.evaluate(hand, rot)
            min_z = pair.center_m[2] + (.008 if i == 0 else .004 if seated else .005)
            if shallow and i:
                min_z = min(min_z, pair.center_m[2] + rim_m)
            floor = pair.center_m[2] + (.004 if i == 0 else .0007 if flat else .0015)
            positions[i, 2] = max(positions[i, 2], min_z - tips[:, 2].min(),
                                  floor - self.pads.lowest_pad_m(hand, rot))
        arm = Arm(self.chain, self.base, np.arange(len(q)), q, self.limits, 7, self.body.hand_dof)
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
        carry = cubic_spline_eval(heights, ascent, heights[-1] * smoothstep_quintic(194))
        phases = [spline(np.stack([q, approach[0]]), 120), spline(approach, 138),
                  spline(np.column_stack((closed, close)), 156), carry]
        path = np.clip(np.vstack([q, *phases]), *self.limits.T)
        minimum = (abs(np.diff(path, axis=0)) / self.step).max(axis=1)
        if minimum.sum() > _CARRY_TICKS:
            raise ValueError("motion exceeds velocity limits")
        slack = _CARRY_TICKS - minimum.sum()
        if flat:
            weights = np.repeat([.95, 1.4, 1., 1.2], [len(phase) for phase in phases])
            durations = minimum + slack * weights / weights.sum()
        else:
            durations = minimum + slack / len(minimum)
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
        mat = jac.reshape(-1, self.body.hand_dof)
        inverse = np.linalg.solve(mat.T @ mat + .00024 * np.eye(self.body.hand_dof), mat.T)
        pressure = inverse @ (.009 * inward).ravel()
        push = np.zeros((4, 5, 3))
        push[0, 0] = basis[:, 0]
        push[1, 2:4] = -basis[:, 0]
        push[2, 1] = basis[:, 1]
        push[3, 4] = -basis[:, 1]
        brace = push.reshape(4, 15) @ inverse.T
        pressure[tucked] = 0.
        brace[:, tucked] = 0.
        fit_error = pair.fit_error_m(start + positions[0], end + positions[-1], goals, basis)
        fit_error += .003 * np.max(abs(contact - q[:7]))
        if rim_cost_m is not None:
            fit_error = .25 * fit_error + rim_cost_m
        if pair.needs_alignment(self.pads.spacing_m):
            contacts_m = end + positions[-1]
            height_m = min(_bounds(p)[1, 2] for p in pair.surfaces) - pair.center_m[2]
            multi = not self.retry and height_m >= self.pads.spacing_m
            for cloud in pair.surfaces:
                distances_m = np.linalg.norm(cloud[:, None] - contacts_m, axis=2).min(axis=0)
                fit_error += max(0., distances_m.min() - .004)
                if shallow and not parallel:
                    fit_error += min(distances_m[0], .5 * spacing_m)
                elif transverse and not self.retry:
                    fit_error += 2. * max(0., distances_m[0] - .2 * spacing_m)
                if multi:
                    fit_error += max(0., np.partition(distances_m, 1)[1] - .35 * self.pads.spacing_m)
        return _Motion(rows, lift_tick, np.clip(pressure, -.12, .12), basis, brace, fit_error,
                       int(times[120 + 138]), transverse, seated)

    def prepare(self, frame: CloudFrame) -> None:
        pair = _Pair.observe(frame)
        self.scene = pair
        q = np.clip(frame.q_rad, *self.limits.T)
        turns = [0., np.pi, .15, -.15, np.pi + .15, np.pi - .15]
        if self.retry:
            if any(_bounds(p)[0, 2] > pair.center_m[2] + .006 for p in pair.surfaces):
                raise _NoPlan("retry requires two grounded targets")
            offset = (np.pi, .24, -.24)[(self.retry - 1) % 3]
            turns = [offset, offset + .15, offset - .15, *turns]
        forward = pair.center_m - self.base.xyz_m
        for tilt in (.32, .48, .62):
            alternatives = (tilt, -tilt, np.pi + tilt, np.pi - tilt)
            turns.extend(sorted(alternatives,
                                key=lambda t: -forward @ (euler_xyz_to_matrix(0., 0., t) @ pair.axis)))
        options = [(angle, False) for angle in turns[:2]]
        options.extend([(np.pi / 2., True), (-np.pi / 2., True)])
        options.extend((angle, False) for angle in turns[2:])
        options.extend((angle, True) for angle in (1.37, -1.37, 1.77, -1.77))
        align = not self.retry and pair.needs_alignment(self.pads.spacing_m)
        parallel = pair.parallel_faces() if align and pair.flat() else None
        if parallel is not None:
            for axis in (parallel, -parallel):
                try:
                    candidate = self._plan(pair, q, axis, parallel=True)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if self.motion is None or candidate.fit_error_m < self.motion.fit_error_m:
                    self.motion = candidate
            if self.motion is not None and self.motion.fit_error_m < .5 * self.pads.spacing_m:
                options = []
        if self.retry == 1 and pair.flat():
            options = options[2:4] + options[:2] + options[4:]
        feasible = 0
        for index, (turn, transverse) in enumerate(options):
            if index >= 4 and self.motion is not None:
                if feasible >= (12 if align else 5) or (not align and self.motion.fit_error_m < .009):
                    break
            axis = euler_xyz_to_matrix(0., 0., turn) @ pair.axis
            try:
                candidate = self._plan(pair, q, axis, transverse=transverse)
            except (ValueError, np.linalg.LinAlgError):
                continue
            feasible += 1
            if self.motion is None or candidate.fit_error_m < self.motion.fit_error_m:
                self.motion = candidate
            if self.retry and not transverse:
                break
        if self.motion is None:
            raise _NoPlan("no clear reachable T5 enclosure")
        motion = self.motion
        self.overhung = not motion.transverse and pair.overhang_m(-motion.basis[:, 0]) > .004
        wrist_m, _ = forward_kinematics(self.chain, motion.rows[motion.lift_tick:, :7], self.base)
        self.recovery = _Recovery(frame, motion.rows, motion.closing, motion.lift_tick,
                                  self.step, self.limits, wrist_m[:, 2])

    def _command(self, frame: CloudFrame) -> np.ndarray:
        if self.motion is None:
            self.prepare(frame)
        if self.recovery.active(frame):
            return self.recovery.advance(frame)
        if self.reseat is None:
            self.recovery.reseat_enclosure(frame)
        row = self.motion.rows[frame.tick].copy()
        remaining = self.motion.lift_tick - frame.tick
        if not self.retry and 30 < remaining <= 138 and frame.tick > 0:
            self._guard_descent(frame, self.motion, row)
        if 0 < remaining <= 30:
            if remaining % 3 == 0:
                self._take_up_gap(frame, self.motion)
            delta = self.motion.pressure
            lag = (row[7:] - frame.q_rad[7:]) * np.sign(delta)
            spare = np.clip((.040 - lag) / .030, 0., 1.)
            duration = 18 if self.overhung else 24
            gain = .60 if self.overhung else .74
            window = 30 if self.overhung else 48
            preload = gain * max(0, duration + 1 - remaining) / duration
            catch_up = .70 * self.takeup * (window + 1 - remaining) / window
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
            if not self.recovery.reseated and (self.levels is None or (self.probe_m is not None and remaining >= -30)):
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
            demand = (np.maximum(.85 + .65 * slip, 1.30 * self.takeup) if self.overhung
                      else np.maximum(1. + .60 * slip, 1.35 * self.takeup))
            desired = np.clip(self.motion.pressure * demand + support + self.squeeze, -.18, .18)
            lag = (row[7:] + self.extra - frame.q_rad[7:]) * np.sign(desired)
            room = np.maximum(.23 - lag, 0.)
            retained = np.maximum(self.extra * np.sign(desired), 0.)
            desired = np.sign(desired) * np.minimum(abs(desired), retained + room)
            desired *= np.clip((.32 - lag) / .06, 0., 1.)
            rate = np.minimum(self.step[7:], .006 + np.minimum(.006, abs(self.squeeze)))
            self.extra += np.clip(desired - self.extra, -rate, rate)
            row[7:] += self.extra
        self.recovery.previous = np.clip(row, *self.limits.T)
        return self.recovery.previous.copy()


def _narrow_waist(clouds: tuple[np.ndarray, ...], bounds: np.ndarray, radius_m: float) -> bool:
    axis = bounds[1].mean(0) - bounds[0].mean(0)
    axis[2] = 0.
    if np.linalg.norm(axis) < 2. * radius_m:
        return False
    axis /= np.linalg.norm(axis)
    spans = [_bounds(cloud @ axis) for cloud in clouds]
    if spans[1][0] - spans[0][1] < 4. * radius_m:
        return False
    side = np.cross(_UP, axis)
    for cloud, span in zip(clouds, spans, strict=True):
        middle = abs(cloud @ axis - span.mean()) < radius_m
        width_m = np.ptp(_bounds(cloud @ side))
        if middle.sum() >= 8 and np.ptp(_bounds(cloud[middle] @ side)) < .5 * width_m:
            return True
    return False


def _rim_edges(points_m: np.ndarray, x_m: float, z_m: float, radius_m: float,
               edges_m: np.ndarray) -> np.ndarray:
    chord_sq = radius_m**2 - (points_m[:, 0] - x_m)**2 - (points_m[:, 2] - z_m)**2
    patch = chord_sq > 0.
    if patch.sum() < 12:
        return edges_m
    side_m = points_m[patch, 1]
    setback_m = radius_m - np.sqrt(chord_sq[patch])
    inner_m = np.array([_bounds(side_m + setback_m)[0], _bounds(side_m - setback_m)[1]])
    if inner_m[1] - inner_m[0] < radius_m:
        return edges_m
    inset_m = (inner_m - edges_m) * [1., -1.]
    if inset_m.max() < .125 * radius_m:
        return edges_m
    return edges_m + np.clip(inset_m, 0., .5 * radius_m) * [1., -1.]


def _pinch_band(points_m: np.ndarray, radius_m: float) -> tuple[float, float, np.ndarray]:
    bounds = _bounds(points_m)
    center_m = bounds[:, 0].mean()
    half_m = .25 * np.ptp(bounds[:, 0])
    height_m = max(radius_m, .4 * bounds[1, 2])
    selected = center_m, height_m, bounds[:, 1]
    best = -np.inf
    for x_m in np.linspace(center_m - half_m, center_m + half_m, 13):
        strip = points_m[abs(points_m[:, 0] - x_m) < radius_m]
        if len(strip) < 12:
            continue
        lo, hi = _bounds(strip)
        z_m = max(radius_m + .001, .5 * (lo[2] + hi[2]))
        band = strip[abs(strip[:, 2] - z_m) < radius_m]
        if len(band) < 12:
            continue
        edges = _bounds(band[:, 1])
        if np.ptp(edges) < radius_m:
            continue
        depth_m = np.minimum(band[:, 1] - edges[0], edges[1] - band[:, 1])
        sides = [band[(depth_m < .5 * radius_m) & (sign * (band[:, 1] - edges.mean()) > 0.)]
                 for sign in (-1., 1.)]
        if min(map(len, sides)) < 4:
            continue
        support_m = min(np.ptp(_bounds(side[:, 0])) + np.ptp(_bounds(side[:, 2])) for side in sides)
        score = support_m + min(np.ptp(edges), 4. * radius_m) - .5 * abs(x_m - center_m)
        if score > best:
            best, selected = score, (x_m, z_m, edges)
    return selected


def _short_axis(points_m: np.ndarray, normal: np.ndarray) -> np.ndarray:
    tangent = np.cross(normal, _UP)
    angles = np.linspace(-np.pi / 2., np.pi / 2., 31)
    axes = np.outer(np.cos(angles), normal) + np.outer(np.sin(angles), tangent)
    widths_m = np.ptp(np.quantile(points_m @ axes.T, (.005, .995), axis=0), axis=0)
    i = int(np.argmin(widths_m))
    return axes[i] if widths_m[i] < .78 * widths_m[len(angles) // 2] else normal


def _alternative(body: EmbodimentPublicSpec, frame: CloudFrame, retry: int, *,
                 reserve_rad: float = 0.) -> _Enclosure | None:
    if not retry:
        return None
    bounds = np.array([_bounds(p) for p in frame.targets_m])
    option = _Enclosure((body,))
    option.begin_retry(retry)
    if reserve_rad:
        fingers = option.limits[body.arm_dof:]
        room = (frame.q_rad[body.arm_dof:, None] - fingers) * [1., -1.]
        margin = np.minimum(reserve_rad, .05 * np.ptp(fingers, axis=1))
        fingers += np.clip(room, 0., margin[:, None]) * [1., -1.]
        option.pads.seed = np.clip(option.pads.seed, *fingers.T)
    try:
        option.prepare(frame)
    except ValueError:
        return None
    motion = option.motion
    if motion is None or motion.fit_error_m > .009:
        return None
    row = motion.rows[motion.lift_tick]
    palm_m, rot = forward_kinematics(option.chain, row[:7], option.base)
    pads_m = palm_m + option.pads.evaluate(row[7:], rot)[0]
    engaged = []
    for cloud, top_m in zip(frame.targets_m, bounds[:, 1, 2], strict=True):
        distances_m = np.linalg.norm(pads_m[:, None] - cloud, axis=2).min(axis=1)
        engaged.append((distances_m < .009) & (pads_m[:, 2] < top_m - .002))
    if not all(mask.any() for mask in engaged) or np.count_nonzero(engaged[0] | engaged[1]) < 2:
        return None
    return option


class Candidate(_Enclosure):
    """Enclose a pair with the calibrated XHand and monitor both lower rims."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or (bodies[0].arm_dof, bodies[0].hand_dof, len(bodies[0].fingertip_links)) != (7, 12, 5):
            raise ValueError("T5 XHand requires one calibrated arm with five tips")
        super().__init__(bodies)

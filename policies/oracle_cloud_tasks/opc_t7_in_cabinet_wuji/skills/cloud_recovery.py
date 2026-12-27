"""In-episode recovery using target surfaces, measured joints and the recent command path."""

from collections import deque
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import kinematic_tree_from_embodiment, trajectory_link_frames

from .cloud_policy import CloudAttempt, CloudFrame
from .opc_t7_in_cabinet_shadow import _LateralWrap, _Model, _clearance, _spheres
from .opc_t7_in_cabinet_wuji import Candidate as _WujiCabinet


_Controller = Callable[[CloudFrame], np.ndarray]
_Factory = Callable[[], _Controller]
_NO_HOOK = object()
_GRASP = 480
_HOLD = 120
_SETTLE = 12


def _surface_m(frame: CloudFrame) -> np.ndarray:
    """Centroid and lower envelope of each mask, independent of point order."""
    return np.array([(*p.mean(axis=0, dtype=float), p[:, 2].min()) for p in frame.targets_m])


def _scene_changed(start: CloudFrame, current: CloudFrame) -> bool:
    if np.max(np.abs(_surface_m(start) - _surface_m(current))) > .003:
        return True
    for before, after in zip(start.targets_m, current.targets_m, strict=True):
        if np.max(np.abs(np.ptp(before, axis=0) - np.ptp(after, axis=0))) > .003:
            return True
        center_m = before.mean(axis=0, dtype=float)
        region_m = np.stack((center_m - .24, center_m + .24), axis=1)
        first, last = (np.histogramdd(f.environment_m, bins=24, range=region_m)[0] for f in (start, current))
        if np.abs(last - first).sum() > .05 * max(first.sum(), last.sum()):
            return True
    return False


def _reverse(path: list[np.ndarray], step_rad: np.ndarray) -> np.ndarray:
    rows = np.stack(path[::-1])
    costs = np.max(np.abs(np.diff(rows, axis=0)) / step_rad, axis=1)
    moving = costs > 0.
    if not moving.any():
        return rows[:0]
    time = np.r_[0., np.cumsum(np.maximum(.5, costs[moving]))]
    query = np.linspace(0., time[-1], int(np.ceil(time[-1])) + 1)[1:]
    knots = rows[np.r_[True, moving]]
    return np.stack([np.interp(query, time, column) for column in knots.T], axis=1)


def _mounted_links(body: EmbodimentPublicSpec, root: str) -> set[str]:
    """Find links rigidly attached to the root, independent of joint declaration order."""
    mounted = {root}
    while True:
        fixed = {j.child for j in body.kinematic_joints if j.parent in mounted and j.joint_type == "fixed"}
        if fixed <= mounted:
            return mounted
        mounted.update(fixed)


def _clear_cabinet_cloud(model: _Model, rows: np.ndarray, scene_m: np.ndarray) -> bool:
    """Check moving link spheres against points outside the fitted shelf and clutter boxes too."""
    xyz, radii_m = _spheres(model, rows)[:2]
    moving = model.arm_template[2][:len(radii_m)].any(axis=1)
    xyz, radii_m = xyz[:, moving], radii_m[moving]
    # INVARIANT: Fixed branches inherit every moving ancestor, including the wrist and its tool adapters.
    covered = _mounted_links(model.body, model.tree.root_link) | set(model.groups)
    covered.update(edge.child for edge, index, _, _ in model.arm if index is not None)
    attached = [sphere for sphere in model.body.link_collision_spheres if sphere[0] not in covered]
    if attached:
        poses = trajectory_link_frames(model.body, model.tree, rows)
        centers_m = []
        for name, offset_m, radius_m in attached:
            tf = poses[name]
            sweep = tf[:, :3, :3] @ np.asarray(offset_m) + tf[:, :3, 3]
            if np.any(sweep[:, 2] < model.table_m + radius_m + .005):
                return False
            for low_m, high_m in [*model.panels, *model.clutter, (model.low, model.high)]:
                if np.any(np.linalg.norm(sweep - np.clip(sweep, low_m, high_m), axis=1) < radius_m + .005):
                    return False
            centers_m.append(sweep)
        xyz = np.concatenate((xyz, np.stack(centers_m, axis=1)), axis=1)
        radii_m = np.r_[radii_m, [radius for _, _, radius in attached]]
    for sweep, radius_m in zip(xyz.swapaxes(0, 1), radii_m + .004, strict=True):
        lo, hi = sweep.min(0) - radius_m, sweep.max(0) + radius_m
        nearby = scene_m[np.all((lo <= scene_m) & (scene_m <= hi), axis=1)]
        for i in range(0, len(nearby), 128):
            delta = sweep[:, None] - nearby[i:i + 128]
            if np.any(np.einsum("...i,...i->...", delta, delta) < radius_m**2):
                return False
    return True


def _cabinet_return(plan: _WujiCabinet, path: list[np.ndarray], frame: CloudFrame,
                    step_rad: np.ndarray, available: int) -> np.ndarray | None:
    """Join a clear portion of the approach without descending to the missed grasp."""
    motion = plan.extraction
    if motion is None or not plan.body.link_collision_spheres:
        return None
    model = _Model(plan.body, frame)
    raised = path[-1]
    opened = raised.copy()
    if isinstance(motion, _LateralWrap) and motion.stage == "lift":
        opened[model.n:] = motion.seat[model.n:]
    if not np.isfinite(opened).all() or np.any(opened != np.clip(opened, *model.limits.T)):
        return None
    release = _reverse([opened, raised], .5 * step_rad)
    if len(release) > available:
        return None
    samples = 2 + int(np.max(np.abs(frame.q_rad - raised)) / .01)
    start = np.vstack((np.linspace(frame.q_rad, raised, samples), release))
    if np.any(_clearance(model, start) < .004) or not _clear_cabinet_cloud(model, start, frame.environment_m):
        return None
    xyz, radii_m = _spheres(model, start)[:2]
    outside_m = np.maximum(model.low - xyz, xyz - model.high)
    gap_m = np.linalg.norm(np.maximum(outside_m, 0.), axis=2) + np.minimum(outside_m.max(2), 0.) - radii_m
    # INVARIANT: Only stationary-wrist opening may relieve existing pad contact before withdrawal.
    fixed = np.r_[np.ones(len(radii_m) - len(model.r), dtype=bool), model.labels < 0]
    if (np.any(gap_m[-1] < .005) or np.any(gap_m[:, fixed] < .005)
            or np.any(np.diff(np.minimum(gap_m, 0.), axis=0) < -1e-9)):
        return None
    model.clutter.append((model.low, model.high))
    prefix = np.stack(path[:_GRASP // 2:4])
    hand_m = _spheres(model, prefix)[0][:, -len(model.r):]
    nose_m = (hand_m[:, :, 0] + model.r).max(axis=1)
    below = (hand_m[:, :, 2] - model.r).min(axis=1) < model.box[1][2]
    approach = np.flatnonzero(below & (nose_m >= model.low[0] - .025))
    if len(approach):
        nose_m = nose_m[:approach[0]]
    joins = [0]
    for reserve_m in (.020, .070, -.030):
        choices = np.flatnonzero(nose_m <= model.box[0][0] - reserve_m)
        if len(choices):
            joins.append(int(choices[-1]) * 4)
    for join in dict.fromkeys(joins):
        route = _reverse([*path[:join + 1], opened], .65 * step_rad)
        if not len(route) or len(release) + len(route) > available:
            continue
        if np.all(_clearance(model, route) >= .005) and _clear_cabinet_cloud(model, route, frame.environment_m):
            return np.vstack((release, route))
    return None


def _clear_return(bodies: tuple[EmbodimentPublicSpec, ...], route_rad: np.ndarray, frame: CloudFrame) -> bool:
    target, = frame.targets_m
    low_m, high_m = target.min(0), target.max(0)
    scene = frame.environment_m
    sweeps = []
    offset = 0
    for body in bodies:
        end = offset + len(body.joint_names)
        tree = kinematic_tree_from_embodiment(body)
        poses = trajectory_link_frames(body, tree, route_rad[:, offset:end])
        offset = end
        centers = []
        radii = []
        for name, center_m, radius_m in body.link_collision_spheres:
            tf = poses[name]
            centers.append(tf[:, :3, :3] @ np.asarray(center_m) + tf[:, :3, 3])
            radii.append(radius_m)
        xyz = np.stack(centers, axis=1)
        radius = np.asarray(radii)
        distance = np.linalg.norm(xyz - np.clip(xyz, low_m, high_m), axis=-1)
        if np.any(distance < radius + .025):
            return False
        lower = xyz.min(0) - radius[:, None]
        upper = xyz.max(0) + radius[:, None]
        nearby = np.all((lower <= scene.max(0) + .015) & (upper >= scene.min(0) - .015), axis=1)
        # INVARIANT: Only root-fixed links preserve their clearance from static supports for every joint pose.
        mounted = _mounted_links(body, tree.root_link)
        nearby &= np.asarray([name not in mounted for name, _, _ in body.link_collision_spheres])
        for lo, hi in zip(lower[nearby] - .015, upper[nearby] + .015, strict=True):
            if np.any(np.all((scene >= lo) & (scene <= hi), axis=1)):
                return False
        sweeps.append((xyz, radius, lower, upper))
    (a, ra, la, ha), (b, rb, lb, hb) = sweeps
    pairs = np.all((la[:, None] <= hb + .015) & (lb <= ha[:, None] + .015), axis=-1)
    left, right = np.nonzero(pairs)
    for start in range(0, len(left), 256):
        i, j = left[start:start + 256], right[start:start + 256]
        if np.any(np.linalg.norm(a[:, i] - b[:, j], axis=-1) < ra[i] + rb[j] + .015):
            return False
    return True


def _bilateral_return(bodies: tuple[EmbodimentPublicSpec, ...], path: list[np.ndarray], frame: CloudFrame,
                      step_rad: np.ndarray, available: int) -> np.ndarray | None:
    """Return both empty hands to their starting pose without replaying descent into the carrier."""
    if any(not b.kinematic_joints or not b.link_collision_spheres for b in bodies):
        return None
    home, raised = path[0], path[-1]
    arms = np.concatenate([np.arange(len(b.joint_names)) < b.arm_dof for b in bodies])
    approach = np.where(arms, path[_GRASP // 3], .5 * (raised + home))
    for knots in ((raised, home), (raised, approach, home)):
        segments = []
        remaining = available
        for start, end in zip(knots, knots[1:]):
            # INVARIANT: The quintic peaks at 1.875 times mean speed, so 2.5 leaves one quarter in reserve.
            ticks = max(24, int(np.ceil(2.5 * np.max(np.abs(end - start) / step_rad))))
            remaining -= ticks
            if remaining < 0:
                break
            t = np.linspace(0., 1., ticks + 1)[1:, None]
            rows = start + (end - start) * (t**3 * (10. + t * (-15. + 6. * t)))
            rows[-1] = end
            segments.append(rows)
        if remaining >= 0:
            route = np.vstack(segments)
            if _clear_return(bodies, np.vstack((frame.q_rad, raised, route)), frame):
                return route
    return None


class _RecoveryAttempt(CloudAttempt):
    """Give each local plan its own clock, with a single outer episode budget."""

    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...], build: _Factory,
                 *, simulated: bool, max_ticks: int) -> None:
        super().__init__(task, bodies, self._control, simulated=simulated, max_ticks=max_ticks)
        rates = []
        arm = []
        for body in bodies:
            speeds = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
            caps = [3.14] * body.arm_dof + [5.] * body.hand_dof
            for name, cap in zip(body.joint_names, caps, strict=True):
                speed = speeds.get(name)
                if speed is not None and (not np.isfinite(speed) or speed <= 0.):
                    raise ValueError("invalid cloud joint speed")
                rates.append(min(cap, speed or cap))
            arm.extend([True] * body.arm_dof + [False] * body.hand_dof)
        self._step_rad = np.asarray(rates) / 120.
        self._bodies = bodies
        self._tracking_rad = np.where(arm, .12, .28)
        self._build = build
        self._plan = build()
        self._cabinet = task == "T7_in_cabinet"
        self._retry_index = 0
        self._start = 0
        self._path: list[np.ndarray] = []
        self._stationary_start: CloudFrame | None = None
        self._recent_m: deque[np.ndarray] = deque(maxlen=_HOLD + 1)
        self._retreat_q: deque[np.ndarray] = deque(maxlen=7)
        self._grounded = 0
        self._retreat: np.ndarray | None = None
        self._release: _Model | None = None
        self._index = 0
        self._settled = 0
        self._blocked = 0
        self._stop: int | None = None

    def _observe(self, frame: CloudFrame) -> None:
        current_m = _surface_m(frame)
        drifting = bool(self._recent_m) and np.max(np.abs(current_m - self._recent_m[-1])) > .002
        self._recent_m.append(current_m)
        rise_m = current_m[:, 2:] - self._initial_m[:, 2:]
        unloaded = not drifting and np.all(rise_m <= (.018, .006))
        self._grounded = self._grounded + 1 if unloaded else 0

    def _held(self) -> bool:
        recent_m = np.stack(self._recent_m)
        rise_m = recent_m[:, :, 2:] - self._initial_m[:, 2:]
        return bool(len(recent_m) == _HOLD + 1 and np.all(rise_m >= .070)
                    and np.max(np.ptp(recent_m, axis=0)) <= .015)

    def _grasp(self, frame: CloudFrame, tick: int) -> np.ndarray:
        command = self._joints(self._plan(replace(frame, tick=tick)))
        previous = self._path[-1]
        bounded = previous + np.clip(command - previous, -self._step_rad, self._step_rad)
        self._path.append(np.clip(bounded, *self._limits.T))
        if tick == 0:
            self._stationary_start = frame
        if self._stationary_start is not None and np.max(np.abs(self._path[-1] - self._path[0])) > .001:
            self._stationary_start = None
        return self._path[-1]

    def _approaching_limit(self, error_rad: np.ndarray) -> bool:
        if len(self._retreat_q) < 3:
            return False
        q = self._retreat_q[-1]
        motion = q - self._retreat_q[-2]
        prior = self._retreat_q[-2] - self._retreat_q[-3]
        lo, hi = self._limits.T
        remaining = np.where(motion > 0., hi - q, q - lo)
        opposed = (motion * prior > 0.) & (motion * error_rad < 0.)
        return bool(np.any(opposed & (np.abs(motion) > .002) & (remaining <= 3. * np.abs(motion))))

    def _stalled(self, error_rad: np.ndarray, step_rad: np.ndarray) -> bool:
        if len(self._retreat_q) < self._retreat_q.maxlen:
            return False
        progress = np.sign(error_rad) * (self._retreat_q[-1] - self._retreat_q[0])
        loading = (error_rad * step_rad > 0.) & (np.abs(error_rad) >= .25 * self._tracking_rad)
        return bool(np.any(loading & (progress < .002)))

    def _waiting_for_release(self, frame: CloudFrame, step_rad: np.ndarray) -> bool:
        model = self._release
        if model is None or not np.any(step_rad[:model.n]):
            return False
        target, = frame.targets_m
        xyz, radii_m = _spheres(model, frame.q_rad[None])[:2]
        delta = xyz - np.clip(xyz, target.min(0), target.max(0))
        if np.any(np.linalg.norm(delta, axis=2) < radii_m + .005):
            return True
        self._release = None
        return False

    def _recover(self, frame: CloudFrame) -> np.ndarray:
        assert self._retreat is not None
        previous = self._path[-1]
        left = len(self._retreat) - self._index
        needed = left + _SETTLE - self._settled + _GRASP
        self._retreat_q.append(frame.q_rad)
        error = previous - frame.q_rad
        if self._grounded < _SETTLE or frame.tick + needed > self._max_ticks or self._approaching_limit(error):
            self._stop = frame.tick + _HOLD
            return previous
        step = self._retreat[self._index] - previous if left else None
        if np.any(np.abs(error) > self._tracking_rad) or (step is not None and (
                self._stalled(error, step) or self._waiting_for_release(frame, step))):
            self._settled = 0
            self._blocked += 1
            if self._blocked >= 30:
                self._stop = frame.tick + _HOLD
            return previous
        self._blocked = 0
        if left:
            self._path[-1] = self._retreat[self._index]
            self._index += 1
            return self._path[-1]
        if self._settled < _SETTLE:
            self._settled += 1
            return previous
        self._retreat = None
        self._release = None
        self._start = frame.tick
        self._plan = self._build()
        self._path = [previous]
        self._recent_m.clear()
        self._grounded = 0
        self._retry_index += 1
        begin_retry = getattr(self._plan, "begin_retry", _NO_HOOK)
        if begin_retry is not _NO_HOOK:
            if not callable(begin_retry) or begin_retry(self._retry_index) is not None:
                raise TypeError("begin_retry must accept one retry index and return None")
        return self._grasp(frame, 0)

    def _control(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self._initial_m = _surface_m(frame)
            self._path = [np.clip(frame.q_rad, *self._limits.T)]
        if self._stop is not None:
            self._finished = frame.tick >= self._stop
            return self._path[-1]
        local = frame.tick - self._start
        if local >= _GRASP - _HOLD:
            self._observe(frame)
        if self._retreat is not None:
            return self._recover(frame)
        if local < _GRASP:
            return self._grasp(frame, local)
        if local == _GRASP:
            self._joints(self._plan(replace(frame, tick=local)))
        if self._held() or local >= _GRASP + _HOLD or frame.tick + _GRASP + _SETTLE > self._max_ticks:
            self._finished = True
        elif self._grounded >= _SETTLE:
            if self._stationary_start is not None and not _scene_changed(self._stationary_start, frame):
                self._finished = True
                return self._path[-1]
            available = self._max_ticks - frame.tick - _SETTLE - _GRASP
            if len(self._bodies) == 2 and any(b.link_collision_spheres for b in self._bodies):
                retreat = _bilateral_return(self._bodies, self._path, frame, self._step_rad, available)
            elif self._cabinet and isinstance(self._plan, _WujiCabinet):
                retreat = _cabinet_return(self._plan, self._path, frame, self._step_rad, available)
                if retreat is None:
                    retreat = _reverse(self._path, self._step_rad)
                else:
                    self._release = _Model(self._plan.body, frame)
            else:
                retreat = _reverse(self._path, self._step_rad)
            if retreat is None or len(retreat) > available:
                self._finished = True
            else:
                self._retreat = retreat
                self._retreat_q.clear()
                self._index = self._settled = 0
                return self._recover(frame)
        return self._path[-1]


def make_attempt(task: str, bodies: tuple[EmbodimentPublicSpec, ...], build: _Factory,
                 *, simulated: bool, max_ticks: int) -> CloudAttempt:
    if max_ticks == _GRASP:
        return CloudAttempt(task, bodies, build(), simulated=simulated, max_ticks=max_ticks)
    return _RecoveryAttempt(task, bodies, build, simulated=simulated, max_ticks=max_ticks)

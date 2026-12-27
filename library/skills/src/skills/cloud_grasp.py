"""Cloud-derived geometry for the shared IK planners. No simulator objects enter this module."""

from collections.abc import Callable

import numpy as np

from dg_contracts import (
    EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, ObjectGeometryView,
    ObservationFrame, ObservationTrack, Pose7D, TaskId, TaskPublicSpec,
)
from dg_primitives import matrix_to_quat_wxyz

from .bimanual_grasp import plan_bimanual_grasp
from .cloud_policy import CloudAttempt, CloudFrame
from .cloud_recovery import make_attempt
from .cloud_shadow import HandFeedback as Shadow
from .cloud_wuji import HandFeedback as Wuji
from .cloud_xhand import HandFeedback as XHand
from .clutter_grasp import plan_clutter_grasp
from .confined_grasp import plan_confined_grasp
from .general_grasp import plan_general_grasp
from .multi_grasp import plan_multi_grasp


def _view(label: str, xyz: np.ndarray, role: str, *, carrier: bool = False) -> ObjectGeometryView:
    points = np.asarray(xyz, dtype=float)
    rotation = np.eye(3)
    if carrier:
        values, axes = np.linalg.eigh(np.cov(points[:, :2].T))
        if values[1] > 1.08 * values[0]:
            x, y = axes[:, 1]
            rotation[:2, :2] = ((y, x), (-x, y))
    local = points @ rotation
    center = (local.min(0) + local.max(0)) * .5
    extent = np.maximum(np.ptp(local, axis=0), .001)
    pose = Pose7D(tuple(rotation @ center), tuple(matrix_to_quat_wxyz(rotation)))
    return ObjectGeometryView(label, tuple(map(tuple, local - center)), pose, role, tuple(extent))


def _plane(z: np.ndarray) -> float:
    if len(z) < 32:
        raise ValueError("insufficient support surface")
    levels, counts = np.unique(np.rint(z * 1000).astype(int), return_counts=True)
    viable = levels[counts >= max(12, .4 * counts.max())]
    if not len(viable):
        raise ValueError("no support plane")
    return float(viable.max()) * .001


def _obstacles(xyz: np.ndarray, floor_m: float, center: np.ndarray) -> tuple[ObjectGeometryView, ...]:
    mask = (xyz[:, 2] > floor_m + .004) & (np.abs(xyz[:, :2] - center[:2]) < .24).all(1)
    local = xyz[mask]
    if not len(local):
        return ()
    _, ids = np.unique(np.floor(local[:, :2] / .035).astype(int), axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(ids))[:-1])
    obstacles = []
    for i, group in enumerate(groups):
        if len(group) < 3:
            continue
        points = local[group]
        extremes = np.r_[points.argmin(0), points.argmax(0)]
        obstacles.append(_view(f"cell_{i}", points[extremes], "distractor"))
    return tuple(obstacles)


def _panels(xyz: np.ndarray, center: np.ndarray, cabinet: bool) -> tuple:
    def faces(axis):
        levels, counts = np.unique(np.rint(xyz[:, axis] * 1000).astype(int), return_counts=True)
        values = levels[counts >= max(200, .12 * counts.max())] * .001
        return values

    def around(axis):
        options = faces(axis)
        low, high = options[options < center[axis] - .03], options[options > center[axis] + .03]
        if not len(low) or not len(high):
            raise ValueError("cannot locate opposing surfaces")
        return float(low.max()), float(high.min())

    left, right = around(1)
    floor_m = _plane(xyz[xyz[:, 2] <= center[2], 2])
    if cabinet:
        back = faces(0)
        back = back[back > center[0] + .03]
        roof = faces(2)
        roof = roof[roof > center[2] + .03]
        if not len(back) or not len(roof):
            raise ValueError("cannot locate cabinet opening")
        hi, top = float(back.min()), float(roof.min())
        ceiling = xyz[np.abs(xyz[:, 2] - top) < .001]
        lo = float(ceiling[:, 0].min())
    else:
        lo, hi = around(0)
        walls = xyz[(np.abs(xyz[:, 1] - left) < .001) | (np.abs(xyz[:, 1] - right) < .001)]
        top = float(np.quantile(walls[:, 2], .995))
    lower = np.array([lo, left, floor_m])
    upper = np.array([hi, right, top])
    if np.any(upper <= lower):
        raise ValueError("invalid confined region")
    panels = []
    for axis, sign in ((0, 1), (1, 1), (1, -1), (2, -1), (2, 1) if cabinet else (0, -1)):
        size = upper - lower
        origin = (upper + lower) / 2
        origin[axis] += sign * (size[axis] / 2 + .005)
        size[axis] = .01
        panels.append(ObjectGeometryView(f"plane_{axis}_{sign}", pose_world=Pose7D(tuple(origin), (1., 0., 0., 0.)),
                                         role="fixture", bbox_extents_m=tuple(size)))
    return tuple(panels), lower, upper


def _plan(task: str, bodies: tuple[EmbodimentPublicSpec, ...], frame: CloudFrame):
    task_id = TaskId(task.split("_")[0])
    ordered = sorted(frame.targets_m, key=lambda p: tuple(np.median(p, axis=0)))
    targets = tuple(_view(f"mask_{i}", points, "target", carrier=task == "T6") for i, points in enumerate(ordered))
    center = np.mean([t.pose_world.xyz_m for t in targets], axis=0)
    env = frame.environment_m
    floor = _plane(env[env[:, 2] <= center[2], 2])
    fixtures, aabb, min_z = (), None, None
    if task_id == TaskId.T7:
        cabinet = task == "T7_in_cabinet"
        fixtures, lo, hi = _panels(env, center, cabinet)
        floor = float(lo[2])
        env = env[((env > lo + .002) & (env < hi - .002)).all(1)]
        if cabinet:
            aabb = (tuple(lo), tuple(hi))
        else:
            min_z = float(hi[2] + .02)
    obstacles = _obstacles(env, floor, center)
    budget = ExecutionBudget(3600, 600, 240.)
    spec = TaskPublicSpec(
        task_id, "cloud", tuple(t.handle_id for t in targets), (), (),
        tuple(b.side for b in bodies), tuple(n for b in bodies for n in b.joint_names),
        tuple(lim for b in bodies for lim in b.joint_limits_rad), 120., ObservationTrack.ORACLE_CLOUD,
        ExecutionMode.FROZEN_POLICY, budget, bodies, table_height_m=floor, fixtures=fixtures,
        extraction_aabb_m=aabb, extraction_min_z_m=min_z,
    )
    states = []
    offset = 0
    for body in bodies:
        end = offset + len(body.joint_names)
        states.append(JointState(body.side, body.joint_names, tuple(frame.q_rad[offset:end])))
        offset = end
    obs = ObservationFrame(0, 0., spec.track, "cloud_estimate", True, {}, tuple(states),
                           targets + obstacles, (), budget)
    if task_id == TaskId.T6:
        return plan_bimanual_grasp(spec, obs, targets[0])
    if task_id == TaskId.T5:
        return plan_multi_grasp(spec, obs, targets, obstacles)
    planner = {TaskId.T1: plan_general_grasp, TaskId.T3: plan_clutter_grasp, TaskId.T7: plan_confined_grasp}[task_id]
    return planner(spec, obs, targets[0], obstacles)


def _timeline(chunks, initial: np.ndarray, bodies) -> tuple[np.ndarray, list[str]]:
    rows = [initial]
    labels = []
    for chunk in chunks:
        phase = chunk.action_id.split(":")[-1]
        if phase != "hold":
            rows.extend(chunk.targets_rad)
            labels.extend([phase] * len(chunk.targets_rad))
    if not labels:
        raise ValueError("empty motion")
    path = np.array(rows)
    # INVARIANT: 360 moving intervals leave 121 samples including the final lift pose at 120 Hz.
    n = min(360, len(labels))
    rates = []
    for body in bodies:
        limits = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        rates.extend([min(cap, limits.get(name) or cap) for name, cap in zip(
            body.joint_names, [3.14] * body.arm_dof + [5.] * body.hand_dof, strict=True)])
    minimum = (np.abs(np.diff(path, axis=0)) * 120. / np.asarray(rates)).max(axis=1)
    if minimum.sum() > n:
        raise ValueError("four-second proposal exceeds joint speeds")
    # INVARIANT: Integrating normalized path length bounds every interpolated joint increment.
    durations = minimum + (n - minimum.sum()) / len(labels)
    edges = np.r_[0., np.cumsum(durations)]
    t = np.interp(np.arange(n + 1), edges, np.arange(len(path)))
    out = np.stack([np.interp(t, np.arange(len(path)), col) for col in path.T], axis=1)
    if np.any(np.abs(np.diff(out, axis=0)) * 120. > np.asarray(rates) + 1e-6):
        raise ValueError("four-second proposal exceeds joint speeds")
    phases = [labels[min(int(i), len(labels) - 1)] for i in t[:-1]] + ["hold"] * (481 - n)
    return np.vstack((out[1:], np.tile(out[-1], (481 - n, 1)))), phases


def make_cloud_attempt(task: str, hand: str, bodies: tuple[EmbodimentPublicSpec, ...],
                       *, simulated: bool = False, max_ticks: int = 480) -> CloudAttempt:
    expected, controller = {"xhand": (12, XHand), "shadow": (22, Shadow), "wuji": (20, Wuji)}[hand]
    if any(b.hand_dof != expected for b in bodies):
        raise ValueError("hand profile and calibration disagree")

    def build() -> Callable[[CloudFrame], np.ndarray]:
        feedback = controller(task, bodies)
        timeline = None

        def control(frame: CloudFrame) -> np.ndarray:
            nonlocal timeline
            if timeline is None:
                timeline = _timeline(_plan(task, bodies, frame), frame.q_rad, bodies)
            path, phases = timeline
            return feedback.adjust(frame, path[frame.tick], phases[frame.tick])

        return control

    return make_attempt(task, bodies, build, simulated=simulated, max_ticks=max_ticks)

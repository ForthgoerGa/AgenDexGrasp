from dataclasses import replace
from math import cos, dist, sin

from dg_contracts import (
    ActionChunk, EpisodeVerdictSummary, ObjectGeometryView, ObservationFrame, ObservationTrack, TaskId, TaskPublicSpec,
)
from dg_sdk import PolicyClient
from skills import plan_multi_grasp

from ._episode import execute


class _DescribedClient(PolicyClient):
    def __init__(self, client: PolicyClient, spec: TaskPublicSpec) -> None:
        super().__init__(client)
        self.spec = spec

    def describe_task(self) -> TaskPublicSpec:
        return self.spec


def _targets(spec: TaskPublicSpec, obs: ObservationFrame) -> tuple[ObjectGeometryView, ...]:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    objects = {obj.handle_id: obj for obj in obs.objects}
    if any(h not in objects or objects[h].pose_world is None for h in spec.target_handles):
        raise ValueError("missing target")
    return tuple(objects[h] for h in spec.target_handles)


def _retry_aim(targets: tuple[ObjectGeometryView, ...]) -> tuple[ObjectGeometryView, ...]:
    """Change the approach yaw around the current midpoint without changing the observation."""
    a, b = (obj.pose_world.xyz_m for obj in targets)
    dx, dy = (b[0]-a[0])/2, (b[1]-a[1])/2
    angle_rad = -.13
    x = (cos(angle_rad)-1.)*dx - sin(angle_rad)*dy
    y = sin(angle_rad)*dx + (cos(angle_rad)-1.)*dy
    return tuple(replace(obj, pose_world=replace(obj.pose_world, xyz_m=(p[0]+s*x, p[1]+s*y, p[2])))
                 for obj, p, s in zip(targets, (a, b), (-1., 1.)))


def _plan(spec: TaskPublicSpec, obs: ObservationFrame, targets: tuple[ObjectGeometryView, ...],
          retry: bool = False) -> tuple[ActionChunk, ...]:
    blockers = tuple(obj for obj in obs.objects if obj.handle_id not in spec.target_handles)
    return plan_multi_grasp(spec, obs, _retry_aim(targets) if retry else targets, blockers)


def _can_retry(spec: TaskPublicSpec, obs: ObservationFrame, actions: int, steps: int) -> bool:
    remaining = obs.remaining_budget
    return (min(spec.budget.max_actions - actions, remaining.max_actions) >= 6
            and min(spec.budget.max_steps - steps, remaining.max_steps) >= 1.65 * spec.control_hz + 4
            and (not spec.budget.max_tool_calls or
                 min(spec.budget.max_tool_calls - 2*(actions+1), remaining.max_tool_calls) >= 11))


def _snug(spec: TaskPublicSpec, chunks: tuple[ActionChunk, ...], opened: tuple[float, ...],
          closed: tuple[float, ...]) -> tuple[ActionChunk, ...]:
    lift = chunks[0]
    body, = spec.embodiments
    hand = set(body.joint_names[body.arm_dof:])
    speeds = {joint.name: joint.velocity_limit_rad_s for joint in body.kinematic_joints}
    delta = []
    for name, a, b, (lo, hi) in zip(spec.joint_names, opened, closed, spec.joint_limits_rad, strict=True):
        # INVARIANT: The unit quintic ramp's maximum slope is 1.875.
        limit = min(.04, .6 * lift.duration_s**3, (speeds.get(name) or 1.8)*lift.duration_s/1.875)
        motion = max(-limit, min(limit, .08*(b-a))) if name in hand else 0.
        delta.append(max(lo-b, min(hi-b, motion)))
    result = []
    for chunk in chunks:
        rows = []
        for i, row in enumerate(chunk.targets_rad, 1):
            t = i / len(chunk.targets_rad) if chunk is lift else 1.
            ramp = t**3 * (10. - 15.*t + 6.*t**2)
            rows.append(tuple(q + ramp*d for q, d in zip(row, delta, strict=True)))
        result.append(replace(chunk, targets_rad=tuple(rows)))
    return tuple(result)


def _run_pair(client: PolicyClient, spec: TaskPublicSpec) -> EpisodeVerdictSummary:
    obs = client.read_observation()
    targets = _targets(spec, obs)
    pending = _plan(spec, obs, targets)
    opened: tuple[float, ...] = ()
    closed: tuple[float, ...] = ()
    retried = False
    steps = actions = 0
    while pending:
        phase = pending[0].action_id.split(":")[-1]
        live = _targets(spec, obs)
        contacts = {h for sensor in obs.sensors for hits in sensor.hand_contact_targets.values()
                    for h in hits if h in spec.target_handles}
        if phase in ("pregrasp", "grasp", "close", "hold"):
            moved = max(dist(a.pose_world.xyz_m, b.pose_world.xyz_m) for a, b in zip(targets, live))
            missed = phase == "hold" and all(
                b.pose_world.xyz_m[2] - a.pose_world.xyz_m[2] < .025 for a, b in zip(targets, live))
            drift = phase in ("pregrasp", "grasp") and moved > .007
            if not retried and not contacts and (drift or missed) and _can_retry(spec, obs, actions, steps):
                retried = True
                try:
                    replacement = _plan(spec, obs, live, retry=missed)
                except ValueError:
                    replacement = ()
                if (replacement and replacement[-1].action_id.endswith(":hold")
                        and sum(len(c.targets_rad) for c in replacement)
                        <= min(spec.budget.max_steps - steps, obs.remaining_budget.max_steps)):
                    pending, targets = replacement, live
                    phase = pending[0].action_id.split(":")[-1]
                    moved = 0.
            if phase != "hold" and moved > .025:
                return client.give_up("target lost or displaced")
        if phase == "grasp":
            opened = pending[0].targets_rad[-1]
        if phase == "close":
            closed = pending[0].targets_rad[-1]
        if phase == "lift" and len(contacts) == 1 and len(spec.embodiments) == 1 and opened and closed:
            pending = _snug(spec, pending, opened, closed)
        chunk, pending = pending[0], pending[1:]
        if min(spec.budget.max_steps - steps, obs.remaining_budget.max_steps) < len(chunk.targets_rad):
            return client.give_up("insufficient steps")
        if min(spec.budget.max_actions - actions, obs.remaining_budget.max_actions) < 1:
            return client.give_up("insufficient actions")
        receipt = client.submit_action(replace(chunk, obs_seq=obs.obs_seq))
        if receipt.action_id != chunk.action_id or not receipt.accepted:
            return client.give_up(receipt.reason or "invalid receipt")
        steps += len(chunk.targets_rad)
        actions += 1
        if pending:
            previous, obs = obs, client.read_observation()
            if obs.obs_seq <= previous.obs_seq or obs.sim_time_s < previous.sim_time_s:
                return client.give_up("invalid observation")
    return EpisodeVerdictSummary(spec.episode_handle, spec.task_id, False, "submitted_pending_judgment",
                                 False, steps, {"actions_submitted": actions})


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    if spec.task_id != TaskId.T5 or spec.track != ObservationTrack.G1 or len(spec.target_handles) != 2:
        return execute(_DescribedClient(client, spec), TaskId.T5)
    if len(set(spec.target_handles)) != 2:
        return client.give_up("invalid target handles")
    try:
        return _run_pair(client, spec)
    except ValueError as exc:
        return client.give_up(str(exc))

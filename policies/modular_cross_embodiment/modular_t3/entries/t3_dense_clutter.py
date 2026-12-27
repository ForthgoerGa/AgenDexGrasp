from dataclasses import replace
from math import dist

from dg_contracts import EpisodeVerdictSummary, TaskId
from dg_primitives import compute_bounds
from dg_sdk import PolicyClient
from skills.clutter_grasp import (
    comply,
    plan_clutter_grasp,
    regulate_lift,
    reseat,
    transfer,
)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    if spec.task_id != TaskId.T3 or len(spec.target_handles) != 1:
        return client.give_up("expected one clutter target")
    (handle,) = spec.target_handles
    initial_obs = obs = client.read_observation()
    target = next((o for o in obs.objects if o.handle_id == handle), None)
    if target is None or target.pose_world is None:
        return client.give_up("missing target")
    others = tuple(o for o in obs.objects if o.handle_id != handle)
    try:
        low, high = compute_bounds(target)
        # Small objects can leave the planned grip before moving 25 mm.
        tolerance = min(0.025, max(0.006, 0.5 * min(high - low)))
        chunks = plan_clutter_grasp(spec, obs, target, others, client.debug_candidate)
    except ValueError as exc:
        return client.give_up(str(exc))
    steps = 0
    submissions = 0
    for i in range(len(chunks)):
        if i:
            previous, obs = obs, client.read_observation()
            if (
                not obs.valid
                or obs.track != spec.track
                or obs.obs_seq <= previous.obs_seq
                or obs.sim_time_s < previous.sim_time_s
            ):
                return client.give_up("invalid observation")
        phase = chunks[i].action_id.split(":")[-1]
        if phase in ("pregrasp", "grasp", "close"):
            pose = next((o.pose_world for o in obs.objects if o.handle_id == handle), None)
            if pose is None or dist(pose.xyz_m, target.pose_world.xyz_m) > tolerance:
                return client.give_up("target lost or displaced")
        if phase == "lift":
            (state,) = obs.robot_joints
            sensor = client.oracle_physics(obs)
            if sensor is not None and obs.remaining_budget.max_actions > len(chunks) - i:
                regrasp = reseat(spec, initial_obs, obs, sensor, chunks, i)
                if regrasp is not None:
                    retry, chunks = regrasp
                    receipt = client.submit_action(retry)
                    if not receipt.accepted or receipt.action_id != retry.action_id:
                        return client.give_up(receipt.reason or "invalid reseat")
                    steps += len(retry.targets_rad)
                    submissions += 1
                    previous, obs = obs, client.read_observation()
                    if not obs.valid or obs.track != spec.track or obs.obs_seq <= previous.obs_seq:
                        return client.give_up("invalid reseat observation")
                    sensor = client.oracle_physics(obs)
            chunks = regulate_lift(
                spec, state.robot_id, sensor, chunks, i, initial_obs, debug=client.debug_candidate
            )
        offset = 0
        if (
            phase in ("close", "lift")
            and i + 1 < len(chunks)
            and obs.remaining_budget.max_actions > len(chunks) - i
        ):
            fraction = 0.58 if phase == "close" else 0.27
            offset = round(fraction * len(chunks[i].targets_rad))
            probe = replace(
                chunks[i],
                obs_seq=obs.obs_seq,
                action_id=f"{obs.obs_seq}:probe",
                targets_rad=chunks[i].targets_rad[:offset],
                duration_s=offset / spec.control_hz,
            )
            receipt = client.submit_action(probe)
            if not receipt.accepted or receipt.action_id != probe.action_id:
                return client.give_up(receipt.reason or "invalid load test")
            steps += offset
            submissions += 1
            previous, obs = obs, client.read_observation()
            if not obs.valid or obs.track != spec.track or obs.obs_seq <= previous.obs_seq:
                return client.give_up("invalid load observation")
            sensor = client.oracle_physics(obs)
            if sensor is not None:
                adjust = comply if phase == "close" else transfer
                chunks = adjust(spec, initial_obs, obs, sensor, chunks, i, offset, client.debug_candidate)
        rows = chunks[i].targets_rad[offset:]
        chunk = replace(
            chunks[i], obs_seq=obs.obs_seq, targets_rad=rows, duration_s=len(rows) / spec.control_hz
        )
        if obs.remaining_budget.max_steps < len(chunk.targets_rad) or obs.remaining_budget.max_actions < 1:
            return client.give_up("insufficient budget")
        receipt = client.submit_action(chunk)
        if receipt.action_id != chunk.action_id or not receipt.accepted:
            return client.give_up(receipt.reason or "invalid receipt")
        steps += len(chunk.targets_rad)
        submissions += 1
    return EpisodeVerdictSummary(
        spec.episode_handle,
        spec.task_id,
        False,
        "submitted_pending_judgment",
        False,
        steps,
        {"actions_submitted": submissions},
    )

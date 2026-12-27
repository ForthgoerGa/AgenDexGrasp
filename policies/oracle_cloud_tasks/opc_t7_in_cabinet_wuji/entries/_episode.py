from dataclasses import replace
from math import dist

from dg_contracts import EpisodeVerdictSummary, ObservationTrack, TaskId
from dg_sdk import PolicyClient
from skills import (
    apply_bimanual_catch_up, apply_bimanual_pitch_follow, plan_bimanual_grasp, plan_clutter_grasp,
    plan_confined_grasp, plan_general_grasp, plan_multi_grasp,
)


def execute(client: PolicyClient, expected: TaskId) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    if spec.task_id != expected:
        return client.give_up(f"expected {expected.value}")
    handles = spec.target_handles
    if not handles or len(set(handles)) != len(handles) or (expected != TaskId.T5 and len(handles) != 1):
        return client.give_up("invalid target handles")
    obs = client.read_observation()
    objects = {obj.handle_id: obj for obj in obs.objects}
    if any(h not in objects or objects[h].pose_world is None for h in handles):
        return client.give_up("missing target")
    targets = tuple(objects[h] for h in handles)
    blockers = tuple(obj for obj in obs.objects if obj.handle_id not in handles)
    try:
        if expected == TaskId.T6:
            chunks = plan_bimanual_grasp(spec, obs, targets[0])
        elif expected == TaskId.T5:
            chunks = plan_multi_grasp(spec, obs, targets, blockers)
        elif expected == TaskId.T7:
            chunks = plan_confined_grasp(spec, obs, targets[0], blockers)
        else:
            planner = plan_clutter_grasp if expected == TaskId.T3 else plan_general_grasp
            chunks = planner(spec, obs, targets[0], blockers)
    except ValueError as exc:
        return client.give_up(str(exc))
    steps = 0
    for index, chunk in enumerate(chunks):
        if index:
            previous = obs
            obs = client.read_observation()
            if (not obs.valid or obs.track != spec.track or obs.obs_seq <= previous.obs_seq
                    or obs.sim_time_s < previous.sim_time_s):
                return client.give_up("invalid observation")
        phase = chunk.action_id.split(":")[-1]
        if spec.track == ObservationTrack.G1 and phase in ("pregrasp", "grasp", "close"):
            poses = {obj.handle_id: obj.pose_world for obj in obs.objects}
            for target in targets:
                pose = poses.get(target.handle_id)
                if pose is None or dist(pose.xyz_m, target.pose_world.xyz_m) > .025:
                    return client.give_up("target lost or displaced")
        if obs.remaining_budget.max_steps < len(chunk.targets_rad):
            return client.give_up("insufficient steps")
        if obs.remaining_budget.max_actions < 1:
            return client.give_up("insufficient actions")
        if expected == TaskId.T6 and phase == "hold":
            try:
                chunk = apply_bimanual_catch_up(spec, obs, targets[0].pose_world.xyz_m[2], chunk)
                if spec.track == ObservationTrack.G1:
                    chunk = apply_bimanual_pitch_follow(spec, obs, targets[0].pose_world, chunk)
            except ValueError as exc:
                return client.give_up(str(exc))
        receipt = client.submit_action(replace(chunk, obs_seq=obs.obs_seq))
        if receipt.action_id != chunk.action_id or not receipt.accepted:
            return client.give_up(receipt.reason or "invalid receipt")
        steps += len(chunk.targets_rad)
    return EpisodeVerdictSummary(
        spec.episode_handle, spec.task_id, False, "submitted_pending_judgment", False,
        steps, {"actions_submitted": len(chunks)},
    )

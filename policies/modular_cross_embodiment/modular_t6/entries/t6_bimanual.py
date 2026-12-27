from dataclasses import replace
import time

import numpy as np

from dg_contracts import EpisodeVerdictSummary, TaskId
from dg_sdk import PolicyClient
from skills.bimanual_grasp import (
    ContactControl,
    MotionCache,
    SOLVER_ERRORS,
    plan_bimanual_grasp,
    track_carrier,
)


def _target_view(obs, handle):
    return next((obj for obj in obs.objects if obj.handle_id == handle), None)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    cpu_deadline = time.process_time() + 14.0
    cache = MotionCache(cpu_deadline)
    try:
        return _execute(client, cache)
    except SOLVER_ERRORS as exc:
        return client.give_up(str(exc) or "invalid motion geometry")


def _execute(client, cache):
    spec = client.describe_task()
    if spec.task_id != TaskId.T6 or len(spec.target_handles) != 1:
        return client.give_up("expected one bimanual target")
    (handle,) = spec.target_handles
    obs = client.read_observation()
    target = _target_view(obs, handle)
    if target is None or target.pose_world is None:
        return client.give_up("missing target")
    try:
        chunks = list(plan_bimanual_grasp(spec, obs, target, client.debug_candidate, cache))
    except SOLVER_ERRORS as exc:
        client.debug_candidate("plan", False, str(exc), {"steps_left": obs.remaining_budget.max_steps})
        return client.give_up(str(exc))
    if not chunks:
        return client.give_up("no motion candidates")
    steps = 0
    lower, upper = np.asarray(spec.joint_limits_rad).T
    lower, upper = lower + 1e-6, upper - 1e-6
    contact = None
    retried = False
    replan = False
    reference = target.pose_world
    for index, chunk in enumerate(chunks):
        if index:
            previous = obs
            obs = client.read_observation()
            if (
                not obs.valid
                or obs.track != spec.track
                or obs.obs_seq <= previous.obs_seq
                or obs.sim_time_s < previous.sim_time_s
            ):
                return client.give_up("invalid observation")
        current = _target_view(obs, handle) if index else target
        if current is None or current.pose_world is None:
            return client.give_up("target lost")
        pose = current.pose_world
        if time.process_time() >= cache.cpu_deadline:
            return client.give_up("motion CPU deadline")
        if replan:
            # The release includes a settling interval. Recompute the faces and
            # both pad poses from this observation, with the arms already nearby.
            target = current
            reference = pose
            chunks[index:] = plan_bimanual_grasp(
                spec, obs, target, client.debug_candidate, cache, retry_from=last
            )
            chunk = chunks[index]
            replan = False
        phase = chunk.action_id.split(":")[-1]
        if phase in ("pregrasp", "grasp", "close"):
            chunks[index:], reference = track_carrier(spec, obs, reference, pose, chunks[index:], cache)
            chunk = chunks[index]
        if phase in ("close", "press"):
            sensor = client.oracle_physics(obs)
            if phase == "close" and sensor is not None and obs.remaining_budget.max_actions > 25:
                contact = ContactControl(chunk, obs.remaining_budget, spec.control_hz, target, retried)
            if contact is not None:
                chunks[index:] = contact.advance(
                    spec, obs, sensor, cache, chunks[index:], client.debug_candidate
                )
                chunk = chunks[index]
                phase = chunk.action_id.split(":")[-1]
        if phase == "carry":
            sensor = client.oracle_physics(obs)
            if not retried and contact.needs_retry(spec, obs, sensor, pose):
                chunk = contact.release(spec, obs, cache, last)
                client.debug_candidate("retry", True, "early slip", {
                    "rise_mm": 1000 * (pose.xyz_m[2] - contact.z0),
                    "steps_left": obs.remaining_budget.max_steps,
                })
                retried = replan = True
                contact = None
            else:
                chunk = contact.carry(spec, sensor, chunk, pose)
        if obs.remaining_budget.max_steps < len(chunk.targets_rad) or obs.remaining_budget.max_actions < 1:
            return client.give_up("insufficient budget")
        rows = np.clip(chunk.targets_rad, lower, upper)
        last = rows[-1]
        if time.process_time() >= cache.cpu_deadline:
            return client.give_up("motion CPU deadline")
        receipt = client.submit_action(replace(chunk, obs_seq=obs.obs_seq, targets_rad=tuple(map(tuple, rows))))
        if receipt.action_id != chunk.action_id or not receipt.accepted:
            return client.give_up(receipt.reason or "invalid receipt")
        steps += len(chunk.targets_rad)
    return EpisodeVerdictSummary(
        spec.episode_handle,
        spec.task_id,
        False,
        "submitted_pending_judgment",
        False,
        steps,
        {"actions_submitted": len(chunks)},
    )

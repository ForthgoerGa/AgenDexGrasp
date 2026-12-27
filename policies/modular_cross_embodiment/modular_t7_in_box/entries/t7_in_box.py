"""Vertical bin extraction from causal G1 observations."""

import time

from dg_contracts import EpisodeVerdictSummary, TaskId
from dg_sdk import PolicyClient
from skills.compliant import Guard
from skills.confined_grasp import Geometry, SOLVER_ERRORS, plan


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    if spec.task_id != TaskId.T7 or spec.extraction_min_z_m is None:
        return client.give_up("expected vertical extraction")
    obs = client.read_observation()
    # Leave time for physics and the final hold even after several replans.
    allowance = obs.remaining_budget.max_wall_s
    cpu_deadline = time.process_time() + min(35., 0.4 * allowance)
    wall_deadline = time.monotonic() + 0.86 * allowance
    try:
        (handle,) = spec.target_handles
        (state,) = obs.robot_joints
        model = Geometry(spec, state, client.debug_candidate, cpu_deadline)
        model.wall_deadline = wall_deadline
        guard = Guard(client, spec, obs, model, handle)
        target, clutter = guard.scene()
        route = plan(model, spec, target, clutter, obs.remaining_budget.max_steps)
        guard.run(route)
        return EpisodeVerdictSummary(
            spec.episode_handle, spec.task_id, False, "submitted_pending_judgment",
            False, guard.steps, {"actions_submitted": guard.actions},
        )
    except SOLVER_ERRORS as exc:
        return client.give_up(str(exc) or "no feasible grasp")

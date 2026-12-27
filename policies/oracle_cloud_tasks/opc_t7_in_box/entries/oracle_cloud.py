"""Live cloud entry for one calibrated arm-hand rig or two matching rigs."""

import numpy as np

from dg_contracts import ActionChunk, EpisodeVerdictSummary, ObservationTrack, TaskId
from dg_sdk import PolicyClient
from skills import make_cloud_attempt, make_cloud_candidate


def _xyz(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").reshape(-1, 3)


def _run(client: PolicyClient, variant: str | None, *, candidate: bool = False) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    if (spec.track != ObservationTrack.ORACLE_CLOUD or spec.control_hz != 120.
            or (spec.task_id == TaskId.T7) != (variant is not None)
            or spec.fixtures or spec.extraction_aabb_m or spec.extraction_min_z_m is not None
            or spec.protected_handles or spec.forbidden_handles or not spec.embodiments):
        return client.give_up("expected a cloud-only task")
    task = variant or spec.task_id.value
    hand = {12: "xhand", 22: "shadow", 20: "wuji"}.get(spec.embodiments[0].hand_dof)
    if (not hand or tuple(b.side for b in spec.embodiments) != spec.robot_names
            or tuple(n for b in spec.embodiments for n in b.joint_names) != spec.joint_names):
        return client.give_up("invalid robot calibration")
    factory = make_cloud_candidate if candidate else make_cloud_attempt
    if (type(spec.budget.max_steps) is not int or type(spec.budget.max_actions) is not int
            or spec.budget.max_actions != spec.budget.max_steps
            or spec.budget.max_steps not in (481, 1321 if task == "T6" else 3601)):
        return client.give_up("unsupported cloud budget")
    max_ticks = spec.budget.max_steps - 1
    controller = factory(task, hand, spec.embodiments, simulated=True, max_ticks=max_ticks)
    for tick in range(max_ticks + 1):
        frame = client.read_observation()
        if (frame.track != spec.track or not frame.valid or frame.objects or frame.obs_seq != tick
                or tuple(s.camera_id for s in frame.sensors) != spec.target_handles
                or tuple(j.robot_id for j in frame.robot_joints) != spec.robot_names
                or tuple(n for j in frame.robot_joints for n in j.joint_names) != spec.joint_names):
            return client.give_up("invalid cloud stream")
        targets = tuple(_xyz(s.target_xyz_f32le) for s in frame.sensors)
        environment = _xyz(frame.sensors[0].environment_xyz_f32le)
        q = np.concatenate([j.positions_rad for j in frame.robot_joints])
        try:
            reference = controller.step(tick, targets, environment, q)
        except ValueError as exc:
            return client.give_up(str(exc))
        if tick == max_ticks or controller.finished:
            if tick < 480:
                return client.give_up("incomplete cloud attempt")
            break
        action = ActionChunk(f"cloud_{tick}", tick, (tuple(reference),), 1. / 120.,
                             spec.robot_names, spec.joint_names)
        receipt = client.submit_action(action)
        if not receipt.accepted or receipt.action_id != action.action_id or receipt.applied_tick != tick + 1:
            return client.give_up("invalid cloud action receipt")
    return EpisodeVerdictSummary(spec.episode_handle, spec.task_id, False,
                                 "submitted_pending_judgment", False, tick)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, None)


def run_box(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, "T7_in_box")


def run_cabinet(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, "T7_in_cabinet")


def run_candidate(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, None, candidate=True)


def run_box_candidate(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, "T7_in_box", candidate=True)


def run_cabinet_candidate(client: PolicyClient) -> EpisodeVerdictSummary:
    return _run(client, "T7_in_cabinet", candidate=True)

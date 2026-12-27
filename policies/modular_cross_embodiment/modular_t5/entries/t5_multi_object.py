"""Plan an enclosure and verify the complete load before raising the wrist."""

import numpy as np
from dg_contracts import ActionChunk, EpisodeVerdictSummary, TaskId
from dg_primitives import smoothstep_quintic
from dg_sdk import PolicyClient
from skills._motion import motion_scale, recage, yield_to_load
from skills.multi_grasp import plan_multi_grasp


def _positions(obs, handles):
    objects = {o.handle_id: o.pose_world for o in obs.objects}
    if not all(objects.get(h) is not None for h in handles):
        raise ValueError("missing object pose")
    return np.array([objects[h].xyz_m for h in handles])


def _load(client, obs, handles, initial, phase):
    """Measure target motion and support. The vertical normal omits tangential friction."""
    positions = _positions(obs, handles)
    rise = positions[:, 2] - initial[:, 2]
    sensor = client.oracle_physics(obs)
    robot = obs.robot_joints[0].robot_id
    support = np.zeros(len(handles))
    velocity = np.zeros((len(handles), 3))
    force = upward = weight = 0.0
    touches = set()
    if sensor is not None:
        force = float(np.linalg.norm(sensor.hand_net_force_n.get(robot, 0.0)))
        upward = float(sensor.hand_upward_force_n.get(robot, 0.0))
        weight = 9.81 * sum(sensor.mass_kg.get(h, 0.0) for h in handles)
        touches = set(handles).intersection(sensor.hand_contact_targets.get(robot, ()))
        support = np.array([sensor.external_support_n.get(h, 0.0) for h in handles])
        velocity = np.array([sensor.linear_velocity_m_s.get(h, (0.0, 0.0, 0.0)) for h in handles])
    # INVARIANT: A frictional grasp can rise with a negative sum of vertical normal forces.
    vz = velocity[:, 2]
    sliding = np.linalg.norm(velocity[:, :2], axis=1)
    stalled = (rise < 0.0006) & (vz < 0.007)
    left = stalled | ((support > 0.05) & (rise < 0.004))
    slip = (vz < -0.018) & (vz < np.median(vz) - 0.012)
    if phase == "probe":
        left |= rise < 0.0006
    lost = bool(np.any(left) or (sensor is not None and not touches and np.any(support > 0.05)))
    pick = left.copy()
    if not pick.any():
        pick[np.argmin(rise)] = True
    offset = positions[pick, :2].mean(0) - initial[:, :2].mean(0)
    offset *= min(0.32, 0.004 / max(0.0001, np.linalg.norm(offset)))
    excess = support.sum() - weight
    pressure = force > max(5.0, 4.0 * weight) or excess > 4.0
    if phase == "gather":
        pressure |= len(handles) >= 4 and (force > max(1.6, 1.8 * weight) or excess > 1.2)
        pressure |= bool(touches) and force > 2.0 and (sliding.max() > 0.22 or vz.min() < -0.11)
    client.debug_candidate(
        phase,
        True,
        "load",
        {
            "up_n": upward,
            "weight_n": float(weight),
            "support_n": float(support.sum()),
            "contacts": float(len(touches)),
            "rise_mm": float(1000 * rise.min()),
            "left": float(left.sum()),
            "force_n": force,
            "lowest_vz": float(vz.min()),
            "max_xy_speed": float(sliding.max()),
            "slip": float(slip.any()),
            "overload": float(pressure),
        },
    )
    return lost, np.r_[offset, 0.0], bool(pressure), bool(slip.any() and touches)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    obs = client.read_observation()
    handles = spec.target_handles
    targets = tuple(o for o in obs.objects if o.role == "target")
    blockers = tuple(o for o in obs.objects if o.role != "target")
    if (
        spec.task_id != TaskId.T5
        or not obs.valid
        or obs.track != spec.track
        or {o.handle_id for o in targets} != set(handles)
        or len(targets) < 2
        or set(handles).intersection(spec.protected_handles)
    ):
        return client.give_up("invalid targets")
    steps = actions = 0
    try:
        initial = _positions(obs, handles)
        protected = _positions(obs, spec.protected_handles) if spec.protected_handles else None
        arm, paths, obstacles, mode = plan_multi_grasp(spec, obs, targets, blockers, client.debug_candidate)
        order = np.argsort(arm.indices)

        def send(name, rows):
            nonlocal obs, steps, actions
            if (
                not obs.valid
                or obs.remaining_budget.max_steps < len(rows)
                or obs.remaining_budget.max_actions < 1
            ):
                raise ValueError("invalid observation or budget")
            if protected is not None:
                drift = _positions(obs, spec.protected_handles) - protected
                if np.linalg.norm(drift, axis=1).max() > 0.008:
                    raise ValueError("protected object movement")
            chunk = ActionChunk(
                f"{obs.obs_seq}:{name}",
                obs.obs_seq,
                tuple(map(tuple, rows[:, order])),
                len(rows) / spec.control_hz,
                spec.robot_names,
                spec.joint_names,
            )
            receipt = client.submit_action(chunk)
            if not receipt.accepted or receipt.action_id != chunk.action_id:
                raise ValueError(receipt.reason or "invalid receipt")
            steps += len(rows)
            actions += 1
            if name != "hold":
                prev = obs
                obs = client.read_observation()
                if (
                    not obs.valid
                    or obs.track != spec.track
                    or obs.obs_seq <= prev.obs_seq
                    or obs.sim_time_s < prev.sim_time_s
                ):
                    raise ValueError("invalid observation")

        hold = round(spec.control_hz * 1.15)
        send("reach", paths[0])
        send("grasp", paths[1])
        cut = round(0.61 * len(paths[2]))
        send("gather", paths[2][:cut])
        _, _, excess, _ = _load(client, obs, handles, initial, "gather")
        pressure = excess and yield_to_load(spec, arm, paths, cut, obstacles)
        if excess:
            client.debug_candidate("pressure", pressure, "ease curl", {})
        send("close", paths[2][cut:])
        _, _, overload, _ = _load(client, obs, handles, initial, "close")
        send("probe", paths[3])
        lost, offset, loaded, _ = _load(client, obs, handles, initial, "probe")
        carry = paths[4]
        if lost and obs.remaining_budget.max_actions >= 5:
            try:
                retry = recage(
                    spec,
                    arm,
                    paths,
                    obstacles,
                    offset,
                    -0.045
                    if overload or loaded
                    else (0.015 if mode in ("dome", "brace", "split", "grid") else 0.085),
                    obs.remaining_budget.max_steps - hold,
                )
            except ValueError as exc:
                client.debug_candidate("retry", False, str(exc), {})
            else:
                for phase, rows in zip(("release", "recage", "check"), retry):
                    send(phase, rows)
                carry = retry[-1]
                lost, _, loaded, slipping = _load(client, obs, handles, initial, "check")
        send("lift", carry)
        lost, _, loaded, slipping = _load(client, obs, handles, initial, "lift")
        rest = np.tile(carry[-1], (hold, 1))
        if slipping and not lost and not loaded and not pressure:
            stroke = paths[2][-1] - paths[1][-1]
            stroke[: arm.arm_dof] = 0.0
            goal = np.clip(rest[0] + np.clip(0.015 * stroke, -0.008, 0.008), *arm.limits.T)
            n = round(0.55 * spec.control_hz)
            ramp = np.r_[smoothstep_quintic(n), np.ones(hold - n)]
            rows = rest + ramp[:, None] * (goal - rest[0])
            if (
                motion_scale(
                    rows, rest[0], spec.control_hz, np.minimum(arm.velocity_limits, 1.3), 7.0, 55.0
                )
                <= 1.0
            ):
                rest = rows
        send("hold", rest)
    except ValueError as exc:
        return client.give_up(str(exc))
    return EpisodeVerdictSummary(
        spec.episode_handle,
        spec.task_id,
        False,
        "submitted_pending_judgment",
        False,
        steps,
        {"actions_submitted": actions},
    )

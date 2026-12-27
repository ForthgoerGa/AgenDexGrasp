"""Single-arm dense clutter policy."""

import itertools
import time

import numpy as np
from dg_contracts import ActionChunk, EpisodeVerdictSummary, TaskId
from dg_primitives import (
    check_pose_clearance,
    smoothstep_quintic,
    verify_waypoints_kinematics,
)
from dg_sdk import PolicyClient

from skills.clutter_grasp import (
    SOLVER_ERRORS,
    fit_clutter_grasp,
    free_obstructed_pad,
    recenter,
    retry_offset,
    vertical,
)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    cpu_deadline = time.process_time() + 210.0
    try:
        return _execute(client, cpu_deadline)
    except SOLVER_ERRORS as exc:
        return client.give_up(str(exc) or "invalid geometry")


def _execute(client, cpu_deadline):
    spec = client.describe_task()
    if spec.task_id != TaskId.T3 or len(spec.target_handles) != 1:
        return client.give_up("expected one clutter target")
    (handle,) = spec.target_handles
    obs = client.read_observation()
    initial_wall = obs.remaining_budget.max_wall_s
    initial = {o.handle_id: np.array(o.pose_world.xyz_m) for o in obs.objects if o.pose_world}
    if handle not in initial:
        return client.give_up("missing target")
    hz = spec.control_hz
    steps = actions = 0
    debug = client.debug_candidate
    previous = []
    last = None
    hold_ticks = round(1.12 * hz)

    def submit(phase, rows):
        nonlocal obs, steps, actions, last
        if not len(rows) or not np.isfinite(rows).all():
            raise ValueError("invalid motion")
        rows = np.clip(rows, *arm.limits.T)
        if len(rows) > obs.remaining_budget.max_steps or not obs.remaining_budget.max_actions:
            raise ValueError("insufficient motion budget")
        chunk = ActionChunk(
            f"{obs.obs_seq}:{phase}",
            obs.obs_seq,
            tuple(map(tuple, rows[:, np.argsort(arm.indices)])),
            len(rows) / hz,
            spec.robot_names,
            spec.joint_names,
        )
        receipt = client.submit_action(chunk)
        if not receipt.accepted or receipt.action_id != chunk.action_id:
            raise ValueError(receipt.reason or "invalid receipt")
        steps += len(rows)
        actions += 1
        last = rows[-1]
        if phase != "hold":
            obs = client.read_observation()
            if not obs.valid or obs.track != spec.track or obs.obs_seq <= chunk.obs_seq:
                raise ValueError("invalid observation")

    def read_load(phase):
        (state,) = obs.robot_joints
        robot = state.robot_id
        sensor = client.oracle_physics(obs)
        positions = {o.handle_id: np.array(o.pose_world.xyz_m) for o in obs.objects if o.pose_world}
        shift = positions.get(handle, reference) - reference
        extra = max(
            (p[2] - initial[k][2] for k, p in positions.items() if k != handle and k in initial),
            default=0,
        )
        if sensor is None:
            return shift, extra, False, 0.0, False
        force = sensor.hand_net_force_n.get(robot, 0.0)
        up = sensor.hand_upward_force_n.get(robot, 0.0)
        contact = handle in sensor.hand_contact_targets.get(robot, ())
        support = sensor.external_support_n.get(handle, 0.0)
        fixture = sensor.fixture_contact_n.get(handle, 0.0)
        weight = 9.81 * sensor.mass_kg.get(handle, 0.1)
        vz = sensor.linear_velocity_m_s.get(handle, (0.0, 0.0, 0.0))[2]
        pressure = max(force, support - weight, fixture)
        slipping = vz < -0.012 or (support > 0.2 * weight and up < weight)
        debug(
            phase,
            contact,
            "load",
            {
                "net_n": force,
                "fraction": fraction,
                "pad_z_mm": 1000 * pad_z,
                "width_mm": 1000 * grip.width,
                "height_mm": 1000 * grip.height,
                "up_n": up,
                "weight_n": weight,
                "support_n": support,
                "fixture_n": fixture,
                "vz": vz,
                "dx": 1000 * shift[0],
                "dy": 1000 * shift[1],
                "rise": 1000 * (shift[2] + reference[2] - initial[handle][2]),
                "extra": 1000 * extra,
            },
        )
        return shift, extra, contact, pressure, slipping

    def ramp(end, count):
        return last + smoothstep_quintic(count)[:, None] * (end - last)

    def guard_insertion(rows, heights, phase):
        """Stop a loaded insertion and shift the subsequent wrist path up with it."""
        for start in range(0, len(rows), 3):
            part = rows[start:start + 3]
            submit(phase, part)
            sensor = client.oracle_physics(obs)
            if sensor is None:
                continue
            force = sensor.hand_net_force_n.get(obs.robot_joints[0].robot_id, 0.0)
            if force < 32:
                continue
            rise = heights[start + len(part) - 1] + np.clip((force - 24) * 0.00016, 0.003, 0.010)
            if recenter(grip, np.array([0.0, 0.0, rise])):
                debug("unload", True, phase, {"force": force, "rise_mm": 1000 * rise})
                return rise
        return 0.0

    try:
        rejected = 0
        while True:
            target = next(o for o in obs.objects if o.handle_id == handle)
            others = tuple(o for o in obs.objects if o.handle_id != handle)
            try:
                grip = fit_clutter_grasp(spec, obs, target, others, debug, cpu_deadline, previous)
            except SOLVER_ERRORS as exc:
                client.debug_candidate("plan", False, str(exc), {"remaining": obs.remaining_budget.max_steps})
                if last is None:
                    return client.give_up(str(exc))
                break
            arm = grip.arm
            n = arm.arm_dof
            if last is None:
                last = arm.current
            reference = np.array(target.pose_world.xyz_m)
            fraction = 0.0

            # Estimate how far down the object both sides of the grasp can reach.
            pads = grip.pads
            tips = pads.fk(grip.opened, grip.rotation)[0][: pads.n] + grip.palm
            pad_z = min(tips[pads.opp, 2], tips[pads.sign > 0, 2].mean()) - spec.table_height_m
            high_pinch = grip.height < 0.035 and grip.width < 0.05 and pad_z > 0.40 * grip.height

            reach = np.r_[grip.path[-1], grip.opened]
            reach_ticks = round(hz * np.clip(abs(reach - last).max() * 0.84, 1.6, 3.0))
            if previous:
                reach_ticks = round(hz * np.clip(abs(reach - last).max() * 0.45, 0.50, 2.0))
            reach_path = ramp(reach, reach_ticks)
            report = verify_waypoints_kinematics(
                spec.embodiments[0],
                reach_path,
                dt_s=1 / hz,
                table_height_m=spec.table_height_m,
                sample_stride=10,
            )
            debug(
                "reach",
                True,
                "sweep",
                {
                    "clearance_mm": 1000 * report.min_table_clearance_m,
                    "remaining": obs.remaining_budget.max_steps - reach_ticks,
                },
            )
            if previous and (report.min_table_clearance_m < -0.04 or grip.residual_m > 0.025):
                debug("replan", False, "unreachable approach", {
                    "remaining": obs.remaining_budget.max_steps,
                    "residual_mm": 1000 * grip.residual_m,
                    "clearance_mm": 1000 * report.min_table_clearance_m,
                })
                previous.append((grip.closing_axis, grip.path[0].copy()))
                if rejected >= 3:
                    break
                rejected += 1
                continue
            rejected = 0
            submit("reach", reach_path)
            displacement = np.zeros(3)
            retreat = 0.0
            descent = round(1.55 * hz)
            cautious = grip.width > 0.11 or grip.width < 0.05
            cuts = (
                (0, 0.40, 0.55, 0.62, 0.67, 0.71, 0.75, 0.79, 0.83, 0.87, 0.92, 1.0)
                if cautious
                else (0, 0.40, 0.57, 0.65, 0.70, 0.74, 0.78, 0.82, 0.87, 0.93, 1.0)
            )
            for start, end in itertools.pairwise(cuts):
                shift, _, contact, pressure, _ = read_load("descent")
                if pressure > 32 and start >= 0.40:
                    # Retreat to the most recent attainable height, avoiding
                    # sustained loading when a proximal phalanx meets the rim.
                    dz = 0.16 * (1 - smoothstep_quintic(descent)[round(start * descent) - 1])
                    if recenter(grip, np.array([0.0, 0.0, dz])):
                        if not contact and grip.width < 0.05:
                            free_obstructed_pad(grip, obs, spec, last[n:])
                        retreat = dz
                        break
                delta = np.clip(shift - displacement, -0.025, 0.025)
                delta[2] = np.clip(delta[2], -0.003, 0.003)
                old = vertical(grip, True, descent)
                if not contact and np.linalg.norm(delta) > 0.0004 and recenter(grip, delta):
                    displacement += delta
                sl = slice(round(start * descent), round(end * descent))
                path = old[sl]
                path += smoothstep_quintic(len(path))[:, None] * (vertical(grip, True, descent)[sl] - path)
                rows = np.column_stack((path, np.tile(grip.opened, (len(path), 1))))
                if start >= 0.40:
                    heights = 0.16 * (1 - smoothstep_quintic(descent)[sl])
                    retreat = guard_insertion(rows, heights, "descend")
                    if retreat:
                        break
                else:
                    submit("descend", rows)
            shift, _, contact, pressure, _ = read_load("seat")
            correction = np.clip(shift - displacement, -0.015, 0.015)
            correction[2] = np.clip((pressure - 24) * 0.00012, 0, 0.007)
            if np.linalg.norm(correction) > 0.001 and recenter(grip, correction):
                displacement += correction
                submit("adjust", ramp(np.r_[grip.path[0], grip.opened], round(0.22 * hz)))
            stroke = grip.closed - grip.opened
            seat_load = pressure
            for f in (0.32, 0.56, 0.76, 0.92, 1.0):
                # A blocked pad can pin the hand against a neighbor for
                # the whole stroke. Unload vertically while closing.
                if pressure > 42 and not contact and grip.width < 0.05:
                    relief_z = min(0.006, (pressure - 38) * 0.00025)
                    if recenter(grip, np.array([0.0, 0.0, relief_z])):
                        retreat += relief_z
                if pressure > 52:
                    # Preserve a partial squeeze when the table still bears
                    # most of the load. Relieve rapidly close to the force cap.
                    partial = contact and grip.width > 0.11 and 0.40 < fraction < 0.58
                    relief = 0.018 if partial and pressure < 95 else 0.07
                    f = max(0.0, fraction - relief)
                elif pressure > 32 and contact and grip.width >= 0.11:
                    # Limit reloading after releasing a highly stressed grasp.
                    f = min(f, fraction + (0.18 if pressure > 40 else 0.46))
                elif pressure > 26 and contact and grip.width < 0.05:
                    f = min(f, fraction + 0.16)
                elif pressure > 26 and contact and grip.width < 0.11:
                    f = min(f, fraction + 0.03)
                # After a blocked descent, slide the pads into the opening
                # as the fingers converge and unload the obstacles.
                if retreat > 0.001 and not contact and pressure < 38 and f <= 0.76:
                    distance = min(retreat, 0.009)
                    if grip.width < 0.05:
                        distance = min(distance, 0.004)
                    if recenter(grip, np.array([0.0, 0.0, -distance])):
                        retreat -= distance
                # Follow lateral motion early, before two-sided contact locks.
                drift = shift - displacement
                drift[2] = 0.0
                if f <= 0.76 and np.linalg.norm(drift) > 0.003 and pressure < 40:
                    move = np.clip(0.65 * drift, -0.006, 0.006)
                    if recenter(grip, move):
                        displacement += move
                submit("close", ramp(np.r_[grip.path[0], grip.opened + f * stroke], round(0.16 * hz)))
                fraction = f
                shift, _, contact, pressure, slip = read_load("close")
            if grip.width > 0.11 and contact and pressure < 26 and fraction > 0.75:
                fraction += 0.20
                submit(
                    "preload", ramp(np.r_[grip.path[0], grip.opened + fraction * stroke], round(0.18 * hz))
                )
                shift, _, contact, pressure, slip = read_load("preload")
            lift_ticks = round(1.65 * hz)
            hold_ticks = round(1.5 * hz)
            shallow = grip.height < 0.035 and grip.width >= 0.05
            for attempt in range(2):
                ascent = vertical(grip, False, lift_ticks)
                segments = np.array_split(ascent, 8)
                for index, part in enumerate(segments):
                    # A stalled, incomplete pinch needs preload as the wrist
                    # leaves the table. Never infer slip from upward force alone.
                    if grip.width > 0.11 and contact and 32 < pressure < 80 and 0.56 <= fraction < 0.78:
                        # A loaded rim can slip if pressure relief continues through lift-off.
                        fraction += 0.03
                    elif high_pinch and contact and pressure < 20 and 0.79 <= fraction < 1.60:
                        # Take up slack on a high edge as the object leaves its support.
                        fraction += min(0.16, 1.60 - fraction)
                    elif shallow and attempt == 0 and contact and fraction < 0.92 and pressure < 32:
                        # A thin edge can slip before the next load sample.
                        # Take up unused travel as table pressure falls away.
                        fraction += min(0.19, 0.92 - fraction)
                    elif grip.width > 0.11 and contact and fraction < 0.56 and pressure < 82:
                        fraction += np.clip((76 - pressure) * 0.006, 0, 0.14)
                    elif grip.width < 0.05 and contact and fraction < 0.79 and pressure < 62:
                        fraction += min(0.13, 0.79 - fraction)
                    elif pressure > 52:
                        fraction = max(0.0, fraction - 0.045)
                    elif pressure < 20 and (slip or not contact) and fraction < 1.22:
                        fraction += 0.06
                    hand = ramp(np.r_[last[:n], grip.opened + fraction * stroke], len(part))[:, n:]
                    submit("lift", np.column_stack((part, hand)))
                    shift, extra, contact, pressure, slip = read_load("lift")
                    if (previous or seat_load >= 34) and 2 <= index < 5 and not contact and shift[2] < 0.01 and extra < 0.015:
                        # The target stayed behind. Finish the empty retreat
                        # on the same IK branch and save time for another fit.
                        tail = np.vstack(segments[index + 1:])
                        retreat_path = tail[::-2][::-1]
                        submit("clear", np.column_stack((
                            retreat_path, np.tile(last[n:], (len(retreat_path), 1))
                        )))
                        break
                    if extra > 0.022 and extra > 0.8 * shift[2] and fraction > 0.35:
                        fraction = max(0.35, fraction - 0.12)
                    # Retry only after early contact loss, with the target
                    # still low and supported or falling back to the table.
                    if (
                        attempt == 0
                        and not previous
                        and seat_load < 34
                        and 1 <= index <= 3
                        and not contact
                        and slip
                        and shift[2] < 0.024
                        and extra < 0.02
                    ):
                        remaining = obs.remaining_budget
                        if (
                            remaining.max_steps >= round(3.30 * hz)
                            and remaining.max_actions >= 44
                            and time.process_time() < cpu_deadline
                        ):
                            break
                else:
                    break
                if previous or seat_load >= 34:
                    break

                # Reuse the screened wrist branch, hand FK and fitted poses.
                # Open above the object and wait for it to settle before
                # measuring the new center. Reserve a complete final hold.
                hold_ticks = round(1.12 * hz)
                # Leave more time for a wider second approach to a high pinch.
                duration = min(
                    round((1.48 if high_pinch else 1.2) * hz),
                    obs.remaining_budget.max_steps - hold_ticks - round(1.19 * hz),
                )
                lift_ticks = min(round(1.48 * hz), obs.remaining_budget.max_steps - duration - hold_ticks - round(0.25 * hz))
                release, lower, squeeze = np.array_split(
                    np.arange(duration),
                    [round(0.23 * duration), round((0.64 if high_pinch else 0.54) * duration)],
                )
                submit("release", ramp(np.r_[grip.path[1], grip.opened], len(release)))
                shift, _, _, _, _ = read_load("return")
                move = retry_offset(
                    grip, reference + shift, shift, displacement, retreat, spec.table_height_m
                )
                centered = recenter(grip, move)
                opening = grip.opened
                if high_pinch:
                    opening = np.clip(opening - 0.20 * stroke, pads.lb, pads.ub)
                landing = np.r_[grip.path[0], opening]
                floor = check_pose_clearance(
                    spec.embodiments[0], landing, table_height_m=spec.table_height_m
                )
                debug(
                    "retry",
                    centered,
                    "settled target",
                    {
                        "dz_mm": 1000 * move[2],
                        "residual_mm": 1000 * grip.residual_m,
                        "clearance_mm": 1000 * floor["min_table_clearance_m"],
                        "remaining": obs.remaining_budget.max_steps,
                    },
                )
                heights = (0.04 - move[2] * centered) * (1 - smoothstep_quintic(len(lower)))
                guard_insertion(ramp(landing, len(lower)), heights, "reseat")
                shift, _, contact, pressure, slip = read_load("seat")
                fraction = 0.0
                for segment, f in zip(np.array_split(squeeze, 4), (0.42, 0.78, 1.07, 1.32)):
                    if pressure > 55:
                        f = max(0.0, fraction - 0.08)
                    elif pressure > 35:
                        f = min(f, fraction + 0.10)
                    submit("reclose", ramp(np.r_[grip.path[0], grip.opened + f * stroke], len(segment)))
                    fraction = f
                    shift, _, contact, pressure, slip = read_load("reclose")
            # Check for an actual hold after settling. A drop here can
            # still be recovered while there is time for another grasp.
            submit("test", np.tile(last, (round(0.25 * hz), 1)))
            shift, extra, contact, pressure, slip = read_load("verify")
            rise = reference[2] + shift[2] - initial[handle][2]
            if rise >= 0.104 and extra < 0.095 and (contact or not slip):
                break
            remaining = obs.remaining_budget
            # Reserve release, settling, longest reach, descent, correction,
            # closure, preload, ascent, the load check and final hold.
            reserve = sum(round(hz * t) for t in (
                0.45, 0.22, 2.0, 1.55, 0.22, 0.18, 1.65, 0.25, 1.5
            )) + 5 * round(0.16 * hz)
            # Estimate simulation and observation overhead from this run.
            # Guarded descents consume extra actions even at fixed duration.
            wall_per_tick = max(0.0, initial_wall - remaining.max_wall_s) / max(1, steps)
            if (
                remaining.max_steps < reserve
                or remaining.max_actions < 76
                or remaining.max_wall_s < wall_per_tick * reserve
                or time.process_time() >= cpu_deadline - 5.0
            ):
                break
            previous.append((grip.closing_axis, grip.path[0].copy()))
            submit("release", ramp(np.r_[grip.path[-1], grip.opened], round(0.45 * hz)))
            submit("settle", np.tile(last, (round(0.22 * hz), 1)))
            debug("replan", True, "refresh geometry", {
                "remaining": obs.remaining_budget.max_steps,
                "rise_mm": 1000 * rise,
                "residual_mm": 1000 * grip.residual_m,
                "clearance_mm": 1000 * report.min_table_clearance_m,
            })
        submit("hold", np.tile(last, (hold_ticks, 1)))
    except SOLVER_ERRORS as exc:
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

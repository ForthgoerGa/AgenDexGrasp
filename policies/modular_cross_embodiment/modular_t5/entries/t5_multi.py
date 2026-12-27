"""Plan an enclosure and verify the complete load before raising the wrist."""

from dataclasses import replace
from time import process_time

import numpy as np
from dg_contracts import ActionChunk, EpisodeVerdictSummary, TaskId
from dg_primitives import smoothstep_quintic
from dg_sdk import PolicyClient
from skills._motion import clear, motion_scale, segment, yield_to_load
from skills.cluster_hand import ContactModel, cluster_arm
from skills.multi_grasp import plan_multi_grasp, _cloud
from skills.scoop import ERRORS, balance_lanes, cradle, refine, move, follow_through, closure_arc, raise_transit
from skills.herd import packing_frame, outlier, sweep, retract


MIN_RISE = 0.100
HOLD_FRAMES = 121


def _shortfall(rise, support, phase):
    """Apply the full lift requirement only once the wrist has settled."""
    threshold = MIN_RISE if phase == "settle" else 0.012
    return [height < threshold or load > 0.05 for height, load in zip(rise, support, strict=True)]


def _extra_height(rise):
    """Allow a small vertical correction for a low but intact grasp."""
    lowest = min(rise)
    if MIN_RISE - 0.020 <= lowest < MIN_RISE:
        return MIN_RISE + 0.010 - lowest
    return 0.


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
        support = np.array([
            max(sensor.external_support_n.get(h, 0.0), sensor.fixture_contact_n.get(h, 0.0))
            for h in handles
        ])
        velocity = np.array([sensor.linear_velocity_m_s.get(h, (0.0, 0.0, 0.0)) for h in handles])
    # INVARIANT: A frictional grasp can rise with a negative sum of vertical normal forces.
    vz = velocity[:, 2]
    sliding = np.linalg.norm(velocity[:, :2], axis=1)
    stalled = (rise < 0.0006) & (vz < 0.007)
    left = stalled | ((support > 0.05) & (rise < 0.004))
    # A cluster can also slip as a unit, with very little relative velocity.
    slip = (vz < -0.018) & ((vz < np.median(vz) - 0.012) | (np.median(vz) < -0.018))
    if phase in ("lift", "settle") and force < weight and not left.any():
        # The wrist has stopped. Lateral creep can precede a vertical drop.
        slip |= sliding > 0.009
    if phase == "sample":
        left = (rise < 0.004) & ((support > 0.05) | (vz < 0.01))
        for i, height in enumerate(rise):
            client.debug_candidate("transfer", bool(not left[i]), "target", dict(
                index=float(i), rise_mm=float(1000 * height), vz=float(vz[i]),
                support_n=float(support[i]), direct=float(handles[i] in touches)))
    if phase in ("probe", "lift", "settle"):
        left = np.array(_shortfall(rise, support, phase))
        # A target riding on another part may rise without direct support.
        if sensor is not None and phase in ("probe", "settle"):
            left |= np.array([h not in touches for h in handles])
    lost = bool(np.any(left) or (sensor is not None and not touches and np.any(support > 0.05)))
    # A low net reading can also mean a balanced pinch. Only treat it as
    # a lost load when all contacts have gone.
    if sensor is not None and not touches and upward < weight and force < 0.25 * weight:
        lost = True
    pressure = force >= 62.0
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
    return lost, left, bool(pressure), bool(slip.any() and touches)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    obs = client.read_observation()
    cpu_deadline = process_time() + 0.8 * obs.remaining_budget.max_wall_s
    handles = spec.target_handles
    target_by_handle = {o.handle_id: o for o in obs.objects if o.role == "target"}
    # Keep planner geometry in the same order used by target position and
    # missed-object measurements. Several multi-object grasp heuristics assign
    # distinct roles to the first and last targets, so observation order must
    # not change the selected grasp.
    targets = tuple(target_by_handle[h] for h in handles if h in target_by_handle)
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
        model = ContactModel(cluster_arm(spec, obs), cpu_deadline)
        client.debug_candidate("span", True, "sampled pad centers", dict(
            maximum_mm=float(model.spans[1].max() * 1000),
            bank_mm=float(model.spans[1][1:, 1:].max() * 1000)))
        arm = model.arm
        home = arm.current.copy()
        shapes = {o.handle_id: o.vertices_local_m for o in obs.objects}

        def scene():
            current = {obj.handle_id: obj for obj in obs.objects}
            if any(h not in current or current[h].pose_world is None for h in handles):
                raise ValueError("missing live geometry")
            live = tuple(replace(o, vertices_local_m=shapes.get(o.handle_id) or o.vertices_local_m)
                         for o in obs.objects)
            return (tuple(o for o in live if o.handle_id in handles),
                    tuple(o for o in live if o.handle_id not in handles))

        def live_clouds():
            current = {obj.handle_id: obj for obj in scene()[0]}
            return [_cloud(current[h]) for h in handles]

        def measured():
            state = obs.robot_joints[0]
            feedback = dict(zip(state.joint_names, state.positions_rad))
            return np.array([feedback[j] for j in spec.embodiments[0].joint_names])

        def sync():
            arm.current[:] = np.clip(measured(), *arm.limits.T)
            arm.solutions.clear()

        order = np.argsort(arm.indices)

        def send(name, rows):
            nonlocal obs, steps, actions
            if process_time() >= cpu_deadline:
                raise ValueError("episode CPU deadline")
            if (
                not obs.valid
                or obs.remaining_budget.max_steps < len(rows)
                or obs.remaining_budget.max_actions < 1
            ):
                raise ValueError("invalid observation or budget")
            # Feedback and spline interpolation can round a saturated actuator
            # a fraction of a radian beyond its public limit.
            if not np.isfinite(rows).all():
                raise ValueError("nonfinite trajectory")
            rows = np.clip(rows, arm.limits[:, 0] + 1.e-6, arm.limits[:, 1] - 1.e-6)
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

        hold = max(HOLD_FRAMES + 14, round(spec.control_hz * 1.15))
        bounds = initial[:, :2].min(0), initial[:, :2].max(0)
        strokes = 0

        def force():
            sensor = client.oracle_physics(obs)
            if sensor is None:
                return 0.
            robot = obs.robot_joints[0].robot_id
            net = float(np.linalg.norm(sensor.hand_net_force_n.get(robot, 0.)))
            arm_load = getattr(sensor, "arm_contact_n", {})
            return max(net, float(np.linalg.norm(arm_load.get(robot, 0.)))) if hasattr(arm_load, "get") else net

        def guarded(phase, rows, check=None):
            """Stop driving on contact. Reset actuator targets to measured joints."""
            end = None
            start = 0
            while start < len(rows):
                if check is not None and check():
                    break
                near = (phase == "reach" or (phase == "descend" and start >= 0.58 * len(rows))
                        or force() > 15.)
                spare = obs.remaining_budget.max_actions - (obs.remaining_budget.max_steps + 9) // 10
                interval = 3 if near and spare > (24 if attempt else 57) else 10
                # Shifted parts may hit the fingertips early on a retry.
                if (attempt >= 2 and phase == "descend" and near and spare > 80
                        and mode != "pair_brace"):
                    interval = 1
                part = rows[start:start + interval]
                start += len(part)
                send(phase, part)
                end = part[-1]
                load = force()
                if load > 35.:
                    actual = measured()
                    try:
                        end = retract(arm, actual, 0.004)
                    except ERRORS:
                        end = actual
                    # Unwind the tracking error over a short ramp. At high
                    # force release the load within the next two frames.
                    ramp = 2 if load > 65. else 4
                    relief = np.vstack((move(part[-1], actual, ramp),
                                        move(actual, end, 7 - ramp)))
                    send("relieve", relief)
                    client.debug_candidate(phase, False, "unload", dict(force_n=load))
                    return end, True
            return end, False

        def compact(reserve, mat):
            nonlocal strokes
            while (strokes < 6 and process_time() < cpu_deadline - 3.0
                   and obs.remaining_budget.max_actions >= 44):
                xy = _positions(obs, handles)[:, :2]
                choice = outlier(xy, mat, live_clouds())
                available = obs.remaining_budget.max_steps - reserve
                if choice is None or available < 70:
                    break
                sync()
                _, other = scene()
                plan = sweep(model, spec, xy, live_clouds(), [_cloud(o) for o in other],
                             bounds, available - 5, client.debug_candidate, choice)
                if plan is None:
                    break
                transit, descend, push, high = plan
                needed = (len(descend) + 9) // 10 + (len(push) + 9) // 10 + 3
                if obs.remaining_budget.max_actions < needed + 36:
                    break
                send("stage", transit)
                last, stopped = guarded("plant", descend)
                k, u, excess, axis = choice

                def reached():
                    current = _positions(obs, handles)[:, :2]
                    return outlier(current, mat, live_clouds()) is None or (current[k] - xy[k]) @ u >= excess + 0.004

                if not stopped:
                    row, stopped = guarded("sweep", push, reached)
                    if row is not None:
                        last = row
                try:
                    up = retract(arm, last, 0.052)
                except ERRORS:
                    up = high
                send("withdraw", move(last, up, 18))
                strokes += 1
                after = _positions(obs, handles)[:, :2]
                progress = float((after[k] - xy[k]) @ u)
                client.debug_candidate("herd", True, "sweep", dict(
                    axis=float(axis), excess_mm=excess * 1000, progress_mm=1000 * progress,
                    remaining=float(obs.remaining_budget.max_steps - reserve)))
                if stopped or progress < 0.001:
                    break

        def can_retry(return_ticks=0):
            remaining = obs.remaining_budget
            return (remaining.max_steps > hold + 580 + return_ticks
                    and remaining.max_actions > 78 + (return_ticks + 9) // 10
                    and remaining.max_wall_s > 15. and process_time() < cpu_deadline - 12.)

        def hold_path(last, ticks, tighten):
            rest = np.tile(last, (ticks, 1))
            if tighten:
                n = min(ticks, round(0.55 * spec.control_hz))
                stroke = paths[2][-1] - paths[1][-1]
                stroke[: arm.arm_dof] = 0.0
                gain, limit = (0.075, 0.040) if force() < 2.0 else (0.015, 0.008)
                goal = np.clip(rest[0] + np.clip(gain * stroke, -limit, limit), *arm.limits.T)
                ramp = np.r_[smoothstep_quintic(n), np.ones(ticks - n)]
                rows = rest + ramp[:, None] * (goal - rest[0])
                if (
                    motion_scale(
                        rows, rest[0], spec.control_hz, np.minimum(arm.velocity_limits, 1.3), 7.0, 55.0
                    )
                    <= 1.0
                ):
                    rest = rows
            return rest

        def boost(last, obstacles):
            """Lift a slipping or tilted load a little farther if the full hold still fits."""
            dz = _extra_height(_positions(obs, handles)[:, 2] - initial[:, 2])
            budget = obs.remaining_budget
            if not dz or budget.max_actions < 3 or budget.max_steps <= hold or process_time() >= cpu_deadline - 1.:
                return None
            try:
                goal = retract(arm, last, dz)
                rows = segment(spec, arm, last, goal, duration=0.45)
                if len(rows) <= budget.max_steps - hold and clear(arm, rows, obstacles, spec.table_height_m):
                    return rows
            except ERRORS as exc:
                client.debug_candidate("boost", False, str(exc), {})
            return None

        history = []
        missed = set()
        while True:
            attempt = len(history)
            mat = None
            if len(handles) >= 4:
                mat = packing_frame(live_clouds(), spec.table_height_m, np.array(arm.base.xyz_m))
            compact(hold + 460, mat)
            sync()
            settled = _positions(obs, handles)
            targets, blockers = scene()
            model.deadline = min(cpu_deadline - 1., process_time() + 10.)
            arm, paths, obstacles, mode = plan_multi_grasp(
                spec, obs, targets, blockers, client.debug_candidate, model=model, retry=attempt,
                packing=mat, missed=missed, history=history
            )
            history.append(mode)
            model.deadline = cpu_deadline
            available = obs.remaining_budget.max_steps - hold - 15
            # Retain the full contact trajectory when there is room. Spend
            # less time moving through free space so a new fit remains possible.
            counts = np.array([120, 138, 156, 57, 137] if not attempt else [123, 96, 91, 40, 99])
            if attempt >= 2:
                counts = np.array([105, 110, 123, 50, 122])
            # A large change in wrist orientation near the table can sweep
            # the palm through the pile. Return via the raised start posture.
            travel = abs(paths[0][-1] - arm.current)
            swing = np.max(travel[:arm.arm_dof])
            if swing > 2.2:
                counts[0] = int(swing * spec.control_hz / 1.65)
                paths[0] = move(arm.current, paths[0][-1], counts[0])
            detour_needed = strokes and swing > 2.25
            if not detour_needed:
                try:
                    paths[0] = raise_transit(model, paths[0], spec.table_height_m, obstacles)
                except ERRORS:
                    detour_needed = True
            if detour_needed:
                via = np.r_[home[:arm.arm_dof], arm.current[arm.arm_dof:]]
                detour = np.vstack([move(arm.current, via, 135), move(via, paths[0][-1], 165)])
                if clear(arm, detour[::8], obstacles, spec.table_height_m):
                    paths[0] = detour
                counts[0] = len(paths[0])
            # A large wrist turn close to the table can leave the slower
            # joints far behind. Preserve the clearance spline and give
            # the arm enough time to follow it on the way to a new grip.
            if attempt and swing > 1.4:
                transit = paths[0]
                ticks = max(len(transit), round(spec.control_hz * swing))
                if ticks > len(transit):
                    t = np.linspace(0, len(transit) - 1, ticks)
                    paths[0] = np.column_stack([np.interp(t, np.arange(len(col)), col)
                                                for col in transit.T])
                counts[0] = ticks
            scale = min(1., available / counts.sum(),
                        (obs.remaining_budget.max_actions - 10) * 10 / (counts[1] + counts[2]))
            for i, count in enumerate((counts * scale).astype(int)):
                if len(paths[i]) > count:
                    indices = np.rint(np.linspace(0, len(paths[i]) - 1, count)).astype(int)
                    paths[i] = paths[i][indices]
            try:
                closure_arc(model, paths, spec.table_height_m, client.debug_candidate,
                            clearance=0.0002 if mode in ("regrip", "row", "rim", "spread", "pair_brace", "channels", "surround", "corner_stop") else 0.0025)
            except ERRORS as exc:
                client.debug_candidate("arc", False, str(exc), {})
            client.debug_candidate("timing", True, mode, {
                "remaining": float(obs.remaining_budget.max_steps - hold - sum(map(len, paths))),
                "cpu_left_s": cpu_deadline - process_time(),
            })
            if attempt and swing > 1.4:
                last, stopped = guarded("reach", paths[0])
                if stopped:
                    if can_retry():
                        continue
                    send("hold", np.tile(last, (hold, 1)))
                    break
            else:
                send("reach", paths[0])
            cut = round(0.61 * len(paths[2]))
            last, stopped = guarded("descend", paths[1])
            if stopped:
                # Rebase the whole lift. Do not snap back to a distant
                # IK branch after the force guard has stopped a collision.
                shift = last - paths[1][-1]
                if np.max(abs(shift[:arm.arm_dof])) > 0.22:
                    high = retract(arm, last, 0.070)
                    if can_retry():
                        send("clear", move(last, high, 36))
                        continue
                    # Preserve any contact acquired on the high side.
                    carry = move(last, retract(arm, last, 0.15), 110)
                    send("lift", carry)
                    send("hold", np.tile(carry[-1], (hold, 1)))
                    break
                paths[1][-1] = last
                paths[2] += shift
                paths[3] += (1. - smoothstep_quintic(len(paths[3])))[:, None] * shift
            last, stopped = guarded("corral", paths[2][:cut])
            if stopped:
                shift = last - paths[2][cut - 1]
                paths[2][cut:] += shift
                paths[3] += (1. - smoothstep_quintic(len(paths[3])))[:, None] * shift
            _, _, excess, _ = _load(client, obs, handles, initial, "corral")
            pressure = excess and yield_to_load(spec, arm, paths, cut, obstacles)
            if not excess and process_time() < cpu_deadline:
                try:
                    # The clouds and the mask must follow the same handle order.
                    refine(model, paths, cut, live_clouds(), spec.table_height_m,
                           preload=0.016, gain=0.5, missed=[h in missed for h in handles])
                except ERRORS as exc:
                    client.debug_candidate("refit", False, str(exc), {})
            last, stopped = guarded("close", paths[2][cut:])
            if stopped:
                shift = last - paths[2][-1]
                paths[2][-1] = last
                paths[3] += (1. - smoothstep_quintic(len(paths[3])))[:, None] * shift
            _, _, overload, _ = _load(client, obs, handles, initial, "close")
            if mode == "gather" and not overload:
                adjustment = balance_lanes(model, paths, measured(), retention=0.55)
                client.debug_candidate("balance", True, mode, {"adjustment_rad": adjustment})
            assist = len(handles) > 2 or mode in ("cage", "cradle", "offset", "row", "rim", "spread") or attempt >= 2
            if mode == "regrip" and not stopped:
                # Keep squeezing as the pads clear low, flat parts.
                assist = True
            if mode in ("rim", "spread") and stopped:
                # Keep the relaxed fingers after an interrupted squeeze.
                paths[3][:, arm.arm_dof:] = last[arm.arm_dof:]
                paths[4][:, arm.arm_dof:] = last[arm.arm_dof:]
                assist = False
            if assist and not overload and process_time() < cpu_deadline:
                follow_through(model, paths, measured(), spec.table_height_m, enclosure=mode == "cage")
            probe = paths[3]
            split = round(0.56 * len(probe))
            early = False
            if len(handles) > 2 and can_retry():
                send("sample", probe[:split])
                lost, left, loaded, slipping = _load(client, obs, handles, settled, "sample")
                # Preserve the complete probe for slow transfers. Cut it
                # short only on a clear separation during a recovery grasp.
                rise = _positions(obs, handles)[:, 2] - settled[:, 2]
                early = (attempt >= 3 and lost and left.any() and not left.all()
                         and np.ptp(rise) > 0.013 and rise.max() > 0.010)
                probe = probe[:split] if early else probe[split:]
            if not early:
                send("probe", probe)
                lost, left, loaded, slipping = _load(client, obs, handles, settled, "probe")
            missed = {h for h, stalled in zip(handles, left) if stalled}
            carry = paths[4]
            start = probe[-1]
            if not lost and can_retry():
                # A marginal grip can pass the probe and slip under acceleration.
                split = len(carry) // 3
                send("verify", carry[:split])
                start = carry[split - 1]
                carry = carry[split:]
                lost, left, loaded, slipping = _load(client, obs, handles, settled, "probe")
                missed = {h for h, stalled in zip(handles, left) if stalled}
            if not lost or not can_retry():
                if early:
                    carry = np.vstack((paths[3][split:], carry))
                # A stable independent pinch does not benefit from rotating the
                # gravity vector across the pad. Supinate a shared load or a slip.
                if (not lost and mode != "channels" and (len(handles) >= 4 or slipping)
                        and not loaded and process_time() < cpu_deadline):
                    try:
                        tilted = cradle(model, spec, start, carry, live_clouds(), obstacles)
                        client.debug_candidate("cradle", tilted is not carry, "ascent", {"ticks": float(len(carry))})
                        carry = tilted
                    except ERRORS as exc:
                        client.debug_candidate("cradle", False, str(exc), {})
                send("lift", carry)
                lost, left, loaded, slipping = _load(client, obs, handles, initial, "lift")
                # Let the arm settle before applying the full height test.
                # Spend only spare frames so a correction can precede a full hold.
                waited = 0
                if not lost and not loaded and obs.remaining_budget.max_actions >= 2:
                    waited = min(round(0.22 * spec.control_hz),
                                 max(0, obs.remaining_budget.max_steps - HOLD_FRAMES))
                    if waited:
                        send("settle", np.tile(carry[-1], (waited, 1)))
                        lost, left, loaded, slipping = _load(client, obs, handles, initial, "settle")
                    if lost and not (pressure or loaded):
                        extra = boost(carry[-1], obstacles)
                        if extra is not None:
                            send("boost", extra)
                            carry = np.vstack((carry, extra))
                            waited = 0
                            lost, left, loaded, slipping = _load(client, obs, handles, initial, "settle")
                # Observe the end of the hold when there is still time to
                # recover. If the fingers tightened, preserve their preload
                # until we have brought the wrist back down.
                ticks = max(HOLD_FRAMES, hold - waited)
                rest = hold_path(carry[-1], ticks, slipping and not (lost or loaded or pressure))
                if not lost and can_retry(len(carry) + ticks):
                    send("verify_hold", rest)
                    lost, left, _, _ = _load(client, obs, handles, initial, "settle")
                    if not lost or not left.any() or not can_retry(len(carry)):
                        break
                elif not lost or not left.any() or not can_retry(len(carry)):
                    send("hold", rest)
                    break
                # Retrace the checked ascent, including wrist rotation, before
                # the short landing stroke used for a failed probe.
                missed = {h for h, gone in zip(handles, left) if gone}
                descent = np.vstack((carry[-2::-1], start))
                descent[:, arm.arm_dof:] = rest[-1, arm.arm_dof:]
                start, interrupted = guarded("return", descent)
                if interrupted:
                    send("clear", move(start, retract(arm, start, 0.07), 36))
                    continue
            # Land a partial load gently. Leave clearance for pieces that
            # moved underneath the gripper before reopening the bank.
            closed = paths[2][-1]
            opened = paths[1][-1]
            try:
                above = retract(arm, opened, 0.070)
            except ERRORS:
                above = paths[0][-1]
            low = 0.40 * start + 0.60 * closed
            release = 0.80 * opened + 0.20 * above
            low, stopped = guarded("land", move(start, low, 26))
            if stopped:
                release[:arm.arm_dof] = low[:arm.arm_dof]
            if mode in ("rim", "spread") and obs.remaining_budget.max_actions >= 15:
                # Extending a curled finger can press its tip into the table.
                # Monitor the opening stroke before withdrawing.
                last, stopped = guarded("open", move(low, release, 35))
                if stopped:
                    above = retract(arm, last, 0.07)
                send("reset", move(last, above, 28))
            else:
                send("reset", np.vstack([move(low, release, 35), move(release, above, 28)]))
    except ERRORS as exc:
        client.debug_candidate("episode", False, str(exc), {
            "remaining": float(obs.remaining_budget.max_steps), "cpu_left_s": cpu_deadline - process_time(),
        })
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

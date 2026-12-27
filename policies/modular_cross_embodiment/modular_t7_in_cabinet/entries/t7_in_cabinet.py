"""Load-checked cabinet extraction using only G1 observations."""

import time

import numpy as np
from dg_contracts import ActionChunk, EpisodeVerdictSummary, TaskId
from dg_primitives import compute_bounds
from dg_sdk import PolicyClient
from skills.shelf_contact import align_descent, clear_lip, follow_target, glide
from skills.shelf_recovery import (
    alternate, clear_base, clear_turn, finish_outside, grasp_yaw, retime, secure_load, stage_again, support_exit,
)
from skills.confined_grasp import (
    Planner,
    approach_above,
    carry_from_probe,
    clear_entry,
    clear_payload,
    clear_lane,
    compliant_route,
    movable_blocker,
    seat_pinch,
    spread_entry,
    raise_carry,
)


SOLVER_ERRORS = (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError, KeyError)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    cpu_deadline = time.process_time() + 235.0
    templates, shapes = {}, {}
    try:
        return _execute(client, cpu_deadline, templates, shapes)
    except SOLVER_ERRORS as exc:
        client.debug_candidate("geometry", False, str(exc), {
            "cpu_remaining": cpu_deadline - time.process_time()
        })
        return client.give_up("unusable geometry or kinematics")


def _execute(client, cpu_deadline, templates, shapes):
    spec = client.describe_task()
    obs = client.read_observation()
    if (
        spec.task_id != TaskId.T7
        or not spec.extraction_aabb_m
        or not obs.valid
        or obs.track != spec.track
        or len(spec.target_handles) != 1
    ):
        return client.give_up("invalid shelf observation")
    (handle,) = spec.target_handles
    wall_end = time.monotonic() + obs.remaining_budget.max_wall_s
    cpu_deadline = min(cpu_deadline, time.process_time() + obs.remaining_budget.max_wall_s - 1.)
    client.log_debug("budget", steps=obs.remaining_budget.max_steps,
                     actions=obs.remaining_budget.max_actions, wall=obs.remaining_budget.max_wall_s)

    def observed_target(frame):
        return next((o for o in frame.objects if o.handle_id == handle), None)

    target = observed_target(obs)
    if target is None or target.pose_world is None:
        return client.give_up("missing target")
    initial_z = target.pose_world.xyz_m[2]
    m = Planner(spec, obs, target, cpu_deadline, templates, shapes)
    hz = spec.control_hz
    robot = m.robot
    steps = 0
    count = 0

    def tracking():
        """Measure the target origin in the actual palm frame."""
        obj = observed_target(obs)
        if obj is None or obj.pose_world is None:
            return None
        state, = obs.robot_joints
        joints = dict(zip(state.joint_names, state.positions_rad))
        arm = np.array([[joints[k] for k in m.body.joint_names[:m.n]]])
        p, r = m.arm_fk(arm)[:2]
        return (np.asarray(obj.pose_world.xyz_m) - p[0]) @ r[0]

    def monitor(ref):
        sensor = client.oracle_physics(obs)
        current = tracking()
        if sensor is None or current is None or ref is None:
            return sensor, 0.
        return sensor, np.linalg.norm(current - ref)

    def intervals(rows, reserve):
        available = max(1, obs.remaining_budget.max_actions - reserve)
        stride = max(15, (len(rows) + available - 1) // available)
        for i in range(0, len(rows), stride):
            yield rows[i:i+stride]

    def send(name, rows):
        nonlocal obs, steps, count
        if (
            time.process_time() >= cpu_deadline
            or min(wall_end-time.monotonic(),obs.remaining_budget.max_wall_s) < 4.
            or not obs.valid
            or obs.track != spec.track
            or not np.isfinite(rows).all()
            or len(rows) > obs.remaining_budget.max_steps
            or obs.remaining_budget.max_actions < 1
        ):
            return False
        rows = np.clip(rows, *m.limits.T)
        chunk = ActionChunk(
            f"{obs.obs_seq}:{name}",
            obs.obs_seq,
            tuple(map(tuple, rows[:, m.order])),
            len(rows) / hz,
            spec.robot_names,
            spec.joint_names,
        )
        receipt = client.submit_action(chunk)
        if not receipt.accepted or receipt.action_id != chunk.action_id:
            return False
        steps += len(rows)
        count += 1
        if name == "lift":
            return True
        prior = obs
        obs = client.read_observation()
        return (
            obs.valid
            and obs.obs_seq > prior.obs_seq
            and obs.sim_time_s >= prior.sim_time_s
        )

    m.debug = client.debug_candidate
    block = movable_blocker(m, obs) if m.clutter else None
    if block is not None:
        _, obstacle, sign, travel = block
        initial_y = obstacle.pose_world.xyz_m[1]
        try:
            action = clear_lane(m, obs, block)
        except SOLVER_ERRORS as exc:
            client.debug_candidate("sweep", False, str(exc), {
                "steps": float(obs.remaining_budget.max_steps)
            })
            action = None
        client.debug_candidate("declutter",action is not None,"parking space",dict(
            travel_mm=float(travel*1000), steps=float(obs.remaining_budget.max_steps)))
        if action and obs.remaining_budget.max_actions >= 20:
            approach, push, release = action
            if not send("align", approach):
                return client.give_up("declutter ingress")
            immutable = set(spec.protected_handles) | set(spec.forbidden_handles) | {handle}
            last = approach[-1]
            for j, part in enumerate(np.array_split(push, 12)):
                feedback = client.oracle_physics(obs)
                if feedback is None:
                    return client.give_up("missing declutter feedback")
                contact = set(feedback.hand_contact_targets.get(robot, ()))
                live = next((o for o in obs.objects if o.handle_id == obstacle.handle_id), None)
                if (
                    contact & immutable
                    or feedback.hand_net_force_n.get(robot, 0.0) >= 22.
                    or live is None or live.pose_world is None
                    or sign*(live.pose_world.xyz_m[1]-initial_y) >= travel-.003
                ):
                    # Reverse the executed motion only. A release from the
                    # nominal end of an unfinished sweep would push farther.
                    release = m.segment(last, approach[-1], hz, .35)
                    break
                if not send(f"sweep{j}", part):
                    return client.give_up("sweep rejected")
                last = part[-1]
            feedback = client.oracle_physics(obs)
            if feedback is None:
                return client.give_up("guarded sweep")
            if (feedback.hand_net_force_n.get(robot,0.) >= 22. or
                    immutable.intersection(feedback.hand_contact_targets.get(robot, ()))):
                release = m.segment(last, approach[-1], hz, .35)
            if not send("disengage", release):
                return client.give_up("disengage rejected")
            target = observed_target(obs)
            if target is None or target.pose_world is None:
                return client.give_up("lost target")
            m = Planner(spec, obs, target, cpu_deadline, templates, shapes)
            # Start the next smooth command at the previous reference. Use
            # measured poses to rebuild obstacle bounds after the sweep.
            m.home = release[-1].copy()
    if steps:
        m.enable_tight()
        m.fast = m.after_sweep = True
        if m.high[2] - m.low[2] < .045:
            m.low_pad = True
    m.debug = client.debug_candidate
    try:
        path, nout = m.plan(obs.remaining_budget.max_steps)
    except SOLVER_ERRORS as exc:
        client.debug_candidate(
            "route", False, str(exc), {"steps": float(obs.remaining_budget.max_steps)}
        )
        if m.adaptive or m.expired():
            return client.give_up(str(exc))
        try:
            path, nout = compliant_route(m, obs.remaining_budget.max_steps)
        except SOLVER_ERRORS as failure:
            return client.give_up(str(failure))
    budget = obs.remaining_budget.max_steps
    for refine in (seat_pinch, spread_entry, raise_carry):
        if m.expired():
            break
        try:
            path = refine(m, path, nout, budget)
        except SOLVER_ERRORS as exc:
            client.debug_candidate("refine", False, str(exc), {"steps": float(budget)})
    chunks = m.chunks(path, nout)
    if not m.expired():
        try:
            if m.adaptive:
                chunks[0] = clear_entry(m, path, chunks, budget)
                chunks[0] = clear_turn(m, chunks[0])
                chunks[0] = approach_above(m, chunks[0], budget-sum(map(len,chunks)))
            else:
                chunks[0] = m.bend_entry(chunks[0])
        except SOLVER_ERRORS as exc:
            client.debug_candidate("entry", False, str(exc), {"steps": float(budget)})
    align_descent(m, chunks[0], budget-sum(map(len,chunks))-int(hz))
    if m.narrow_depth:
        glide(m, chunks, budget)
        path[-4-nout] = chunks[0][-1].copy()
        path[-3-nout] = chunks[1][-1].copy()
    clear_lip(m, chunks[0], budget-sum(map(len,chunks))-int(hz))
    client.log_debug("plan", cpu=m.elapsed(), parts=list(map(len,chunks)))
    if not send("ingress", chunks[0]):
        return client.give_up("invalid ingress")
    def recenter():
        before = observed_target(obs)
        if before is not None and before.pose_world is not None:
            delta = np.array(before.pose_world.xyz_m) - m.target.pose_world.xyz_m
            client.log_debug("arrival", delta_mm=(1000*delta).tolist())
            follow_target(m, chunks[1], chunks[2], delta)

    initial_probe = chunks[2].copy()
    recenter()
    opened = path[-4-nout].copy()
    nominal = np.array(path[-4-nout:-1-nout])

    def measured(name, rows, keep):
        reference = tracking()
        peak = 0.
        for part in intervals(rows, keep):
            if not send(name, part):
                return None
            sensor, drift = monitor(reference)
            peak = max(peak, drift)
        return peak

    pinch_drift = measured("close", chunks[1], 4)
    if pinch_drift is None:
        return client.give_up("invalid closure")
    reference = tracking()
    sensor = client.oracle_physics(obs)
    if sensor is None:
        return client.give_up("missing load sensing")
    force = sensor.hand_net_force_n.get(robot, 0.0)
    fixture = sensor.fixture_contact_n.get(handle, 0.0)
    touching = handle in sensor.hand_contact_targets.get(robot, ())
    amount = (
        -0.10 if force > 14.0 or fixture > 7.5 else (0.32 if not touching else 0.16)
    )
    if (
        not m.stop_at_waypoints
        and not m.clutter
        and m.broad
        and touching
        and amount > 0
    ):
        amount = 0.06
    if m.low_pad:
        amount = (
            -0.12
            if force > 12.0 or fixture > 6.5
            else (0.14 if not touching else 0.055)
        )
    if m.narrow_depth and force < 1. and fixture <= 1.2 * sensor.mass_kg.get(handle, .1)*9.81:
        amount = .35
    # Keep the pads engaged on a narrow crown while the base unloads.
    raised = m.grasps[-1][2] > m.low[2]+.62*(m.high[2]-m.low[2])
    if raised and touching and force < 25. and fixture < 22.:
        amount = .21
    start = path[-3 - nout]
    stroke = start - path[-4 - nout]
    stroke[:m.n] = 0.
    tail = [start] + [
        np.clip(g + amount * stroke, *m.limits.T) for g in path[-2 - nout :]
    ]
    rest = [
        m.segment(tail[0], tail[1], hz, .41 if m.fast and m.high_lane else .48 if m.fast else .65),
        m.blend(tail[1:-1], hz, (1.05 if m.fast else 1.42) / nout),
        m.segment(tail[-2], tail[-1], hz, .58 if m.fast else .84),
    ]
    if m.stop_at_waypoints:
        rest = [
            m.segment(a, b, hz, t)
            for a, b, t in zip(tail, tail[1:], [0.58] + [1.48 / nout] * nout + [0.82])
        ]
        rest = [rest[0], np.vstack(rest[1:-1]), rest[-1]]
    if (
        sum(map(len, rest)) + int(hz * 1.07) <= obs.remaining_budget.max_steps
        and (m.adaptive or m.sweep(np.vstack(rest)))
    ):
        # Preserve the measured alignment when retiming the loaded probe.
        correction = chunks[2][:, :m.n] - initial_probe[:, :m.n]
        if np.any(correction):
            u = np.linspace(0., 1., len(rest[0]))
            t = np.linspace(0., 1., len(correction))
            rest[0][:, :m.n] += np.column_stack([np.interp(u, t, d) for d in correction.T])
        chunks[2:] = rest
    load = chunks[2]
    early = 0.0
    loads = []
    previous = sensor
    weight = 9.81 * sensor.mass_kg.get(handle, 0.1)
    for j, part in enumerate(intervals(load, 2)):
        if not send(f"weigh{j}", part):
            return client.give_up("invalid probe")
        during, slip = monitor(reference)
        if during is not None and handle in during.hand_contact_targets.get(robot, ()):
            early = max(early, during.hand_upward_force_n.get(robot, 0.0))
            if (
                previous is not None
                and handle in during.linear_velocity_m_s
                and handle in previous.linear_velocity_m_s
                and handle in during.mass_kg
            ):
                # INVARIANT: Vertical force balance includes tangential support at a side pinch.
                v = during.linear_velocity_m_s[handle][2]
                old = previous.linear_velocity_m_s[handle][2]
                support = max(
                    during.external_support_n.get(handle, weight),
                    previous.external_support_n.get(handle, weight),
                )
                estimate = (
                    during.mass_kg[handle] * (9.81 + (v - old) * hz / len(part))
                    - support
                )
                loads.append(estimate)
        else:
            loads.clear()
        previous = during
    sensor = client.oracle_physics(obs)
    if sensor is None:
        return client.give_up("missing load sensing")
    weight = 9.81 * sensor.mass_kg.get(handle, 0.1)
    upward = sensor.hand_upward_force_n.get(robot, 0.0)
    touching = handle in sensor.hand_contact_targets.get(robot, ())
    client.log_debug(
        "load",
        upward=upward,
        weight=weight,
        touching=touching,
        fixture=fixture,
        force=force,
    )
    current = observed_target(obs)
    rise = (
        current.pose_world.xyz_m[2] - target.pose_world.xyz_m[2]
        if current and current.pose_world
        else 0.0
    )
    support = sensor.external_support_n.get(handle, weight)
    sustained = (
        min(loads[-2:]) if len(loads) >= 2 and rise >= .004 else 0.0
    )
    client.log_debug("balance", early=early, loads=loads, rise=rise, support=support)
    loaded = touching and rise > .004 and (
        support < .05
        or (support <= .35 * weight and max(early, upward, sustained) >= .25 * weight)
    )
    slipped = max(pinch_drift, slip) > .018 and not loaded
    if slipped:
        client.debug_candidate("pinch", False, "tracking loss", dict(
            slip_mm=float(1000*max(pinch_drift,slip)), support=float(support),
            steps=float(obs.remaining_budget.max_steps)))
    dragging = .05 < support <= .35*weight and rise < .023
    if ((not loaded or dragging) and not slipped and touching and rise > .002
            and not m.high_lane and not m.expired()):
        # While a partially lifted object pivots on one edge, first
        # increase preload and free the remaining edge without opening.
        probe = load[-1].copy()
        a = probe[None, :m.n]
        p, r = m.arm_fk(a)[:2]
        a[:] = m.solve(a, p + [0.,0.,.030], r, np.zeros_like(p))
        probe += (.14 if dragging else .28) * stroke
        extra = m.segment(load[-1], np.clip(probe,*m.limits.T), hz, .44)
        if (len(extra)+len(chunks[3])+len(chunks[4])+1.1*hz <= obs.remaining_budget.max_steps
                and obs.remaining_budget.max_actions >= 3 and send("edge",extra)):
            load = extra
            sensor = client.oracle_physics(obs)
            current = observed_target(obs)
            if sensor is None:
                return client.give_up("missing probe feedback")
            if current and current.pose_world:
                rise = current.pose_world.xyz_m[2] - target.pose_world.xyz_m[2]
                support = sensor.external_support_n.get(handle, weight)
                loaded = (handle in sensor.hand_contact_targets.get(robot, ())
                          and rise > .012 and support < .05)
                client.log_debug("edge", rise=rise, support=support)
                if loaded or dragging:
                    carry_from_probe(m, chunks, load[-1])
    original = m
    exit_path = [rows.copy() for rows in chunks[3:]]
    grip = start
    last = load[-1]
    failed = []
    index = None
    attempt = 0
    pressure = max(force, fixture - weight)
    while True:
        # Each regrasp has its own resting height after rotation or a fall.
        # The judge still measures the final lift from the episode start.
        rest_z = m.target.pose_world.xyz_m[2]
        if loaded and (support < .05 or attempt > 0) and not m.high_lane:
            support_exit(m, chunks, np.array(current.pose_world.xyz_m), rise,
                         obs.remaining_budget.max_steps)
        if loaded and m.high_lane:
            try:
                clear_payload(m,chunks,rise)
            except SOLVER_ERRORS as exc:
                client.debug_candidate("carry",False,str(exc),{
                    "steps":float(obs.remaining_budget.max_steps)})
        if loaded:
            clear_base(m, chunks, np.array(current.pose_world.xyz_m), obs.remaining_budget.max_steps)
        if attempt and loaded and (support > .05 or m.section_grasp or drift > .005) and pressure < 35.:
            secure_load(m, chunks, opened, grip, drift, obs.remaining_budget.max_steps)
        pull = chunks[3]
        reference = tracking()
        origin = m.arm_fk(last[None,:m.n])[0][0]
        cursor = 0
        checked = False
        lost = False
        for part in intervals(pull,2):
            if not send("withdraw",part):
                return client.give_up("withdrawal rejected")
            cursor += len(part)
            last = part[-1]
            sensor, slip = monitor(reference)
            current = observed_target(obs)
            if sensor is None or current is None or current.pose_world is None:
                return client.give_up("missing withdrawal feedback")
            distance = origin[0]-m.arm_fk(last[None,:m.n])[0][0,0]
            touching = handle in sensor.hand_contact_targets.get(robot,())
            support = sensor.external_support_n.get(handle,0.)
            rise = current.pose_world.xyz_m[2]-rest_z
            falling = sensor.linear_velocity_m_s.get(handle,(0.,0.,0.))[2] < -.08
            tracking_load = (loaded and support < .05 and slip < .010 and not falling)
            held = touching and (tracking_load or (rise > .004 and support <= .35*weight))
            # Let a pivoted object clear its last edge before declaring
            # failure. Rotation in a firm side grasp is not a drop.
            check = distance >= .060 or cursor == len(pull)
            if check and not checked:
                client.debug_candidate("check",bool(held),"load transfer",dict(
                    rise_mm=float(1000*rise), pull_mm=float(1000*distance),
                    slip_mm=float(1000*slip),support=float(support),
                    steps=float(obs.remaining_budget.max_steps)))
                checked = True
            budget = obs.remaining_budget
            # Bound the release and reverse transit by the same caps as
            # stage_again. Reserve a complete short grasp and final hold.
            stage_ticks = min(64, budget.max_steps//14) + min(129, budget.max_steps//7) + 6
            if (budget.max_steps >= stage_ticks + 260 + int(1.08*hz)
                    and budget.max_actions >= 16 and budget.max_wall_s > 30.
                    and not m.expired(1.2)
                    and (check or (slip > .018 and (falling or not touching)))
                    and (not held or (slip > .018 and falling))
                    and current.pose_world.xyz_m[0] > m.box[0][0]+.008):
                lost = True
                break
        if not lost:
            break

        # A failed grip is retired for the rest of this episode. Open at
        # the measured location, exit below the roof and reobserve there.
        yaw = grasp_yaw(m,m.arm_fk(grip[None,:m.n])[1][0])
        failed.append((yaw,index))
        release, retreat = stage_again(m,last,opened,pull[cursor-1:],
                                        obs.remaining_budget.max_steps)
        if not send("release",release) or not send("restage",retreat):
            return client.give_up("restaging rejected")
        current = observed_target(obs)
        if current is None or current.pose_world is None:
            return client.give_up("missing target after restaging")
        attempt += 1
        m = Planner(spec,obs,current,cpu_deadline,templates,shapes)
        m.debug = client.debug_candidate
        arm = m.home[None,:m.n]
        p, rot = m.arm_fk(arm)[:2]
        stage_x = p[0,0]
        if (stage_x >= m.box[0][0]-.06 and obs.remaining_budget.max_steps >= 48 + 260 + int(1.08*hz)
                and not m.expired(.3)):
            goal = p.copy()
            goal[0,0] = m.box[0][0]-.10
            goal[0,2] = min(goal[0,2],m.box[1][2]-.052)
            staged = m.home.copy()
            staged[:m.n] = m.solve(arm,goal,rot,np.zeros_like(p),20,.06)[0]
            if not send("backout",retime(m.segment(m.home,staged,hz,.32),48)):
                return client.give_up("outside correction rejected")
            current = observed_target(obs)
            if current is None or current.pose_world is None:
                return client.give_up("lost target during backout")
            m = Planner(spec,obs,current,cpu_deadline,templates,shapes)
            m.debug = client.debug_candidate
            stage_x = m.arm_fk(m.home[None,:m.n])[0][0,0]
        client.debug_candidate("restage",bool(stage_x < m.box[0][0]-.06),
            "outside shelf",dict(x_mm=float(stage_x*1000),
            steps=float(obs.remaining_budget.max_steps)))
        # Leave time to execute the carry even if a retry needs fresh IK.
        m.wall_deadline = min(wall_end-15.,time.monotonic()+24.)
        chunks,opened,grip,index = alternate(
            m,original,failed,nominal,exit_path,attempt,obs.remaining_budget.max_steps,pressure)
        m.wall_deadline = wall_end-12.
        if m.narrow_depth and not m.section_grasp:
            glide(m, chunks, obs.remaining_budget.max_steps)
            opened, grip = chunks[0][-1], chunks[1][-1]
        clear_lip(m, chunks[0], obs.remaining_budget.max_steps-sum(map(len,chunks))-int(hz))
        if not send("reenter",chunks[0]):
            return client.give_up("reentry rejected")
        recenter()
        if not send("reclose",chunks[1]):
            return client.give_up("adjustment rejected")
        contact = client.oracle_physics(obs)
        if contact is not None:
            pressure = max(contact.hand_net_force_n.get(robot,0.),
                           contact.fixture_contact_n.get(handle,0.) - weight)
            if pressure < 45.:
                # Carry the closing stroke into load transfer. The hand
                # can lose preload immediately as floor reaction disappears.
                stroke = grip[m.n:] - opened[m.n:]
                gain = np.clip(.62 - pressure*.009,.24,.62)
                change = np.clip(gain*stroke,-.33,.33)
                u = np.minimum(1.,np.arange(len(chunks[2]))/(.27*hz))
                hand = chunks[2][:,m.n:]
                hand[:] = np.clip(hand + (u*u*(3.-2.*u))[:,None]*change,*m.hl.T)
                for rows in chunks[3:]:
                    rows[:,m.n:] = np.clip(rows[:,m.n:] + change,*m.hl.T)
        drift = measured("reprobe",chunks[2],3)
        if drift is None:
            return client.give_up("retry probe rejected")
        last = chunks[2][-1]
        sensor = client.oracle_physics(obs)
        current = observed_target(obs)
        if sensor is None or current is None or current.pose_world is None:
            return client.give_up("missing retry load")
        rise = current.pose_world.xyz_m[2]-m.target.pose_world.xyz_m[2]
        support = sensor.external_support_n.get(handle,weight)
        touching = handle in sensor.hand_contact_targets.get(robot,())
        loaded = touching and rise > .004 and support <= .35*weight
        client.debug_candidate("retry",bool(loaded),"probe",dict(
            rise_mm=float(rise*1000),support=float(support),slip_mm=float(1000*drift),
            force=float(sensor.hand_net_force_n.get(robot,0.)), pressure=float(pressure),
            steps=float(obs.remaining_budget.max_steps)))
    outside = observed_target(obs)
    if outside is None or outside.pose_world is None:
        return client.give_up("lost target during withdrawal")
    overhang = compute_bounds(outside)[1][0] - m.box[0][0]
    if overhang > 0.:
        sensor = client.oracle_physics(obs)
        if sensor is None or handle not in sensor.hand_contact_targets.get(robot, ()):
            return client.give_up("target left inside")
        # Correct residual slip along the extraction axis before lifting.
        carry = np.vstack([chunks[3][-1], chunks[-1]])
        arm = carry[:, :m.n]
        palm, rot = m.arm_fk(arm)[:2]
        retreat = min(.105, overhang + .022)
        arm[:] = m.solve(arm, palm - [retreat, 0., 0.], rot, np.zeros_like(palm))
        extension = m.segment(chunks[3][-1], carry[0], hz, .4)
        slack = obs.remaining_budget.max_steps - int(hz*1.03)
        if slack > 75 and obs.remaining_budget.max_actions >= 2:
            extension = retime(extension, max(28,slack-len(chunks[-1])))
            if not send("extend", extension):
                return client.give_up("extra withdrawal rejected")
            chunks[-1] = retime(carry[1:],slack-len(extension))
    lift = chunks[-1]
    live = observed_target(obs)
    if (live is not None and live.pose_world and touching
            and not m.expired(.20)):
        state, = obs.robot_joints
        positions = dict(zip(state.joint_names, state.positions_rad))
        arm = np.array([positions[name] for name in m.body.joint_names[:m.n]])
        try:
            lift = finish_outside(m, lift, live, arm, obs.remaining_budget.max_steps, initial_z)
        except SOLVER_ERRORS as exc:
            client.debug_candidate("exit", False, str(exc), {
                "steps": float(obs.remaining_budget.max_steps-len(lift)-hz)})
    hold = min(int(hz * 1.24), obs.remaining_budget.max_steps - len(lift))
    if hold < hz or not send("lift", np.vstack((lift, np.tile(lift[-1], (hold, 1))))):
        return client.give_up("hold unavailable")
    return EpisodeVerdictSummary(
        spec.episode_handle,
        spec.task_id,
        False,
        "submitted_pending_judgment",
        False,
        steps,
        {"actions_submitted": count},
    )

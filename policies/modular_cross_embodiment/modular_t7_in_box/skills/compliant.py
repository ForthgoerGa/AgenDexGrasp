"""Observe reaction loads and target motion between small trajectory segments."""

import time

import numpy as np
from dg_contracts import ActionChunk
from dg_primitives import forward_kinematics, smoothstep_quintic
from .confined_grasp import _solve, _sweep, _vertices, plan, SOLVER_ERRORS
from ._motion import path
from .retry import reposition, withdrawal
from .align import aligned_retry, capture


class Guard:
    def __init__(self, client, spec, obs, m, handle):
        self.client, self.spec, self.obs = client, spec, obs
        self.m = m
        self.handle = handle
        self.q = m.home.copy()
        self.actions = self.steps = 0
        self.rim_blocked = False
        self.hold = int(np.ceil(1.12 * spec.control_hz))
        self.excluded = {f.handle_id for f in spec.fixtures} | {handle}

    def scene(self):
        if not self.obs.valid or self.obs.track != self.spec.track:
            raise ValueError("invalid observation")
        visible = [o for o in self.obs.objects if o.pose_world is not None]
        target = next((o for o in visible if o.handle_id == self.handle), None)
        if target is None:
            raise ValueError("target unavailable")
        return target, [o for o in visible if o.handle_id not in self.excluded]

    def send(self, phase, rows):
        obs = self.obs
        if len(rows) > obs.remaining_budget.max_steps or obs.remaining_budget.max_actions < 1:
            raise ValueError("motion budget")
        if not len(rows) or not np.isfinite(rows).all():
            raise ValueError("invalid path")
        rows = np.clip(rows, *self.m.limits.T)
        chunk = ActionChunk(
            f"{obs.obs_seq}:{phase}", obs.obs_seq, tuple(map(tuple, rows[:, self.m.out])),
            len(rows) / self.m.hz, self.spec.robot_names, self.spec.joint_names,
        )
        receipt = self.client.submit_action(chunk)
        if not receipt.accepted or receipt.action_id != chunk.action_id:
            raise ValueError(receipt.reason or "receipt")
        self.q = rows[-1].copy()
        self.steps += len(rows)
        self.actions += 1
        if phase != "hold":
            self.obs = self.client.read_observation()
            if self.obs.obs_seq <= obs.obs_seq or not self.obs.valid or self.obs.track != self.spec.track:
                raise ValueError("invalid observation")

    def read(self, phase):
        s = self.client.oracle_physics(self.obs)
        h, robot = self.handle, self.m.robot
        self.dz = self.scene()[0].pose_world.xyz_m[2] - self.base_z
        self.best_lift = max(self.best_lift, self.dz)
        self.contact = s is None or h in s.hand_contact_targets.get(robot, ())
        self.weight = 9.81 * max(0.001, s.mass_kg.get(h, 0.25)) if s else 2.45
        self.force = s.hand_net_force_n.get(robot, 0.) if s else 0.
        self.wall = s.fixture_contact_n.get(h, 0.) if s else 0.
        self.support = s.external_support_n.get(h, 0.) if s else 0.
        self.upward = s.hand_upward_force_n.get(robot, 0.) if s else 0.
        self.vz = s.linear_velocity_m_s.get(h, (0., 0., 0.))[2] if s else 0.
        self.carrying = self.contact and self.support < 0.35 * self.weight and (
            self.dz > 0.004 or self.vz > 0.005 or self.force > 0.25 * self.weight
            or self.upward > 0.35 * self.weight or s is None
        )
        if phase != "insert" or max(self.force, self.wall) >= 55:
            self.client.debug_candidate(phase, bool(self.contact), "load", dict(
                dz_mm=float(self.dz*1000), vz=float(self.vz), force_n=float(self.force),
                wall_n=float(self.wall), support_n=float(self.support),
                upward_n=float(self.upward), remaining_steps=int(self.obs.remaining_budget.max_steps)
            ))

    def unload_rim(self):
        # Release PD windup by cancelling the blocked command immediately.
        m = self.m
        measured = m.measured(self.obs.robot_joints[0])
        p, r = forward_kinematics(m.chain, measured[:m.split])
        goal = measured.copy()
        try:
            goal[:m.split] = _solve(m, measured[:m.split], p + [0., 0., 0.004], r)
        except SOLVER_ERRORS:
            # Even at a joint limit a measured-pose hold releases the load.
            pass
        lag = forward_kinematics(m.chain, self.q[:m.split])[0] - p
        self.client.debug_candidate("unload", True, "rim", dict(
            lag_mm=float(1000 * np.linalg.norm(lag)),
            force_n=float(self.force), remaining_steps=int(self.obs.remaining_budget.max_steps)
        ))
        self.rim_blocked = True
        self.send("unload", measured + smoothstep_quintic(5)[:, None] * (goal - measured))

    def shift(self, phase, delta):
        m = self.m
        q = self.q.copy()
        p, r = forward_kinematics(m.chain, q[:m.split])
        try:
            q[:m.split] = _solve(m, q[:m.split], p + delta, r)
        except SOLVER_ERRORS:
            return
        # Release a downward jam immediately. For lateral impacts use the
        # regular smooth arm path to avoid dragging the object off axis.
        if phase == "unload" and self.upward < -35.0:
            self.send(phase, self.q + smoothstep_quintic(5)[:, None] * (q - self.q))
        else:
            curve = path(m, [self.q, q], max(0.12, 3.5 * np.sqrt(np.linalg.norm(delta))))
            if len(curve) + self.hold <= self.obs.remaining_budget.max_steps:
                self.send(phase, curve)

    def reseat(self, route, attempt):
        m = self.m
        budget = self.obs.remaining_budget
        m.remaining = budget.max_steps
        m.cpu_deadline = min(m.cpu_deadline, time.process_time() + 0.80 * budget.max_wall_s)
        m.check_cpu()
        target, _ = self.scene()
        updated = None
        # If the pads slipped over a low object with little lateral motion,
        # refit the opposing pads. A long slide invalidates the measured offsets.
        moved = np.linalg.norm(np.asarray(target.pose_world.xyz_m[:2]) - self.base_xy)
        clear = m.wall_distance > 0.024
        stable = moved < 0.009 and self.best_lift < 0.004
        # If an object rose then slipped, a second blind depth correction
        # repeats the same off-axis pinch. Fit the pads to its new pose.
        refit = stable or (attempt and self.best_lift > 0.004 and moved < 0.035)
        if (m.thin and clear and refit
                and self.observed is not None and self.dz < 0.003 and not self.rim_blocked):
            try:
                updated = aligned_retry(m, target, route, self.q, self.observed, attempt)
            except SOLVER_ERRORS:
                m.check_cpu()
        if updated is None:
            updated = reposition(m, target, route, self.q, attempt)
        margin = budget.max_steps - self.hold - sum(map(len, updated[:-1]))
        self.client.debug_candidate("reseat", bool(margin >= 0), "live pose", dict(
            remaining_steps=int(budget.max_steps), spare_steps=int(margin),
            clearance_mm=float(1000 * _sweep(m, updated[1], True)),
        ))
        if margin < 0 or budget.max_actions < 20 + int(np.ceil(len(updated[1]) / 6)):
            raise ValueError("retry budget")
        return updated

    def new_grasp(self, original):
        m = self.m
        m.remaining = self.obs.remaining_budget.max_steps
        m.check_cpu()
        prior = forward_kinematics(m.chain, original[2][-1, :m.split])[1]
        q = m.measured(self.obs.robot_joints[0])
        retreat = withdrawal(m, q, original[1][-1, m.split:])
        if len(retreat) + self.hold >= m.remaining:
            raise ValueError("withdrawal budget")
        self.send("withdraw", retreat)
        m.restart(self.obs.robot_joints[0], prior)
        # Give each replan a fresh but bounded share of the remaining time.
        wall = min(m.wall_deadline - time.monotonic(), self.obs.remaining_budget.max_wall_s)
        m.cpu_deadline = time.process_time() + min(14., 0.35 * wall)
        target, clutter = self.scene()
        route = plan(m, self.spec, target, clutter, self.obs.remaining_budget.max_steps)
        rotation = forward_kinematics(m.chain, route[2][-1, :m.split])[1]
        self.client.debug_candidate("new_grasp", True, "reoriented", dict(
            rotation_rad=float(np.arccos(np.clip((np.trace(prior.T @ rotation)-1)/2, -1., 1.))),
            remaining_steps=int(self.obs.remaining_budget.max_steps),
            cpu_left_s=float(m.cpu_deadline - time.process_time()),
        ))
        return route

    def run(self, route):
        self.send("overhead", route[0])
        original = route
        local = 0
        self.m.recovering = False
        while True:
            if self.execute(route[1:]):
                return
            self.m.recovering = True
            budget = self.obs.remaining_budget
            # CPU timing excludes simulation and observation latency.
            wall_left = min(budget.max_wall_s, self.m.wall_deadline - time.monotonic())
            if wall_left < 15 or budget.max_actions < 30:
                return
            can_turn = (budget.max_steps >= self.hold + int(6.5 * self.m.hz)
                        and budget.max_actions >= 65 and wall_left > 32
                        and time.process_time() + 1.5 < self.m.cpu_deadline)
            # A partial grasp is often rescued by seating the pads deeper.
            # A rim obstruction requires a new orientation immediately.
            turn = can_turn and (self.rim_blocked or not self.touched or local >= 2)
            if not turn and self.rim_blocked and not self.touched:
                # Do not cross the wall on a direct below-rim return.
                return
            if not turn and local < 2:
                try:
                    route = self.reseat(original, local)
                except SOLVER_ERRORS:
                    if not can_turn:
                        return
                else:
                    local += 1
                    self.send("reopen", route[0])
                    continue
            if not can_turn:
                return
            try:
                route = self.new_grasp(original)
            except SOLVER_ERRORS as exc:
                if self.m.failed_ik is not None:
                    self.m.rejection("replan " + str(exc), *self.m.failed_ik,
                                     _sweep(self.m, self.q[None], True),
                                     self.obs.remaining_budget.max_steps)
                return
            original = route
            local = 0
            self.send("overhead", route[0])

    def eccentricity(self, close, target):
        m = self.m
        q = close[-1]
        p, r = forward_kinematics(m.chain, q[:m.split])
        tips = m.pads(q[m.split:], r)[0] + p
        isolated = tips[m.opponent]
        other = tips[m.side < 0]
        # Project the whole opposing row at grasp depth. Folded idle
        # fingers cannot contribute torque about the center of mass.
        local = other[np.abs(other[:, 2] - isolated[2]) <= 0.014]
        if not len(local):
            local = other[[np.linalg.norm(other - isolated, axis=1).argmin()]]
        center = np.asarray(target.pose_world.xyz_m)
        return np.linalg.norm((0.5 * (isolated + local.mean(0)) - center)[:2])

    def execute(self, route):
        m = self.m
        down, close, peel, up, touch = route
        hand = slice(m.split, None)
        target, _ = self.scene()
        self.base_z = target.pose_world.xyz_m[2]
        self.base_xy = np.array(target.pose_world.xyz_m[:2])
        self.observed = None
        self.best_lift = 0.
        self.rim_blocked = self.touched = False
        eccentric = self.eccentricity(close, target) > 0.018
        floor = forward_kinematics(m.chain, down[-1, :m.split])[0][2]
        budget = self.obs.remaining_budget
        retry = (budget.max_steps >= len(down) + len(close) + len(peel)
                 + self.hold + int(3.5 * m.hz) and budget.max_actions >= 44)
        offset = np.zeros_like(self.q)
        k = 0
        # Batch the clear part of a vertical descent. Retain short
        # observation intervals around the rim, clutter and grasp site.
        clearance = _sweep(m, down, True, 4)
        free = max(0, len(down) - 72) if clearance > 0.002 else 0
        while k < len(down):
            tight = m.entry_gap < 0.006 and self.obs.remaining_budget.max_actions > 46
            n = 3 if tight and k > len(down) - 75 else 6
            if k < free and not tight:
                n = min(36, free - k)
            elif clearance < -0.010 and k < len(down) - 48:
                n = 2
            n = max(n, int(np.ceil((len(down)-k) / max(1, self.obs.remaining_budget.max_actions-24))))
            self.send("insert", down[k:k+n])
            k += n
            self.read("insert")
            if max(self.wall, self.force) >= 55:
                height = forward_kinematics(m.chain, self.q[:m.split])[0][2] - floor
                if not self.contact:
                    self.unload_rim()
                    return False
                self.shift("unload", [0., 0., 0.004])
                if height > 0.022:
                    self.rim_blocked = True
                    return False
                offset = self.q - down[-1]
                break

        preload = close[-1, hand] - touch
        for rows in np.array_split(close, 6):
            self.send("grasp", rows + offset)
            self.read("grasp")
            self.touched |= self.contact
            if self.force > 72:
                break
        if m.thin:
            self.observed = capture(m, m.measured(self.obs.robot_joints[0]), self.scene()[0])
        offset = self.q - close[-1]
        offset[hand] = 0.
        # Continue to close until both pads are loaded. Net force can be
        # small at equilibrium even for a strong, self-cancelling pinch.
        grip = self.q[hand].copy()
        squeeze = 0.0

        def advance(phase, rows, delta):
            nonlocal grip, squeeze
            squeeze = np.clip(squeeze + delta, -0.55, 1.25)
            goal = np.clip(grip0 + squeeze * preload, *m.bounds)
            change = (goal - grip) * smoothstep_quintic(len(rows))[:, None]
            commands = rows + offset
            commands[:, hand] = grip + change
            self.send(phase, commands)
            grip = goal
            self.read(phase)

        grip0 = grip.copy()
        advance("peel", peel, -0.18 if self.force > 70 else 0.25)
        if (m.corner and self.contact and self.dz < 0.004 and self.support > max(8., 3*self.weight)
                and self.upward < -self.weight and retry):
            inward = m.mid - np.array(self.scene()[0].pose_world.xyz_m[:2])
            self.shift("unwedge", np.r_[0.018 * inward / max(0.001, np.linalg.norm(inward)), 0.008])
            self.read("unwedge")
            if self.dz < 0.004:
                # A slide can change both the object's pose and the free
                # space at the wall. Recompute the approach after release.
                self.rim_blocked = True
                return False
            offset = self.q - peel[-1]
            offset[hand] = 0.

        lost = 0
        for i, rows in enumerate(np.array_split(up, 10)):
            delta = 0.0
            if self.force > 70:
                delta = -0.12
            elif eccentric and i < 2 and self.contact:
                delta = 0.36
            elif not self.carrying or self.vz < -0.02:
                delta = 0.16
            advance("lift", rows, delta)
            lost = 0 if self.contact else lost + 1
            if lost >= 2 and self.best_lift > 0.060 and retry:
                # The part may tumble to a different resting face. Replan
                # after withdrawal instead of descending along the old line.
                self.rim_blocked = True
                return False
            supported = self.support > 0.6 * self.weight
            # At the first sample a stationary object may still be
            # transferring load. Confirm the miss at the next sample.
            dropped = (not self.contact and supported and self.dz < 0.080
                       and (i >= 1 or self.dz > 0.009))
            stalled = i >= 1 and self.dz < 0.009 and self.vz < 0.008
            if retry and (dropped or (stalled and (not self.contact or supported))):
                return False
        # The judge checks the lowest point, which can change as the
        # object pivots in the grasp. Leave room for settling under load.
        lowest = _vertices(self.scene()[0])[:, 2].min()
        shortfall = self.spec.extraction_min_z_m + 0.024 - lowest
        if (self.contact and self.dz > 0.08 and 0.0 < shortfall < 0.11
                and self.obs.remaining_budget.max_steps >= self.hold + m.hz):
            self.shift("clear", [0., 0., shortfall])
        # Detect a late slip during the hold itself. Preserve the same
        # constant commands and the full observation window on success.
        remaining = self.hold
        if (self.best_lift > 0.08 and self.obs.remaining_budget.max_actions >= 65
                and self.obs.remaining_budget.max_steps > self.hold + 7 * m.hz):
            for n in (self.hold // 3, self.hold // 2):
                self.send("settle", np.tile(self.q, (n, 1)))
                remaining -= n
                self.read("settle")
                if (not self.contact and (self.vz < -0.04 or self.support > 0.05)
                        and self.obs.remaining_budget.max_steps > self.hold + 7 * m.hz):
                    self.rim_blocked = True
                    return False
        self.send("hold", np.tile(self.q, (remaining, 1)))
        return True

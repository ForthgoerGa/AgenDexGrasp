"""Closed loop hook, lift and finger handover on the standard 480-tick clock."""

from dataclasses import dataclass

import numpy as np

from .quality import DOF, FLEX


@dataclass(frozen=True)
class Motion:
    """Bounded adjustments to v424 in radians, metres and 120 Hz ticks.

    delay is the pre-lift opening of one finger (a negative value enables
    load scaling). squeeze and couple multiply encoder tracking errors.
    threshold is the minimum rise of the observed lower surface. Free
    travel and extra spring load both stop at the calibrated joint limits.
    """

    delay: float = 0.0
    squeeze: float = 0.25
    curl: float = 0.042
    assist: float = 0.0
    hook: float = 0.0
    finger: int = -1
    recover: bool = False
    delay_at: int = 244
    threshold: float = 0.006
    track: float = 0.0
    companion: float = 0.0
    couple: float = 0.0
    unload: float = 0.0
    target: float = 0.0
    close_ticks: int = 32
    block_ticks: int = 18
    keep: float = 0.0
    stabilize: float = 0.0
    latch: float = 0.0
    seek: float = 0.0
    redistribute: float = 0.0


def ease(t):
    u = min(max(t, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def floor_height(pc):
    """Lower ~0.2% quantile to reduce flicker from sparse depth outliers."""
    z = pc[:, 2]
    k = max(1, len(z) // 512)
    return float(np.partition(z, k)[k])


class Staged:
    """Add a small, smooth, object-triggered correction to a v424 action."""

    def __init__(self, body, hand, pc, task, motion):
        self.body, self.hand, self.motion = body, hand, motion
        self.c = body.c
        self.cmd = body.cmd
        self.proposal = getattr(body, "proposal", None)
        self.indices = np.asarray(FLEX[hand])
        if self.cmd.shape[1] != DOF[hand] or not np.array_equal(self.indices, self.c.hand["flex"]):
            raise ValueError("Incorrect hand calibration")
        self.active = np.array([not any(j in self.c.free for j in g) for g in self.indices])
        self.pinch = task["mode"] == "pinch"
        self.axis = np.asarray(task["frame"])[:, 0]
        self.interval = task["interval"]
        self.start_z = max(0.0, floor_height(pc))
        self.start_mean = float(pc[:, 2].mean())
        self.clear = 0
        self.onset = None
        self.prev = None
        self.errors = []
        self.primary = self.aux = None
        self.brace = np.zeros(DOF[hand] - 7)
        self.preload = np.zeros_like(self.brace)
        self.hook = np.zeros_like(self.brace)
        self.spare = np.zeros_like(self.brace)
        self.extra = np.zeros_like(self.brace)
        self.fine = np.zeros_like(self.brace)
        self.buffer = []
        self.guard = 0.0
        self.baseload = np.zeros(4)
        self.slip = 0.0
        self.centers = []
        self.palm = None
        self.initial_error = None
        self.anchor = None
        self.latch = np.zeros_like(self.brace)
        self.limits = self.c.hand["limits"]
        self.placed = None
        if motion.seek:
            from .placement import Landing

            self.landing = Landing(self.c.hand)
        if motion.hook:
            self.preshape()

    def preshape(self):
        # A bent distal link shortens the reach. Counter-rotate its base to
        # keep the pad near the original landing point.
        target = self.cmd[self.c.grip, 7:]
        for k, joint in enumerate(self.indices):
            if not self.active[k]:
                continue
            if target[joint[1:]].sum() > (0.47 if self.motion.hook > 0.35 else 0.30):
                continue
            if len(joint) == 2:
                self.hook[joint] = np.array([-0.42, 1.0]) * self.motion.hook
            else:
                self.hook[joint] = np.array([-0.36, 0.52, 0.48]) * self.motion.hook

    def prepare(self, angles):
        g, cfg = self.indices, self.motion
        e = np.median(self.errors[-4:], axis=0)
        load = np.linalg.norm(np.maximum(e[g], 0), axis=1)
        if self.active.sum() < 2:
            return
        lead = int(np.argmax(np.where(self.active, load, -1.0)))
        other = self.active & (np.arange(4) != lead)
        candidate = int(np.argmax(np.where(other, load, -1.0)))
        if cfg.finger >= 0 and self.active[cfg.finger]:
            candidate = cfg.finger
        if cfg.unload:
            # With three supports prefer moderate tracking error, excluding
            # the leader. With two, release only part of the extra preload.
            engaged = np.flatnonzero(self.active & (load > 0.018))
            if len(engaged) >= 3:
                candidate = int(engaged[np.argmin(abs(load[engaged] - 0.046))])
                if candidate == lead:
                    candidate = int(engaged[np.argmin(load[engaged])])
                magnitude = min(0.132, load[candidate] + cfg.unload)
            elif len(engaged) == 2:
                magnitude = min(0.045, max(0.0, load[candidate] - 0.020) * cfg.delay)
            else:
                return
            self.aux, self.primary = candidate, lead
            self.brace[g[candidate]] = -magnitude * np.linspace(1.0, 0.50, len(g[candidate]))
            return
        self.aux = candidate
        self.primary = lead
        # Reserve the selected digit for the airborne phase. The thumb and
        # the rest of the hook keep their approach unless keep adds preload.
        joint = g[candidate]
        direction = np.linspace(1.0, 0.5, len(joint))
        if cfg.delay < 0:
            magnitude = min(abs(cfg.delay), 0.85 * load[candidate] + 0.008)
        else:
            magnitude = cfg.delay
        self.brace[joint] = -magnitude * direction
        if cfg.keep:
            # Reinforce the remaining contacts slightly as the companion
            # waits. Smoothly replace this bias with the airborne preload.
            for k in np.flatnonzero(other | (np.arange(4) == lead)):
                if k != candidate:
                    self.brace[g[k]] = cfg.keep * direction
            thumb = self.c.hand["thumb"]
            self.brace[thumb] = 0.20 * np.clip(e[thumb], -0.10, 0.10)

    def engage(self, angles, points):
        motion, g = self.motion, self.indices
        pressure = np.median(self.errors[-5:], axis=0)
        load = np.linalg.norm(pressure[g], axis=1)
        restricted = np.where(self.active, load, -1.0)
        lead = int(np.argmax(restricted))
        self.primary = lead
        self.baseload = load.copy()
        self.initial_error = pressure.copy()
        self.anchor = self.prev.copy()
        if self.active.sum() < 1 or restricted[lead] < 0.002:
            # A rising observation without a loaded finger is insufficient
            # for additional pressure or forward travel.
            self.primary = None
            self.anchor = None
            return
        # Scale the deflections of opposing chains together to avoid changing
        # the wrench abruptly. Only add small flexion to moving digits.
        if motion.seek:
            reach = self.landing.plan(self, angles, points, lead, motion.seek)
            if reach is not None:
                self.placed, self.spare = reach
        if motion.couple:
            self.pressure_control(pressure, lead)
            if motion.companion and self.placed is None:
                self.neighbour(angles, points, lead)
            return
        pressure = np.clip(pressure, -0.09, 0.09)
        thumb = self.c.hand["thumb"]
        self.preload[thumb] = motion.squeeze * pressure[thumb]
        for k in np.flatnonzero(self.active):
            joint = g[k]
            delta = motion.squeeze * pressure[joint]
            delta[-1] += motion.curl * (0.72 if k == lead else 1.0)
            if len(joint) == 3:
                delta[1] += motion.curl * 0.34
            if k != lead:
                delta += motion.assist * np.linspace(1.0, 0.4, len(joint))
            if self.motion.recover and (load[k] < 0.007 and k != lead):
                delta += np.linspace(0.16, 0.07, len(joint))
            self.preload[joint] = np.clip(delta, -0.045, 0.20)
        if self.placed is None and (self.motion.recover or self.motion.companion):
            self.neighbour(angles, points, lead)

    def pressure_control(self, error, lead):
        """Load opposing drives in proportion to their measured deflection.

        The calibrated proportional drives are identical on the fingers. A
        small, coupled increment adds internal force without asking the
        wrist to counter a large new moment. Bound changes near saturation.
        """
        cfg = self.motion
        thumb = self.c.hand["thumb"]
        g = self.indices
        clipped = np.clip(error, -0.132, 0.132)
        norm = np.linalg.norm(clipped[thumb])
        gain = min(cfg.squeeze, 0.056 / max(0.01, norm))
        self.preload[thumb] = gain * clipped[thumb]
        for k in np.flatnonzero(self.active):
            group = g[k]
            d = clipped[group]
            size = np.linalg.norm(d)
            # Preserve the primary hook. Distribute added squeeze over
            # fingers which were lightly loaded at separation.
            if k == lead:
                delta = min(gain * 0.65, 0.027 / max(size, 0.01)) * d
                delta[-1] += cfg.curl * 0.38
            else:
                weight = min(cfg.couple, 0.048 / max(0.01, size))
                delta = weight * d
                add = cfg.assist * max(0.4, 1.0 - size / 0.125)
                delta += add * np.linspace(1.0, 0.4, len(group))
                delta[-1] += cfg.curl
            if cfg.redistribute and k != lead:
                # Bias toward the distal joint on a loaded secondary. The
                # proximal joint does more of the work in free space.
                if size > 0.012:
                    residual = cfg.redistribute * d / max(0.05, size)
                    residual[0] = max(0.0, residual[0])
                    residual[-1] += 0.010
                    delta += residual
                else:
                    delta += np.linspace(0.085, 0.046, len(group))
            self.preload[group] = np.clip(delta, -0.03, 0.095 if cfg.redistribute else 0.070)
        if cfg.redistribute and norm > 0.012:
            self.preload[thumb] += 0.37 * cfg.redistribute * clipped[thumb] / max(0.04, norm)

    def neighbour(self, angles, pc, lead):
        # A parked finger may enter only if its estimated pad falls inside
        # the requested region. Never fold the ulnar digits on a precision pinch.
        g = self.indices
        q = angles[7:].copy()
        x, r, *_ = self.c.arm.fk(angles[:7])
        axis = self.axis
        along = pc @ axis
        lo, hi = along.min() + np.ptp(along) * np.array(self.interval)
        candidates = []
        for k in np.flatnonzero(~self.active):
            if (self.pinch and k >= 2) or abs(k - lead) > 2:
                continue
            joint = g[k]
            trial = q.copy()
            trial[joint] = q[g[lead]] + np.linspace(0.10, 0.04, len(joint))
            trial = np.clip(trial, *self.limits)
            diff = trial[joint] - q[joint]
            if diff.sum() < 0.1 or np.min(diff) < -0.75:
                continue
            pad = x[0] + r[0] @ self.c.hand["pad_fk"](trial)[k + 1]
            margin = 0.004 if self.motion.companion else 0.006
            if not (lo + margin <= pad @ axis <= hi - margin):
                continue
            near = np.min(np.linalg.norm(pc - pad, axis=1))
            if near < (0.032 if self.motion.companion else 0.023):
                if self.motion.companion:
                    diff += self.motion.companion * np.linspace(0.85, 0.40, len(diff))
                candidates.append((near + abs(k - lead) * 0.002, k, diff))
        if candidates:
            _, k, diff = min(candidates)
            self.spare[g[k]] = diff

    def support(self, t, fingers):
        # Once off the table, use motor tracking error to detect an unloaded
        # digit and close it until it braces. Do not push through an obstacle.
        age = t - self.onset
        if age > 65 or t > self.c.high + 4:
            return
        g = self.indices
        error = self.prev - fingers
        self.buffer.append(error)
        if age < 6 or self.primary is None:
            return
        filtered = np.mean(self.buffer[-4:], axis=0)
        self.guard = min(1.0, self.guard + 0.2)
        for k in np.flatnonzero(self.active):
            if k == self.primary or k == self.placed:
                continue
            group = g[k]
            reaction = np.linalg.norm(filtered[group])
            level = min(0.08, max(0.036, 1.18 * self.baseload[k]))
            if self.motion.target:
                # Tighten until the surrounding digits have a useful share of
                # the observed spring load. Treat tendon deflection as a proxy,
                # never as a measurement of contact force.
                level = min(
                    0.115,
                    max(self.motion.target, 1.28 * self.baseload[k], 0.30 * self.baseload[self.primary]),
                )
            if reaction >= level:
                continue
            rate = 0.011 if reaction < 0.012 else 0.0026
            delta = self.guard * min(rate, 0.16 * (level - reaction)) * np.linspace(1.0, 0.4, len(group))
            self.fine[group] = np.minimum(self.fine[group] + delta, self.motion.track)

    def stabilize(self, t, angles, pc, current):
        """Use object motion in the palm frame to restore opposition.

        The wrist moves upwards, so a drop in world coordinates would be
        detected late. Track the centroid relative to the calibrated palm.
        Only add bounded spring load, freeze the setpoint before the hold.
        """
        age = t - self.onset
        motion = self.motion
        if self.anchor is None or t > self.c.high + 1:
            return
        if not age % 3:
            x, r, *_ = self.c.arm.fk(angles[:7])
            center = (pc.mean(0, dtype=float) - x[0]) @ r[0]
            if self.palm is None:
                self.palm = center
            self.centers.append(float((self.palm - center) @ r[0, 2]))
            if len(self.centers) >= 3:
                fall = float(np.median(self.centers[-3:]))
                self.slip = max(self.slip, ease((fall - 0.0015) / 0.006))
        if age < 8 or len(self.buffer) < 4:
            return
        ratio = motion.stabilize * self.slip
        err = np.mean(self.buffer[-4:], axis=0)
        early = np.clip(self.initial_error, -0.125, 0.125)
        thumb = self.c.hand["thumb"]
        # Aim for the initial internal force plus a slip correction, while
        # avoiding extra squeeze when the drive is already at its limit.
        for k, ix in enumerate([thumb, *self.indices]):
            if k and not self.active[k - 1]:
                continue
            base = np.linalg.norm(early[ix])
            if base < 0.009:
                continue
            axis = early[ix] / base
            measured = err[ix] @ axis
            goal = min(0.147, base * (1.0 + ratio))
            amount = max(0.0, min(0.040, ratio * base))
            demand = axis * amount
            if k and k - 1 != self.primary and motion.latch:
                drift = self.anchor[ix] - current[ix]
                # Do not undo the backup controller's large release corrections.
                if np.linalg.norm(drift) < 0.24:
                    wanted = np.clip(drift + 0.015, 0.0, motion.latch)
                    demand = np.maximum(demand, wanted)
            step = np.clip(demand - self.latch[ix], -0.0015, 0.0015)
            if measured >= max(0.118, goal) or abs(err[ix]).max() > 0.13:
                step = np.minimum(0.0, step)
            self.latch[ix] += step

    def step(self, t, pc, env, angles, *, fresh=True):
        a = self.body.step(t, pc, env, angles)
        if t < self.c.start:
            return a
        cfg = self.motion
        fingers = np.asarray(angles)[7:]
        if self.onset is None and t < self.c.high - 12:
            if self.prev is not None:
                self.errors.append(self.prev - fingers)
            if t == cfg.delay_at:
                self.prepare(angles)
            # Repeated frames from a slower camera are not independent
            # confirmations of clearance. Encoder control continues every tick.
            if fresh and t >= self.c.grip and len(self.errors) >= 5:
                lifted = (
                    floor_height(pc) > self.start_z + cfg.threshold
                    and pc[:, 2].mean() > self.start_mean + 0.004
                )
                self.clear = self.clear + 1 if lifted else 0
                if self.clear >= 3:
                    self.onset = t
                    self.engage(angles, pc)
        u = ease((t - self.c.start) / 42.0)
        v = ease((t - cfg.delay_at) / cfg.block_ticks)
        # If separation fails, ease back to the original grip for recovery.
        start = self.onset if self.onset is not None else self.c.high - 12
        s = ease((t - start + 1) / cfg.close_ticks)
        offset = u * self.hook + v * (1.0 - s) * self.brace + s * self.preload
        if self.onset is not None and np.any(self.spare):
            # Limit extra free travel and joint deflection at first contact.
            reach = ease((t - start + 1) / (68.0 if self.placed is not None else 78.0)) * self.spare
            diff = fingers - a[7:]
            extra = np.where(
                self.spare > 0,
                np.minimum(reach, np.maximum(0.0, diff + 0.065)),
                np.maximum(reach, np.minimum(0.0, diff - 0.065)),
            )
            self.extra += np.clip(extra - self.extra, -0.032, 0.032)
            offset += self.extra
        if self.onset is not None and cfg.track:
            self.support(t, fingers)
            offset += self.fine
        if self.onset is not None and cfg.stabilize:
            self.stabilize(t, angles, pc, a[7:] + offset)
            offset += self.latch
        out = a.copy()
        out[7:] = np.clip(a[7:] + offset, *self.limits)
        self.prev = out[7:].copy()
        return out

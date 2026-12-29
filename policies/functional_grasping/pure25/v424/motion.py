"""Wrist and thumb proposals for a grounded, single-object command."""

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def initial():
    bank = json.loads(Path(__file__).with_name("best_dev.json").read_text())
    bank["Shadow"] = [dict(wrist=i, thumb=i) for i in range(16)]
    return bank


@dataclass(frozen=True)
class Candidate:
    wrist: int
    thumb: int
    # Local displacement, wrist roll, distal extension and thumb timing
    dz: float = 0
    dy: float = 0
    dx: float = 0
    pitch: float = 0
    extension: float = 0
    advance: float = 0
    offset: float = 0
    bend: float = 0
    seat: float = 0
    oppose: float = 0


def setup(candidate, config, mode, L, lo, hi):
    i = candidate.wrist
    off, width, dz, dy, dx, angle, sign, spare = config
    if lo:
        off = 0.5 + 0.04 * (i % 3 - 1)
    if i % 3 == 2:
        dz += 6
    off = (
        float(np.clip(off + candidate.offset, lo + 0.02, max(lo + 0.02, hi - 0.02)))
        if candidate.offset
        else off
    )
    width = min(width, max(18, int(1000 * L * (hi - lo))))
    return (
        off,
        width,
        dz + candidate.dz,
        dy + candidate.dy,
        dx + candidate.dx,
        angle + candidate.pitch,
        sign,
        spare,
    )


def steer(config, ranked, j, mode, L, lo, hi):
    if not ranked or j % 2 == 0:
        return config, None
    choice = ranked[(j // 2) % len(ranked)]
    off, width, dz, dy, dx, pitch, sign, spare = config
    off = np.clip(
        choice["offset"] + 0.25 * (off - (lo + hi) * 0.5), lo + 0.04 * (hi - lo), hi - 0.04 * (hi - lo)
    )
    width = min(width, max(18, int(1000 * L * (hi - lo) * 0.84)))
    return (float(off), width, dz, dy, dx, pitch, choice["sign"], spare), choice


@contextmanager
def heading(planner, choice):
    # The worker plans one trajectory at a time. Keep the robot model intact.
    if not choice:
        yield
        return
    module = planner.mod
    original = module.Grasp
    desired = np.asarray(choice["tangent"]) * choice["sign"]

    class Directed(original):
        def candidates(self, points):
            for p, r, pre, cost, info in super().candidates(points):
                yaw = info[2]
                lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                yield p, r, pre, cost + 22.0 * (1.0 - float(lateral @ desired)), info

    module.Grasp = Directed
    try:
        yield
    finally:
        module.Grasp = original


@contextmanager
def turning(planner, degrees):
    if not degrees:
        yield
        return
    module = planner.mod
    base = module.Grasp
    angle = np.deg2rad(degrees)
    co, si = np.cos(angle), np.sin(angle)
    spin = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])

    class Turned(base):
        def candidates(self, points):
            for p, rot, pre, cost, info in super().candidates(points):
                w, _, yaw, z = info
                along = np.array([np.cos(yaw), np.sin(yaw), 0])
                basis = np.stack([along, np.cross([0, 0, 1], along)], axis=1)
                xy = points @ basis
                center = basis @ ((xy.min(0) + xy.max(0)) * 0.5)
                widths = np.ptp(points @ (spin @ basis), axis=0)
                yield (
                    center + spin @ (p - center),
                    spin @ rot,
                    center + spin @ (pre - center),
                    cost + 12 * (widths[0] - w),
                    (*widths, yaw + angle, z),
                )

    module.Grasp = Turned
    try:
        yield
    finally:
        module.Grasp = base


def raise_path(c, extra):
    # Preserve wrist orientation, all hand commands and the original time grid.
    if extra <= 0:
        return True
    arm = c.arm
    old = c.cmd[c.high, : c.n].copy()
    pos, rot, *_ = arm.fk(old)
    pos[0, 2] += extra
    high = arm.ik(old, pos, rot, 24)
    err, joints = arm.check(high, pos, rot)
    if not np.isfinite(high).all() or err.max() > 0.001 or np.max(abs(high - old)) > 0.45:
        return False
    if abs(high[0] - c.cmd[c.grip, : c.n]).max() > 1.5:
        return False
    u = np.clip((np.arange(len(c.cmd)) - c.grip) / (c.high - c.grip), 0, 1)
    q = c.cmd[:, : c.n] + (u * u * (3 - 2 * u))[:, None] * (high[0] - old)
    sweep = arm.fk(q[c.grip : c.high + 1 : 3])[3]
    if sweep[:, -2, 2].min() < c.floor + 0.102 or sweep[:, -1, 2].min() < c.floor + 0.06:
        return False
    if np.any(q < arm.lo) or np.any(q > arm.hi):
        return False
    c.cmd[:, : c.n] = q
    c.original[1] = high[0]
    return True


def smooth(u):
    s = np.clip(u, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


class Support:
    """Coordinate proximal closure, distal extension, and rolling into the palm."""

    def __init__(self, ctrl, strength, phase):
        self.ctrl = ctrl
        self.cmd = ctrl.cmd
        self.c = ctrl.c
        self.proposal = ctrl.proposal
        self.strength = strength
        self.phase = phase
        self.chains = [g for g in self.c.hand["flex"] if not any(j in self.c.free for j in g)]

    def step(self, t, points, env, q):
        a = self.ctrl.step(t, points, env, q)
        if t < self.c.start - 16 or not self.strength:
            return a
        c = self.c
        # Give the proximal joint an earlier start, reduce the final joint's bend.
        amount = self.strength * smooth((t - c.start + 12) / 44.0)
        for g in self.chains:
            ix = c.n + g
            if len(g) == 2:
                adjustment = np.array([0.69, -1.0])
            else:
                adjustment = np.array([0.64, 0.18, -1.0])
            if self.phase == 1:
                adjustment *= np.linspace(1.0, -0.7, len(g))
            if self.phase == 2:
                adjustment = np.linspace(1.0, -0.45, len(g))
            a[ix] = np.clip(a[ix] + amount * adjustment, *c.hand["limits"][:, g])
        return a


class Straight:
    def __init__(self, c, candidate, planner):
        self.hand_name = planner.h
        self.limits = planner.spec["hl"]
        self.c = c
        self.cmd = c.cmd
        self.i = candidate.thumb
        self.proposal = candidate

    def step(self, t, pc, env, q):
        c = self.c
        a = c.step(t, pc, env, q).copy()
        w = np.clip((t - 30) / 90, 0.0, 1.0)
        v = np.clip((t - c.start + self.proposal.advance) / (c.end - c.start), 0.0, 1.0)
        s = v * v * (3 - 2 * v)
        ix = np.array(c.hand["thumb"])
        thumb = a[c.n + ix].copy()
        j = self.i
        if self.hand_name == "Shadow":
            thumb[-1] = np.clip(thumb[-1] - 0.10 * (j % 4) * s, -0.24, 1.57)
        elif self.hand_name == "XHand":
            thumb[:] = [
                1.46 + 0.075 * ((j % 5) - 2),
                -0.08 + s * (1.11 + 0.125 * ((j // 2) % 4)),
                0.035 + 0.070 * (j % 3),
            ]
        else:
            thumb[-1] = 0.04 + 0.055 * (j % 3)
            thumb[-2] = np.clip(thumb[-2] + s * (0.06 + 0.105 * (j % 4)), 0, 1.55)
            thumb[0] += 0.08 * (j % 5 - 2)
        thumb[-1] -= self.proposal.extension
        thumb[0] += self.proposal.oppose
        thumb[-2] += self.proposal.bend * s
        if self.proposal.seat:
            late = np.clip((t - c.end + 10) / 22, 0.0, 1.0)
            for digit in c.hand["flex"]:
                ix2 = c.n + np.asarray(digit)
                a[ix2] = np.clip(a[ix2] + self.proposal.seat * late, *self.limits[digit].T)
        a[c.n + ix] = (1 - w) * a[c.n + ix] + w * np.clip(thumb, *self.limits[ix].T)
        return a


def make(planner, pc, task, q, cand, orient, extra, deg=0.0, spread=0.0):
    spec = planner.spec
    m = np.asarray(task["frame"])
    L = task["length"]
    lo, hi = task["interval"]
    mode = task["region"]
    precision = task["mode"] == "pinch"
    cfg = next(v for k, v in enumerate(planner.configs(L, hi)) if k == cand.wrist)
    par, choice = steer(setup(cand, cfg, mode, L, lo, hi), task["directions"], orient, mode, L, lo, hi)
    off, width, z, y, x, pitch, side, spare = par
    if precision:
        width = min(width, 38)
        spare = True
        z += 1.5
    off = float(np.clip(off, lo + 0.01, hi - 0.01))
    with heading(planner, choice), turning(planner, deg):
        c = planner.make(
            pc,
            planner.environment,
            q,
            (m, L, hi, False),
            cand.wrist,
            (off, width, z, y, x, pitch, side, spare),
        )
    if not c.ok:
        return None
    if precision:
        c.cfg["force"] = max(1.0, c.cfg["force"] - 0.045)
        c.free = list(set(c.free).union(*[map(int, ix) for ix in c.hand["flex"][2:]]))
    if extra and not raise_path(c, extra):
        return None
    if not spread:
        return Straight(c, cand, planner)

    class Curl(Straight):
        def step(self, t, points, env, q):
            a = super().step(t, points, env, q)
            if t < self.c.start:
                return a
            u = np.clip((t - self.c.start) / 44.0, 0.0, 1.0)
            for chain in self.c.hand["flex"]:
                if any(j in self.c.free for j in chain):
                    continue
                for j, f in [(chain[0], 0.58), (chain[-1], -1.0)]:
                    a[self.c.n + j] = np.clip(a[self.c.n + j] + f * u * spread, *spec["hl"][j])
            return a

    return Curl(c, cand, planner)


def recipes(hand, bank, task, cfg):
    u = qmc.Halton(8, scramble=False).random(cfg["count"] + 1)[1:]
    for j, v in enumerate(u):
        if j % 4 != 3 or j < 3:
            use_angle = (hand == "Wuji" and (j // 2) % 4 != 3) or (hand != "Wuji" and (j // 2) % 5 == 4)
            yield dict(branch="angled" if use_angle else "fit", j=j, params=v.tolist())
        else:
            k = j // 4
            parent = Candidate(**bank[(7 * k + 1) % len(bank)])
            sign = -1 if k % 2 else 1
            if hand == "Shadow":
                parent = replace(
                    parent,
                    extension=0.08 + 0.05 * (k % 4),
                    oppose=0.11 * sign,
                    bend=-0.18 + 0.14 * (k % 3),
                    seat=0.045,
                )
            else:
                parent = replace(
                    parent,
                    extension=0.135 if hand == "XHand" else 0.38,
                    seat=0.07,
                    oppose=0.09 * sign,
                    bend=-0.05 + 0.10 * (k % 2),
                )
            cand = replace(
                parent,
                dx=parent.dx * 0.35 + 12.0 * (v[2] - 0.5),
                dy=parent.dy * 0.55 + 14.0 * (v[1] - 0.5),
                dz=-6 + 6 * v[3],
                offset=0.10 * (v[0] - 0.5),
                advance=5 if k % 2 else -6,
            )
            yield dict(
                branch="support",
                j=j,
                proposal=vars(cand),
                orient=k % 6,
                angle=sign * (4 if k % 3 else 0),
                lift=0.048,
                curl=0.13 + 0.17 * v[4],
                phase=0 if k % 2 else 2,
            )


def build(planner, recipe, pc, task, q):
    from .direct_v6 import fit
    from .direct_v8 import fit as angled

    if recipe["branch"] == "angled":
        return angled(planner, pc, task, q, recipe["j"], np.array(recipe["params"]))
    if recipe["branch"] == "fit":
        return fit(planner, pc, task, q, recipe["j"], np.array(recipe["params"]))
    c = make(
        planner,
        pc,
        task,
        q,
        Candidate(**recipe["proposal"]),
        recipe["orient"],
        recipe["lift"],
        recipe["angle"],
    )
    return None if c is None else Support(c, recipe["curl"], recipe["phase"])

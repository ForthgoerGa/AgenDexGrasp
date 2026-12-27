"""Check the approach and finger preshape on cloud-derived dynamics."""

import copy

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator

from .contact import prepare
from .policy import smooth


def reshape(plan, spread, thumb):
    """Open the fingers during travel and merge into the original closing motion."""
    out = copy.copy(plan)
    out.cmd = plan.cmd.copy()
    out.applied = plan.applied.copy()
    if plan.mix is not None:
        out.mix = plan.mix.copy()
    delta = np.zeros_like(plan.open)
    for ids in plan.hand["flex"]:
        delta[ids] = -spread * plan.open[ids]
    idx = plan.hand["thumb"]
    delta[idx] = thumb * (plan.open[idx] - plan.closed[idx])
    ticks = np.arange(plan.grip)
    envelope = smooth((ticks - 42) / 64) * (1 - smooth((ticks - 181) / 43))
    for mat in (out.cmd[:, plan.n :], out.mix):
        if mat is not None:
            mat[ticks] = np.clip(
                mat[ticks] + envelope[:, None] * delta, *plan.hand["limits"]
            )
    return out


def approaches(plan, settings):
    """Allow room under the fingertips while aligning the wrist before insertion."""
    q = plan.cmd[:, : plan.n]
    arm = plan.arm
    x, r, *_ = arm.fk(q[plan.grip])
    normal = r[0, :, 0]
    side = np.cross(normal, [0.0, 0.0, 1.0])
    side /= max(1e-8, np.linalg.norm(side))
    times = [105, 139, 160, 180, 199, 219, 239]
    routes = settings["paths"]
    back, lateral, hover, feed, spread, thumb = np.asarray(routes, dtype=float).T
    goal = x - back[:, None] * normal / 1000 + lateral[:, None] * side / 1000
    up = np.array([0.0, 0.0, 1.0])
    pre = goal + hover[:, None] * up / 1000
    insert = x - feed[:, None] * normal / 1000
    targets = np.vstack(
        [
            pre + 0.081 * up,
            pre + 0.022 * up,
            pre,
            0.55 * pre + 0.45 * insert,
            insert,
            0.35 * insert + 0.65 * x,
            np.repeat(x, len(routes), axis=0),
        ]
    )
    rot = np.repeat(r, len(targets), axis=0)
    seed = np.repeat(q[plan.grip][None], len(targets), axis=0)
    joints = arm.ik(seed, targets, rot, 20)
    err, _ = arm.check(joints, targets, rot)
    valid = (err.reshape(len(times), -1) < 0.0015).all(0)
    for i in np.flatnonzero(valid):
        knots = joints[i :: len(routes)].copy()
        knots[-1] = q[plan.grip]
        curve = PchipInterpolator(
            [0, *times, plan.grip], np.vstack([q[0], knots, q[plan.grip]])
        )(np.arange(plan.grip + 1))
        if abs(np.diff(curve, axis=0)).max() > 0.05:
            continue
        links = arm.fk(curve)[3]
        if (links[:, -2:, 2] < plan.floor + np.array([0.102, 0.060])).any():
            continue
        out = reshape(plan, spread[i], thumb[i])
        out.cmd[: plan.grip, : plan.n] = curve[:-1]
        out.arm_route = int(i)
        out.entry_reference = curve
        out.pregrasp_mode = f"path{i}"
        yield out


def score(model, plan, edit, *, diagnostic=None):
    m, addr, center, local = model
    c = reshape(plan, 0.0, 0.0)
    prepare(c, edit)
    d = mj.MjData(m)
    d.qpos[addr] = d.ctrl[:] = c.cmd[0]
    mj.mj_forward(m, d)
    peak = 0.0
    shift = 0.0
    early = False
    table = False
    first = m.body("digit0").id
    target = m.body("proxy").id
    direction = c.cfg["direction"]
    axis = c.hand["palm"][:3, 0]
    socket = m.body("socket").id
    hold = best = 0
    if diagnostic is not None:
        group = []
        thumb = set(c.hand["thumb"])
        for parent, _, joint, _, _ in c.hand["nodes"]:
            inherited = group[parent] if parent >= 0 else 0
            group.append(inherited if joint is None else 1 if joint in thumb else 2)
        diagnostic.update(early_thumb=None, early_fingers=None, thumb=None, fingers=None, paired=0, grip=0, lift=None, desk_n=[0.,0.,0.], peak_mm=0.0, ticks=0)
        force = np.zeros(6)
    for t in range(481):
        pos = d.xpos[target]
        if diagnostic is not None:
            if t >= 120:
                diagnostic["peak_mm"] = max(diagnostic["peak_mm"], round(float(pos[2] - center[2]) * 1000, 2))
            if t <= c.grip or t == c.grip + 40:
                mask = 0
                desk = [0.,0.,0.]
                for k, contact in enumerate(d.contact):
                    a, b = sorted(m.geom_bodyid[contact.geom])
                    if c.start <= t <= c.grip and a == 0 and first <= b < target:
                        mj.mj_contactForce(m, d, k, force)
                        desk[group[b-first]] += float(max(force[0], 0.))
                    if b != target or a < first:
                        continue
                    mj.mj_contactForce(m, d, k, force)
                    if force[0] > 1e-5:
                        mask |= group[a - first]
                if t > c.grip:
                    diagnostic["lift"] = mask
                else:
                    diagnostic["desk_n"] = [max(prev,round(v,2)) for prev,v in zip(diagnostic["desk_n"],desk)]
                    for key, bit in (("thumb", 1), ("fingers", 2)):
                        if t < 120:
                            key = "early_" + key
                        if mask & bit and diagnostic[key] is None:
                            diagnostic[key] = t
                    if mask == 3 and t >= c.start:
                        diagnostic["paired"] += 1
                    if t == c.grip:
                        diagnostic["grip"] = mask
        if t < 199:
            if t % 3 == 0:
                peak = max(peak, np.linalg.norm(pos[:2] - center[:2]))
                if t < 180 and d.ncon:
                    pairs = m.geom_bodyid[d.contact.geom]
                    lower = pairs.min(axis=1)
                    upper = pairs.max(axis=1)
                    early |= bool(np.any((upper == target) & (lower >= first)))
                    table |= bool(
                        np.any((lower == 0) & (upper >= first) & (upper < target))
                    )
        elif t == 223:
            shift = np.linalg.norm(pos[:2] - center[:2])
        if t >= c.grip:
            normal = d.xmat[socket].reshape(3, 3) @ axis
            aligned = normal @ direction > 0.9659258262890683
            if t == c.grip and not aligned:
                if diagnostic is not None:
                    diagnostic["reason"] = "angle"
                return -1.0
            hold = hold + 1 if aligned and pos[2] - center[2] >= 0.10 else 0
            best = max(hold, best)
            if diagnostic is not None:
                diagnostic["ticks"] = best
            if t == 380 and best == 0:
                if diagnostic is not None:
                    diagnostic["reason"] = "low" if diagnostic["peak_mm"] < 100 else "unaligned"
                return -1.0
        if t == 480:
            break
        if t == c.start - 54:
            c.pre_q = d.qpos[addr[: c.n]].copy()
        if t >= 199:
            points = (
                (local - local.mean(0)) @ d.xmat[target].reshape(3, 3).T
                + pos
                + c.ref
                - center
            )
            d.ctrl[:] = c.step(t, points, None, d.qpos[addr])
        else:
            d.ctrl[:] = c.cmd[t]
        mj.mj_step(m, d, nstep=4)
    if diagnostic is not None:
        diagnostic["reason"] = "short" if best < 121 else "pass"
    if best < 121:
        return -1.0
    return float(
        1
        - 0.42 * min(peak / 0.030, 1)
        - 0.18 * min(shift / 0.050, 1)
        - 0.10 * early
        - 0.07 * table
        - 0.06 * max(0, 150 - best) / 29
    )


def refine(plan, model, checks, candidates, settings):
    if not plan.ok:
        return
    edit = plan.original_cfg.get("contact_edit")
    proxy = checks[0][0] if checks else model
    original = score(proxy, plan, edit)
    if original > 0.93:
        return
    chosen = plan
    quality = original

    def alternatives():
        for trial in approaches(plan, settings):
            yield trial
        for i, (spread, thumb) in enumerate(settings["hands"]):
            trial = reshape(plan, spread, thumb)
            trial.pregrasp_mode = f"hand{i}"
            yield trial
        for _, trial in sorted(candidates, key=lambda pair: -pair[0])[:4]:
            if trial is plan or not trial.ok or trial.cmd is plan.cmd:
                continue
            trial.pregrasp_mode = "pose"
            yield trial

    for trial in alternatives():
        value = score(proxy, trial, edit)
        if value <= quality + 0.055 or value < 0.62:
            continue
        if model is not proxy and score(model, trial, edit) < 0.40:
            continue
        chosen, quality = trial, value
        if value > 0.93:
            break
    if chosen is not plan:
        plan.__dict__.update(chosen.__dict__)

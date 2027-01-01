"""Refine the approach locally about the line between the opposed pads."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from v424.motion import smooth
from v424.seat361 import patches
from v426.search import PROFILES
from v426.staged import Staged


UP = np.array([0.0, 0.0, 1.0])


class Shift:
    """A smooth change in wrist pose and finger shape inside the feedback loop."""

    def __init__(self, parent, arm, fingers):
        self.base = parent
        self.c, self.cmd = parent.c, parent.cmd
        self.proposal = getattr(parent, "proposal", None)
        self.arm = arm
        self.fingers = fingers

    def step(self, t, pc, env, q):
        a = self.base.step(t, pc, env, q).copy()
        if t >= 100:
            a[:7] += self.arm[t]
            a[7:] = np.clip(a[7:] + self.fingers[t], *self.c.hand["limits"])
        return a


def landing(body, runtime, task, obs, estimate):
    """Find the leading pad and horizontal pinch direction in the settling preview."""
    if not obs:
        return None
    c, planner = body.c, runtime.planner
    if isinstance(body, Staged):
        active = body.active.copy()
    else:
        active = np.array([not any(k in c.free for k in ix) for ix in c.hand["flex"]])
    if task["mode"] == "pinch":
        active[2:] = False
    if active.sum() < 2:
        return None
    w = estimate.get("wrap", {})
    load = obs["loads"][1:, 0]
    pri = w.get("primary", 0) - 1
    if pri < 0 or not active[pri]:
        pri = int(np.argmax(np.where(active, load, -1)))
    hold = np.asarray(w.get("hold_N", [0.0, *load])[1:])
    index = np.flatnonzero(active & (np.arange(4) != pri))
    k = int(index[np.argmax(hold[index] + 0.06 * load[index] - 0.07 * abs(index - pri))])
    q = obs["q"]
    x, r, *_ = c.arm.fk(q[:7])
    a, b = patches(runtime.hand, planner.spec, c.hand, pri)
    thumb, nt, _, ts = a.pose(q[7:], r[0])
    finger, nf, _, fs = b.pose(q[7:], r[0])
    side = finger - thumb
    side[2] = 0.0
    if np.linalg.norm(side) < 2.0:
        side = nt - nf
        side[2] = 0.0
    if np.linalg.norm(side) < 1e-6:
        return None
    side /= np.linalg.norm(side)
    along = np.cross(UP, side)
    axis = np.asarray(task["frame"])[:, 0].copy()
    axis[2] = 0.0
    if np.linalg.norm(axis) > 0.5:
        axis /= np.linalg.norm(axis)
        if along @ axis < 0.0:
            axis *= -1
        if along @ axis > 0.65:
            along += 3.0 * axis
            along /= np.linalg.norm(along)
    t, f = x[0] + thumb * 0.001, x[0] + finger * 0.001
    for digit, v in ((0, t), (pri + 1, f)):
        force = obs["loads"][digit]
        if force[0] > 0.4:
            centroid = obs["x"] + force[4:7] / force[0]
            if np.linalg.norm(centroid - v) < 0.032:
                v[:] = centroid
    pivot = (f + t) / 2
    return dict(
        primary=pri,
        assist=k,
        palm=x[0],
        rot=r[0],
        q=q,
        pivot=pivot,
        axis=along,
        side=np.cross(along, UP),
        active=active,
        finger=f,
        thumb=t,
        distal=np.vstack([fs, ts]) * 0.001 + x[0],
        nf=nf,
        nt=nt,
        patch=b,
    )


def change(
    body,
    runtime,
    pc,
    task,
    spec,
    angle=0.0,
    lower=0.0,
    bend=0.0,
    across=0.0,
    reserve=0.0,
    floor=True,
    bias=0.0,
):
    """Angles in degrees, translations in mm and joint displacements in radians."""
    c = body.c
    raw = body.body if isinstance(body, Staged) else body
    leader, helper = spec["primary"], spec["assist"]
    if isinstance(body, Staged):
        cfg = body.motion
    else:
        cfg = PROFILES["guarded"]
    if reserve > 0:
        cfg = replace(
            PROFILES["ring"],
            delay=reserve,
            finger=helper,
            delay_at=int(c.start) + 12,
            close_ticks=25,
            block_ticks=27,
            hook=cfg.hook,
            threshold=0.005,
            stabilize=0.35,
            latch=0.035,
        )
    t = np.arange(len(c.cmd))
    joint = np.asarray(c.hand["flex"][leader])
    extra = np.zeros(c.cmd.shape[1] - 7)
    if bend:
        diff = np.array([-0.42, 1.0]) if len(joint) == 2 else np.array([-0.34, 0.40, 0.60])
        extra[joint] = bend * diff
        extra[joint[0]] += bias
    tilt = Rotation.from_rotvec(np.deg2rad(angle) * spec["axis"]).as_matrix()
    shift = (np.eye(3) - tilt) @ (spec["pivot"] - spec["palm"])
    shift += (across * spec["side"] - lower * UP) * 0.001
    if floor:
        shells = spec["distal"]
        low = ((shells - spec["palm"]) @ tilt[2]).min() + spec["palm"][2] + shift[2]
        shift[2] += min(0.006, max(0.0, min(0.0005, shells[:, 2].min()) - 0.0018 - low))
    seed = c.cmd[[c.grip, c.high], :7].copy()
    pos, orientation, *_ = c.arm.fk(seed)
    goal, rot = pos + shift, tilt @ orientation
    end = c.arm.ik(seed, goal, rot, 19)
    if (
        not np.isfinite(end).all()
        or np.max(abs(end - seed)) > 0.65
        or np.max(c.arm.check(end, goal, rot)[0]) > 0.0015
    ):
        return None
    a = smooth((t - 100.0) / max(50.0, c.start - 110.0))[:, None]
    h = smooth((t - c.grip) / max(1, c.high - c.grip))[:, None]
    arm = a * ((1.0 - h) * (end[0] - seed[0]) + h * (end[1] - seed[1]))
    check = c.cmd[:, :7] + arm
    if np.any(check < c.arm.lo) or np.any(check > c.arm.hi):
        return None
    sweep = c.arm.fk(check[100 : c.high + 1 : 3])[3]
    if np.min(sweep[:, -2, 2]) < c.floor + 0.102 or np.min(sweep[:, -1, 2]) < c.floor + 0.06:
        return None
    d = smooth((t - c.start + 12) / 53.0)[:, None] * extra
    return Staged(Shift(raw, arm, d), runtime.hand, pc, task, cfg)

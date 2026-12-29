"""Closed-loop load compensation for nearby candidate grasps."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .motion import smooth


class PadFrame:
    """Map encoders to a distal link in world space using the calibrated chain."""

    def __init__(self, arm, spec, index):
        self.arm = arm
        self.n = len(spec["home"])
        self.path = []
        self.wrist = np.linalg.inv(arm.tool) @ spec["tool"]
        k = int(index)
        while k >= 0:
            parent, t, j, axis, _ = spec["nodes"][k]
            self.path.append((np.asarray(t), j, np.asarray(axis) if j is not None else None))
            k = parent
        self.path.reverse()

    def pose(self, angles):
        q = np.atleast_2d(angles)
        x, r, *_ = self.arm.fk(q[:, : self.n])
        origin = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        origin[:, :3, 3] = x
        origin[:, :3, :3] = r
        transform = origin @ self.wrist
        for t, j, axis in self.path:
            transform = transform @ t
            if j is not None:
                rot = Rotation.from_rotvec(q[:, self.n + j, None] * axis).as_matrix()
                transform[:, :3, :3] = transform[:, :3, :3] @ rot
        return transform[:, :3, 3], transform[:, :3, :3]


class Load:
    def __init__(self, hand, arm, spec, cal, mode):
        self.hand, self.arm, self.cal, self.mode = hand, arm, cal, mode
        distal = {"XHand": 6, "Shadow": 26, "Wuji": 4}[hand]
        short = 2 if hand == "XHand" else 1
        fingers = spec["tips"][:4] if hand == "Shadow" else spec["tips"][1:]
        self.links = [PadFrame(arm, spec, k) for k in [distal, *[i - short for i in fingers]]]
        self.centers = 0.001 * np.array(
            {
                "XHand": [[0.0, 26.0, 8.0]] + [[10.0, 0.0, 22.0]] * 4,
                "Wuji": [[6.0, 0.0, 16.0]] + [[6.0, 0.0, 15.0]] * 4,
                "Shadow": [[0.0, -8.0, 17.0]] + [[0.0, -7.0, 16.0]] * 4,
            }[hand]
        )
        self.chains = [cal["thumb"], *cal["flex"]]
        self.prev = None
        self.trigger = None
        self.history = []
        self.gain = 0.0
        self.load = []
        self.last_delta = None

    def contact(self, pc, q, k):
        chain = 7 + self.chains[k]
        qs = np.tile(q, (1 + len(chain), 1))
        qs[1 + np.arange(len(chain)), chain] += 0.0002
        p, r = self.links[k].pose(qs)
        center = p[0] + r[0] @ self.centers[k]
        d = pc - center
        ds = np.einsum("ij,ij->i", d, d)
        m = min(8, len(ds))
        idx = np.argpartition(ds, m - 1)[:m]
        # Keep the pressure centre close to the pad. Averages over several
        # samples prevent a single point changing the moment arm.
        offset = np.mean(d[idx], axis=0)
        local = self.centers[k] + r[0].T @ (offset * min(0.75, 0.008 / max(1e-8, np.linalg.norm(offset))))
        target = p + r @ local
        return (float(np.sqrt(ds[idx].mean())), target[0], (target[1:] - target[0]) / 0.0002)

    def setup(self, pc, q, error):
        obs = [self.contact(pc, q, k) for k in range(5)]
        norm = np.array([np.linalg.norm(error[group]) for group in self.chains])
        weights = np.array([max(0.0, 1.0 - m[0] / 0.028) for m in obs])
        weights *= np.clip(norm / 0.045, 0.0, 1.0)
        weights[1:][norm[1:] < 0.010] = 0.0
        if weights[0] < 0.04 or weights[1:].sum() < 0.07:
            return
        weights[1:] /= weights[1:].sum()
        weights[0] = 1.0
        preload = np.zeros_like(error)
        up = np.zeros_like(error)
        for j in range(1, 5):
            if not weights[j]:
                continue
            v = obs[j][1] - obs[0][1]
            v[2] *= 0.2
            size = np.linalg.norm(v)
            if size < 0.008:
                continue
            v /= size
            for k, sign in [(0, 1.0), (j, -1.0)]:
                delta = weights[j] * obs[k][2] / 9.0
                preload[self.chains[k]] += sign * (delta @ v)
                up[self.chains[k]] += 0.5 * delta[:, 2]
        return preload, up

    def step(self, t, pc, q, cmd):
        out = cmd.copy()
        if self.prev is not None and 228 <= t <= 354:
            error = self.prev[7:] - q[7:]
            x, r, *_ = self.arm.fk(q[None, :7])
            local = (pc[::32].astype(float) - x[0]) @ r[0]
            self.history.append(local)
            if len(self.history) >= 5 and local.shape == self.history[-5].shape:
                down = -(local - self.history[-5]) @ r[0, 2]
                strain = max(float(np.median(down)), float(np.quantile(down, 0.85)) * 0.55)
                if t >= 252:
                    self.gain = max(self.gain, float(np.clip((strain - 0.00055) / 0.003, 0.0, 1.0)))
            self.load.append(error)
            if self.trigger is None and t >= 245 and t <= 270 and (t - 245) % 3 == 0:
                obs = self.setup(pc, q, np.median(self.load[-4:], axis=0))
                if obs is not None:
                    self.press, self.up = obs
                    self.trigger = t
        if self.trigger is not None:
            p, z, g, bias = [
                (5.0, 3.0, 0.5, 0.0),
                (10.0, 5.0, 0.5, 0.0),
                (16.0, 8.0, 0.7, 0.0),
                (8.0, 6.0, 0.0, 0.0),
                (10.0, 4.0, 0.4, 0.035),
                (17.0, 6.0, 0.55, 0.055),
            ][self.mode]
            delta = (g + (1.0 - g) * self.gain) * p * self.press
            delta += z * smooth((t - 260) / 24.0) * (0.35 + 0.65 * self.gain) * self.up
            if bias:
                thumb = self.chains[0]
                delta[thumb[-1]] -= bias
                for gs in self.chains[1:]:
                    if np.linalg.norm(delta[gs]) > 0.004:
                        delta[gs[-1]] -= bias * 0.8
                        delta[gs[0]] += bias * 0.35
            mag = smooth((t - self.trigger) / 12.0)
            delta = np.clip(delta * mag, -0.135, 0.135)
            if self.last_delta is not None:
                delta = np.clip(delta, self.last_delta - 0.013, self.last_delta + 0.013)
            self.last_delta = delta.copy()
            out[7:] = np.clip(cmd[7:] + delta, *self.cal["limits"])
        self.prev = out.copy()
        return out


class Variant:
    def __init__(self, controller, pose, fingers, feedback, hand, spec):
        self.base = deepcopy(controller)
        self.c = self.base.c
        self.cmd = self.base.cmd
        self.proposal = self.base.proposal
        self.adjust = pose
        self.fingers = fingers
        self.control = None if feedback < 0 else Load(hand, self.c.arm, spec, self.c.hand, feedback)

    def step(self, t, pc, env, q):
        cmd = self.base.step(t, pc, env, q).copy()
        c = self.c
        if t >= 120:
            phase = smooth((t - c.grip) / max(c.high - c.grip, 1))
            cmd[: c.n] += smooth((t - 120) / 60.0) * (
                (1.0 - phase) * self.adjust[0] + phase * self.adjust[1]
            )
        if t > 185:
            delta = smooth((t - 185) / 55.0) * self.fingers
            cmd[c.n :] = np.clip(cmd[c.n :] + delta, *c.hand["limits"])
        if self.control is not None:
            return self.control.step(t, pc, q, cmd)
        return cmd


def vary(prior, pc, task, u, feedback, hand, spec):
    c = prior.c
    m = np.asarray(task["frame"])
    along = m[:, 0].copy()
    along[2] = 0.0
    if np.linalg.norm(along) < 0.1:
        return
    along /= np.linalg.norm(along)
    up = np.array([0.0, 0.0, 1.0])
    across = np.cross(along, up)
    idx = [c.grip, c.high]
    q = prior.cmd[idx, : c.n]
    x, ref, *_ = c.arm.fk(q)
    # Rotate about a representative material point. Translation stays small
    # enough to retain the current region and the same approach side.
    p = pc @ along
    s = float(np.clip((x[0] @ along - p.min()) / max(np.ptp(p), 1e-6), *task["interval"]))
    mask = abs(p - p.min() - s * np.ptp(p)) < 0.022
    center = (pc[mask] if mask.sum() >= 20 else pc).mean(axis=0, dtype=float)
    rotation = Rotation.from_rotvec(np.deg2rad(5.0 * u[3] * along + 3.0 * u[4] * up)).as_matrix()
    delta = 0.0038 * u[0] * across + 0.0055 * u[1] * along + 0.0035 * u[2] * up
    offset = delta + (rotation - np.eye(3)) @ (x[0] - center)
    desired = x + offset
    target = rotation @ ref
    new = c.arm.ik(q, desired, target, 16)
    if (
        not np.isfinite(new).all()
        or abs(new - q).max() > 0.24
        or c.arm.check(new, desired, target)[0].max() > 0.0014
    ):
        return
    f = np.zeros(len(prior.cmd[0]) - c.n)
    th = c.hand["thumb"]
    f[th[-1]] = 0.12 * u[5] - 0.045
    f[th[0]] = 0.053 * u[6]
    f[th[-2]] += 0.084 * u[7] if hand != "Shadow" else 0.04 * u[7]
    for chain in c.hand["flex"]:
        if chain[0] in getattr(c, "free", []):
            continue
        f[chain[0]] += 0.056 * u[8] + 0.022
        f[chain[-1]] += 0.09 * u[9] - 0.046
    return Variant(prior, new - q, f, feedback, hand, spec)


def proposals(prior, pc, task, hand, spec, cap):
    for mode in (3, 1, -1, 2):
        if mode == -1:
            v = np.zeros(10)
            v[[5, 7, 9]] = [-0.6, 0.5, -0.5]
            ctrl = vary(prior, pc, task, v, -1, hand, spec)
            if ctrl is not None:
                yield ctrl, dict(motion="support")
        else:
            yield (
                Variant(prior, np.zeros((2, 7)), np.zeros(prior.cmd.shape[1] - 7), mode, hand, spec),
                dict(motion="load", mode=mode),
            )
    u = qmc.Halton(10, seed=312701, scramble=True).random(2 * cap) * 2.0 - 1.0
    for j, v in enumerate(u):
        feedback = (-1, 1, -1, 3, 0, -1)[j % 6]
        if j % 3 == 0:
            v[:5] *= 0.38
        ctrl = vary(prior, pc, task, v, feedback, hand, spec)
        if ctrl is not None:
            yield ctrl, dict(motion="shift", mode=feedback, offset=v.tolist())

"""Read-only contact checks on alternative reconstructions of the XYZ observation."""

from copy import deepcopy

import numpy as np

from .contact import sample
from .evidence import engagement
from .disturbance import challenge
from .quality import evaluate


class Monitor:
    """Record contact-only evidence outside the control loop."""

    def __init__(self, stage, score):
        self.stage = stage
        self.score = score
        self.loads = []
        self.bench = []
        self.q = []
        self.minimum = []

    def add(self, x, r, q):
        f, bench = sample(self.stage, x, r, self.score)
        self.loads.append(f)
        self.bench.append(bench)
        self.q.append(q)
        self.minimum.append(float((self.stage.vertices @ r[2]).min() + x[2]))

    def verdict(self, hand, commands, original):
        return evaluate(hand, self.loads, self.bench, self.minimum, self.q, commands, original)

    def arrays(self):
        return dict(
            loads=np.asarray(self.loads),
            table=np.asarray(self.bench),
            q=np.asarray(self.q),
            bottom=np.asarray(self.minimum),
        )


def margins(stage, score, task, x, r):
    import scene

    basis = score.r0.T @ np.asarray(task["frame"])
    contacts = scene.contacts(x, r @ basis, stage.tags)
    location = [s for d, s, f, _ in contacts if d >= 0 and f > 0.05]
    if not location:
        return (-50.0, -50.0, -50.0)
    clearance = 36.0
    if task["region"] == "handle":
        surface = stage.points @ basis
        lo, hi = surface.min(axis=0), surface.max(axis=0)
        lo[0] = score.hi
        links = (stage.links() - x) @ r @ basis
        clearance = float(np.maximum(lo - links, links - hi).max(axis=1).min() * 1000.0)
    return ((min(location) - score.lo) * 1000.0, (score.hi - max(location)) * 1000.0, clearance)


def probe(stage, controller, task, hand, make_score, *, test_load=False):
    """Simulate a full four seconds, including the actual sensor feedback path."""
    c = deepcopy(controller)
    commands, gaps = [], []
    with stage:
        x0, r0, speed = stage.settle(960)
        for _ in range(3):
            if not (speed > 0.2 and x0[2] >= -0.01):
                break
            x0, r0, speed = stage.settle(960)
        if not np.isfinite(speed) or speed > 0.2 or x0[2] < -0.01:
            return {"ok": False, "reason": "reset"}, None
        score, add_hold = make_score(stage, task, x0, r0)
        trace = Monitor(stage, score)
        for t in range(481):
            x, r = stage.state()
            if t == 342 and x[2] - x0[2] < 0.035:
                return {"ok": False, "reason": "no_lift"}, None
            if t >= 360:
                if x[2] - x0[2] < 0.10:
                    return {"ok": False, "reason": "height"}, None
                if not score.region(x, r):
                    return {"ok": False, "reason": "region"}, None
                if t % 12 == 0:
                    gaps.append(margins(stage, score, task, x, r))
                add_hold(x, r, t)
            q = stage.angles()
            trace.add(x, r, q)
            if t == 480:
                break
            cmd = c.step(t, stage.cloud(x, r), None, q) if t else c.cmd[0]
            if not np.isfinite(cmd).all():
                raise ValueError("Nonfinite preview reference")
            commands.append(cmd.copy())
            stage.go(cmd)
        result, samples, clear = score.finish()
        result["wrap"] = trace.verdict(hand, commands, result)
        result["fingers"] = engagement(result["wrap"], trace.loads)
        result["left"], result["right"], result["free"] = np.min(gaps, axis=0).round(3).tolist()
        result["onset"] = getattr(c, "onset", None)
        if test_load and result["wrap"]["ok"]:
            result["load"] = challenge(stage, score)
        return result, (np.asarray(commands), samples, clear)

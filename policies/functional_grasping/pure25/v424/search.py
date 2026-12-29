"""Single-attempt v424 selection with full-hand clearance and load probes."""

import sys
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np
import scene
from motor import Stage as BaseStage
from scipy.stats import qmc

from .contacts import Score, merit
from .motion import Candidate, build, initial, make, recipes
from .shape import apply_mass, reconstruct


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Stage(BaseStage):
    def __init__(self, planner, asset):
        super().__init__(planner.tpl, asset)
        self.vertices = np.asarray(asset["v"], dtype=float)
        self.contact_model = planner.contact_model
        if planner.h == "Shadow" and self.tags["/World/Robot/d26"] == 4:
            # Only preview tags use thumb-first numbering. Never mutate the evaluator template.
            order = {-1: -1, 4: 0, 0: 1, 1: 2, 2: 3, 3: 4}
            self.tags = {path: order[digit] for path, digit in self.tags.items()}
        self.part_count = len(asset["parts"])
        names = {obj.GetName() for obj in self.stage.GetPrimAtPath("/World").GetChildren()}
        require(
            names == {"Robot", "bench0", "Target", "scene", "solid", "rubber"}, "unexpected world actors"
        )
        colliders = self.stage.GetPrimAtPath("/World/Target").GetChildren()
        require(len(colliders) == self.part_count > 0, "asset shape count")

    def __enter__(self):
        super().__enter__()
        try:
            body = self.view.create_rigid_body_view("/World/Target")
            require(
                body.count == 1 and body.max_shapes == self.part_count,
                f"incomplete PhysX target ({body.count} actors, {body.max_shapes}/{self.part_count} shapes)",
            )
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise


def preview(scene, ctrl, task):
    control = deepcopy(ctrl)
    first = None
    commands = []
    with scene:
        x, r, speed = scene.settle(960)
        if speed > 0.2 or x[2] < -0.01:
            return dict(ok=False, reason="reset"), None
        scorer = Score(scene, task, x, r)
        for t in range(481):
            y, rot = scene.state()
            if t == 342 and y[2] - x[2] < 0.035:
                return dict(ok=False, reason="lift"), None
            if t >= 360:
                if y[2] - x[2] < 0.1:
                    return dict(ok=False, reason="height"), None
                # A required contact lost in any hold frame invalidates the preview.
                if not scorer.region(y, rot):
                    return dict(ok=False, reason="region"), None
                if t > 360 and np.linalg.norm(y - first) >= 0.015:
                    return dict(ok=False, reason="slip"), None
                if t == 360:
                    first = y
                scorer.add(y, rot)
            if t == 480:
                break
            cmd = control.step(t, scene.cloud(y, rot), None, scene.angles()) if t else control.cmd[0]
            if not np.isfinite(cmd).all():
                raise ValueError("nonfinite preview")
            commands.append(cmd.copy())
            scene.go(cmd)
        m, v, clear = scorer.finish()
        return m, (np.asarray(commands), v, clear)


def stream(planner, pc, task, q, level):
    HAND = planner.h
    bank = initial()[HAND]
    if level == 413:
        for i, item in enumerate(bank):
            yield i, make(planner, pc, task, q, Candidate(**item), i, 0.0)
        for spec in recipes(HAND, bank, task, dict(count=24)):
            yield 160 + spec["j"], build(planner, spec, pc, task, q)
        return
    if level == 414:
        points = qmc.Halton(10, scramble=True, seed=41427).random(80)
        for j, u in enumerate(points):
            start = Candidate(**bank[(j * 5 + 3) % len(bank)])
            a = replace(
                start,
                dx=start.dx * 0.45 + 12.0 * (u[2] - 0.5),
                dy=start.dy * 0.5 + 15.0 * (u[3] - 0.5),
                dz=-7.0 + 8.0 * u[4],
                advance=int(u[5] * 18) - 9,
                pitch=12.0 * (u[1] - 0.5),
                bend=(u[6] - 0.38) * 0.2,
                oppose=(u[8] - 0.5) * 0.20,
                extension=(0.065 if HAND == "XHand" else 0.19) * u[7],
                offset=0.12 * (u[9] - 0.5),
                seat=0.08,
            )
            yield (
                400 + j,
                make(
                    planner,
                    pc,
                    task,
                    q,
                    a,
                    j % 6,
                    0.045,
                    deg=(u[0] - 0.5) * 30.0,
                    spread=0.11 + 0.13 * u[1],
                ),
            )
        return
    from itertools import islice

    from .tripod import build as posture
    from .tripod import proposals

    for i, p in enumerate(islice(proposals(pc, task, HAND), 80)):
        yield 800 + i, posture(planner, pc, task, q, p)


def select(planner, pc, task, q, budget, log):
    frame = np.asarray(task["frame"])
    counts = {}
    # The legacy log indexes attempted candidates. Selection IDs also encode the proposal family.
    for level in (413, 414, 415):
        limit = min(budget - len(log), {413: 40, 414: 36, 415: 36}[level])
        if limit <= 0:
            break
        obj = planner.reconstruct(pc, frame, 13 if level == 413 else 16 if level == 414 else 9)
        scene = Stage(planner, obj)
        trials = 0
        good = []
        try:
            for idx, ctrl in stream(planner, pc, task, q, level):
                if ctrl is None:
                    continue
                m, trace = preview(scene, ctrl, task)
                trials += 1
                log.append([len(log), round(merit(m), 3), [len(trace[1])] if m["ok"] else []])
                if m["ok"]:
                    good.append((merit(m), idx, ctrl, trace, m))
                if len(good) >= 3 or trials >= limit:
                    break
                if good and good[-1][4]["all_pad"] >= 0.72 and good[-1][4]["all_tip"] < 0.10:
                    break
        finally:
            scene.close()
        counts[str(level)] = trials
        if good:
            val, idx, ctrl, trace, m = max(good, key=lambda t: t[0])
            return (
                ctrl,
                dict(
                    needed=level,
                    selected=idx,
                    preview=digest(trace[0]),
                    trials=counts,
                    pad=m["all_pad"],
                    tip=m["all_tip"],
                    value=round(val, 3),
                ),
                trace,
            )
    return None, dict(needed=415, trials=counts), None


def quality_margin(stage, score, x, r):
    """Extent of the preview contacts inside the grounded interval, in mm."""
    data = scene.contacts(x, np.column_stack([r @ score.axis, r[:, 1:]]), stage.tags)
    where = np.asarray([a for d, a, f, _ in data if f > 0.05 and d >= 0])
    if not len(where):
        return -50.0, -50.0
    return float(1000 * (where.min() - score.lo)), float(1000 * (score.hi - where.max()))


def probe(stage, ctrl, task):
    c = deepcopy(ctrl)
    slack = []
    approach = []
    with stage:
        origin, initial, speed = stage.settle(960)
        if speed > 0.2 or origin[2] < -0.01:
            return dict(ok=False, reason="reset")
        score = Score(stage, task, origin, initial)
        for tick in range(481):
            x, r = stage.state()
            dz = x[2] - origin[2]
            if tick == 319 and dz < 0.017:
                return dict(ok=False, reason="drop")
            if tick >= 360:
                if dz < 0.1:
                    return dict(ok=False, reason="height")
                if not score.region(x, r):
                    return dict(ok=False, reason="region")
                if tick % 12 == 0:
                    slack.append(quality_margin(stage, score, x, r))
                    if task["region"] == "handle":
                        # Sweep a prism over the estimated working end in the object frame.
                        basis = initial.T @ np.asarray(task["frame"])
                        if not approach:
                            pc = stage.points @ basis
                            lo = pc.min(0)
                            hi = pc.max(0)
                            lo[0] = score.hi
                        roots = (stage.links() - x) @ r @ basis
                        approach.append(float(np.maximum(lo - roots, roots - hi).max(1).min() * 1000))
                score.add(x, r)
            if tick == 480:
                break
            cmd = c.step(tick, stage.cloud(x, r), None, stage.angles()) if tick else c.cmd[0]
            if not np.isfinite(cmd).all():
                raise ValueError("nonfinite preview")
            stage.go(cmd)
        m = score.finish()[0]
        left, right = np.min(slack, axis=0)
        m.update(
            left=round(float(left), 3),
            right=round(float(right), 3),
            free=round(min(approach, default=36.0), 3),
        )
        return m


def risk(m, task):
    if not m["ok"]:
        return True
    if task["region"] == "handle":
        return m["free"] < 10.0 or m["right"] < 9.0
    return min(m["left"], m["right"]) < 5.0


def rank(m, task):
    if not m["ok"]:
        return -200.0

    def gap(a):
        return min(0.0, a)

    value = merit(m)
    if task["region"] == "handle":
        value += 4.0 * gap(m["right"] - 11.0) + 4.5 * gap(m["free"] - 13.0)
    else:
        value += 5.0 * gap(min(m["left"], m["right"]) - 7.0)
    return value


def choices(planner, pc, task, q, raw):
    HAND, spec = planner.h, planner.spec
    from itertools import islice

    from .load import proposals
    from .tripod import build
    from .tripod import proposals as tripod

    bank = initial()[HAND]
    gen = qmc.Halton(10, seed=41821, scramble=True).random(40)

    def width():
        for j, u in enumerate(gen):
            a = Candidate(**bank[(j * 7 + 2) % len(bank)])
            a = replace(
                a,
                dx=9.0 * (u[0] - 0.5),
                dy=12.0 * (u[1] - 0.5),
                dz=-9.0 + 10.0 * u[2],
                pitch=14.0 * (u[3] - 0.5),
                advance=int(16 * u[4]) - 8,
                bend=0.18 * (u[5] - 0.4),
                extension=(0.10 if HAND == "XHand" else 0.26) * u[6],
                oppose=0.17 * (u[7] - 0.5),
                offset=0.10 * (u[8] - 0.5) - (0.048 if task["region"] == "handle" else 0.0),
                seat=0.045 + 0.09 * u[9],
            )
            obj = make(planner, pc, task, q, a, j % 4, 0.042, deg=(u[2] - 0.5) * 20.0, spread=0.18 * u[1])
            if obj is not None:
                yield obj

    def opp():
        for img in islice(tripod(pc, task, HAND), 45):
            c = build(planner, pc, task, q, img)
            if c is not None:
                yield c

    def nearby():
        for c, d in proposals(raw, pc, task, HAND, spec, 25):
            yield c

    def library():
        for i, c in stream(planner, pc, task, q, 413):
            if c is not None:
                yield c

    sources = [nearby(), width(), library(), opp()]
    for j in range(14):
        for k in (0, 1, 2, 3):
            obj = next(sources[k], None)
            if obj is not None:
                yield k, obj


def improve(planner, pc, task, q, raw, limit):
    frame = np.asarray(task["frame"])
    stages = []
    report = []
    seen = []

    def run(k, c):
        m = probe(stages[k], c, task)
        report.append([k, m.get("reason", "valid" if m["ok"] else "unstable")])
        return m

    def result(opt, info):
        return opt, dict(**info, trials=len(report), assessments=report, anchors=seen)

    try:
        for obj in (
            apply_mass(reconstruct(pc, frame, 18, 0.0018), 0.495),
            planner.reconstruct(pc, frame, 13),
        ):
            stages.append(Stage(planner, obj))
        for k in (0, 1):
            seen.append(run(k, raw))
        key = sum(m["ok"] for m in seen)
        if key == 2 and not any(risk(m, task) or m["all_tip"] > 0.73 for m in seen):
            return result(raw, dict(changed=False, reason="strong"))
        value = sum(rank(m, task) for m in seen) / 2.0
        best = None
        for i, (style, ctrl) in enumerate(choices(planner, pc, task, q, raw)):
            if len(report) > limit - 2:
                break
            a = run(0, ctrl)
            if not a["ok"]:
                continue
            b = run(1, ctrl)
            if not b["ok"]:
                continue
            score = 0.6 * min(rank(a, task), rank(b, task)) + 0.4 * max(rank(a, task), rank(b, task))
            if score < value + 12.0 or any(risk(m, task) for m in (a, b)):
                continue
            if best is None or score > best[0]:
                best = (
                    score,
                    ctrl,
                    dict(
                        changed=True,
                        style=style,
                        choice=i,
                        old=round(value, 2),
                        value=round(score, 2),
                        alternative=[a, b],
                    ),
                )
            if min(a["all_pad"], b["all_pad"]) > 0.36 and max(a["all_tip"], b["all_tip"]) < 0.62:
                break
        if best:
            return result(best[1], best[2])
        return result(raw, dict(changed=False, reason="retain"))
    finally:
        for s in stages:
            s.close()


def choose(planner, pc, task, q, budget):
    log = []
    ctrl, selection, trace = select(planner, pc, task, q, budget, log)
    available = min(budget - len(log), 104 - sum(n for k, n in selection["trials"].items() if k != "413"))
    extension = dict(changed=False, trials=0, reason="no_change")
    if ctrl is not None and available >= 5:
        candidate, extension = improve(planner, pc, task, q, ctrl, min(20, available))
        if extension["changed"]:
            proxy = Stage(planner, planner.reconstruct(pc, np.asarray(task["frame"]), 13))
            try:
                metrics, trace = preview(proxy, candidate, task)
                require(metrics["ok"] and trace is not None, "reconstructed action changed")
            finally:
                proxy.close()
            ctrl = candidate
    return ctrl, dict(selection, extension=extension), trace, log

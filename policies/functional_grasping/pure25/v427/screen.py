"""Additional preflight checks on two independently reconstructed point clouds.

The stage here is always an observation-derived proxy. No code in the controller
sees these readings while moving. The real-scene judge remains independent.
"""

from copy import deepcopy
from . import pressure

import numpy as np

from v426.disturbance import challenge
from v426.evidence import after_separation, engagement
from v426.quality import FLEX
from v426.preview import Monitor, margins
from v426.search import protected


def tips(hand, spec):
    ids = {}
    joints = {chain[-1]: i + 1 for i, chain in enumerate(FLEX[hand])}
    for n, (parent, _, joint, _, mesh) in enumerate(spec["nodes"]):
        if joint in joints:
            ids[n] = joints[joint]
        elif joint is None and parent in ids:
            ids[n] = ids[parent]
    if set(ids.values()) != {1, 2, 3, 4}:
        raise ValueError("missing distal phalanx")
    return {f"/World/Robot/d{n}": v for n, v in ids.items()}


def support(stage, x, r, score, fingers, events=None):
    """Per-digit upward loads and strongest contact inclination on a distal link."""
    import scene

    headers, data = scene.sim.get_contact_report()
    values = np.zeros((4, 3))
    for header in headers:
        if not header.num_contact_data:
            continue
        a, b = scene.path(header.actor0), scene.path(header.actor1)
        if scene.target in (a, b):
            other = b if a == scene.target else a
            j = fingers.get(other)
            if not j:
                continue
            if stage.tags.get(other) != j:
                raise ValueError("invalid contact link")
        else:
            continue
        start = header.contact_data_offset
        for k in range(start, start + header.num_contact_data):
            c = data[k]
            normal = np.array(list(c.normal))
            load = abs(normal @ list(c.impulse)) / scene.DT
            if load < 0.35:
                continue
            point = np.array(list(c.position))
            along = (point - x) @ (r @ score.axis)
            if not score.lo <= along <= score.hi:
                continue
            z = normal[2] * (1 if a == scene.target else -1)
            row = values[j - 1]
            if z >= 0.15:
                if events is not None:
                    events.append((j, other, scene.read(other), x.copy(), r.copy(), point))
                row[0] += z * load
                row[1] = max(z, row[1])
            row[2] += load
    return values


def run4(value):
    value = np.asarray(value)
    if len(value) < 4:
        return 0.0
    return float(np.lib.stride_tricks.sliding_window_view(value, 4).min(1).max())


def evaluate(trace, hands, result, hand, commands, observations, geometry):
    from .projection import score

    wrap = result["wrap"]
    if "off" not in wrap:
        return {}
    t, j = wrap["off"], wrap["primary"]
    after = after_separation(hand, wrap, trace.loads, trace.q, commands)
    history = np.asarray(trace.loads)
    force = history[:, :, 0]
    window = slice(t - 22, t)
    f = history[window]
    vectors = f[:, :, 1:4]
    normals = vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)
    opposite = np.sum(normals[:, 0] * normals[:, j], axis=1) < -0.2
    held = (f[:, 0, 0] >= 0.35) & (f[:, j, 0] >= 0.35)
    rest = (np.asarray(trace.bench[window]) >= 0.10) & (np.asarray(trace.minimum[window]) < 0.003)
    active = opposite & held & rest
    digit = hands[window, j - 1]
    net = f[:, j, 3]
    good = active & (net >= 0.35) & (digit[:, 0] > 0.0)
    timing = {}
    later = []
    for k in after["new"]:
        bearing = (force[t:, k] >= 0.40) & (force[t:, k] >= 0.07 * force[t:, 1:].sum(1))
        indices = np.flatnonzero(np.convolve(bearing, np.ones(4), "valid") >= 4)
        if len(indices) and indices[0] > 0:
            later.append(k)
            timing[str(k)] = int(indices[0])
    return dict(
        primary=j,
        off=t,
        desk=run4(active) > 0,
        z=round(run4(good * digit[:, 1]), 5),
        load=round(run4(good * np.minimum(net, digit[:, 0])), 4),
        seat=round(run4(np.where(active, net, -100)), 4),
        vertical=round(float(np.median(normals[:, j, 2])), 5),
        peak=round(float(force.max()), 4),
        peak4=round(run4(force.max(1)), 4),
        geometry=score(geometry, observations, j, t, good) if later else 0,
        onset=timing,
        later=later,
        fresh=sorted(set(later) & set(after["fresh"])),
    )


def probe(runtime, stage, body, task, fingers, *, base=False, geometry=None):
    """Return object and hand motion only from the reconstruction, including failures."""
    ctrl = deepcopy(body)
    hand = runtime.hand
    gaps, commands = [], []
    hands = np.zeros((481, 4, 3))
    observation = None
    records = {}
    impacts = []
    with stage:
        for _ in range(4):
            x0, r0, speed = stage.settle(960)
            if not (speed > 0.2 and x0[2] >= -0.01):
                break
        if not np.isfinite(speed) or speed > 0.2 or x0[2] < -0.01:
            return dict(ok=False, reason="reset"), observation
        score, add = runtime.score(stage, task, x0, r0)
        trace = Monitor(stage, score)
        for t in range(481):
            x, r = stage.state()
            if t == 342 and x[2] - x0[2] < 0.035:
                return dict(ok=False, reason="lift"), observation
            if t >= 360:
                if x[2] - x0[2] < 0.1 or not score.region(x, r):
                    return dict(ok=False, reason="hold"), observation
                if t % 12 == 0:
                    gaps.append(margins(stage, score, task, x, r))
                add(x, r, t)
            q = stage.angles()
            trace.add(x, r, q)
            if 100 <= t < 356:
                events = [] if geometry and trace.bench[-1] >= 0.10 and t >= 165 else None
                hands[t] = support(stage, x, r, score, fingers, events)
                if events:
                    records[t] = events
            if base and t == ctrl.c.grip:
                observation = dict(q=q, commands=commands, loads=np.median(trace.loads[-5:], axis=0), x=x)
            if t == 480:
                break
            cmd = ctrl.step(t, stage.cloud(x, r), None, q) if t else ctrl.cmd[0]
            if not np.isfinite(cmd).all():
                raise ValueError("invalid joint target")
            commands.append(cmd.copy())
            impacts.extend(pressure.step(stage, cmd))
        result, _, _ = score.finish()
        result["wrap"] = trace.verdict(hand, commands, result)
        result["fingers"] = engagement(result["wrap"], trace.loads)
        result["onset"] = getattr(ctrl, "onset", None)
        result["left"], result["right"], result["free"] = np.min(gaps, 0).round(3).tolist()
        result["extra"] = evaluate(trace, hands, result, hand, commands, records, geometry)
        if result["extra"]:
            result["extra"].update(pressure.stats(impacts))
        if result["wrap"]["ok"] and result["ok"] and protected(result, task):
            result["load"] = challenge(stage, score)
        return result, observation

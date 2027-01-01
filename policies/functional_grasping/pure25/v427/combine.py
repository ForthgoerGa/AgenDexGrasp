"""Diverse search over seated parent grasps and independent tripod proposals."""

from itertools import islice

from v426.runtime import Runtime
from v426.staged import Staged
from v426.search import PROFILES

from .screen import tips, probe
from .search import classify, eligible, models
from .clearance import compensate
from .seat import change, landing
from .tripod import candidates


def refinements(body, runtime, pc, task, obs, base):
    if body is None or obs is None:
        return
    spec = landing(body, runtime, task, obs, base[0])
    if spec is None:
        return
    stage = body if isinstance(body, Staged) else Staged(body, runtime.hand, pc, task, PROFILES["guarded"])
    hand = runtime.planner.spec
    risk = max([x.get("extra", {}).get("bench", 0.0) for x in base])
    if risk > 5.0 or any(not m["ok"] for m in base):
        for j, (aim, late, gain, dz) in enumerate(
            [(2.0, 1.0, 1.0, 0.0), (3.6, 0.85, 1.0, 0.8), (0.8, 0.56, 0.76, 0.0), (2.0, 1.0, 1.0, 2.0)]
        ):
            x = compensate(
                stage, hand, commands=obs["commands"], raise_mm=aim, late=late, gain=gain, settle=dz
            )
            if x is not None:
                yield f"clear{j}", x
    reserve = 0.0 if base[0].get("extra", {}).get("later") else 0.2
    for j, (angle, lower, bend, delay, across, dz, clear) in enumerate(
        [
            (11, 3.5, 0.32, 0.20, 0, 0, 1.2),
            (0, 5, 0.27, 0.20, 0, 0, 2.3),
            (12, 1, 0.0, reserve, 0, 0, 2.2),
            (18, 1, 0.0, 0.18, 0, 0, 2.4),
            (3, 2.0, 0.28, 0.25, 0, 1.0, 2.2),
            (0, 0.0, 0.0, 0.20, 0, 0.0, 3.0),
            (7, 2.0, 0.32, 0.25, -1.8, 1.0, 2.0),
            (10, 2.0, -0.13, 0.21, 1.2, 0.0, 1.7),
            (0, 4.0, 0.0, reserve, 0, 0.4, 1.0),
            (20, -1.0, 0.32, 0.17, 0, 1.0, 2.8),
            (0, 1.0, 0.41, 0.17, 0, 0.3, 2.3),
            (4, 1.0, 0.24, reserve, 0, 2.0, 1.6),
            (-6, 3.0, 0.38, 0.24, 0, 0, 2.2),
            (9, 3.0, 0.27, 0.19, 1.7, 0, 2.0),
        ]
    ):
        x = change(
            body,
            runtime,
            pc,
            task,
            spec,
            angle=angle,
            lower=lower,
            bend=bend,
            reserve=delay,
            across=across,
            bias=0.02 if j == 0 else 0.0,
        )
        if x is None:
            continue
        if risk <= 5.0 and j < 3:
            yield f"raw{j}", x
        z = compensate(x, hand, commands=obs["commands"], raise_mm=clear, late=0.90, settle=dz)
        if z is not None:
            yield f"arc{j}", z
        elif risk > 5.0 or j >= 3:
            yield f"turn{j}", x


def mix(near, tripods, pads):
    """Check the parent neighborhood first, then vary thumb placement and pitch."""
    yield from islice(near, 5)
    yield from islice(tripods, 8)
    yield from islice(pads, 8)
    yield from islice(near, 3)
    yield from islice(tripods, 6)
    yield from islice(pads, 5)
    yield from near
    yield from tripods
    yield from pads


def search(policy, pc, q, task, body, parent, limit=40):
    runtime = Runtime(policy, selection=parent["selection"])
    fingers = tips(runtime.hand, policy.spec)
    journal = []
    calls = 0
    with models(runtime, pc, task) as stages:

        def consider(name, candidate, base=False):
            nonlocal calls
            pair = []
            observation = None
            for stage, geometry in stages:
                m, obs = probe(runtime, stage, candidate, task, fingers, base=base, geometry=geometry)
                calls += 1
                if observation is None and obs is not None:
                    observation = obs
                pair.append(m)
                if not base and not eligible(m, task):
                    break
            rank = classify(pair, task)
            journal.append(dict(name=name, rank=rank, pair=pair))
            return rank, observation

        if body is None:
            initial, obs = dict(level=0), None
            journal.append(dict(name="none", rank=initial, pair=[]))
        else:
            initial, obs = consider("original", body, True)
        best, choice, pick = initial, body, 0
        base = journal[0]["pair"]
        near = refinements(body, runtime, pc, task, obs, base)
        tripods = candidates(policy, pc, task, q, limit=20)
        pads = candidates(policy, pc, task, q, limit=18, flat=True)
        if initial["level"] < 5:
            for name, candidate in mix(near, tripods, pads):
                if calls + 2 > limit:
                    break
                rank, _ = consider(name, candidate)
                if not rank["level"]:
                    continue
                # Prefer the original if only a side clamp is predicted and
                # there is no evidence of a high impact.
                if rank["level"] == 1 and body is not None:
                    if not rank["calm"] or (
                        all(x["ok"] for x in base)
                        and all(x.get("extra", {}).get("bench", 0.0) <= 18.0 for x in base)
                    ):
                        continue
                if (rank["level"], rank["score"]) > (best["level"], best.get("score", -1)):
                    best, choice, pick = rank, candidate, len(journal) - 1
                if best["level"] == 5 and (best["fresh"] or calls >= 20):
                    break
    return choice, dict(
        checks=journal, calls=calls, picked=pick, rank=best, name=journal[pick]["name"], changed=bool(pick)
    )

"""Search only the parent observation space. A failed screen retains the parent."""

from contextlib import contextmanager
import numpy as np

from v426.search import robust, protected, pair_score, low_motion
from .instrument import report_hand
from .projection import Geometry


@contextmanager
def models(runtime, pc, task):
    frame = np.asarray(task["frame"])
    env = []
    try:
        for asset in [runtime.light(pc, frame, runtime.light_bins), runtime.heavy(pc, frame)]:
            stage = runtime.stage(asset)
            env.append((stage, Geometry(runtime.planner.spec, asset)))
            report_hand(stage)
        yield env
    finally:
        for stage, _ in env:
            stage.close()


def controlled(x):
    return bool(
        x
        and x["bench"] <= 18.0
        and x["bench4"] <= 8.0
        and x["impulse"] <= 1.9
        and x["peak4"] <= 48.0
        and x["peak"] <= 90.0
    )


def eligible(m, task):
    x = m.get("extra")
    return (
        m["ok"]
        and m["wrap"]["ok"]
        and m.get("load", {}).get("ok")
        and protected(m, task)
        and m.get("onset") is not None
        and m["turn_deg"] < 8.0
        and m["drift_mm"] < 9.0
        and controlled(x)
        and x["desk"]
        and bool(x["later"])
    )


def classify(pair, task):
    if len(pair) != 2 or not robust(pair, task) or not all(eligible(m, task) for m in pair):
        return dict(level=0)
    a, b = (m["extra"] for m in pair)
    same = sorted(set(a["later"]) & set(b["later"]))
    if not same or a["primary"] != b["primary"]:
        return dict(level=0)
    fresh = sorted(set(a["fresh"]) & set(b["fresh"]))
    both = sum(x["geometry"] == 4 for x in [a, b])
    upward = sum(x["z"] > 0.0 for x in [a, b])
    lvl = 5 if both == 2 else 4 if both and upward == 2 else 3 if both else 2 if upward == 2 else 1
    quality = pair_score(pair, task, "shift")
    value = (
        quality
        + 45.0 * bool(fresh)
        + 90.0 * min(a["z"], b["z"])
        + 26.0 * max(a["z"], b["z"])
        - 3.0 * max(a["bench4"], b["bench4"])
        - 1.7 * max(a["bench"], b["bench"])
        - 5.0 * max(a["impulse"], b["impulse"])
        + 10.0 * low_motion(pair)
    )
    return dict(
        level=lvl,
        score=round(value, 3),
        same=same,
        fresh=fresh,
        primary=a["primary"],
        under=both,
        upward=upward,
        calm=low_motion(pair),
        clear=all(x["bench"] <= 5.0 and x["impulse"] <= 0.30 for x in (a, b)),
    )

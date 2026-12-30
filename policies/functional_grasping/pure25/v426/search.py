"""Search for a load-bearing handover under two point-cloud reconstructions."""

from dataclasses import asdict, replace

import numpy as np
from itertools import islice

from .preview import probe
from .staged import Staged, Motion


# Each variant starts from the same approach. A fixed finger is numbered
# 0..3 from index to little. A negative value delegates the choice to the
# measured tracking error. The search never receives the object's real mass.
PROFILES = {
    "curl": Motion(
        squeeze=0.46,
        curl=0.012,
        assist=0.024,
        track=0.24,
        couple=0.61,
        target=0.030,
        companion=0.17,
        threshold=0.005,
        hook=0.41,
        redistribute=0.054,
    ),
    "deep": Motion(
        delay=0.40,
        unload=0.041,
        squeeze=0.36,
        curl=0.016,
        assist=0.008,
        track=0.27,
        couple=0.50,
        target=0.068,
        hook=0.41,
        delay_at=250,
        redistribute=0.038,
    ),
    "side": Motion(
        delay=0.15,
        delay_at=219,
        finger=2,
        squeeze=0.29,
        curl=0.016,
        assist=0.007,
        track=0.23,
        threshold=0.004,
        close_ticks=19,
        couple=0.44,
        target=0.04,
        hook=0.31,
        companion=0.12,
        stabilize=0.45,
        latch=0.06,
    ),
    "angle": Motion(
        delay=0.30,
        delay_at=219,
        block_ticks=25,
        finger=0,
        squeeze=0.30,
        curl=0.018,
        assist=0.010,
        track=0.23,
        threshold=0.004,
        close_ticks=24,
        hook=0.29,
        couple=0.47,
        target=0.040,
    ),
    "reserve": Motion(delay=0.075, squeeze=0.21, curl=0.039),
    "ring": Motion(
        delay=0.15,
        delay_at=219,
        finger=2,
        squeeze=0.29,
        curl=0.016,
        assist=0.007,
        track=0.23,
        threshold=0.004,
        close_ticks=19,
        couple=0.44,
        target=0.04,
        hook=0.31,
    ),
    "index": Motion(
        delay=0.16,
        delay_at=214,
        finger=0,
        squeeze=0.27,
        curl=0.021,
        assist=0.007,
        track=0.22,
        threshold=0.004,
        close_ticks=19,
    ),
    "yield": Motion(delay=-0.065, squeeze=0.24, curl=0.042),
    "late": Motion(delay=0.046, squeeze=0.28, curl=0.034, assist=0.016, delay_at=252, recover=True),
    "cradle": Motion(squeeze=0.18, curl=0.018, assist=0.014, track=0.16, companion=0.14, hook=0.32),
    "balanced": Motion(squeeze=0.30, curl=0.015, assist=0.007, track=0.19, couple=0.42, target=0.035),
    "bent": Motion(
        squeeze=0.42, curl=0.019, assist=0.012, track=0.29, couple=0.53, target=0.046, hook=0.31
    ),
    "guarded": Motion(
        delay=0.4,
        unload=0.041,
        squeeze=0.36,
        curl=0.016,
        assist=0.008,
        track=0.27,
        couple=0.50,
        target=0.039,
        hook=0.32,
        delay_at=250,
    ),
    "brace": Motion(
        squeeze=0.25,
        curl=0.012,
        assist=0.004,
        track=0.24,
        couple=0.36,
        target=0.030,
        companion=0.17,
        threshold=0.012,
    ),
    "pin": Motion(squeeze=0.46, curl=0.009, assist=0.002, couple=0.58),
    "middle": Motion(
        delay=0.15,
        delay_at=214,
        finger=1,
        squeeze=0.23,
        curl=0.025,
        assist=0.008,
        track=0.18,
        threshold=0.004,
        close_ticks=19,
    ),
    "transfer": Motion(
        delay=0.14,
        delay_at=245,
        squeeze=0.34,
        curl=0.022,
        assist=0.012,
        track=0.27,
        threshold=0.004,
        close_ticks=21,
        couple=0.44,
        target=0.046,
        hook=0.32,
        keep=0.012,
    ),
    "catch": Motion(
        delay=0.12,
        delay_at=246,
        squeeze=0.26,
        curl=0.028,
        assist=0.011,
        track=0.21,
        threshold=0.004,
        close_ticks=20,
        companion=0.16,
        hook=0.32,
    ),
}


def protected(m, task):
    if task["region"] == "handle":
        return m["right"] >= 8.0 and m["free"] >= 9.0
    return min(m["left"], m["right"]) >= 4.0


def secure(pair, task):
    return len(pair) == 2 and all(
        m["ok"]
        and m["wrap"]["ok"]
        and protected(m, task)
        and m["onset"] is not None
        and m["drift_mm"] < 9.0
        and m["turn_deg"] < 8.0
        for m in pair
    )


def robust(pair, task):
    return secure(pair, task) and all(m.get("load", {}).get("ok") for m in pair)


def joined(pair):
    return len(pair) == 2 and all(m.get("wrap", {}).get("recruited") for m in pair)


def sustained_new(pair):
    """A common new digit in the two previews, with real joint displacement."""
    if not joined(pair):
        return False
    candidates = set(pair[0]["wrap"]["recruited"]) & set(pair[1]["wrap"]["recruited"])
    return any(min(m["wrap"]["measured_rad"][j - 1] for m in pair) >= 0.09 for j in candidates)


def common_fresh(pair):
    """Finger with no prior load above threshold on either reconstruction."""
    if len(pair) != 2:
        return False
    first, second = (set(m.get("fingers", {}).get("first_contact", ())) for m in pair)
    return bool(first.intersection(second))


def handover(hand, task, log):
    """Select a companion from reconstructed contacts, before physical execution."""
    ratings = np.zeros(4)
    n = 0
    for m in log[0]["preview"]:
        wrap = m.get("wrap", {})
        if "hold_N" not in wrap:
            continue
        n += 1
        lead = wrap["primary"] - 1
        forces = np.asarray(wrap["hold_N"][1:])
        duty = np.asarray(wrap["duty"])
        score = np.minimum(7.0, forces) + 3.0 * duty
        score[lead] *= 0.14
        if task["mode"] == "pinch":
            score[2:] = 0.0
        ratings += score
    if not n or ratings.max() < 0.6:
        return PROFILES["catch" if hand != "XHand" else "index"]
    k = int(np.argmax(ratings))
    if n >= 2 and ratings[k] >= 7.0 and task["mode"] == "wrap":
        # A longer, lower-speed swing when both models show room to engage.
        motion = PROFILES["ring"]
        return replace(
            motion,
            finger=k,
            delay=0.30,
            delay_at=211,
            block_ticks=30,
            close_ticks=27,
            hook=0.0 if hand == "XHand" else motion.hook,
        )
    motion = PROFILES["ring" if hand != "XHand" else "index"]
    return replace(motion, finger=k)


def quality(m, task):
    if not m["ok"]:
        return -230.0
    wrap = m["wrap"]
    checks = wrap["checks"]
    if task["region"] == "handle":
        exposure = 2.5 * min(0.0, m["right"] - 9.0) + 3.0 * min(0.0, m["free"] - 10.0)
    else:
        exposure = 3.0 * min(0.0, min(m["left"], m["right"]) - 5.0)
    force = wrap.get("hold_N", [0.0])[0]
    test = m.get("load", {})
    return float(
        56.0 * wrap["ok"]
        + 23.0 * bool(wrap.get("recruited"))
        + 12.0 * checks["table_hook"]
        + 15.0 * checks["distributed"]
        + 17.0 * checks["tighten"]
        + 22.0 * wrap.get("second_share", 0.0)
        + 4.0 * wrap.get("fingers", 0)
        + 17.0 * m["all_pad"]
        + 10.0 * m["finger_pad"]
        - 14.0 * m["all_tip"]
        + 0.26 * min(55.0, min(m["min_rise_mm"], m["bottom_mm"]) - 100.0)
        + 26.0 * test.get("ok", False)
        - 1.2 * test.get("drift_mm", 0.0)
        - 1.7 * test.get("turn_deg", 0.0)
        - 2.8 * m["drift_mm"]
        - 2.1 * m["turn_deg"]
        - 1.8 * max(0.0, force - 30.0)
        + exposure
    )


def pair_score(pair, task, name):
    """Tie breaker within each load-verification class.

    Prefer two valid holds, secondary motion and pressure from the same
    digit, pad contact, and little slip under load. Weight the worse model
    more heavily. This score is never the execution verdict.
    """
    values = [quality(m, task) for m in pair]
    both = all(m["ok"] for m in pair)
    score = 0.64 * min(values) + 0.36 * max(values) + 95.0 * both
    score += (
        75.0 * secure(pair, task)
        + 58.0 * robust(pair, task)
        + 57.0 * joined(pair)
        + 33.0 * sustained_new(pair)
    )
    score += 23.0 * common_fresh(pair)
    if both and any(m.get("wrap", {}).get("recruited") for m in pair):
        score += 12.0
    if not both and name in ("pin", "brace", "cradle", "guarded"):
        score += 34.0
    if name in ("cradle", "guarded", "brace", "balanced"):
        score += 6.0
    if name in ("middle", "transfer", "catch", "handover", "index", "ring") and not both:
        score -= 45.0
    return score


def low_motion(pair):
    """Proxy checks for avoiding slip, very high loads or very small contacts."""
    return len(pair) == 2 and all(
        m.get("load", {}).get("ok")
        and m["load"]["turn_deg"] < 4.5
        and m["load"]["drift_mm"] < 3.0
        and m["all_pad"] >= 0.16
        and m["drift_mm"] < 4.0
        and m["turn_deg"] < 3.5
        and m["wrap"]["hold_N"][0] < 42.0
        for m in pair
    )


def profiles(hand, task):
    """Try conservative support first, then movements that reserve a finger."""
    if task["mode"] == "pinch":
        return ("guarded", "middle", "index", "brace", "yield", "pin")
    if hand == "XHand":
        return ("guarded", "middle", "handover", "index", "yield", "curl", "pin")
    if hand == "Wuji":
        return ("guarded", "middle", "handover", "index", "brace", "late", "pin")
    return ("guarded", "side", "handover", "angle", "deep", "cradle", "reserve")


def select(runtime, raw, pc, task, q, limit=36):
    """Prefer verified grasps. Label any fallback for offline evaluation only."""
    if limit < 2:
        return (
            raw,
            dict(
                profile="no_plan" if raw is None else "baseline",
                trials=0,
                verified=False,
                load_verified=False,
            ),
            None,
        )
    log = []
    best = None
    trials = 0
    order = profiles(runtime.hand, task)
    with runtime.stages(pc, task) as stages:

        def consider(body, name, source, prior=None):
            nonlocal trials, best
            if trials + 2 > limit:
                return False
            motion = handover(runtime.hand, task, prior or log) if name == "handover" else PROFILES[name]
            if runtime.hand == "Wuji" and name == "guarded":
                motion = replace(motion, seek=0.68)
            if source == "original" and motion.finger >= 0:
                if any(p.get("finger") == motion.finger and p["profile"] == "handover" for p in log):
                    motion = replace(motion, delay=0.118, delay_at=246, block_ticks=17, close_ticks=22)
            candidate = Staged(body, runtime.hand, pc, task, motion)
            light, trace = probe(stages[0], candidate, task, runtime.hand, runtime.score, test_load=True)
            trials += 1
            pair = [light]
            log.append(dict(profile=name, source=source, preview=pair, finger=motion.finger))
            if not light["ok"] or (source != "original" and not light["wrap"]["ok"]):
                return False
            heavy, _ = probe(stages[1], candidate, task, runtime.hand, runtime.score, test_load=True)
            trials += 1
            pair.append(heavy)
            confirmed = secure(pair, task)
            if source != "original" and not confirmed:
                if raw is None or not heavy["ok"] or not light["wrap"]["ok"]:
                    return False
                if not all(
                    protected(m, task) and m["drift_mm"] < 7.0 and m["turn_deg"] < 7.0 for m in pair
                ):
                    return False
                if not light.get("load", {}).get("ok"):
                    return False
            score = pair_score(pair, task, name)
            if not heavy["ok"] and (name in ("deep", "curl") or not light["wrap"]["ok"]):
                return False
            if source == "original" and not (light["wrap"]["ok"] or heavy.get("wrap", {}).get("ok")):
                if name not in ("pin", "brace", "guarded", "cradle") or not heavy["ok"]:
                    return False
            if source != "original":
                score -= 11.0
            if source == "original" and name == order[0]:
                score += 8.0
            if best is None or (robust(pair, task), score) > (robust(best[4], task), best[0]):
                best = score, name, candidate, trace, pair, source
            return robust(pair, task)

        if raw is None:
            for idx, candidate in islice(runtime.backup(pc, task, q), 18):
                if trials + 2 > limit:
                    break
                if candidate is None:
                    continue
                if consider(candidate, "guarded" if idx % 2 else "brace", f"backup_{idx}"):
                    break
        for i, name in enumerate(order if raw is not None else ()):
            if trials + 2 > limit:
                break
            if consider(raw, name, "original"):
                if common_fresh(log[-1]["preview"]) or i >= 3:
                    break
            if i >= 3 and best and robust(best[4], task):
                break
        if raw is not None and trials + 2 <= limit and (best is None or not robust(best[4], task)):
            # A large fraction of valid wraps miss the clearance requirement
            # on long tools. Try the same hook with a checked higher endpoint.
            short = any(
                m.get("reason") == "height" or m.get("checks", {}).get("whole") is False
                for entry in log
                for m in entry["preview"]
            )
            if short:
                raised = runtime.raise_path(raw, 0.032)
                if raised is not None:
                    consider(raised, "guarded", "raise")
        if raw is not None and trials + 2 <= limit and (best is None or not robust(best[4], task)):
            candidates = runtime.alternatives(pc, task, q, raw)
            for i, (family, candidate) in enumerate(islice(candidates, 56)):
                if trials + 2 > limit:
                    break
                # The parent streams related proposals in a fixed order.
                # Thin these deterministic families to keep budget for tripods.
                if family == 2 and i not in (6, 18):
                    continue
                if family == 1 and i not in (1, 9, 25, 41):
                    continue
                if family == 0 and (i < 8 or i % 3 == 1):
                    continue
                name = {
                    "XHand": ("guarded", "yield", "balanced", "catch"),
                    "Wuji": ("guarded", "brace", "late", "transfer"),
                    "Shadow": ("guarded", "cradle", "side", "bent"),
                }[runtime.hand][(i // 4 + family) % 4]
                source = f"proposal_{family}_{i}"
                passed = consider(candidate, name, source)
                check = log[-1]
                pair = check["preview"]
                if passed and sustained_new(pair):
                    break
                # Reuse a promising tripod wrist once with a contact-guided
                # choice of airborne finger, including on one-model failures.
                if (
                    trials + 2 <= limit
                    and family == 3
                    and all(m["ok"] for m in pair)
                    and pair[0].get("wrap", {}).get("fingers", 0) >= 2
                    and (passed or len(pair) == 1 or pair[-1].get("wrap", {}).get("fingers", 0) >= 2)
                ):
                    passed |= consider(candidate, "handover", source, [check])
                if passed:
                    break
    if best is None:
        return (
            raw,
            dict(
                profile="no_plan" if raw is None else "baseline",
                trials=trials,
                verified=False,
                load_verified=False,
                log=log,
            ),
            None,
        )
    value, name, chosen, trace, pair, source = best
    return (
        chosen,
        dict(
            profile=name,
            motion=asdict(chosen.motion),
            trials=trials,
            log=log,
            verified=secure(pair, task),
            load_verified=robust(pair, task),
            low_motion=low_motion(pair),
            first_contact_both=common_fresh(pair),
            recruited_both=joined(pair),
            same_new_finger=sustained_new(pair),
            source=source,
            score=round(value, 3),
        ),
        trace,
    )

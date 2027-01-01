"""Require two physics previews of the same primary and assisting digits."""

from hashlib import sha256
import math
import numpy as np

SCREENS = ("under", "fresh", "clear")


def sha(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ensure_screen(screen):
    if screen not in SCREENS:
        raise ValueError("expected under, fresh or clear")


def require(condition, label):
    if not condition:
        raise ValueError("preview declined: " + label)


def digits(xs):
    require(
        type(xs) is list
        and all(type(x) is int and 1 <= x <= 4 for x in xs)
        and xs == sorted(set(xs)),
        "finger identities",
    )
    return set(xs)


def validate_pair(screen, rank, pair, *, region):
    ensure_screen(screen)
    require(
        rank.get("level") == 5 and rank.get("under") == 2 and len(pair) == 2,
        "both reconstructions must support the tool from below",
    )
    require(region in ("handle", "work", "left", "middle", "right"), "invalid region")
    same = digits(rank["same"])
    fresh = digits(rank["fresh"])
    lead = rank["primary"]
    require(
        type(lead) is int
        and lead in range(1, 5)
        and same
        and lead not in same
        and fresh <= same,
        "common assisting fingers",
    )
    clear = True
    later = []
    first = []
    for m in pair:
        x = m["extra"]
        require(
            all(
                b is True
                for b in (
                    m.get("ok"),
                    m["wrap"].get("ok"),
                    m["load"].get("ok"),
                    x.get("desk"),
                )
            ),
            "hold, wrap, disturbance or desk contact",
        )
        require(
            type(x["primary"]) is int and x["primary"] == lead and x["geometry"] == 4,
            "primary finger",
        )
        require(
            (m["right"] >= 8 and m["free"] >= 9)
            if region == "handle"
            else min(m["left"], m["right"]) >= 4,
            "functional region margin",
        )
        require(type(m["onset"]) is int and 0 < m["onset"] < 480, "lift trigger")
        later.append(digits(x["later"]))
        first.append(digits(x["fresh"]))
        require(
            first[-1] <= later[-1]
            and same <= later[-1]
            and lead not in later[-1]
            and all(
                type(x["onset"][str(d)]) is int and 0 < x["onset"][str(d)] < 480
                for d in later[-1]
            ),
            "post-lift support",
        )
        for key, limit in [
            ("bench", 18.0),
            ("bench4", 8.0),
            ("impulse", 1.9),
            ("peak4", 48.0),
            ("peak", 90.0),
        ]:
            v = x[key]
            require(
                type(v) in (float, int) and math.isfinite(v) and 0 <= v <= limit, key
            )
        require(0 <= m["turn_deg"] < 8 and 0 <= m["drift_mm"] < 9, "motion")
        clear = clear and x["bench"] <= 5.0 and x["impulse"] <= 0.30
    require(
        same == set.intersection(*later)
        and fresh == set.intersection(*first)
        and clear is rank["clear"],
        "inconsistent pairing",
    )
    if screen in ("fresh", "clear"):
        require(bool(fresh), "prior contact")
    if screen == "clear":
        require(clear, "table load")

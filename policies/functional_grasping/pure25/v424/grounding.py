"""Resolve the structured instruction on the target's observed surface."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import geom
import numpy as np

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def weights():
    """Four paired axis/bound trees per file, in the deployed forest order."""
    pairs = []
    for first in range(0, 160, 4):
        with np.load(ROOT / "trees" / f"{first:03d}.npz", allow_pickle=False) as part:
            pairs.append((part["axis"], part["bound"]))
    return tuple(np.concatenate(blocks) for blocks in zip(*pairs))


def observation(xyz):
    points = np.asarray(xyz)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 128 <= len(points) <= 262144
        or points.dtype.kind != "f"
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected a segmented finite XYZ cloud in metres")
    if len(points) != 8192:
        index = np.random.default_rng(2026).choice(len(points), 8192, replace=len(points) < 8192)
        points = points[index]
    cloud = np.ascontiguousarray(points, dtype=np.float32)
    if not np.isfinite(cloud).all() or np.linalg.eigvalsh(np.cov(cloud.T))[0] <= 1e-10:
        raise ValueError("Degenerate target cloud")
    return cloud


REGIONS = ("handle", "work", "middle", "left", "right")


@dataclass(frozen=True)
class GraspIntent:
    region: str

    def __post_init__(self):
        if type(self.region) is not str or self.region not in REGIONS:
            raise ValueError("Unsupported grasp region")

    def payload(self):
        return {"region": self.region, "thumb_contact": "pad"}

    @classmethod
    def validate(cls, payload):
        if isinstance(payload, cls):
            return payload
        if (
            not isinstance(payload, dict)
            or set(payload) != {"region", "thumb_contact"}
            or payload["thumb_contact"] != "pad"
        ):
            raise ValueError("Expected region and thumb_contact=pad only")
        return cls(payload["region"])


def as_directive(text, command):
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("Missing request")
    if not isinstance(command, dict) or set(command) != {"intent", "mode"}:
        raise ValueError("Expected an intent and a grip mode")
    intent = GraspIntent.validate(command["intent"])
    if command["mode"] not in ("pinch", "wrap"):
        raise ValueError("Not supported by this controller")
    return dict(
        status="ready",
        intent=intent.payload(),
        mode=command["mode"],
        agent=dict(source="assistant_online", text=text),
    )


def tree(model, x):
    i = np.arange(len(model))
    j = np.zeros(len(i), int)
    for k in range(128):
        a = model[i, j]
        active = a[:, 0] >= 0
        if not active.any():
            return float(a[:, 4].mean())
        b = a[active]
        j[active] = np.where(x[b[:, 2].astype(int)] <= b[:, 3], b[:, 0], b[:, 1]).astype(int)
    raise ValueError("tree depth")


def directions(pc, m, L, lo, hi, mode):
    # Crop the requested end first. Local cross sections may be oblique
    # relative to the object's principal axis (curved handles and heads).
    u = pc @ m[:, 0]
    s = (u - u.min()) / L
    mask = (s >= lo) & (s <= hi)
    if mask.sum() < 48:
        return None
    obj = pc[mask]
    z = np.array([0.0, 0.0, 1.0])
    along = m[:, 0].copy()
    along[2] = 0.0
    if np.linalg.norm(along) < 0.05:
        along = np.r_[np.linalg.eigh(np.cov(obj[:, :2].T))[1][:, -1], 0.0]
    along /= np.linalg.norm(along)
    side = np.cross(z, along)
    # Search two opposing palm sides, with small yaw offsets. Prefer
    # narrow, balanced contacts and unobstructed approach corridors.
    candidates = []
    for frac in [0.35, 0.52, 0.68]:
        at = lo + frac * (hi - lo)
        local = pc[mask & (abs(s - at) * L < min(0.033, L * (hi - lo) * 0.26))]
        if len(local) < 32:
            continue
        center = (np.percentile(local, 5, axis=0) + np.percentile(local, 95, axis=0)) * 0.5
        delta = pc - center
        lever = np.linalg.norm((pc.mean(axis=0) - center)[:2])
        for deg in [0.0, -18.0, 18.0, -34.0, 34.0]:
            a = np.deg2rad(deg)
            tangent = along * np.cos(a) + side * np.sin(a)
            across = np.cross(z, tangent)
            q = (local - center) @ across
            w = np.percentile(q, 96) - np.percentile(q, 4)
            width = max(w, 0.003)
            for sign in [-1, 1]:
                vec = sign * across
                d = delta @ vec
                path = (
                    (abs(delta @ tangent) < 0.04)
                    & (d > width * 0.55 + 0.004)
                    & (d < 0.11)
                    & (delta[:, 2] > -0.012)
                )
                obstruction = path.mean()
                cost = width + lever * 0.40 + obstruction * 0.55 + 0.00017 * abs(deg)
                candidates.append(
                    (
                        cost,
                        dict(
                            offset=float(at),
                            sign=int(sign),
                            yaw=float(deg),
                            point=center.tolist(),
                            side=vec.tolist(),
                            tangent=tangent.tolist(),
                            width_mm=round(float(width * 1000), 2),
                            lever_mm=round(float(lever * 1000), 2),
                            blocked=round(float(obstruction), 4),
                        ),
                    )
                )
    if not candidates:
        return None
    ranked = [x[1] for x in sorted(candidates, key=lambda x: x[0])]
    best = ranked[0]
    opposite = next(r for r in ranked if r["sign"] != best["sign"])
    angled = next(r for r in ranked if abs(r["yaw"] - best["yaw"]) >= 16)
    return [best, opposite, angled]


def ground(pc, decision):
    if decision["status"] != "ready":
        raise ValueError("instruction unresolved")
    role = GraspIntent.validate(decision["intent"]).region
    if decision["mode"] not in ("wrap", "pinch"):
        raise ValueError("mode")
    conf = 1.0
    m = geom.frame(pc)
    lo, hi = 0.27, 0.73
    if role in ("handle", "work"):
        axes, bound = weights()
        a = geom.vector(pc, m)
        b = geom.vector(pc, m * [-1, 1, -1])
        vote = 0.5 * (tree(axes, a) + 1 - tree(axes, b))
        if vote < 0.5:
            m = m * [-1, 1, -1]
            a = b
        conf = float(abs(vote - 0.5) * 2)
        lo, hi = 0.0, float(np.clip(tree(bound, a), 0.18, 0.72))
        if role == "work":
            m = m * [-1, 1, -1]
            hi = 1 - hi
    if role in ("left", "right"):
        m = np.eye(3) if role == "left" else np.diag([-1.0, 1.0, -1.0])
        lo, hi = 0.0, 0.40
    length = float(np.ptp(pc @ m[:, 0]))
    if length < 0.018:
        raise ValueError("target too short")
    choices = directions(pc, m, length, lo, hi, role)
    return dict(
        frame=m.tolist(),
        length=length,
        interval=[lo, hi],
        directions=choices,
        region=role,
        confidence=conf,
        mode=decision["mode"],
    )

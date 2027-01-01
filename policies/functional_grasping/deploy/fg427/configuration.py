"""All geometry is in metres, angles in radians. Policy vectors have arm first."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
HANDS = ("XHand", "Wuji", "Shadow")


def _distinct(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k}")
        out[k] = v
    return out


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_distinct
    )


def check(ok, label):
    if not ok:
        raise ValueError(label)


def site_digest(cfg):
    """Identify every setting, even for commissioning files without an ID."""
    normalized = json.dumps(
        cfg, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(normalized.encode("ascii")).hexdigest()


def number(x, key):
    check(type(x) in (int, float) and math.isfinite(x), key)
    return float(x)


def vector(a, shape, label):
    a = np.asarray(a)
    check(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all(), label)
    return a.astype(float, copy=True)


def transform(data, label):
    m = vector(data, (4, 4), label)
    r = m[:3, :3]
    check(
        np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6)
        and abs(np.linalg.det(r) - 1) < 1e-6
        and np.allclose(m[3], [0, 0, 0, 1], rtol=0, atol=1e-9),
        label,
    )
    return m


def model(hand):
    check(hand in HANDS, "hand")
    return load_json(HERE / "config" / f"{hand}.model.json")


def example(hand):
    check(hand in HANDS, "hand")
    return load_json(HERE / "config" / f"{hand}.example.json")


def request(text, command):
    check(
        isinstance(text, str) and 0 < len(text.strip()) and len(text) <= 512,
        "instruction",
    )
    check(isinstance(command, dict) and set(command) == {"intent", "mode"}, "command")
    intent = command["intent"]
    check(
        isinstance(intent, dict)
        and set(intent) == {"region", "thumb_contact"}
        and intent["thumb_contact"] == "pad"
        and intent["region"] in ("handle", "work", "middle", "left", "right")
        and command["mode"] in ("pinch", "wrap"),
        "unsupported intent or mode",
    )
    return dict(text=text, command=deepcopy(command))


class Site:
    """A driver names its joints explicitly. Map by name on every observation."""

    def __init__(self, data, *, hardware=False):
        check(type(hardware) is bool, "hardware flag")
        self.hardware = hardware
        cfg = deepcopy(data)
        hand = cfg["hand"]
        m = model(hand)
        check(
            set(cfg) == set(example(hand))
            and type(cfg["schema"]) is int
            and cfg["schema"] == 1,
            "site schema",
        )
        check(
            type(cfg["commissioned"]) is bool
            and isinstance(cfg["calibration_id"], str),
            "calibration status",
        )
        if hardware or cfg["commissioned"]:
            check(
                cfg["commissioned"] and cfg["calibration_id"].strip(),
                "uncommissioned site",
            )
        rig = HERE / "_engine" / f"{hand}.npz"
        check(
            hashlib.sha256(rig.read_bytes()).hexdigest() == m["rig_npz_sha256"],
            "rig checksum",
        )
        self.hand = hand
        self.names = tuple(m["names"])
        self.n = len(self.names)
        self.nominal_palm = m["T_link7_palm"]
        self.camera = transform(cfg["T_world_camera"], "T_world_camera")
        transform(cfg["T_world_base"], "T_world_base")
        transform(cfg["T_link7_palm"], "T_link7_palm")
        self.center = vector(cfg["table_center_m"], (3,), "table_center_m")
        self.size = vector(cfg["table_size_m"], (3,), "table_size_m")
        check(
            (self.size > 0).all() and abs(self.center[2] + self.size[2] / 2) < 1e-6,
            "table top must be z=0",
        )
        mapping = cfg["joint_map"]
        check(isinstance(mapping, list) and len(mapping) == self.n, "joint map length")
        for row, name in zip(mapping, self.names):
            check(
                set(row) == {"driver", "policy", "sign", "offset_rad"}
                and row["policy"] == name
                and isinstance(row["driver"], str)
                and row["driver"].strip()
                and number(row["sign"], "sign") in (-1, 1),
                f"joint map {name}",
            )
            number(row["offset_rad"], "joint offset")
        self.drivers = tuple(r["driver"] for r in mapping)
        check(len(set(self.drivers)) == self.n, "duplicate driver name")
        self.sign = np.array([r["sign"] for r in mapping], float)
        self.offset = np.array([r["offset_rad"] for r in mapping], float)
        self.limits = vector(cfg["limits_rad"], (self.n, 2), "limits_rad")
        lower, upper = self.limits.T
        l, u = np.asarray(m["limits"]).T
        check(
            (lower >= l).all() and (upper <= u).all() and (lower < upper).all(),
            "site limits must lie within model limits",
        )
        positive = (
            "start_tolerance_rad",
            "open_tolerance_rad",
            "start_cloud_p95_m",
            "max_cloud_age_s",
            "max_joint_age_s",
            "max_lag_s",
            "max_plan_age_s",
            "max_feedback_shift_m",
            "rate_scale",
        )
        for name in positive:
            check(number(cfg[name], name) > 0, name)
        check(
            0 <= number(cfg["min_confidence"], "min_confidence") <= 1, "min_confidence"
        )
        check(cfg["rate_scale"] <= 1, "rate_scale must be <= 1")
        if hardware:
            check(
                cfg["min_confidence"] > 0,
                "set a calibrated region confidence threshold",
            )
            check(
                cfg["max_cloud_age_s"] < 1.0, "cloud age too long for hold monitoring"
            )
        self.period = 1.0 / (120.0 * cfg["rate_scale"])
        check(math.isfinite(self.period), "control period")
        check(cfg["max_lag_s"] < self.period, "max_lag_s must be less than one tick")
        for key in ("speed_rad_s", "accel_rad_s2", "tracking_rad"):
            if not (hardware or cfg["commissioned"]) and cfg[key] == [None] * self.n:
                setattr(self, key, None)
            else:
                values = vector(cfg[key], (self.n,), key)
                check((values > 0).all(), key)
                setattr(self, key, values)
        self.cfg = cfg

    def worker_setup(self, q):
        return dict(
            {
                k: self.cfg[k]
                for k in (
                    "T_world_base",
                    "T_link7_palm",
                    "table_center_m",
                    "table_size_m",
                    "min_confidence",
                )
            },
            q0=q.tolist(),
            nominal_palm=self.nominal_palm,
        )

    def check_q(self, q, *, initial=False, encoder_slack=0.0):
        slack = number(encoder_slack, "encoder slack")
        check(
            0.0 <= slack <= 1.0e-5 and (not self.hardware or slack == 0.0),
            "encoder slack for offline replay only",
        )
        q = vector(q, (self.n,), "expected finite joint vector in radians")
        lo, hi = self.limits.T
        invalid = (q < lo - encoder_slack - 1e-12) | (q > hi + encoder_slack + 1e-12)
        if invalid.any():
            raise ValueError(f"joint limit {self.names[invalid.argmax()]}")
        if initial:
            check(
                abs(q[7:]).max() <= self.cfg["open_tolerance_rad"],
                "start with an open hand",
            )
        return q

    def from_driver(self, positions):
        check(
            isinstance(positions, dict) and set(positions) == set(self.drivers),
            "driver joint names differ",
        )
        check(
            all(not isinstance(x, (bool, np.bool_)) for x in positions.values()),
            "boolean position",
        )
        raw = vector([positions[n] for n in self.drivers], (self.n,), "driver q")
        return self.check_q(self.sign * (raw - self.offset))

    def to_driver(self, q):
        raw = self.sign * self.check_q(q) + self.offset
        return dict(zip(self.drivers, raw.tolist()))

    def cloud(self, points, *, frame, initial=False):
        xyz = np.asarray(points)
        check(
            xyz.ndim == 2
            and xyz.shape[1] == 3
            and 128 <= len(xyz) <= 262144
            and xyz.dtype.kind == "f"
            and np.isfinite(xyz).all(),
            "segmented float XYZ, 128..262144 points",
        )
        check(frame in ("camera", "world"), "unknown frame")
        if frame == "camera":
            xyz = xyz @ self.camera[:3, :3].T + self.camera[:3, 3]
        low, high = xyz.min(0), xyz.max(0)
        check(
            low[2] > -0.01
            and high[2] < 1.5
            and (low[:2] >= self.center[:2] - 0.5 * self.size[:2]).all()
            and (high[:2] <= self.center[:2] + 0.5 * self.size[:2]).all(),
            "outside table bounds, check transform and units",
        )
        if initial:
            check(low[2] <= 0.03, "expected a target resting on z=0")
            check(len(np.unique(xyz, axis=0)) >= 128, "too few distinct points")
        if len(xyz) != 8192:
            idx = np.random.default_rng(2026).choice(
                len(xyz), 8192, replace=len(xyz) < 8192
            )
            xyz = xyz[idx]
        out = np.array(xyz, dtype="<f4", order="C", copy=True)
        check(
            np.linalg.eigvalsh(np.cov(out.T))[0] > 1e-10,
            "degenerate target point cloud",
        )
        return out

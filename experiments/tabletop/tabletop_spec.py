"""Read the frozen tabletop protocol without importing a simulator or private assets."""

import hashlib
import json
import tomllib
from pathlib import Path
from types import MappingProxyType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "protocols/environments/tabletop_v1.toml"
ENVIRONMENT_SHA256 = "58ad86bdc3147e603fa135391fb25d9ea0d5b71c1e621e60b54e6bd2a0547efe"


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _immutable(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _immutable(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_immutable, value))
    return value


def load_protocol(path: Path = PROFILE) -> tuple:
    profile = tomllib.loads(path.read_text(encoding="utf-8"))
    lock = json.loads(path.with_suffix(".lock.json").read_text(encoding="utf-8"))
    if digest(lock) != ENVIRONMENT_SHA256 or digest(profile) != lock["profile_sha256"]:
        raise ValueError("tabletop_v1 profile or lock changed")
    if profile["installation"]["left_hand"] != "same":
        raise ValueError("T6 requires matching hand models")
    for name, expected in lock["protocols_sha256"].items():
        raw = (ROOT / name).read_text(encoding="utf-8")
        spec = json.loads(raw) if name.endswith(".json") else tomllib.loads(raw)
        if "tracks" in spec:
            spec = {k: spec["tracks"][k] for k in profile["tracks"]}
        if digest(spec) != expected:
            raise ValueError(f"tabletop_v1 dependency changed: {name}")
    return _immutable(profile), _immutable(lock)


SPEC, LOCK = load_protocol()
ENVIRONMENT_ID = SPEC["environment_id"]
INSTALLATION = SPEC["installation"]
HANDS = tuple(INSTALLATION["finger_home_rad"])
SURFACE = SPEC["work_surface_xy_m"]
SAMPLES = SPEC["samples"]
PC0 = SPEC["pc0"]

if __name__ == "__main__":
    print(ENVIRONMENT_ID, ENVIRONMENT_SHA256, len(LOCK["scenes"]))

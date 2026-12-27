"""Restore the archived full26 sources into a new, private evaluation directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BATCH = Path("fg_plan_v3/scale24/pure25")
EXTERNAL = {"motor.py", "physics_start.py", "scene.py", "axis.npz", "bound.npz"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def restore(destination: Path) -> None:
    sources = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        data = (ROOT / path).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Archive changed at {path}")
        if path.parts[0] == "cross_a077_tri":
            sources[path] = data
        if path.parts[0] != "pure25":
            continue
        key = path.relative_to("pure25")
        if key.suffix == ".in":
            key = key.with_suffix("")
            for token, variable in ((b"@SIM_ROOT@", "ISAAC_SIM_ROOT"), (b"@LAB_ROOT@", "LAB_ROOT")):
                if token in data:
                    data = data.replace(token, os.fsencode(os.environ[variable]))
        sources[BATCH / key] = data

    def check(name: str, expected: str) -> None:
        key = BATCH / name
        data = sources[key]
        if digest(data) != expected:
            if digest(data + b"\n") != expected:
                raise ValueError(f"Cannot restore {name}. Check the original runtime paths.")
            sources[key] = data + b"\n"

    protocol = json.loads(sources[BATCH / "full26/protocol.json"])
    scheduler = json.loads(sources[BATCH / "full26/scheduler.json"])
    check("full26/protocol.json", scheduler["protocol_sha256"])
    check("frozen.json", protocol["parent"])
    frozen = json.loads(sources[BATCH / "frozen.json"])
    if frozen["hands"] != protocol["hands"]:
        raise ValueError("Hand selection differs from the frozen parent")
    for name, expected in frozen["sha256"].items():
        if "/" not in name and name not in EXTERNAL:
            check(name, expected)
        if name.startswith("../../../cross_a077_tri/") and name.endswith(".json"):
            if digest(sources[Path(name.removeprefix("../../../"))]) != expected:
                raise ValueError(f"Calibration changed at {name}")
    for name, expected in (protocol["files"] | scheduler["files"]).items():
        if name != "schedule_upgrade.py":
            check("full26/" + name, expected)
    sources[Path("fg_roles_v2/judge.py")] = sources[BATCH / "judge.py"]
    sources[BATCH / "full26/slots"] = b"1\n"
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key, data in sources.items():
        output = destination / key
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    print(f"Restored sources in {destination / BATCH}. External runtime and inputs still required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    restore(parser.parse_args().destination)

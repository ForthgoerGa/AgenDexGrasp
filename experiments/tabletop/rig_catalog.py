"""Opt-in catalog of qualified arm_intake data. One publication per rig and task."""

import hashlib
import json
import re
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

from arm_intake import _arm
from embodiments import CONNECTORS, HANDS


TASKS = ("T3", "T5", "T6", "T7_in_box", "T7_in_cabinet")


def _encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _check(value: object, message: str) -> None:
    if not value:
        raise ValueError(message)


def _hash(value: str) -> str:
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA256")
    return value


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate field")
    return result


def _read(root: Path, name: str, expected: str | None = None) -> bytes:
    path = root / name
    _check(name and not Path(name).is_absolute() and ".." not in Path(name).parts
           and path.resolve() == path and path.is_file(), "unsafe catalog path")
    data = path.read_bytes()
    if expected is not None:
        _check(_sha(data) == _hash(expected), "content digest mismatch")
    return data


@dataclass(frozen=True)
class Deployment:
    name: str
    baseline_manifest_sha256: str
    simulator_sha256: str
    protocol_sha256: str

    def __post_init__(self) -> None:
        _check(re.fullmatch("[a-zA-Z0-9_-]+", self.name), "invalid deployment")
        for pin in (self.baseline_manifest_sha256, self.simulator_sha256, self.protocol_sha256):
            _hash(pin)


@dataclass(frozen=True)
class Snapshot:
    manifest_sha256: str
    evidence_sha256: str
    profile_json: bytes
    files: tuple[tuple[str, bytes], ...]

    def materialize(self, destination: Path) -> None:
        """Create a fresh model directory owned by this job."""
        _check(not destination.exists() and not destination.is_symlink(), "destination in use")
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            root = Path(staging) / "rig"
            root.mkdir(mode=0o700)
            for name, data in self.files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            root.rename(destination)


def _assembly(report: dict, rig: str) -> dict:
    _check(report["schema"] == 1 and report["scope"] == "candidate_only", "wrong intake")
    profile = report["profile"].copy()
    profile.pop("native_left_flange_link", None)
    arm = _arm(profile)
    rows = [row for row in report["outcomes"] if row.get("key") == rig]
    _check(len(rows) == 1 and rows[0]["status"] == "assembled", "assembly unavailable")
    row = rows[0]
    _check(row["connector"] in CONNECTORS and row["hand"] in HANDS
           and rig == f"{arm.arm_id}__{row['connector']}__{row['hand']}", "wrong assembly")
    names = {f"{rig}_{side}.urdf" for side in ("right", "left")}
    _check(set(row["urdfs"]) == names and all(report["sha256"][n] == row["urdfs"][n] for n in names),
           "incomplete assembly")
    return row["urdfs"]


def _models(report: dict, rig: str, read: Callable[[str, str], bytes]) -> dict[str, bytes]:
    files = {}
    for name, expected in _assembly(report, rig).items():
        data = read(name, _hash(expected))
        robot = ET.fromstring(data)
        _check(robot.tag == "robot", "invalid model")
        files[name] = data
        for mesh in robot.iter("mesh"):
            rel = mesh.attrib["filename"]
            path = Path(rel)
            _check(not path.is_absolute() and len(path.parts) >= 2 and ".." not in path.parts
                   and rel == path.as_posix() and path.suffix.lower() in (".stl", ".obj", ".dae", ".ply", ".glb"),
                   "unsafe mesh")
            if rel not in files:
                files[rel] = read(rel, _hash(report["sha256"][rel]))
    return files


def _verify(report_bytes: bytes, evidence_bytes: bytes, rig: str, task: str, deployment: Deployment) -> dict:
    report = json.loads(report_bytes, object_pairs_hook=_unique)
    evidence = json.loads(evidence_bytes, object_pairs_hook=_unique)
    _check(task in TASKS and report["baseline_manifest_sha256"] == deployment.baseline_manifest_sha256,
           "wrong baseline or task")
    sides = ["right", "left"] if task == "T6" else ["right"]
    binding = dict(schema=1, rig=rig, task=task, deployment=asdict(deployment),
                   candidate_sha256=_sha(report_bytes), urdfs=_assembly(report, rig), sides=sides)
    _check(evidence.keys() == binding.keys() | {"checks"}
           and all(evidence[k] == value for k, value in binding.items()), "evidence binding mismatch")
    checks = evidence["checks"]
    _check(set(checks) == {"geometry", "physics", "force"}, "missing checks")
    for item in checks.values():
        _check(set(item) == {"passed", "samples", "report_sha256"} and item["passed"] is True
               and type(item["samples"]) is int and item["samples"] > 0, "unqualified evidence")
        _hash(item["report_sha256"])
    return report


def _get(db: sqlite3.Connection, pin: str) -> bytes:
    row = db.execute("SELECT data FROM content WHERE digest=?", (_hash(pin),)).fetchone()
    _check(row and _sha(row[0]) == pin, "corrupt or missing catalog data")
    return row[0]


def _put(db: sqlite3.Connection, data: bytes) -> str:
    pin = _sha(data)
    db.execute("INSERT OR IGNORE INTO content VALUES(?,?)", (pin, data))
    _get(db, pin)
    return pin


def _manifest(db: sqlite3.Connection, pin: str, deployment: Deployment) -> dict:
    doc = json.loads(_get(db, pin))
    _check(doc["deployment"] == asdict(deployment) and doc["schema"] == 1, "wrong deployment")
    return doc


def _load(db: sqlite3.Connection, pin: str, deployment: Deployment, rig: str, task: str) -> Snapshot:
    entry = _manifest(db, pin, deployment)["entries"].get(task, {}).get(rig)
    _check(entry, "rig unavailable for task")
    report = _verify(_get(db, entry["candidate"]), _get(db, entry["evidence"]), rig, task, deployment)
    files = _models(report, rig, lambda name, expected: _get(db, expected))
    return Snapshot(pin, entry["evidence"], _encode(report["profile"]), tuple(sorted(files.items())))


class Catalog:
    """Use a dedicated SQLite file on local storage. Keep the approved evidence pin external."""

    def __init__(self, database: Path, deployment: Deployment):
        self.database = database
        self.deployment = deployment
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS content(digest TEXT PRIMARY KEY, data BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS heads(name TEXT PRIMARY KEY, pin TEXT NOT NULL, previous TEXT)")
            empty = _put(db, _encode(dict(schema=1, deployment=asdict(deployment), entries={})))
            db.execute("INSERT OR IGNORE INTO heads VALUES(?,?,NULL)", (deployment.name, empty))

    def _head(self, db: sqlite3.Connection) -> tuple[str, str | None]:
        return db.execute("SELECT pin, previous FROM heads WHERE name=?", (self.deployment.name,)).fetchone()

    def pin(self) -> str:
        with closing(sqlite3.connect(self.database)) as db:
            pin, _ = self._head(db)
            _manifest(db, pin, self.deployment)
            return pin

    def load(self, pin: str, rig: str, task: str) -> Snapshot:
        with closing(sqlite3.connect(self.database)) as db:
            return _load(db, pin, self.deployment, rig, task)

    def publish(self, candidate: Path, rig: str, task: str, evidence: Path, *,
                approved_sha256: str, expected_head: str) -> str:
        root = candidate.absolute()
        report_bytes = _read(root, "candidate.json")
        evidence_bytes = _read(evidence.absolute().parent, evidence.name, _hash(approved_sha256))
        report = _verify(report_bytes, evidence_bytes, rig, task, self.deployment)
        files = _models(report, rig, lambda name, expected: _read(root, name, expected))
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current, _ = self._head(db)
            _check(current == expected_head, "stale publication")
            doc = _manifest(db, current, self.deployment)
            for data in files.values():
                _put(db, data)
            doc["entries"].setdefault(task, {})[rig] = dict(candidate=_put(db, report_bytes),
                                                          evidence=_put(db, evidence_bytes))
            new = _put(db, _encode(doc))
            _load(db, new, self.deployment, rig, task)
            if new != current:
                db.execute("UPDATE heads SET pin=?, previous=? WHERE name=?", (new, current, self.deployment.name))
            return new

    def rollback(self, expected_head: str) -> str:
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current, previous = self._head(db)
            _check(current == expected_head and previous, "stale or unavailable rollback")
            doc = _manifest(db, previous, self.deployment)
            for task, entries in doc["entries"].items():
                for rig in entries:
                    _load(db, previous, self.deployment, rig, task)
            db.execute("UPDATE heads SET pin=?, previous=NULL WHERE name=?", (previous, self.deployment.name))
            return previous

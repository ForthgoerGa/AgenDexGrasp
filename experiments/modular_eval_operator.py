"""Trusted coordinator for single-attempt modular evaluations. No RPC or catalog access."""

import hashlib
import json
import os
import re
import sqlite3
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from cap_scene_shared import check_t5_identity, check_t5_scene
from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_records import CompiledSceneSpec
from modular_eval import LIMIT, RETRY, VALID, Attempt, Episode, Freeze, digest, schedule, summarize


@dataclass(frozen=True)
class Versions:
    policy_sha256: str
    simulator_sha256: str
    protocol_sha256: str


@dataclass(frozen=True)
class Job:
    row: Episode
    number: int
    versions: Versions
    partition: str
    target_sha256: str
    urdfs: tuple[str, ...]
    expected_scene: str | None

    @property
    def request_id(self) -> str:
        return digest([self.row.key, self.number])


@dataclass(frozen=True)
class Receipt:
    request_id: str
    versions: Versions
    attempt: Attempt
    bundle: str | None


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _hex(value: str) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def _bucket(task: str, scene: CompiledSceneSpec) -> str:
    meta = scene.task_metadata
    count = len(scene.objects)
    targets = len(scene.target_indices)
    if task == "T3" and targets == 1:
        if meta.get("tier") == "dense" and 9 <= count <= 15:
            return "dense_9_15"
        if meta.get("tier") == "ultra" and 16 <= count <= 25:
            return "ultra_dense_16_25"
    if task == "T5" and targets in (2, 3, 4) and count == targets + 1:
        return f"n={targets}"
    if task == "T6" and count == targets == 1:
        grips = scene.objects[0].get("grip_boxes")
        if isinstance(grips, (list, tuple)):
            return "6A_handled" if grips else "6B_handle_free"
    if task.startswith("T7") and targets == 1 and meta.get("confined_fixtures"):
        if task == "T7_in_cabinet" and meta.get("scene_type") == "shelf":
            if count == 1 and meta.get("cabinet_variant") == "cabinet_standard":
                return "cabinet_standard"
            if count in (4, 5) and meta.get("cabinet_variant") == "cabinet_clutter":
                return "cabinet_clutter"
        if task == "T7_in_box" and meta.get("scene_type") == "deep_box":
            height = max(panel["size_m"][2] for panel in meta["confined_fixtures"])
            if meta.get("variant") == "box_standard" and abs(height - .16) < 1e-8 and 3 <= count <= 5:
                return "box_standard"
            if meta.get("variant") == "box_deep" and abs(height - .20) < 1e-8 and 5 <= count <= 7:
                return "box_deep"
    raise ValueError("unexpected compiled scene variant")


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def common_scene(scene: CompiledSceneSpec) -> str:
    """Commit to the compiled world before robot installation and physics settling."""
    fields = ("split_name", "split_digest", "seed_commitment", "objects", "target_indices",
              "forbidden_indices", "protected_indices", "hz", "max_steps", "hold_s", "budget",
              "table_height_m", "instruction")
    values = {name: getattr(scene, name) for name in fields}
    values["objects"] = [{k: v for k, v in obj.items() if k != "render_urdf_path"} for obj in scene.objects]
    values.update(task=scene.task_id.value, track=scene.track.value, mode=scene.mode.value,
                  physics=getattr(scene, "physics", {}),
                  metadata={k: v for k, v in scene.task_metadata.items() if k != "right_hand"})
    return digest(_plain(values))


def _prove(job: Job, scene: CompiledSceneSpec, asset_id: str) -> str:
    row = job.row
    task = TaskId(row.task.split("_")[0])
    meta = scene.task_metadata
    commitment = _sha(f"dg-seed-v1:{task.value}:{job.partition}:{scene.split_digest}:{row.seed}"
                      f":forced_target:{asset_id}")
    if (scene.seed_commitment != commitment or scene.task_id != task or scene.split_name != job.partition
            or scene.mode != ExecutionMode.FROZEN_POLICY or scene.track != ObservationTrack.G1):
        raise ValueError("compiled case mismatch")
    sides = ("right", "left") if task == TaskId.T6 else ("right",)
    stem = {"xhand": "xarm7_xhand", "shadow": "xarm7_shadow",
            "xarm7__native__leap": "xarm7_leap"}.get(row.rig, row.rig)
    expected = tuple((side, f"{stem}_{side}") for side in sides)
    if (meta.get("right_hand") != row.rig or meta.get("engine") != "isaac"
            or tuple((b.side, b.embodiment_id) for b in scene.embodiments) != expected
            or tuple(Path(p).stem for p in scene.robot_paths) != tuple(name for _, name in expected)
            or tuple(scene.embodiment_urdf_sha256s) != job.urdfs):
        raise ValueError("installed robot mismatch")
    targets = scene.target_indices
    if (not targets or len(set(targets)) != len(targets)
            or any(type(i) is not int or not 0 <= i < len(scene.objects) for i in targets)
            or scene.objects[targets[0]]["asset_id"] != asset_id
            or any(o["split_name"] != job.partition or len(o["spawn_pose"]) != 7 for o in scene.objects)):
        raise ValueError("compiled target mismatch")
    check_t5_identity(meta, row.t5_recipe)
    if row.t5_recipe:
        check_t5_scene(scene, row.t5_recipe, row.seed, asset_id)
    if _bucket(row.task, scene) != row.bucket:
        raise ValueError("compiled bucket mismatch")
    if (row.task == "T7_in_cabinet" and meta.get("cabinet_profile") == "cabinet-front-half-v3"
            and not _hex(job.expected_scene)):
        raise ValueError("missing Cabinet survey pin")
    proof = common_scene(scene)
    if job.expected_scene is not None and job.expected_scene != proof:
        raise ValueError("frozen scene mismatch")
    return proof


def receipt(job: Job, versions: Versions, case: Any, asset_id: str, response: dict, *,
            scene: CompiledSceneSpec | None = None, episode_id: str | None = None) -> Receipt:
    """Run on the trusted worker. Use the activated scene and its active RPC episode_id."""
    row = job.row
    if (versions != job.versions or type(case.seed) is not int or case.seed != row.seed
            or case.task != row.task.split("_")[0] or case.hand != row.rig
            or case.partition != job.partition or case.engine != "isaac"
            or getattr(case, "t5_recipe", None) != row.t5_recipe
            or _sha(asset_id) != job.target_sha256 or response.get("request_id") != job.request_id):
        raise ValueError("worker request or version mismatch")
    proof = _prove(job, scene, asset_id) if scene is not None else None
    success = False
    bundle = None
    if response.get("ok") is False and "result" not in response:
        errors = {"TimeoutError": "timeout", "BridgeTransportError": "error",
                  "ConnectionError": "error", "ConnectionResetError": "error",
                  "BrokenPipeError": "error", "ConnectionRefusedError": "error"}
        if response.get("error") not in errors:
            raise ValueError("unclassified worker failure")
        status = errors[response["error"]]
    elif response.get("ok") is True and isinstance(response.get("result"), dict):
        result = response["result"]
        if result.get("split") != job.partition:
            raise ValueError("wrong result partition")
        if result.get("status") == "invalid_asset":
            if scene is not None or episode_id or "success" in result or "bundle_id" in result:
                raise ValueError("invalid asset after activation")
            status = "invalid_asset"
        else:
            if (not proof or not isinstance(episode_id, str) or not episode_id
                    or result.get("bundle_id") != episode_id or result.get("status", "ok") != "ok"):
                raise ValueError("missing or mismatched activation")
            bundle = _sha(episode_id)
            failures = result.get("failures")
            reason = result.get("termination")
            success = result.get("success")
            if (not isinstance(failures, list) or not all(isinstance(f, str) for f in failures)
                    or not isinstance(reason, str) or type(success) is not bool
                    or type(result.get("steps")) is not int or result["steps"] < 0):
                raise ValueError("malformed result")
            failed = reason in ("policy_error", "timeout", "memory_exceeded", "budget_exhausted")
            status = "policy_failure" if failed or "policy_error" in failures else "ok"
            if success and (status != "ok" or failures):
                raise ValueError("contradictory result")
    else:
        raise ValueError("malformed response")
    attempt = Attempt(row.key, job.number, status, success, versions.policy_sha256,
                      versions.simulator_sha256, proof, row.bucket if proof else None)
    return Receipt(job.request_id, versions, attempt, bundle)

class Operator:
    """One coordinator per SQLite journal. Reconcile inflight jobs before redispatch."""

    def __init__(self, path: Path, freeze: Freeze, split: dict, screening: dict,
                 training: list[str], manifest: dict):
        self.args = deepcopy((freeze, split, screening, training))
        self.rows = {r.key: r for r in schedule(*self.args)}
        if digest(manifest) != freeze.scene_manifest_sha256 or manifest["task"] != freeze.task:
            raise ValueError("changed scene manifest")
        check_t5_identity(manifest, freeze.t5_recipe)
        self.partition = manifest["partition"]
        self.scenes = deepcopy(manifest["scenes"])
        self.rigs = deepcopy(manifest["rigs"])
        if self.partition not in ("train", "sealed-test") or len(self.scenes) != 1000:
            raise ValueError("invalid manifest partition or length")
        front = "cabinet-front-half-v3"
        require_survey = freeze.task == "T7_in_cabinet" and (
            manifest.get("cabinet_profile") == front or os.environ.get("AG_CABINET_PROFILE") == front)
        if require_survey and manifest.get("cabinet_profile") != front:
            raise ValueError("missing Cabinet profile in manifest")
        for row in self.rows.values():
            pin = self.scenes[row.index]
            if require_survey and not _hex(pin.get("scene_sha256")):
                raise ValueError("missing Cabinet survey pin")
            urdfs = self.rigs[row.rig]
            if (type(pin["seed"]) is not int or pin["seed"] != row.seed or not _hex(pin["target_sha256"])
                    or (pin["scene_sha256"] is not None and not _hex(pin["scene_sha256"]))
                    or len(urdfs) != (2 if row.task == "T6" else 1) or not all(map(_hex, urdfs))):
                raise ValueError("invalid scene or rig pin")
        self.versions = Versions(freeze.policy_sha256, freeze.simulator_sha256, freeze.protocol_sha256)
        self.db = sqlite3.connect(path, isolation_level="IMMEDIATE")
        try:
            with self.db as db:
                db.execute("CREATE TABLE IF NOT EXISTS binding(id INTEGER PRIMARY KEY, run TEXT NOT NULL)")
                db.execute("INSERT OR IGNORE INTO binding VALUES(1, ?)", (next(iter(self.rows.values())).run,))
                if db.execute("SELECT run FROM binding WHERE id=1").fetchone()[0] != next(iter(self.rows.values())).run:
                    raise ValueError("journal belongs to another freeze")
                db.execute("CREATE TABLE IF NOT EXISTS queue(k TEXT PRIMARY KEY, n INTEGER, state TEXT)")
                db.execute("CREATE TABLE IF NOT EXISTS attempts(k TEXT, n INTEGER, bundle TEXT UNIQUE, "
                           "payload TEXT NOT NULL, PRIMARY KEY(k,n))")
                db.execute("CREATE TABLE IF NOT EXISTS scenes(idx INTEGER PRIMARY KEY, proof TEXT NOT NULL)")
                db.executemany("INSERT OR IGNORE INTO queue VALUES(?,1,'ready')", ((k,) for k in self.rows))
        except Exception:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def _job(self, key: str, n: int) -> Job:
        row = self.rows[key]
        pin = self.scenes[row.index]
        return Job(row, n, self.versions, self.partition, pin["target_sha256"],
                   tuple(self.rigs[row.rig]), pin["scene_sha256"])

    def claim(self) -> Job | None:
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            item = db.execute("SELECT k,n FROM queue WHERE state='ready' ORDER BY rowid LIMIT 1").fetchone()
            if item is None:
                return None
            db.execute("UPDATE queue SET state='active' WHERE k=?", (item[0],))
            return self._job(*item)

    def inflight(self) -> list[Job]:
        return [self._job(*r) for r in self.db.execute("SELECT k,n FROM queue WHERE state='active' ORDER BY rowid")]

    def record(self, job: Job, result: Receipt) -> None:
        a = result.attempt
        valid = a.status in VALID
        if (a.key not in self.rows or type(a.number) is not int or job != self._job(a.key, a.number)
                or result.request_id != job.request_id or result.versions != self.versions
                or (a.policy_sha256, a.simulator_sha256) != (job.versions.policy_sha256, job.versions.simulator_sha256)
                or a.status not in (*VALID, *RETRY, "invalid_asset") or type(a.success) is not bool
                or (a.success and a.status != "ok") or valid != (result.bundle is not None)
                or (valid and (not _hex(result.bundle) or not a.scene_sha256))
                or (a.scene_sha256 is not None and not _hex(a.scene_sha256))
                or (job.expected_scene and a.scene_sha256 and job.expected_scene != a.scene_sha256)
                or a.bucket != (job.row.bucket if a.scene_sha256 else None)):
            raise ValueError("invalid receipt binding")
        retry = a.status in RETRY and a.number < LIMIT
        with self.db as db:
            updated = db.execute("UPDATE queue SET state=?, n=? WHERE k=? AND n=? AND state='active'",
                                 ("ready" if retry else "done", a.number + int(retry), a.key, a.number))
            if updated.rowcount != 1:
                raise ValueError("duplicate or stale receipt")
            if a.scene_sha256:
                db.execute("INSERT OR IGNORE INTO scenes VALUES(?,?)", (job.row.index, a.scene_sha256))
                if db.execute("SELECT proof FROM scenes WHERE idx=?", (job.row.index,)).fetchone()[0] != a.scene_sha256:
                    raise ValueError("paired scene drift")
            try:
                db.execute("INSERT INTO attempts VALUES(?,?,?,?)",
                           (a.key, a.number, result.bundle, json.dumps(asdict(a))))
            except sqlite3.IntegrityError as exc:
                raise ValueError("duplicate activation") from exc

    def report(self) -> dict:
        with self.db as db:
            db.execute("BEGIN")
            attempts = [Attempt(**json.loads(v)) for v, in db.execute("SELECT payload FROM attempts ORDER BY rowid")]
            active = {job.row.key for job in self.inflight()}
        report = summarize(*self.args, attempts)
        report["inflight"] = sorted(active)
        report["pending"] = [p for p in report["pending"] if p[0] not in active]
        return report

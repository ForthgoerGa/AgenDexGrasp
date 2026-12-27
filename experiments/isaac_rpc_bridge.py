"""Split-plane RPC bridge: warm Isaac Sim server on GPU nodes, OS-sandboxed policies on control nodes."""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import secrets
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import asdict, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cap_batch import PUBLIC, isaac_version
from cap_scene_shared import (
    SCENE_GEOMETRY_FIELDS, TRAIN_GEOMETRY_FIELDS, clutter_tier_options, scene_geometry_summary, t5_identity, t5_options,
)

for _pub in PUBLIC[:3]:
    if str(_pub) not in sys.path:
        sys.path.insert(0, str(_pub))

from cap_sandbox_train import (
    PACKAGES,
    TRACK,
    Case,
    TrainCompiler,
    case_wire_dict,
    debug_rows,
    digest,
    invalid_asset_reason,
    local_eval,
    policy_entrypoint,
    materialize,
    policy_isolation_config,
    public_metrics,
    signing_key,
    simulator,
    snapshot,
    verdict_public_metrics,
    verify_isolation_report,
)
from dg_contracts import (
    ActionChunk,
    ActionReceipt,
    BoundaryViolationError,
    BudgetExceededError,
    EpisodeVerdictSummary,
    ExecutionMode,
    InvalidContractError,
    ObservationFrame,
    ObservationTrack,
    SensorFrameView,
    ReplayTokenError,
    StaleObservationError,
    TaskId,
    TaskPublicSpec,
    UnauthorizedToolError,
    action_receipt_from_dict,
    observation_from_dict,
    task_spec_from_dict,
    to_json_dict,
    verdict_summary_from_dict,
)
from dg_gateway import GatewaySession
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector
from dg_records import (
    AuditTrail,
    IsolationReport,
    IsolationTier,
    MeteringProvenance,
    TrustedEpisodeRecord,
    save_telemetry_bundle,
)
from embodiments import canonical_id
from dg_runner import EpisodeMeter, SubprocessPolicySandbox, gateway_reply

from cap_diagnostics import _commands, build_causal_diagnostics, trace_diagnostics


MAX_RPC_BYTES = 64 << 20
MAX_CACHED_RESULTS = 1024
DEFAULT_IDLE_TIMEOUT_S = 180.0
BUNDLE_ID_RE = re.compile(r"^[0-9a-f]{32}$")

_CONTRACT_ERRORS: dict[str, type[Exception]] = {
    "BoundaryViolationError": BoundaryViolationError,
    "BudgetExceededError": BudgetExceededError,
    "StaleObservationError": StaleObservationError,
    "ReplayTokenError": ReplayTokenError,
    "UnauthorizedToolError": UnauthorizedToolError,
    "InvalidContractError": InvalidContractError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
}


class BridgeTransportError(OSError):
    """Raised when the underlying TCP/SSH tunnel disconnects, times out, or corrupts framing."""


CacheKey = tuple[str, str, str, str]


def compute_server_compatibility_info() -> dict[str, Any]:
    from dg_assets import AssetRegistry
    from dg_tasks import TaskCompiler, in_box_task_rules, in_cabinet_task_rules, tabletop_task_rules
    from tabletop_spec import SPEC

    revision = os.environ.get("DG_SOURCE_REV")
    if not revision:
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                               stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
        except (OSError, subprocess.SubprocessError):
            revision = "unknown"
    compiler = TaskCompiler(AssetRegistry.load_tier0_catalog())
    budgets = {}
    for task in (TaskId.T1, TaskId.T2, TaskId.T3, TaskId.T4):
        scene = compiler.compile_episode(task, "tier0", 1, TRACK, ExecutionMode.FROZEN_POLICY)
        budgets[task.value] = min(scene.max_steps, scene.budget.max_steps)
    rules = dict(T5=tabletop_task_rules(TaskId.T5, cardinality=2), T6=tabletop_task_rules(TaskId.T6),
                 T7_in_cabinet=in_cabinet_task_rules(), T7_in_box=in_box_task_rules())
    budgets.update({name: rule.max_steps for name, rule in rules.items()})
    schema = {cls.__name__: [(f.name, str(f.type)) for f in fields(cls)]
              for cls in (ObservationFrame, SensorFrameView, TaskPublicSpec)}
    recipe = {name: asdict(rule) for name, rule in rules.items()}
    recipe.update({name: SPEC[name] for name in ("control_hz", "work_surface_z_m", "settle_steps")})
    if os.environ.get("AG_CABINET_PROFILE") == "cabinet-front-half-v3":
        recipe["cabinet_profile"] = "cabinet-front-half-v3"
    recipe["sources"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ("cap_scene_shared.py", "cap_sandbox_train.py", "eval_suite.py", "eval_sharded.py")}
    return dict(protocol_version="v2", source_rev=revision, scene_recipe_digest=digest(recipe),
                observation_schema_digest=digest(schema), physics_digest=digest(dict(SPEC["physics"])),
                task_budgets=budgets, budget_digest=digest(budgets))


def load_token(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid token file: {path}")
    token = path.read_text(encoding="utf-8").strip()
    if len(token) < 16 or not token.isascii():
        raise ValueError("token must be an ASCII string of at least 16 characters")
    return token


def _encode_array(arr: np.ndarray, *, dtype: Any = np.float32) -> dict[str, Any]:
    target_dtype = np.dtype(dtype)
    contiguous = np.ascontiguousarray(arr, dtype=target_dtype)
    key = "f64_b64" if target_dtype == np.float64 else "f32_b64"
    return {
        "shape": list(contiguous.shape),
        key: base64.b64encode(contiguous.tobytes()).decode("ascii"),
    }


def _send_json(stream, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_RPC_BYTES:
        raise ValueError("RPC message exceeds size limit")
    stream.write(raw)
    stream.flush()


def _recv_json(stream) -> dict[str, Any]:
    line = stream.readline(MAX_RPC_BYTES + 1)
    if not line:
        raise BridgeTransportError("connection closed by peer")
    if len(line) > MAX_RPC_BYTES or not line.endswith(b"\n"):
        raise BridgeTransportError("oversized or truncated RPC frame")
    try:
        data = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeTransportError(f"malformed RPC frame: {exc}") from exc
    if not isinstance(data, dict):
        raise BridgeTransportError("malformed RPC payload")
    return data


def _episode_common_meta(case: Case, scene: Any, record: TrustedEpisodeRecord, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": case.task,
        "hand": case.hand,
        "engine": case.engine,
        "seed": case.seed,
        **t5_identity(getattr(case, "t5_recipe", None)),
        "validation": case.validation,
        "hz": float(record.hz),
        "table_height_m": float(record.table_height_m),
        "scene_type": str(scene.task_metadata.get("scene_type", "tabletop")),
        "variant": str(scene.task_metadata.get("variant", "")),
        "confined_fixtures": scene.task_metadata.get("confined_fixtures", []),
        **({} if case.validation else {
            "extraction_aabb_m": scene.task_metadata.get("extraction_box_aabb_m"),
            "extraction_min_z_m": scene.task_metadata.get("min_extract_z_m"),
        }),
        "metrics": metrics,
    }


def _dev_telemetry(record) -> dict[str, Any]:
    metadata = getattr(record, "task_metadata", None) or {}
    result = {}

    def channel(key):
        value = getattr(record, key, None)
        return metadata.get(key) if value is None else value

    if channel("max_penetration_tick") is not None:
        result["max_penetration_tick"] = int(channel("max_penetration_tick"))

    def pack(key, value, *, dtype=np.float32):
        if value is None:
            return
        try:
            with np.errstate(over="ignore"):
                array = np.asarray(value, dtype=dtype)
        except (TypeError, ValueError, OverflowError):
            return
        if array.ndim and array.size and np.isfinite(array).all():
            result[key] = _encode_array(array, dtype=dtype)

    for key in ("hand_upward_force_n", "hand_net_force_n", "arm_contact_n", "fixture_contact_n", "external_support_n"):
        pack(key, channel(key))
    link_forces = getattr(record, "link_forces_n", None)
    link_names = getattr(record, "link_names", None)
    if link_forces is not None and link_names is not None and len(link_names):
        forces_arr = np.asarray(link_forces, dtype=np.float64)
        if forces_arr.ndim == 3 and forces_arr.shape[1] == len(link_names) and forces_arr.shape[2] == 3:
            lowered = [str(name).strip().lower() for name in link_names]
            table_cols = [
                i for i, name in enumerate(lowered)
                if name == "table" or name.endswith("/table") or "/table/" in name
            ]
            fixture_cols = [i for i, name in enumerate(lowered) if name.startswith("/world/fixture/")]
            target_cols = [i for i, name in enumerate(lowered) if name == "/world/targetsupport/fixture"]
            support_cols = table_cols + (target_cols or fixture_cols)
            non_hand_cols = set(support_cols + fixture_cols)
            robot_cols = [
                i for i, name in enumerate(lowered)
                if name and i not in non_hand_cols and not name.startswith(("/world/targetsupport/", "/world/object"))
            ]
            if robot_cols and np.isfinite(forces_arr).all():
                pack("link_forces_n", forces_arr[:, robot_cols, :], dtype=np.float32)
                if "link_forces_n" in result:
                    result["link_names"] = [str(link_names[i]) for i in robot_cols]
            if "fixture_contact_n" not in result and fixture_cols:
                pack("fixture_contact_n", np.linalg.norm(forces_arr[:, fixture_cols, :], axis=2).sum(axis=1))
            if "external_support_n" not in result and support_cols:
                pack("external_support_n", np.linalg.norm(forces_arr[:, support_cols, :], axis=2).sum(axis=1))
            if "hand_upward_force_n" not in result:
                hand_tokens = ("hand", "finger", "thumb", "palm", "link_1", "link_2", "link_3")
                hand_cols = [
                    i for i, name in enumerate(lowered)
                    if i not in non_hand_cols and any(tok in name for tok in hand_tokens)
                ] or [i for i in range(len(lowered)) if i not in non_hand_cols]
                n_robots = int(np.shape(record.q)[1]) if getattr(record, "q", None) is not None and np.ndim(record.q) >= 2 else 1
                if n_robots >= 2:
                    cols_by_side = []
                    for side in ("left", "right"):
                        side_cols = [
                            i for i in hand_cols
                            if lowered[i].startswith(side) or f"/{side}/" in lowered[i] or f"{side}_" in lowered[i]
                        ]
                        cols_by_side.append(forces_arr[:, side_cols, 2].sum(axis=1) if side_cols else np.zeros(len(forces_arr)))
                    pack("hand_upward_force_n", np.column_stack(cols_by_side))
                elif hand_cols:
                    pack("hand_upward_force_n", forces_arr[:, hand_cols, 2].sum(axis=1, keepdims=True))
    # INVARIANT: Encode q_cmd in float64 so boundary joint limits do not suffer float32 rounding violations.
    pack("q_cmd", channel("commanded_q"), dtype=np.float64)
    if "q_cmd" not in result:
        pack("q_cmd", channel("q_cmd"), dtype=np.float64)
    if "q_cmd" not in result and getattr(record, "actions_applied", ()):
        q = np.asarray(record.q, dtype=float).reshape(len(record.q), -1)
        count, commands, _ = _commands(record, q, float(record.hz))
        if count:
            commands[0] = q[0]
            pack("q_cmd", commands.reshape(np.shape(record.q)), dtype=np.float64)
            if "q_cmd" in result:
                result["q_cmd_source"] = "actions_applied with initial measured q at tick zero"
    contacts = channel("contact_targets")
    if contacts is None:
        contacts = channel("hand_contact_targets")
    if isinstance(contacts, (list, tuple, np.ndarray)) and getattr(contacts, "ndim", 1):
        def count_targets(row, nested=False):
            if isinstance(row, dict):
                row = tuple(row.values())
            if isinstance(row, (tuple, list, set, np.ndarray)):
                return sum(count_targets(value, True) for value in row)
            if isinstance(row, (bool, np.bool_)) or row is None:
                return int(bool(row))
            if not nested and isinstance(row, (int, float, np.number)):
                return row
            return 1

        pack("contact_targets", [count_targets(row) for row in contacts])
    return result


def _pack_trace(
    case: Case,
    scene: Any,
    record: TrustedEpisodeRecord,
    metrics: dict[str, Any],
    bundle_id: str,
) -> dict[str, Any]:
    objs = [
        {
            "role": str(obj.get("role", "object")),
            "bbox_extents_m": [float(v) for v in obj.get("bbox_extents_m", (0.05, 0.05, 0.05))],
        }
        for obj in scene.objects
    ]
    embs = [
        {
            "side": emb.side,
            "base_pose": list(emb.base_pose_world.to_tuple()),
            "arm_dof": int(emb.arm_dof),
        }
        for emb in scene.embodiments
    ]
    trace = {
        **_episode_common_meta(case, scene, record, metrics),
        "bundle_id": bundle_id,
        "scene_recipe_digest": compute_server_compatibility_info()["scene_recipe_digest"],
        "objects_meta": objs,
        "embodiments": embs,
        "q": _encode_array(record.q),
        "object_poses": _encode_array(record.object_poses),
    }
    if not case.validation and getattr(case, "split", None) == "train":
        if getattr(scene, "track", TRACK) == ObservationTrack.G1:
            for meta, obj in zip(objs, scene.objects, strict=True):
                vertices = obj.get("vertices_local_m")
                if vertices is not None:
                    points = np.asarray(vertices, dtype=np.float32)
                    if points.ndim == 2 and points.shape[1] == 3 and len(points) and np.isfinite(points).all():
                        meta["vertices_local_m"] = points[::math.ceil(len(points) / 2048)].tolist()
        trace.update(_dev_telemetry(record))
        if metrics.get("max_penetration_tick") is not None:
            trace["max_penetration_tick"] = metrics["max_penetration_tick"]
        if getattr(record, "target_indices", None) is not None:
            trace["target_indices"] = list(map(int, record.target_indices))
        if scene.embodiments and all(getattr(e, "kinematic_joints", ()) for e in scene.embodiments):
            trace["public_rigs"] = [to_json_dict(e) for e in scene.embodiments]
    return trace


def _pack_sealed_trace(
    case: Any,
    scene: Any,
    record: TrustedEpisodeRecord,
    metrics: dict[str, Any],
    bundle_id: str,
) -> dict[str, Any]:
    trace = _pack_trace(replace(case, validation=True), scene, record, metrics, bundle_id)
    trace.pop("variant", None)
    trace["confined_fixtures"] = [
        {k: panel[k] for k in ("center_m", "size_m")}
        for panel in trace["confined_fixtures"]
    ]
    return trace


def _valid_clutter_tier(case: dict[str, Any]) -> bool:
    tier = case.get("clutter_tier")
    return tier is None or (case.get("task") == "T3" and tier in ("sparse", "dense", "ultra"))


def _target_geometry(scene: Any, *, sealed: bool) -> dict[str, Any]:
    if scene is None or not scene.target_indices:
        return {}
    first = scene.objects[scene.target_indices[0]]
    if not first.get("bbox_extents_m"):
        return {}
    extents = list(map(float, first["bbox_extents_m"]))
    mass = first["hidden_props"]["mass_kg"]
    result = dict(extents=extents, mass_kg=float(mass), **scene_geometry_summary(scene))
    if not sealed:
        result["span_m"] = max(extents)
    return result


def _write_server_render_meta(out_dir: Path, episode_id: str, case: Case, scene: Any, record: TrustedEpisodeRecord, metrics: dict[str, Any]) -> None:
    from dg_sim import rig_geometry as rig

    workbench_sources = (
        rig.workbench_sources(scene)
        if getattr(scene, "workbench_meshes", None) is not None
        else None
    )
    digests = tuple(getattr(scene, "embodiment_urdf_sha256s", ()) or ())
    embs = []
    for idx, emb in enumerate(scene.embodiments):
        if workbench_sources is not None:
            robot_path, _ = workbench_sources[idx]
        else:
            robot_path, _ = rig.robot_path(emb)
        emb_meta: dict[str, Any] = {
            "embodiment_id": str(getattr(emb, "embodiment_id", "")),
            "side": emb.side,
            "base_pose": list(emb.base_pose_world.to_tuple()),
            "joint_names": list(emb.joint_names),
            "urdf_path": str(robot_path) if robot_path is not None else "",
        }
        if idx < len(digests) and digests[idx]:
            emb_meta["urdf_sha256"] = str(digests[idx])
        embs.append(emb_meta)
    objs = [
        {
            "role": str(obj.get("role", "object")),
            "bbox_extents_m": [float(v) for v in obj.get("bbox_extents_m", (0.05, 0.05, 0.05))],
            "urdf_path": str(obj.get("render_urdf_path") or obj.get("urdf_path") or ""),
            "tabletop_scale": float(obj.get("tabletop_scale", 1.0)),
        }
        for obj in scene.objects
    ]
    if case.partition == "train":
        for meta_obj, obj in zip(objs, scene.objects, strict=True):
            if not meta_obj["urdf_path"]:
                if obj.get("mesh_pieces"):
                    meta_obj["mesh_pieces"] = [np.asarray(p, dtype=float).tolist() for p in obj["mesh_pieces"]]
                elif obj.get("vertices_local_m") is not None:
                    meta_obj["vertices_local_m"] = np.asarray(obj["vertices_local_m"], dtype=float).tolist()
    meta = {
        **_episode_common_meta(case, scene, record, metrics),
        "episode_id": episode_id,
        "embodiments": embs,
        "objects": objs,
    }
    target = out_dir / f"{episode_id}.render_meta.json"
    tmp = out_dir / f".{episode_id}.render_meta.tmp"
    tmp.write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
    tmp.replace(target)


def _run_renderer_subprocess(
    renderer: Path,
    bundle_dir: Path,
    meta_path: Path,
    out_mp4: Path,
    *,
    stride: int,
    width: int,
    height: int,
    preset: str,
    timeout_s: int,
) -> tuple[bool, str, str]:
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(renderer),
                "--bundle", str(bundle_dir),
                "--meta", str(meta_path),
                "--out", str(out_mp4),
                "--stride", str(stride),
                "--width", str(width),
                "--height", str(height),
                "--camera-preset", preset,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"{renderer.name} timed out", "TimeoutError"
    except OSError as exc:
        return False, f"{renderer.name} launch failed: {exc}", "OSError"
    if proc.returncode != 0 or not out_mp4.is_file():
        parts = [s.strip()[-300:] for s in (proc.stderr, proc.stdout) if s and s.strip()]
        err = " | ".join(parts)[-500:] if parts else f"{renderer.name} failed"
        return False, err, "RuntimeError"
    return True, "", ""


def interactive_lease(lease_s: float) -> float:
    if type(lease_s) not in (int, float) or not math.isfinite(lease_s) or lease_s <= 0:
        raise ValueError("lease_s must be finite and positive")
    return min(float(lease_s), 120.0)


def _dev_depth_frame(scene, state) -> SensorFrameView:
    from dg_primitives import quat_wxyz_to_matrix

    for sensor in state.sensor_frames:
        if sensor.environment_xyz_f32le:
            return sensor
    y, x = np.mgrid[-.5:.5:128j, .12:.94:128j]
    xyz = np.stack((x, y, np.full_like(x, scene.table_height_m)), axis=-1)
    target = np.zeros(x.shape, dtype=bool)
    for index, (obj, pose) in enumerate(zip(scene.objects, state.object_poses, strict=True)):
        rotation = quat_wxyz_to_matrix(pose.quat_wxyz)
        half = np.asarray(obj["bbox_extents_m"]) / 2
        origin = (xyz - pose.xyz_m) @ rotation
        direction = rotation[2]
        parallel = np.abs(direction) < 1e-10
        safe = np.where(parallel, 1., direction)
        a, b = (-half - origin) / safe, (half - origin) / safe
        low = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
        high = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
        hit = (high >= np.maximum(low, 0)) & ~np.any(parallel & (np.abs(origin) > half), axis=-1)
        xyz[..., 2][hit] += high[hit]
        target[hit] = index in scene.target_indices
    cloud = xyz.astype("<f4")
    return SensorFrameView(
        "dev_overhead_bbox", (*x.shape, 1), hashlib.sha256(cloud.tobytes() + target.tobytes()).hexdigest(),
        depth_available=True, target_xyz_f32le=cloud[target].tobytes(),
        environment_xyz_f32le=cloud[~target].tobytes(),
    )


def cloud_identity(*, confined_ordinal: bool = False) -> dict[str, str]:
    protocol = Path(__file__).resolve().parents[1] / "protocols/public/oracle_cloud_v2.toml"
    revision = compute_server_compatibility_info()["source_rev"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise BoundaryViolationError("cloud route requires a source revision")
    identity = dict(cloud_revision=revision, cloud_protocol=hashlib.sha256(protocol.read_bytes()).hexdigest())
    if confined_ordinal:
        from oracle_cloud_confined import RECIPE

        identity["cloud_schedule"] = RECIPE
    return identity


class WarmSimEpisodeHost:
    def __init__(
        self,
        sim: Any,
        engine: str,
        out_dir: Path,
        token: str,
        *,
        episode_timeout_s: float = 0.0,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        allow_sealed_test_eval: bool = False,
        policy_dir: Path | None = None,
        policy_python: str | None = None,
        oracle_cloud: bool = False,
        cloud_assets=None,
        confined_ordinal: bool = False,
    ):
        if oracle_cloud and allow_sealed_test_eval:
            raise ValueError("oracle cloud is a dedicated training route")
        if type(confined_ordinal) is not bool or (confined_ordinal and not oracle_cloud):
            raise ValueError("confined ordinal selection requires an oracle cloud training route")
        self.confined_ordinal = confined_ordinal
        self.cloud_route = cloud_identity(confined_ordinal=confined_ordinal) if oracle_cloud else None
        self.cloud_assets = cloud_assets
        self.allow_sealed_test_eval = allow_sealed_test_eval
        if allow_sealed_test_eval:
            if policy_dir is None:
                raise ValueError("sealed evaluation requires --policy-dir")
            self._frozen_files = snapshot(policy_dir)
            self._submission_id = digest(self._frozen_files)
            self._policy_python = policy_python
            self._sealed_registry = None
        self.sim = sim
        self.engine = engine
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.key = signing_key(self.out_dir)
        self.token = token
        self.episode_timeout_s = float(episode_timeout_s)
        self.idle_timeout_s = float(idle_timeout_s)
        self.projector = TrackProjector()
        self.judge = EpisodeJudge()
        self.started_at = time.monotonic()
        self.episodes_served = 0
        self._episode_lock = threading.Lock()
        self._lock_held_since: float | None = None
        self.max_lock_hold_s = max(330.0, float(episode_timeout_s) + 120.0) if episode_timeout_s > 0.0 else 420.0
        self._state_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._render_sem = threading.Semaphore(2)
        self._rtx_sem = threading.Semaphore(1)
        self._completed: OrderedDict[CacheKey, dict[str, Any]] = OrderedDict()
        self._active: dict[str, Any] | None = None

    @cached_property
    def compatibility(self):
        return compute_server_compatibility_info()

    def _add_penetration_tick(self, metrics):
        tick = getattr(self.sim, "last_max_penetration_tick", None)
        if tick is None:
            tick = getattr(getattr(self.sim, "_rig", None), "max_penetration_tick", None)
        if isinstance(tick, (int, np.integer)) and tick >= 0:
            metrics["max_penetration_tick"] = int(tick)

    def _renew(self, active: dict[str, Any], duration_s: float | None = None) -> float | None:
        with self._state_lock:
            if self._active is not active or not active["interactive"]:
                return None
            now = time.monotonic()
            duration_s = duration_s or active["lease_s"]
            if active["timer"] is not None:
                active["timer"].cancel()
            requested_deadline = now + duration_s
            deadline = max(requested_deadline, active.get("deadline", now))
            if deadline > requested_deadline:
                duration_s = min(300.0, deadline - now)
            active["deadline"] = deadline
            timer = threading.Timer(duration_s, lambda: self.release_owner(active["owner_id"], timer))
            timer.daemon = True
            active["timer"] = timer
            timer.start()
            return duration_s

    def release_owner(self, owner_id: str, expired: threading.Timer | None = None) -> None:
        session: GatewaySession | None = None
        with self._state_lock:
            active = self._active
            if active is None or active["owner_id"] != owner_id:
                return
            if expired is not None and active["timer"] is not expired:
                return
            if active["timer"] is not None:
                active["timer"].cancel()
            session = active["session"]
            self._active = None
        try:
            session.revoke()
        finally:
            self._release_episode_lock()

    def _is_episode_wedged(self) -> bool:
        since = self._lock_held_since
        return since is not None and (time.monotonic() - since) > self.max_lock_hold_s

    def _acquire_episode_lock(self, *, blocking: bool) -> tuple[bool, bool]:
        if self._is_episode_wedged():
            return False, True
        if not blocking:
            ok = self._episode_lock.acquire(blocking=False)
            if ok:
                self._lock_held_since = time.monotonic()
            return ok, False
        wait_s = max(60.0, float(self.idle_timeout_s) + 15.0)
        ok = self._episode_lock.acquire(timeout=wait_s)
        if ok:
            self._lock_held_since = time.monotonic()
            return True, False
        return False, self._is_episode_wedged()

    def _release_episode_lock(self) -> None:
        self._lock_held_since = None
        self._episode_lock.release()

    def _cache_key(self, req: dict) -> CacheKey | None:
        if not req.get("request_id") or req.get("interactive"):
            return None
        role = "sealed-test" if self.allow_sealed_test_eval else "train"
        payload = {k: v for k, v in req.items() if k not in ("token", "request_id", "op")}
        if os.environ.get("AG_CABINET_PROFILE") == "cabinet-front-half-v3":
            return str(req["request_id"]), role, req["op"], digest(["cabinet-front-half-v3", payload])
        return str(req["request_id"]), role, req["op"], digest(payload)

    def _cache_get(self, key: CacheKey) -> dict[str, Any] | None:
        with self._cache_lock:
            cached = self._completed.get(key)
            if cached is not None:
                self._completed.move_to_end(key)
            return cached

    def _cache_put(self, key: CacheKey, response: dict[str, Any]) -> None:
        with self._cache_lock:
            self._completed[key] = response
            self._completed.move_to_end(key)
            while len(self._completed) > MAX_CACHED_RESULTS:
                self._completed.popitem(last=False)

    def _sealed_error(self, exc: Exception, default_msg: str) -> dict[str, Any]:
        err_type = type(exc).__name__
        if err_type in ("InvalidAsset", "InvalidContractError"):
            return dict(ok=False, error="invalid asset", error_type=err_type,
                        error_reason=invalid_asset_reason(exc, sealed=True))
        return {"ok": False, "error": default_msg, "error_type": err_type}

    def handle(self, req: dict[str, Any], *, owner_id: str) -> dict[str, Any]:
        provided = req.get("token")
        if not isinstance(provided, str) or not provided.isascii() or not secrets.compare_digest(provided, self.token):
            return {"ok": False, "error": "unauthorized", "error_type": "ReplayTokenError"}
        op = req.get("op")
        if op in ("ping", "hello_v2"):
            if self._is_episode_wedged():
                return {
                    "ok": False,
                    "error": "simulator disconnected during wedged episode",
                    "error_type": "RuntimeError",
                }
            return {
                **self.compatibility,
                **(self.cloud_route or {}),
                "ok": True,
                "engine": self.engine,
                "episodes_served": self.episodes_served,
                "uptime_s": round(time.monotonic() - self.started_at, 2),
                "isaac_version": isaac_version() if self.engine == "isaac" else "cpu",
            }
        if self.cloud_route is not None and op not in (
                "start_episode", "gateway_op", "interactive_trace", "finish_interactive", "extend_lease"):
            return {"ok": False, "error": "cloud training only", "error_type": "BoundaryViolationError"}
        if op == "render_episode":
            return self._render_episode(req)
        if op == "frozen_eval_asset":
            try:
                return {"ok": True, "result": self._frozen_eval_asset(req)}
            except Exception as exc:
                return self._sealed_error(exc, "frozen evaluation rejected")
        req_split = req.get("split")
        case_raw = req.get("case")
        case_split = case_raw.get("split") if isinstance(case_raw, dict) else None
        if self.allow_sealed_test_eval:
            if op not in ("start_episode", "gateway_op", "finish_episode"):
                return {"ok": False, "error": "wrong server role", "error_type": "BoundaryViolationError"}
            if (req_split is not None and req_split != "sealed-test") or (case_split is not None and case_split != "sealed-test"):
                return {"ok": False, "error": "wrong server role", "error_type": "BoundaryViolationError"}
        else:
            if (req_split is not None and req_split != "train") or (case_split is not None and case_split != "train"):
                return {"ok": False, "error": "wrong server role", "error_type": "BoundaryViolationError"}
        if op == "start_episode":
            return self._start_episode(req, owner_id)
        if op == "extend_lease":
            active = self._get_active(owner_id, req.get("episode_id"))
            if active is None or not active["interactive"]:
                return {"ok": False, "error": "unknown interactive episode", "error_type": "ReplayTokenError"}
            duration = req.get("lease_s", req.get("extension_s", active["lease_s"]))
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                return {"ok": False, "error": "invalid lease duration", "error_type": "ValueError"}
            duration = self._renew(active, min(300., max(active["lease_s"], duration)))
            if duration is None:
                return {"ok": False, "error": "expired episode", "error_type": "ReplayTokenError"}
            return {"ok": True, "idle_timeout_s": duration, "lease_s": duration}
        if op in ("gateway_op", "interactive_trace", "finish_interactive"):
            active = self._get_active(owner_id, req.get("episode_id"), pause=True)
            if active is None:
                return {"ok": False, "error": "unknown or expired episode", "error_type": "ReplayTokenError"}
            try:
                if op == "gateway_op":
                    return {"ok": True, "reply": gateway_reply(active["session"], req["request"])}
                if not active["interactive"]:
                    return {"ok": False, "error": "interactive episode required", "error_type": "ValueError"}
                return self._interactive_trace(active, finish=op == "finish_interactive")
            finally:
                if op == "finish_interactive" and active["interactive"]:
                    self.release_owner(owner_id)
                else:
                    self._renew(active)
        if op == "finish_episode":
            return self._finish_episode(req, owner_id)
        return {"ok": False, "error": f"unknown rpc op: {op}", "error_type": "UnauthorizedToolError"}

    def _frozen_eval_asset(self, req: dict[str, Any]) -> dict[str, Any]:
        frozen = ExecutionMode.FROZEN_POLICY.value
        allowed = {"op", "token", "task", "hand", "engine", "split", "asset_id", "seed", "submission_id",
                   "mode", "interactive", "include_trace", "clutter_tier", "t5_recipe"}
        if (not self.allow_sealed_test_eval or req.keys() - allowed or req.get("split") != "sealed-test"
                or not _valid_clutter_tier(req)
                or req.get("mode", frozen) != frozen or req.get("interactive", False) is not False
                or type(req.get("include_trace", False)) is not bool or req.get("engine") != self.engine
                or req.get("submission_id") != self._submission_id or not isinstance(req.get("asset_id"), str)
                or type(req.get("seed")) is not int or req["seed"] < 0):
            raise BoundaryViolationError("invalid frozen request")
        if (os.environ.get("AG_CABINET_PROFILE") == "cabinet-front-half-v3"
                and req.get("task") == "T7" and req["seed"] % 3 == 1):
            raise BoundaryViolationError("Use start_episode for the front-half Cabinet profile")
        if self.engine == "isaac" and not self._policy_python:
            raise BoundaryViolationError("isaac frozen evaluation requires --policy-python")
        from eval_sharded import FrozenCase, FrozenCompiler, load_sealed_registry

        case = FrozenCase(req["task"], canonical_id(req["hand"]), "sealed-test", req["seed"], self.engine,
                          clutter_tier=req.get("clutter_tier"), t5_recipe=req.get("t5_recipe"))
        if f"entries/{case.entry}.py" not in self._frozen_files:
            raise BoundaryViolationError("missing frozen entry")
        ok, wedged = self._acquire_episode_lock(blocking=True)
        if not ok:
            raise RuntimeError("simulator disconnected during wedged episode" if wedged else "simulator busy")
        try:
            if self._sealed_registry is None:
                self._sealed_registry = load_sealed_registry()
            registry = self._sealed_registry
            try:
                asset = registry.get_asset(req["asset_id"])
            except InvalidContractError as exc:
                raise BoundaryViolationError("unknown sealed asset") from exc
            if asset.split_name != case.partition:
                raise BoundaryViolationError("wrong partition")
            known = {k: registry.get_asset(k) for k in (asset.base_model_id, asset.parent_id)
                     if k and k != asset.asset_id}
            compiler = FrozenCompiler(case, asset, known, registry.list_assets(case.partition))
            bundle_id = secrets.token_hex(16)
            bundle = self.out_dir / bundle_id
            metrics = local_eval(case, self._frozen_files, self.sim, bundle, self.key,
                                 self._policy_python or sys.executable,
                                 require_namespace_strict=True, compiler=compiler)
            record = TrustedEpisodeRecord.load_bundle(bundle)
            _write_server_render_meta(self.out_dir, bundle_id, case, compiler.last_scene, record, metrics)
            result = {k: metrics[k] for k in ("success", "failures", "steps", "termination")}
            result.update(
                split=case.partition,
                bundle_id=bundle_id,
                metrics={k: v for k, v in metrics.items() if k not in result},
            )
            result.update(_target_geometry(compiler.last_scene, sealed=True))
            if req.get("include_trace"):
                result["trace"] = _pack_sealed_trace(case, compiler.last_scene, record, metrics, bundle_id)
            self.episodes_served += 1
            return result
        finally:
            self._release_episode_lock()

    def _render_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        bundle_id = req.get("bundle_id")
        if not isinstance(bundle_id, str) or not BUNDLE_ID_RE.fullmatch(bundle_id):
            return {"ok": False, "error": "invalid bundle_id", "error_type": "ValueError"}
        stride = req.get("stride", 6)
        width = req.get("width", 640)
        height = req.get("height", 480)
        preset = str(req.get("camera_preset", "auto"))
        render_mode = str(req.get("render_mode", "mesh"))
        if (type(stride) is not int or not (1 <= stride <= 60)
                or type(width) is not int or not (160 <= width <= 1920) or width % 2 != 0
                or type(height) is not int or not (120 <= height <= 1080) or height % 2 != 0
                or preset not in ("auto", "front", "overhead", "side")
                or render_mode not in ("mesh", "rtx")):
            return {"ok": False, "error": "invalid render parameters", "error_type": "ValueError"}
        if render_mode == "rtx" and self.engine != "isaac":
            return {"ok": False, "error": "rtx render requires isaac engine", "error_type": "ValueError"}
        bundle_dir = self.out_dir / bundle_id
        meta_path = self.out_dir / f"{bundle_id}.render_meta.json"
        if not bundle_dir.is_dir() or not meta_path.is_file():
            return {"ok": False, "error": "bundle or render metadata not found", "error_type": "ValueError"}
        renderer = Path(__file__).resolve().with_name(
            "render_rtx_demo.py" if render_mode == "rtx" else "render_mesh_rollout.py"
        )
        if render_mode == "rtx":
            try:
                meta_info = json.loads(meta_path.read_text(encoding="utf-8"))
                if len(meta_info.get("embodiments", ())) > 1:
                    stride = max(stride, 4)
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        sem = self._rtx_sem if render_mode == "rtx" else self._render_sem
        timeout_s = 420 if render_mode == "rtx" else 180
        wait_s = 30.0 if render_mode == "rtx" else 60.0
        if not sem.acquire(timeout=wait_s):
            return {"ok": False, "error": f"{render_mode} renderer busy", "error_type": "TimeoutError"}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_mp4 = Path(tmp) / f"{bundle_id}.mp4"
                ok, err, err_type = _run_renderer_subprocess(
                    renderer, bundle_dir, meta_path, out_mp4,
                    stride=stride, width=width, height=height, preset=preset, timeout_s=timeout_s,
                )
                if not ok:
                    if self.allow_sealed_test_eval:
                        return self._sealed_error(RuntimeError(err), "render failed")
                    return {"ok": False, "error": err, "error_type": err_type}
                raw = out_mp4.read_bytes()
                if len(raw) * 4 // 3 + 4096 > MAX_RPC_BYTES:
                    return {"ok": False, "error": "rendered mp4 exceeds RPC size limit", "error_type": "ValueError"}
                return {
                    "ok": True,
                    "bundle_id": bundle_id,
                    "renderer": render_mode,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "mp4_b64": base64.b64encode(raw).decode("ascii"),
                }
        finally:
            sem.release()

    def _activate_episode(
        self,
        *,
        owner_id: str,
        case: Any,
        scene: Any,
        submission_id: str,
        cache_key: CacheKey | None,
        include_trace: bool,
        interactive: bool,
        lease_s: float | None,
        sealed: bool,
        cloud_projector=None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        attempt_id = f"att_{secrets.token_hex(8)}"
        if self.episode_timeout_s > 0.0:
            scene = replace(
                scene,
                budget=replace(scene.budget, max_wall_s=max(float(scene.budget.max_wall_s), self.episode_timeout_s)),
            )
        cabinet_gate = None
        if scene.task_metadata.get("cabinet_variant") in ("cabinet_standard", "cabinet_clutter"):
            from task_objects.cabinet_clearance import VERSION, general_scene

            profile = os.environ.get("AG_CABINET_PROFILE", VERSION)
            if profile == "cabinet-front-half-v3":
                if (scene.track != ObservationTrack.G1 or "__" not in case.hand
                        or canonical_id(case.hand) != case.hand or scene.task_id != TaskId.T7
                        or scene.split_name != ("sealed-test" if sealed else "train")
                        or case.partition != scene.split_name):
                    raise ValueError("Expected a matching Modular G1 Cabinet partition and rig")
                from task_objects.cabinet_front_half_v3 import general_scene, prepare_scene

                scene = prepare_scene(scene)
                cabinet_gate = general_scene
            elif profile == "cabinet-front-half-clutter-v2":
                if sealed:
                    raise ValueError("Front-half clutter is TRAIN-only")
                if (scene.task_metadata.get("cabinet_variant") != "cabinet_clutter"
                        or scene.track != ObservationTrack.G1 or "__" not in case.hand
                        or canonical_id(case.hand) != case.hand):
                    raise ValueError("Front-half clutter requires a Modular G1 Cabinet clutter rig")
                from task_objects.cabinet_front_half_clutter import general_scene, prepare_scene

                scene = prepare_scene(scene)
                cabinet_gate = general_scene
            elif profile == "cabinet-front-half-v1":
                if (scene.track != ObservationTrack.G1 or "__" not in case.hand
                        or canonical_id(case.hand) != case.hand):
                    raise ValueError("Front-half Cabinet requires a Modular G1 rig")
                from task_objects.cabinet_front_half import general_scene
                cabinet_gate = general_scene
            elif profile not in (VERSION, "all"):
                raise ValueError("Unknown Cabinet profile")
            elif profile == VERSION:
                cabinet_gate = general_scene
        initial = self.sim.cold_reset(scene)
        if cabinet_gate is not None:
            try:
                eligible = cabinet_gate(scene, initial)
            except (AttributeError, KeyError, ValueError, TypeError, OverflowError) as exc:
                raise InvalidContractError("Invalid settled Cabinet geometry") from exc
            if not eligible:
                raise InvalidContractError("Scene outside Cabinet General profile")
        projector = self.projector
        if scene.track == ObservationTrack.ORACLE_CLOUD:
            if not interactive or sealed or self.cloud_route is None or cloud_projector is None:
                raise BoundaryViolationError("cloud route mismatch")
            projector = cloud_projector
        spec = projector.bind_episode(scene, case.seed)
        budget = replace(
            spec.budget,
            max_steps=min(scene.max_steps, scene.budget.max_steps, spec.budget.max_steps),
            max_actions=min(scene.budget.max_actions, spec.budget.max_actions),
            max_wall_s=min(scene.budget.max_wall_s, spec.budget.max_wall_s),
        )
        spec = replace(spec, budget=budget)
        audit = AuditTrail("remote_sealed_eval" if sealed else "remote_cap_train", submission_id, scene.episode_id)
        audit.append(initial.tick, "lifecycle", {"phase": "start", "attempt_id": attempt_id})
        audit.append(initial.tick, "reset", {})
        widths = [len(emb.joint_names) for emb in scene.embodiments]
        if sum(widths) != len(spec.joint_names):
            raise BoundaryViolationError("projected joint count mismatch")
        audit_lock = threading.Lock()
        session: GatewaySession | None = None

        def audit_sink(kind: str, payload: dict[str, Any]) -> None:
            with audit_lock:
                audit.append(self.sim.get_state().tick, kind, payload)

        def project(seq, remaining):
            state = self.sim.get_state()
            if interactive and scene.track == ObservationTrack.PC0 and seq == 0 and state.tick == 0:
                state = replace(state, sensor_frames=(_dev_depth_frame(scene, state),))
            return projector.project(scene, state, seq, remaining)

        def read_obs_fn(seq, remaining):
            frame = project(seq, remaining)
            audit_sink("observation", to_json_dict(frame))
            return frame

        def apply_action_fn(chunk: ActionChunk, steps: int) -> ActionReceipt:
            state = self.sim.get_state()
            if scene.track == ObservationTrack.ORACLE_CLOUD:
                from oracle_cloud_budget import cloud_budget

                if state.tick + steps > cloud_budget(scene.task_id.value).max_ticks:
                    raise BudgetExceededError("cloud action exceeds task horizon")
            for row in chunk.targets_rad:
                offset = 0
                targets = []
                for width in widths:
                    targets.append(row[offset:offset + width])
                    offset += width
                state = self.sim.step(tuple(targets), steps if len(chunk.targets_rad) == 1 else 1)
                if state.terminated and session is not None:
                    session.revoke()
                    break
            audit_sink("action", to_json_dict(chunk))
            return ActionReceipt(chunk.action_id, True, state.tick, state.termination_reason or "accepted")

        def terminate_fn(reason: str) -> None:
            audit_sink("give_up", {"reason": reason})

        session = GatewaySession(
            task_spec=spec,
            token=secrets.token_urlsafe(32),
            read_obs_fn=read_obs_fn,
            apply_action_fn=apply_action_fn,
            terminate_fn=terminate_fn,
            hz=scene.hz,
            audit_sink=audit_sink,
        )
        episode_id = secrets.token_hex(16)
        with self._state_lock:
            self._active = active = {
                "interactive": interactive,
                "sealed": sealed,
                "lease_s": lease_s,
                "timer": None,
                "project": project,
                "owner_id": owner_id,
                "episode_id": episode_id,
                "cache_key": cache_key,
                "attempt_id": attempt_id,
                "case": case,
                "scene": scene,
                "initial": initial,
                "audit": audit,
                "session": session,
                "started": started,
                "include_trace": include_trace,
            }
        response = {"ok": True, "episode_id": episode_id, "max_wall_s": float(budget.max_wall_s)}
        if interactive:
            response.update(idle_timeout_s=lease_s, engine=self.engine, **(self.cloud_route or {}))
            self._renew(active)
        return response

    def _start_sealed_episode(self, req: dict[str, Any], owner_id: str) -> dict[str, Any]:
        frozen = ExecutionMode.FROZEN_POLICY.value
        allowed_req = {
            "op", "token", "request_id", "case", "split", "mode",
            "interactive", "submission_id", "include_trace",
        }
        allowed_case = {"task", "hand", "engine", "seed", "split", "asset_id", "clutter_tier", "t5_recipe"}
        case_raw = req.get("case")
        if (
            req.keys() - allowed_req
            or req.get("split") != "sealed-test"
            or req.get("mode") != frozen
            or req.get("interactive", False) is not False
            or type(req.get("include_trace", False)) is not bool
            or req.get("submission_id") != self._submission_id
            or not isinstance(case_raw, dict)
            or case_raw.keys() - allowed_case
            or not _valid_clutter_tier(case_raw)
            or case_raw.get("split") != "sealed-test"
            or case_raw.get("engine") != self.engine
            or not isinstance(case_raw.get("task"), str)
            or not isinstance(case_raw.get("hand"), str)
            or not isinstance(case_raw.get("asset_id"), str)
            or not case_raw["asset_id"]
            or type(case_raw.get("seed")) is not int
            or case_raw["seed"] < 0
        ):
            return {"ok": False, "error": "sealed evaluation rejected", "error_type": "BoundaryViolationError"}
        from eval_sharded import ENTRIES, FrozenCase, FrozenCompiler, load_sealed_registry

        if case_raw["task"] not in ENTRIES:
            return {"ok": False, "error": "sealed evaluation rejected", "error_type": "BoundaryViolationError"}
        try:
            case = FrozenCase(
                case_raw["task"],
                canonical_id(case_raw["hand"]),
                "sealed-test",
                case_raw["seed"],
                self.engine,
                clutter_tier=case_raw.get("clutter_tier"), t5_recipe=case_raw.get("t5_recipe"),
            )
        except Exception as exc:
            return self._sealed_error(exc, "sealed evaluation rejected")
        if f"entries/{case.entry}.py" not in self._frozen_files:
            return {"ok": False, "error": "sealed evaluation rejected", "error_type": "BoundaryViolationError"}
        cache_key = self._cache_key(req)
        if cache_key:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return {"ok": True, "cached_result": cached}
        self.release_owner(owner_id)
        ok, wedged = self._acquire_episode_lock(blocking=True)
        if not ok:
            msg = "simulator disconnected during wedged episode" if wedged else "simulator busy"
            return {"ok": False, "error": msg, "error_type": "RuntimeError"}
        try:
            if cache_key:
                cached = self._cache_get(cache_key)
                if cached is not None:
                    self._release_episode_lock()
                    return {"ok": True, "cached_result": cached}
            if self._sealed_registry is None:
                self._sealed_registry = load_sealed_registry()
            registry = self._sealed_registry
            try:
                asset = registry.get_asset(case_raw["asset_id"])
            except InvalidContractError as exc:
                raise BoundaryViolationError("unknown sealed asset") from exc
            if asset.split_name != case.partition:
                raise BoundaryViolationError("wrong partition")
            known = {
                k: registry.get_asset(k)
                for k in (asset.base_model_id, asset.parent_id)
                if k and k != asset.asset_id
            }
            compiler = FrozenCompiler(case, asset, known, registry.list_assets(case.partition))
            scene = compiler.compile_episode(
                TaskId(case.task), case.partition, case.seed, TRACK, ExecutionMode.FROZEN_POLICY
            )
            return self._activate_episode(
                owner_id=owner_id,
                case=case,
                scene=scene,
                submission_id=self._submission_id,
                cache_key=cache_key,
                include_trace=bool(req.get("include_trace", False)),
                interactive=False,
                lease_s=None,
                sealed=True,
            )
        except Exception as exc:
            with self._state_lock:
                self._active = None
            self._release_episode_lock()
            return self._sealed_error(exc, "sealed evaluation rejected")

    def _start_episode(self, req: dict[str, Any], owner_id: str) -> dict[str, Any]:
        if self.allow_sealed_test_eval:
            return self._start_sealed_episode(req, owner_id)
        interactive = req.get("interactive", False)
        try:
            if type(interactive) is not bool:
                raise ValueError("interactive must be a boolean")
            requested = req.get("track", "G1")
            if self.cloud_route is not None:
                if (not interactive or requested != "ORACLE_CLOUD"
                        or req.get("cloud_schedule") != self.cloud_route.get("cloud_schedule")
                        or any(req.get(k) != v for k, v in self.cloud_route.items())):
                    raise ValueError("expected matching cloud training route")
            elif requested == "ORACLE_CLOUD" or "cloud_schedule" in req:
                raise ValueError("use dedicated cloud training route")
            case = Case(**req["case"])
            if self.confined_ordinal and case.task != "T7":
                raise ValueError("confined ordinal route requires T7")
            if self.cloud_route is not None and (case.focal_asset_id or case.fixture or case.fold != 3
                                                or case.funnel or case.clutter_tier or case.scale_profile
                                                or case.task not in ("T3", "T5", "T6", "T7")
                                                or (case.task == "T5" and case.t5_recipe != "t5-pair-v1")
                                                or (case.task == "T7" and case.seed % 3 == 0)):
                raise ValueError("invalid cloud development case")
            lease_s = interactive_lease(req.get("lease_s", 90.0)) if interactive else None
            if interactive:
                if case.validation or case.split != "train":
                    raise ValueError("interactive episodes require non-validation training cases")
                track = ObservationTrack(req.get("track", "G1"))
                if track not in (ObservationTrack.G1, ObservationTrack.PC0, ObservationTrack.ORACLE_CLOUD):
                    raise ValueError("unsupported interactive track")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return {"ok": False, "error": str(exc), "error_type": "ValueError"}
        cache_key = None if case.task == "T7" and case.seed % 3 == 1 else self._cache_key(req)
        if cache_key:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return {"ok": True, "cached_result": cached}
        self.release_owner(owner_id)
        ok, wedged = self._acquire_episode_lock(blocking=not interactive)
        if not ok:
            msg = "simulator disconnected during wedged episode" if wedged else "simulator busy"
            return {"ok": False, "error": msg, "error_type": "RuntimeError"}
        scene = None
        try:
            if cache_key:
                cached = self._cache_get(cache_key)
                if cached is not None:
                    self._release_episode_lock()
                    return {"ok": True, "cached_result": cached}
            if case.engine != self.engine:
                raise ValueError(f"server engine is {self.engine}, got {case.engine}")
            submission_id = str(req.get("submission_id") or "policy")
            include_trace = bool(req.get("include_trace", False))
            cloud_projector = None
            if self.cloud_route is not None:
                from oracle_cloud_train import prepare_training_case

                options = {"confined_ordinal": True} if self.confined_ordinal else {}

                if isinstance(self.cloud_assets, tuple):
                    from oracle_cloud_train import stage_training_asset

                    with tempfile.TemporaryDirectory() as directory:
                        def stage(asset):
                            return stage_training_asset(asset, Path(directory), self.cloud_assets)

                        scene, cloud_projector = prepare_training_case(case, stage, **options)
                        meshes = {id(obj): cloud_projector.surface(obj) for obj in scene.objects}
                        cloud_projector.surface = lambda obj: meshes[id(obj)]
                else:
                    scene, cloud_projector = prepare_training_case(case, self.cloud_assets, **options)
            else:
                scene = TrainCompiler(case).compile_episode(
                    TaskId(case.task), case.partition, case.seed, TRACK, ExecutionMode.FROZEN_POLICY
                )
            if interactive and cloud_projector is None:
                budget = replace(scene.budget, max_wall_s=max(lease_s, scene.budget.max_wall_s))
                scene = replace(scene, track=track, budget=budget)
            return self._activate_episode(
                owner_id=owner_id,
                case=case,
                scene=scene,
                submission_id=submission_id,
                cache_key=cache_key,
                include_trace=include_trace,
                interactive=interactive,
                lease_s=lease_s,
                sealed=False,
                cloud_projector=cloud_projector,
            )
        except Exception as exc:
            with self._state_lock:
                self._active = None
            self._release_episode_lock()
            error = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
            if self.cloud_route is not None:
                return {"ok": False, "error": "cloud training scene unavailable", "error_type": type(exc).__name__}
            if case.focal_asset_id and isinstance(exc, InvalidContractError):
                try:
                    error.update(_target_geometry(scene, sealed=False))
                except Exception:
                    pass
            return error

    def _get_active(self, owner_id: str, episode_id: Any, *, pause: bool = False) -> dict[str, Any] | None:
        with self._state_lock:
            active = self._active
            if active is None or active["owner_id"] != owner_id or episode_id != active["episode_id"]:
                return None
            if pause and active["timer"] is not None:
                active["timer"].cancel()
                active["timer"] = None
            return active

    def _interactive_trace(self, active: dict[str, Any], *, finish: bool) -> dict[str, Any]:
        session = active["session"]
        scene = active["scene"]
        try:
            if finish:
                session.revoke()
            state = self.sim.get_state()
            remaining = session.peek_budget()
            done = state.terminated or min(remaining.max_steps, remaining.max_actions, remaining.max_wall_s) <= 0
            if scene.track == ObservationTrack.ORACLE_CLOUD:
                from oracle_cloud_budget import cloud_budget

                timing = cloud_budget(scene.task_id.value)
                metrics = {"steps": state.tick, "max_ticks": timing.max_ticks}
                if finish:
                    observations, actions, reason = session.export_audit()
                    record = self.sim.export_record(scene, observations, actions,
                                                    state.termination_reason or reason, active["audit"].events)
                    verdict = self.judge.evaluate(record)
                    metrics.update(success=bool(timing.completed(state.tick) and verdict.success), reason=verdict.reason)
                    self.episodes_served += 1
                trace = {"track": scene.track.value, "metrics": metrics,
                         "q": _encode_array(np.asarray([state.q_robots]))}
                response = {"ok": True, "trace": trace, "metrics": metrics, "done": finish or done or state.tick >= timing.max_ticks}
                if response["done"] and not finish:
                    response["observation"] = to_json_dict(active["project"](session.current_obs_seq(), remaining))
                return response
            observations, actions, reason = session.export_audit()
            reason = state.termination_reason or reason
            record = self.sim.export_record(scene, observations, actions, reason, active["audit"].events)
            metrics = {"steps": state.tick}
            if finish:
                metrics = verdict_public_metrics(
                    self.judge.evaluate(record), reason, state.tick, scene=scene, record=record,
                )
                self.episodes_served += 1
            self._add_penetration_tick(metrics)
            trace = _pack_trace(active["case"], scene, record, metrics, active["episode_id"])
            trace["track"] = scene.track.value
            response = {"ok": True, "trace": trace, "metrics": metrics, "done": done}
            if done and not finish:
                response["observation"] = to_json_dict(active["project"](session.current_obs_seq(), remaining))
            if not finish and scene.track == ObservationTrack.G1 and not state.linear_velocity_m_s:
                forces = record.task_metadata.get("hand_net_force_n")
                if forces is not None:
                    response["hand_net_force_n"] = [float(force) for force in forces[-1]]
            return response
        except Exception as exc:
            return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}

    def _finish_episode(self, req: dict[str, Any], owner_id: str) -> dict[str, Any]:
        active = self._get_active(owner_id, req.get("episode_id"))
        if active is not None and active["interactive"]:
            return {"ok": False, "error": "use finish_interactive", "error_type": "ValueError"}
        if active is None:
            cache_key = self._cache_key(req)
            if cache_key:
                cached = self._cache_get(cache_key)
                if cached is not None:
                    return cached
            return {"ok": False, "error": "unknown or expired episode", "error_type": "ReplayTokenError"}
        try:
            sealed = bool(active.get("sealed", False))
            session: GatewaySession = active["session"]
            audit: AuditTrail = active["audit"]
            scene = active["scene"]
            case: Any = active["case"]
            initial = active["initial"]
            attempt_id = active["attempt_id"]
            failed = bool(req.get("failed", False))
            failure_reason = str(req.get("failure_reason") or "")
            summary_reason = str(req.get("summary_reason") or "")
            if failed:
                audit.append(
                    self.sim.get_state().tick,
                    "sandbox_violation",
                    {"error_type": failure_reason or "policy_error", "attempt_id": attempt_id},
                )
            session.revoke()
            observations, actions, reason = session.export_audit()
            final = self.sim.get_state()
            if failed:
                reason = failure_reason or "policy_error"
            elif summary_reason:
                reason = summary_reason
            elif final.terminated:
                reason = final.termination_reason or "terminated"
            audit.append(final.tick, "termination", {"reason": reason, "attempt_id": attempt_id})
            record = self.sim.export_record(scene, observations, actions, reason, audit.events)
            verdict = self.judge.evaluate(record)
            iso_raw = req.get("isolation_report") or {}
            tier_name = str(iso_raw.get("tier") or IsolationTier.DEV_DEGRADED.value)
            report = IsolationReport(
                tier=IsolationTier(tier_name),
                os_enforced=bool(iso_raw.get("os_enforced", False)),
                fs_confined=bool(iso_raw.get("fs_confined", False)),
                network_isolated=bool(iso_raw.get("network_isolated", False)),
                pid_isolated=bool(iso_raw.get("pid_isolated", False)),
                seccomp_enabled=bool(iso_raw.get("seccomp_enabled", False)),
                landlock_abi=int(iso_raw.get("landlock_abi", 0)),
                cgroup_enforced=bool(iso_raw.get("cgroup_enforced", False)),
            )
            if sealed:
                verify_isolation_report(report, True)
            meter = EpisodeMeter(provenance=MeteringProvenance.NONE)
            counts = dict(session.tool_call_counts())
            validity = meter.build_validity(
                attempt_id=attempt_id,
                isolation_tier=report.tier,
                gateway_tool_counts=counts,
                reason=reason if failed else "",
            )
            cost = meter.build_cost_record(
                attempt_id=attempt_id,
                sim_steps=final.tick - initial.tick,
                wall_clock_s=time.monotonic() - active["started"],
                isolation_tier=report.tier,
                gateway_tool_counts=counts,
            )
            bundle_dir = self.out_dir / active["episode_id"]
            record.save_bundle(bundle_dir)
            save_telemetry_bundle(
                bundle_dir,
                attempt_id=attempt_id,
                cost_record=cost,
                isolation_report=report,
                validity=validity,
                token_turns=meter.turns,
                signing_key=self.key,
            )
            offline = self.judge.evaluate(TrustedEpisodeRecord.load_bundle(bundle_dir))
            if offline != verdict:
                raise RuntimeError("offline judge parity mismatch")
            metrics = verdict_public_metrics(
                verdict, reason, len(record.q) - 1, failed=failed, scene=scene, record=record,
            )
            if not sealed and not case.validation:
                self._add_penetration_tick(metrics)
            _write_server_render_meta(self.out_dir, active["episode_id"], case, scene, record, metrics)
            if active["include_trace"]:
                trace = (
                    _pack_sealed_trace(case, scene, record, metrics, active["episode_id"])
                    if sealed
                    else _pack_trace(case, scene, record, metrics, active["episode_id"])
                )
            else:
                trace = None
            self.episodes_served += 1
            response = {
                "ok": True,
                "metrics": metrics,
                "trace": trace,
                "bundle_id": active["episode_id"],
            }
            response.update(_target_geometry(scene, sealed=sealed))
            if sealed:
                response["split"] = case.partition
            elif not case.validation:
                response["diagnostics"] = build_causal_diagnostics(scene, record, metrics, verdict)
            if active["cache_key"]:
                self._cache_put(active["cache_key"], response)
                finish_key = self._cache_key(req)
                if finish_key and finish_key[0] == active["cache_key"][0]:
                    self._cache_put(finish_key, response)
            return response
        except Exception as exc:
            if active.get("sealed", False):
                return self._sealed_error(exc, "sealed evaluation rejected")
            return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
        finally:
            self.release_owner(owner_id)


class _BridgeTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], host: WarmSimEpisodeHost):
        self.episode_host = host
        super().__init__(server_address, _BridgeHandler)


class _BridgeHandler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        self.request.settimeout(self.server.episode_host.idle_timeout_s)
        super().setup()

    def handle(self) -> None:
        owner_id = secrets.token_hex(12)
        try:
            while True:
                try:
                    req = _recv_json(self.rfile)
                except (BridgeTransportError, OSError):
                    return
                resp = self.server.episode_host.handle(req, owner_id=owner_id)
                if resp.get("ok") and req.get("op") in ("start_episode", "finish_interactive", "extend_lease"):
                    self.request.settimeout(resp.get("idle_timeout_s", self.server.episode_host.idle_timeout_s))
                try:
                    _send_json(self.wfile, resp)
                except OSError:
                    return
                if not resp.get("ok") and resp.get("error_type") == "ReplayTokenError" and req.get("op") != "gateway_op":
                    return
        finally:
            self.server.episode_host.release_owner(owner_id)


class _RpcConnection:
    def __init__(self, host: str, port: int, token: str, timeout_s: float):
        self.host = host
        self.port = port
        self.token = token
        self.timeout_s = timeout_s
        self._rpc_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._rfile: Any = None
        self._wfile: Any = None

    def __enter__(self) -> "_RpcConnection":
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            sock.settimeout(self.timeout_s)
            self._sock = sock
            self._rfile = sock.makefile("rb")
            self._wfile = sock.makefile("wb")
            return self
        except OSError as exc:
            raise BridgeTransportError(f"failed to connect to {self.host}:{self.port}: {exc}") from exc

    def __exit__(self, *_exc) -> None:
        for obj in (self._wfile, self._rfile, self._sock):
            if obj is not None:
                try:
                    obj.close()
                except OSError:
                    pass

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload, token=self.token)
        try:
            with self._rpc_lock:
                _send_json(self._wfile, body)
                return _recv_json(self._rfile)
        except OSError as exc:
            raise BridgeTransportError(f"RPC transport error: {exc}") from exc


def _raise_remote_error(reply: dict[str, Any]) -> None:
    err_name = str(reply.get("error_type"))
    reason = reply.get("error_reason")
    if err_name == "InvalidAsset":
        from eval_sharded import InvalidAsset

        raise InvalidAsset(str(reason or reply.get("error", "invalid asset")))
    if err_name == "InvalidContractError" and reason:
        raise InvalidContractError(invalid_asset_reason(reason))
    err_type = _CONTRACT_ERRORS.get(err_name, RuntimeError)
    raise err_type(str(reply.get("error", "remote gateway error")))


class GatewayConnection(Protocol):
    def call(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class RemoteGatewayProxy:
    def __init__(self, conn: GatewayConnection, episode_id: str):
        self._conn = conn
        self._episode_id = episode_id
        self.spec = None
        self.actions = []
        self.transport_error: BridgeTransportError | None = None

    def _op(self, request: dict[str, Any]) -> Any:
        try:
            resp = self._conn.call({"op": "gateway_op", "episode_id": self._episode_id, "request": request})
        except BridgeTransportError as exc:
            self.transport_error = exc
            raise
        if not resp.get("ok"):
            _raise_remote_error(resp)
        reply = resp["reply"]
        if not reply.get("ok"):
            _raise_remote_error(reply)
        return reply["result"]

    def describe_task(self) -> TaskPublicSpec:
        self.spec = task_spec_from_dict(self._op({"op": "describe_task"}))
        return self.spec

    def read_observation(self) -> ObservationFrame:
        return observation_from_dict(self._op({"op": "read_observation"}))

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        data = to_json_dict(chunk)
        receipt = action_receipt_from_dict(self._op({"op": "submit_action", "chunk": data}))
        if receipt.accepted:
            self.actions.append(data)
        return receipt

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        return verdict_summary_from_dict(self._op({"op": "give_up", "reason": reason}))


def parse_endpoint(endpoint: str) -> tuple[str, int]:
    if not isinstance(endpoint, str) or ":" not in endpoint or any(ch.isspace() for ch in endpoint):
        raise ValueError(f"expected HOST:PORT endpoint, got {endpoint!r}")
    if endpoint.startswith("["):
        if "]:" not in endpoint:
            raise ValueError(f"expected [IPv6]:PORT endpoint, got {endpoint!r}")
        host, port_s = endpoint[1:].split("]:", 1)
        if not host or "[" in host or "]" in host:
            raise ValueError(f"invalid IPv6 host in endpoint: {endpoint!r}")
    else:
        host, port_s = endpoint.rsplit(":", 1)
        if not host or "[" in host or "]" in host or ":" in host:
            raise ValueError(f"invalid host in endpoint: {endpoint!r}")
    if not port_s.isdigit():
        raise ValueError(f"invalid port in endpoint: {endpoint!r}")
    port = int(port_s)
    if not 1 <= port <= 65535:
        raise ValueError(f"port out of range 1..65535: {port}")
    return host, port


def parse_hand_endpoints(entries: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"expected HAND=HOST:PORT, got {raw!r}")
        hand, endpoint = raw.split("=", 1)
        hand = canonical_id(hand)
        if hand in mapping:
            raise ValueError(f"duplicate --hand-endpoint for {hand!r}")
        parse_endpoint(endpoint)
        mapping[hand] = endpoint
    return mapping


def _save_trace(trace_dir: Path, case: Case, trace: dict[str, Any]) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    tag = "val" if case.validation else "dev"
    fname = f"{case.task}_{case.hand}_{tag}_s{case.seed}_{int(time.time())}_{secrets.token_hex(4)}.json"
    target = trace_dir / fname
    tmp_file = trace_dir / f".{fname}.tmp"
    tmp_file.write_text(json.dumps(trace, allow_nan=False), encoding="utf-8")
    tmp_file.replace(target)
    return target.resolve()


def run_remote_episode(
    *,
    case: Any,
    files: dict[str, str],
    endpoint: str,
    token: str,
    policy_python: str | None = None,
    require_namespace_strict: bool = False,
    trace_dir: Path | None = None,
    retries: int = 5,
    rpc_timeout_s: float = 300.0,
    asset_id: str | None = None,
    include_trace: bool = False,
) -> dict[str, Any]:
    host, port = parse_endpoint(endpoint)
    sealed = getattr(case, "partition", "train") == "sealed-test"
    if sealed and (not isinstance(asset_id, str) or not asset_id):
        raise BoundaryViolationError("sealed split-plane evaluation requires asset_id")
    iso, strict_ns = policy_isolation_config(require_namespace_strict or sealed)
    submission_id = digest(files)
    request_id = secrets.token_hex(16)
    want_trace = bool(include_trace or trace_dir is not None)
    if sealed:
        start_req = {
            "op": "start_episode",
            "request_id": request_id,
            "split": "sealed-test",
            "mode": ExecutionMode.FROZEN_POLICY.value,
            "interactive": False,
            "case": {
                "task": case.task,
                "hand": case.hand,
                "engine": case.engine,
                "seed": case.seed,
                **t5_options(case),
                "split": "sealed-test",
                "asset_id": asset_id,
                **clutter_tier_options(case),
            },
            "submission_id": submission_id,
            "include_trace": want_trace,
        }
    else:
        start_req = {
            "op": "start_episode",
            "request_id": request_id,
            "case": case_wire_dict(case),
            "submission_id": submission_id,
            "include_trace": want_trace,
        }
    last_exc: Exception | None = None
    proxy = None
    breadcrumbs = []
    episode_wall_limit_s = None
    for attempt in range(max(1, retries)):
        try:
            with tempfile.TemporaryDirectory() as temp, _RpcConnection(host, port, token, rpc_timeout_s) as conn:
                root = Path(temp)
                materialize(root, files)
                start = conn.call(start_req)
                if not start.get("ok"):
                    if (not sealed and getattr(case, "focal_asset_id", None)
                            and start.get("error_type") == "InvalidContractError" and "extents" in start):
                        return dict(split="train", status="invalid_asset", failures=["InvalidContractError"],
                                    error_reason=invalid_asset_reason(start.get("error")),
                                    **{k: start[k] for k in TRAIN_GEOMETRY_FIELDS if k in start})
                    _raise_remote_error(start)
                if "cached_result" in start:
                    finished = start["cached_result"]
                else:
                    episode_id = start["episode_id"]
                    max_wall_s = float(start["max_wall_s"])
                    episode_wall_limit_s = max_wall_s
                    sandbox = SubprocessPolicySandbox(
                        (*PACKAGES, root),
                        policy_entrypoint(root, case),
                        timeout_s=max_wall_s,
                        python_executable=policy_python or sys.executable,
                        isolation=iso,
                    )
                    proxy = RemoteGatewayProxy(conn, episode_id)
                    failed = False
                    failure_reason = ""
                    failure_detail = ""
                    summary_reason = ""
                    try:
                        summary = sandbox.run(proxy, max_wall_s=max_wall_s)
                        summary_reason = summary.reason
                    except BridgeTransportError:
                        raise
                    except BudgetExceededError as exc:
                        failed = True
                        failure_reason = str(exc) or "budget_exhausted"
                        failure_detail = f"{type(exc).__name__}: {failure_reason}"
                    except TimeoutError as exc:
                        failed = True
                        failure_reason = "timeout"
                        failure_detail = f"TimeoutError: {exc}" if str(exc) else "TimeoutError"
                    except MemoryError as exc:
                        failed = True
                        failure_reason = "memory_exceeded"
                        failure_detail = f"MemoryError: {exc}" if str(exc) else "MemoryError"
                    except (RuntimeError, ValueError, TypeError) as exc:
                        if proxy.transport_error is not None:
                            raise proxy.transport_error
                        failed = True
                        failure_reason = "policy_error"
                        failure_detail = f"{type(exc).__name__}: {exc}"
                    if not case.validation and not sealed:
                        breadcrumbs = debug_rows(sandbox.last_stderr_tail.splitlines())
                        if failed:
                            from cap_runtime.incidents import sanitize_untrusted

                            breadcrumbs.append(
                                {
                                    "event": "candidate",
                                    "phase": "policy_error",
                                    "accepted": False,
                                    "reason": sanitize_untrusted(
                                        failure_detail or failure_reason, max_chars=240
                                    ),
                                    "margins": {},
                                    "candidate": None,
                                }
                            )
                    report = sandbox.last_isolation_report
                    verify_isolation_report(report, strict_ns)
                    iso_dict = asdict(report)
                    iso_dict["tier"] = report.tier.value
                    finish_req: dict[str, Any] = {
                        "op": "finish_episode",
                        "request_id": request_id,
                        "episode_id": episode_id,
                        "failed": failed,
                        "failure_reason": failure_reason,
                        "summary_reason": summary_reason,
                        "isolation_report": iso_dict,
                    }
                    if sealed:
                        finish_req["split"] = "sealed-test"
                    finished = conn.call(finish_req)
                    if not finished.get("ok"):
                        _raise_remote_error(finished)
                metrics = public_metrics(finished["metrics"])
                if sealed:
                    if finished.get("split") != "sealed-test":
                        raise BoundaryViolationError("unexpected evaluation split")
                    result = {k: metrics[k] for k in ("success", "failures", "steps", "termination")}
                    result.update(
                        split="sealed-test",
                        bundle_id=finished.get("bundle_id"),
                        metrics={k: v for k, v in metrics.items() if k not in result},
                    )
                    for field_name in ("extents", "mass_kg", *SCENE_GEOMETRY_FIELDS):
                        if field_name in finished:
                            result[field_name] = finished[field_name]
                    if want_trace and finished.get("trace") is not None:
                        if trace_dir is not None:
                            _save_trace(trace_dir, case, finished["trace"])
                        result["trace"] = finished["trace"]
                    return result
                metrics.update({k: finished[k] for k in TRAIN_GEOMETRY_FIELDS if k in finished})
                if case.validation and episode_wall_limit_s is not None:
                    metrics["episode_wall_limit_s"] = episode_wall_limit_s
                if breadcrumbs:
                    metrics["policy_debug"] = breadcrumbs
                if not case.validation and "diagnostics" in finished:
                    metrics["diagnostics"] = finished["diagnostics"]
                if trace_dir is not None and finished.get("trace") is not None:
                    trace = finished["trace"]
                    if not case.validation and proxy and proxy.spec:
                        trace["extraction_aabb_m"] = proxy.spec.extraction_aabb_m
                        trace["extraction_min_z_m"] = proxy.spec.extraction_min_z_m
                        trace["public_rigs"] = [to_json_dict(emb) for emb in proxy.spec.embodiments]
                    path = _save_trace(trace_dir, case, trace)
                    if not case.validation:
                        metrics["trace_path"] = str(path)
                        metrics["diagnostics"] = trace_diagnostics(
                            trace, spec=proxy.spec if proxy else None, actions=proxy.actions if proxy else None,
                            diagnostics=metrics.get("diagnostics"))
                return metrics
        except BridgeTransportError as exc:
            last_exc = exc
            if trace_dir is not None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                with (trace_dir / "bridge_client.log").open("a", encoding="utf-8") as log:
                    log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] retry {attempt + 1}/{retries}: {exc}\n")
            if attempt + 1 < retries:
                time.sleep(min(16.0, float(2 ** attempt)))
    raise RuntimeError(f"bridge RPC failed after {retries} attempts: {last_exc}")


def run_server(args: argparse.Namespace) -> None:
    token = load_token(args.token_file)
    with ExitStack() as stack:
        sim = simulator(stack, args.engine)
        out = args.out / "sealed-eval" if args.allow_sealed_test_eval else args.out
        host = WarmSimEpisodeHost(sim, args.engine, out, token, episode_timeout_s=args.episode_timeout_s,
                                  allow_sealed_test_eval=args.allow_sealed_test_eval,
                                  policy_dir=args.policy_dir, policy_python=args.policy_python,
                                  oracle_cloud=args.oracle_cloud, confined_ordinal=args.confined_ordinal,
                                  cloud_assets=tuple(args.cloud_mesh_root) or None)
        server = _BridgeTCPServer((args.host, args.port), host)
        actual_port = server.server_address[1]
        if args.ready_file is not None:
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.ready_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "host": args.host,
                "port": actual_port,
                "engine": args.engine,
                "pid": os.getpid(),
                "isaac_version": isaac_version() if args.engine == "isaac" else "cpu",
            }), encoding="utf-8")
            tmp.replace(args.ready_file)
        print(json.dumps({"event": "ready", "host": args.host, "port": actual_port, "engine": args.engine}), flush=True)
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--server", action="store_true")
    mode.add_argument("--client", action="store_true")
    mode.add_argument("--ping", action="store_true")
    mode.add_argument("--render-bundle")
    parser.add_argument("--out-mp4", type=Path)
    parser.add_argument("--render-stride", type=int, default=6)
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--camera-preset", choices=("auto", "front", "overhead", "side"), default="auto")
    parser.add_argument("--render-mode", choices=("mesh", "rtx"), default="mesh")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18900)
    parser.add_argument("--endpoint", default="127.0.0.1:18900")
    parser.add_argument("--hand-endpoint", action="append", default=[],
                        help="optional HAND=HOST:PORT routing override for multi-hand clients")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--engine", choices=("cpu", "isaac"), default="isaac")
    parser.add_argument("--out", type=Path, default=Path("/tmp/isaac_rpc_server"))
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--episode-timeout-s", type=float, default=0.0,
                        help="optional wall-clock override (>0); 0 preserves scene budget parity")
    parser.add_argument("--allow-sealed-test-eval", action="store_true",
                        help="dedicated frozen evaluator only, use a separate --port and private --token-file")
    parser.add_argument("--cloud-mesh-root", type=Path, action="append", default=[],
                        help="approved external mesh directory for the cloud training server, repeat as needed")
    parser.add_argument("--oracle-cloud", action="store_true", help="dedicated interactive cloud training endpoint")
    parser.add_argument("--confined-ordinal", action="store_true",
                        help="T7 development only, select target by seed // 3 and retain the native scene seed")
    parser.add_argument("--policy-dir", type=Path, help="frozen evaluator policy snapshot")
    parser.add_argument("--policy-python")
    parser.add_argument("--save-trace", action="store_true", help="include an anonymized sealed trace in client JSON")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--rpc-timeout-s", type=float, default=300.0)
    parser.add_argument("--require-namespace-strict", action="store_true")
    args = parser.parse_args()
    if args.confined_ordinal and not args.oracle_cloud:
        parser.error("--confined-ordinal requires --oracle-cloud")
    if args.cloud_mesh_root and not args.oracle_cloud:
        parser.error("--cloud-mesh-root requires --oracle-cloud")
    if args.oracle_cloud and (not args.server or args.allow_sealed_test_eval or args.port == 18900):
        parser.error("oracle cloud requires a separate training server port")
    if args.allow_sealed_test_eval and (not args.server or args.port == 18900 or not args.policy_dir):
        parser.error("sealed evaluator requires --server, a dedicated --port and --policy-dir")
    if args.server:
        run_server(args)
        return
    token = load_token(args.token_file)
    if args.ping:
        host, port = parse_endpoint(args.endpoint)
        with _RpcConnection(host, port, token, min(args.rpc_timeout_s, 15.0)) as conn:
            resp = conn.call({"op": "ping"})
        if not resp.get("ok"):
            raise SystemExit(f"ping failed: {resp}")
        print(json.dumps(resp, allow_nan=False))
        return
    if args.render_bundle:
        if args.out_mp4 is None:
            parser.error("--render-bundle requires --out-mp4")
        host, port = parse_endpoint(args.endpoint)
        with _RpcConnection(host, port, token, max(args.rpc_timeout_s, 480.0)) as conn:
            resp = conn.call({
                "op": "render_episode",
                "bundle_id": args.render_bundle,
                "stride": args.render_stride,
                "width": args.render_width,
                "height": args.render_height,
                "camera_preset": args.camera_preset,
                "render_mode": args.render_mode,
            })
        if not resp.get("ok"):
            raise SystemExit(f"render failed: {resp}")
        raw = base64.b64decode(resp["mp4_b64"].encode("ascii"))
        if hashlib.sha256(raw).hexdigest() != resp["sha256"]:
            raise RuntimeError("rendered mp4 sha256 mismatch")
        args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_mp4.with_name(f".{args.out_mp4.name}.tmp")
        tmp.write_bytes(raw)
        tmp.replace(args.out_mp4)
        print(json.dumps({
            "ok": True,
            "bundle_id": resp["bundle_id"],
            "renderer": resp.get("renderer", args.render_mode),
            "bytes": resp["bytes"],
            "sha256": resp["sha256"],
        }))
        return
    request = json.load(sys.stdin)
    if request.get("op") == "sealed_split_eval":
        allowed = {"op", "mode", "case", "files", "submission_id", "include_trace"}
        case_raw = request.get("case")
        files = request.get("files")
        if (
            request.keys() - allowed
            or request.get("mode") != ExecutionMode.FROZEN_POLICY.value
            or not isinstance(case_raw, dict)
            or case_raw.get("split") != "sealed-test"
            or not isinstance(files, dict)
            or digest(files) != request.get("submission_id")
        ):
            raise SystemExit("sealed evaluation rejected")
        from eval_sharded import FrozenCase, InvalidAsset

        case = FrozenCase(
            case_raw["task"],
            canonical_id(case_raw["hand"]),
            "sealed-test",
            case_raw["seed"],
            case_raw["engine"],
            clutter_tier=case_raw.get("clutter_tier"), t5_recipe=case_raw.get("t5_recipe"),
        )
        endpoint = parse_hand_endpoints(args.hand_endpoint).get(case.hand, args.endpoint)
        try:
            result = run_remote_episode(
                case=case,
                files=files,
                endpoint=endpoint,
                token=token,
                policy_python=args.policy_python,
                require_namespace_strict=True,
                trace_dir=args.trace_dir,
                retries=args.retries,
                rpc_timeout_s=args.rpc_timeout_s,
                asset_id=case_raw.get("asset_id"),
                include_trace=bool(request.get("include_trace", False) or args.save_trace),
            )
        except (InvalidAsset, InvalidContractError) as exc:
            print(json.dumps({
                "split": "sealed-test",
                "status": "invalid_asset",
                "failures": [type(exc).__name__],
                "error_reason": invalid_asset_reason(exc, sealed=True),
            }, allow_nan=False))
            return
        except BoundaryViolationError:
            raise SystemExit("sealed evaluation rejected")
        print(json.dumps(result, allow_nan=False))
        return
    if request.get("op") == "frozen_eval_asset":
        if args.save_trace:
            request["include_trace"] = True
        endpoint = parse_hand_endpoints(args.hand_endpoint).get(request["hand"], args.endpoint)
        host, port = parse_endpoint(endpoint)
        with _RpcConnection(host, port, token, args.rpc_timeout_s) as conn:
            reply = conn.call(request)
        if not reply.get("ok"):
            if reply.get("error_type") in ("InvalidAsset", "InvalidContractError"):
                print(json.dumps({
                    "split": "sealed-test",
                    "status": "invalid_asset",
                    "failures": [reply["error_type"]],
                    "error_reason": invalid_asset_reason(reply.get("error_reason"), sealed=True),
                }, allow_nan=False))
                return
            raise SystemExit("frozen evaluation rejected")
        print(json.dumps(reply["result"], allow_nan=False))
        return
    if request.keys() != {"case", "files"}:
        raise ValueError("invalid bridge request")
    case = Case(**request["case"])
    hand_endpoints = parse_hand_endpoints(args.hand_endpoint)
    endpoint = hand_endpoints.get(case.hand, args.endpoint)
    try:
        metrics = run_remote_episode(
            case=case,
            files=request["files"],
            endpoint=endpoint,
            token=token,
            policy_python=args.policy_python,
            require_namespace_strict=args.require_namespace_strict,
            trace_dir=args.trace_dir,
            retries=args.retries,
            rpc_timeout_s=args.rpc_timeout_s,
        )
    except InvalidContractError as exc:
        metrics = dict(split="train", status="invalid_asset", failures=[type(exc).__name__],
                       error_reason=invalid_asset_reason(exc))
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()

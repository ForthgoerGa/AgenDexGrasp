"""Train a G1 CaP policy in isolated coding sandboxes.

Normal CPU and Isaac runs require the pinned train catalog and collision
URDFs. Isaac and Shadow also require AG_ROBOTS_ROOT. Only --smoke-cpu uses
synthetic Tier-0 fixtures. Supply OPENAI_API_KEY in the Codex auth file.

For remote evaluation pass an operator-owned command that forwards stdin to
this script with --eval-worker --out RUN_DIR on a compute node and relays its
single JSON response on stdout. Use --policy-python there for Isaac. Each
request carries one frozen source snapshot and one train case. The worker
keeps signed simulation bundles locally. Only public scores return to MCP.
"""

import argparse
import ast
import base64
import contextlib
import difflib
import hashlib
import hmac
import inspect
import json
import math
import os
import random
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, fields, replace
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cap_batch import ENTRIES, PUBLIC, ROOT, isaac_version
sys.path.insert(0, str(PUBLIC[1]))
from dg_assets import AssetEntry, AssetRegistry, compute_cap_train_fold, load_urdf_collision_geometry
from dg_contracts import BoundaryViolationError, ExecutionMode, InvalidContractError, ObservationTrack, TaskId, to_json_dict
from dg_gateway import GatewaySession, McpJsonRpcServer, UdsMcpBroker
from dg_judge import EpisodeJudge, compare_paired_runs, wilson_ci95
from dg_observe import TrackProjector
from dg_records import CompiledSceneSpec, IsolationTier, save_telemetry_bundle
from dg_runner import (
    AgentPolicySandbox, AgentSandboxConfig, CodexAgentAdapter, EpisodeRunner, IsolationConfig,
    ProxyConfig, SubprocessPolicySandbox, probe_isolation_capabilities,
)
from dg_sim import DeterministicCpuSimBackend, IsolatedBatchBackend
from dg_tasks import TaskCompiler
from embodiments import HANDS, canonical_id
from cap_runtime import wiring
from cap_scene_shared import (
    TRAIN_GEOMETRY_FIELDS, T5_RECIPES, case_wire_dict, check_t5_case, check_t5_identity, check_t5_receipt,
    clutter_tier_options, scene_geometry_summary, t5_identity, t5_index, t5_options, t5_seed,
)

try:
    import cap_lab_bundle as lab
except ModuleNotFoundError as exc:
    if exc.name != "cap_lab_bundle":
        raise
    lab = None

TRACK = ObservationTrack.G1
CODING = ExecutionMode.MULTI_TURN_CODING
OS_ISOLATION = IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED,
                               require_network_isolation=False, enable_seccomp=True)
OS_ENFORCED_TIERS = (IsolationTier.NAMESPACE_STRICT, IsolationTier.LANDLOCK_RESTRICTED)


def policy_isolation_config(require_namespace_strict: bool = False) -> tuple[IsolationConfig, bool]:
    probe = probe_isolation_capabilities()
    strict_ns = require_namespace_strict or probe.tier == IsolationTier.NAMESPACE_STRICT
    iso = IsolationConfig(
        min_tier=IsolationTier.NAMESPACE_STRICT if strict_ns else IsolationTier.LANDLOCK_RESTRICTED,
        require_network_isolation=strict_ns,
        enable_seccomp=True,
        cpu_seconds=240,
    )
    return iso, strict_ns


def verify_isolation_report(report, strict_ns: bool) -> None:
    if (report is None or not report.os_enforced
            or (strict_ns and report.tier != IsolationTier.NAMESPACE_STRICT)
            or report.tier not in OS_ENFORCED_TIERS):
        raise BoundaryViolationError("policy isolation unavailable")


def _robot_q_slice(q: np.ndarray, tick: int, r_idx: int, off: int, width: int) -> np.ndarray | None:
    if q.ndim == 3:
        if r_idx < q.shape[1] and width <= q.shape[2]:
            return q[tick, r_idx, :width]
        return None
    if q.ndim == 2 and off + width <= q.shape[1]:
        return q[tick, off:off + width]
    return None


def _episode_diagnostics(scene, record) -> dict[str, float | int]:
    if scene is None or record is None or len(record.object_poses) == 0:
        return {}
    diag: dict[str, float | int] = {}
    poses = np.asarray(record.object_poses, dtype=float)
    t_idx = list(scene.target_indices)
    if poses.ndim == 3 and len(t_idx) > 0 and max(t_idx) < poses.shape[1]:
        t_xyz = poses[:, t_idx, :3]
        disp = t_xyz - t_xyz[0:1]
        rise = disp[:, :, 2]
        norms = np.linalg.norm(disp, axis=2)
        diag["target_max_lift_m"] = round(float(np.max(rise)), 6)
        diag["target_final_lift_m"] = round(float(np.min(rise[-1])), 6)
        diag["target_max_disp_m"] = round(float(np.max(norms)), 6)
        early_tick = min(30, len(poses) - 1)
        diag["target_early_disp_m"] = round(float(np.max(norms[early_tick])), 6)
    q = np.asarray(record.q, dtype=float)
    embodiments = tuple(getattr(scene, "embodiments", ()) or ())
    actions_applied = getattr(record, "actions_applied", ()) or ()
    if len(q) > 1 and actions_applied and embodiments:
        cmd_rows = [
            row
            for act in actions_applied
            if isinstance(act, dict)
            for row in act.get("targets_rad", ())
        ]
        if cmd_rows:
            widths = [len(emb.joint_names) for emb in embodiments]
            total_w = sum(widths)
            n_cmp = min(len(cmd_rows), len(q) - 1)
            if n_cmp > 0 and all(len(r) == total_w for r in cmd_rows[:n_cmp]):
                cmd_arr = np.asarray(cmd_rows[:n_cmp], dtype=float)
                if q.ndim == 3 and q.shape[1] >= len(widths):
                    meas_arr = np.concatenate(
                        [q[1:1 + n_cmp, r_idx, :w] for r_idx, w in enumerate(widths)],
                        axis=1,
                    )
                elif q.ndim == 2 and q.shape[1] >= total_w:
                    meas_arr = q[1:1 + n_cmp, :total_w]
                else:
                    meas_arr = None
                if (
                    meas_arr is not None
                    and meas_arr.shape == cmd_arr.shape
                    and np.all(np.isfinite(cmd_arr))
                    and np.all(np.isfinite(meas_arr))
                ):
                    diag["max_joint_tracking_err_rad"] = round(float(np.max(np.abs(cmd_arr - meas_arr))), 6)
    if q.ndim in (2, 3) and len(q) > 0 and embodiments and any(emb.kinematic_joints for emb in embodiments):
        from dg_primitives import kinematic_tree_from_embodiment

        trees = []
        offset = 0
        for r_idx, emb in enumerate(embodiments):
            width = len(emb.joint_names)
            if emb.kinematic_joints:
                tree = kinematic_tree_from_embodiment(emb)
                order = [emb.joint_names.index(n) for n in tree.active_joint_names]
                trees.append((r_idx, emb, tree, offset, width, order))
            offset += width
        if trees:
            r0, emb0, tree0, off0, wid0, ord0 = trees[0]
            end_slice = _robot_q_slice(q, len(q) - 1, r0, off0, wid0)
            if end_slice is not None and np.all(np.isfinite(end_slice)):
                end_frames = tree0.link_transforms(end_slice[ord0], emb0.base_pose_world)
                palm_xyz = end_frames[emb0.palm_link][:3, 3]
                diag["end_palm_x_m"] = round(float(palm_xyz[0]), 5)
                diag["end_palm_y_m"] = round(float(palm_xyz[1]), 5)
                diag["end_palm_z_m"] = round(float(palm_xyz[2]), 5)
            if poses.ndim == 3 and len(t_idx) > 0 and max(t_idx) < poses.shape[1]:
                best_dist = math.inf
                best_tick = 0
                n_ticks = min(len(q), len(poses))
                for tick in range(n_ticks):
                    t_centers = poses[tick, t_idx, :3]
                    for r_idx, emb, tree, off, wid, order in trees:
                        q_slice = _robot_q_slice(q, tick, r_idx, off, wid)
                        if q_slice is None or not np.all(np.isfinite(q_slice)):
                            continue
                        frames = tree.link_transforms(q_slice[order], emb.base_pose_world)
                        for tip in emb.fingertip_links:
                            if tip not in frames:
                                continue
                            tip_xyz = frames[tip][:3, 3]
                            d = float(np.min(np.linalg.norm(t_centers - tip_xyz, axis=1)))
                            if d < best_dist:
                                best_dist = d
                                best_tick = tick
                if math.isfinite(best_dist):
                    diag["min_tip_to_target_m"] = round(best_dist, 5)
                    diag["min_tip_tick"] = int(best_tick)
    return diag


def verdict_public_metrics(verdict, reason: str, steps: int, *, failed: bool = False,
                           scene=None, record=None) -> dict:
    policy_failed = failed or reason in ("policy_error", "timeout", "memory_exceeded")
    merged = dict(verdict.metrics)
    merged.update(_episode_diagnostics(scene, record))
    return public_metrics(dict(
        merged,
        success=bool(verdict.success and not policy_failed),
        failures=["policy_error"] if policy_failed else list(verdict.failed_checks),
        termination=reason,
        steps=steps,
    ))


def asset_allowed_root(urdf_root: Path) -> Path:
    configured = os.environ.get("AG_ASSET_ALLOWED_ROOT")
    if not configured:
        return urdf_root
    allowed = Path(configured)
    if allowed.is_symlink() or not allowed.is_dir():
        raise BoundaryViolationError("invalid AG_ASSET_ALLOWED_ROOT")
    resolved = allowed.resolve(strict=True)
    if resolved == resolved.parent:
        raise BoundaryViolationError("AG_ASSET_ALLOWED_ROOT cannot be filesystem root")
    if not urdf_root.resolve(strict=True).is_relative_to(resolved):
        raise BoundaryViolationError("urdf_root outside AG_ASSET_ALLOWED_ROOT")
    return resolved
PACKAGES = tuple(str(p) for p in PUBLIC[:3])
TASKS = {**ENTRIES, "T2": "t2_functional", "T4": "t4_tiny", "T7": "t7_in_box"}
SOURCE = re.compile(r"(skills|entries)/([A-Za-z_]\w*\.pyi?|py\.typed)", re.ASCII)
METRICS = (
    "min_lift_m", "min_clearance_m", "max_penetration_m", "max_penetration_tick", "max_tilt_deg",
    "min_left_share", "max_left_share", "direct_supported_targets", "mediated_supported_targets",
    "peak_fixture_contact_n", "lowest_target_z_m", "reset_drift_m", "hold_frames",
    "target_max_lift_m", "target_final_lift_m", "target_max_disp_m", "target_early_disp_m",
    "min_tip_to_target_m", "min_tip_tick", "max_joint_tracking_err_rad",
    "end_palm_x_m", "end_palm_y_m", "end_palm_z_m",
    "max_cmd_arm_vel_rad_s", "max_meas_arm_vel_rad_s", "max_cmd_hand_vel_rad_s", "max_meas_hand_vel_rad_s",
    "max_cmd_arm_accel_rad_s2", "max_meas_arm_accel_rad_s2", "max_cmd_hand_accel_rad_s2",
    "max_cmd_arm_jerk_rad_s3", "rms_cmd_arm_jerk_rad_s3", "max_cmd_hand_jerk_rad_s3",
    "max_meas_arm_accel_peak_rad_s2", "peak_hand_impact_impulse_ns",
    "peak_robot_force_n", "sustained_robot_force_n", "max_forbidden_disp_m", "max_protected_disp_m",
    "peak_arm_contact_n", "peak_table_contact_n", "peak_hand_impact_n", "peak_hand_crush_n",
)
FAILURES = frozenset("""
    empty_hold invalid_record external_support lost_contact no_contact requires_two_robots
    left_no_contact right_no_contact left_no_support right_no_support load_share
    invalid_support_metadata missing_direct_support support_chain reset_drift penetration
    lost_lift no_lift clearance tilt extra_pick protected_disturbed spill policy_error
    not_extracted shelf_collision wall_jamming
    excessive_velocity excessive_acceleration jerky_motion arm_collision table_collision hard_impact excessive_robot_force
""".split())
TERMINATIONS = {"submitted_pending_judgment", "pending_judgment", "policy_error", "timeout",
                "memory_exceeded", "gave_up", "completed", "terminated", "step_limit"}


def public_metrics(row: dict) -> dict:
    if (type(row["success"]) is not bool or type(row["steps"]) is not int or row["steps"] < 0
            or not isinstance(row["failures"], list) or any(f not in FAILURES for f in row["failures"])):
        raise ValueError("invalid evaluation")
    reason = row["termination"]
    result = dict(success=row["success"], failures=row["failures"], steps=row["steps"],
                  termination=reason if reason in TERMINATIONS else "terminated")
    for name in METRICS:
        if name in row:
            if type(row[name]) not in (int, float) or not math.isfinite(row[name]):
                raise ValueError("invalid measurement")
            result[name] = row[name]
    return result


def snapshot(root: Path, *, library: bool = False) -> dict[str, str]:
    """Pin each directory before opening files while the coding process can still edit them."""
    files = {}
    remaining = 4 << 20
    for package in ("entries", "skills"):
        folder = root / package / "src" / package if library else root / package
        directory = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name in os.listdir(directory):
                key = f"{package}/{name}"
                if not SOURCE.fullmatch(key):
                    continue
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError("unsafe candidate file")
                    data = stream.read(remaining + 1)
                    remaining -= len(data)
                    if remaining < 0 or len(files) >= 512:
                        raise ValueError("candidate too large")
                    files[key] = data.decode()
        finally:
            os.close(directory)
        if f"{package}/__init__.py" not in files:
            raise ValueError("missing package")
    return files


def materialize(root: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        if not SOURCE.fullmatch(name):
            raise ValueError("invalid candidate path")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as stream:
            stream.write(source)


def digest(files: dict) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def initial_policy_files(root: Path, *, task: str, shared_entry: bool, zero_shot_hands: tuple[str, ...]) -> dict[str, str]:
    files = snapshot(root, library=True)
    if task in ("T2", "T4"):
        files.setdefault(f"entries/{TASKS[task]}.py", files["entries/t1_general.py"].replace("TaskId.T1", f"TaskId.{task}"))
    if shared_entry or "shadow" in zero_shot_hands:
        files.pop("entries/shadow_cap.py", None)
    return files


@dataclass(frozen=True)
class Case:
    task: str
    hand: str
    engine: str
    seed: int
    fold: int
    validation: bool
    fixture: bool = False
    split: str = "train"
    track: str = "G1"
    clutter_mode: str = "random_drop"
    shared_entry: bool = False
    scale_profile: str | None = None
    funnel: bool = False
    focal_asset_id: str | None = None
    clutter_tier: str | None = None
    t5_recipe: str | None = None

    def __post_init__(self):
        check_t5_case(self.task, self.seed, self.t5_recipe)
        if self.t5_recipe and (self.fixture or self.scale_profile not in (None, "nominal")):
            raise ValueError("fixed T5 recipes require nominal mesh scenes")
        if self.clutter_tier is not None and (not self.validation or self.fixture or self.task != "T3"
                                              or self.clutter_tier not in ("sparse", "dense", "ultra")):
            raise ValueError("clutter_tier requires T3 validation")
        if type(self.fixture) is not bool or (self.fixture and self.engine != "cpu"):
            raise ValueError("invalid fixture mode")
        if self.scale_profile is not None:
            from eval_suite import PROFILES

            if (not self.validation or self.fixture or self.scale_profile not in PROFILES
                    or self.task not in ("T3", "T5", "T6", "T7")):
                raise ValueError("scale profiles require core task train validation")
        if type(self.shared_entry) is not bool:
            raise ValueError("invalid shared_entry flag")
        if self.split != "train" or self.track != "G1" or self.clutter_mode != "random_drop":
            raise ValueError("only G1 train requests are allowed")
        object.__setattr__(self, "hand", canonical_id(self.hand))
        if type(self.funnel) is not bool or (self.funnel and self.fold not in ((3, 4) if self.validation else (3,))):
            raise ValueError("invalid funnel partition")
        if self.focal_asset_id is not None and (not self.validation or self.fixture or self.scale_profile
                                                or not isinstance(self.focal_asset_id, str) or not self.focal_asset_id):
            raise ValueError("invalid frozen target")
        if (self.task not in TASKS and not (self.task == "T1" and self.focal_asset_id)
                or self.engine not in ("cpu", "isaac") or type(self.validation) is not bool
                or type(self.seed) is not int or self.seed < 0
                or type(self.fold) is not int or self.fold not in range(5)):
            raise ValueError("invalid training case")

    @property
    def partition(self) -> str:
        return "tier0" if self.fixture else "train"

    @property
    def entry(self) -> str:
        if self.hand == "shadow" and not self.shared_entry:
            return "shadow_cap"
        if self.task == "T7":
            return "t7_in_cabinet" if self.seed % 3 == 1 else "t7_in_box"
        return "t1_general" if self.task == "T1" else TASKS[self.task]


@lru_cache
def pool(fixture: bool, fold: int, validation: bool, *, include_derived: bool = False) -> tuple:
    if not fixture:
        from catalog import training

        assets = (a for a in training()[0].list_assets("train")
                  if include_derived or (not a.parent_id and a.base_model_id in ("", a.asset_id)))
    else:
        assets = AssetRegistry.load_tier0_catalog().list_assets("tier0")
    selected = tuple(a for a in assets if (compute_cap_train_fold(a.group_id) == fold) == validation)
    if not selected:
        raise ValueError("empty asset fold")
    return selected


def _case_assets(case: Case) -> tuple[list[AssetEntry], bool]:
    derived = not case.validation and os.environ.get("DG_BROAD_TRAIN_DERIVED") == "1"
    assets = (wiring.tier_assets(case.fold, case.validation, derived) if case.funnel and not case.fixture
              else pool(case.fixture, case.fold, case.validation, include_derived=derived))
    if case.fixture:
        if case.hand != "xhand":
            raise ValueError("smoke requires XHand")
        return list(assets), False
    rng = random.Random(case.seed)
    return rng.sample(assets, min(8, len(assets))), derived


def _compiler_from_assets(selected: list[AssetEntry], derived: bool) -> TaskCompiler:
    if derived:
        from catalog import training
        from eval_suite import _Selection

        class TrainSelection(_Selection):
            def get_asset(self, asset_id):
                return self.view.get(asset_id)

        return TaskCompiler(TrainSelection(training()[0], selected))
    registry = AssetRegistry()
    for robot in AssetRegistry.load_tier0_catalog().list_embodiments(admitted_only=True):
        registry.admit_embodiment(robot)
    for asset in selected:
        registry.register_asset(asset)
    return TaskCompiler(registry)


def compiler_for(case: Case) -> TaskCompiler:
    selected, derived = _case_assets(case)
    if not case.fixture:
        for i, asset in enumerate(selected):
            meta = asset.metadata
            if not meta["urdf_root"] or not meta["urdf_relpath"]:
                raise ValueError("train collision geometry required")
            root = Path(meta["urdf_root"])
            allowed = asset_allowed_root(root)
            shape = load_urdf_collision_geometry(root / meta["urdf_relpath"], allowed_root=allowed)
            selected[i] = replace(asset, bbox_extents_m=shape.bbox_extents_m, vertices_local_m=shape.vertices_local_m)
    return _compiler_from_assets(selected, derived)


@dataclass(frozen=True, kw_only=True)
class _WorkbenchTrainScene(CompiledSceneSpec):
    workbench_meshes: dict
    robot_paths: tuple[Path, ...]
    physics: dict


def _urdf_inertia(urdf_path: Path, mass_kg: float, bbox_extents_m: tuple[float, float, float]) -> tuple[float, float, float]:
    try:
        if urdf_path.is_file() and not urdf_path.is_symlink():
            body = ET.parse(urdf_path).find(".//inertial")
            inert = body.find("inertia") if body is not None else None
            source = body.find("mass") if body is not None else None
            if inert is not None and source is not None:
                source_mass_kg = float(source.get("value", "0"))
                vals = tuple(float(inert.get(k, "0")) for k in ("ixx", "iyy", "izz"))
                ixx, iyy, izz = vals
                if (math.isfinite(source_mass_kg) and source_mass_kg > 0.
                        and math.isfinite(mass_kg) and mass_kg > 0.
                        and all(math.isfinite(v) and v > 0.0 for v in vals)
                        and ixx + iyy >= izz - 1e-12
                        and ixx + izz >= iyy - 1e-12
                        and iyy + izz >= ixx - 1e-12):
                    # INVARIANT: Changing density at fixed geometry preserves each squared radius of gyration I/m.
                    scaled = tuple(v * (mass_kg / source_mass_kg) for v in vals)
                    if all(math.isfinite(s) and s > 0. for s in scaled):
                        return scaled
    except (ET.ParseError, OSError, ValueError, LookupError):
        pass
    ex, ey, ez = (max(0.005, float(v)) for v in bbox_extents_m)
    m = max(0.01, float(mass_kg))
    return (
        max(1e-6, m * (ey * ey + ez * ez) / 12.0),
        max(1e-6, m * (ex * ex + ez * ez) / 12.0),
        max(1e-6, m * (ex * ex + ey * ey) / 12.0),
    )


def _ground_object_spawn(obj: dict, *, center_xy: bool, table_height_m: float = 0.0) -> dict:
    if obj.get("hidden_props", {}).get("fixed", False):
        return obj
    verts = obj.get("vertices_local_m")
    if verts is None:
        return obj
    arr = np.asarray(verts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != 3 or not np.all(np.isfinite(arr)):
        return obj
    pose = tuple(float(v) for v in obj["spawn_pose"])
    if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
        raise ValueError("invalid object spawn_pose")
    qw, qx, qy, qz = pose[3:7]
    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not math.isfinite(qnorm) or qnorm < 1e-8:
        raise ValueError("invalid object spawn quaternion")
    qw, qx, qy, qz = qw / qnorm, qx / qnorm, qy / qnorm, qz / qnorm
    rot = np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )
    rot_verts = arr @ rot.T
    z_min = float(rot_verts[:, 2].min())
    dx = 0.0
    dy = 0.0
    if center_xy:
        mid_xy = 0.5 * (rot_verts[:, :2].min(axis=0) + rot_verts[:, :2].max(axis=0))
        dx = -float(mid_xy[0])
        dy = -float(mid_xy[1])
    z = float(table_height_m) - z_min + 0.0005
    return dict(obj, spawn_pose=(pose[0] + dx, pose[1] + dy, z, qw, qx, qy, qz))


def _prepare_train_mesh_obj(obj: dict, asset, urdf_path: Path, allowed: Path) -> dict:
    shape = load_urdf_collision_geometry(urdf_path, allowed_root=allowed)
    hidden = dict(obj.get("hidden_props", {}))
    mass_kg = float(hidden.get("mass_kg", obj.get("mass_kg", 0.25)))
    hidden["fixed"] = False
    hidden["mass_kg"] = max(0.02, mass_kg)
    pieces = tuple(
        tuple(tuple(float(c) for c in pt) for pt in (getattr(piece, "vertices_local_m", None) or piece.vertices_link_m))
        for piece in shape.pieces
    )
    base_model_id = asset.metadata.get("source_base_model_id") or asset.base_model_id or asset.asset_id
    parent_id = asset.metadata.get("source_parent_id", asset.parent_id)
    return dict(
        obj,
        base_model_id=base_model_id,
        parent_id=parent_id,
        group_id=asset.group_id,
        split_name=asset.split_name,
        render_urdf_path=str(urdf_path),
        tabletop_scale=1.0,
        mesh_pieces=pieces,
        vertices_local_m=shape.vertices_local_m,
        bbox_extents_m=shape.bbox_extents_m,
        mass_kg=hidden["mass_kg"],
        diagonal_inertia_kg_m2=_urdf_inertia(urdf_path, hidden["mass_kg"], shape.bbox_extents_m),
        hidden_props=hidden,
    )


def _orient_flat_carrier(obj: dict) -> dict:
    ext = np.asarray(obj["bbox_extents_m"], dtype=float)
    order = np.argsort(ext)
    src_z, src_x, src_y = int(order[0]), int(order[1]), int(order[2])
    rot = np.zeros((3, 3), dtype=float)
    rot[0, src_x] = 1.0
    rot[1, src_y] = 1.0
    rot[2, src_z] = 1.0
    if np.linalg.det(rot) < 0:
        rot[0, :] *= -1.0
    raw_pieces = [np.asarray(piece, dtype=float) @ rot.T for piece in obj["mesh_pieces"]]
    all_pts = np.vstack(raw_pieces)
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    pieces = tuple(
        tuple(tuple(float(v) for v in (arr[k] - center)) for k in range(len(arr)))
        for arr in raw_pieces
    )
    verts = tuple(pt for piece in pieces for pt in piece)
    inertia = np.asarray(obj["diagonal_inertia_kg_m2"], dtype=float)
    new_inertia = tuple(float(inertia[idx]) for idx in (src_x, src_y, src_z))
    return dict(
        obj,
        render_urdf_path="",
        mesh_pieces=pieces,
        vertices_local_m=verts,
        bbox_extents_m=tuple(float(v) for v in np.ptp(np.asarray(verts, dtype=float), axis=0)),
        diagonal_inertia_kg_m2=new_inertia,
        spawn_pose=(obj["spawn_pose"][0], obj["spawn_pose"][1], obj["spawn_pose"][2], 1.0, 0.0, 0.0, 0.0),
    )


def _build_train_carrier(
    obj: dict,
    handled: bool,
    *,
    prepared: bool = False,
    allow_sealed_eval: bool = False,
) -> dict:
    import itertools
    from dg_tasks import rescale_tabletop_object

    flat = _orient_flat_carrier(obj)
    width = 0.225 if handled else 0.275
    ey = max(float(flat["bbox_extents_m"][1]), 0.02)
    factor = 1.0 if prepared else float(np.clip(width / ey, 0.25, 5.0))
    scaled = rescale_tabletop_object(flat, factor, allow_sealed_eval=allow_sealed_eval)
    pieces = list(scaled["mesh_pieces"])
    inertia = np.asarray(scaled["diagonal_inertia_kg_m2"], dtype=float).copy()
    mass = scaled["hidden_props"]["mass_kg"] if prepared else float(np.clip(scaled["hidden_props"]["mass_kg"], 0.12, 0.65))
    mass_ratio = mass / max(float(scaled["hidden_props"]["mass_kg"]), 1e-6)
    inertia *= mass_ratio
    grips = []
    if handled:
        corners = np.asarray(list(itertools.product((-0.5, 0.5), repeat=3)), dtype=float)
        radius = float(scaled["bbox_extents_m"][1]) / 2.0
        z_handle = 0.22 * float(scaled["bbox_extents_m"][2])
        for side in (-1, 1):
            for x in (-0.036, 0.036):
                grips.append(((x, side * (radius + 0.009), z_handle), (0.014, 0.072, 0.016)))
            grips.append(((0.0, side * (radius + 0.045), z_handle), (0.086, 0.017, 0.016)))
        for origin, dims in grips:
            p, size = np.array(origin, dtype=float), np.array(dims, dtype=float)
            pts = tuple(tuple(float(c) for c in row) for row in (corners * size + p))
            pieces.append(pts)
            kg = float(np.prod(size) * 850.0)
            mass += kg
            inertia += kg * (((size @ size) - size**2) / 12.0 + (p @ p) - p**2)
    vertices = tuple(pt for piece in pieces for pt in piece)
    v_arr = np.asarray(vertices, dtype=float)
    z_min = float(v_arr[:, 2].min())
    mid_xy = 0.5 * (v_arr[:, :2].min(axis=0) + v_arr[:, :2].max(axis=0))
    return dict(
        scaled,
        name="target_0",
        role="target",
        render_urdf_path="",
        spawn_pose=(0.425 - float(mid_xy[0]), 0.0 - float(mid_xy[1]), 0.002 - z_min, 1.0, 0.0, 0.0, 0.0),
        mesh_pieces=tuple(pieces),
        vertices_local_m=vertices,
        bbox_extents_m=tuple(float(v) for v in np.ptp(v_arr, axis=0)),
        diagonal_inertia_kg_m2=tuple(float(v) for v in inertia),
        mass_kg=mass,
        hidden_props={**scaled["hidden_props"], "mass_kg": mass},
        grip_boxes=tuple(grips),
    )


def _build_train_cluster(targets: list[dict], protected: dict, work_surface_z_m: float = 0.0,
                         *, allow_sealed_eval: bool = False) -> list[dict]:
    from dg_primitives import quat_wxyz_to_matrix
    from dg_tasks import rescale_tabletop_object

    n = len(targets)
    if not 2 <= n <= 6:
        raise ValueError("expected two to six targets")
    spawn_z = float(work_surface_z_m) + 0.002
    span = {2: 0.040, 3: 0.035, 4: 0.032, 5: 0.028, 6: 0.028}[n]
    rows = 2 if n == 2 else math.ceil(n / 2)
    cols = math.ceil(n / rows)

    def _bounds(item: dict) -> tuple[np.ndarray, np.ndarray]:
        rot = quat_wxyz_to_matrix(item["spawn_pose"][3:])
        pts = np.asarray(item["vertices_local_m"], dtype=float) @ rot.T
        return pts.min(axis=0), pts.max(axis=0)

    def _place(item: dict, x: float, y: float, idx: int, role: str) -> dict:
        lo, hi = _bounds(item)
        mid = 0.5 * (lo + hi)
        pose = (float(x - mid[0]), float(y - mid[1]), float(spawn_z - lo[2])) + tuple(item["spawn_pose"][3:])
        return dict(item, name=f"{role}_{idx}", role=role, spawn_pose=pose)

    out: list[dict] = []
    for i, item in enumerate(targets):
        lo, hi = _bounds(item)
        dx, dy, dz = (hi - lo).tolist()
        if dz <= 0.:
            raise ValueError("degenerate cluster target")
        factor = min(span / max(dx, dy, 1e-3), .072 / dz)
        scaled = rescale_tabletop_object(item, factor, allow_sealed_eval=allow_sealed_eval)
        sx = max(1., .018 / max(dx * factor, 1e-4))
        sy = max(1., .018 / max(dy * factor, 1e-4))
        sz = max(1., .030 / max(dz * factor, 1e-4))
        if max(sx, sy, sz) > 1.:
            vol_scale = sx * sy * sz
            rot = quat_wxyz_to_matrix(scaled["spawn_pose"][3:])
            transform = rot.T @ np.diag([sx, sy, sz]) @ rot

            def stretch_points(points):
                return tuple(map(tuple, (np.asarray(points) @ transform).tolist()))

            scaled["vertices_local_m"] = stretch_points(scaled["vertices_local_m"])
            scaled["mesh_pieces"] = tuple(stretch_points(piece) for piece in scaled["mesh_pieces"])
            scaled["bbox_extents_m"] = tuple(np.ptp(scaled["vertices_local_m"], axis=0).tolist())
            hidden = scaled["hidden_props"]
            hidden["mass_kg"] *= vol_scale
            com_keys = ("com_x_m", "com_y_m", "com_z_m")
            com = transform @ [hidden.get(k, 0.) for k in com_keys]
            hidden.update(zip(com_keys, com.tolist(), strict=True))
            if "com_offset_m" in scaled:
                scaled["com_offset_m"] = tuple((transform @ scaled["com_offset_m"]).tolist())
            # INVARIANT: Inertia is the trace of the mass second moment times identity minus that moment.
            inertia = np.diag(scaled["diagonal_inertia_kg_m2"])
            moment = np.maximum(0.0, np.eye(3) * np.trace(inertia) / 2 - inertia)
            moment = vol_scale * transform @ moment @ transform.T
            scaled["diagonal_inertia_kg_m2"] = tuple((np.trace(moment) - moment.diagonal()).tolist())
        mass = scaled["hidden_props"]["mass_kg"]
        bounded = min(.18, max(.02, mass))
        if bounded != mass:
            scaled["diagonal_inertia_kg_m2"] = tuple(v * (bounded / mass) for v in scaled["diagonal_inertia_kg_m2"])
        scaled["mass_kg"] = scaled["hidden_props"]["mass_kg"] = bounded
        if n == 3:
            pitch = span + 0.002
            tri_offsets = ((-0.5 * pitch, -0.5 * pitch), (-0.5 * pitch, 0.5 * pitch), (0.5 * pitch, 0.0))
            x = 0.435 + tri_offsets[i][0]
            y = -0.045 + tri_offsets[i][1]
        else:
            col, row = divmod(i, rows)
            count = min(rows, n - col * rows)
            x = 0.435 + (col - (cols - 1) / 2.0) * (span + 0.002)
            y = -0.045 + (row - (count - 1) / 2.0) * (span + 0.002)
        out.append(_place(scaled, x, y, i, "target"))
    out.append(_place(protected, 0.655, 0.035, n, "protected"))
    return out


def _box_shoulder_rad(rig: str, deep: bool) -> float:
    parts = rig.removesuffix("_right").split("__")
    if len(parts) != 3:
        return 0.
    arm, adapter, hand = parts
    if hand != "linkerhand_l30":
        return 0.
    if deep and adapter == "bent_45deg" and arm in ("panda", "xarm6", "ur5e", "z1"):
        return -.20 if arm == "ur5e" else -.12
    if adapter in ("straight_0deg", "sharpa_wrist") and arm in ("panda", "xarm6", "ur5e", "ur10e"):
        return -.60 if (arm, adapter) == ("ur10e", "straight_0deg") else -.50
    if adapter == "yaw_45deg" and arm in ("panda", "xarm6"):
        return -.50
    return 0.


def _box_home(emb, home, fixtures, *, allow_fallback: bool = False):
    from dg_primitives import kinematic_tree_from_embodiment

    if allow_fallback and not getattr(emb, "kinematic_joints", ()):
        return home
    tree = kinematic_tree_from_embodiment(emb)
    order = [emb.joint_names.index(name) for name in tree.active_joint_names]
    panels = [(np.array(f["center_m"]), np.array(f["size_m"]) / 2) for f in fixtures]
    if panels and not allow_fallback:
        delta = _box_shoulder_rad(emb.embodiment_id, max(half[2] for _, half in panels) >= .10)
        if delta:
            shoulder = home[1] + delta
            if not emb.joint_limits_rad[1][0] <= shoulder <= emb.joint_limits_rad[1][1]:
                raise ValueError("box shoulder outside joint limits")
            home = (home[0], shoulder, *home[2:])
    for offset in (0., -.12, .12, -.20, .20, -.28, .28, -.36, .36, -.50, .50, -.65, .65, -.80, .80, -.95, .95, -1.15, 1.15, -1.35, 1.35):
        q = (home[0] + offset, *home[1:])
        if not emb.joint_limits_rad[0][0] <= q[0] <= emb.joint_limits_rad[0][1]:
            continue
        frames = tree.link_transforms(np.asarray(q)[order], emb.base_pose_world)
        spheres = [(frames[name][:3, :3] @ center + frames[name][:3, 3], radius)
                   for name, center, radius in emb.link_collision_spheres if name in frames]
        if all(np.linalg.norm(np.maximum(np.abs(point - center) - half, 0.)) > radius + .005
               for point, radius in spheres for center, half in panels):
            return q
    if allow_fallback:
        return home
    raise ValueError("no collision-free box home")


def _installation(case):
    from environment import installation

    return installation(Path(os.environ["AG_ROBOTS_ROOT"]).resolve(), case.hand, case.task == "T6")


_CLUTTER_SHOULDER_OFFSET_RAD = {
    "z1__sharpa_wrist__linkerhand_l30_right": -.5,
    "ur10e__straight_0deg__linkerhand_l30_right": -.35,
}


def _rig_fields(rig, metadata, *, task: str):
    homes = rig.homes
    if task == "T3" and len(homes) == 1 and rig.embodiments[0].embodiment_id in _CLUTTER_SHOULDER_OFFSET_RAD:
        body = rig.embodiments[0]
        home = homes[0]
        shoulder = home[1] + _CLUTTER_SHOULDER_OFFSET_RAD[body.embodiment_id]
        if not body.joint_limits_rad[1][0] <= shoulder <= body.joint_limits_rad[1][1]:
            raise ValueError("clutter shoulder outside joint limits")
        homes = ((home[0], shoulder, *home[2:]),)
    scene_type = metadata.get("scene_type")
    if scene_type in ("deep_box", "shelf") and metadata.get("confined_fixtures"):
        homes = tuple(_box_home(emb, home, metadata["confined_fixtures"], allow_fallback=(scene_type == "shelf"))
                      for emb, home in zip(rig.embodiments, homes, strict=True))
    return dict(embodiments=rig.embodiments, initial_robot_q=homes, embodiment_urdf_sha256s=rig.digests)


class TrainCompiler:
    """Generate unversioned training scenes from disjoint groups, including distractors."""

    def __init__(self, case: Case):
        self.case = case
        self.last_scene = None

    def compile_episode(self, task_id, split_name, seed, track, mode):
        case = self.case
        expected = case.partition
        if (task_id, split_name, seed, track) != (TaskId(case.task), expected, case.seed, TRACK):
            raise ValueError("case mismatch")
        case = wiring.bind_validation(case)
        if case.focal_asset_id or wiring.development_focal(case):
            self.last_scene = wiring.frozen_scene(case, task_id, split_name, seed, track, mode)
            return self.last_scene
        if case.scale_profile:
            from eval_suite import compile_validation

            scene = compile_validation(case, task_id, track, mode)
        else:
            compiler = compiler_for(case)
            scene = compiler.compile_episode(task_id, split_name, seed, track, mode, **clutter_tier_options(case))
        for obj in scene.objects:
            held = compute_cap_train_fold(obj["group_id"]) == case.fold
            if (case.funnel and case.validation and case.fold == 3 and not case.fixture
                    and wiring.eval_funnel._tier(obj["group_id"]) == "T3"):
                raise BoundaryViolationError("audit asset in confirmation")
            if obj["split_name"] != expected or held != case.validation:
                raise BoundaryViolationError("asset outside training partition")
        if case.task == "T3" and scene.task_metadata.get("clutter_generation") != case.clutter_mode:
            raise ValueError("random drop required")
        if case.engine == "cpu" and case.hand == "xhand":
            if os.environ.get("AG_ROBOTS_ROOT"):
                scene = replace(scene, **_rig_fields(_installation(case), scene.task_metadata, task=case.task))
            self.last_scene = scene
            return scene
        from tabletop_spec import SPEC

        rig = _installation(case)
        random_drop = scene.task_metadata.get("clutter_generation") == "random_drop"
        already_grounded = random_drop or scene.task_metadata.get("scene_type") == "shelf"
        if case.scale_profile:
            objects = list(scene.objects)
        elif case.task == "T5" and len(scene.objects) >= 3:
            prepared = []
            for obj in scene.objects:
                asset = compiler.asset_registry.get_asset(obj["asset_id"])
                meta = asset.metadata
                urdf_root = Path(meta["urdf_root"])
                allowed = asset_allowed_root(urdf_root)
                urdf_path = urdf_root / meta["urdf_relpath"]
                prepared.append(_prepare_train_mesh_obj(obj, asset, urdf_path, allowed))
            target_objs = [prepared[i] for i in scene.target_indices]
            prot_idx = scene.protected_indices[0] if scene.protected_indices else len(prepared) - 1
            objects = _build_train_cluster(target_objs, prepared[prot_idx], float(SPEC.get("work_surface_z_m", 0.0)))
        elif case.task == "T6" and len(scene.objects) == 1:
            obj = scene.objects[0]
            asset = compiler.asset_registry.get_asset(obj["asset_id"])
            meta = asset.metadata
            urdf_root = Path(meta["urdf_root"])
            allowed = asset_allowed_root(urdf_root)
            urdf_path = urdf_root / meta["urdf_relpath"]
            handled = scene.task_metadata.get("subtask") == "6A_handled_carriers"
            objects = [_build_train_carrier(_prepare_train_mesh_obj(obj, asset, urdf_path, allowed), handled)]
        else:
            objects = []
            for obj in scene.objects:
                meta = compiler.asset_registry.get_asset(obj["asset_id"]).metadata
                urdf_root = Path(meta["urdf_root"])
                allowed = asset_allowed_root(urdf_root)
                urdf_path = urdf_root / meta["urdf_relpath"]
                mass_kg = float(obj.get("hidden_props", {}).get("mass_kg", obj.get("mass_kg", 0.25)))
                enriched = dict(
                    obj,
                    urdf_path=str(urdf_path),
                    urdf_root=str(allowed),
                    diagonal_inertia_kg_m2=_urdf_inertia(urdf_path, mass_kg, obj["bbox_extents_m"]),
                )
                if not already_grounded:
                    enriched = _ground_object_spawn(enriched, center_xy=False, table_height_m=scene.table_height_m)
                objects.append(enriched)
        metadata = dict(
            scene.task_metadata,
            table_bounds=(0.12, 0.94, 0.50, 0.02),
            engine=case.engine,
            right_hand=case.hand,
            require_urdf=True,
        )
        if not random_drop:
            metadata["settle_steps"] = int(SPEC.get("settle_steps", 240))
            metadata["settle_updates_spawn_poses"] = True
        if case.engine == "isaac":
            metadata["isaac_version"] = isaac_version()
        base_kwargs = {f.name: getattr(scene, f.name) for f in fields(CompiledSceneSpec)}
        base_kwargs.update(
            **_rig_fields(rig, metadata, task=case.task),
            objects=tuple(objects),
            task_metadata=metadata,
        )
        compiled = _WorkbenchTrainScene(
            **base_kwargs,
            workbench_meshes=dict(rig.workbench_meshes),
            robot_paths=tuple(rig.paths),
            physics=dict(SPEC["physics"]),
        )
        self.last_scene = compiled
        return compiled


def policy_entrypoint(root: Path, case: Case) -> str:
    entrypoint = f"entries.{case.entry}:run_episode"
    if not case.validation:
        wrapper = "_dev_" + secrets.token_hex(8)
        (root / f"entries/{wrapper}.py").write_text(wiring.dev_wrapper_source(case.entry))
        entrypoint = f"entries.{wrapper}:run_episode"
    return entrypoint


def local_eval(case: Case, files: dict, sim, output: Path, key: bytes, python: str, *,
               require_namespace_strict: bool = False, compiler: TrainCompiler | None = None) -> dict:
    iso, strict_ns = policy_isolation_config(require_namespace_strict or case.scale_profile is not None)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        materialize(root, files)
        entrypoint = policy_entrypoint(root, case)
        sandbox = SubprocessPolicySandbox(
            (*PACKAGES, root), entrypoint, timeout_s=260.0, python_executable=python,
            isolation=iso)
        compiler = compiler or TrainCompiler(case)
        runner = EpisodeRunner(compiler, sim, TrackProjector(), EpisodeJudge(),
                               GatewaySession, signing_key=key, submission_id=digest(files))
        result = runner.run_episode(TaskId(case.task), case.partition,
                                    case.seed, TRACK, ExecutionMode.FROZEN_POLICY, sandbox=sandbox,
                                    bundle_dir=output, raise_on_policy_error=False)
        verify_isolation_report(result.isolation_report, strict_ns)
        metrics = verdict_public_metrics(
            result.verdict, result.summary.reason, len(result.record.q) - 1,
            scene=compiler.last_scene, record=result.record,
        )
        if case.t5_recipe:
            metrics.update(scene_geometry_summary(compiler.last_scene))
            check_t5_receipt(metrics, case.t5_recipe)
        tick = getattr(sim, "last_max_penetration_tick", None)
        if isinstance(tick, (int, np.integer)) and tick >= 0:
            metrics["max_penetration_tick"] = int(tick)
        if not case.validation:
            from cap_diagnostics import build_causal_diagnostics, trace_diagnostics
            from isaac_rpc_bridge import _encode_array, _pack_trace, _save_trace

            trace = _pack_trace(case, compiler.last_scene, result.record, metrics.copy(), output.name)
            if result.record.link_names and result.record.link_forces_n is not None:
                trace.update(link_names=list(result.record.link_names),
                             link_forces_n=_encode_array(result.record.link_forces_n))
            metrics["policy_debug"] = debug_rows(sandbox.last_stderr_tail.splitlines())
            metrics["trace_path"] = str(_save_trace(output, case, trace))
            diagnostics = build_causal_diagnostics(compiler.last_scene, result.record, metrics, result.verdict)
            metrics["diagnostics"] = trace_diagnostics(trace, diagnostics=diagnostics)
        return metrics


def signing_key(out: Path) -> bytes:
    path = out / ".signing-key"
    if path.is_symlink():
        raise ValueError("invalid signing key")
    if not path.exists():
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(secrets.token_bytes(32))
    return path.read_bytes()


def simulator(stack: ExitStack, engine: str):
    if engine == "cpu":
        return DeterministicCpuSimBackend()
    return stack.enter_context(IsolatedBatchBackend("isaac", 1)).slot(0)


def worker(args) -> None:
    request = json.load(sys.stdin)
    if request.keys() != {"case", "files"}:
        raise ValueError("invalid request")
    case = Case(**request["case"])
    if case.engine == "isaac" and not args.policy_python:
        raise ValueError("Isaac requires --policy-python")
    out = args.out / secrets.token_hex(16)
    out.mkdir(parents=True, mode=0o700)
    with ExitStack() as stack:
        result = local_eval(case, request["files"], simulator(stack, case.engine), out,
                            signing_key(out), args.policy_python or sys.executable,
                            require_namespace_strict=args.require_namespace_strict)
    print(json.dumps(result, allow_nan=False))


def debug_rows(lines):
    return wiring.decode_debug_rows(lines)


def dev_trace(path, case):
    trace = json.loads(Path(path).read_text())
    if (case.validation or trace.get("validation") is not False
            or any(trace.get(k) != getattr(case, k) for k in ("task", "hand", "seed"))):
        raise ValueError("mismatched development trace")
    check_t5_identity(trace, case.t5_recipe)
    return trace


def evaluate(case: Case, files: dict, *, args, sim, key: bytes, output: Path) -> dict:
    if wiring.use_router(args):
        response = wiring.route_case(args, case, files, case.seed, output=output)
    elif not args.remote_eval_cmd:
        return local_eval(case, files, sim, output, key, args.policy_python or sys.executable,
                          require_namespace_strict=getattr(args, "require_namespace_strict", False))
    else:
        request = json.dumps(dict(case=case_wire_dict(case), files=files))
        env = os.environ.copy()
        env.pop("DG_DEV_DEBUG_LOG", None)
        if not case.validation:
            output.mkdir(parents=True, exist_ok=True)
            env["DG_DEV_DEBUG_LOG"] = str((output / "policy_debug.jsonl").resolve())
        proc = subprocess.run(shlex.split(args.remote_eval_cmd), input=request, text=True, env=env,
                              capture_output=True, check=True, timeout=min(args.max_wall_s, 360.0))
        response = json.loads(proc.stdout)
    require_train(response.get("split", "train"))
    if response.get("status") == "invalid_asset" and response.get("failures") == ["InvalidContractError"]:
        raise InvalidContractError(invalid_asset_reason(response.get("error_reason")))
    check_t5_receipt(response, case.t5_recipe)
    metrics = public_metrics(response)
    if case.validation:
        metrics.update({k: response[k] for k in TRAIN_GEOMETRY_FIELDS if k in response})
        if wiring.use_router(args) and "episode_wall_limit_s" in response:
            metrics["episode_wall_limit_s"] = response["episode_wall_limit_s"]
    if not case.validation and "policy_debug" in response:
        metrics["policy_debug"] = response["policy_debug"]
    if not case.validation and isinstance(response.get("diagnostics"), dict):
        metrics["diagnostics"] = response["diagnostics"]
    if not case.validation and response.get("trace_path"):
        from cap_diagnostics import trace_diagnostics

        trace = dev_trace(response["trace_path"], case)
        metrics["trace_path"] = response["trace_path"]
        if "initial_objects" not in metrics.get("diagnostics", {}):
            metrics["diagnostics"] = trace_diagnostics(trace, diagnostics=metrics.get("diagnostics"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics))
    return metrics


def require_train(split: str) -> None:
    if split != "train":
        raise ValueError("train only")


def embodiment_dispatch(source: str) -> Counter:
    families = tuple(name.lower() for name in HANDS)
    family_re = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(name) for name in families) + r")(?![a-z0-9])")
    profile_re = re.compile(r"\bprofile\b(?!\s*\.)")
    tree = ast.parse(source)
    dispatch = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "profile":
            dispatch[ast.dump(node)] += 1
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.lower()
            if text == "profile" or family_re.search(text):
                dispatch[ast.dump(node)] += 1
        if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Match)):
            condition = node.subject if isinstance(node, ast.Match) else node.test
            text = ast.unparse(condition).lower()
            if profile_re.search(text) or family_re.search(text):
                dispatch[ast.dump(node)] += 1
    return dispatch


def candidate_error(original: dict[str, str], updated: dict[str, str], shared: bool) -> str:
    for path, source in updated.items():
        if path.endswith(".py") and source != original.get(path):
            try:
                if shared and embodiment_dispatch(source) - embodiment_dispatch(original.get(path, "")):
                    return f"{path} introduces hand-specific dispatch."
                compile(source, path, "exec")
            except (SyntaxError, ValueError, RecursionError):
                return f"{path} is invalid Python"
    return ""


def replay_budget(hands: tuple[str, ...], maximum: int = 0) -> int:
    return maximum or (32 if len(hands) > 1 else 24)


def compact_outcome(hand: str, seed: int, row: dict) -> list:
    def mm(name):
        return round(row[name] * 1000, 1) if name in row else None

    return [hand, seed, row["success"], mm("target_max_lift_m"), mm("min_tip_to_target_m"), row["failures"][:3]]


def compact_feedback(record: dict, *, include_validation: bool = True) -> dict:
    feedback = record["feedback"]
    summary = dict(round=record["round"], outcome=feedback["outcome"], changed=feedback["changed"],
                   dev=[compact_outcome(r["hand"], r["seed"], r) for r in record.get("dev_scoreboard", [])])
    if record.get("eval_funnel"):
        summary["promotion"] = wiring.dev_summary(record)
    elif include_validation and "validation" in record:
        report = record["validation"]
        groups = report.get("by_hand", {record["hand"]: report})
        summary["val"] = [compact_outcome(hand, seed, row) for hand, group in groups.items()
                          for seed, row in zip(record["validation_seeds"], group["results"], strict=True)]
    return summary


def policy_rank(report: dict, scoreboard: list[dict]) -> tuple[int, int, int]:
    failures = sum(len(row["failures"]) for row in (*scoreboard, *report["results"]))
    return report["successes"], sum(row["success"] for row in scoreboard), -failures


def append_json(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, default=str) + "\n")


def _ticks(value):
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("empty ticks")
        value = json.loads(text if text.startswith("[") else "[" + text + "]")
    if type(value) is int:
        value = [value]
    if isinstance(value, list):
        value = [int(t) if isinstance(t, str) and t.isdecimal() else t for t in value]
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError("expected nonnegative integer ticks")
    return value


SCALE_COUNTS = {"fast": 12, "standard": 32, "broad": 100}
EVAL_SCALES = ("default", *SCALE_COUNTS, "full_val_fold", "full_train")
FEEDBACK_CATEGORIES = ("mcp_bug", "missing_tool", "missing_observation", "sandbox_env", "sim_or_task_setting")
FEEDBACK_SEVERITIES = ("low", "medium", "high")
FEEDBACK_LIMITS = {"title": 160, "detail": 1200}


def check_visual_debug_runtime(*, require_video: bool = False) -> dict[str, bool]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Visual debug requires Pillow (PIL.Image, ImageDraw, ImageFont) in the controller environment. "
            "Install Pillow or run with --no-visual-debug-enabled."
        ) from exc
    from cap_visual_debug import ffmpeg_executable

    return dict(pillow=True, ffmpeg=bool(ffmpeg_executable(required=require_video)))


def tool_schema(handler):
    types = dict(n="integer", wait_ms="integer", seed="integer", tick="integer", stride="integer", max_rows="integer", expected_obs_seq="integer",
                 lease_s="number", duration_s="number", include_pc0="boolean", video="boolean", camera="object",
                 q_traj="array", targets_rad="array", ticks="array", tick_range="array", fields="array",
                 robot_ids="array", overlays="array", cases="array", overwrite="boolean")
    properties, required = {}, []
    for name, parameter in inspect.signature(handler).parameters.items():
        spec = dict(type=types.get(name, "string"))
        if name == "wait_ms":
            spec["minimum"] = 0
        if name == "focus":
            spec["enum"] = ["balanced", "undersampled", "failures"]
        if name == "category":
            spec["enum"] = list(FEEDBACK_CATEGORIES)
        if name == "severity":
            spec["enum"] = list(FEEDBACK_SEVERITIES)
        if name in FEEDBACK_LIMITS:
            spec.update(minLength=1, maxLength=FEEDBACK_LIMITS[name])
        if name in ("tool_name", "phase"):
            spec["type"] = ["string", "null"]
        if name == "env_id":
            spec["description"] = "Optional with one active environment."
        if name == "lease_s":
            spec["description"] = "Idle lease in seconds, clamped to 10–120."
        if name == "scale":
            spec.update(enum=list(EVAL_SCALES), description=(
                "Blind train evaluation (default, fast=12, standard=32, broad=100; full_val_fold/full_train blocked under eval_funnel)."))
        if name == "cases":
            item = dict(type="object", required=["seed"], additionalProperties=False,
                        properties=dict(seed=dict(type="integer"), hand=dict(type="string"), variant=dict(type="string")))
            spec.update(minItems=1, maxItems=8, items=item)
        if name in ("ticks", "tick_range"):
            spec["items"] = dict(type="integer", minimum=0)
            if name == "ticks":
                spec.update(type=["array", "integer", "string"], minimum=0,
                            description="Tick, list of ticks, or string such as [0,50] or 0,50.")
            if name == "tick_range":
                spec.update(minItems=2, maxItems=2, description="Half-open tick interval [start, stop).")
        if name in ("fields", "robot_ids"):
            spec["items"] = dict(type="string")
        if name == "target":
            spec["enum"] = ["env", "run", "trajectory"]
        spec.update(wiring.visual_parameter_schema(name))
        if name in ("q_traj", "targets_rad"):
            spec.update(items=dict(type="array", items=dict(type="number")),
                        description="Rows of joint positions in radians, concatenated in robot order.")
        if name == "action":
            spec["enum"] = ["list", "save", "diff", "restore"]
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        elif parameter.default is not None:
            spec["default"] = parameter.default
        properties[name] = spec
    return dict(type="object", properties=properties, required=required, additionalProperties=False)


def artifact_paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from artifact_paths(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from artifact_paths(item)
    elif isinstance(value, str) and value.startswith(("debug_runs/", "debug_visuals/", ".dev_checkpoints/")):
        yield value


def _error_detail(value) -> str:
    if isinstance(value, KeyError) and len(value.args) == 1:
        value = value.args[0]
    text = " ".join(str(value).split())
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "<redacted>", text)
    text = re.sub(
        r"""(?i)["']?\b[\w-]*(?:token|secret|password|passwd|api[_-]?key|key|auth)[\w-]*["']?\s*[=:]\s*"""
        r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;}\]]+)""", "<redacted>", text)
    text = re.sub(r"(?<!\w)/[^\s:'\"]+", "<path>", text)
    text = re.sub(r"(?i)\b(?:bearer|token|api[_-]?key|password|secret)\b[\s=:]+\S+", "<redacted>", text)
    text = re.sub(r"(?i)\b(?:private|secret|confidential)\b.*", "<redacted>", text)
    text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\bsk-[\w-]+", "<redacted>", text)
    return text[:240]


def invalid_asset_reason(value, *, sealed: bool = False) -> str:
    lines = str(value or "").splitlines()
    first = re.sub(r"(?:[A-Za-z]:[\\/]|/)[^\s:'\"]+", "", lines[0]) if lines else ""
    reason = _error_detail(first).strip(" :,'\"")
    if sealed:
        if reason in ("forced target does not fit the cabinet", "forced target does not fit the box",
                      "forced target is occluded", "could not place forced target"):
            return reason
        match = re.search(r"\b(?:cannot fit drop within bin|object \d+ outside box|below floor|"
                          r"no assets fit the cabinet|unstable settle shift|object exceeds drop zone|"
                          r"no bin-sized objects(?: in partition)?|unusable collision geometry)\b", reason, re.I)
        return match.group().lower() if match else "invalid asset"
    return reason[:160] or "invalid asset"


class DevelopmentServer(McpJsonRpcServer):
    VISUAL_TOOLS = ("dev_render_camera", "dev_render_visual", "dev_env_render")
    DEV_TOOLS = (
        "reset", "replay", "replay_batch", "inspect_failure", "explain_verdict", "trace_read",
        "render_camera", "render_visual", "scene_inspector", "env_open", "env_observe", "env_step",
        "env_render", "env_reset", "env_close", "checkpoint", "report_feedback",
        "runtime_status", "sample_cases", "job_status")

    def __init__(self, session, development):
        super().__init__(session, is_dev=True, dev_tools={}, tool_name_style="underscore",
                         audit_sink=development.audit)
        self.dev = development
        self._local_error = threading.local()
        self.handlers = {"dev_" + name: getattr(development, name) for name in self.DEV_TOOLS}
        self.handlers["task_describe"] = development.describe_case
        if development.eval_callback is not None:
            self.handlers["eval_submit"] = development.eval_submit

    def _allowed_handlers(self):
        legacy = {"task_describe", "dev_reset", "dev_replay", "dev_replay_batch", "dev_inspect_failure", "dev_render_visual"}
        return {name: fn for name, fn in self.handlers.items()
                if (self.dev.lab_enabled or name in legacy)
                and (self.dev.visual_debug_enabled or name not in self.VISUAL_TOOLS)}

    def _dispatch(self, name, arguments):
        if name not in self.handlers:
            return super()._dispatch(name, arguments)
        handler = self._allowed_handlers().get(name)
        if handler is None:
            if name in self.VISUAL_TOOLS:
                self.dev._require_visual_debug()
            raise BoundaryViolationError("development tool disabled")
        if not isinstance(arguments, dict):
            raise ValueError("expected tool arguments")
        try:
            if name.startswith("dev_env_"):
                from cap_interactive_env import EnvError

                try:
                    return handler(**arguments)
                except EnvError as exc:
                    return exc.payload
            return handler(**arguments)
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self._local_error.message = _error_detail(exc)
            raise

    def handle(self, request, token=None):
        method = request.get("method") if isinstance(request, dict) else None
        if method != "tools/call":
            response = super().handle(request, token)
            if method == "tools/list" and response and "result" in response:
                tools = response["result"]["tools"]
                tools.clear()
                for name, fn in self._allowed_handlers().items():
                    schema = tool_schema(fn)
                    if name == "task_describe":
                        schema["description"] = "Public episode specification for a training case. Defaults to the first case."
                        schema["properties"]["hand"]["enum"] = list(self.dev.train_hands)
                        schema["properties"]["seed"]["description"] = (
                            "Nonnegative development seed. Fixed cases: " + str(list(self.dev.seeds)))
                    tools.append(dict(name=name, inputSchema=schema))
            return response
        params = request.get("params")
        params = params if isinstance(params, dict) else {}
        name, args = params.get("name"), params.get("arguments", {})
        with self.dev._state_lock:
            self.dev.call_seq += 1
            seq = self.dev.call_seq
        started, timestamp = time.monotonic(), time.time()
        response = None
        self._local_error.message = None
        try:
            response = super().handle(request, token)
            error = response.get("error") if response else None
            detail = self._local_error.message
            if error and detail:
                if error["code"] == -32602:
                    error.update(message=f"Invalid params: {detail}", error_detail=detail)
                elif error["code"] == -32603:
                    error.setdefault("data", {})["error_detail"] = detail
            if response and "result" in response and name in self.VISUAL_TOOLS:
                from cap_visual_debug import mcp_image_content_block

                result = response["result"]
                meta = result["structuredContent"]
                if "error" in meta:
                    return response
                image = mcp_image_content_block(meta)
                meta.pop("image_b64", None)
                result["content"] = [dict(type="text", text=json.dumps(meta)), image]
            return response
        except Exception as exc:
            detail = _error_detail(f"{type(exc).__name__}: {exc}")[:180]
            response = dict(jsonrpc="2.0", id=request.get("id"), error=dict(
                code=-32603, message="Internal error", data=dict(type=type(exc).__name__, error_detail=detail)))
            return response
        finally:
            result = (response or {}).get("result", {})
            data = result.get("structuredContent", {})
            values = data if isinstance(data, dict) else {}
            inputs = args if isinstance(args, dict) else {}
            error = (response or {}).get("error") or values.get("error")
            runs = [r["run_id"] for r in values.get("results", []) if isinstance(r, dict) and "run_id" in r]
            summary = wiring.sanitize_feedback(inputs) if name == "dev_report_feedback" else args
            record = dict(call_seq=seq, timestamp_unix=timestamp, tool=name, args_summary=summary,
                          wall_s=time.monotonic() - started, ok=bool(response) and not error, error=error,
                          run_id=values.get("run_id", inputs.get("run_id", runs or None)),
                          env_id=values.get("env_id", inputs.get("env_id")),
                          response_bytes=len(json.dumps(response, default=str).encode()),
                          has_image=any(block.get("type") == "image" for block in result.get("content", [])),
                          artifact_paths=sorted(set(artifact_paths(values))))
            with self.dev._state_lock:
                append_json(self.dev.trace_dir / "mcp_calls.jsonl", record)
                if isinstance(name, str) and name.startswith("dev_env_"):
                    receipt = values.get("receipt") or {}
                    append_json(self.dev.trace_dir / "interactive_env.jsonl",
                                dict(record, action=name.removeprefix("dev_env_"), result=data,
                                     obs_seq=values.get("obs_seq"), applied_tick=receipt.get("applied_tick")))
                if name == "eval_submit" and error:
                    append_json(self.dev.trace_dir / "eval_submits.jsonl", record)


class Development:
    def __init__(self, case, seeds, workspace, evaluate_case, output, *, train_hands=None,
                 max_dev_replays=0, eval_workers=1, eval_callback=None, lab_enabled=False, endpoint_resolver=None,
                 broad_dev_pool=False, validation_seeds=(), session_root=None, round_number=0,
                 case_timeout_s=330.0, incident_db=None, feedback_inbox=None, incident_store=None,
                 mcp_proxy=False, release_current_link=None, eval_funnel=False, exposure_ledger=None, feasibility_index=None,
                 router_socket=None, render_socket=None, incumbent_digest=None, mcp_rev=None, sim_rev=None,
                 visual_debug_enabled: bool = True):
        if case.validation:
            raise ValueError("development access to validation is forbidden")
        if type(case_timeout_s) not in (int, float) or not math.isfinite(case_timeout_s) or case_timeout_s <= 0:
            raise ValueError("case_timeout_s must be finite and positive")
        self.case = replace(case, funnel=True) if eval_funnel else case
        self.case_timeout_s = float(case_timeout_s)
        self.seeds = seeds
        self.broad_dev_pool = broad_dev_pool
        self.validation_seeds = validation_seeds
        self.session_root = session_root
        self.round_number = round_number
        if broad_dev_pool and case.fold != 3:
            raise ValueError("broad development requires held-out fold 3")
        self.train_hands = (case.hand,) if train_hands is None else tuple(map(canonical_id, train_hands))
        if not self.train_hands:
            raise ValueError("invalid development hands")
        self.workspace = workspace
        self.evaluate = evaluate_case
        self.output = output
        self._state_lock = threading.Lock()
        self.eval_workers = eval_workers
        self.last = {}
        self.last_diagnostics = {}
        self.by_case = {}
        self.runs = {}
        self.eval_callback = eval_callback
        self.lab_enabled = lab_enabled or eval_callback is not None
        self.visual_debug_enabled = visual_debug_enabled
        if self.lab_enabled and self.visual_debug_enabled:
            check_visual_debug_runtime()
        self._submit_lock = threading.RLock()
        self._env_lock = threading.Lock()
        self.manager = None
        self.endpoint_resolver = endpoint_resolver
        self.checkpoints = {}
        self.trace_dir = output / "agent_trace"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        for name in ("dev_replays", "mcp_calls", "interactive_env", "eval_submits", "codex_stdout"):
            (self.trace_dir / f"{name}.jsonl").touch(exist_ok=True)
        self.call_seq = 0
        self.run_number = max((int(d.name[1:]) for d in (workspace / "debug_runs").glob("r*")
                               if re.fullmatch(r"r[0-9]+", d.name)), default=0)
        self.verified_dev_cache: dict[tuple[str, str, int], dict] = {}
        self._finalized_runs: set[str] = set()
        self._run_started: dict[str, float] = {}
        self._in_progress = 0
        self.calls = 0
        self.denied = 0
        self.replay_limit = replay_budget(self.train_hands, max_dev_replays)
        self.replays = 0
        self.original = snapshot(workspace) if case.shared_entry or eval_callback else {}
        self.replay_log = output / "agent_trace" / "dev_replays.jsonl"

        if session_root:
            index = session_root / "checkpoints.json"
            if index.is_file():
                self.checkpoints = json.loads(index.read_text())
            self._restore_runs()

        self.mcp_proxy, self.release_current_link = mcp_proxy, release_current_link
        self.proxy = None
        self.mcp_rev = mcp_rev or wiring.source_revision()
        self.sim_rev = sim_rev or self.mcp_rev
        self.feedback_inbox = feedback_inbox
        self.feedback_tools = {"dev_" + name for name in DevelopmentServer.DEV_TOOLS}
        if eval_callback:
            self.feedback_tools.add("eval_submit")
        self.render_socket = render_socket
        self.status_router = wiring.rpc_pool.RouterRpcClient(router_socket, timeout_s=2.) if router_socket else None
        self.router = wiring.SceneRouterClient(router_socket) if router_socket else None
        self.eval_funnel = bool(eval_funnel)
        self.feasibility_index = feasibility_index
        self.exposure = wiring.Exposure(exposure_ledger or (output / "exposures.sqlite" if eval_funnel else None),
                                        self.replay_limit)
        self.invalid_seeds = wiring.load_invalid_seeds(self)
        self.jobs = wiring.Jobs((session_root or self.trace_dir) / "jobs.sqlite", digest(self.original) if incumbent_digest is None else incumbent_digest)
        self.incident_store = incident_store or (wiring.IncidentStore(incident_db) if incident_db else None)
        self._owns_store = incident_store is None and self.incident_store is not None

    @property
    def incumbent_digest(self):
        return self.jobs.current()

    @incumbent_digest.setter
    def incumbent_digest(self, value):
        self.jobs.advance(value)

    def close(self):
        if self.proxy:
            self.proxy.close()
        self.jobs.close()
        if self._owns_store:
            self.incident_store.close()
            self._owns_store = False

    def runtime_status(self):
        return wiring.status(self)

    def sample_cases(self, n=8, focus="balanced"):
        return wiring.sample(self, n, focus)

    def job_status(self, job_id: str, wait_ms: int = 0):
        return self.jobs.poll(job_id, wait_ms=wait_ms)

    def _seed_allowed(self, seed):
        return self._seed_rejection_reason(seed) is None

    def _seed_rejection_reason(self, seed):
        if type(seed) is not int or seed < 0:
            return "seed must be a non-negative integer"
        if self.case.t5_recipe:
            try:
                check_t5_case(self.case.task, seed, self.case.t5_recipe)
            except ValueError as exc:
                return str(exc)
        if seed in self.validation_seeds:
            return f"seed {seed} is excluded (belongs to held-out validation fold)"
        if not self.broad_dev_pool:
            if seed not in self.seeds:
                return f"seed {seed} is not in allowed dev seeds {list(self.seeds)} (broad_dev_pool=False)"
            return None
        if self.case.task == "T7":
            allowed_mod = sorted({s % 3 for s in self.seeds} & {1, 2})
            if seed % 3 not in allowed_mod:
                return f"T7 seed {seed} has seed%3={seed % 3}, expected residue in {allowed_mod} for this sub-task"
        return None

    def _restore_runs(self):
        index = self.session_root / "runs.json"
        if not index.is_file():
            return
        for run_id, saved in json.loads(index.read_text()).items():
            if not re.fullmatch(r"r[0-9]+", run_id):
                raise ValueError("invalid saved development run")
            self.run_number = max(self.run_number, int(run_id[1:]))
            if not self._seed_allowed(saved["seed"]) or saved["hand"] not in self.train_hands:
                continue
            case = self._case(saved["hand"], saved["seed"])
            if saved.get("scene_identity") != wiring.scene_identity(case):
                continue
            directory = Path(saved["directory"])
            if not directory.is_dir():
                continue
            row = saved["row"]
            self.runs[run_id] = (row, saved["diagnostics"], saved["verdict"], directory, saved["path"], case)
            self.last, self.last_diagnostics = row, saved["diagnostics"]
            self.by_case[case.hand, case.seed] = run_id

    def save_runs(self):
        saved = {}
        for run_id in sorted(self.runs, key=lambda r: int(r[1:]))[-64:]:
            row, diagnostics, verdict, directory, path, case = self.runs[run_id]
            if directory:
                saved[run_id] = dict(scene_identity=wiring.scene_identity(case), row=row, diagnostics=diagnostics, verdict=verdict, hand=case.hand,
                                     seed=case.seed, directory=str(directory.resolve()), path=str(path) if path else None)
        staged = self.session_root / "runs.tmp"
        staged.write_text(json.dumps(saved, allow_nan=False))
        staged.replace(self.session_root / "runs.json")

    def reset(self, *, split="train"):
        require_train(split)
        with self._state_lock:
            self.last = {}
            self.last_diagnostics = {}
            self.by_case.clear()

            return {}

    def _prepare(self, item: dict, files: dict):
        if not isinstance(item, dict) or item.keys() - {"seed", "hand", "variant"}:
            raise ValueError("invalid development case: expected keys subset of {seed, hand, variant}")
        seed_err = self._seed_rejection_reason(item.get("seed"))
        if seed_err:
            raise ValueError(seed_err)
        if "hand" in item and not isinstance(item["hand"], str):
            raise ValueError("invalid development case: hand must be a string")
        case = self._case(item.get("hand"), item["seed"])
        if "variant" in item:
            module = item["variant"]
            if not isinstance(module, str) or not re.fullmatch(r"[A-Za-z_]\w*", module, re.ASCII):
                raise ValueError("invalid variant")
            path = f"entries/{module}.py"
            if path not in files:
                raise ValueError("unknown variant")
            files = {**files, f"entries/{case.entry}.py": files[path]}
        if self.case.shared_entry:
            error = candidate_error(self.original, files, True)
            if error:
                raise ValueError(error)
        return case, files, item.get("variant")

    def _publish(self, source, folder, name):
        directory = self.workspace / folder
        directory.mkdir(exist_ok=True)
        fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with tempfile.TemporaryDirectory(dir=self.workspace.parent) as temp:
                staged = Path(temp) / "new"
                if source.is_dir():
                    shutil.copytree(source, staged)
                else:
                    shutil.copyfile(source, staged)
                for path in (staged, *staged.rglob("*")):
                    path.chmod(0o755 if path.is_dir() else 0o444)
                os.rename(staged, name, dst_dir_fd=fd)
        finally:
            os.close(fd)
        return f"{folder}/{name}"

    def _bundle(self, run_id, case, meta, metrics, diagnostics, trace, rows):
        directory = self.output / "debug_runs" / run_id
        if lab:
            verdict = lab.explain_verdict(task=case.task, metrics=metrics, diagnostics=diagnostics, trace=trace)
            if trace and "objects_meta" in trace and "object_poses" in trace:
                cloud = self.output / "scenes" / case.hand / str(case.seed) / "pc0_points.npz"
                if cloud.is_file():
                    directory.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cloud, directory / cloud.name)
            funnel = lab.summarize_plan_funnel(rows)
            manifest = lab.write_dev_bundle(directory, run_id=run_id, meta=meta, metrics=metrics,
                                            diagnostics=diagnostics, verdict_explain=verdict, trace=trace,
                                            policy_debug=rows)
            manifest["artifacts"] = sorted(p.name for p in directory.iterdir())
            verdict["top_margins"] = manifest["top_margins"]
        else:
            directory.mkdir(parents=True)
            verdict = dict(failure_stage=diagnostics.get("failure_stage"), failures=metrics.get("failures", []),
                           top_margins=diagnostics.get("top_margins", []))
            funnel = dict(rows=len(rows))
            for name, data in dict(meta=meta, metrics=metrics, diagnostics=diagnostics,
                                   verdict_explain=verdict, trace=trace).items():
                (directory / f"{name}.json").write_text(json.dumps(data, allow_nan=False))
            manifest = dict(artifacts=sorted(p.name for p in directory.iterdir()) + ["policy_debug.jsonl"])
        debug = directory / "policy_debug.jsonl"
        if not debug.exists():
            debug.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self._state_lock:
            if run_id in self._finalized_runs:
                return self.runs[run_id][0], {}, None
        path = self._publish(directory, "debug_runs", run_id)
        summary = dict(metrics, run_id=run_id, bundle_relpath=path, top_margins=verdict.get("top_margins", []),
                       plan_funnel_summary=funnel, artifacts=manifest.get("artifacts", sorted(p.name for p in directory.iterdir())))
        for name in ("failure_stage", "executed_action_ticks", "first_failure_tick", "raw_termination_hint", "keyframes"):
            if name in diagnostics:
                summary[name] = diagnostics[name]
        if verdict.get("failure_stage"):
            summary["failure_stage"] = verdict["failure_stage"]
        if "success" in metrics:
            summary.setdefault("failure_stage", None)
        if len(json.dumps(summary.get("keyframes"))) > 500:
            summary["keyframes"] = summary["keyframes"][:1]
        if len(json.dumps(summary)) > 1600:
            core = ("success", "steps", "failures", "termination", "error", "error_detail", "run_id", "bundle_relpath",
                    "failure_stage", "first_failure_tick", "keyframes", "target_max_lift_m", "min_tip_to_target_m",
                    "top_margins", "plan_funnel_summary", "artifacts")
            summary = {k: summary[k] for k in core if k in summary}
            for name in ("top_margins", "plan_funnel_summary"):
                value = summary[name]
                if isinstance(value, list):
                    summary[name] = value[:4]
                if len(json.dumps(summary[name])) > 400:
                    summary[name] = dict(see=path, field=name)
        if not self.lab_enabled:
            for field in ("executed_action_ticks", "initial_objects", "fixtures", "extraction_aabb_m", "extraction_min_z_m", "keyframes"):
                if field in diagnostics:
                    summary[field] = diagnostics[field]
        return summary, verdict, directory

    def _record_run(self, run_id, case, meta, result, metrics, diagnostics, verdict, directory, path, trace,
                    policy_hash, started, *, infra_error=False):
        entry = dict(meta, wall_s=round(time.monotonic() - started, 3), metrics=result)
        with self._state_lock:
            if run_id in self.runs:
                return self.runs[run_id][0]
            self._finalized_runs.add(run_id)
            self._in_progress = max(0, self._in_progress - 1)
            if infra_error:
                self.replays = max(0, self.replays - 1)
            self.runs[run_id] = (result, diagnostics, verdict, directory, path if trace else None, case)
            pair = case.hand, case.seed
            if int(run_id[1:]) > int(self.last.get("run_id", "r0")[1:]):
                self.last, self.last_diagnostics = result, diagnostics
            if int(run_id[1:]) > int(self.by_case.get(pair, "r0")[1:]):
                self.by_case[pair] = run_id
            key = policy_hash, case.hand, case.seed
            if (metrics and metrics["steps"] > 0 and "policy_error" not in metrics["failures"]
                    and metrics["termination"] not in ("policy_error", "timeout", "memory_exceeded")):
                self.verified_dev_cache[key] = metrics
            else:
                self.verified_dev_cache.pop(key, None)
            append_json(self.replay_log, entry)
            if self.exposure.path:
                self.exposure.record(case, result, self.round_number, replay=True, infra=infra_error)
                self.replay_limit = self.exposure.budget()["budget"]
        return result

    def _run(self, job):
        call_index, run_id, (case, files, variant) = job
        started = time.monotonic()
        with self._state_lock:
            self._run_started[run_id] = started
            if run_id in self._finalized_runs:
                return self.runs[run_id][0]
        output = self.output / "development" / secrets.token_hex(12)
        policy_hash = digest(files)
        meta = dict(run_id=run_id, call_index=call_index, task=case.task, hand=case.hand, seed=case.seed,
                    variant=variant, policy_sha256=policy_hash, timestamp_unix=time.time(), **t5_identity(case.t5_recipe))
        metrics, trace, path, diagnostics, rows = None, None, None, {}, []
        infra_error = False
        try:
            result = dict(self.evaluate(case, files, output=output))
            if "error_detail" in result:
                result["error_detail"] = _error_detail(result["error_detail"])
            if "error" not in result and result.keys() >= {"success", "steps", "termination", "failures"}:
                metrics = public_metrics(result)
            path = result.pop("trace_path", None)
            trace = dev_trace(path, case) if path else None
            diagnostics = result.pop("diagnostics", {}) or {}
            rows = debug_rows(result.pop("policy_debug", []) or [])
            if trace:
                rows = max(rows, debug_rows(trace.get("policy_debug") or []), key=len)
            debug = output / "policy_debug.jsonl"
            if debug.is_file() and len(rows) < 512:
                with debug.open() as stream:
                    rows = max(rows, debug_rows(stream), key=len)
            if result.get("status") == "invalid_asset" or result.get("error") == "InvalidContractError":
                wiring.record_invalid_seed(self, case.seed)
                infra_error = True
            elif ("error_detail" not in result
                  and ("policy_error" in (result.get("failures") or ())
                       or result.get("termination") in ("policy_error", "timeout", "memory_exceeded", "budget_exhausted")
                       or (result.get("steps", 1) == 0 and result.get("termination") == "terminated"))):
                err_row = next((r for r in reversed(rows) if r.get("phase") == "policy_error" and r.get("reason")), None)
                reason = err_row["reason"] if err_row else ", ".join(map(str, result.get("failures") or (result.get("termination", ""),)))
                if reason:
                    result["error_detail"] = _error_detail(reason)
        except Exception as exc:
            metrics = None
            if isinstance(exc, InvalidContractError):
                wiring.record_invalid_seed(self, case.seed)
            infra_error = isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired, InvalidContractError))
            raw_detail = ""
            if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
                err_out = getattr(exc, "stderr", None) or getattr(exc, "output", None) or ""
                if isinstance(err_out, bytes):
                    err_out = err_out.decode("utf-8", errors="replace")
                raw_detail = re.sub(r"/[^\s:'\"]+", "<path>", str(err_out)).strip()[-240:]
            elif isinstance(exc, (ValueError, TypeError, KeyError, RuntimeError)):
                raw_detail = exc
            result = {"error": type(exc).__name__}
            if raw_detail:
                result["error_detail"] = _error_detail(raw_detail)
        with self._state_lock:
            if run_id in self._finalized_runs:
                return self.runs[run_id][0]
        try:
            result, verdict, directory = self._bundle(run_id, case, meta, result, diagnostics, trace, rows)
        except Exception as exc:
            result, verdict, directory = dict(error=type(exc).__name__, run_id=run_id), {}, None
            if isinstance(exc, (ValueError, TypeError, KeyError, RuntimeError)):
                result["error_detail"] = _error_detail(exc)
            metrics = None
        return self._record_run(run_id, case, meta, result, metrics, diagnostics, verdict, directory, path, trace,
                                policy_hash, started, infra_error=infra_error)

    def _finalize_timeout(self, job, batch_started: float, future):
        call_index, run_id, (case, files, variant) = job
        with self._state_lock:
            if run_id in self.runs:
                return self.runs[run_id][0]
            started = self._run_started.get(run_id, batch_started)
        policy_hash = digest(files)
        meta = dict(run_id=run_id, call_index=call_index, task=case.task, hand=case.hand, seed=case.seed,
                    variant=variant, policy_sha256=policy_hash, timestamp_unix=time.time(), **t5_identity(case.t5_recipe))
        result = dict(error="TimeoutExpired", run_id=run_id,
                      error_detail=f"development replay case exceeded {self.case_timeout_s:g}s wall timeout")
        return self._record_run(run_id, case, meta, result, None, {}, {}, None, None, None,
                                policy_hash, started, infra_error=True)

    def replay_batch(self, cases: list[dict], *, wait_ms: int | None = None) -> dict:
        if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
            raise ValueError("expected one to eight development cases")
        try:
            files = snapshot(self.workspace)
        except OSError:
            raise ValueError("invalid workspace") from None
        prepared = [self._prepare(item, files) for item in cases]
        if wait_ms is not None:
            if not self.lab_enabled:
                raise BoundaryViolationError("development tool disabled")
            self.jobs.validate(wait_ms)
            self.jobs.get()
        self.replay_log.parent.mkdir(parents=True, exist_ok=True)
        with self._state_lock:
            if self.replays + len(prepared) > self.replay_limit:
                raise ValueError("development replay budget exhausted")
            jobs = [(self.replays + i, f"r{self.run_number + i:04d}", item)
                    for i, item in enumerate(prepared, 1)]
            self.run_number += len(prepared)
            self.replays += len(prepared)
            self._in_progress += len(prepared)
        if wait_ms is not None:
            return self.jobs.submit(wait_ms, partial(self._run_batch, jobs), kind="replay")
        return self._run_batch(jobs)

    def _run_batch(self, jobs):
        progress = wiring.rpc_pool.JOB_PROGRESS.get()
        if progress:
            progress.begin("dev_replay", len(jobs))
        workers = min(len(jobs), max(4, self.eval_workers))
        waves = math.ceil(len(jobs) / workers)
        batch_started = time.monotonic()
        batch_deadline = batch_started + waves * self.case_timeout_s
        suspend = self.manager.suspend_expiry() if self.manager is not None else contextlib.nullcontext()
        results: list[dict | None] = [None] * len(jobs)
        timed_out = False
        with suspend:
            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                pending = {wiring.dispatch_replay(executor, self._run, job): (idx, job)
                           for idx, job in enumerate(jobs)}
                while pending:
                    remaining = len(pending)
                    now = time.monotonic()
                    deadlines = []
                    expired = []
                    for fut, (idx, job) in list(pending.items()):
                        if fut.done():
                            pending.pop(fut)
                            results[idx] = fut.result()
                            continue
                        with self._state_lock:
                            started = self._run_started.get(job[1])
                        limit = started + self.case_timeout_s if started is not None else batch_deadline
                        if now >= limit:
                            expired.append((fut, idx, job))
                        else:
                            deadlines.append(limit)
                    for fut, idx, job in expired:
                        pending.pop(fut, None)
                        fut.cancel()
                        timed_out = True
                        results[idx] = self._finalize_timeout(job, batch_started, fut)
                    if progress:
                        progress.advance(remaining - len(pending))
                    if not pending:
                        break
                    poll_s = min(self.case_timeout_s, max(0.01, min(deadlines) - time.monotonic()))
                    wait(pending, timeout=poll_s, return_when=FIRST_COMPLETED)
            finally:
                executor.shutdown(wait=not timed_out, cancel_futures=timed_out)
        return {"results": results}

    def replay(self, *, split="train", seed=None, hand=None):
        require_train(split)
        item = dict(seed=self.seeds[0] if seed is None else seed)
        if hand is not None:
            item["hand"] = hand
        result = self.replay_batch([item])["results"][0]
        if "error" in result:
            detail = _error_detail(result.get("error_detail", ""))
            error = result["error"]
            exc_type = {"KeyError": KeyError, "RuntimeError": RuntimeError}.get(error, ValueError)
            raise exc_type(f"evaluation failed ({error})" + (f": {detail}" if detail else ""))
        return result

    def _default_hand(self, seed: int) -> str:
        case = self.case
        modular = (case.shared_entry and case.funnel and not case.fixture and len(self.train_hands) > 1
                   and all(name.count("__") == 2 for name in self.train_hands))
        if not modular:
            return self.train_hands[0]
        if case.task == "T5" and case.t5_recipe == "t5-pair-v1":
            index = t5_index(seed, case.t5_recipe)
        elif case.task == "T7" and seed % 3 == 1:
            index = seed // 3
        elif case.task == "T3":
            index = seed
        else:
            return self.train_hands[0]
        return wiring.eval_funnel.sample_hand_cohort(self.train_hands, 1, index, seed=1)[0]

    def _case(self, hand, seed):
        seed = self.seeds[0] if seed is None else seed
        seed_err = self._seed_rejection_reason(seed)
        if seed_err:
            raise ValueError(seed_err)
        hand = self._default_hand(seed) if hand is None else hand
        if hand not in self.train_hands:
            raise ValueError(f"hand {hand!r} not in allowed train_hands {wiring.eval_funnel.summarize_hands(self.train_hands)}")
        return replace(self.case, hand=hand, seed=seed)

    def _lookup(self, run_id, hand, seed, *, optional=False):
        with self._state_lock:
            if run_id is None:
                if hand is None and seed is None:
                    run_id = self.last.get("run_id")
                else:
                    if optional and seed is not None and not self._seed_allowed(seed):
                        return None
                    case = self._case(hand, seed)
                    run_id = self.by_case.get((case.hand, case.seed))
            if optional and run_id not in self.runs:
                return None
            if run_id not in self.runs:
                raise ValueError("unknown development run")
            run = self.runs[run_id]
            case = run[-1]
            if hand not in (None, case.hand) or seed not in (None, case.seed):
                if optional:
                    return None
                raise ValueError("mismatched development case")
            return run

    def inspect_failure(self, *, split="train", run_id=None, hand=None, seed=None):
        require_train(split)
        run = self._lookup(run_id, hand, seed, optional=True)
        if not run:
            return {"in_progress": True} if self._in_progress else {}
        row, diagnostics = run[:2]
        return dict(row, diagnostics=diagnostics) if diagnostics else dict(row)

    def _replay_required(self):
        with self._state_lock:
            available = [dict(run_id=rid, hand=run[-1].hand, seed=run[-1].seed)
                         for rid, run in self.runs.items()]
        return dict(error="replay_required", message="No replay exists yet for this (hand, seed); "
                    "call dev_replay or dev_replay_batch first", available_runs=available)

    def explain_verdict(self, run_id=None, hand=None, seed=None):
        run = self._lookup(run_id, hand, seed, optional=True)
        if not run:
            return self._replay_required()
        row, _, verdict, *_ = run
        return dict(verdict, run_id=row["run_id"])

    def trace_read(self, run_id=None, hand=None, seed=None, fields=None, ticks=None, tick_range=None,
                   stride=1, max_rows=128, phase=None):
        run = self._lookup(run_id, hand, seed, optional=True)
        if not run:
            return self._replay_required()
        ticks = _ticks(ticks)
        row, _, _, directory, path, case = run
        if lab:
            data = lab.read_trace_slice(directory, fields=fields, ticks=ticks, tick_range=tick_range,
                                        stride=stride, max_rows=max_rows, phase=phase)
        else:
            trace = dev_trace(path, case) if path else None
            if not trace or stride < 1 or max_rows < 1:
                raise ValueError("development trace unavailable")
            columns = {k: v for k, v in trace.items() if isinstance(v, list) and (not fields or k in fields)}
            indices = range(max(map(len, columns.values()), default=0)) if ticks is None else ticks
            indices = [i for i in indices if not tick_range or tick_range[0] <= i <= tick_range[1]]
            data = dict(rows=[dict({k: v[i] for k, v in columns.items() if 0 <= i < len(v)}, tick=i)
                              for i in indices[::stride][:max_rows]])
        return dict(data, run_id=row["run_id"])

    def _require_visual_debug(self):
        if not self.visual_debug_enabled:
            raise BoundaryViolationError("development visual tool disabled")

    def _visual(self, rendered, directory, **metadata):
        result = dict(rendered, **metadata)
        jpeg = base64.b64decode(result["image_b64"], validate=True)
        image = directory / "preview.jpg"
        image.write_bytes(jpeg)
        prefix = secrets.token_hex(8)
        result.update(path=self._publish(image, "debug_visuals", prefix + ".jpg"), jpeg_bytes=len(jpeg))
        result["image_path"] = result["path"]
        for video in directory.rglob("*.mp4"):
            name = prefix + ".mp4"
            if metadata.get("run_id"):
                run_dir = self.runs[metadata["run_id"]][3]
                shutil.copyfile(video, run_dir / name)
            result["video_path"] = self._publish(video, "debug_visuals", name)
        return result

    def _cached_render(self, run_id, name, render):
        directory = self.runs[run_id][3] if run_id else None
        if directory is None:
            return render()
        image, info = directory / f"{name}.jpg", directory / f"{name}.json"
        if info.is_file() and image.is_file():
            return dict(json.loads(info.read_text()), image_b64=base64.b64encode(image.read_bytes()).decode())
        result = render()
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp)
            (staged / image.name).write_bytes(base64.b64decode(result["image_b64"], validate=True))
            (staged / info.name).write_text(json.dumps({k: v for k, v in result.items() if k != "image_b64"}))
            (staged / image.name).replace(image)
            (staged / info.name).replace(info)
        return result

    def _camera(self, target, *, trace=None, scene_spec=None, q_traj=None, camera=None, ticks=None,
                overlays=None, video=False, mode="fast_cpu", diagnostics=None, **metadata):
        import cap_visual_debug as visual

        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            directory = Path(temp)

            def render():
                if hasattr(visual, "render_custom_camera"):
                    return visual.render_custom_camera(
                        target, trace=trace, scene_spec=scene_spec, q_traj=q_traj, camera=camera, ticks=ticks,
                        overlays=overlays or (), video=video, mode=mode, out_dir=directory, diagnostics=diagnostics)
                if trace and not (camera or overlays or video or q_traj):
                    return visual.render_dev_storyboard(trace, ticks=ticks, diagnostics=diagnostics)
                raise ValueError("custom camera unavailable")

            if mode == "rtx" and (rtx := wiring.try_render_rtx(
                    directory, self.render_socket, target, trace, self.runs, metadata, ticks, camera, overlays, q_traj, video)):
                return self._visual(rtx, directory, **metadata)
            mode = "fast_cpu" if mode == "rtx" else mode
            name = "camera-" + digest(dict(camera=camera, ticks=ticks, overlays=overlays, mode=mode, q_traj=q_traj))
            rendered = render() if video else self._cached_render(metadata.get("run_id"), name, render)
            return self._visual(rendered, directory, **metadata)

    def render_camera(self, target="run", run_id=None, seed=None, hand=None, q_traj=None, camera=None,
                      ticks=None, overlays=None, video=False, mode="fast_cpu"):
        """Return an inline JPEG and optionally an MP4 with video=True.

        Set camera.preset to auto, front, side, overhead, wrist, closeup_target, closeup_fixture or multiview.
        Supply eye and look_at in metres. Overlays include gap, force, extraction_aabb and fixture_clearance.
        """
        self._require_visual_debug()
        ticks = _ticks(ticks)
        trace = scene = diagnostics = None
        if target == "run":
            row, diagnostics, _, _, path, case = self._lookup(run_id, hand, seed)
            trace = dev_trace(path, case) if path else None
            run_id = row["run_id"]
        elif target in ("env", "trajectory"):
            case = self._case(hand, seed)
            scene = lab.camera_scene(case)
            run_id = None
        else:
            raise ValueError("invalid camera target")
        return self._camera(target, trace=trace, scene_spec=scene, q_traj=q_traj, camera=camera, ticks=ticks,
                            overlays=overlays, video=video, mode=mode, diagnostics=diagnostics, run_id=run_id,
                            hand=case.hand, seed=case.seed)

    def render_visual(self, *, run_id=None, hand=None, seed=None, view="auto", tick=None):
        self._require_visual_debug()
        from cap_visual_debug import render_custom_camera, render_dev_closeup_multiview, render_dev_storyboard

        if view not in wiring.VISUAL_VIEWS or tick is not None and type(tick) is not int:
            raise ValueError("invalid development view")
        row, diagnostics, _, _, path, case = self._lookup(run_id, hand, seed)
        trace = dev_trace(path, case) if path else None
        if not trace:
            raise ValueError("replay this development case first")

        def render():
            if view == "multiview":
                return render_dev_closeup_multiview(trace, tick=tick, diagnostics=diagnostics)
            ticks = None if tick is None else [tick]
            if view == "auto":
                return render_dev_storyboard(trace, ticks=ticks, diagnostics=diagnostics)
            return render_custom_camera("run", trace=trace, ticks=ticks, camera={"preset": view},
                                        diagnostics=diagnostics)

        name = "storyboard" if view == "auto" and tick is None else f"{view}-{tick}"
        rendered = self._cached_render(row["run_id"], name, render)
        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            return self._visual(rendered, Path(temp), hand=case.hand, seed=case.seed, run_id=row["run_id"])

    def describe_case(self, seed=None, hand=None):
        case = self._case(hand, seed)
        if self.router is not None and case.engine == "isaac":
            spec, _ = wiring.read_training_reset(self.router, case, f"{case.task}:{self.output.name}", observe=False)
        elif self.endpoint_resolver is not None:
            with self._env_lock:
                manager = self._manager()
                opened = manager.open_env(seed=case.seed, hand=case.hand, track=case.track, lease_s=15.)
                try:
                    spec = manager.episode_spec(opened["env_id"])
                finally:
                    manager.close_env(opened["env_id"])
        else:
            scene = TrainCompiler(case).compile_episode(TaskId(case.task), case.partition, case.seed, TRACK,
                                                        ExecutionMode.FROZEN_POLICY)
            spec = TrackProjector().bind_episode(scene, case.seed)
        if spec.task_id != TaskId(case.task) or spec.track != TRACK:
            raise BoundaryViolationError("unexpected development specification")
        return dict(to_json_dict(spec), case=dict(hand=case.hand, seed=case.seed))

    def scene_inspector(self, seed=None, hand=None, include_pc0=True):
        case = self._case(hand, seed)
        if not lab:
            raise ValueError("scene inspector unavailable")
        return lab.run_scene_inspector(self, case, hand, include_pc0=include_pc0)

    def _manager(self):
        if self.manager is None:
            from cap_interactive_env import InteractiveEnvManager

            self.manager = InteractiveEnvManager(self.case, self.seeds, self.train_hands,
                                                 self.output / "interactive", endpoint_resolver=self.endpoint_resolver,
                                                 seed_allowed=self._seed_allowed,
                                                 trace_log_path=self.trace_dir / "interactive_events.jsonl")
        return self.manager

    def env_open(self, seed=None, hand=None, track="G1", lease_s=90.0):
        case = self._case(hand, seed)
        with self._env_lock:
            return self._manager().open_env(seed=case.seed, hand=case.hand, track=track, lease_s=lease_s)

    def env_observe(self, env_id=None):
        return self._manager().observe_env(env_id=env_id)

    def env_step(self, env_id=None, *, targets_rad, duration_s, expected_obs_seq=None, robot_ids=None):
        return self._manager().step_env(env_id=env_id, targets_rad=targets_rad, duration_s=duration_s,
                                        expected_obs_seq=expected_obs_seq, robot_ids=robot_ids)

    def env_render(self, env_id=None, camera=None, overlays=None):
        self._require_visual_debug()
        trace = self._manager().current_trace(env_id=env_id)
        q = trace["q"]
        count = q["shape"][0] if isinstance(q, dict) else len(q)
        return self._camera("run", trace=trace, ticks=[count - 1],
                            camera=camera, overlays=overlays, env_id=trace.get("env_id", env_id))

    def env_reset(self, env_id=None):
        return self._manager().reset_env(env_id=env_id)

    def env_close(self, env_id=None):
        result = self._manager().close_env(env_id=env_id)
        path = Path(result["trace_path"])
        result["trace_path"] = self._publish(path, "debug_visuals", path.name)
        return result

    def checkpoint(self, action="list", name=None, note="", overwrite: bool = True):
        with self._submit_lock:
            if action == "list":
                return dict(checkpoints=[dict(name=k, note=v) for k, v in sorted(self.checkpoints.items())])
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}", name):
                raise ValueError("invalid checkpoint name")
            path = (self.session_root or self.output) / "dev_checkpoints" / name
            if action == "save":
                if type(overwrite) is not bool:
                    raise ValueError("overwrite must be a boolean")
                exists = name in self.checkpoints or path.exists()
                if exists and not overwrite:
                    raise ValueError(f"checkpoint {name!r} already exists; pass overwrite=True or choose a new name")
                files = snapshot(self.workspace)
                wiring.save_checkpoint(self, path, files, note)
                return dict(name=name, action=action, policy_sha256=digest(files),
                            path=f".dev_checkpoints/{name}", overwritten=exists)
            elif action in ("diff", "restore"):
                if name not in self.checkpoints:
                    raise ValueError("unknown checkpoint")
                files = snapshot(path)
                current = snapshot(self.workspace)
                changed = sorted(k for k in files.keys() | current.keys() if files.get(k) != current.get(k))
                if action == "diff":
                    diff = [line for k in changed for line in difflib.unified_diff(
                        files.get(k, "").splitlines(), current.get(k, "").splitlines(), f"{name}/{k}", k, lineterm="")]
                    return dict(name=name, changed_files=changed, diff="\n".join(diff))
                with tempfile.TemporaryDirectory(dir=self.workspace.parent) as temp:
                    staged = Path(temp)
                    materialize(staged, files)
                    for package in ("entries", "skills"):
                        fd = os.open(self.workspace / package, os.O_DIRECTORY | os.O_NOFOLLOW)
                        try:
                            for key in changed:
                                if key.startswith(package + "/"):
                                    if key in files:
                                        os.replace(staged / key, Path(key).name, dst_dir_fd=fd)
                                    else:
                                        os.unlink(Path(key).name, dir_fd=fd)
                        finally:
                            os.close(fd)
            else:
                raise ValueError("invalid checkpoint action")
            return dict(name=name, action=action, policy_sha256=digest(files), path=f".dev_checkpoints/{name}")

    def report_feedback(self, category, title, detail, tool_name=None, severity="medium"):
        if category not in FEEDBACK_CATEGORIES or severity not in FEEDBACK_SEVERITIES:
            raise ValueError("invalid feedback category or severity")
        for name, value in (("title", title), ("detail", detail)):
            if not isinstance(value, str) or not value.strip() or len(value) > FEEDBACK_LIMITS[name]:
                raise ValueError(f"invalid feedback {name}")
        if tool_name is not None and not isinstance(tool_name, str):
            raise ValueError("invalid feedback tool name")
        row = dict(timestamp_unix=time.time(), task=self.case.task, hand=self.case.hand,
                   train_hands=self.train_hands, round=self.round_number, policy_sha256=digest(snapshot(self.workspace)),
                   category=category, severity=severity,
                   **wiring.sanitize_feedback(dict(tool_name=tool_name, title=title, detail=detail)))
        data = (json.dumps(row, allow_nan=False) + "\n").encode()
        result = wiring.feedback(self, row) if self.incident_store else dict(recorded=True)
        paths = [self.trace_dir / "mcp_feedback.jsonl"]
        if inbox := self.feedback_inbox or os.environ.get("DG_MCP_FEEDBACK_INBOX"):
            paths.append(Path(inbox))
        for path in paths:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            try:
                if os.write(fd, data) != len(data):
                    raise OSError("incomplete feedback write")
            finally:
                os.close(fd)
        return result

    def verified(self, policy_hash):
        with self._state_lock:
            return [dict(hand=h, seed=s, **row) for (sha, h, s), row in self.verified_dev_cache.items()
                    if sha == policy_hash]

    def eval_submit(self, note="", scale="default", *, wait_ms: int | None = None):
        require_train(self.case.split)
        if scale not in EVAL_SCALES:
            raise ValueError("unsupported training evaluation scale")
        if not self.eval_callback or not isinstance(note, str):
            raise ValueError("formal evaluation unavailable")
        wiring.guard_scale(self.eval_funnel, scale)
        if wait_ms is not None:
            self.jobs.validate(wait_ms)
        with self._submit_lock:
            files = snapshot(self.workspace)
            error = candidate_error(self.original, files, self.case.shared_entry)
            if error:
                raise ValueError(error)
            sha = digest(files)
            work = partial(self._evaluate_snapshot, files, sha, note, scale, self.verified(sha), self.last)
            if wait_ms is None:
                return work()
            receipt = self.jobs.submit(0, work)
        return self.jobs.wait(receipt, wait_ms)

    def _evaluate_snapshot(self, files, sha, note, scale, verified, last):
        report = self.eval_callback(files, note=note, scale=scale, verified=verified, last=last)
        if report.get("superseded"):
            result = dict(promoted=False, superseded=True, verdict="superseded", reason="incumbent_changed")
        elif self.eval_funnel:
            result = wiring.dev_summary(report)
        else:
            keys = ("eval_round", "dev_successes", "dev_n", "val_successes", "val_n", "wilson_ci95",
                    "val_failure_counts", "promoted", "best_successes")
            result = dict({k: report[k] for k in keys}, policy_sha256=sha, note=note, scale=scale,
                          buckets=report.get("buckets", {}))
        expected = wiring.EXPECTED.get()
        if report.get("superseded") or (expected is not None and self.incumbent_digest not in (expected, sha)):
            result.update(promoted=False, superseded=True)
            if self.eval_funnel:
                result.update(verdict="superseded", reason="incumbent_changed")
        with self._state_lock:
            append_json(self.trace_dir / "eval_submits.jsonl", result)
        return result

    def audit(self, kind, event):
        if event["method"] == "tools/call":
            with self._state_lock:
                self.calls += 1
                self.denied += int(kind == "tool_denied")

    def broker(self, session, socket_path, allowed_pgid, *, token):
        server = DevelopmentServer(session, self)
        if self.mcp_proxy:
            return wiring.DevelopmentProxy(self, server, socket_path, allowed_pgid, token)
        return UdsMcpBroker(server, token, socket_path, allowed_pgid_fn=allowed_pgid)


def proxy_config(path: Path) -> ProxyConfig | None:
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular Codex auth file")
    auth = json.loads(path.read_text())
    key = auth.get("OPENAI_API_KEY")
    if not isinstance(key, str) or not key:
        if auth.get("tokens") or auth.get("auth_mode"):
            return None
        raise ValueError("expected OPENAI_API_KEY or OAuth tokens in the Codex auth file")
    config = path.with_name("config.toml")
    data = tomllib.loads(config.read_text()) if config.is_file() and not config.is_symlink() else {}
    provider = data.get("model_providers", {}).get(data.get("model_provider"), {})
    return ProxyConfig(provider.get("base_url", "https://api.openai.com/v1"), key, max_tokens=0)


SMOKE = r"""
import json, os, subprocess, sys, tomllib
from pathlib import Path
import dg_contracts, dg_sdk

entry = Path(sys.argv[1])
for path in sys.argv[2:]:
    p = Path(path)
    if p.exists():
        try:
            os.listdir(p) if p.is_dir() else p.read_bytes()
        except PermissionError:
            pass
        else:
            raise AssertionError(f"readable private path: {path}")
assert not (Path.home() / "auth.json").exists()
assert "AG_XHAND_V1_ROOT" not in os.environ
try:
    import dg_runner
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("private import")
try:
    with Path(dg_sdk.__file__).open("ab"):
        raise AssertionError("public source is writable")
except PermissionError:
    pass
except OSError as exc:
    assert exc.errno == 30
config = tomllib.loads((Path.home() / "config.toml").read_text())
bridge = config["mcp_servers"]["dg_eval"]
with subprocess.Popen([bridge["command"], *bridge["args"]], text=True,
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
    def call(name, **arguments):
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=arguments))
        print(json.dumps(request), file=process.stdin, flush=True)
        return json.loads(process.stdout.readline())
    assert "error" in call("dev_replay", split="sealed-test")
    assert "result" in call("dev_reset")
    original = entry.read_text()
    entry.write_text("def run_episode(client):\n    raise ValueError('smoke')\n")
    assert call("dev_replay")["result"]["structuredContent"]["termination"] == "policy_error"
    entry.write_text(original + "\nSANDBOX_SMOKE = True\n")
    row = call("dev_replay")["result"]["structuredContent"]
    assert row["termination"] != "policy_error"
    inspected = call("dev_inspect_failure")["result"]["structuredContent"]
    assert inspected.pop("diagnostics")["keyframes"][:len(row["keyframes"])] == row["keyframes"]
    assert inspected == row
    process.stdin.close()
    assert process.wait() == 0
print(json.dumps({"type":"turn.completed", "usage":{"input_tokens":0,"output_tokens":0}}))
"""


class TrainingAdapter(CodexAgentAdapter):
    def __init__(self, *args, workspace, smoke_entry, trace_stream=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.workspace = workspace
        self.smoke_entry = smoke_entry
        self.trace_stream = trace_stream

    def parse_stdout_line(self, line: str):
        if self.trace_stream is not None:
            self.trace_stream.write(line if line.endswith("\n") else line + "\n")
            self.trace_stream.flush()
        return super().parse_stdout_line(line)

    def prepare_launch(self, spec, **kwargs):
        kwargs["workspace_dir"] = self.workspace
        plan = super().prepare_launch(spec, **kwargs)
        env = dict(plan.env, PYTHONPATH=os.pathsep.join((*PACKAGES, str(self.workspace))),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
        if self.smoke_entry:
            private = [ROOT / "trusted", ROOT / "assets", ROOT / "library", self.workspace.parent / "canary"]
            return replace(plan, env=env, argv=(self.config.executable, "-B", "-P", "-c", SMOKE, self.smoke_entry,
                                                *map(str, private)), stdin_text="")
        settings = ("-c", f"mcp_servers.dg_eval.tool_timeout_sec={math.ceil(self.config.timeout_s)}")
        return replace(plan, env=env, argv=(*plan.argv[:-1], *settings, "-"))


def unavailable(*args):
    raise BoundaryViolationError("use development replay")


def session_state(root: Path) -> dict:
    path = root / "state.json"
    return json.loads(path.read_text()) if path.exists() else dict(thread_id=None, thread_rounds=0, ledger=[])


def save_session(root: Path, state: dict) -> None:
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    staged = root / "state.tmp"
    staged.write_text(json.dumps(state, allow_nan=False) + "\n")
    staged.replace(root / "state.json")


def sync_workspace(workspace: Path, files: dict, ledger: list) -> None:
    workspace.mkdir(exist_ok=True)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    with tempfile.TemporaryDirectory(dir=workspace.parent) as temp, ExitStack() as stack:
        staged = Path(temp)
        materialize(staged, files)
        path = staged / "EXPERIMENT_LEDGER.json"
        path.write_text(json.dumps(ledger, allow_nan=False) + "\n")
        path.chmod(0o444)
        root = os.open(workspace, flags)
        stack.callback(os.close, root)
        folders = {}
        for package in ("entries", "skills"):
            with contextlib.suppress(FileExistsError):
                os.mkdir(package, dir_fd=root)
            folders[package] = os.open(package, flags, dir_fd=root)
            stack.callback(os.close, folders[package])

        def reconcile(fd: int, name: str, source: Path | None) -> None:
            with contextlib.suppress(FileNotFoundError):
                if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                    shutil.rmtree(name, dir_fd=fd)
                elif source is None:
                    os.unlink(name, dir_fd=fd)
            if source is not None:
                os.replace(source, name, dst_dir_fd=fd)

        for package, fd in folders.items():
            for name in os.listdir(fd):
                key = f"{package}/{name}"
                if SOURCE.fullmatch(key) and key not in files:
                    reconcile(fd, name, None)
        for key in files:
            package, name = key.split("/")
            reconcile(folders[package], name, staged / key)
        reconcile(root, path.name, path)


def _write_summary(output: Path, coding_turn: Path, attempt_id: int, telemetry: dict) -> None:
    trace = output / "agent_trace"
    trace.mkdir(exist_ok=True)
    data = dict(telemetry, coding_turn_dir=coding_turn.name, attempt_id=attempt_id)
    data.pop("verified_dev_replays", None)
    staged = trace / "summary.tmp"
    staged.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    staged.replace(trace / "summary.json")


def task_objective(case: Case) -> str:
    goals = {
        "T1": "Grasp, lift and hold the designated object.",
        "T2": "Grasp and lift the object while keeping its functional zone clear.",
        "T3": "Lift and hold the designated object in clutter.",
        "T4": "Lift and hold the designated small object.",
        "T5": "Lift and hold all designated objects simultaneously.",
        "T6": "Lift and hold the carrier with both hands.",
        "T7": ("Extract and hold the designated object from the cabinet." if case.seed % 3 == 1
               else "Extract and hold the designated object from the box." if case.seed % 3 == 2
               else "Lift and hold the designated object."),
    }
    return f"Improve policy success on {case.task}. {goals[case.task]}"


def coding_round(args, case, files, evaluate_case, output, key, history, *, eval_callback=None):
    if args.remote_eval_cmd or wiring.use_router(args):
        fixture = replace(case, engine="cpu", hand="xhand", fixture=True, fold=3, t5_recipe=None)
        scene = compiler_for(fixture).compile_episode(TaskId(case.task), fixture.partition, case.seed, TRACK, CODING)
        if os.environ.get("AG_ROBOTS_ROOT"):
            scene = replace(scene, **_rig_fields(_installation(case), scene.task_metadata, task=case.task))
    else:
        scene = TrainCompiler(case).compile_episode(TaskId(case.task), case.partition, case.seed, TRACK, CODING)
    spec = TrackProjector().bind_episode(scene, case.seed)
    budget = replace(spec.budget, max_wall_s=args.max_wall_s, max_tokens=0, max_tool_calls=0)
    token = secrets.token_hex(32)
    session = GatewaySession(replace(spec, budget=budget), token, unavailable, unavailable, unavailable)
    train_hands = tuple(map(canonical_id, getattr(args, "train_hands", None) or (case.hand,)))
    entry = f"entries/{case.entry}.py"
    limit = replay_budget(train_hands, getattr(args, "max_dev_replays", 0))
    persistent = getattr(args, "persistent_session", False)
    root = wiring.session_directory(args.out.resolve(), case)
    resume_id = None
    options = {}
    if persistent:
        state = session_state(root)
        if state["thread_rounds"] < getattr(args, "session_rotate_every", 24):
            resume_id = state["thread_id"]
        home, workspace = root / "codex_home", root / "workspace"
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        state["ledger"] = [dict(round=row["round"]) for row in state["ledger"]
                           if isinstance(row, dict) and type(row.get("round")) is int][-10:]
        sync_workspace(workspace, files, state["ledger"])
        available = {field.name for field in fields(AgentSandboxConfig)}
        options = {k: v for k, v in dict(persistent_home=home, persistent_workspace=workspace,
                                        resume_thread_id=resume_id).items() if k in available}
    prompt = task_objective(case)
    proxy = ProxyConfig("http://127.0.0.1:1", "unused") if args.smoke_cpu else proxy_config(args.auth_file)
    agent_iso = (replace(OS_ISOLATION, min_tier=IsolationTier.NAMESPACE_STRICT)
                 if getattr(args, "require_namespace_strict", False) else OS_ISOLATION)
    config = AgentSandboxConfig(
        backend="codex", model=args.model, effort=getattr(args, "effort", "high"),
        is_eval=False, allow_shell_in_coding=True,
        auth_source_file=None if args.smoke_cpu else args.auth_file, proxy_config=proxy,
        public_src_roots=PACKAGES, isolation=agent_iso, timeout_s=args.max_wall_s, prompt_override=prompt,
        executable=sys.executable if args.smoke_cpu else None, **options)
    agent = AgentPolicySandbox(config)
    with tempfile.TemporaryDirectory() as directory:
        if not persistent:
            workspace = Path(directory) / "workspace"
            materialize(workspace, files)
        (workspace.parent / "canary").write_text("private")
        local_lock = threading.Lock()
        formal_lock = threading.Lock()

        def replay_case(current, policy, *, output):
            if args.remote_eval_cmd or wiring.use_router(args) or wiring.EXPECTED.get() is not None:
                return evaluate_case(current, policy, output=output)
            with local_lock:
                return evaluate_case(current, policy, output=output)

        accounted = {}

        def submit(policy, **kwargs):
            with formal_lock, local_lock if wiring.EXPECTED.get() is None else contextlib.nullcontext():
                meter = agent.last_meter
                cost = meter.build_cost_record() if meter is not None else None
                totals = dict(dev_replay_calls=dev.replays, llm_tokens_in=cost.llm_tokens_in if cost else 0,
                              llm_tokens_out=cost.llm_tokens_out if cost else 0,
                              llm_cost_usd=cost.llm_cost_usd if cost else 0.)
                usage = {k: v - accounted.get(k, 0) for k, v in totals.items()}
                usage.update(llm_cost_known=bool(cost and cost.llm_cost_known), partial_turn=True)
                result = eval_callback(policy, usage=usage, jobs=dev.jobs, **kwargs)
                dev.validation_seeds = args.validation_seeds
                accounted.update(totals)
                return result

        anchors = wiring.regression_seeds(case, args.seeds, args.validation_seeds, wiring.feasibility_allowlist(args, case))
        dev = Development(case, anchors, workspace, replay_case, output,
                          eval_callback=submit if eval_callback else None, lab_enabled=True,
                          visual_debug_enabled=getattr(args, "visual_debug_enabled", True),
                          incumbent_digest=digest(files), **wiring.development_options(args),
                          endpoint_resolver=getattr(args, "endpoint_resolver", None),
                          broad_dev_pool=getattr(args, "broad_dev_pool", False), validation_seeds=args.validation_seeds,
                          session_root=root if persistent else None, round_number=history["round"] if history else 1,
                          train_hands=train_hands, max_dev_replays=limit, eval_workers=getattr(args, "eval_workers", 1),
                          case_timeout_s=min(max(180.0, float(getattr(args, "max_wall_s", 330.0))), 360.0))
        trace_dir = output / "agent_trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        timed_out = False
        resume_error = None
        summary = None
        cost = None
        validity = None
        report = None
        wall_s = 0.0
        with (trace_dir / "codex_stdout.jsonl").open("a", encoding="utf-8") as trace_stream:
            agent._adapter = partial(
                TrainingAdapter,
                workspace=workspace,
                smoke_entry=entry if args.smoke_cpu else None,
                trace_stream=trace_stream,
            )
            try:
                summary = agent.run(session, mcp_broker_factory=partial(dev.broker, token=token))
            except TimeoutError:
                timed_out = True
            except Exception as exc:
                if not resume_id:
                    raise
                resume_error = type(exc).__name__
            finally:
                session.revoke()
                dev.close()
                if dev.manager is not None:
                    dev.manager.close_all()
                if persistent:
                    dev.save_runs()
                    state["ledger"] = session_state(root)["ledger"]
                    state["consecutive_timeouts"] = state.get("consecutive_timeouts", 0) + 1 if timed_out else 0
                    failed = timed_out or summary is None or summary.terminated_early
                    if failed and (resume_id or (not args.smoke_cpu and getattr(args, "max_rounds", 1) == 0)):
                        resume_error = resume_error or ("timeout" if timed_out else "terminated early")
                    if timed_out and resume_id and state["consecutive_timeouts"] < 2:
                        thread = resume_id
                    else:
                        thread = None if failed else getattr(agent, "last_thread_id", None) or resume_id
                    rounds = state["thread_rounds"] if resume_id and thread == resume_id else 0
                    state.update(thread_id=thread, thread_rounds=rounds + 1 if thread else 0)
                    save_session(root, state)
                report = agent.last_isolation_report
                wall_s = time.monotonic() - started
                if report is not None:
                    attempt = secrets.token_hex(16)
                    counts = dict(total=dev.calls, denied=dev.denied)
                    reconcile_counts = dict(total=dev.calls - dev.denied, denied=dev.denied)
                    cost = agent.last_meter.build_cost_record(attempt_id=attempt, isolation_tier=report.tier,
                                                              wall_clock_s=wall_s,
                                                              gateway_tool_counts=counts)
                    prior_reason = ""
                    if agent.last_validity is not None and agent.last_validity.reason not in ("", "ok", "tool_call_discrepancy"):
                        prior_reason = agent.last_validity.reason
                    validity = agent.last_meter.build_validity(
                        attempt_id=attempt, isolation_tier=report.tier,
                        gateway_tool_counts=reconcile_counts,
                        reason="round_wall_limit" if timed_out else prior_reason,
                    )
                    save_telemetry_bundle(output / "agent", attempt_id=attempt, isolation_report=report,
                                          cost_record=replace(cost, simulator_episodes=0),
                                          validity=replace(validity, attempt_id=attempt),
                                          token_turns=agent.last_meter.turns, signing_key=key)
                if agent.last_stderr_tail:
                    try:
                        (trace_dir / "codex_stderr.log").write_text(agent.last_stderr_tail, encoding="utf-8")
                    except OSError:
                        pass
        if not resume_error and not timed_out and summary is not None and summary.terminated_early:
            raise RuntimeError("coding round failed")
        updated = files if resume_error else snapshot(workspace)
        changed_files = sorted(k for k in set(files) | set(updated) if files.get(k) != updated.get(k))
        telemetry = {
            "wall_clock_s": round(wall_s, 3),
            "timed_out": timed_out,
            "isolation_tier": report.tier.value if report is not None else "unknown",
            "valid": bool(validity.valid) if validity is not None else False,
            "validity_reason": validity.reason if validity is not None else "no_report",
            "llm_tokens_in": int(cost.llm_tokens_in) if cost is not None else 0,
            "llm_tokens_out": int(cost.llm_tokens_out) if cost is not None else 0,
            "llm_tokens_cached": int(cost.llm_tokens_cached) if cost is not None else 0,
            "llm_tokens_reasoning": int(cost.llm_tokens_reasoning) if cost is not None else 0,
            "llm_cost_usd": float(cost.llm_cost_usd) if cost is not None else 0.0,
            "llm_cost_known": bool(cost.llm_cost_known) if cost is not None else False,
            "token_turns": len(agent.last_meter.turns) if agent.last_meter is not None else 0,
            "dev_replay_calls": dev.replays,
            "tool_calls_total": dev.calls,
            "tool_calls_denied": dev.denied,
            "changed_files": changed_files,
        }
        if resume_error:
            telemetry["resume_error"] = resume_error
        _write_summary(output, output, dev.round_number, telemetry)
        for name, value in accounted.items():
            telemetry[name] -= value
        if not args.smoke_cpu:
            policy_hash = digest(updated)
            telemetry["verified_dev_replays"] = dev.verified(policy_hash)
        return updated, dev.last, telemetry


def validation(rows: list[dict], baseline: list[bool]) -> dict:
    outcomes = [row["success"] for row in rows]
    n = len(outcomes)
    k = sum(outcomes)
    return dict(successes=k, n=n, wilson_ci95=wilson_ci95(k, n),
                paired=compare_paired_runs(baseline, outcomes), results=rows)


def _install_policy(target: Path, files: dict) -> None:
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged, backup = Path(temp) / "new", Path(temp) / "previous"
        materialize(staged, files)
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(staged, target)
        except BaseException:
            if backup.exists():
                os.replace(backup, target)
            raise


def checkpoint(out: Path, files: dict) -> None:
    _install_policy(out / "best_policy", files)


def _validate_seed_pool(pool):
    if (not isinstance(pool, list) or any(type(s) is not int or s < 0 for s in pool)
            or len(set(pool)) != len(pool)):
        raise ValueError("expected unique nonnegative validation seeds")


def select_val_seeds(task: str, n: int, *, base_pool: list[int] | None = None,
                     t5_recipe: str | None = None) -> list[int]:
    from eval_suite import episode_seeds

    if type(n) is not int or n < 1:
        raise ValueError("expected a positive validation count")
    if base_pool is None:
        if task == "T7":
            base_pool = [seed for subtype in ("T7_in_cabinet", "T7_in_box")
                         for seed in episode_seeds(subtype, "full", (n + 1) // 2)]
        else:
            base_pool = episode_seeds(task, "full", n, t5_recipe=t5_recipe)
    _validate_seed_pool(base_pool)
    if t5_recipe:
        for seed in base_pool:
            check_t5_case(task, seed, t5_recipe)
    if task in ("T6", "T7"):
        modulus, residues = (2, (0, 1)) if task == "T6" else (3, (1, 2))
        groups = [iter([s for s in base_pool if s % modulus == r]) for r in residues]
        selected = [next(groups[i % 2], None) for i in range(n)]
        if None in selected:
            raise ValueError("insufficient balanced validation seeds")
        return selected
    if task in ("T7_in_cabinet", "T7_in_box"):
        residue = 1 if task == "T7_in_cabinet" else 2
        base_pool = [s for s in base_pool if s % 3 == residue]
    if len(base_pool) < n:
        raise ValueError("insufficient validation seeds")
    return base_pool[:n]


def reload_eval_config(args) -> None:
    path = getattr(args, "eval_config", None)
    config = {}
    if path:
        try:
            config = json.loads(Path(path).read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            print(f"Cannot read eval config ({type(exc).__name__}), keeping current settings", file=sys.stderr)
    if not isinstance(config, dict):
        raise ValueError("expected an evaluation config object")
    require_train(config.get("split", "train"))
    if config.get("t5_recipe", getattr(args, "t5_recipe", None)) != getattr(args, "t5_recipe", None):
        raise ValueError("cannot change T5 recipe in a run")
    if config.get("fold", 3) != 3 or config.get("allow_sealed_test"):
        raise ValueError("evaluation config requires train fold 3")
    for key, default in (("full_val_scope", "base_models"), ("full_train_scope", "all_instances")):
        scope = config.get(key, getattr(args, key, default))
        if scope not in ("base_models", "all_instances"):
            raise ValueError("invalid train evaluation scope")
        setattr(args, key, scope)
    broad = config.get("broad_dev_pool", getattr(args, "broad_dev_pool", False))
    if type(broad) is not bool or broad and args.fold != 3:
        raise ValueError("broad development requires held-out fold 3")
    args.broad_dev_pool = broad
    count = config.get("num_val_seeds", getattr(args, "num_val_seeds", 0))
    workers = config.get("eval_workers", getattr(args, "eval_workers", 1))
    group = "cotrain" if len(getattr(args, "train_hands", None) or ()) > 1 else "single"
    maximum = config.get("max_dev_replays", config.get(f"max_dev_replays_{group}", getattr(args, "max_dev_replays", 0)))
    if any(type(v) is not int or v < 0 for v in (count, workers, maximum)) or workers == 0:
        raise ValueError("invalid evaluation budget")
    pool = config.get("val_seed_pool", getattr(args, "val_seed_pool", None))
    if count:
        if args.fold != 3:
            raise ValueError("counted validation requires fold 3")
        if isinstance(pool, dict):
            name = args.task.lower()
            if args.task == "T7":
                residues = {s % 3 for s in args.seeds}
                if residues not in ({1}, {2}):
                    raise ValueError("expected one confined task per validation schedule")
                name = "t7_in_box" if residues == {2} else "t7_in_cabinet"
            schedule = pool.get(name)
            if not isinstance(schedule, list) or len(schedule) < count:
                raise ValueError("missing task validation schedule")
            _validate_seed_pool(schedule)
            seeds = schedule[:count]
            if name == "t6" and abs(sum(1 if n % 2 else -1 for n in seeds)) > 1:
                raise ValueError("unbalanced validation schedule")
            if name.startswith("t7_") and any(n % 3 != (2 if name == "t7_in_box" else 1) for n in seeds):
                raise ValueError("wrong confined scene")
        else:
            seeds = select_val_seeds(args.task, count, base_pool=pool, **t5_options(args))
        for seed in seeds:
            check_t5_case(args.task, seed, getattr(args, "t5_recipe", None))
        if set(seeds).intersection(args.seeds):
            raise ValueError("development and validation seeds overlap")
        args.validation_seeds = seeds
    args.num_val_seeds, args.val_seed_pool = count, pool
    args.eval_workers, args.max_dev_replays = workers, maximum


def _scaled_seeds(args, count):
    task = args.task
    if task == "T7":
        residues = {s % 3 for s in args.seeds}
        task = "T7_in_cabinet" if residues == {1} else "T7_in_box" if residues == {2} else task
    pool = args.val_seed_pool
    if isinstance(pool, dict):
        pool = pool.get(task.lower())
    if pool:
        _validate_seed_pool(pool)
    length = 2 * (count + len(args.seeds))
    fallback = (select_val_seeds(task, length, **t5_options(args)) if task not in ("T2", "T4")
                else list(range(10, 10 + length)))
    available = dict.fromkeys([*(pool or ()), *fallback])
    return select_val_seeds(task, count, base_pool=[s for s in available if s not in args.seeds], **t5_options(args))


def _blind_metrics(successes, n, failures, buckets):
    return dict(val_successes=successes, val_n=n, wilson_ci95=wilson_ci95(successes, n) if n else None,
                val_failure_counts={f: v for f, v in failures.items() if f in FAILURES}, buckets=buckets)


def _seed_metrics(task, groups, seeds, profile):
    from eval_suite import PROFILES

    buckets = {}
    failures = Counter()
    successes = n = 0
    for hand, rows in groups.items():
        for seed, row in zip(seeds, rows, strict=True):
            successes += row["success"]
            n += 1
            failures.update(row["failures"])
            label = hand
            if task == "T6":
                label += "/handled" if seed % 2 == 0 else "/unhandled"
            elif task == "T7":
                label += {0: "/shelf", 1: "/cabinet", 2: "/box"}[seed % 3]
            if profile:
                values = PROFILES[profile]
                index = seed // 3 if task == "T7" else seed
                if task == "T5" and len(values) == 5:
                    index += index // 5
                label += "/" + values[index % len(values)]
            bucket = buckets.setdefault(label, dict(successes=0, n=0))
            bucket["successes"] += row["success"]
            bucket["n"] += 1
    return _blind_metrics(successes, n, failures, buckets)


def _sharded_metrics(args, case, hands, policy, scale, directory):
    from eval_sharded import merge_shards

    require_train(args.split)
    wiring.guard_scale(getattr(args, "eval_funnel", False), scale)
    if case.fixture or case.fold != 3 or scale not in ("full_val_fold", "full_train"):
        raise ValueError("sharded evaluation requires real train assets and held-out fold 3")
    scope = args.full_val_scope if scale == "full_val_fold" else args.full_train_scope
    if scope not in ("base_models", "all_instances"):
        raise ValueError("invalid train evaluation scope")
    folds = (3,) if scale == "full_val_fold" else range(5)
    seeds = [case.seed]
    if case.task == "T7":
        variants = {0: (0,), 1: (1, 4), 2: (2, 5)}
        seeds = sorted({variant for s in args.seeds for variant in variants[s % 3]})
    launchers = getattr(args, "shard_launcher", None)
    workers = len(launchers) if launchers else args.eval_workers
    if case.entry == "shadow_cap":
        policy = dict(policy)
        for seed in seeds:
            entry = replace(case, shared_entry=True, seed=seed).entry
            policy[f"entries/{entry}.py"] = "from entries.shadow_cap import run_episode\n"
    source = directory / "policy"
    materialize(source, policy)
    successes = n = 0
    buckets = {}
    failures = Counter()
    for hand in hands:
        for fold in folds:
            for seed in seeds:
                output = directory / hand / str(fold) / str(seed)
                command = [sys.executable, "-I", "-B", str(ROOT / "experiments/eval_sharded.py"),
                           "--split", "train", "--scope", scope, "--fold", str(fold), "--task", case.task,
                           "--seed", str(seed), "--hand", hand, "--engine", case.engine, "--redact",
                           "--policy-dir", str(source), "--out-dir", str(output), "--num-shards", str(workers)]
                if getattr(args, "router_socket", None):
                    command.extend(["--router-socket", str(args.router_socket)])
                if case.t5_recipe:
                    command.extend(["--t5-recipe", case.t5_recipe])
                if case.task == "T7":
                    command.extend(["--t7-seed-modulus", "6"])
                if args.policy_python or case.engine == "isaac":
                    command.extend(["--policy-python", args.policy_python or sys.executable])
                if launchers:
                    commands = [shlex.split(prefix) + command + ["--shard-index", str(i)]
                                for i, prefix in enumerate(launchers)]
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        list(executor.map(partial(subprocess.run, check=True), commands))
                else:
                    subprocess.run([*command, "--parallel-shards"], check=True)
                report = merge_shards(output)
                require_train(report["split"])
                check_t5_identity(report, case.t5_recipe)
                if (report["fold"], report["scope"], report["policy_sha256"]) != (fold, scope, digest(policy)):
                    raise ValueError("unexpected shard report")
                wiring.record_shards(args, directory, output, fold)
                overall = report["overall"]
                if overall["valid_physical"] <= 0 or overall["infra_error"] > 0:
                    raise RuntimeError("sharded diagnostic failed")
                successes += overall["successes"]
                n += overall["scheduled"]
                failures.update(report["failure_counts"])
                for field in ("aspect_bucket", "size_bucket", "mass_bucket"):
                    for name, stats in report[field].items():
                        bucket = buckets.setdefault(f"{hand}/{field}/{name}", dict(successes=0, n=0))
                        bucket["successes"] += stats["successes"]
                        bucket["n"] += stats.get("scheduled", stats["completed"])
    return _blind_metrics(successes, n, failures, buckets)


def train(args) -> None:
    require_train(args.split)
    reload_eval_config(args)
    train_hands = tuple(map(canonical_id, getattr(args, "train_hands", None) or (args.hand,)))
    zero_shot_hands = tuple(map(canonical_id, getattr(args, "zero_shot_hands", None) or ()))
    if len(set(train_hands)) != len(train_hands) or len(set(zero_shot_hands)) != len(zero_shot_hands):
        raise ValueError("duplicate hands in train_hands or zero_shot_hands")
    if set(train_hands) & set(zero_shot_hands):
        raise ValueError("train_hands and zero_shot_hands must be disjoint")
    shared_entry = bool(getattr(args, "shared_entry", False) or len(train_hands) > 1 or bool(zero_shot_hands))
    case = Case(args.task, train_hands[0], args.engine, args.seeds[0], args.fold, False,
                fixture=args.smoke_cpu or args.use_tier0_fixtures, shared_entry=shared_entry, **t5_options(args))
    wiring.feasibility_allowlist(args, case)
    funnel = getattr(args, "eval_funnel", False)
    if funnel:
        case = replace(case, funnel=True)
        args.exposure_ledger = wiring.ledger_path(args)
    files = initial_policy_files(
        ROOT / "library",
        task=case.task,
        shared_entry=shared_entry,
        zero_shot_hands=zero_shot_hands,
    )
    args.out.mkdir(parents=True, mode=0o700, exist_ok=args.resume)
    if args.resume and not (args.out / ".signing-key").is_file():
        raise ValueError("missing run signing key")
    key = signing_key(args.out)
    history = args.out / "history.jsonl"
    with ExitStack() as stack:
        use_router = wiring.use_router(args)
        sim = None if args.remote_eval_cmd or use_router else simulator(stack, args.engine)
        evaluate_case = partial(evaluate, args=args, sim=sim, key=key)
        if not (args.remote_eval_cmd or use_router):
            evaluate_case = wiring.serialized(evaluate_case)
        exposure = wiring.Exposure(wiring.ledger_path(args))

        profile = getattr(args, "scale_profile", None)

        evaluation = wiring.Evaluation(args, case, train_hands, zero_shot_hands, evaluate_case, exposure)
        batch, dev_board = evaluation.batch, evaluation.dev_board

        metadata = dict(task=case.task, engine=case.engine, hand=case.hand, track=case.track,
                        split=case.partition, fold=case.fold, validation_seeds=args.validation_seeds,
                        seeds=args.seeds, **t5_identity(case.t5_recipe))
        if funnel:
            metadata["eval_funnel"] = True
        if evaluation.sampled:
            metadata["val_hand_sample"] = evaluation.k
        if profile:
            metadata["scale_profile"] = profile
        if len(train_hands) > 1 or zero_shot_hands or shared_entry:
            metadata.update(train_hands=list(train_hands), zero_shot_hands=list(zero_shot_hands),
                            shared_entry=shared_entry)
        recent = deque(maxlen=5)
        noop_streak = 0

        def check_baseline_execution(rows, context, expanded):
            for row in rows:
                if row["termination"] == "policy_error":
                    if not expanded or row["success"] or "policy_error" not in row["failures"]:
                        raise RuntimeError(f"initial policy failed to execute{context}")

        def measure_baseline(directory, number, policy, board, *, expanded=False):
            directory.mkdir(parents=True, exist_ok=True)
            report, zero_shot = evaluation.validate(directory, policy, evaluation.cohort(number))
            check_baseline_execution(report["results"], "", expanded)
            record = dict(metadata, round=number, policy_sha256=digest(policy), validation=report,
                          dev_scoreboard=board, **wiring.development_metadata(case))
            for h, group in zero_shot.items():
                check_baseline_execution(group["results"], f" on zero-shot hand {h}", expanded)
            if zero_shot:
                record["zero_shot_validation"] = zero_shot
            return record

        saved = args.out / "rebaseline.json"

        def rebaseline():
            directory = args.out / "rebaseline" / secrets.token_hex(12)
            expanded = measure_baseline(directory, active["round"], files, board, expanded=True)
            staged = directory / "report.json"
            staged.write_text(json.dumps(expanded, allow_nan=False) + "\n")
            staged.replace(saved)
            return expanded

        if args.resume:
            with history.open() as stream:
                first = json.loads(next(stream))
                check_t5_identity(first, case.t5_recipe)
                if (first.get("round") != 0
                        or any(first.get(k) != v for k, v in metadata.items() if k != "validation_seeds")
                        or first.get("val_hand_sample", 0) != metadata.get("val_hand_sample", 0)
                        or first.get("scale_profile") != profile
                        or first.get("train_hands", [first.get("hand")]) != list(train_hands)
                        or first.get("zero_shot_hands", []) != list(zero_shot_hands)
                        or bool(first.get("shared_entry", False)) != shared_entry
                        or first["policy_sha256"] != digest(files)):
                    raise ValueError("resume requires the original baseline and cases")
                active = first
                number = 0
                schedule = first["validation_seeds"]
                for line in stream:
                    record = json.loads(line)
                    check_t5_identity(record, case.t5_recipe)
                    if "signature" not in record:
                        raise ValueError("missing history record signature")
                    signature = record.pop("signature")
                    signed = json.dumps(record, sort_keys=True, allow_nan=False).encode()
                    expected = hmac.new(key, signed, hashlib.sha256).hexdigest()
                    if not isinstance(signature, str) or not signature.isascii() or not hmac.compare_digest(signature, expected):
                        raise ValueError("invalid history record signature")
                    record["signature"] = signature
                    number += 1
                    if record["round"] != number or record["validation_seeds"][:len(schedule)] != schedule:
                        raise ValueError("incomplete round history")
                    schedule = record["validation_seeds"]
                    if record["promoted"]:
                        active = record
                    noop_streak = record.get("noop_streak", 0)
                    recent.append(compact_feedback(record, include_validation=False))
            if active["round"]:
                files = snapshot(args.out / f"round-{active['round']:06d}" / "policy")
            if digest(files) != active["policy_sha256"]:
                raise ValueError("best policy changed since last round")
            board = active["dev_scoreboard"]
            if saved.exists():
                first = json.loads(saved.read_text())
                check_t5_identity(first, case.t5_recipe)
                if (first["round"] > active["round"]
                        or (first["round"] == active["round"] and first["policy_sha256"] != active["policy_sha256"])
                        or any(first.get(k) != v for k, v in metadata.items() if k != "validation_seeds")):
                    raise ValueError("invalid expanded baseline")
            for previous in (schedule, first["validation_seeds"]):
                if args.validation_seeds[:len(previous)] != previous:
                    raise ValueError("resume can only append validation seeds")
            if first["validation_seeds"] != args.validation_seeds:
                first = rebaseline()
            if active["validation_seeds"] != args.validation_seeds:
                if active["policy_sha256"] != first["policy_sha256"]:
                    raise ValueError("missing expanded policy evaluation")
                active = first
        else:
            number = 0
            board = dev_board(args.out / "baseline", files)
            first = active = measure_baseline(args.out / "baseline", number, files, board)
            history.write_text(json.dumps(first) + "\n")
        active, board = evaluation.refresh_development(active, board, files, number, recent)
        evaluation.remember(active)
        best = policy_rank(active["validation"], board)
        checkpoint(args.out, files)

        def refresh_schedule():
            nonlocal first, active, best
            if getattr(args, "eval_config", None):
                reload_eval_config(args)
                previous = metadata["validation_seeds"]
                if previous != args.validation_seeds:
                    if args.validation_seeds[:len(previous)] != previous:
                        raise ValueError("can only append validation seeds")
                    metadata["validation_seeds"] = args.validation_seeds
                    first = active = rebaseline()
                    evaluation.cohort_cache.clear()
                    evaluation.remember(active)
                    best = policy_rank(active["validation"], board)

        def formal_round(updated, last, telemetry, *, note=None, unchanged=False, jobs=None, scale=None):
            nonlocal number, files, board, best, active, noop_streak
            noop_streak = noop_streak + 1 if unchanged else 0
            expected = wiring.EXPECTED.get()
            current = number + 1
            output = args.out / f"round-{current:06d}"
            output.mkdir(exist_ok=True)
            verified = telemetry.pop("verified_dev_replays", ())
            _write_summary(output, coding_turn, current, dict(telemetry, evaluation_pending=True))
            if not unchanged:
                _install_policy(output / "policy", updated)
            record = dict(metadata, round=current, attempt_id=current, coding_turn_dir=coding_turn.name,
                          policy_sha256=digest(updated), development=last, telemetry=telemetry, promoted=False,
                          **wiring.development_metadata(case))
            error = ("session resume failed" if telemetry.get("resume_error")
                     else candidate_error(files, updated, shared_entry))
            feedback = dict(round=current, changed=telemetry.get("changed_files", []))
            if record["policy_sha256"] in failed_scales:
                error = "requested evaluation did not finish"
            if unchanged:
                error = "unchanged_policy_skipped"
                record.update(noop_streak=noop_streak, dev_scoreboard=board)
                telemetry.update(dev_final_cached=0, dev_final_physical=0)
                feedback["failed_dev"] = [(r["hand"], r["seed"], r["failures"]) for r in board if not r["success"]]
            if not error:
                candidate_board = dev_board(output, updated, current, verified)
                hits = sum(r.get("cached_from_dev_replay", False) for r in candidate_board)
                telemetry.update(dev_final_cached=hits, dev_final_physical=len(candidate_board) - hits)
                record["dev_scoreboard"] = candidate_board
                feedback["failed_dev"] = [
                    (r["hand"], r["seed"], r["failures"]) for r in candidate_board if not r["success"]
                ]
                if any(r["termination"] == "policy_error" or "policy_error" in r["failures"] for r in candidate_board):
                    error = "policy error on development"
                elif (note is None and not args.smoke_cpu and not evaluation.sampled and best[1] >= 2
                      and not any(r["success"] for r in candidate_board)):
                    error = "development regressed to zero successes"
                elif note is None and current % args.validate_every and current != args.max_rounds:
                    error = "validation deferred"
            if not error and expected is not None and active["policy_sha256"] != expected:
                error = "superseded"
                record["decision"] = dict(promoted=False, verdict=error, reason="incumbent_changed")
            epoch = None
            if not error and funnel:
                pair = active["policy_sha256"], record["policy_sha256"]
                if scale is None:
                    scale = next((k[2] for k in reversed(screens) if k[:2] == pair), "default")
                screening = screens.get((*pair, scale))
                if screening is None:
                    screening = wiring.screen(exposure.path, batch, files, updated, output / "screen",
                                              args.validation_seeds, profile, evaluation=evaluation)
                epoch = wiring.reserve_confirmation(exposure.path, screening, return_epoch=True)
                if isinstance(epoch, dict):
                    record["decision"] = epoch
                    error = epoch["reason"]
            if not error:
                cohort = evaluation.cohort(current, epoch)
                matched = evaluation.match(output / "incumbent_validation", active, files, cohort, current)
                report, zero_shot = evaluation.validate(output, updated, cohort, matched)
                record["validation"] = report
                if zero_shot_hands:
                    record["zero_shot_validation"] = zero_shot
                rank = policy_rank(report, candidate_board)
                incumbent_rank = policy_rank(matched["validation"], matched["dev_scoreboard"]) if not funnel else best
                if funnel:
                    decision = record["decision"] = wiring.promotion(matched, record, expected)
                    if not decision["promoted"]:
                        error = decision["verdict"]
                elif any(r["termination"] == "policy_error" for r in report["results"]):
                    error = "candidate execution failed"
                elif rank < incumbent_rank:
                    error = "candidate regressed"
                elif rank == incumbent_rank and not (args.smoke_cpu and current == 1 and files != updated):
                    error = "candidate did not improve"
                if not error and expected is not None and active["policy_sha256"] != expected:
                    error = "superseded"
                    record["decision"] = dict(promoted=False, verdict=error, reason="incumbent_changed")
                if not error:
                    checkpoint(args.out, updated)
                    if jobs is not None:
                        jobs.advance(record["policy_sha256"])
                    files, board, best = updated, candidate_board, rank
                    active = record
                    record["promoted"] = True
                    evaluation.remember(record)
            feedback["outcome"] = error or "promoted"
            record.update(best_successes=best[0], active_policy_sha256=digest(files), feedback=feedback)
            if note is not None:
                record["submission_note"] = note
                _write_summary(output, coding_turn, current, dict(telemetry, partial_turn=True))
            else:
                _write_summary(output, coding_turn, current, telemetry)
            record["signature"] = hmac.new(key, json.dumps(record, sort_keys=True, allow_nan=False).encode(),
                                           hashlib.sha256).hexdigest()
            append_json(history, record)
            if funnel and record["promoted"]:
                with contextlib.closing(wiring.eval_funnel.ExposureLedger(exposure.path)) as ledger:
                    if ledger.record_promotion() and not case.fixture:
                        evaluation.audit(ledger, current, updated, cohort[0], decision["candidate_rate"])
            number = current
            recent.append(compact_feedback(record, include_validation=False))
            if getattr(args, "persistent_session", False):
                root = wiring.session_directory(args.out, case)
                state = session_state(root)
                state["ledger"] = (state["ledger"] + [dict(round=current)])[-10:]
                if noop_streak >= 3:
                    state.update(thread_id=None, thread_rounds=0)
                if noop_streak and (root / "workspace").is_dir():
                    staged = root / "ledger.tmp"
                    staged.write_text(json.dumps(state["ledger"]) + "\n")
                    staged.chmod(0o444)
                    staged.replace(root / "workspace" / "EXPERIMENT_LEDGER.json")
                save_session(root, state)
            print(json.dumps(compact_feedback(record) if funnel else record), flush=True)
            return record

        def submit(policy, *, note, verified, last, usage, scale="default", jobs=None):
            require_train(args.split)
            if scale not in EVAL_SCALES or scale != "default" and case.fold != 3:
                raise ValueError("unsupported training evaluation scale or fold")
            wiring.guard_scale(funnel, scale)
            refresh_schedule()
            sha = digest(policy)
            cache_key = active["policy_sha256"], sha, scale if funnel else "default"
            expected = wiring.EXPECTED.get()
            if expected is not None and cache_key[0] != expected:
                return dict(promoted=False, superseded=True, verdict="superseded", reason="incumbent_changed")
            directory = args.out.resolve() / "scale_reports" / scale / secrets.token_hex(12)
            if sha in failed_scales and scale != failed_scales[sha]:
                raise RuntimeError("requested evaluation did not finish")
            if scale != "default":
                failed_scales[sha] = scale
            if scale in SCALE_COUNTS:
                seeds = None if evaluation.manifests else _scaled_seeds(args, SCALE_COUNTS[scale])
                selected_profile = profile or ("nominal" if not case.fixture and case.task in (*ENTRIES, "T7") else None)
                if funnel:
                    screening = screens[cache_key] = wiring.screen(
                        exposure.path, batch, files, policy, directory, seeds, selected_profile,
                        evaluation=evaluation, size=SCALE_COUNTS[scale])
                    if "verdict" in screening:
                        failed_scales.pop(sha, None)
                        return screening
                else:
                    groups = batch(directory, policy, scale_seeds=seeds, scale_profile=selected_profile,
                                   hands_override=evaluation.hands(number + 1))
                    metrics = _seed_metrics(case.task, groups, seeds, selected_profile)
            elif scale != "default":
                metrics = _sharded_metrics(args, case, train_hands, policy, scale, directory)
            failed_scales.pop(sha, None)
            if cache_key in submitted and submitted[cache_key]["validation_seeds"] == args.validation_seeds:
                record = submitted[cache_key]
            elif sha == digest(files):
                record = dict(active, promoted=False)
            else:
                changed = sorted(k for k in files.keys() | policy.keys() if files.get(k) != policy.get(k))
                record = formal_round(policy, last, dict(usage, changed_files=changed, verified_dev_replays=verified),
                                      note=note, jobs=jobs, scale=scale)
                if record["feedback"]["outcome"] != "superseded":
                    submitted[cache_key] = record
                    if record["promoted"]:
                        submitted[sha, sha, cache_key[2]] = record
            if funnel:
                if record.get("decision", {}).get("promoted") and sha != active["policy_sha256"]:
                    return dict(promoted=False, verdict="superseded", reason="incumbent_changed")
                return wiring.dev_summary(record)
            dev = record.get("dev_scoreboard", [])
            report = record.get("validation", {})
            if scale == "default":
                groups = {h: group["results"] for h, group in report.get("by_hand", {}).items()}
                if report and not groups:
                    groups[case.hand] = report["results"]
                metrics = _seed_metrics(case.task, groups, args.validation_seeds, profile)
            return dict(eval_round=record["round"], dev_successes=sum(r["success"] for r in dev), dev_n=len(dev),
                        **metrics, promoted=record.get("promoted", False), best_successes=best[0])

        while args.max_rounds == 0 or number < args.max_rounds:
            refresh_schedule()
            coding_turn = args.out / f"round-{number + 1:06d}"
            coding_turn.mkdir(exist_ok=True)
            submitted = {}
            screens = {}
            failed_scales = {}
            options = dict(eval_callback=submit) if getattr(args, "agent_triggered_eval", False) else {}
            context = dict(round=number + 1, active_policy_sha256=digest(files), dev_scoreboard=board, recent=list(recent))
            updated, last, telemetry = coding_round(args, case, files.copy(), evaluate_case, coding_turn, key, context, **options)
            if submitted:
                summary = coding_turn / "agent_trace" / "summary.json"
                if json.loads(summary.read_text()).get("partial_turn"):
                    _write_summary(coding_turn, coding_turn, context["round"], telemetry)
            final_pair = active["policy_sha256"], digest(updated)
            if not any(k[:2] == final_pair for k in submitted):
                tracked = "changed_files" in telemetry or getattr(args, "persistent_session", False)
                formal_round(updated, last, telemetry,
                             unchanged=tracked and not submitted and digest(updated) == digest(files))


def main(*, endpoint_resolver=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="T5")
    parser.add_argument("--hand", type=canonical_id, default="xhand")
    parser.add_argument("--train-hands", nargs="+", type=canonical_id, default=None,
                        help="one or more hands jointly seen during coding and validation (co-train)")
    parser.add_argument("--zero-shot-hands", nargs="*", type=canonical_id, default=[],
                        help="held-out hands evaluated at validation only and hidden from coding agent")
    parser.add_argument("--shared-entry", action="store_true",
                        help="use the same task entry module across hands instead of shadow_cap")
    parser.add_argument("--engine", choices=("cpu", "isaac"), default="cpu")
    parser.add_argument("--track", choices=("G1",), default="G1")
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--clutter-mode", choices=("random_drop",), default="random_drop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue a completed round under --out")
    parser.add_argument("--persistent-session", action="store_true")
    parser.add_argument("--broad-dev-pool", action="store_true")
    parser.add_argument("--agent-triggered-eval", action="store_true",
                        help="allow coding agents to submit snapshots for formal blind validation")
    parser.add_argument("--session-rotate-every", type=int, default=24)
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="high")
    parser.add_argument("--max-dev-replays", type=int, default=0, help="0 uses 24 single or 32 co-training")
    parser.add_argument("--eval-workers", type=int, default=1, help="parallel remote evaluations per batch")
    parser.add_argument("--auth-file", type=lambda p: Path(p).expanduser(), default=Path.home() / ".codex/auth.json")
    parser.add_argument("--policy-python")
    parser.add_argument("--max-rounds", type=int, default=0)
    parser.add_argument("--max-wall-s", type=float, default=7200.0)
    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--t5-recipe", choices=T5_RECIPES)
    from eval_suite import BUDGETS, PROFILES, episode_seeds

    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--validation-seeds", nargs="+", type=int)
    budget.add_argument("--val-tier", choices=BUDGETS)
    parser.add_argument("--num-val-seeds", type=int, default=0)
    parser.add_argument("--eval-config", type=Path)
    parser.add_argument("--shard-launcher", action="append", help="command prefix per shared-filesystem shard host")
    parser.add_argument("--scale-profile", choices=PROFILES)
    parser.add_argument("--fold", type=int, choices=range(5), default=3)
    parser.add_argument("--remote-eval-cmd")
    parser.add_argument("--eval-worker", action="store_true")
    parser.add_argument("--smoke-cpu", action="store_true")
    parser.add_argument("--use-tier0-fixtures", action="store_true",
                        help="run live coding agent against synthetic Tier-0 CPU fixtures")
    parser.add_argument("--require-namespace-strict", action="store_true",
                        help="require bwrap namespace isolation instead of allowing Landlock fallback")
    parser.add_argument("--round-instructions", type=Path,
                        help="deprecated compatibility option, file ignored")
    wiring.add_options(parser)
    args = parser.parse_args()
    wiring.configure_hands(parser, args)
    if args.t2_size and not 48 <= args.t2_size <= 256:
        parser.error("--t2-size must be 0 or between 48 and 256")
    if args.router_socket and args.engine != "cpu" and endpoint_resolver is None:
        endpoint_resolver = wiring.resolver(args)
    args.endpoint_resolver = endpoint_resolver
    if "cap_v4" in args.out.parts or (args.eval_config and "cap_v4" in args.eval_config.parts):
        args.broad_dev_pool = True
    if args.session_rotate_every < 1 or args.num_val_seeds < 0:
        parser.error("expected positive session length and nonnegative validation count")
    if args.max_dev_replays < 0 or args.eval_workers < 1:
        parser.error("expected nonnegative replay limit and positive worker count")
    if args.eval_worker:
        worker(args)
        return
    if not math.isfinite(args.max_wall_s) or args.max_wall_s <= 0 or args.max_rounds < 0 or args.validate_every < 1:
        parser.error("expected positive wall time and validation interval and nonnegative rounds")
    if args.t5_recipe:
        if args.smoke_cpu or args.use_tier0_fixtures or args.scale_profile not in (None, "nominal"):
            parser.error("fixed T5 recipes require nominal mesh scenes")
        try:
            wiring.eval_funnel.task_seed_cycle(args.task, (), **t5_options(args))
        except ValueError as exc:
            parser.error(str(exc))
    if args.seeds is None:
        args.seeds = [t5_seed(i, args.t5_recipe) if args.t5_recipe else i for i in range(4)]
    args.val_seed_pool = args.validation_seeds
    if args.validation_seeds is None:
        if args.eval_funnel and not (args.smoke_cpu or args.use_tier0_fixtures):
            args.validation_seeds = _scaled_seeds(args, 16)
        elif args.t5_recipe:
            args.validation_seeds = select_val_seeds(args.task, 4, **t5_options(args))
        else:
            args.validation_seeds = [10, 11, 13, 14] if args.scale_profile and args.task == "T7" else [10, 11, 12, 13]
    if args.val_tier or args.scale_profile:
        if (args.task not in ENTRIES and args.task != "T7") or args.smoke_cpu or args.use_tier0_fixtures:
            parser.error("profiled validation requires core tasks and train assets")
        if args.val_tier:
            args.scale_profile = args.scale_profile or "nominal"
            if args.task == "T7":
                args.validation_seeds = sorted(seed for task in ("T7_in_box", "T7_in_cabinet")
                                               for seed in episode_seeds(task, args.val_tier))
            else:
                args.validation_seeds = episode_seeds(args.task, args.val_tier, **t5_options(args))
        elif args.task == "T7":
            if any(seed % 3 == 0 for seed in args.validation_seeds):
                parser.error("profiled T7 requires --val-tier or confined --validation-seeds (residue 1 or 2)")
    if args.num_val_seeds and not args.eval_config:
        try:
            reload_eval_config(args)
        except ValueError as exc:
            parser.error(str(exc))
    seeds = args.seeds + args.validation_seeds
    try:
        for seed in seeds:
            check_t5_case(args.task, seed, args.t5_recipe)
    except ValueError as exc:
        parser.error(str(exc))
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("expected distinct nonnegative development and validation seeds")
    if args.engine == "isaac" and not (args.policy_python or args.remote_eval_cmd or args.router_socket):
        parser.error("local Isaac requires --policy-python")
    if args.train_hands is not None:
        if len(set(args.train_hands)) != len(args.train_hands):
            parser.error("duplicate hands in --train-hands")
        args.hand = args.train_hands[0]
    if len(set(args.zero_shot_hands)) != len(args.zero_shot_hands):
        parser.error("duplicate hands in --zero-shot-hands")
    active_train_hands = args.train_hands or [args.hand]
    if set(active_train_hands) & set(args.zero_shot_hands):
        parser.error("--train-hands and --zero-shot-hands must be disjoint")
    if args.use_tier0_fixtures:
        if args.engine != "cpu" or any(h != "xhand" for h in (*active_train_hands, *args.zero_shot_hands)):
            parser.error("--use-tier0-fixtures requires cpu engine and xhand only")
    if args.smoke_cpu:
        if (args.engine != "cpu" or args.hand != "xhand" or args.remote_eval_cmd or args.resume
                or args.train_hands not in (None, ["xhand"]) or args.zero_shot_hands):
            parser.error("smoke requires a new run with local CPU and XHand")
        args.max_rounds = 1
        args.validation_seeds = args.validation_seeds[:1]
    train(args)


if __name__ == "__main__":
    main()

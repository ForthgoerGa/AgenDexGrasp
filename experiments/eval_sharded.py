"""Evaluate one frozen G1 policy on a deterministic shard, or merge a complete run.

Local scenes pair the scheduled target with deterministic co-split companions.
A run directory belongs to one frozen plan.
Remote CaP workers compile train scenes by seed. Use --remote-seeds to supply
the router's validation schedule. The controller needs the same train meshes
to derive the actual first target and its buckets before dispatch.
Sealed RPC workers must start with --allow-sealed-test-eval, a dedicated port
and token, and --policy-dir matching the controller's frozen snapshot.
"""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, suppress
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Sequence, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_sandbox_train as cap
from cap_runtime import wiring
from cap_scene_shared import (
    SCENE_GEOMETRY_FIELDS, TARGET_GEOM_FIELDS, T5_CARDINALITIES, T5_RECIPES, FocalAssetPartition,
    balanced_episode_seed, check_t5_case, check_t5_identity, check_t5_receipt, check_t5_scene,
    clutter_tier_options, compile_with_forced_target, mass_bucket, scene_geometry_summary, select_companion_assets,
    size_bucket, stratified_order, t5_identity, t5_options, t5_residues,
)
from dg_assets import AssetEntry, AssetRegistry, compute_cap_train_fold, load_pinned_train_catalog
from dg_contracts import BoundaryViolationError, ExecutionMode, InvalidContractError, TaskId
from dg_judge import compare_paired_runs, wilson_ci95
from dg_records import CompiledSceneSpec
from dg_tasks import TaskCompiler
from eval_suite import aspect_bucket, stratify

SPEC = cap.ROOT / "assets/splits/xhand_v1_spec.json"
STATUSES = ("ok", "invalid_asset", "timeout", "error", "policy_failure")
ENTRIES = {"T1": "t1_general", **cap.TASKS}
T5_TIER_A = "t5_tier_a_2to3_standard"
T5_TIER_B = "t5_tier_b_hard_flat_micro_or_4to6"
T5_TIER_A_MIN_HEIGHT_Z_M = 0.020
T5_TIER_A_MIN_MAX_EXTENT_M = 0.035
BUNDLE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
T = TypeVar("T")


def t5_difficulty_tier(row: dict) -> str:
    n_targets = row.get("n_targets")
    if n_targets is None and type(row.get("seed")) is int:
        n_targets = T5_CARDINALITIES[row["seed"] % 5]
    min_z = row.get("min_target_z_m")
    min_max_extent = row.get("min_target_max_extent_m")
    if min_max_extent is None:
        min_max_extent = row.get("max_target_extent_m", row.get("span_m"))
    if (n_targets in (2, 3)
            and min_z is not None and float(min_z) >= T5_TIER_A_MIN_HEIGHT_Z_M
            and min_max_extent is not None and float(min_max_extent) >= T5_TIER_A_MIN_MAX_EXTENT_M):
        return T5_TIER_A
    return T5_TIER_B


def partition_shard(items: Sequence[T], shard_index: int, num_shards: int) -> Sequence[T]:
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard index or count")
    return items[shard_index::num_shards]


def _base(asset: AssetEntry) -> str:
    return asset.metadata.get("source_base_model_id") or asset.base_model_id or asset.asset_id


def _original(asset: AssetEntry) -> bool:
    return (_base(asset) == asset.asset_id and not asset.is_rescaled and not asset.parent_id
            and asset.metadata.get("source_parent_id") in (None, "", asset.asset_id))


def select_broad_train_assets(registry: AssetRegistry, *, fold: int, validation: bool, seed: int,
                              count: int = 8, include_derived: bool = True,
                              aspect: str | None = None) -> list[AssetEntry]:
    if fold not in range(5) or type(validation) is not bool or count < 0:
        raise ValueError("invalid fold, partition or count")
    if aspect not in (None, "compact", "flat", "elongated"):
        raise ValueError("invalid aspect")
    pool = [a for a in registry.list_assets("train")
            if a.split_name == "train" and (compute_cap_train_fold(a.group_id) == fold) == validation
            and (include_derived or _original(a))
            and (aspect is None or aspect_bucket(a.bbox_extents_m) == aspect)]
    pool.sort(key=lambda a: a.asset_id)
    return random.Random(seed).sample(pool, min(count, len(pool)))


def guard(args) -> None:
    recipe = getattr(args, "t5_recipe", None)
    if recipe is not None:
        t5_residues(args.task, recipe)
        for seed in args.remote_seeds or ():
            check_t5_case(args.task, seed, recipe)
    if getattr(args, "clutter_tier", None) is not None and args.task != "T3":
        raise ValueError("--clutter-tier requires --task T3")
    if args.split not in ("train", "sealed-test"):
        raise BoundaryViolationError("unknown evaluation split")
    if args.split == "sealed-test":
        if not args.allow_sealed_test or not args.policy_dir:
            raise BoundaryViolationError("sealed-test requires --allow-sealed-test and --policy-dir")
        if args.scope == "stratified":
            raise BoundaryViolationError("stratification is train-only")
    if args.workers_per_shard < 1:
        raise ValueError("workers per shard must be positive")
    if args.save_sample_traces < 0 or (args.save_sample_traces and not (
            args.split == "sealed-test" and (args.remote_eval_cmd or wiring.routed(args)))):
        raise ValueError("--save-sample-traces requires sealed RPC evaluation")
    if args.remote_eval_cmd is not None and not args.remote_eval_cmd.strip():
        raise ValueError("empty remote command")
    if args.remote_eval_cmd and args.split == "train":
        if args.task not in cap.TASKS:
            raise BoundaryViolationError("remote CaP requires a supported train task")
        if args.scope != "base_models":
            raise ValueError("remote CaP uses a seed schedule, omit --scope")
        if args.remote_seeds and (min(args.remote_seeds) < 0 or len(set(args.remote_seeds)) != len(args.remote_seeds)
                                  or args.limit > len(args.remote_seeds)):
            raise ValueError("provide distinct nonnegative seeds covering the requested limit")
    elif args.remote_seeds:
        raise ValueError("--remote-seeds requires train RPC")
    if args.limit < 0 or args.seed < 0 or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        raise ValueError("invalid limit, seed or timeout")


def load_registry(args) -> AssetRegistry:
    guard(args)
    if args.split == "train":
        return load_pinned_train_catalog(SPEC)
    return load_sealed_registry()


def load_sealed_registry() -> AssetRegistry:
    spec = json.loads(SPEC.read_text())
    root = Path(os.environ["AG_XHAND_V1_ROOT"])
    sums = root / "SHA256SUMS"
    if (SPEC.is_symlink() or root.is_symlink() or sums.is_symlink() or not sums.is_file()
            or hashlib.sha256(sums.read_bytes()).hexdigest() != spec["sha256sums_digest"]):
        raise BoundaryViolationError("unverified split pin")
    registry = AssetRegistry.load_xhand_v1_catalog(root)
    assets = registry.list_assets("sealed-test")
    expected = spec["expected_counts"]
    if (len(assets), len({_base(a) for a in assets}), len({a.group_id for a in assets})) != (
            expected["test_instances"], expected["test_base_models"], expected["test_groups"]):
        raise BoundaryViolationError("sealed catalog count mismatch")
    return registry


def remote_case(args, seed: int) -> cap.Case:
    return cap.Case(args.task, args.hand, args.engine, seed, args.fold, True, shared_entry=True,
                    clutter_tier=getattr(args, "clutter_tier", None), **t5_options(args))


def remote_schedule(args) -> list[AssetEntry]:
    seeds = args.remote_seeds or [_indexed_seed(args, i) for i in range(args.limit or 1)]
    targets = []
    for seed in seeds[:args.limit or None]:
        case = remote_case(args, seed)
        if wiring.default_validation(case):
            bound = wiring.bind_validation(case)
            asset = wiring.focal_asset(bound)
            scene = cap.TrainCompiler(replace(bound, engine="cpu", hand="xhand")).compile_episode(
                TaskId(case.task), case.partition, seed, cap.TRACK, ExecutionMode.FROZEN_POLICY)
        else:
            compiler = cap.compiler_for(case)
            scene = compiler.compile_episode(
                TaskId(case.task), case.partition, seed, cap.TRACK, ExecutionMode.FROZEN_POLICY,
                **clutter_tier_options(case))
            asset = compiler.asset_registry.get_asset(scene.objects[scene.target_indices[0]]["asset_id"])
        target = scene.objects[scene.target_indices[0]]
        targets.append(replace(asset, bbox_extents_m=target["bbox_extents_m"],
                               mass_kg=target["hidden_props"]["mass_kg"],
                               metadata=dict(asset.metadata, rpc_seed=seed, **scene_geometry_summary(scene))))
    return targets


def remote_eval(args, files, asset):
    case = remote_case(args, asset.metadata["rpc_seed"])
    config = argparse.Namespace(remote_eval_cmd=args.remote_eval_cmd, max_wall_s=args.timeout_s)
    with tempfile.TemporaryDirectory() as temp:
        try:
            return cap.evaluate(case, files, args=config, sim=None, key=b"", output=Path(temp) / "metrics")
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("remote evaluation timed out") from exc
        except FileNotFoundError as exc:
            raise RuntimeError("remote command unavailable") from exc


def _trace_slots(args, success: bool) -> int:
    return (args.save_sample_traces + int(success)) // 2


def _trace_paths(folder: Path, success: bool) -> list[Path]:
    return sorted(folder.glob("pass_*.json" if success else "fail_*.json"))


def sealed_remote_eval(args, files: dict, submission_id: str, asset: AssetEntry, key: str) -> dict:
    folder = args.out_dir / "traces"
    include_trace = args.save_sample_traces > 0 and any(
        len(_trace_paths(folder, ok)) < _trace_slots(args, ok) for ok in (True, False))
    request = dict(
        op="sealed_split_eval",
        mode=ExecutionMode.FROZEN_POLICY.value,
        case=dict(
            task=args.task,
            hand=args.hand,
            engine=args.engine,
            split="sealed-test",
            asset_id=asset.asset_id,
            seed=_episode_seed(args, asset),
            **clutter_tier_options(args), **t5_options(args),
        ),
        files=files,
        submission_id=submission_id,
        include_trace=include_trace,
    )
    if wiring.routed(args):
        result = wiring.route_case(args, asset, files, _episode_seed(args, asset), include_trace=include_trace)
    else:
        command = args.remote_eval_cmd.replace("{shard_index}", str(args.shard_index))
        try:
            proc = subprocess.run(shlex.split(command), input=_json(request), text=True, capture_output=True,
                                  check=True, timeout=args.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("remote evaluation timed out") from exc
        except FileNotFoundError as exc:
            raise RuntimeError("remote command unavailable") from exc
        result = json.loads(proc.stdout)
    if result.get("split") != "sealed-test":
        raise BoundaryViolationError("unexpected evaluation split")
    if result.get("status") == "invalid_asset":
        failures = result.get("failures")
        if not isinstance(failures, list) or not failures or not all(isinstance(f, str) for f in failures):
            failures = ["InvalidAsset"]
        return dict(status="invalid_asset", failures=failures,
                    error_reason=cap.invalid_asset_reason(result.get("error_reason"), sealed=True))
    row = cap.public_metrics(result)
    for field_name in ("extents", "mass_kg", *SCENE_GEOMETRY_FIELDS):
        if field_name in result:
            row[field_name] = result[field_name]
    bundle_id = result.get("bundle_id")
    if isinstance(bundle_id, str) and BUNDLE_ID_RE.fullmatch(bundle_id):
        row["bundle_id"] = bundle_id
    if include_trace and result.get("trace") is not None:
        success = row["success"]
        folder.mkdir(exist_ok=True, mode=0o700)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if len(_trace_paths(folder, success)) < _trace_slots(args, success):
                tag = "pass" if success else "fail"
                _publish(folder / f"{tag}_{key}.json", _json(result["trace"]))
    return row


def schedule(registry: AssetRegistry, args) -> list[AssetEntry]:
    guard(args)
    assets = registry.list_assets(args.split)
    if any(a.split_name != args.split for a in assets):
        raise BoundaryViolationError("wrong asset split")
    if args.scope == "stratified":
        ordered = stratify(assets, args.fold)
    else:
        ordered = sorted((a for a in assets if args.split != "train" or compute_cap_train_fold(a.group_id) == args.fold),
                         key=lambda a: a.asset_id)
        if args.scope == "base_models":
            representatives = {}
            for asset in ordered:
                if _original(asset) or _base(asset) not in representatives:
                    representatives[_base(asset)] = asset
            ordered = [representatives[k] for k in sorted(representatives)]
        ordered = stratified_order(ordered, split_name=args.split, fold=args.fold if args.split == "train" else None,
                                   task=args.task)
    if not ordered:
        raise ValueError("empty evaluation schedule")
    return ordered[:args.limit or None]


class InvalidAsset(Exception):
    pass


class _SingleAsset(FocalAssetPartition):
    def __init__(self, asset: AssetEntry, known: dict):
        if any(a.group_id != asset.group_id for a in known.values()):
            raise BoundaryViolationError("inconsistent lineage")
        super().__init__(asset, (), known)


@dataclass(frozen=True)
class FrozenCase:
    task: str
    hand: str
    partition: str
    seed: int
    engine: str
    validation: bool = True
    scale_profile: None = None
    clutter_tier: str | None = None
    t5_recipe: str | None = None

    def __post_init__(self):
        check_t5_case(self.task, self.seed, self.t5_recipe)

    @property
    def entry(self) -> str:
        if self.task == "T7" and self.seed % 3 == 1:
            return "t7_in_cabinet"
        return ENTRIES[self.task]


def _mesh(asset: AssetEntry) -> dict:
    try:
        root = asset.metadata.get("urdf_root") or os.getenv("AG_XHAND_V1_URDF_ROOT")
        if not root:
            manifest = json.loads((Path(os.environ["AG_XHAND_V1_ROOT"]) / "manifest.json").read_text())
            root = manifest.get("urdf_root") or next(v for k, v in sorted(manifest.items()) if k.startswith("urdf_root_") and v)
        path = Path(root) / asset.metadata["urdf_relpath"]
        mesh = cap._prepare_train_mesh_obj(dict(asset_id=asset.asset_id, mass_kg=asset.mass_kg),
                                           asset, path, cap.asset_allowed_root(Path(root)))
        if min(mesh["bbox_extents_m"]) <= 0 or not mesh["mesh_pieces"]:
            raise InvalidAsset()
        return mesh
    except Exception as exc:
        raise InvalidAsset("unusable collision geometry") from exc


class FrozenCompiler:
    def __init__(self, case: FrozenCase, asset: AssetEntry, known: dict, pool: Sequence[AssetEntry] = ()):
        self.pool = pool
        self.case, self.asset, self.known = case, asset, known
        self.last_scene = None

    def compile_episode(self, task_id, split_name, seed, track, mode):
        case, asset = self.case, self.asset
        if (task_id, split_name, seed, track, mode) != (
                TaskId(case.task), case.partition, case.seed, cap.TRACK, ExecutionMode.FROZEN_POLICY
        ) or asset.split_name != split_name:
            raise BoundaryViolationError("frozen case mismatch")
        return self._compile(task_id, split_name, seed, track, mode)

    def compile_development(self, task_id, split_name, seed, track, mode, *, catalog_only=False):
        if (not wiring.development_focal(self.case) or self.asset.split_name != "train"
                or (task_id, split_name, seed, track) != (TaskId(self.case.task), "train", self.case.seed, cap.TRACK)
                or mode not in (cap.CODING, ExecutionMode.FROZEN_POLICY)
                or wiring.eval_funnel._tier(self.asset.group_id) != "T0"):
            raise BoundaryViolationError("invalid development scene")
        return self._compile(task_id, split_name, seed, track, mode, catalog_only=catalog_only)

    def _compile(self, task_id, split_name, seed, track, mode, *, catalog_only=False):
        case, asset = self.case, self.asset

        def geometry_for(entry):
            if catalog_only:
                return dict(bbox_extents_m=entry.bbox_extents_m, vertices_local_m=entry.vertices_local_m)
            return _mesh(entry)

        mesh = geometry_for(asset)
        selected = replace(asset, bbox_extents_m=mesh["bbox_extents_m"], vertices_local_m=mesh["vertices_local_m"])
        meshes = {asset.asset_id: mesh}
        companions = []
        known = dict(self.known)
        if self.pool and case.task != "T6":
            by_id = {a.asset_id: a for a in self.pool}
            fold = compute_cap_train_fold(asset.group_id) if split_name == "train" else None
            for other in select_companion_assets(self.pool, asset, split_name=split_name, task=case.task,
                                                 episode_idx=seed, count=len(self.pool), fold=fold):
                try:
                    geometry = geometry_for(other)
                except InvalidAsset:
                    continue
                meshes[other.asset_id] = geometry
                companions.append(replace(other, bbox_extents_m=geometry["bbox_extents_m"],
                                          vertices_local_m=geometry["vertices_local_m"]))
                for key in (other.base_model_id, other.parent_id):
                    if key and key != other.asset_id and key in by_id:
                        known[key] = by_id[key]
                if len(companions) == 15:
                    break
        partition = FocalAssetPartition(selected, companions, known) if companions else _SingleAsset(selected, known)
        scene = compile_with_forced_target(
            TaskCompiler(partition), task_id, split_name, seed, track, mode, asset.asset_id,
            clutter_tier=getattr(case, "clutter_tier", None))
        if not any(scene.objects[i]["asset_id"] == asset.asset_id for i in scene.target_indices):
            raise BoundaryViolationError("scheduled asset missing from targets")
        if case.t5_recipe:
            scene = replace(scene, task_metadata=dict(scene.task_metadata, **t5_identity(case.t5_recipe)))
            check_t5_scene(scene, case.t5_recipe, seed, asset.asset_id)
        if catalog_only:
            return scene
        objects = []
        for obj in scene.objects:
            if obj["asset_id"] not in meshes or obj["split_name"] != split_name:
                raise BoundaryViolationError("unexpected scene asset")
            mesh = meshes[obj["asset_id"]]
            enriched = dict(obj | mesh, hidden_props={
                **obj["hidden_props"], **mesh["hidden_props"],
                **({"fixed": obj["hidden_props"]["fixed"]} if "fixed" in obj["hidden_props"] else {}),
            })
            if case.task == "T6":
                enriched = cap._build_train_carrier(
                    enriched,
                    seed % 2 == 0,
                    allow_sealed_eval=(split_name == "sealed-test"),
                )
            elif case.task not in ("T3", "T5", "T7"):
                enriched = cap._ground_object_spawn(enriched, center_xy=True)
            objects.append(enriched)
        if case.task == "T5" and len(objects) >= 3 and scene.target_indices:
            protected = scene.protected_indices[0] if scene.protected_indices else len(objects) - 1
            targets = [objects[i] for i in scene.target_indices]
            targets.sort(key=lambda obj: obj["asset_id"] != asset.asset_id)
            objects = cap._build_train_cluster(targets, objects[protected], scene.table_height_m,
                                               allow_sealed_eval=split_name == "sealed-test")
        scene = replace(scene, objects=tuple(objects))
        if case.engine != "cpu" or case.hand != "xhand":
            scene = _install(scene, case)
        if case.t5_recipe:
            check_t5_scene(scene, case.t5_recipe, seed, asset.asset_id)
        self.last_scene = scene
        return scene


def _install(scene, case):
    from environment import installation
    from tabletop_spec import SPEC as tabletop

    rig = installation(Path(os.environ["AG_ROBOTS_ROOT"]).resolve(), case.hand, case.task == "T6")
    meta = dict(scene.task_metadata, table_bounds=(.12, .94, .50, .02), engine=case.engine,
                right_hand=case.hand, require_urdf=True)
    if case.task != "T3":
        meta.update(settle_steps=int(tabletop.get("settle_steps", 240)), settle_updates_spawn_poses=True)
    if case.engine == "isaac":
        meta["isaac_version"] = cap.isaac_version()
    values = {f.name: getattr(scene, f.name) for f in fields(CompiledSceneSpec)}
    values.update(**cap._rig_fields(rig, meta, task=case.task), task_metadata=meta)
    return cap._WorkbenchTrainScene(**values, workbench_meshes=dict(rig.workbench_meshes),
                                   robot_paths=tuple(rig.paths), physics=dict(tabletop["physics"]))


def _serve(pipe, args, files, root, pool):
    os.setsid()
    if args.split == "sealed-test":
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
    os.environ["TMPDIR"] = tempfile.tempdir = str(root)
    with pipe, ExitStack() as stack:
        key = cap.signing_key(root)
        sim = cap.simulator(stack, args.engine)
        while (request := pipe.recv()) is not None:
            case, asset, known, item_key = request
            try:
                compiler = FrozenCompiler(case, asset, known, pool)
                result = cap.local_eval(case, files, sim, root / item_key, key, args.policy_python or sys.executable,
                                        require_namespace_strict=True, compiler=compiler)
                scene = compiler.last_scene
                target = scene.objects[scene.target_indices[0]]
                result.update(extents=target["bbox_extents_m"], mass_kg=target["hidden_props"]["mass_kg"],
                              **scene_geometry_summary(scene))
            except (InvalidAsset, InvalidContractError) as exc:
                result = dict(status="invalid_asset", failures=[type(exc).__name__],
                              error_reason=cap.invalid_asset_reason(exc, sealed=args.split == "sealed-test"))
            except TimeoutError:
                result = dict(status="timeout")
            except Exception as exc:
                result = dict(status="error", failures=[type(exc).__name__])
            pipe.send(result)


class EpisodeWorker:
    """Keep the simulator warm and replace its process group on a hard deadline."""

    def __init__(self, args, files: dict, registry: AssetRegistry | None, lane: int = 0):
        self.lane = lane
        self.args, self.files, self.registry = args, files, registry
        self.process = None
        if (args.remote_eval_cmd or wiring.routed(args)) and args.split == "sealed-test":
            self.submission_id = cap.digest(files)

    def close(self, graceful=True):
        if self.process is None:
            return
        process, self.process = self.process, None
        if graceful:
            with suppress(OSError):
                self.pipe.send(None)
            process.join(10)
        self.pipe.close()
        if process.is_alive() or process.exitcode:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.is_alive():
                process.kill()
        process.join()
        process.close()

    def __call__(self, asset: AssetEntry, item_key: str) -> dict:
        args = self.args
        if wiring.routed(args) and args.split == "train":
            return wiring.route_case(args, asset, self.files, _episode_seed(args, asset))
        if args.remote_eval_cmd or wiring.routed(args):
            if args.split == "sealed-test":
                return sealed_remote_eval(args, self.files, self.submission_id, asset, item_key)
            return remote_eval(args, self.files, asset)
        if self.process is None:
            root = args.out_dir.resolve() / "bundles" / f"{args.shard_index:04d}"
            if args.workers_per_shard > 1:
                root = root / str(self.lane)
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            ctx = multiprocessing.get_context("spawn")
            self.pipe, child = ctx.Pipe()
            with child:
                pool = self.registry.list_assets(args.split) if args.task != "T6" else ()
                if args.split == "train":
                    pool = tuple(a for a in pool if compute_cap_train_fold(a.group_id) == args.fold)
                self.process = ctx.Process(target=_serve, args=(child, args, self.files, root, pool))
                self.process.start()
        known = {k: self.registry.get_asset(k) for k in (asset.base_model_id, asset.parent_id) if k and k != asset.asset_id}
        case = FrozenCase(args.task, args.hand, args.split, _episode_seed(args, asset), args.engine,
                          clutter_tier=getattr(args, "clutter_tier", None), **t5_options(args))
        try:
            self.pipe.send((case, asset, known, item_key))
            if not self.pipe.poll(args.timeout_s):
                raise TimeoutError()
            result = self.pipe.recv()
        except (OSError, EOFError):
            self.close(False)
            raise
        if result.get("status") in ("error", "timeout"):
            self.close(False)
        return result


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False) + "\n"


def _publish(path: Path, content: str, *, pin=False) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            if pin:
                with suppress(FileExistsError):
                    os.link(temp, path)
                if path.read_text() != content:
                    raise ValueError("run plan changed, choose a fresh output directory")
            else:
                os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _append(stream, row: dict) -> None:
    line = _json(row).encode()
    if stream.write(line) != len(line):
        raise OSError("short journal append")
    os.fsync(stream.fileno())


def _read(path: Path, *, recover=False) -> list[dict]:
    rows = []
    with path.open("r+b" if recover else "rb") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError("incomplete shard record")
                stream.truncate(stream.tell() - len(line))
                break
            row = json.loads(line)
            if (row["status"] not in STATUSES or type(row["success"]) is not bool
                    or (row["status"] != "ok" and row["success"])
                    or not math.isfinite(row["wall_s"]) or row["wall_s"] < 0):
                raise ValueError("invalid episode record")
            rows.append(row)
    return rows


def _indexed_seed(args, idx: int) -> int:
    modulus = getattr(args, "t7_seed_modulus", None) if args.task.startswith("T7") else None
    return balanced_episode_seed(args.seed, args.task, idx, modulus=modulus, **t5_options(args))


def _episode_seed(args, asset: AssetEntry) -> int:
    if args.remote_eval_cmd and args.split == "train":
        return asset.metadata["rpc_seed"]
    return _indexed_seed(args, asset.metadata.get("schedule_index", 0))


def _record(args, asset, key, evaluate):
    start, clock = time.time(), time.monotonic()
    extents, mass = asset.bbox_extents_m, asset.mass_kg
    meta = asset.metadata or {}
    geom = {name: meta[name] for name in SCENE_GEOMETRY_FIELDS if name in meta}
    bundle_id = None
    reason = None
    try:
        result = evaluate(asset, key)
        status = result.get("status", "ok")
        reason = result.get("error_reason")
        if result.get("termination") == "timeout":
            status = "timeout"
        elif status == "ok" and (result.get("termination") in ("policy_error", "memory_exceeded")
                                 or "policy_error" in result.get("failures", ())):
            status = "policy_failure"
        if status not in STATUSES or (status == "ok" and type(result.get("success")) is not bool):
            raise ValueError("invalid worker outcome")
        success = status == "ok" and result["success"]
        steps = int(result.get("steps", 0))
        failures = list(result.get("failures", []))
        if status == "ok" or args.split == "train":
            extents = result.get("extents", extents)
            mass = result.get("mass_kg", mass)
            if args.split == "train" and "extents" in result:
                geom["extents"] = list(map(float, extents))
            for name in SCENE_GEOMETRY_FIELDS:
                if name in result:
                    geom[name] = result[name]
        if status == "ok":
            candidate_bid = result.get("bundle_id")
            if isinstance(candidate_bid, str) and BUNDLE_ID_RE.fullmatch(candidate_bid):
                bundle_id = candidate_bid
    except Exception as exc:
        status = "timeout" if isinstance(exc, TimeoutError) else (
            "invalid_asset" if isinstance(exc, (InvalidAsset, InvalidContractError, FileNotFoundError)) else "error")
        success, steps, failures = False, 0, [type(exc).__name__]
        reason = exc
    asset_id = asset.asset_id
    if args.redact or args.split == "sealed-test":
        asset_id = hashlib.sha256(asset_id.encode()).hexdigest()
    if not success and not failures:
        failures = [status if status != "ok" else "failed"]
    ep_seed = _episode_seed(args, asset)
    recipe = getattr(args, "t5_recipe", None)
    if status in ("ok", "policy_failure"):
        check_t5_receipt(result, recipe)
    if recipe:
        geom = ({k: result[k] for k in SCENE_GEOMETRY_FIELDS if k in result}
                if status in ("ok", "policy_failure") else {})
        geom["scheduled_n_targets"] = T5_RECIPES[recipe]
    if "n_targets" not in geom and not recipe:
        geom["n_targets"] = T5_CARDINALITIES[ep_seed % 5] if args.task == "T5" else 1
    if extents and len(extents) == 3 and (not recipe or "n_targets" in geom):
        ext_f = tuple(float(v) for v in extents)
        geom.setdefault("min_target_z_m", ext_f[2])
        geom.setdefault("min_target_extent_m", min(ext_f))
        geom.setdefault("max_target_extent_m", max(ext_f))
        geom.setdefault("min_target_max_extent_m", max(ext_f))
    row = dict(item_key=key, seed=ep_seed, task=args.task, hand=args.hand, asset_id=asset_id,
               aspect_bucket=aspect_bucket(extents), span_m=max(extents), mass_kg=mass, **geom,
               success=success, failures=failures,
               steps=steps, started_at=start, wall_s=time.monotonic() - clock, status=status)
    row.update(t5_identity(recipe))
    if bundle_id is not None:
        row["bundle_id"] = bundle_id
    if status == "invalid_asset":
        row["error_reason"] = cap.invalid_asset_reason(reason, sealed=args.split == "sealed-test")
    return row


def _records(args, pending, workers):
    if len(workers) == 1:
        for key, asset in pending:
            yield _record(args, asset, key, workers[0])
        return
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        active = {}

        def submit(worker):
            item = next(pending, None)
            if item:
                key, asset = item
                active[pool.submit(_record, args, asset, key, worker)] = worker

        for worker in workers:
            submit(worker)
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in finished:
                yield job.result()
                submit(active.pop(job))


def run_shard(args, assets: list[AssetEntry], policy_sha256: str, evaluate, *others) -> int:
    guard(args)
    if any(a.split_name != args.split or (args.split == "train" and compute_cap_train_fold(a.group_id) != args.fold)
           for a in assets):
        raise BoundaryViolationError("asset outside requested partition")
    idx, count = args.shard_index, args.num_shards
    if wiring.routed(args) or not (args.remote_eval_cmd and args.split == "train"):
        assets = [replace(a, metadata=dict(a.metadata, schedule_index=i)) for i, a in enumerate(assets)]
    selected = partition_shard(assets, idx, count)
    scenario = dict(split=args.split, task=args.task, hand=args.hand, engine=args.engine, seed=args.seed,
                    fold=args.fold if args.split == "train" else None, track="G1", **clutter_tier_options(args))
    scenario.update(t5_identity(getattr(args, "t5_recipe", None)))
    scope = args.scope
    if args.remote_eval_cmd and args.split == "train":
        scope = "cap_validation_seeds"
        scenario.update(seed=None, scene_source="cap_train_compiler")
    keys = [cap.digest(dict(scenario, seed=_episode_seed(args, a),
                            asset=a.asset_id, sha256=a.sha256, group=a.group_id,
                            extents=a.bbox_extents_m, mass=a.mass_kg)) for a in assets]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("empty or duplicate schedule")
    plan = dict(scenario, scope=scope, policy_sha256=policy_sha256, timeout_s=args.timeout_s,
                redacted=args.redact or args.split == "sealed-test", expected_total=len(keys), total_shards=count,
                shard_digests=[cap.digest(sorted(keys[i::count])) for i in range(count)])
    if args.save_sample_traces:
        plan["save_sample_traces"] = args.save_sample_traces
    if wiring.routed(args):
        args.plan_digest = cap.digest(plan)
    folder = args.out_dir / "shards"
    args.out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.mkdir(exist_ok=True, mode=0o700)
    _publish(args.out_dir / "plan.json", _json(plan), pin=True)
    path = folder / f"shard_{idx:04d}.jsonl"
    bad = folder / f"invalid_assets_{idx:04d}.jsonl"
    assigned = dict(zip(keys[idx::count], selected, strict=True))
    with path.open("ab", buffering=0) as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = _read(path, recover=True)
        _check_t5_rows(scenario, rows)
        done = {row["item_key"] for row in rows}
        if len(done) != len(rows) or not done <= assigned.keys():
            raise ValueError("unexpected or duplicate previous episode")
        _publish(bad, "".join(_json(row) for row in rows if row["status"] == "invalid_asset"))
        with bad.open("ab", buffering=0) as invalid:
            pending = ((key, asset) for key, asset in assigned.items() if key not in done)
            for row in _records(args, pending, (evaluate, *others)):
                _append(journal, row)
                if row["status"] == "invalid_asset":
                    _append(invalid, row)
    return len(assigned) - len(done)


def _stats(rows: list[dict]) -> dict:
    counts = Counter(r["status"] for r in rows)
    n, valid = len(rows), counts["ok"]
    k = sum(r["success"] for r in rows)
    scheduled_ci = list(wilson_ci95(k, n)) if n else [0.0, 1.0]
    return dict(scheduled=n, valid_physical=valid, completed=valid, invalid_asset=counts["invalid_asset"],
                policy_failure=counts["policy_failure"], timeout=counts["timeout"], infra_error=counts["error"],
                successes=k, rate_scheduled=k / n if n else 0., rate_valid=k / valid if valid else None,
                wilson_ci95_scheduled=scheduled_ci, wilson_ci95_valid=list(wilson_ci95(k, valid)) if valid else None,
                success_rate=k / n if n else 0., wilson_ci95=scheduled_ci)


def _settled_height_ge_25mm(row: dict) -> bool:
    min_z = row.get("min_target_z_m")
    extents = row.get("extents")
    if min_z is None and isinstance(extents, (list, tuple)) and len(extents) >= 3:
        min_z = extents[2]
    return min_z is not None and float(min_z) >= 0.025


def _markdown(report: dict) -> str:
    lines = ["# Frozen policy evaluation", "",
             f"All {report['expected_total']} scheduled episodes count, including invalid assets, errors and timeouts.",
             "", "| Dimension | Bucket | Successes / total | Rate | Wilson 95% |", "|---|---|---:|---:|---:|"]
    dimensions = ["overall", "aspect_bucket", "size_bucket", "mass_bucket"]
    for field in ("t5_difficulty_tier", "settled_height_bucket", "t5_cardinality", "t3_clutter_tier"):
        if field in report:
            dimensions.append(field)
    for field in dimensions:
        groups = {"all": report[field]} if field == "overall" else report[field]
        for name, stats in groups.items():
            lo, hi = stats["wilson_ci95"]
            lines.append(f"| {field} | {name} | {stats['successes']}/{stats['scheduled']} | "
                         f"{stats['success_rate']:.2%} | {lo:.2%}–{hi:.2%} |")
    lines.extend(["", f"{report['total_shards']} shards, {report['episodes_per_hour']:.2f} episodes/hour, "
                  f"{report['mean_wall_s']:.3f} s mean wall time."])
    for field in ("status_counts", "failure_counts", "paired"):
        if field in report:
            lines.extend(["", "## " + field.replace("_", " ").title(), ""])
            lines.extend(f"- {key} ({value})" for key, value in report[field].items())
    return "\n".join(lines) + "\n"


def _check_t5_rows(plan: dict, rows: list[dict]) -> None:
    recipe = plan.get("t5_recipe")
    check_t5_identity(plan, recipe)
    for row in rows:
        check_t5_identity(row, recipe)
        if recipe:
            check_t5_case(plan["task"], row["seed"], recipe)
            if row["task"] != plan["task"] or row.get("scheduled_n_targets") != T5_RECIPES[recipe]:
                raise ValueError("T5 schedule mismatch")
            if row["status"] in ("ok", "policy_failure") or "n_targets" in row:
                check_t5_receipt(row, recipe)


def merge_shards(out_dir: Path, baseline_report: Path | None = None) -> dict:
    plan = json.loads((out_dir / "plan.json").read_text())
    folder = out_dir / "shards"
    paths = [folder / f"shard_{i:04d}.jsonl" for i in range(plan["total_shards"])]
    if set(paths) != set(folder.glob("shard_*.jsonl")):
        raise ValueError("missing or extra shards")
    rows = []
    for path, digest in zip(paths, plan["shard_digests"], strict=True):
        shard = _read(path)
        if cap.digest(sorted(row["item_key"] for row in shard)) != digest:
            raise ValueError("incomplete or mismatched shard")
        rows.extend(shard)
    _check_t5_rows(plan, rows)
    outcomes = {row["item_key"]: row["success"] for row in rows}
    if len(outcomes) != len(rows) or len(rows) != plan["expected_total"]:
        raise ValueError("incomplete or duplicate episodes")
    counts = Counter(row["status"] for row in rows)
    elapsed = max(r["started_at"] + r["wall_s"] for r in rows) - min(r["started_at"] for r in rows)
    failures = Counter(f for row in rows if not row["success"] for f in row["failures"])
    reasons = Counter(cap.invalid_asset_reason(row.get("error_reason"), sealed=plan["split"] == "sealed-test").casefold()
                      for row in rows if row["status"] == "invalid_asset")
    overall = _stats(rows)
    report = dict(plan, overall=overall, outcomes=outcomes, **overall,
                  invalid=counts["invalid_asset"], error=counts["error"] + counts["timeout"] + counts["policy_failure"],
                  status_counts={s: counts[s] for s in STATUSES if s != "policy_failure" or counts[s]},
                  failure_counts=dict(failures.most_common()), invalid_reasons=dict(reasons.most_common()),
                  elapsed_s=elapsed, episodes_per_hour=len(rows) * 3600 / elapsed if elapsed > 0 else 0,
                  mean_wall_s=sum(r["wall_s"] for r in rows) / len(rows))
    for field in ("aspect_bucket", "size_bucket", "mass_bucket"):
        groups = defaultdict(list)
        for row in rows:
            span, mass = row["span_m"], row["mass_kg"]
            label = row["aspect_bucket"]
            if field == "size_bucket":
                label = size_bucket(span)
            elif field == "mass_bucket":
                label = mass_bucket(mass)
            groups[label].append(row)
        report[field] = {k: _stats(v) for k, v in sorted(groups.items())}
    measured = [r for r in rows if r.get("n_targets")] if plan.get("t5_recipe") else rows
    report["settled_height_bucket"] = {
        "h_ge_25mm": _stats([r for r in measured if _settled_height_ge_25mm(r)]),
        "h_lt_25mm": _stats([r for r in measured if not _settled_height_ge_25mm(r)]),
    }
    if plan.get("t5_recipe"):
        report["verified_cardinality_count"] = len(measured)
        report["settled_height_bucket"]["unknown"] = _stats([r for r in rows if not r.get("n_targets")])
    if plan.get("task") == "T5":
        tiers = {T5_TIER_A: [], T5_TIER_B: []}
        cardinalities = {f"n={n}": [] for n in range(2, 7)}
        for row in rows:
            n = row.get("n_targets")
            if plan.get("t5_recipe") and not n:
                tiers.setdefault("unknown", []).append(row)
                n = row["scheduled_n_targets"]
            else:
                tiers[t5_difficulty_tier(row)].append(row)
            if not n and type(row.get("seed")) is int:
                n = T5_CARDINALITIES[row["seed"] % 5]
            if n in (2, 3, 4, 5, 6):
                cardinalities[f"n={n}"].append(row)
        report["t5_difficulty_tier"] = {k: _stats(v) for k, v in tiers.items()}
        for label in ("n=2", "n=3"):
            cardinalities[label + "_h_ge_25mm"] = [r for r in cardinalities[label] if _settled_height_ge_25mm(r)]
        report["t5_cardinality"] = {k: _stats(v) for k, v in cardinalities.items()}
    if plan.get("task") == "T3":
        clutter = defaultdict(list)
        for row in rows:
            tier = row.get("clutter_tier") or plan.get("clutter_tier")
            if not tier:
                tier = "dense" if type(row.get("seed")) is int and row["seed"] % 2 == 0 else "ultra"
            clutter[tier].append(row)
        buckets = {}
        for tier, group in sorted(clutter.items()):
            buckets[tier] = _stats(group)
            buckets[tier + "_h_ge_25mm"] = _stats([r for r in group if _settled_height_ge_25mm(r)])
        report["t3_clutter_tier"] = buckets
    if plan.get("save_sample_traces"):
        report["trace_paths"] = [str(p.relative_to(out_dir)) for ok in (True, False)
                                 for p in _trace_paths(out_dir / "traces", ok)]
    if baseline_report:
        baseline = json.loads(baseline_report.read_text())
        check_t5_identity(baseline, plan.get("t5_recipe"))
        before = baseline["outcomes"]
        if before.keys() != outcomes.keys() or any(type(v) is not bool for v in before.values()):
            raise ValueError("baseline must match every scheduled episode")
        report["baseline_policy_sha256"] = baseline["policy_sha256"]
        report["paired"] = compare_paired_runs([before[k] for k in outcomes], list(outcomes.values()))
    _publish(out_dir / "report.md", _markdown(report))
    _publish(out_dir / "report.json", _json(report))
    return report


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=("train", "sealed-test"), default="train")
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--policy-dir", type=Path)
    parser.add_argument("--policy-python")
    parser.add_argument("--router-socket", type=Path)
    parser.add_argument("--remote-eval-cmd", help="trusted JSON command, sealed RPC supports {shard_index} routing")
    parser.add_argument("--save-sample-traces", type=int, default=0,
                        help="sealed RPC trace budget across all shards, divided between passes and failures")
    parser.add_argument("--remote-seeds", type=int, nargs="+",
                        help="default to --limit balanced seeds derived from --seed, or one if unlimited")
    parser.add_argument("--workers-per-shard", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="report new episodes after automatic journal recovery")
    parser.add_argument("--fold", type=int, choices=range(5), default=3)
    parser.add_argument("--scope", choices=("base_models", "all_instances", "stratified"), default="base_models")
    parser.add_argument("--limit", type=int, default=0, help="global limit, zero uses all assets or supplied seeds")
    parser.add_argument("--task", choices=ENTRIES, default="T1")
    parser.add_argument("--t5-recipe", choices=T5_RECIPES)
    parser.add_argument("--clutter-tier", choices=("sparse", "dense", "ultra"), default=None)
    parser.add_argument("--hand", default="xhand")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine", choices=("cpu", "isaac"), default="cpu")
    parser.add_argument("--redact", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=360)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--baseline-report", type=Path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--t7-seed-modulus", type=int, choices=(3, 6), default=3,
                        help="use 6 to pin the exact T7 layout for a full-fold pass")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shard-index", type=int, default=0)
    mode.add_argument("--parallel-shards", action="store_true", help="run all --num-shards concurrently")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", type=Path)
    args = parser.parse_args(argv)
    guard(args)
    if args.merge_shards:
        if args.t5_recipe:
            check_t5_identity(json.loads((args.merge_shards / "plan.json").read_text()), args.t5_recipe)
        merge_shards(args.merge_shards, args.baseline_report)
        return
    if not args.out_dir or (args.engine == "isaac" and not (args.policy_python or args.remote_eval_cmd or args.router_socket)):
        parser.error("supply --out-dir and, for Isaac, --policy-python")
    run(args)


def run(args) -> None:
    guard(args)
    partition_shard([], args.shard_index, args.num_shards)
    args.hand = cap.canonical_id(args.hand)
    files = cap.snapshot(args.policy_dir or cap.ROOT / "library", library=args.policy_dir is None)
    if args.remote_eval_cmd and args.split == "train":
        registry = None
        assets = remote_schedule(args)
        entries = {remote_case(args, a.metadata["rpc_seed"]).entry for a in assets}
    else:
        registry = load_registry(args)
        assets = schedule(registry, args)
        entries = {FrozenCase(args.task, args.hand, args.split, _indexed_seed(args, i), args.engine).entry
                   for i in range(min(2, len(assets)))}
    if any(f"entries/{entry}.py" not in files for entry in entries):
        raise ValueError("missing frozen policy entry")
    policy = cap.digest(files)

    def execute(index):
        shard = argparse.Namespace(**vars(args))
        shard.shard_index = index
        with ExitStack() as stack:
            workers = [EpisodeWorker(shard, files, registry, lane) for lane in range(args.workers_per_shard)]
            for worker in workers:
                stack.callback(worker.close)
            count = run_shard(shard, assets, policy, *workers)
            if args.resume:
                print(json.dumps(dict(shard_index=index, new_episodes=count)), flush=True)

    if args.parallel_shards:
        with ThreadPoolExecutor(max_workers=args.num_shards) as pool:
            list(pool.map(execute, range(args.num_shards)))
    else:
        execute(args.shard_index)


if __name__ == "__main__":
    try:
        main()
    except BoundaryViolationError:
        sys.exit("Evaluation boundary rejected. Sealed runs require --allow-sealed-test and --policy-dir.")
    except Exception as exc:
        sys.exit(f"Evaluation stopped ({type(exc).__name__}). Check split, policy, runtime and plan.")

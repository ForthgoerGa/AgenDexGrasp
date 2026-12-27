"""Frozen v2 cloud worker for the independent evaluation owner."""

import argparse
import fcntl
from hashlib import sha256
import hmac
from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

import trimesh as tm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_sandbox_train as cap
from cap_scene_shared import scene_geometry_summary
from cross_embodiment.cloud_grasp import clouds
from dg_assets import compute_cap_train_fold, load_pinned_train_catalog, load_urdf_collision_geometry
from dg_contracts import BoundaryViolationError, ExecutionMode, ObservationTrack, TaskId
from dg_gateway import GatewaySession
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector
from dg_records import verify_bundle_manifest
from dg_runner import EpisodeRunner, SubprocessPolicySandbox
from dg_sim import IsaacPhysxBackend, execute_in_headless_app, launch_headless_app
from eval_sharded import FrozenCase, FrozenCompiler, SPEC, load_sealed_registry
from oracle_cloud import SurfaceProjector, visual_surface
from oracle_cloud_plan import Plan, Slot, PROTOCOL, PROFILES, SAMPLER, read_plan, require, unique_fields
from task_objects import cabinet_front_half_v3, catalog


CLOUD = ObservationTrack.ORACLE_CLOUD
MODE = ExecutionMode.FROZEN_POLICY
RULES = runpy.run_path(str(catalog.BASE / "rules.py"))
BOX = runpy.run_path(str(catalog.BOX / "gate.py"))
SIDE = runpy.run_path(str(catalog.SIDE / "gate.py"))


def verify_code() -> None:
    catalog.require(cap.ROOT / "protocols/public/oracle_cloud_v2.toml", PROTOCOL)
    catalog.require(cap.ROOT / "experiments/cross_embodiment/cloud_grasp/clouds.py", SAMPLER)
    parent = json.loads((catalog.CAB / "manifest.json").read_bytes())
    catalog.require(catalog.BASE / "rules.py", parent["parent_rules_sha256"])
    chain = (
        (catalog.BOX, catalog.BOX / "gate.py", catalog.BASE),
        (catalog.SIDE, catalog.SIDE / "gate.py", catalog.BASE),
        (catalog.CLEAR, catalog.ROOT / "cabinet_clearance.py", catalog.BASE),
        (catalog.FRONT, catalog.ROOT / "cabinet_front_half.py", catalog.CLEAR),
        (catalog.FRONT_CLUTTER, catalog.ROOT / "cabinet_front_half_clutter.py", catalog.FRONT),
        (catalog.FRONT_V3, catalog.ROOT / "cabinet_front_half_v3.py", catalog.FRONT_CLUTTER),
    )
    for root, code, ancestor in chain:
        spec = json.loads((root / "manifest.json").read_bytes())
        catalog.require(code, spec["gate_sha256"])
        catalog.require(ancestor / "manifest.json", spec["parent_sha256"])


def in_partition(asset, split: str) -> bool:
    return asset.split_name == split and (split == "sealed-test" or
                                          (split == "train" and compute_cap_train_fold(asset.group_id) == 3))


def owned_catalog(plan: Plan, *, allow_sealed_test: bool):
    if plan.split == "sealed-test":
        require(allow_sealed_test is True, "operator authorization required")
        registry = load_sealed_registry()
    else:
        require(plan.split == "train", "invalid partition")
        registry = load_pinned_train_catalog(SPEC)
    pool = tuple(a for a in registry.list_assets(plan.split) if in_partition(a, plan.split))
    ids = {a.asset_id for a in pool}
    require(all(s.asset_id in ids for s in plan.slots), "unexpected focal partition")
    return registry, pool


def eligible(task: str, variant: str, scene, initial, *, raw_pieces=None) -> bool:
    meta = scene.task_metadata
    if task == "T5":
        require(variant == "pair" and len(scene.protected_indices) == 1, "invalid pair")
        return RULES["t5"](scene_geometry_summary(scene))
    target, = (scene.objects[i] for i in scene.target_indices)
    if task == "T3":
        require(meta["tier"] == variant, "dense layout mismatch")
        return RULES["t3"](target["bbox_extents_m"])
    if task == "T6":
        grips = target.get("grip_boxes")
        require(len(scene.objects) == 1 and isinstance(grips, (list, tuple))
                and variant in ("6A_handled", "6B_handle_free")
                and bool(grips) == (variant == "6A_handled")
                and meta.get("subtask") == ("6A_handled_carriers" if grips else "6B_handle_free_bodies"),
                "bimanual layout mismatch")
        if variant == "6A_handled":
            return True
        return SIDE["general"](target["mesh_pieces"] if raw_pieces is None else raw_pieces)
    if task == "T7_in_box":
        require(meta["variant"] == variant, "box layout mismatch")
        return BOX["general"](target["bbox_extents_m"])
    require(task == "T7_in_cabinet" and meta["cabinet_variant"] == variant, "cabinet layout mismatch")
    return cabinet_front_half_v3.general_scene(scene, initial)


class FrozenScene:
    def __init__(self, plan: Plan, slot: Slot, registry, pool, timing):
        plan.receipt(slot)
        self.plan, self.slot = plan, slot
        self.registry, self.pool, self.timing = registry, pool, timing
        self.task = TaskId(plan.task.split("_")[0])
        self.scene = None
        self.raw_pieces = None

    def _urdf(self, asset) -> tuple[Path, Path]:
        root_str = asset.metadata.get("urdf_root") or os.getenv("AG_XHAND_V1_URDF_ROOT")
        if not root_str:
            manifest = json.loads((Path(os.environ["AG_XHAND_V1_ROOT"]) / "manifest.json").read_text())
            root_str = manifest.get("urdf_root") or next(
                v for k, v in sorted(manifest.items()) if k.startswith("urdf_root_") and v
            )
        root = Path(root_str)
        return root / asset.metadata["urdf_relpath"], cap.asset_allowed_root(root)

    def compile_episode(self, task_id, split_name, seed, track, mode):
        require((task_id, split_name, seed, track, mode) ==
                (self.task, self.plan.split, self.slot.seed, CLOUD, MODE), "attempt changed")
        primary = self.registry.get_asset(self.slot.asset_id)
        known = {k: self.registry.get_asset(k) for k in (primary.base_model_id, primary.parent_id)
                 if k and k != primary.asset_id}
        require(all(in_partition(a, split_name) for a in [primary, *known.values()]), "unexpected lineage")
        case = FrozenCase(task_id.value, cap.canonical_id(self.plan.hand), split_name, seed, "isaac",
                          t5_recipe="t5-pair-v1" if task_id == TaskId.T5 else None)
        compiler = FrozenCompiler(case, primary, known, () if task_id == TaskId.T6 else self.pool)
        scene = compiler.compile_episode(task_id, split_name, seed, cap.TRACK, mode)
        require(scene.task_id == task_id and scene.split_name == split_name and scene.mode == MODE
                and scene.hz == 120 and scene.hold_s == 1.0
                and len(scene.embodiments) == (2 if task_id == TaskId.T6 else 1),
                "compiled scene mismatch")
        for obj in scene.objects:
            asset = self.registry.get_asset(obj["asset_id"])
            require(in_partition(asset, split_name) and obj["split_name"] == split_name
                    and obj["group_id"] == asset.group_id, "companion partition mismatch")
        if self.plan.task == "T7_in_cabinet":
            scene = cabinet_front_half_v3.prepare_scene(scene)
        if task_id == TaskId.T6:
            path, allowed = self._urdf(primary)
            geometry = load_urdf_collision_geometry(path, allowed_root=allowed)
            self.raw_pieces = tuple(piece.vertices_local_m for piece in geometry.pieces)
        else:
            self.raw_pieces = None
        limit = self.timing.gateway_limit
        budget = replace(scene.budget, max_steps=limit, max_actions=limit, max_wall_s=self.timing.wall_s)
        self.scene = replace(scene, track=CLOUD, budget=budget, max_steps=limit,
                             task_metadata=dict(scene.task_metadata, oracle_cloud_protocol="oracle_cloud_v2"))
        return self.scene

    def surface(self, obj):
        asset = self.registry.get_asset(obj["asset_id"])
        require(in_partition(asset, self.plan.split) and asset.group_id == obj["group_id"], "visual outside plan")
        path, allowed = self._urdf(asset)
        return visual_surface(path, allowed, obj)


class UnsettledScene(BoundaryViolationError):
    """The settled scene failed its eligibility gate before control at tick zero."""


class FrozenSurface(SurfaceProjector):
    def __init__(self, bound: FrozenScene, sim):
        super().__init__(bound.surface)
        self.bound, self.sim = bound, sim

    def bind_episode(self, scene, seed):
        self.scene = None
        bound = self.bound
        require(scene is not None and scene is bound.scene and seed == bound.slot.seed
                and scene.track == CLOUD and scene.mode == MODE and scene.split_name == bound.plan.split,
                "foreign scene")
        initial = self.sim.get_state()
        raw_pieces = getattr(bound, "raw_pieces", None)
        checked = (eligible(bound.plan.task, bound.slot.variant, scene, initial) if raw_pieces is None
                   else eligible(bound.plan.task, bound.slot.variant, scene, initial, raw_pieces=raw_pieces))
        require(initial.tick == 0, "unexpected initial tick")
        if not checked:
            raise UnsettledScene("pre-control screening mismatch")
        spec = TrackProjector.bind_episode(self, scene, seed)
        self.local = tuple(clouds.sample_object(self.surface(obj), i) for i, obj in enumerate(scene.objects))
        static = [scene.workbench_meshes["Worktop"]]
        static.extend(tm.creation.box(p["size_m"]).apply_translation(p["center_m"])
                      for p in scene.task_metadata.get("confined_fixtures", ()))
        self.static = clouds.environment_pc(static)
        self.scene = scene
        return spec


def outcome(result, timing, *, dev_local: bool = False) -> dict:
    if dev_local:
        report = result.isolation_report
        require(report is not None and report.tier != cap.IsolationTier.REFUSED and report.seccomp_enabled,
                "local seccomp unavailable")
    else:
        cap.verify_isolation_report(result.isolation_report, True)
    ticks = len(result.record.q) - 1
    failed = result.summary.terminated_early or not timing.completed(ticks)
    return dict(status="policy_error" if failed else "win" if result.verdict.success else "loss",
                ticks=ticks, judge=result.verdict.judge_version, attempt_id=result.attempt_id)


def evaluate(plan: Plan, slot: Slot, registry, pool, files: dict, sim, output: Path,
             python: str, key: bytes, *, dev_local: bool = False) -> dict:
    from oracle_cloud_budget import cloud_budget
    from oracle_cloud_train import entry_for

    require(cap.digest(files) == plan.policy_sha256, "frozen policy mismatch")
    timing = cloud_budget(plan.task)
    bound = FrozenScene(plan, slot, registry, pool, timing)
    entry = entry_for(plan.task, plan.controller)
    if dev_local:
        require(plan.split == "train", "local development is train-only")
        iso = cap.IsolationConfig(min_tier=cap.IsolationTier.DEV_DEGRADED, allow_degraded_dev=True,
                                  enable_seccomp=True, block_udp=True, cpu_seconds=240)
    else:
        iso, _ = cap.policy_isolation_config(require_namespace_strict=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cap.materialize(root, files)
        worker = SubprocessPolicySandbox((*cap.PACKAGES, root), entry, timeout_s=timing.wall_s,
                                         python_executable=python, isolation=iso, is_eval=not dev_local)
        runner = EpisodeRunner(bound, sim, FrozenSurface(bound, sim), EpisodeJudge(), GatewaySession,
                               signing_key=key, submission_id=plan.policy_sha256)
        result = runner.run_episode(bound.task, plan.split, slot.seed, CLOUD, MODE, sandbox=worker,
                                    bundle_dir=output, raise_on_policy_error=False)
        return dict(outcome(result, timing, dev_local=dev_local), entry=entry)


def identity(plan: Plan, slot: Slot, *, dev_local: bool = False) -> dict:
    return dict(episode_id=plan.receipt(slot), slot=slot.slot, task=plan.task, hand=plan.hand,
                split=plan.split, variant=slot.variant, controller=plan.controller,
                schedule_sha256=plan.schedule_sha256, screening_sha256=plan.screening_sha256,
                policy_sha256=plan.policy_sha256, protocol_sha256=PROTOCOL, sampler_sha256=SAMPLER,
                profile=PROFILES[plan.task], source="train_local_dev" if dev_local else "formal_independent")


def seal(row: dict, key: bytes) -> str:
    data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, data, "sha256").hex()


def check_bundle(path: Path, key: bytes, row: dict) -> str:
    require(not path.is_symlink() and verify_bundle_manifest(path, signing_key=key), "invalid episode evidence")
    data = (path / "manifest.json").read_bytes()
    manifest = json.loads(data, object_pairs_hook=unique_fields)
    require(row["attempt_id"] == manifest["attempt_id"] and manifest["audit_event_count"] > 0
            and {"scene.json", "trace.npz", "audit.json"} <= manifest["files"].keys(), "unbound attempt")
    return sha256(data).hexdigest()


def run_slot(directory: Path, plan: Plan, slot: Slot, execute, key: bytes,
             *, dev_local: bool = False) -> None:
    expected = identity(plan, slot, dev_local=dev_local)
    path = directory / expected["episode_id"]
    path.mkdir(mode=0o700, exist_ok=True)
    with (path / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = path / "receipt.json"
        if receipt.exists():
            row = json.loads(receipt.read_bytes(), object_pairs_hook=unique_fields)
            signature = row.pop("hmac_sha256")
            require(hmac.compare_digest(signature, seal(row, key)), "receipt authenticity failure")
            require(all(row.get(k) == v for k, v in expected.items())
                    and row["status"] in ("win", "loss", "policy_error")
                    and row["bundle_sha256"] == check_bundle(path / "bundle", key, row),
                    "conflicting or incomplete receipt")
            return
        with (path / "started.json").open("x") as marker:
            json.dump(expected, marker, sort_keys=True)
            marker.flush()
            os.fsync(marker.fileno())
        result = execute(path / "bundle")
        require(result["status"] in ("win", "loss", "policy_error")
                and not (expected.keys() & result.keys()) and (path / "bundle").is_dir(), "invalid verdict")
        record = expected | result
        record["bundle_sha256"] = check_bundle(path / "bundle", key, record)
        record["hmac_sha256"] = seal(record, key)
        temp = path / "pending.json"
        with temp.open("x") as handle:
            json.dump(record, handle, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "screening", "policy-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--policy-python", required=True)
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    plan = read_plan(args.plan, args.plan_sha256, args.screening, allow_sealed_test=args.allow_sealed_test)
    slots = plan.partition(args.shard, args.shards)
    files = cap.snapshot(args.policy_dir)
    require("entries/oracle_cloud.py" in files and cap.digest(files) == plan.policy_sha256, "snapshot mismatch")
    verify_code()
    if args.check_only:
        return
    owner = args.output / plan.schedule_sha256
    owner.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (owner / "key.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        key = cap.signing_key(owner)
    registry, pool = owned_catalog(plan, allow_sealed_test=args.allow_sealed_test)
    app = launch_headless_app()

    def run():
        sim = IsaacPhysxBackend(app=app)
        try:
            for slot in slots:
                def attempt(output, current=slot):
                    return evaluate(plan, current, registry, pool, files, sim, output, args.policy_python, key)

                run_slot(owner, plan, slot, attempt, key)
        finally:
            sim.close()

    execute_in_headless_app(app, run)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("Evaluation incomplete. Reconcile owner receipts before resuming.") from None

"""Compile and run isolated oracle cloud training attempts with the existing offline judge."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cap_sandbox_train as cap
from cap_runtime import eval_funnel, wiring
from cap_scene_shared import select_companion_assets
from eval_sharded import FrozenCompiler
from dg_assets import compute_cap_train_fold
from dg_contracts import BoundaryViolationError, ExecutionMode, InvalidContractError, ObservationTrack, TaskId
from dg_gateway import GatewaySession
from dg_judge import EpisodeJudge
from dg_runner import EpisodeRunner, SubprocessPolicySandbox
from dg_sim import IsaacPhysxBackend, execute_in_headless_app, launch_headless_app
from eval_suite import TASKS, episode_seeds
from oracle_cloud import SurfaceProjector, visual_surface
from oracle_cloud_budget import CloudBudget, PROTOCOL, cloud_budget
from oracle_cloud_confined import ordinal
from task_objects import cabinet_front_half_v3


def _resolve_budget(task: str, max_ticks_override: int | None = None) -> CloudBudget:
    timing = cloud_budget(task)
    if max_ticks_override is None:
        return timing
    if type(max_ticks_override) is not int or max_ticks_override < timing.min_ticks:
        raise ValueError("max_ticks_override must be an integer at least min_completed_tick")
    return replace(timing, max_ticks=min(max_ticks_override, timing.max_ticks))


def stage_training_asset(asset, directory: Path, mesh_roots: tuple[Path, ...]):
    """Copy referenced meshes into a private episode directory under an explicit operator allowlist."""
    if asset.split_name != "train" or not mesh_roots:
        raise BoundaryViolationError("expected a training asset and approved mesh roots")
    source = Path(asset.metadata["urdf_root"])
    allowed = (source, *mesh_roots)
    if any(root.is_symlink() or not root.is_dir() or root.resolve() == root.resolve().parent for root in allowed):
        raise BoundaryViolationError("invalid asset root")
    roots = tuple(root.resolve(strict=True) for root in allowed)

    def checked(path: Path, candidates: tuple[Path, ...]) -> Path:
        if ".." in path.parts or path.is_symlink():
            raise BoundaryViolationError("unsafe training path")
        absolute = path.absolute()
        if not any(absolute.is_relative_to(r) for r in candidates):
            raise BoundaryViolationError("unapproved training path")
        if absolute.resolve(strict=True) != absolute or not absolute.is_file():
            raise BoundaryViolationError("unapproved training file")
        return absolute

    path = checked(source / asset.metadata["urdf_relpath"], roots[:1])
    model = ET.parse(path)
    folder = Path(tempfile.mkdtemp(dir=directory))
    for i, node in enumerate(model.findall(".//geometry/mesh")):
        mesh = checked(path.parent / node.attrib["filename"], roots)
        if mesh.suffix.lower() not in {".stl", ".obj", ".ply", ".glb", ".dae"}:
            raise BoundaryViolationError("unsupported mesh file")
        dest = folder / f"{i}{mesh.suffix}"
        shutil.copyfile(mesh, dest)
        with mesh.open("rb") as before, dest.open("rb") as after:
            if hashlib.file_digest(before, "sha256").digest() != hashlib.file_digest(after, "sha256").digest():
                raise BoundaryViolationError("staged mesh checksum mismatch")
        node.set("filename", dest.name)
    model.write(folder / "shape.urdf")
    return replace(asset, metadata=dict(asset.metadata, urdf_root=str(folder), urdf_relpath="shape.urdf"))


def prepare_training_case(case: cap.Case, stage=None, *, confined_ordinal: bool = False):
    if case.split != "train" or case.fixture or case.validation or case.fold != 3 or case.focal_asset_id:
        raise BoundaryViolationError("expected an interactive development case")
    if type(confined_ordinal) is not bool or (confined_ordinal and case.task != "T7"):
        raise BoundaryViolationError("ordinal selection requires a confined development case")
    selection = replace(case, seed=ordinal(case.seed)) if confined_ordinal else case
    target, = wiring.targets(selection)
    registry = wiring.train_registry()
    primary = registry.get_asset(target["asset_id"])
    fold = compute_cap_train_fold(primary.group_id)
    if (primary.split_name != "train" or fold not in (0, 1, 2) or target["tier"] != "T0"
            or target["group_id"] != primary.group_id or (confined_ordinal and fold != selection.seed % 3)):
        raise BoundaryViolationError("unexpected development target or fold")
    pool = () if case.task == "T6" else tuple(
        asset for asset in registry.list_assets("train")
        if compute_cap_train_fold(asset.group_id) == fold and eval_funnel._tier(asset.group_id) == "T0")
    others = select_companion_assets(pool, primary, split_name="train", task=case.task,
                                     episode_idx=case.seed, count=15, fold=fold)
    assets = [primary, *others]
    known = {key: registry.get_asset(key) for asset in assets
             for key in (asset.base_model_id, asset.parent_id) if key and key != asset.asset_id}
    if stage is not None:
        staged = [stage(asset) for asset in assets]
        if any(replace(copy, metadata=original.metadata) != original
               for copy, original in zip(staged, assets, strict=True)):
            raise BoundaryViolationError("staging changed training asset identity")
        assets = staged
    compiler = FrozenCompiler(case, assets[0], known, assets[1:])
    scene = compiler.compile_development(TaskId(case.task), "train", case.seed, cap.TRACK,
                                         ExecutionMode.FROZEN_POLICY)
    by_id = {a.asset_id: a for a in assets}

    def surface(obj):
        asset = by_id[obj["asset_id"]]
        if asset.group_id != obj["group_id"]:
            raise BoundaryViolationError("wrong training group")
        root = Path(asset.metadata["urdf_root"])
        return visual_surface(root / asset.metadata["urdf_relpath"], root, obj)

    return cloud_scene(scene, case), SurfaceProjector(surface)


def compile_cloud_scene(task: str, hand: str, seed: int, *, max_ticks_override: int | None = None):
    if task not in TASKS or hand not in ("xhand", "shadow", "wuji"):
        raise ValueError("unknown cloud setting")
    if task.startswith("T7") and seed % 3 != (1 if task.endswith("cabinet") else 2):
        raise ValueError("wrong confined scene seed")
    case = cap.Case(task.split("_")[0], hand, "isaac", seed, 3, True, shared_entry=True,
                    t5_recipe="t5-pair-v1" if task == "T5" else None)
    scene = cap.TrainCompiler(case).compile_episode(TaskId(case.task), "train", seed, cap.TRACK,
                                                    ExecutionMode.FROZEN_POLICY)
    return cloud_scene(scene, case, max_ticks_override=max_ticks_override)


def cloud_scene(scene, case, *, max_ticks_override: int | None = None):
    if (case.split != "train" or case.fixture or case.fold != 3 or scene.task_id.value != case.task
            or scene.split_name != "train" or scene.hz != 120 or scene.hold_s != 1.
            or any(o["split_name"] != "train" or (compute_cap_train_fold(o["group_id"]) == 3) != case.validation
                   for o in scene.objects)):
        raise BoundaryViolationError("unexpected training cohort or timing")
    if case.task == "T5" and (len(scene.target_indices) != 2 or len(scene.protected_indices) != 1):
        raise BoundaryViolationError("expected a pair and a protected object")
    if scene.task_metadata.get("cabinet_variant") in ("cabinet_standard", "cabinet_clutter"):
        scene = cabinet_front_half_v3.prepare_scene(scene)
    timing = _resolve_budget(case.task, max_ticks_override)
    metadata = dict(scene.task_metadata, oracle_cloud_protocol="oracle_cloud_v2")
    return replace(scene, track=ObservationTrack.ORACLE_CLOUD, max_steps=timing.gateway_limit,
                   task_metadata=metadata, budget=replace(scene.budget, max_steps=timing.gateway_limit,
                                                          max_actions=timing.gateway_limit, max_wall_s=timing.wall_s))


class _BoundScene:
    def __init__(self, scene, seed: int):
        self.scene = scene
        self.seed = seed

    def compile_episode(self, task_id, split_name, seed, track, mode):
        if (task_id, split_name, seed, track, mode) != (
                self.scene.task_id, "train", self.seed, ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY):
            raise BoundaryViolationError("different cloud attempt")
        return self.scene


class _TrainingSurface(SurfaceProjector):
    def __init__(self, surface, sim, *, shuffle: bool = False):
        super().__init__(surface, shuffle=shuffle)
        self._sim = sim

    def bind_episode(self, scene, seed):
        meta = getattr(scene, "task_metadata", None) or {}
        if meta.get("cabinet_variant") in ("cabinet_standard", "cabinet_clutter"):
            initial = self._sim.get_state()
            if initial.tick != 0 or not cabinet_front_half_v3.general_scene(scene, initial):
                raise InvalidContractError("Scene outside Cabinet General profile")
        return super().bind_episode(scene, seed)


def training_visual(obj: dict):
    asset = wiring.train_registry().get_asset(obj["asset_id"])
    if asset.split_name != "train" or asset.group_id != obj["group_id"]:
        raise BoundaryViolationError("visual outside bound training group")
    root = Path(asset.metadata["urdf_root"])
    return visual_surface(root / asset.metadata["urdf_relpath"], cap.asset_allowed_root(root), obj)


def entry_for(task: str, controller: str = "incumbent") -> str:
    if task not in TASKS or controller not in ("incumbent", "candidate"):
        raise ValueError("unsupported cloud task or controller")
    method = {"T7_in_box": "run_box", "T7_in_cabinet": "run_cabinet"}.get(task, "run_episode")
    if controller == "candidate":
        method = "run_candidate" if method == "run_episode" else method + "_candidate"
    return "entries.oracle_cloud:" + method


def controller_identity(task: str, controller: str) -> dict[str, str]:
    entry = entry_for(task, controller)
    policy = cap.digest(cap.snapshot(cap.ROOT / "library", library=True))
    protocol = hashlib.sha256((cap.ROOT / "protocols/public/oracle_cloud_v2.toml").read_bytes()).hexdigest()
    if protocol != PROTOCOL:
        raise BoundaryViolationError("cloud protocol changed during training")
    sampler = cap.ROOT / "experiments/cross_embodiment/cloud_grasp/clouds.py"
    sampler_sha = hashlib.sha256(sampler.read_bytes()).hexdigest()
    if sampler_sha != "4955049e22896f785252aece50a76b0ee802db8634ce6be4584aa0ab414cb55d":
        raise BoundaryViolationError("unexpected full-surface sampler")
    return dict(controller=controller, entry=entry, policy_sha256=policy, protocol_sha256=protocol,
                sampler_sha256=sampler_sha, controller_sha256=cap.digest(dict(entry=entry, policy=policy)))


def _override_entry_source(task: str, controller: str, cap_ticks: int, full_ticks: int) -> str:
    method = entry_for(task, controller).split(":", 1)[1]
    attr = "make_cloud_candidate" if controller == "candidate" else "make_cloud_attempt"
    return (
        "from dataclasses import replace\n"
        "import entries.oracle_cloud as oc\n\n"
        "class _CappedAttempt:\n"
        "    def __init__(self, inner):\n"
        "        self._inner = inner\n"
        "        self._capped = False\n"
        "    @property\n"
        "    def finished(self) -> bool:\n"
        "        return self._capped or self._inner.finished\n"
        "    def step(self, tick, *args):\n"
        "        ref = self._inner.step(tick, *args)\n"
        f"        self._capped = tick >= {cap_ticks}\n"
        "        return ref\n\n"
        "class _CappedClient:\n"
        "    def __init__(self, client):\n"
        "        self._client = client\n"
        "    def __getattr__(self, name):\n"
        "        return getattr(self._client, name)\n"
        "    def describe_task(self):\n"
        "        spec = self._client.describe_task()\n"
        f"        if spec.budget.max_steps != {cap_ticks + 1} or spec.budget.max_actions != {cap_ticks + 1}:\n"
        "            return spec\n"
        f"        budget = replace(spec.budget, max_steps={full_ticks + 1}, max_actions={full_ticks + 1})\n"
        "        return replace(spec, budget=budget)\n\n"
        "def run_episode(client):\n"
        f"    orig = getattr(oc, {attr!r})\n"
        f"    setattr(oc, {attr!r}, lambda *a, **kw: _CappedAttempt(orig(*a, **kw)))\n"
        "    try:\n"
        f"        return getattr(oc, {method!r})(_CappedClient(client))\n"
        "    finally:\n"
        f"        setattr(oc, {attr!r}, orig)\n"
    )

def run_one(sim, task: str, hand: str, seed: int, output: Path, python: str, shuffle: bool,
            *, controller: str = "incumbent", expected: dict[str, str] | None = None,
            max_ticks_override: int | None = None) -> dict:
    identity = controller_identity(task, controller)
    if expected is not None and identity != expected:
        raise BoundaryViolationError("controller or protocol differs from the scheduled run")
    timing = _resolve_budget(task, max_ticks_override)
    full_ticks = cloud_budget(task).max_ticks
    scene = (compile_cloud_scene(task, hand, seed) if max_ticks_override is None
             else compile_cloud_scene(task, hand, seed, max_ticks_override=max_ticks_override))
    iso, strict = cap.policy_isolation_config()
    with ExitStack() as stack:
        paths = cap.PUBLIC
        entry = identity["entry"]
        if timing.max_ticks not in (480, full_ticks):
            override_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            cap.materialize(override_dir, cap.snapshot(cap.ROOT / "library", library=True))
            (override_dir / "entries/_train_cloud_override.py").write_text(
                _override_entry_source(task, controller, timing.max_ticks, full_ticks)
            )
            paths = (*cap.PACKAGES, override_dir)
            entry = "entries._train_cloud_override:run_episode"
        worker = SubprocessPolicySandbox(paths, entry, timeout_s=timing.wall_s, python_executable=python,
                                         isolation=iso)
        runner = EpisodeRunner(_BoundScene(scene, seed), sim, _TrainingSurface(training_visual, sim, shuffle=shuffle),
                               EpisodeJudge(), GatewaySession)
        result = runner.run_episode(scene.task_id, "train", seed, scene.track, scene.mode,
                                    sandbox=worker, bundle_dir=output, raise_on_policy_error=False)
    cap.verify_isolation_report(result.isolation_report, strict)
    if controller_identity(task, controller) != identity:
        raise BoundaryViolationError("controller or protocol changed during execution")
    verdict = result.verdict
    complete = timing.completed(len(result.record.q) - 1) and not result.summary.terminated_early
    row = dict(task=task, hand=hand, seed=seed, split="train", fold=3, track=scene.track.value,
               shuffle=shuffle, ticks=len(result.record.q) - 1, completed=complete, max_ticks=timing.max_ticks,
               success=bool(complete and verdict.success), reason=verdict.reason,
               stop=result.summary.reason, failed_checks=verdict.failed_checks,
               target_count=len(scene.target_indices), judge=verdict.judge_version, **identity)
    if max_ticks_override is not None:
        row["max_ticks_override"] = max_ticks_override
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--hand", choices=["xhand", "shadow", "wuji"], required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--controller", choices=("incumbent", "candidate"), default="incumbent")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--max-ticks-override", type=int, default=None)
    parser.add_argument("--policy-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        timing = _resolve_budget(args.task, args.max_ticks_override)
    except ValueError as exc:
        parser.error(str(exc))
    recipe = "t5-pair-v1" if args.task == "T5" else None
    seeds = episode_seeds(args.task, "fast", args.count, args.start, t5_recipe=recipe)
    if args.start < 0 or len(set(seeds)) != len(seeds):
        parser.error("invalid schedule")
    identity = controller_identity(args.task, args.controller)
    args.output.mkdir(exist_ok=False, parents=True, mode=0o700)
    manifest = dict(task=args.task, hand=args.hand, track="ORACLE_CLOUD", split="train", fold=3,
                    seeds=seeds, recipe=recipe, shuffle=args.shuffle, max_ticks=timing.max_ticks,
                    **identity)
    if args.max_ticks_override is not None:
        manifest["max_ticks_override"] = args.max_ticks_override
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    app = launch_headless_app()

    def run():
        sim = IsaacPhysxBackend(app=app)
        try:
            extra = {} if args.max_ticks_override is None else {"max_ticks_override": args.max_ticks_override}
            for seed in seeds:
                row = run_one(sim, args.task, args.hand, seed, args.output / str(seed), args.policy_python,
                              args.shuffle, controller=args.controller, expected=identity, **extra)
                (args.output / f"{seed}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
                print(json.dumps(row), flush=True)
        finally:
            sim.close()

    execute_in_headless_app(app, run)


if __name__ == "__main__":
    main()

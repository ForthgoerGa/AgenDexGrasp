"""Run frozen CaP policies through the sandbox and store independently judged episode bundles."""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = [ROOT / area / name / "src" for area, name in (
    ("packages", "dg_contracts"), ("packages", "dg_primitives"), ("packages", "dg_sdk"),
    ("library", "entries"), ("library", "skills"))]
sys.path[:0] = [str(ROOT / "experiments/tabletop"), str(PUBLIC[0]), *(str(p) for p in sorted((ROOT / "trusted").glob("dg_*/src")))]

from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_gateway import GatewaySession
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector
from dg_runner import EpisodeRunner, SubprocessPolicySandbox
from dg_sim import IsolatedBatchBackend
from dg_tasks import TaskCompiler
from tabletop_spec import HANDS

ENTRIES = {"T3": "t3_clutter", "T5": "t5_multi", "T6": "t6_bimanual"}

def isaac_version() -> str:
    root = os.environ.get("ISAAC_SIM_ROOT")
    if root:
        try:
            return (Path(root) / "VERSION").read_text().strip() or "pip"
        except FileNotFoundError:
            pass
    return "pip"


class BatchCompiler:
    def __init__(self, args, hand, sample):
        self.args = args
        self.hand = hand
        if args.engine == "cpu":
            self.compiler = TaskCompiler(AssetRegistry.load_tier0_catalog())
        else:
            from scene import TabletopCompiler

            self.compiler = TabletopCompiler(hand, sample, clutter_mode=args.clutter_mode)

    def compile_episode(self, task_id, split_name, seed, track, mode):
        scene = self.compiler.compile_episode(task_id, split_name, seed, track, mode)
        if self.args.engine == "cpu":
            return scene
        metadata = dict(scene.task_metadata, engine="isaac", right_hand=self.hand,
                        pose_stride=self.args.pose_stride, isaac_version=isaac_version())
        return replace(scene, episode_id=f"{scene.episode_id}_{track.value}_{seed}", task_metadata=metadata)


def run_case(sim, args, task, seed, hand):
    track = ObservationTrack(args.track)
    case = f"{task}-{seed}-{hand}"
    sample = "tier0"
    if args.engine == "isaac":
        from scene import sample_for

        sample = sample_for(TaskId(task), seed)
    compiler = BatchCompiler(args, hand, sample)
    split = "train" if args.engine == "isaac" else "tier0"
    if args.engine == "isaac":
        from capture import make_projector

        projector = make_projector(track, camera_seed=seed)
    else:
        projector = TrackProjector()
    if args.observe_only:
        scene = compiler.compile_episode(TaskId(task), split, seed, track, ExecutionMode.FROZEN_POLICY)
        snapshot = sim.cold_reset(scene)
        projector.bind_episode(scene, seed)
        observation = projector.project(scene, snapshot, 0, scene.budget)
        row = dict(case=case, sample=sample, track=args.track, split=split, seed=seed,
                   clutter_mode=args.clutter_mode if task == "T3" else "locked",
                   clutter_seed=seed if (task == "T3" and args.clutter_mode == "random_drop") else None,
                   models=[e.embodiment_id for e in scene.embodiments],
                   reset_only=True, scene_sha256=scene.task_metadata.get("scene_sha256"),
                   environment_id=scene.task_metadata.get("environment_id"),
                   environment_sha256=scene.task_metadata.get("environment_sha256"),
                   isaac_version=scene.task_metadata.get("isaac_version"),
                   robots=len(observation.robot_joints), objects=len(observation.objects))
        if track == ObservationTrack.PC0:
            sensor, = observation.sensors
            row.update(camera=sensor.camera_id, camera_seed=seed, digest=sensor.digest,
                       target_points=len(sensor.target_xyz_f32le)//12,
                       environment_points=len(sensor.environment_xyz_f32le)//12)
        return row
    entry = "shadow_cap" if hand == "shadow" else ENTRIES[task]
    sandbox = SubprocessPolicySandbox(PUBLIC, f"entries.{entry}:run_episode", timeout_s=args.timeout_s,
                                      python_executable=args.policy_python)
    runner = EpisodeRunner(compiler, sim, projector, EpisodeJudge(), GatewaySession)
    result = runner.run_episode(TaskId(task), split, seed, track,
                                ExecutionMode.FROZEN_POLICY, sandbox=sandbox, bundle_dir=args.out/case)
    record = result.record
    return dict(case=case, sample=sample, entry=entry, engine=args.engine, task=task, hand=hand, seed=seed,
                clutter_mode=args.clutter_mode if task == "T3" else "locked",
                clutter_seed=seed if (task == "T3" and args.clutter_mode == "random_drop") else None,
                track=args.track, split=record.split_name, scene_sha256=record.task_metadata.get("scene_sha256"), models=record.embodiment_ids,
                environment_id=record.task_metadata.get("environment_id"),
                environment_sha256=record.task_metadata.get("environment_sha256"),
                joints_sha256=hashlib.sha256(record.q.tobytes()).hexdigest(),
                urdf_sha256s=record.urdf_sha256s, pose_stride=args.pose_stride,
                isaac_version=record.task_metadata.get("isaac_version"),
                steps=len(record.q)-1, hz=record.hz, success=result.verdict.success,
                failures=list(result.verdict.failed_checks), termination=result.summary.reason,
                metrics=result.verdict.metrics, sha256=hashlib.sha256(record.object_poses.tobytes()).hexdigest())


def run(args):
    if args.engine == "isaac":
        from catalog import training

        training()
    cases = list(product(args.seeds, args.tasks, args.hands))
    size = min(args.workers, len(cases))
    rows = []
    errors = 0
    with IsolatedBatchBackend(args.engine, size) as batch, ThreadPoolExecutor(size) as threads:
        for first in range(0, len(cases), size):
            pending = []
            for slot, (seed, task, hand) in enumerate(cases[first:first+size]):
                print("BEGIN", task, seed, hand, flush=True)
                pending.append(threads.submit(run_case, batch.slot(slot), args, task, seed, hand))
            for slot, job in enumerate(pending):
                try:
                    row = dict(job.result(), slot=slot, workers=size)
                    label = "OBSERVATION" if args.observe_only else "VERDICT"
                except Exception as exc:
                    seed, task, hand = cases[first + slot]
                    errors += 1
                    label = "ERROR"
                    row = dict(case=f"{task}-{seed}-{hand}", task=task, seed=seed, hand=hand,
                               slot=slot, workers=size, engine=args.engine, track=args.track,
                               error=type(exc).__name__, message=str(exc))
                print(label, json.dumps(row), flush=True)
                rows.append(row)
                progress = args.out / "results.tmp"
                progress.write_text(json.dumps(rows, indent=2))
                progress.replace(args.out / "results.json")
    if errors:
        raise SystemExit(f"{errors} of {len(cases)} cases failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", choices=("cpu", "isaac"), required=True)
    parser.add_argument("--tasks", choices=tuple(ENTRIES), nargs="+", default=list(ENTRIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--track", choices=("PC0", "G0", "G1"), default="G1")
    parser.add_argument("--hands", choices=HANDS, nargs="+", default=["xhand"])
    parser.add_argument("--clutter-mode", choices=("locked", "random_drop"), default="random_drop",
                        help="T3 clutter layout mode (random_drop or locked tabletop_v1 grid)")
    parser.add_argument("--timeout-s", type=float, default=30.0,
                        help="policy sandbox timeout in seconds (must be <= 30.0)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--observe-only", action="store_true", help="inspect a reset without scoring")
    parser.add_argument("--pose-stride", type=int, default=0)
    parser.add_argument("--policy-python", help="Python with NumPy and no simulator packages")
    args = parser.parse_args()
    if args.track == "PC0" and (not args.observe_only or args.engine != "isaac"):
        parser.error("PC0 requires --engine isaac --observe-only. Frozen CaP consumes G0/G1 geometry.")
    if args.engine == "isaac" and not args.observe_only and not args.policy_python:
        parser.error("Isaac runs require --policy-python for the separate policy environment")
    if not args.policy_python:
        args.policy_python = sys.executable
    if args.pose_stride < 0 or (args.engine == "cpu" and args.pose_stride):
        parser.error("recording requires Isaac and a non-negative stride")
    if not math.isfinite(args.timeout_s) or not 0 < args.timeout_s <= 30.0:
        parser.error("expected a finite timeout in (0, 30.0]")
    if args.workers < 1 or any(n < 0 for n in args.seeds):
        parser.error("expected positive worker count and non-negative seeds")
    if any(len(set(items)) != len(items) for items in (args.seeds, args.tasks, args.hands)):
        parser.error("duplicate cases are not allowed")
    if args.engine == "cpu" and args.hands != ["xhand"]:
        parser.error("cross-embodiment runs require physical robot models")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()

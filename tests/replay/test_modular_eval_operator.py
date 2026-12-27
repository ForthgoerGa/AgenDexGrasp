import hashlib
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import modular_eval_operator as op
from modular_eval import digest, schedule
from test_modular_eval import fixture


def sha(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def arguments(task: str) -> tuple:
    f, split, screen, roster = fixture(task)
    rows = schedule(f, split, screen, roster)
    pins = [dict(seed=r.seed, target_sha256=sha(str(r.index)), scene_sha256=None)
            for r in rows[:1000]]
    rigs = {r.rig: [sha(r.rig + side) for side in (("right", "left") if task == "T6" else ("right",))]
            for r in rows}
    manifest = dict(scenes=pins, task=task, partition="train", rigs=rigs)
    return replace(f, scene_manifest_sha256=digest(manifest)), split, screen, roster, manifest


def actual(job: op.Job) -> tuple:
    r = job.row
    task = r.task.split("_")[0]
    case = SimpleNamespace(seed=r.seed, task=task, engine="isaac", hand=r.rig, partition="train")
    sides = ("right", "left") if task == "T6" else ("right",)
    bodies = tuple(SimpleNamespace(side=s, embodiment_id=f"{r.rig}_{s}") for s in sides)
    meta = dict(engine="isaac", right_hand=r.rig)
    count = 1
    targets = (0,)
    if task == "T3":
        count = 16 if r.seed % 2 else 9
        meta.update(tier="ultra" if count == 16 else "dense")
    if task == "T5":
        count = (3, 4, 5, 3, 4)[r.seed % 5]
        targets = tuple(range(count - 1))
    if task == "T7":
        hard = r.seed // 3 % 2
        if r.seed % 3 == 1:
            meta.update(scene_type="shelf", variant="multi_scene_constraints",
                        cabinet_variant="cabinet_clutter" if hard else "cabinet_standard")
            count = 5 if hard else 1
        else:
            meta.update(scene_type="deep_box", variant="box_deep" if hard else "box_standard")
            count = 5
        meta.update(confined_fixtures=[dict(size_m=[.36, .015, .20 if hard else .16])])
    obj = dict(asset_id=str(r.index), split_name="train", spawn_pose=(.4, 0, .1, 1, 0, 0, 0))
    if task == "T6":
        obj.update(grip_boxes=[] if r.seed % 2 else [[.1, .1, .1]])
    scene = SimpleNamespace(
        task_id=op.TaskId(task), split_name="train", split_digest="fixture",
        seed_commitment=sha(f"dg-seed-v1:{task}:train:fixture:{r.seed}:forced_target:{r.index}"),
        mode=op.ExecutionMode.FROZEN_POLICY, track=op.ObservationTrack.G1, embodiments=bodies,
        robot_paths=tuple(Path(b.embodiment_id + ".urdf") for b in bodies),
        embodiment_urdf_sha256s=job.urdfs, task_metadata=meta, objects=[dict(obj) for _ in range(count)],
        target_indices=targets, protected_indices=(), forbidden_indices=(), hz=120, hold_s=1,
        max_steps=3600, budget={"max_wall_s": 240}, table_height_m=0., instruction="lift")
    return case, scene


def convert(job: op.Job, *, mutate=None, bundle=None, reason="done", error=None) -> op.Receipt:
    case, scene = actual(job)
    if mutate:
        mutate(scene)
    bundle = bundle or job.request_id
    reply = dict(request_id=job.request_id, ok=True,
                 result=dict(bundle_id=bundle, split="train", steps=3, failures=[],
                             termination=reason, success=reason == "done"))
    if error:
        reply = dict(request_id=job.request_id, ok=False, error=error)
        scene = bundle = None
    return op.receipt(job, job.versions, case, str(job.row.index), reply, scene=scene, episode_id=bundle)


class OperatorTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "ledger.sqlite"

    def start(self, args):
        worker = op.Operator(self.path, *args)
        self.addCleanup(worker.close)
        return worker

    def test_front_half_requires_manifest_profile_and_every_survey_pin(self):
        frozen, split, screen, roster, manifest = arguments("T7_in_cabinet")

        def start():
            pin = replace(frozen, scene_manifest_sha256=digest(manifest))
            return self.start((pin, split, screen, roster, manifest))

        front = "cabinet-front-half-v3"
        with patch.dict(os.environ, AG_CABINET_PROFILE=front):
            with self.assertRaisesRegex(ValueError, "missing Cabinet profile"):
                start()
        manifest["cabinet_profile"] = front
        for scene in manifest["scenes"][:-1]:
            scene["scene_sha256"] = sha("survey")
        with self.assertRaisesRegex(ValueError, "missing Cabinet survey pin"):
            start()
        manifest["scenes"][-1]["scene_sha256"] = sha("last")
        job = start().claim()
        _, scene = actual(job)
        scene.task_metadata["cabinet_profile"] = front
        asset = str(job.row.index)
        with self.assertRaisesRegex(ValueError, "missing Cabinet survey pin"):
            op._prove(replace(job, expected_scene=None), scene, asset)
        with self.assertRaisesRegex(ValueError, "frozen scene mismatch"):
            op._prove(job, scene, asset)
        proof = op.common_scene(scene)
        self.assertEqual(op._prove(replace(job, expected_scene=proof), scene, asset), proof)

    def test_preassembled_paths_require_the_installed_family_and_order(self):
        first = self.start(arguments("T6")).claim()
        for alias, family in (("xhand", "xhand"), ("shadow", "shadow"), ("xarm7__native__leap", "leap")):
            with self.subTest(alias=alias):
                job = replace(first, row=replace(first.row, rig=alias))
                def installed(scene):
                    for body in scene.embodiments:
                        body.embodiment_id = f"xarm7_{family}_{body.side}"
                    scene.robot_paths = tuple(Path(b.embodiment_id + ".urdf") for b in scene.embodiments)

                def swapped(scene):
                    installed(scene)
                    scene.robot_paths = scene.robot_paths[::-1]

                self.assertTrue(convert(job, mutate=installed).attempt.success)
                with self.assertRaisesRegex(ValueError, "installed robot mismatch"):
                    convert(job)
                with self.assertRaisesRegex(ValueError, "installed robot mismatch"):
                    convert(job, mutate=swapped)

    def test_all_five_families_use_compiled_buckets_and_mirrored_urdfs(self):
        for task in ("T3", "T5", "T6", "T7_in_box", "T7_in_cabinet"):
            worker = op.Operator(self.path.with_name(task), *arguments(task))
            self.addCleanup(worker.close)
            for _ in range(3):
                job = worker.claim()
                worker.record(job, convert(job))
            self.assertEqual(worker.report()["overall"]["wins"], 3)

    def test_rejects_stale_versions_misrouting_and_bad_compilation(self):
        args = arguments("T7_in_box")
        worker = self.start(args)
        job = worker.claim()
        other = worker.claim()
        with self.assertRaises(ValueError):
            worker.record(other, convert(job))
        case, scene = actual(job)
        for versions in (replace(job.versions, policy_sha256="0"*64),
                         replace(job.versions, protocol_sha256="0"*64),
                         replace(job.versions, simulator_sha256="0"*64)):
            with self.assertRaises(ValueError):
                op.receipt(job, versions, case, "0", dict(request_id=job.request_id, ok=False, error="TimeoutError"))
        for mutate in (lambda s: setattr(s, "seed_commitment", "wrong"),
                       lambda s: setattr(s.embodiments[0], "embodiment_id", "xarm7_xhand_right"),
                       lambda s: setattr(s, "robot_paths", (Path("other.urdf"),)),
                       lambda s: setattr(s, "embodiment_urdf_sha256s", ("0"*64,)),
                       lambda s: s.objects[0].update(asset_id="different"),
                       lambda s: s.task_metadata.update(variant="box_deep")):
            with self.assertRaises(ValueError):
                convert(job, mutate=mutate)
        args[-1]["scenes"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            self.start(args)

    def test_restart_does_not_redispatch_unsettled_jobs_or_retry_policy_timeout(self):
        args = arguments("T6")
        worker = self.start(args)
        job = worker.claim()
        worker.record(job, convert(job, error="TimeoutError"))
        retry = worker.claim()
        self.assertEqual((retry.row.key, retry.number), (job.row.key, 2))
        worker.close()
        resumed = self.start(args)
        self.assertEqual(resumed.inflight(), [retry])
        other = resumed.claim()
        self.assertNotEqual(other.row.key, retry.row.key)
        response = convert(retry, reason="timeout")
        resumed.record(retry, response)
        with self.assertRaises(ValueError):
            resumed.record(retry, response)
        with self.assertRaises(ValueError):
            resumed.record(other, convert(other, bundle=retry.request_id))
        self.assertEqual(resumed.inflight(), [other])
        report = resumed.report()
        self.assertEqual(report["overall"]["statuses"]["policy_failure"], 1)
        self.assertEqual(report["overall"]["attempts"], 2)
        self.assertEqual(report["overall"]["valid"], 1)
        self.assertEqual(len(report["pending"]), 1498)
        with self.assertRaises(ValueError):
            self.start((replace(args[0], simulator_sha256="0"*64), *args[1:]))

    def test_paired_initial_state_excludes_rig_but_detects_pose_drift(self):
        worker = self.start(arguments("T3"))
        first = worker.claim()
        worker.record(first, convert(first))
        for _ in range(999):
            worker.claim()
        pair = worker.claim()
        self.assertEqual(first.row.index, pair.row.index)
        self.assertNotEqual(first.row.rig, pair.row.rig)
        with self.assertRaisesRegex(ValueError, "drift"):
            worker.record(pair, convert(pair, mutate=lambda s: s.objects[0].update(
                spawn_pose=(.5, 0, .1, 1, 0, 0, 0))))
        worker.record(pair, convert(pair))
        self.assertEqual(worker.report()["overall"]["valid"], 2)

    def test_bound_manifest_and_single_worker_envelope(self):
        args = arguments("T7_in_cabinet")
        worker = self.start(args)
        job = worker.claim()
        case, scene = actual(job)
        reply = dict(request_id=job.request_id, ok=True,
                     result=dict(bundle_id="previous", split="train", steps=3, failures=[],
                                 termination="done", success=True))
        with self.assertRaisesRegex(ValueError, "activation"):
            op.receipt(job, job.versions, case, "0", reply, scene=scene, episode_id="current")
        with self.assertRaisesRegex(ValueError, "variant"):
            convert(job, mutate=lambda s: s.task_metadata.update(cabinet_variant="cabinet_clutter"))
        with self.assertRaisesRegex(ValueError, "frozen scene"):
            convert(replace(job, expected_scene="0" * 64))
        with self.assertRaisesRegex(ValueError, "unclassified"):
            convert(job, error="BoundaryViolationError")
        reply["result"] = dict(status="invalid_asset", split="train")
        worker.record(job, op.receipt(job, job.versions, case, "0", reply))
        self.assertEqual(worker.report()["overall"]["statuses"]["invalid_asset"], 1)

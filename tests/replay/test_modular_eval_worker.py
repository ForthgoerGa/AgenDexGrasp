import json
import sys
import tempfile
import unittest
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import eval_sharded as ev
import modular_eval_worker as worker
from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_records import CompiledSceneSpec, IsolationReport, IsolationTier
from dg_sim import DeterministicCpuSimBackend, IsaacPhysxBackend
from dg_tasks import TaskCompiler
from modular_eval_operator import Operator
from test_modular_eval_operator import arguments, sha


@dataclass(frozen=True)
class Mounted(CompiledSceneSpec):
    robot_paths: tuple[Path, ...] = ()


class WorkerTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(worker.bridge, "isaac_version", return_value="synthetic"))
        files = {"entries/t5_multi.py": "synthetic", "entries/__init__.py": "", "skills/__init__.py": ""}
        self.enterContext(patch.object(worker.bridge, "snapshot", return_value=files))
        self.cpu = DeterministicCpuSimBackend()
        self.sim = Mock(spec=IsaacPhysxBackend, wraps=self.cpu)
        self.host = worker.Worker(self.sim, root / "out", root, sys.executable, wall_s=240)
        versions = self.host.versions()
        freeze, split, screening, training, manifest = arguments("T5")
        split, screening, training, manifest = json.loads(json.dumps(
            [split, screening, training, manifest]).replace("arm0__", "panda__").replace(
                "__adapter0__", "__straight_0deg__").replace("__hand0", "__xhand"))
        freeze = replace(freeze, split_sha256=worker.digest(split), screening_sha256=worker.digest(screening),
                         training_sha256=worker.digest(training))
        manifest["partition"] = "sealed-test"
        freeze = replace(freeze, **asdict(versions), scene_manifest_sha256=worker.digest(manifest))
        self.operator = Operator(root / "journal", freeze, split, screening, training, manifest)
        self.addCleanup(self.operator.close)
        self.job = self.operator.claim()
        self.asset = SimpleNamespace(asset_id="0", split_name=self.job.partition, base_model_id=None, parent_id=None)
        self.host._sealed_registry = Mock()
        self.host._sealed_registry.get_asset.return_value = self.asset
        self.host._sealed_registry.list_assets.return_value = [self.asset]
        self.compiler = self.enterContext(patch.object(ev, "FrozenCompiler")).return_value
        scene = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            TaskId.T5, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
        rig = self.job.row.rig
        body = replace(scene.embodiments[0], embodiment_id=rig + "_right")
        self.scene = replace(Mounted(**vars(scene)), embodiments=(body,), split_name=self.job.partition,
                             seed_commitment=sha(f"dg-seed-v1:T5:sealed-test:{scene.split_digest}:0:forced_target:0"),
                             objects=tuple(dict(o, split_name=self.job.partition, asset_id=str(i))
                                           for i, o in enumerate(scene.objects)),
                             task_metadata=dict(scene.task_metadata, right_hand=rig, engine="isaac",
                                                isaac_version="synthetic"),
                             embodiment_urdf_sha256s=self.job.urdfs, robot_paths=(Path(rig + "_right.urdf"),))
        self.compiler.compile_episode.return_value = self.scene
        self.sandbox = self.enterContext(patch.object(worker.bridge, "SubprocessPolicySandbox")).return_value
        self.sandbox.last_isolation_report = IsolationReport(
            IsolationTier.NAMESPACE_STRICT, True, True, True, True, True, 1, True)
        self.sandbox.run.side_effect = TimeoutError("private-diagnostic")

    def test_real_activation_and_finish_charge_sandbox_timeout_once(self):
        rec = self.host.execute(self.job, "0")
        self.operator.record(self.job, rec)
        self.assertEqual(rec.attempt.status, "policy_failure")
        self.assertEqual(self.operator.report()["overall"]["valid"], 1)
        self.assertEqual(self.host.episodes_served, 1)
        self.assertEqual(self.sandbox.run.call_args.kwargs["max_wall_s"], 240.)
        self.assertIsNone(self.host._active)
        self.assertFalse(self.host._episode_lock.locked())
        payload = json.dumps(asdict(rec))
        for raw in ("private-diagnostic", "spawn_pose", "asset_id", "episode_id", "hidden_props",
                    self.job.row.rig, self.host.token, str(self.host.out_dir)):
            self.assertNotIn(raw, payload)
        with self.assertRaises(worker.WorkerError):
            self.host.execute(self.job, "0")
        self.assertEqual(self.sim.cold_reset.call_count, 1)

    def test_wrong_version_partition_target_and_bridge_requests_rejected(self):
        for field in ("policy_sha256", "simulator_sha256", "protocol_sha256"):
            versions = replace(self.job.versions, **{field: "0" * 64})
            with self.assertRaises(worker.WorkerError):
                self.host.execute(replace(self.job, versions=versions), "0")
        with self.assertRaises(worker.WorkerError):
            self.host.execute(replace(self.job, partition="train"), "0")
        with self.assertRaises(worker.WorkerError):
            self.host.execute(self.job, "wrong")
        self.assertFalse(self.host.handle(dict(op="start_episode", token=self.host.token), owner_id="other")["ok"])
        self.sim.cold_reset.assert_not_called()

    def test_compile_rejection_redacts_asset_and_does_not_run_policy(self):
        self.compiler.compile_episode.side_effect = ev.InvalidAsset("private-path")
        rec = self.host.execute(self.job, "0")
        self.assertEqual(rec.attempt.status, "invalid_asset")
        self.assertNotIn("private-path", repr(rec))
        self.sandbox.run.assert_not_called()

    def test_reset_error_does_not_become_invalid_asset(self):
        self.sim.cold_reset.side_effect = ev.InvalidContractError("private-path")
        with self.assertRaises(worker.WorkerError) as err:
            self.host.execute(self.job, "0")
        self.assertNotIn("private-path", str(err.exception))
        self.assertIsNone(err.exception.__context__)
        self.assertFalse(self.host._episode_lock.locked())

    def test_effective_budget_mismatch_stops_before_sandbox(self):
        self.compiler.compile_episode.return_value = replace(self.scene, max_steps=3)
        with self.assertRaises(worker.WorkerError):
            self.host.execute(self.job, "0")
        self.sandbox.run.assert_not_called()
        self.assertFalse(self.host._episode_lock.locked())

    def test_stale_bundle_rejected_after_host_finish(self):
        finish = self.host._finish_episode

        def wrong(req, owner_id):
            return dict(finish(req, owner_id), bundle_id="unrelated")

        with patch.object(self.host, "_finish_episode", side_effect=wrong):
            with self.assertRaises(worker.WorkerError):
                self.host.execute(self.job, "0")
        self.assertEqual(self.host.episodes_served, 1)
        self.assertFalse(self.host._episode_lock.locked())

    def test_completed_policy_observes_only_projected_state_and_returns_judged_result(self):
        def give_up(session, max_wall_s):
            self.assertEqual(max_wall_s, 240.)
            frame = session.read_observation()
            self.assertEqual(frame.track, ObservationTrack.G1)
            return session.give_up("infeasible")

        self.sandbox.run.side_effect = give_up
        rec = self.host.execute(self.job, "0")
        self.assertEqual(rec.attempt.status, "ok")
        self.assertFalse(rec.attempt.success)
        self.assertTrue(rec.bundle)
        self.assertTrue(rec.attempt.scene_sha256)

    def test_changed_runtime_after_activation_is_rejected(self):
        def change_version(session, max_wall_s):
            self.host.episode_timeout_s += 1
            raise TimeoutError()

        self.sandbox.run.side_effect = change_version
        with self.assertRaises(worker.WorkerError):
            self.host.execute(self.job, "0")
        self.assertEqual(self.host.episodes_served, 1)

    def test_no_isolation_report_cannot_produce_receipt(self):
        self.sandbox.last_isolation_report = None
        with self.assertRaises(worker.WorkerError):
            self.host.execute(self.job, "0")
        self.assertFalse(self.host._episode_lock.locked())

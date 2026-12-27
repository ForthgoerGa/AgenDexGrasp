import sys
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dg_contracts import ObservationTrack, TaskId

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import isaac_rpc_bridge as bridge
import oracle_cloud_report as report
import oracle_cloud_train as train
from oracle_cloud_budget import LEGACY_PROTOCOL, PROTOCOL, cloud_budget


class CloudTimingTests(unittest.TestCase):
    def test_task_horizons_keep_sensor_contract_and_reserve_final_observation(self):
        public = Path(__file__).resolve().parents[2] / "protocols/public"
        old = tomllib.loads((public / "oracle_cloud_v1.toml").read_text())
        rules = tomllib.loads((public / "oracle_cloud_v2.toml").read_text())
        self.assertNotEqual(PROTOCOL, LEGACY_PROTOCOL)
        self.assertEqual(bridge.cloud_identity()["cloud_protocol"], PROTOCOL)
        for key in ("source_commit", "observation", "static_calibration", "control_hz", "target_samples",
                    "static_samples_per_mesh", "contact_or_force_input", "live_object_pose_input", "extensions"):
            self.assertEqual(rules[key], old[key])
        for name, steps in (("T3", 3600), ("T5", 3600), ("T6", 1320), ("T7_in_box", 3600), ("T7_in_cabinet", 3600)):
            with self.subTest(task=name):
                timing = cloud_budget(name)
                self.assertEqual(timing.gateway_limit, steps + 1)
                self.assertTrue(timing.completed(480))
                self.assertTrue(timing.completed(steps))
                self.assertFalse(timing.completed(steps + 1))
                self.assertFalse(timing.completed(479))
                self.assertFalse(cloud_budget(name, LEGACY_PROTOCOL).completed(481))
        with self.assertRaises(ValueError):
            cloud_budget("T1")

    def test_training_scene_inherits_full_horizon_and_retains_judgment_parameters(self):
        from dg_assets import AssetRegistry
        from dg_contracts import ExecutionMode
        from dg_tasks import TaskCompiler

        compiler = TaskCompiler(AssetRegistry.load_tier0_catalog())
        for task, cap in ((TaskId.T5, 3600), (TaskId.T6, 1320)):
            scene = compiler.compile_episode(task, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
            case = SimpleNamespace(split="train", fixture=False, fold=3, task=task.value, validation=False)
            objects = tuple(dict(o, split_name="train", group_id="group") for o in scene.objects)
            scene = replace(scene, split_name="train", objects=objects)
            with patch.object(train, "compute_cap_train_fold", return_value=0):
                cloud = train.cloud_scene(scene, case)
            self.assertEqual(cloud.max_steps, cap + 1)
            self.assertEqual((cloud.budget.max_steps, cloud.budget.max_actions), (cap + 1, cap + 1))
            self.assertEqual(cloud.budget.max_wall_s, cloud_budget(task.value).wall_s)
            self.assertEqual(cloud.hold_s, 1.)
            self.assertEqual(cloud.hz, 120.)
            self.assertEqual(cloud.task_metadata, dict(scene.task_metadata, oracle_cloud_protocol="oracle_cloud_v2"))

    def test_terminal_results_bind_to_task_and_protocol_even_when_pairing_versions(self):
        revision = "1" * 40

        def row(tick, task="T6", protocol=PROTOCOL):
            return dict(task=task, seed=0, hand="shadow", variant="candidate", target_fold=0, revision=revision,
                        rev=revision, track="ORACLE_CLOUD", sampler_sha256=report.SAMPLER,
                        protocol_sha256=protocol, target_count=1, tick=tick, final_tick=tick, dt=tick / 120.,
                        initial_public="a" * 64, scene_sha256="b" * 64, calibration_sha256="c" * 64,
                        transform_error_m=0., stop=None, probe_judgment=dict(steps=tick, success=True, reason="success"))

        base = report.attempt(row(480, protocol=LEGACY_PROTOCOL), revision)
        current = report.attempt(row(1320), revision)
        self.assertTrue(report.attempt(row(3600, "T3"), revision).success)
        self.assertTrue(report.attempt(row(481), revision).success)
        for bad in (row(479), row(481, protocol=LEGACY_PROTOCOL), row(1321), row(3601, "T3"),
                    dict(row(480), max_ticks=3600), dict(row(481), final_tick=480)):
            with self.assertRaises(ValueError):
                report.attempt(bad, revision)
        key = ("T6", "shadow", 0)
        paired = report.paired_report({key: base}, {key: current})
        self.assertEqual(paired["baseline_protocol_sha256"], LEGACY_PROTOCOL)
        self.assertEqual(paired["protocol_sha256"], PROTOCOL)
        self.assertEqual(paired["settings"][0]["paired_n"], 1)
        with self.assertRaises(ValueError):
            report.batch_protocol({key: current, ("T6", "shadow", 1): base})

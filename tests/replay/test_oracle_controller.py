import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import oracle_cloud_train as train
from dg_contracts import BoundaryViolationError, ExecutionMode, ObservationTrack, TaskId


class CloudControllerSelection(unittest.TestCase):
    def test_same_library_distinguishes_incumbent_and_candidate_for_every_task(self):
        for task in train.TASKS:
            with self.subTest(task=task):
                old = train.controller_identity(task, "incumbent")
                new = train.controller_identity(task, "candidate")
                self.assertEqual(old["entry"], train.entry_for(task))
                self.assertEqual(old["policy_sha256"], new["policy_sha256"])
                self.assertNotEqual(old["controller_sha256"], new["controller_sha256"])
                name = {"T7_in_box": "run_box_candidate", "T7_in_cabinet": "run_cabinet_candidate"}
                self.assertEqual(new["entry"], "entries.oracle_cloud:" + name.get(task, "run_candidate"))
        for task, controller in (("T7", "candidate"), ("T5", "arbitrary"), ("T1", "candidate")):
            with self.assertRaises(ValueError):
                train.entry_for(task, controller)

    def test_wrong_pinned_entry_rejected_before_scene_or_simulator_access(self):
        expected = train.controller_identity("T7_in_box", "incumbent")
        with patch.object(train, "compile_cloud_scene") as compile_scene:
            with self.assertRaises(BoundaryViolationError):
                train.run_one(None, "T7_in_box", "shadow", 2, Path("."), sys.executable, False,
                              controller="candidate", expected=expected)
            compile_scene.assert_not_called()

    def test_isolated_worker_uses_manifest_entry_and_counts_early_stop_as_failure(self):
        task = "T7_in_cabinet"
        scene = SimpleNamespace(task_id=TaskId.T7, target_indices=[0], track=ObservationTrack.ORACLE_CLOUD,
                                mode=ExecutionMode.FROZEN_POLICY)
        result = SimpleNamespace(record=SimpleNamespace(q=[0] * 481), isolation_report=object(),
                                 summary=SimpleNamespace(terminated_early=True, reason="give_up"),
                                 verdict=SimpleNamespace(success=True, reason="success",
                                                         failed_checks=[], judge_version="fixture"))
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(train, "compile_cloud_scene", return_value=scene),
              patch.object(train.cap, "policy_isolation_config", return_value=(object(), True)),
              patch.object(train.cap, "verify_isolation_report") as verify,
              patch.object(train, "SubprocessPolicySandbox") as worker,
              patch.object(train, "EpisodeRunner") as runner):
            runner.return_value.run_episode.return_value = result
            expected = train.controller_identity(task, "candidate")
            row = train.run_one(None, task, "wuji", 1, Path(directory), sys.executable, True,
                                controller="candidate", expected=expected)
            self.assertEqual(worker.call_args.args[1], "entries.oracle_cloud:run_cabinet_candidate")
            self.assertIs(runner.return_value.run_episode.call_args.kwargs["sandbox"], worker.return_value)
            verify.assert_called_once_with(result.isolation_report, True)
            self.assertFalse(row["success"])
            self.assertEqual({key: row[key] for key in expected}, expected)
            changed = dict(expected, protocol_sha256="0" * 64)
            with patch.object(train, "controller_identity", side_effect=[expected, changed]):
                with self.assertRaises(BoundaryViolationError):
                    train.run_one(None, task, "wuji", 1, Path(directory), sys.executable, True,
                                  controller="candidate", expected=expected)

    def test_cli_writes_bound_pair_schedule_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "test"
            argv = ["oracle_cloud_train", "--task", "T5", "--hand", "xhand", "--controller", "candidate",
                    "--output", str(out), "--policy-python", sys.executable, "--count", "3"]
            with (patch.object(sys, "argv", argv), patch.object(train, "launch_headless_app"),
                  patch.object(train, "execute_in_headless_app", side_effect=lambda app, run: run()),
                  patch.object(train, "IsaacPhysxBackend"), patch.object(train, "run_one", return_value={}) as run):
                train.main()
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["seeds"], [0, 3, 5])
            self.assertEqual((manifest["track"], manifest["split"], manifest["fold"]), ("ORACLE_CLOUD", "train", 3))
            self.assertEqual([call.args[3] for call in run.call_args_list], manifest["seeds"])
            for call in run.call_args_list:
                self.assertEqual(call.kwargs["controller"], "candidate")
                self.assertEqual(call.kwargs["expected"], train.controller_identity("T5", "candidate"))
                self.assertEqual(call.kwargs["expected"]["entry"], manifest["entry"])

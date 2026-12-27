import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import oracle_cloud_confined as confined
import oracle_cloud_train as train
import isaac_rpc_bridge as bridge
from cap_interactive_env import InteractiveEnvManager
from cap_sandbox_train import Case
from dg_assets import AssetEntry
from dg_contracts import BoundaryViolationError
from dg_sim import DeterministicCpuSimBackend


class ConfinedDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.case = Case("T7", "xhand", "cpu", 542, 3, False)

    def test_ordinal_uses_the_same_target_for_both_fixtures_without_changing_the_scene_seed(self):
        primary = AssetEntry("synthetic", split_name="train", group_id="group")
        target = dict(asset_id="synthetic", group_id="group", tier="T0")
        for seed, enabled, expected in ((541, True, 180), (542, True, 180), (542, False, 542)):
            case = replace(self.case, seed=seed)
            with (self.subTest(seed=seed, enabled=enabled),
                  patch.object(train.wiring, "train_registry") as registry,
                  patch.object(train.wiring, "targets", return_value=(target,)) as targets,
                  patch.object(train, "compute_cap_train_fold", return_value=0),
                  patch.object(train, "select_companion_assets", return_value=[]) as companions,
                  patch.object(train, "FrozenCompiler") as compiler,
                  patch.object(train, "cloud_scene")):
                registry.return_value.get_asset.return_value = primary
                train.prepare_training_case(case, confined_ordinal=enabled)
                targets.assert_called_once_with(replace(case, seed=expected))
                self.assertEqual(companions.call_args.kwargs["episode_idx"], seed)
                self.assertEqual(compiler.call_args.args[0], case)
                self.assertEqual(compiler.return_value.compile_development.call_args.args[2], seed)

    def test_rejects_wrong_fold_and_non_development_targets_before_compilation(self):
        with (patch.object(train, "FrozenCompiler") as compiler,
              patch.object(train.wiring, "train_registry") as registry,
              patch.object(train.wiring, "targets") as targets):
            for case in (replace(self.case, task="T6"), replace(self.case, validation=True),
                         replace(self.case, fold=4), replace(self.case, fixture=True)):
                with self.assertRaises(BoundaryViolationError):
                    train.prepare_training_case(case, confined_ordinal=True)
            targets.assert_not_called()
            registry.return_value.get_asset.return_value = AssetEntry("synthetic", split_name="train", group_id="g")
            for fold, tier, group in ((1, "T0", "g"), (3, "T0", "g"), (4, "T1", "g"),
                                      (0, "T1", "g"), (0, "T0", "different")):
                targets.return_value = (dict(asset_id="synthetic", group_id=group, tier=tier),)
                with patch.object(train, "compute_cap_train_fold", return_value=fold):
                    with self.assertRaises(BoundaryViolationError):
                        train.prepare_training_case(self.case, confined_ordinal=True)
            compiler.assert_not_called()

    def test_route_rejects_different_schedules_before_accessing_assets(self):
        with self.assertRaises(ValueError):
            bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", self.root, "local", confined_ordinal=True)
        ordinary = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", self.root, "local", oracle_cloud=True)
        balanced = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", self.root, "local",
                                             oracle_cloud=True, confined_ordinal=True)
        identity = bridge.cloud_identity(confined_ordinal=True)
        self.assertEqual(identity["cloud_schedule"], confined.RECIPE)
        req = dict(op="start_episode", token="local", interactive=True, case=vars(self.case), track="ORACLE_CLOUD")
        with patch.object(train, "prepare_training_case", side_effect=ValueError("synthetic")) as prepare:
            for endpoint, info in ((balanced, bridge.cloud_identity()), (ordinary, identity)):
                self.assertFalse(endpoint.handle(dict(req, **info), owner_id="test")["ok"])
                self.assertFalse(endpoint._episode_lock.locked())
            other = dict(req, case=vars(replace(self.case, task="T3")))
            self.assertFalse(balanced.handle(dict(other, **identity), owner_id="test")["ok"])
            prepare.assert_not_called()
            balanced.handle(dict(req, **identity), owner_id="test")
            prepare.assert_called_once_with(self.case, None, confined_ordinal=True)
        with self.assertRaises(ValueError):
            InteractiveEnvManager(replace(self.case, task="T3"), [542], ["xhand"], self.root, confined_ordinal=True)

    def test_controller_checks_recipe_before_opening_an_episode(self):
        for enabled in (False, True):
            manager = InteractiveEnvManager(self.case, [542], ["xhand"], self.root, confined_ordinal=enabled)
            self.addCleanup(manager.close_all)
            connection = Mock()
            connection.call.return_value = dict(ok=True, **bridge.cloud_identity(confined_ordinal=not enabled))
            with patch("cap_interactive_env._LocalConnection", return_value=connection):
                with self.assertRaises(BoundaryViolationError):
                    manager._start("test", self.case, "ORACLE_CLOUD", 30., False)
            self.assertEqual(connection.call.call_count, 1)


class ConfinedReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = confined.schedule(180, 6)
        self.revision = "1" * 40
        self.rows = []
        for task, seed, hand, variant in self.plan:
            self.rows.append(dict(task=task, seed=seed, hand=hand, variant=variant, revision=self.revision,
                                  target_schedule=confined.RECIPE, target_ordinal=seed // 3,
                                  sampler_sha256=confined.SAMPLER, protocol_sha256=confined.PROTOCOL,
                                  rev=self.revision, track="ORACLE_CLOUD", target_fold=seed // 3 % 3,
                                  target_count=1, tick=480, final_tick=480, dt=4., stop=None,
                                  initial_public="a" * 64, calibration_sha256="b" * 64, scene_sha256="c" * 64,
                                  transform_error_m=1.e-7, probe_judgment=dict(steps=480, success=True, reason="success")))

    def read(self, rows, events="", plan=None):
        manifest = self.root / "schedule.json"
        metrics = self.root / "metrics.jsonl"
        log = self.root / "events.txt"
        manifest.write_text(json.dumps(self.plan if plan is None else plan))
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        log.write_text(events)
        return confined.read_confined(self.revision, manifest, [metrics], log)

    def rejection(self, index):
        task, seed, hand, variant = self.plan[index]
        return dict(task=task, seed=seed, hand=hand, variant=variant, revision=self.revision,
                    sampler_sha256=confined.SAMPLER, target_schedule=confined.RECIPE, target_ordinal=seed // 3,
                    error="RuntimeError", reason=str(dict(ok=False, error="cloud training scene unavailable",
                                                        error_type="InvalidContractError")))

    def test_each_hand_and_fixture_covers_three_folds_and_both_subtypes(self):
        for start, count in ((0, 6), (181, 30)):
            plan = confined.schedule(start, count)
            self.assertEqual(len(plan), 6 * count)
            for hand in confined.HANDS:
                for family in (1, 2):
                    seeds = [s for _, s, h, _ in plan if h == hand and s % 3 == family]
                    self.assertEqual([confined.ordinal(s) for s in seeds], list(range(start, start + count)))
                    self.assertEqual(len({(confined.ordinal(s) % 3, s % 6) for s in seeds}), 6)
        for invalid in ((-1, 6), (0, 0), (1, 5), (True, 6)):
            with self.assertRaises(ValueError):
                confined.schedule(*invalid)
        for seed in (-1, True, 3):
            with self.assertRaises(ValueError):
                confined.ordinal(seed)

    def test_unverified_exclusions_and_wrong_ordinals_cannot_score(self):
        reject = self.rejection(0)
        event = "OPC COMPILE T7 xhand 541 InvalidContractError forced target does not fit the cabinet\n"
        for line in ("", event * 2, event.replace("541", "542"), event.replace("cabinet", "wrong")):
            with self.assertRaises(ValueError):
                self.read([reject, *self.rows[1:]], line)
        for fields in (dict(tick=0), dict(stop=None), dict(target_fold=0), dict(activation_failure={})):
            with self.assertRaises(ValueError):
                self.read([dict(reject, **fields), *self.rows[1:]], event)
        for fields in (dict(target_fold=1), dict(target_ordinal=181), dict(target_schedule="legacy"),
                       dict(target_ordinal=True), dict(validation=True), dict(sampler_sha256="0" * 64)):
            with self.assertRaises(ValueError):
                self.read([dict(self.rows[0], **fields), *self.rows[1:]])
        for records in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.read(records)
        for plan in (self.plan[1:], self.plan + self.plan[:1], self.plan[:-1] + self.plan[:1]):
            with self.assertRaises(ValueError):
                self.read(self.rows, plan=plan)

    def test_paired_counts_keep_all_stops_and_separate_reset_and_compiler_rejections(self):
        base = self.read(self.rows)
        records = list(self.rows)
        records[0] = self.rejection(0)
        records[1] = dict(self.rejection(1), activation_failure=dict(
            reason="settle_shift", origin="cold_reset", exception="InvalidContractError"))
        records[2] = dict(self.rows[2], tick=0, final_tick=0, dt=0., stop=dict(error="ValueError"),
                          probe_judgment=dict(steps=0, success=False, reason="empty_hold"))
        records[3] = dict(self.rows[3], initial_public="f" * 64)
        log = ("OPC COMPILE T7 xhand 541 InvalidContractError forced target does not fit the cabinet\n"
               "OPC ACTIVATION T7 shadow 541 settle_shift InvalidContractError cold_reset\n")
        current = self.read(reversed(records), log)
        result = confined.compare(base, current)
        counts = result["current"]["totals"]
        self.assertEqual((counts["scheduled"], counts["valid"], counts["successes"]), (36, 34, 33))
        self.assertEqual(counts["exclusions"], {"ineligible_geometry": 1, "settle_shift": 1})
        self.assertEqual(counts["failures"], {"policy_stop": 1})
        self.assertEqual(result["eligible_in_both"], 34)
        self.assertEqual(sum(x["paired_n"] for x in result["settings"]), 33)
        self.assertEqual(sum(x["paired"]["regressed"] for x in result["settings"]), 1)
        self.assertEqual(len(result["only_previous"]), 2)
        self.assertEqual(len(result["only_current"]), 0)
        self.assertFalse(result["formal_evaluation"])
        with self.assertRaises(ValueError):
            self.read(records, log.replace("cold_reset", "unknown"))
        with self.assertRaises(ValueError):
            confined.compare(base, {})

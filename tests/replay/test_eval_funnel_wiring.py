import io
import json
import sqlite3
import stat
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import cap_sandbox_train as train
from cap_runtime import eval_funnel as funnel, wiring
from dg_assets import AssetEntry
from dg_judge import compare_paired_runs, wilson_ci95
from eval_sharded import InvalidAsset


def outcome(success):
    return dict(steps=2, termination="completed", success=success, failures=[] if success else ["no_lift"])


class RoutedTraining(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        self.case = train.Case("T5", "xhand", "isaac", 1, 3, True, funnel=True)
        self.args = SimpleNamespace(out=self.out, router_socket=self.out / "router.sock", max_wall_s=180.,
                                    policy_python=None, split="train", timeout_s=120., plan_digest="plan",
                                    hand="xhand", out_dir=self.out, task="T5", fold=3, remote_eval_cmd=None)

    def test_lease_queue_wait_tracks_timeout_with_floor_and_cap(self):
        client = Mock()
        for timeout_s, wait_ms in ((10., 30000), (121.5, 121500), (500., 360000)):
            client.lease_endpoint.return_value = nullcontext()
            with wiring.leased_bridge(client, "xhand", tenant="train", timeout_s=timeout_s):
                self.assertEqual(client.lease_endpoint.call_args.kwargs["wait_ms"], wait_ms)
                self.assertEqual(client.lease_endpoint.call_args.kwargs["lease_s"], min(timeout_s, 300.))

    def test_routed_confirmation_excludes_mixed_time_limits_and_rechecks_unstamped_baselines(self):
        self.args.engine = "isaac"
        runner = Mock()
        ev = wiring.Evaluation(self.args, self.case, ("xhand",), (), runner, wiring.Exposure(None))
        for wall in (None, 120., 240.):
            with self.subTest(wall=wall):
                runner.return_value = dict(outcome(True), episode_wall_limit_s=wall)
                row = ev.evaluate_target(self.case, {}, self.out)
                self.assertEqual(row["success"], wall == 240.)
                self.assertEqual(bool(row.get("infra_error")), wall != 240.)
                report = dict(cohort_digest="digest", budget_max_steps=3600, recipe_version="v2_20261218")
                if wall is not None:
                    report["episode_wall_limit_s"] = wall
                ev.remember(dict(policy_sha256="best", dev_scoreboard=[], validation=report))
                self.assertEqual(("best", "digest") in ev.cohort_cache, wall == 240.)
        runner.return_value = dict(outcome(False), episode_wall_limit_s=240., failures=["policy_error"])
        observed = ev.evaluate_target(self.case, {}, self.out)
        self.assertEqual(observed["failures"], ["policy_error"])
        self.assertFalse(observed.get("infra_error"))

    def test_time_limit_mismatch_retries_the_same_case_and_only_caches_the_verified_result(self):
        self.args.engine = "isaac"
        self.args.eval_workers = 1
        self.args.seeds = [0]
        self.args.validation_seeds = [10]
        self.args.t2_size = 48
        results = [dict(outcome(True), episode_wall_limit_s=120.), dict(outcome(False), episode_wall_limit_s=240.)]
        case = replace(self.case, validation=False)
        with patch.object(wiring, "route_case", side_effect=results) as route:
            def evaluate(current, files, *, output):
                return train.evaluate(current, files, args=self.args, sim=None, key=b"test", output=output)

            ev = wiring.Evaluation(self.args, case, ("xhand",), (), evaluate, wiring.Exposure(None))
            items = (dict(hand="xhand", seed=55, tier="T2", asset_id="fixture", fold=3, stratum="s"),)
            cohort = SimpleNamespace(cases=items, manifest_id="id", manifest_sha256="digest", tier="T2", epoch=0)
            record = dict(policy_sha256="best", validation={}, dev_scoreboard=[])
            first = ev.match(self.out, record, {}, (("xhand",), cohort), 1)
            again = ev.match(self.out, record, {}, (("xhand",), cohort), 2)
        self.assertEqual(route.call_count, 2)
        self.assertEqual(route.call_args_list[0].args[1], route.call_args_list[1].args[1])
        self.assertEqual(again["validation"], first["validation"])
        self.assertEqual(first["validation"]["successes"], 0)
        self.assertEqual(first["validation"]["results"][0]["episode_wall_limit_s"], 240.)

        fresh = dict(record, policy_sha256="another")
        with patch.object(wiring, "route_case", return_value=results[0]) as bad:
            failed = ev.match(self.out, fresh, {}, (("xhand",), cohort), 3)
        self.assertEqual(bad.call_count, 3)
        self.assertTrue(failed["validation"]["results"][0]["infra_error"])
        self.assertNotIn("episode_wall_limit_s", failed["validation"])
        self.assertNotIn(("another", "digest"), ev.cohort_cache)

    def test_confirmation_reopens_after_queue_timeout_and_dead_slot(self):
        leases = [ConnectionError("lease_timeout"), nullcontext(("first", "a")), nullcontext(("second", "b"))]
        with patch.object(wiring, "leased_bridge", side_effect=leases) as lease, patch(
                "isaac_rpc_bridge.run_remote_episode", side_effect=[
                    RuntimeError("slot 0 disconnected during cold_reset"), outcome(True)]) as run:
            result = wiring.route_case(self.args, self.case, {}, 1, output=self.out)
        self.assertEqual(result, outcome(True))
        self.assertEqual(lease.call_count, 3)
        self.assertEqual([c.kwargs["priority"] for c in lease.call_args_list], ["confirmation"] * 3)
        self.assertEqual([(c.kwargs["endpoint"], c.kwargs["token"], c.kwargs["retries"])
                          for c in run.call_args_list], [("first", "a", 1), ("second", "b", 1)])

    def test_sharded_train_retries_fresh_leases_with_same_operation_and_raises_last_error(self):
        asset = SimpleNamespace(split_name="train", asset_id="a", metadata=dict(schedule_index=1))
        leases = [nullcontext((str(i), "token")) for i in range(3)]
        with patch.object(wiring, "leased_bridge", side_effect=leases) as lease, patch(
                "isaac_rpc_bridge.run_remote_episode", side_effect=[
                    RuntimeError("batch backend is closed"), TimeoutError(), RuntimeError("lease_lost")]) as run:
            with self.assertRaisesRegex(RuntimeError, "lease_lost"):
                wiring.route_case(self.args, asset, {}, 1)
        self.assertEqual([c.kwargs["endpoint"] for c in run.call_args_list], ["0", "1", "2"])
        self.assertEqual({c.kwargs["operation_id"] for c in lease.call_args_list}, {train.digest(["plan", 1, "xhand"])})

    def test_target_normalizes_exhausted_infrastructure_errors_only(self):
        def evaluate(case, files, *, output):
            return wiring.route_case(self.args, case, files, case.seed, output=output)

        ev = wiring.Evaluation(self.args, self.case, ("xhand",), (), evaluate, wiring.Exposure(None))
        for exc in (RuntimeError("remote gateway error"), RuntimeError("transport failed"),
                    RuntimeError("lease_timeout"), ConnectionError(), OSError()):
            with self.subTest(exc=exc), patch.object(wiring, "leased_bridge", side_effect=exc) as lease:
                row = ev.evaluate_target(self.case, {}, self.out)
                self.assertEqual(lease.call_count, 3)
                self.assertEqual(row, dict(status="infra_error", infra_error=True, error=type(exc).__name__,
                                           success=False, steps=0, termination="terminated", failures=[]))
        for exc in (InvalidAsset("transport"), train.InvalidContractError("transport"),
                    train.BoundaryViolationError("transport"), RuntimeError("policy failed")):
            with self.subTest(exc=exc), patch.object(wiring, "leased_bridge", side_effect=exc) as lease:
                if isinstance(exc, (InvalidAsset, train.InvalidContractError)):
                    self.assertEqual(ev.evaluate_target(self.case, {}, self.out)["status"], "invalid_asset")
                else:
                    with self.assertRaises(type(exc)):
                        ev.evaluate_target(self.case, {}, self.out)
                lease.assert_called_once()


class FunnelWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = [AssetEntry(f"a{i}", group_id=f"g{i}", split_name="train", mass_kg=(.05, .2, .4)[i % 3])
                      for i in range(1800)]
        cls.assets += [replace(a, asset_id="variant-" + a.asset_id) for a in cls.assets[:400]]
        cls.tiers = {a.asset_id: funnel._tier(a.group_id) for a in cls.assets}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.path = self.out / "exposures.sqlite"
        wiring.tier_assets.cache_clear()
        self.addCleanup(wiring.tier_assets.cache_clear)
        self.enterContext(patch.object(train, "pool", return_value=self.assets))

    def test_migration_mixed_screen_sizes_pairing_rotation_and_confined_seeds(self):
        self.out.mkdir()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE counts(id INTEGER PRIMARY KEY, screens INTEGER, gates INTEGER,
                          promotions INTEGER, budget_used INTEGER, rotations INTEGER)""")
            db.execute("INSERT INTO counts VALUES(1,0,0,0,0,0)")
        exposure = wiring.Exposure(self.path)
        args = SimpleNamespace(out=self.out, seeds=[1, 4], validation_seeds=[10], val_hand_sample=1)
        case = train.Case("T7", "xhand", "cpu", 1, 3, False, funnel=True)
        ev = wiring.Evaluation(args, case, ("xhand", "shadow"), (), None, exposure)
        seen, seeds = set(), set()
        start = 0
        for index, size in enumerate((12, 12, 32, 100, 24)):
            def batch(directory, policy, **options):
                hand, = options["hands_override"]
                return {hand: [dict(item, **outcome(bool(policy))) for item in options["manifest_cases"]]}

            run = Mock(side_effect=batch)
            result = wiring.screen(self.path, run, {}, {"changed": True}, self.out, None, None,
                                   evaluation=ev, size=size)
            self.assertEqual(result, dict(t1_passed=True, t1_delta=1.))
            candidate, incumbent = run.call_args_list
            self.assertIs(candidate.kwargs["manifest_cases"], incumbent.kwargs["manifest_cases"])
            path, = (self.out / "cohorts").glob(f"T1_s{start}_*.json")
            manifest = funnel.CohortManifest.load(path)
            self.assertEqual((manifest.hands, manifest.epoch), (ev.hands(index), index // 3))
            self.assertEqual(len(set(manifest.group_ids)), size)
            self.assertTrue(seen.isdisjoint(manifest.group_ids))
            self.assertEqual({c["fold"] for c in manifest.cases}, {4})
            self.assertEqual({c["seed"] % 3 for c in manifest.cases}, {1})
            self.assertTrue(seeds.isdisjoint(c["seed"] for c in manifest.cases))
            seen.update(manifest.group_ids)
            seeds.update(c["seed"] for c in manifest.cases)
            start += size
            with closing(funnel.ExposureLedger(self.path)) as ledger:
                self.assertEqual((ledger.t1_cursor, ledger.t1_submissions), (start, index + 1))
        args.seeds = [2, 5]
        box = ev.manifest("T2", ("xhand",), 0)
        self.assertEqual({c["seed"] % 3 for c in box.cases}, {2})
        self.assertEqual(funnel.task_seed_constraint("T7", [1, 2]), (None, None))
        for options in (dict(t1_size=0), dict(t1_size=1001), dict(start_offset=-1)):
            with self.assertRaises(ValueError):
                funnel.build_manifest(self.assets, tier="T1", task="T7", hands=["xhand"], **options)

    def test_paired_invalid_assets_require_half_valid_and_no_infra_gaps(self):
        self.out.mkdir()
        bad, good = dict(status="invalid_asset"), outcome(True)

        def screen(rows, reference):
            return wiring.screen(self.path, Mock(return_value={"x": reference}), {}, {}, self.out,
                                 [1], None, {"x": rows})

        self.assertTrue(screen([bad, good], [bad, good])["t1_passed"])
        self.assertEqual(screen([bad, bad, good], [bad, bad, good])["reason"], "infra_incomplete")
        for other in (good, dict(status="error"), dict(status="timeout"), dict(bad, infra_error=True)):
            self.assertEqual(screen([bad, good], [other, good])["reason"], "infra_incomplete")
        self.assertEqual(screen([dict(good, steps=0), good], [good, good])["t1_delta"], -.5)
        self.assertEqual(screen([bad, good], [dict(bad, failures=["infra_error"]), good])["reason"], "infra_incomplete")
        self.assertEqual(screen([bad, good], [dict(bad, seed=9), good])["reason"], "infra_incomplete")
        for other in (dict(good, success=None), dict(good, status="infra_error"), dict(good, infra_error=True)):
            self.assertEqual(screen([other, good], [other, good])["reason"], "infra_incomplete")

    def test_feasibility_task_flags_and_fail_closed_index(self):
        path = self.root / "index.json"
        entries = dict(cab=dict(fits_t7_cabinet_standard=True, fits_t7_cabinet_clutter=True, fits_t3=True),
                       box=dict(fits_t7_box_standard=True, fits_t7_box_deep=True, fits_t5=True),
                       partial=dict(fits_t7_box_standard=True, fits_t6=True),
                       excluded=dict(excluded_reason="bad", fits_t3=True), other={})
        data = dict(schema="train_feasibility_v2", split_name="train", entries=entries)
        load = wiring.load_feasibility_allowlist
        for invalid in (dict(data, schema="v1"), dict(data, split_name="other"), dict(data, entries=[]),
                        dict(data, entries={}), dict(data, entries={"a": {}})):
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                load(str(path), "T3")
        path.write_text(json.dumps(data))
        for task, residue, allowed in (("T3", None, {"cab"}), ("T5", None, {"box"}), ("T6", None, {"partial"}),
                                       ("T7", 1, {"cab"}), ("T7", 2, {"box"}), ("T7", None, {"cab", "box", "partial"}),
                                       ("T1", None, set(entries) - {"excluded"})):
            self.assertEqual(load(str(path), task, residue), allowed)
        link = self.root / "index-link"
        link.symlink_to(path)
        for bad in (link, self.root / "missing"):
            with self.assertRaises(OSError):
                self.run_training(0, self.fail, "--eval-funnel", "--feasibility-index", str(bad))
            self.assertFalse(self.out.exists())
        self.assertIsNone(wiring.feasibility_allowlist(SimpleNamespace(feasibility_index=link),
                                                     SimpleNamespace(fixture=True)))

    def test_filtered_tier_manifests_and_development_seeds(self):
        ids = {tier: [a for a, t in self.tiers.items() if t == tier][:4] for tier in set(self.tiers.values())}
        path = self.root / "index.json"
        entries = {a: dict(fits_t7_cabinet_standard=True, fits_t7_cabinet_clutter=True)
                   for assets in ids.values() for a in assets[1:]}
        path.write_text(json.dumps(dict(schema="train_feasibility_v2", split_name="train", entries=entries)))
        case = train.Case("T7", "xhand", "cpu", 1, 3, False, funnel=True)
        args = SimpleNamespace(out=self.out, seeds=[1, 4, 7, 10], validation_seeds=[13], feasibility_index=path)
        exposure = wiring.Exposure(self.path)
        ev = wiring.Evaluation(args, case, ("xhand",), (), None, exposure)
        for tier in ids:
            manifest = ev.manifest(tier, ("xhand",), 0)
            self.assertEqual({row["asset_id"] for row in manifest.cases}, set(ids[tier][1:]))
        dev = train.Development(case, args.seeds, self.root, self.fail, self.out, **wiring.development_options(args))
        with patch.object(wiring, "targets", side_effect=lambda c: (dict(tier="T0", asset_id=ids["T0"][c.seed//3]),)):
            cases = wiring.sample(dev, 4, "balanced")["cases"]
        self.assertEqual({row["seed"] for row in cases}, {4, 7, 10})

    def test_t2_size_default_clamp_and_override(self):
        args = SimpleNamespace(out=self.out, seeds=[1], validation_seeds=list(range(200)))
        case = train.Case("T5", "xhand", "cpu", 1, 3, False, funnel=True)
        ev = wiring.Evaluation(args, case, ("xhand",), (), None, wiring.Exposure(self.path))
        for size, expected in ((0, 128), (83, 83)):
            args.t2_size = size
            self.assertEqual(len(ev.manifest("T2", ("xhand",), 0).group_ids), expected)

    def test_zero_step_development_case_does_not_block_promotion(self):
        def evaluate(case, files, **kwargs):
            if not case.validation:
                return dict(outcome(False), steps=0, failures=["empty_hold"])
            return outcome("skills/trial.py" in files)

        _, record = self.run_training(1, evaluate, "--eval-funnel", "--t2-size", "75")
        self.assertTrue(record["promoted"])
        self.assertEqual(record["decision"]["valid_pairs"], 75)

    def test_focal_exposure_uses_manifest_or_registry_without_compilation(self):
        exp = wiring.Exposure(self.path)
        manifest = funnel.build_manifest(self.assets, tier="T2", task="T5", hands=["xhand"])
        item = manifest.cases[0]
        case = train.Case("T5", "xhand", "cpu", item["seed"], 3, True, funnel=True,
                          focal_asset_id=item["asset_id"])
        with patch.object(wiring, "targets", side_effect=AssertionError), patch.object(wiring, "train_registry") as reg:
            direct = exp.record(case, outcome(True), 1, manifest_case=item)
            reg.assert_not_called()
            reg.return_value.get_asset.return_value = next(a for a in self.assets if a.asset_id == item["asset_id"])
            self.assertEqual(direct, exp.record(case, outcome(True), 1))
            with self.assertRaises(train.BoundaryViolationError):
                exp.record(replace(case, fold=4), outcome(True), 2)
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual(ledger.unique_groups_seen("T2"), 1)
        for fields in (dict(fixture=True), dict(validation=False), dict(focal_asset_id=""), dict(scale_profile="nominal")):
            with self.assertRaises(ValueError):
                replace(case, **fields)

    def test_t3_training_sampler_preview_and_replay_match_frozen_target_drops(self):
        import eval_sharded as ev

        path = self.root / "cube.urdf"
        path.write_text('<robot name="box"><link name="body"><collision><geometry>'
                        '<box size=".05 .04 .03"/></geometry></collision></link></robot>')
        registry = train.AssetRegistry()
        assets = [replace(a, bbox_extents_m=(.05, .04, .03),
                          metadata=dict(urdf_root=str(self.root), urdf_relpath=path.name))
                  for a in self.assets[:300]]
        for a in assets:
            registry.register_asset(a)
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        self.enterContext(patch.object(train, "pool", return_value=assets))
        self.enterContext(patch.dict(train.os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)))
        wiring.targets.cache_clear()
        self.addCleanup(wiring.targets.cache_clear)
        seen_folds = set()
        for seed in range(6):
            case = train.Case("T3", "xhand", "cpu", seed, 3, False, funnel=True)
            args = train.TaskId.T3, "train", seed, train.TRACK
            target, = wiring.targets(case)
            primary = registry.get_asset(target["asset_id"])
            fold = train.compute_cap_train_fold(primary.group_id)
            self.assertIn(fold, (0, 1, 2))
            seen_folds.add(fold)
            peers = [a for a in assets if train.compute_cap_train_fold(a.group_id) == fold]
            reference = ev.FrozenCompiler(ev.FrozenCase("T3", "xhand", "train", seed, "cpu"), primary, {}, peers)
            expected = reference.compile_episode(*args, train.ExecutionMode.FROZEN_POLICY)
            actual = train.TrainCompiler(case).compile_episode(*args, train.ExecutionMode.FROZEN_POLICY)
            self.assertEqual(actual, expected)
            self.assertEqual(actual.objects[0]["hidden_props"]["drop_order"], len(actual.objects) - 1)
            self.assertEqual({train.compute_cap_train_fold(o["group_id"]) for o in actual.objects}, {fold})
            self.assertEqual(actual.task_metadata["tier"], "ultra" if seed % 2 else "dense")
            preview = wiring.catalog_preview(case, train.CODING)
            self.assertEqual(preview.seed_commitment, expected.seed_commitment)
            self.assertEqual(preview.objects[0]["asset_id"], primary.asset_id)
            self.assertEqual(len(preview.objects), len(expected.objects))
            with self.assertRaises(ValueError):
                replace(case, focal_asset_id=primary.asset_id)
        self.assertEqual(seen_folds, {0, 1, 2})

    def test_default_real_train_scene_matches_frozen_compilation_and_public_spec(self):
        import eval_sharded as ev

        path = self.root / "fixture.urdf"
        path.write_text('<robot name="box"><link name="body"><collision><geometry>'
                        '<box size=".05 .04 .03"/></geometry></collision></link></robot>')
        registry = train.AssetRegistry()
        assets = [replace(a, bbox_extents_m=(.05, .04, .03),
                          metadata=dict(urdf_root=str(self.root), urdf_relpath=path.name))
                  for a in self.assets[:300]]
        for asset in assets:
            registry.register_asset(asset)
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        self.enterContext(patch.dict(train.os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)))
        wiring.targets.cache_clear()
        self.addCleanup(wiring.targets.cache_clear)
        for task, seeds in (("T5", range(5)), ("T6", range(2)), ("T7", (1, 2, 4, 5))):
            for seed in seeds:
                with self.subTest(task=task, seed=seed):
                    case = train.Case(task, "xhand", "cpu", seed, 3, False, funnel=True)
                    primary = registry.get_asset(wiring.targets(case)[0]["asset_id"])
                    fold = train.compute_cap_train_fold(primary.group_id)
                    peers = [a for a in assets if train.compute_cap_train_fold(a.group_id) == fold]
                    ref = ev.FrozenCompiler(ev.FrozenCase(task, "xhand", "train", seed, "cpu"), primary, {}, peers)
                    args = train.TaskId(task), "train", seed, train.TRACK, train.ExecutionMode.FROZEN_POLICY
                    expected = ref.compile_episode(*args)
                    actual = train.TrainCompiler(case).compile_episode(*args)
                    self.assertEqual(actual, expected)
                    self.assertEqual(wiring.catalog_preview(case, train.CODING).seed_commitment, expected.seed_commitment)
                    self.assertEqual(actual.objects[0]["asset_id"], primary.asset_id)
                    self.assertTrue(all(funnel._tier(obj["group_id"]) == "T0" for obj in actual.objects))
                    self.assertEqual(train.TrackProjector().bind_episode(actual, seed).budget, expected.budget)

    def test_unpinned_validation_binds_only_the_held_out_train_fold(self):
        registry = train.AssetRegistry()
        for asset in self.assets:
            registry.register_asset(asset)
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        for task in ("T3", "T5", "T6", "T7"):
            case = train.Case(task, "xhand", "cpu", 1, 3, True)
            bound = wiring.bind_validation(case)
            self.assertTrue(bound.focal_asset_id)
            self.assertEqual(train.compute_cap_train_fold(wiring.focal_asset(bound).group_id), 3)
            self.assertEqual(wiring.bind_validation(bound), bound)
            self.assertIsNone(case.focal_asset_id)
            with patch.object(wiring, "frozen_scene", return_value="frozen") as compiled:
                self.assertEqual(train.TrainCompiler(case).compile_episode(
                    train.TaskId(task), "train", 1, train.TRACK, train.ExecutionMode.FROZEN_POLICY), "frozen")
                self.assertEqual(compiled.call_args.args[0], bound)

    def test_fixed_regression_cases_fill_cycles_without_mutating_legacy_seeds(self):
        with patch.dict(wiring.os.environ, DG_T5_TRAIN_RESIDUES=""):
            for task, seeds, mod, counts in (
                ("T3", [217, 292, 334, 670], 2, {0: 2, 1: 2}),
                ("T5", [200, 205, 210, 216], 5, dict.fromkeys(range(5), 1)),
                ("T6", [2, 4], 2, {0: 1, 1: 1}),
                ("T7", [217, 292, 334, 670], 6, {1: 2, 4: 2}),
                ("T7", [41, 509, 596, 980], 6, {2: 2, 5: 2}),
            ):
                case = train.Case(task, "xhand", "isaac", seeds[0], 3, False, funnel=True)
                saved = list(seeds)
                actual = wiring.regression_seeds(case, seeds, range(15))
                self.assertEqual(Counter(s % mod for s in actual), counts)
                self.assertEqual(len(actual), len(set(actual)))
                self.assertTrue(min(actual) >= 15)
                self.assertEqual(seeds, saved)

    def test_clutter_samples_balance_density_keep_group_folds_and_record_the_exact_focal_asset(self):
        registry = train.AssetRegistry()
        for a in self.assets[:400]:
            registry.register_asset(a)
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        self.enterContext(patch.object(train, "pool", return_value=self.assets[:400]))
        wiring.targets.cache_clear()
        self.addCleanup(wiring.targets.cache_clear)
        base = train.Case("T3", "xhand", "isaac", 0, 3, False, funnel=True)
        dev = SimpleNamespace(case=base, seeds=[0, 2, 4, 6], broad_dev_pool=True, invalid_seeds={3},
                              exposure=wiring.Exposure(self.path), _seed_allowed=lambda seed: seed != 11)
        for focus in ("balanced", "undersampled", "failures"):
            rows = wiring.sample(dev, 16, focus)["cases"]
            self.assertEqual(Counter(r["seed"] % 2 for r in rows), {0: 8, 1: 8})
            self.assertEqual(len(set(r["group_id"] for r in rows)), 16)
            for item in rows:
                self.assertIn(item["fold"], (0, 1, 2))
                self.assertNotIn(item["seed"], {3, 11})
                chosen = replace(base, seed=item["seed"], hand="shadow")
                self.assertEqual(wiring.targets(chosen)[0]["asset_id"], item["asset_id"])
                dev.exposure.record(chosen, outcome(True), 1, replay=True)
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual(ledger.db.execute("SELECT DISTINCT tier FROM exposures").fetchall(), [("T0",)])
        self.assertNotEqual(wiring.session_directory(self.out, base), self.out / "agent_session")
        self.assertEqual(wiring.session_directory(self.out, replace(base, task="T5")), self.out / "agent_session" / "objective_v1")

    def test_migrating_clutter_replays_only_the_dev_board_and_drops_stale_history(self):
        args = SimpleNamespace(out=self.out)
        case = train.Case("T3", "xhand", "isaac", 1, 3, False, funnel=True)
        ev = wiring.Evaluation(args, case, ("xhand",), (), self.fail, wiring.Exposure(self.path))
        old = dict(policy_sha256="policy", validation={"version": 1}, dev_scoreboard=[outcome(False)])
        recent = [dict(seed=123)]
        with patch.object(ev, "dev_board", return_value=[outcome(True)]) as replay:
            updated, board = ev.refresh_development(old, old["dev_scoreboard"], {}, 3, recent)
            self.assertEqual(recent, [])
            self.assertEqual(board, [outcome(True)])
            self.assertIs(updated["validation"], old["validation"])
            self.assertEqual(updated["policy_sha256"], old["policy_sha256"])
            self.assertEqual(old["dev_scoreboard"], [outcome(False)])
            self.assertEqual(ev.refresh_development(updated, board, {}, 3, recent), (updated, board))
            replay.assert_called_once()

    def test_missing_train_urdfs_preserve_sampled_targets_and_t0_exposure(self):
        case = train.Case("T7", "xhand", "isaac", 4, 3, False, funnel=True)
        assets = tuple(replace(a, metadata=dict(urdf_root=str(self.root), urdf_relpath=a.asset_id + ".urdf"))
                       for a in self.assets[:40])
        self.enterContext(patch.object(train, "pool", return_value=assets))
        self.enterContext(patch.dict(train.os.environ, DG_BROAD_TRAIN_DERIVED="0", AG_ASSET_ALLOWED_ROOT=""))
        wiring.targets.cache_clear()
        self.addCleanup(wiring.targets.cache_clear)
        registry = train.AssetRegistry()
        for asset in assets:
            registry.register_asset(asset)
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        dev = train.Development(case, [case.seed], self.root, self.fail, self.out, exposure_ledger=self.path)
        self.addCleanup(dev.close)
        with patch.object(train, "load_urdf_collision_geometry", return_value=assets[0]) as geometry:
            expected, = wiring.targets(case)
            geometry.assert_not_called()
            self.assertEqual(expected["tier"], "T0")
        wiring.targets.cache_clear()
        with patch.object(train, "load_urdf_collision_geometry", side_effect=FileNotFoundError) as missing:
            self.assertEqual(wiring.targets(case), (expected,))
            missing.assert_not_called()
            wiring.targets.cache_clear()
            sampled, = wiring.sample(dev, 1, "balanced")["cases"]
            self.assertEqual(sampled["seed"], case.seed)
            for key in ("asset_id", "group_id", "stratum"):
                self.assertEqual(sampled[key], expected[key])
            wiring.targets.cache_clear()
            dev.exposure.record(case, outcome(True), 1, replay=True)
            with self.assertRaises(FileNotFoundError):
                train.TrainCompiler(case).compile_episode(train.TaskId.T7, "train", case.seed, train.TRACK, train.CODING)
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            rows = ledger.db.execute("SELECT asset_id,group_id,stratum,tier FROM exposures").fetchall()
        self.assertEqual(rows, [(expected["asset_id"], expected["group_id"], expected["stratum"], "T0")])

    def test_broad_replay_windows_survive_new_rounds_and_restarts_without_spending_blind_slots(self):
        assets = [a for a in self.assets if self.tiers[a.asset_id] == "T0"]
        case = train.Case("T3", "xhand", "cpu", 0, 3, False, funnel=True)
        scans = []

        def targets(current):
            scans[-1].add(current.seed)
            asset = assets[current.seed % len(assets)]
            return (dict(asset_id=asset.asset_id, group_id=asset.group_id, tier="T0"),)

        with patch.object(wiring, "targets", targets):
            for number in (1, 2, 2):
                dev = SimpleNamespace(case=case, seeds=[1, 2], validation_seeds=[3], broad_dev_pool=True,
                                      round_number=number, exposure=wiring.Exposure(self.path), invalid_seeds={4},
                                      _seed_allowed=lambda seed: seed != 3)
                scans.append(set())
                rows = wiring.sample(dev, 8, "balanced")["cases"]
                self.assertEqual(len(rows), 8)
                self.assertTrue(all(row["fold"] in (0, 1, 2) for row in rows))
                self.assertFalse(scans[-1].intersection({3, 4}))
                for previous in scans[:-1]:
                    self.assertTrue(scans[-1].isdisjoint(previous))
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual((ledger.t1_cursor, ledger.t2_epoch), (0, 0))
            self.assertEqual(ledger.db.execute("SELECT count(*) FROM exposures").fetchone()[0], 0)

    def test_concurrent_dev_scans_do_not_overlap_or_share_a_cursor_with_other_tasks(self):
        wiring.Exposure(self.path)

        def reserve(span):
            with closing(funnel.ExposureLedger(self.path)) as ledger:
                return ledger.reserve_dev_scan("T3", span), span

        with ThreadPoolExecutor(max_workers=4) as pool:
            intervals = sorted(pool.map(reserve, [256, 384, 768, 512, 1024, 256]))
        end = 0
        for start, size in intervals:
            self.assertEqual(start, end)
            end += size
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual(ledger.reserve_dev_scan("T5", 512), 0)
            self.assertEqual(ledger.reserve_dev_scan("T3", 512), end)

    def test_t5_weighted_broad_sampling_and_screening_share_the_cycle(self):
        assets = [a for a in self.assets if self.tiers[a.asset_id] == "T0"]
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, funnel=True)
        dev = SimpleNamespace(case=case, broad_dev_pool=True, seeds=[2, *range(0, 100, 5)], validation_seeds=[10],
                              exposure=wiring.Exposure(None), out=self.out, _seed_allowed=lambda seed: seed != 10)
        scans = []

        def targets(current):
            scans.append(current.seed)
            asset = assets[current.seed]
            return (dict(asset_id=asset.asset_id, group_id=asset.group_id, tier="T0"),)

        with patch.dict(wiring.os.environ, DG_T5_TRAIN_RESIDUES="0,0,0,1"), patch.object(wiring, "targets", targets):
            for _ in range(2):
                rows = wiring.sample(dev, 8, "balanced")["cases"]
                self.assertEqual([row["seed"] % 5 for row in rows], [0, 0, 0, 1] * 2)
                for row in rows:
                    self.assertEqual(row["asset_id"], assets[row["seed"]].asset_id)
            self.assertEqual({seed % 5 for seed in scans}, {0, 1})
            self.assertNotIn(10, scans)
            ev = wiring.Evaluation(dev, case, ("xhand",), (), None, dev.exposure)
            manifest = ev.manifest("T1", ("xhand",), 0)
            self.assertEqual([row["seed"] % 5 for row in manifest.cases], [0, 0, 0, 1] * 6)

    def test_t0_broad_sampling_advances_and_returns_replayable_unseen_groups(self):
        assets = [a for a in self.assets if self.tiers[a.asset_id] == "T0"]
        case = train.Case("T7", "xhand", "cpu", 1, 3, False, funnel=True)
        dev = SimpleNamespace(case=case, broad_dev_pool=True, seeds=[1, 4], validation_seeds=[10],
                              exposure=wiring.Exposure(self.path))
        dev._seed_rejection_reason = train.Development._seed_rejection_reason.__get__(dev)
        dev._seed_allowed = train.Development._seed_allowed.__get__(dev)
        scans = []

        def targets(current):
            scans.append(current.seed)
            if current.seed == 4:
                raise FileNotFoundError
            a = assets[current.seed // 3]
            return (dict(asset_id=a.asset_id, group_id=a.group_id, tier="T0"),)

        seen = set()
        with closing(funnel.ExposureLedger(self.path)) as ledger, patch.object(wiring, "targets", targets):
            ledger.record(group_id=assets[0].group_id, asset_id=assets[0].asset_id, tier="T0", epoch=0,
                          round_id="0", task="T7", stratum="first", outcome="success")
            for _ in range(4):
                rows = wiring.sample(dev, 8, "balanced")["cases"]
                self.assertEqual(len(rows), 8)
                for row in rows:
                    self.assertTrue(dev._seed_allowed(row["seed"]))
                    self.assertEqual(row["asset_id"], assets[row["seed"] // 3].asset_id)
                    self.assertNotIn(row["group_id"], seen | {assets[0].group_id})
                    seen.add(row["group_id"])
        self.assertEqual(scans[:2], [1, 4])
        self.assertEqual({s % 3 for s in scans}, {1})
        self.assertGreater(min(r["seed"] for r in rows), 32)
        self.assertGreater(dev._sample_cursor, max(scans))

    def test_full_modular_sweep_is_balanced_even_across_wrap(self):
        hands = [f"arm{a}__coupler{b}__hand{h}" for a in range(6) for b in range(5) for h in range(11)]
        picks = []
        for epoch in range(21):
            cohort = funnel.sample_hand_cohort(hands, 16, epoch)
            self.assertEqual(cohort, funnel.sample_hand_cohort(hands[::-1], 16, epoch))
            self.assertEqual([len(set(axis)) for axis in zip(*(name.split("__") for name in cohort))], [6, 5, 11])
            picks.extend(cohort)
        self.assertEqual(len(set(picks[:320])), 320)
        self.assertEqual(set(picks[:330]), set(hands))
        self.assertEqual(picks[330:], picks[:6])
        self.assertEqual(funnel.sample_hand_cohort(hands, 0, 3), tuple(hands))
        self.assertLess(len(funnel.summarize_hands(hands)), 250)
        self.assertIn("6 arms, 5 connectors, 11 hand types", funnel.summarize_hands(hands))

    def test_hand_file_formats_canonical_validation_and_disjointness(self):
        path = self.root / "split.json"
        link = self.root / "link"
        link.symlink_to(path)

        def parse(source, *extra):
            argv = ["train", "--out", str(self.out), "--train-hands-file", str(source), *extra]
            with patch.object(sys, "argv", argv), patch.object(train, "train") as run, redirect_stderr(io.StringIO()):
                train.main()
                return run.call_args.args[0]

        names = ["xhand", "shadow"]
        for text in (json.dumps({"train": names}), json.dumps(names), "# rigs\nxhand\n\nshadow\n"):
            path.write_text(text)
            self.assertEqual(parse(path, "--val-hand-sample", "1").train_hands, names)
        for args in ((link,), (path, "--zero-shot-hands", "xhand"), (path, "--train-hands", "shadow"),
                     (path, "--val-hand-sample", "-1"), (path, "--t2-size", "47"), (path, "--t2-size", "257")):
            with self.assertRaises(SystemExit):
                parse(*args)
        for invalid in ([], ["bad-hand"], ["xhand", "xhand"], {"other": names}):
            path.write_text(json.dumps(invalid))
            with self.assertRaises(SystemExit):
                parse(path)

    def run_training(self, rounds, evaluate, *extra, setup=None):
        argv = ["train", "--out", str(self.out), "--seeds", "0", "--max-rounds", str(rounds),
                "--remote-eval-cmd", "mock", *extra]

        def code(args, case, files, evaluate_case, output, key, history, **options):
            if setup:
                setup(history["round"], files, options)
            files["skills/trial.py"] = f"index = {history['round']}"
            return files, {}, {}

        def targets(case):
            self.assertFalse(case.validation)
            return (dict(group_id="dev", asset_id="dev", tier="T0", stratum="compact"),)

        with patch.object(sys, "argv", argv), patch.object(train, "coding_round", code), patch.object(
                train, "evaluate", evaluate), patch.object(wiring, "targets", targets), redirect_stdout(io.StringIO()) as log:
            train.main()
        self.console = log.getvalue()
        return list(map(json.loads, (self.out / "history.jsonl").read_text().splitlines()))

    def prime(self, gates, promotions):
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            for _ in range(gates):
                ledger.record_submission("T1")
                ledger.record_submission("T2", t1_passed=True, t1_delta=1.)
            for _ in range(promotions):
                ledger.record_promotion()

    def test_eighth_gate_keeps_reserved_epoch_then_rotates_and_caches_matched_incumbent(self):
        runs = []

        def setup(number, files, options):
            if number == 1:
                self.prime(7, 0)

        def evaluate(case, files, *, output, **kwargs):
            changed = "skills/trial.py" in files
            if case.validation:
                self.assertIsNone(case.scale_profile)
                self.assertTrue(case.focal_asset_id)
                if case.fold == 3:
                    runs.append((changed, case, "incumbent_validation" in output.parts))
            return outcome(not case.validation or case.fold == 4 and changed)

        records = self.run_training(3, evaluate, "--eval-funnel", setup=setup)
        reports = [r["validation"] for r in records]
        self.assertEqual([r["epoch"] for r in reports], [0, 0, 1, 1])
        self.assertEqual(len(runs), 5 * 48)
        self.assertEqual([changed for changed, _, _ in runs[::48]], [False, True, False, True, True])
        self.assertEqual([matched for _, _, matched in runs[::48]], [False, False, True, False, False])
        self.assertEqual([c for _, c, _ in runs[96:144]], [c for _, c, _ in runs[144:192]])
        self.assertEqual(len({r["cohort_digest"] for r in reports}), 2)
        for report in reports:
            path = self.out / "cohorts" / f"T2_e{report['epoch']}_{report['manifest_id'][:12]}.json"
            manifest = funnel.CohortManifest.load(path)
            self.assertEqual(report["cohort_digest"], manifest.manifest_sha256)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual({(r["case_id"], r["hand"]) for r in report["results"]},
                             {(c["case_id"], c["hand"]) for c in manifest.cases})
            self.assertTrue(all(r["subtype"] == r["stratum"] for r in report["results"]))
        self.assertEqual(len(list((self.out / "cohorts").iterdir())), 5)
        self.assertTrue(all(r["decision"]["valid_pairs"] == 48 for r in records[1:]))

    def test_fifth_promotion_privately_audits_and_rotates_even_with_some_invalid_rows(self):
        audit = []

        def evaluate(case, files, **kwargs):
            if self.tiers.get(case.focal_asset_id) == "T3":
                audit.append(case)
                return outcome(False) if len(audit) > 1 else dict(status="invalid_asset")
            return outcome(not case.validation or "skills/trial.py" in files)

        _, record = self.run_training(1, evaluate, "--eval-funnel", setup=lambda *args: self.prime(4, 4))
        self.assertTrue(record["promoted"])
        decision = record["decision"]
        self.assertEqual(decision["wilson_ci95_candidate"], list(wilson_ci95(48, 48)))
        for key, value in compare_paired_runs([False]*48, [True]*48).items():
            self.assertEqual(decision[key], value)
        directory = self.out / "t3_audits" / "round_0001"
        summary = directory / "summary.json"
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(summary.stat().st_mode), 0o600)
        data = json.loads(summary.read_text())
        self.assertEqual((data["t3_rate"], data["t3_valid"], data["rotated"]), (0., len(audit)-1, True))
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual(ledger.t2_epoch, 1)
            self.assertEqual(ledger.unique_groups_seen("T3"), len(audit))
        public = self.console + json.dumps(wiring.dev_summary(record))
        self.assertNotIn("t3_rate", public + json.dumps(record))
        self.assertNotIn(audit[0].focal_asset_id, public)

    def test_private_audit_exception_preserves_checkpoint(self):
        def evaluate(case, files, **kwargs):
            if self.tiers.get(case.focal_asset_id) == "T3":
                raise RuntimeError("private failure")
            return outcome(not case.validation or "skills/trial.py" in files)

        _, record = self.run_training(1, evaluate, "--eval-funnel", setup=lambda *args: self.prime(4, 4))
        self.assertTrue(record["promoted"])
        self.assertEqual(train.digest(train.snapshot(self.out / "best_policy")), record["policy_sha256"])
        summary = self.out / "t3_audits" / "round_0001" / "summary.json"
        self.assertEqual(json.loads(summary.read_text()), dict(t3_audit_error="RuntimeError"))
        self.assertNotIn("t3_audit_error", self.console)

    def test_nonfunnel_rotating_hands_match_both_validation_and_dev_tiebreaker(self):
        hands = ["xhand", "shadow"]
        first, = funnel.sample_hand_cohort(hands, 1, 0)
        second, = funnel.sample_hand_cohort(hands, 1, 1)
        calls = []

        def evaluate(case, files, *, output, **kwargs):
            calls.append((case.hand, case.validation, "incumbent_validation" in output.parts))
            return outcome(case.hand == first or "skills/trial.py" in files and not case.validation)

        baseline, record = self.run_training(1, evaluate, "--train-hands", *hands, "--val-hand-sample", "1",
                                             "--validation-seeds", "10")
        self.assertEqual(baseline["train_hands"], hands)
        self.assertEqual(baseline["validation"]["active_hands"], [first])
        self.assertEqual(record["validation"]["active_hands"], [second])
        self.assertEqual(record["validation"]["cohort_digest"], train.digest([second]))
        self.assertEqual([h for h, _, _ in calls], [first]*2 + [second]*4)
        self.assertCountEqual([v for _, v, matched in calls if matched], [True, False])
        self.assertTrue(record["promoted"])

    def test_scaled_submissions_screen_once_per_scale_and_match_rotated_hands(self):
        hands = ["xhand", "shadow"]
        answers = []
        runs = []

        def setup(number, files, options):
            policy = dict(files, **{"skills/trial.py": "index = 1"})
            for scale in ("fast", "broad"):
                answers.append(options["eval_callback"](policy, note="", verified=(), last={}, usage={}, scale=scale))

        def evaluate(case, files, *, output, **kwargs):
            if case.validation:
                runs.append((case, "skills/trial.py" in files, "incumbent_validation" in output.parts))
            return outcome(not case.validation or case.fold == 4 and "skills/trial.py" in files)

        records = self.run_training(1, evaluate, "--eval-funnel", "--agent-triggered-eval", "--train-hands",
                                    *hands, "--val-hand-sample", "1", setup=setup)
        self.assertEqual(len(records), 3)
        self.assertEqual(answers, [wiring.dev_summary(r) for r in records[1:]])
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual((ledger.t1_cursor, ledger.t1_submissions, ledger.t2_submissions), (112, 2, 2))
        screens = [c for c, _, _ in runs if c.fold == 4]
        first, second = (funnel.sample_hand_cohort(hands, 1, i)[0] for i in range(2))
        self.assertEqual([c.hand for c in screens], [first] * 24 + [second] * 200)
        self.assertEqual(screens[:12], screens[12:24])
        self.assertEqual(screens[24:124], screens[124:])
        self.assertEqual([r["validation"]["active_hands"] for r in records], [[first], [second], [first]])
        self.assertEqual([c for c, _, matched in runs if matched],
                         [c for c, changed, _ in runs if changed and c.fold == 3 and c.hand == second])
        self.assertEqual(sum(matched for _, _, matched in runs), 48)

    def test_resume_reuses_saved_manifest_checksum_and_baseline(self):
        calls = []

        def evaluate(case, files, *, output, **kwargs):
            if case.validation and case.fold == 3:
                calls.append(case)
            return outcome(not case.validation or case.fold == 4 and "skills/trial.py" in files)

        self.run_training(1, evaluate, "--eval-funnel")
        calls.clear()
        records = self.run_training(2, evaluate, "--eval-funnel", "--resume")
        self.assertEqual(len(calls), 48)
        self.assertEqual(len({r["validation"]["cohort_digest"] for r in records}), 1)
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual(ledger.t1_cursor, 48)

    def test_missing_catalog_never_dispatches_unpinned_validation(self):
        def evaluate(case, files, **kwargs):
            self.assertFalse(case.validation)
            return outcome(True)

        with patch.object(train, "pool", side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError):
            self.run_training(1, evaluate, "--eval-funnel")


    def test_concurrent_screen_reservations_are_contiguous_and_monotonic(self):
        wiring.Exposure(self.path)

        def reserve(size):
            with closing(funnel.ExposureLedger(self.path)) as ledger:
                return ledger.reserve_t1(size), size

        with ThreadPoolExecutor(max_workers=4) as pool:
            reservations = list(pool.map(reserve, [12, 24, 32, 100] * 3))
        start = 0
        for index, (reservation, size) in enumerate(sorted(reservations, key=lambda pair: pair[0]["start"])):
            self.assertEqual(reservation, dict(start=start, screen_index=index, epoch=index // 3))
            start += size
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            self.assertEqual((ledger.t1_cursor, ledger.t1_epoch), (start, 4))

    def test_frozen_funnel_companions_do_not_cross_audit_boundary(self):
        registry = Mock()
        registry.list_assets.return_value = self.assets
        with patch.object(wiring, "train_registry", return_value=registry), patch("eval_sharded.FrozenCompiler") as compiler:
            for tier in ("T2", "T3"):
                asset = next(a for a in self.assets if self.tiers[a.asset_id] == tier)
                registry.get_asset.return_value = asset
                case = train.Case("T5", "xhand", "cpu", 2, 3, True, funnel=True, focal_asset_id=asset.asset_id)
                wiring.frozen_scene(case, train.TaskId.T5, "train", 2, train.TRACK, train.ExecutionMode.FROZEN_POLICY)
                self.assertEqual({self.tiers[a.asset_id] for a in compiler.call_args.args[3]}, {tier})

    def test_dev_exposure_and_sampling_skip_catalog_drop_contract_errors(self):
        self.out.mkdir()
        exposure = wiring.Exposure(self.path)
        dev_case = train.Case("T7", "xhand", "isaac", 2, 3, False, funnel=True)
        val_case = replace(dev_case, validation=True)
        with patch.object(wiring, "targets", side_effect=train.InvalidContractError("cannot fit drop within bin")):
            self.assertEqual(exposure.record(dev_case, outcome(False), 0), outcome(False))
            with self.assertRaises(train.InvalidContractError):
                exposure.record(val_case, outcome(False), 0)
        t0_asset = next(a for a in self.assets if self.tiers[a.asset_id] == "T0")
        target = dict(group_id=t0_asset.group_id, asset_id=t0_asset.asset_id, stratum="small", tier="T0")
        dev = SimpleNamespace(case=dev_case, seeds=[2, 5], broad_dev_pool=False, exposure=exposure,
                              feasibility_index=None, _seed_allowed=lambda _s: True)
        with patch.object(wiring, "tier_assets", return_value=[t0_asset]), patch.object(
                wiring, "targets", side_effect=[train.InvalidContractError("cannot fit drop within bin"), (target,)]):
            sampled = wiring.sample(dev, 1, "balanced")
        self.assertEqual(sampled["cases"][0]["seed"], 5)
        self.assertEqual(sampled["cases"][0]["asset_id"], t0_asset.asset_id)

    def test_batch_retries_transient_infra_error_pairs_before_recording_exposure(self):
        self.out.mkdir()
        exposure = wiring.Exposure(self.path)
        args = SimpleNamespace(out=self.out, seeds=[1], validation_seeds=[10, 11], val_hand_sample=1, eval_workers=2,
                               remote_eval_cmd=None, router_socket=self.out / "router.sock", engine="isaac")
        calls = Counter()

        def evaluate(case, _files, *, output):
            calls[case.seed] += 1
            if case.seed == 10 and calls[case.seed] == 1:
                raise RuntimeError("bridge RPC failed after 1 attempts: socket closed")
            return dict(outcome(True), episode_wall_limit_s=240.)

        case = train.Case("T3", "xhand", "isaac", 1, 3, False, funnel=True)
        ev = wiring.Evaluation(args, case, ("xhand",), (), evaluate, exposure)
        manifest = ev.manifest("T2", ("xhand",), 0, size=2)
        seeded = [dict(c, seed=10 + idx) for idx, c in enumerate(manifest.cases[:2])]
        groups = ev.batch(self.out / "round_1", {}, manifest_cases=seeded, epoch=0)
        self.assertEqual([row["success"] for row in groups["xhand"]], [True, True])
        self.assertEqual([row["episode_wall_limit_s"] for row in groups["xhand"]], [240., 240.])
        self.assertEqual(calls[seeded[0]["seed"]], 2)
        self.assertEqual(calls[seeded[1]["seed"]], 1)

    def test_reserve_confirmation_allows_nonnegative_t1_tie_only_when_enabled(self):
        self.out.mkdir()
        with closing(funnel.ExposureLedger(self.path)) as ledger:
            ledger.record_submission("T1")
            ledger.record_submission("T1")
        tie = dict(t1_passed=True, t1_delta=0.0)
        loss = dict(t1_passed=True, t1_delta=-0.01)
        self.assertEqual(wiring.reserve_confirmation(self.path, tie)["reason"], "confirmation_budget_exhausted")
        with patch.dict(wiring.os.environ, DG_ALLOW_T1_TIE_CONFIRM="1"):
            self.assertEqual(wiring.reserve_confirmation(self.path, loss)["reason"], "confirmation_budget_exhausted")
            self.assertEqual(wiring.reserve_confirmation(self.path, tie, return_epoch=True), 0)

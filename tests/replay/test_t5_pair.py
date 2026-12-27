import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import eval_sharded as ev
import cap_scene_shared as shared
import eval_benchmark
import eval_suite
import isaac_rpc_bridge as bridge
import modular_eval as modular
import modular_eval_operator as operator
import t5_pair_audit
from cap_runtime import eval_funnel, wiring
from dg_assets import AssetEntry, AssetRegistry, compute_cap_train_fold
from dg_contracts import BoundaryViolationError, ExecutionMode, TaskId
from test_eval_funnel import catalog
from test_eval_sharded import options
from test_modular_eval import fixture
from test_modular_eval_operator import arguments

PAIR = "t5-pair-v1"
TRIPLE = "t5-triple-v1"
RECIPES = ((PAIR, 2, (0, 3, 5, 8)), (TRIPLE, 3, (1, 4, 6, 9)))


class FixedSchedules(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, DG_T5_TRAIN_RESIDUES=""))

    def test_routed_coding_bootstraps_without_sending_a_recipe_to_the_cpu_fixture(self):
        args = ev.cap.argparse.Namespace(remote_eval_cmd="worker", out=self.root, max_wall_s=240.)
        for recipe, count, seeds in RECIPES:
            case = ev.cap.Case("T5", "xhand", "isaac", seeds[0], 3, False, funnel=True, t5_recipe=recipe)
            with self.subTest(recipe=recipe), patch.dict(os.environ, AG_ROBOTS_ROOT=""), \
                    patch.object(ev.cap, "compiler_for", wraps=ev.cap.compiler_for) as compiler, \
                    patch.object(ev.cap, "TrackProjector") as projector:
                projector.return_value.bind_episode.side_effect = RuntimeError("compiled fixture")
                with self.assertRaisesRegex(RuntimeError, "compiled fixture"):
                    ev.cap.coding_round(args, case, {}, self.fail, self.root, b"local", None)
                bootstrap = compiler.call_args.args[0]
                self.assertIsNone(bootstrap.t5_recipe)
                self.assertTrue(bootstrap.fixture)
                self.assertEqual(len(projector.return_value.bind_episode.call_args.args[0].target_indices), count)
                self.assertEqual(shared.case_wire_dict(case)["t5_recipe"], recipe)
                with self.assertRaisesRegex(ValueError, "nominal mesh"):
                    replace(case, fixture=True, engine="cpu")

    def test_seed_prefixes_disjoint_and_stratified_pool_fully_addressable(self):
        original = ev.cap.Case("T5", "xhand", "cpu", 0, 3, False)
        self.assertNotIn("t5_recipe", shared.case_wire_dict(original))
        self.assertEqual([ev._indexed_seed(options(self.root, "--task", "T5"), i) for i in range(5)], list(range(5)))
        pool = catalog(20)
        selected = set()
        for recipe, n, prefix in RECIPES:
            args = options(self.root, "--task", "T5", "--t5-recipe", recipe)
            seeds = [ev._indexed_seed(args, i) for i in range(20)]
            self.assertEqual(tuple(seeds[:4]), prefix)
            self.assertTrue(selected.isdisjoint(seeds))
            selected.update(seeds)
            self.assertEqual(eval_suite.episode_seeds("T5", "fast", 20, 0, t5_recipe=recipe), seeds)
            with patch.object(wiring, "train_registry"), patch.object(wiring, "_development_targets", return_value=pool):
                cases = [replace(original, seed=s, t5_recipe=recipe) for s in seeds]
                self.assertEqual([wiring._development_target(case) for case in cases], pool)
            self.assertTrue(all(shared.T5_CARDINALITIES[s % 5] == n for s in seeds))
            self.assertNotEqual(wiring.scene_identity(cases[0]), wiring.scene_identity(replace(cases[0], t5_recipe=None)))
            self.assertEqual(ev.cap.Case(**shared.case_wire_dict(cases[0])), cases[0])
            blocked = seeds[:2]
            regression = wiring.regression_seeds(replace(cases[0], funnel=True), seeds[:3], blocked)
            self.assertEqual(regression, seeds[2:6])

    def test_cli_defaults_and_explicit_seed_checks(self):
        for recipe, _, prefix in RECIPES:
            argv = ["train", "--out", str(self.root), "--task", "T5", "--t5-recipe", recipe]
            with patch.object(ev.cap, "train") as train, patch.object(sys, "argv", argv):
                ev.cap.main()
            args = train.call_args.args[0]
            self.assertEqual(tuple(args.seeds), prefix)
            self.assertEqual(args.validation_seeds, [25+s for s in prefix])
            self.assertEqual(ev.cap._scaled_seeds(args, 13), ev.cap.select_val_seeds("T5", 13, t5_recipe=recipe))
            for bad in (["--seeds", "2"], ["--validation-seeds", "7"], ["--task", "T3"],
                        ["--scale-profile", "stress"], ["--smoke-cpu"]):
                with patch.object(sys, "argv", argv + bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    ev.cap.main()
            with self.assertRaises(ValueError):
                ev.guard(options(self.root, "--task", "T5", "--t5-recipe", recipe,
                                 "--remote-eval-cmd", "stub", "--remote-seeds", "2"))
            with patch.dict(os.environ, DG_T5_TRAIN_RESIDUES="0"), self.assertRaises(ValueError):
                eval_funnel.task_seed_cycle("T5", [0], t5_recipe=recipe)
            with self.assertRaises(ValueError):
                ev.FrozenCase("T5", "xhand", "train", 2, "cpu", t5_recipe=recipe)

    def test_manifests_retain_the_same_cohorts_and_cannot_mix_recipes(self):
        pool = catalog(500)
        for tier in ("T0", "T1", "T2", "T3"):
            config = dict(tier=tier, epoch=2, task="T5", hands=("xhand", "shadow"))
            original = eval_funnel.build_manifest(pool, **config)
            manifests = [original]
            for recipe, n, _ in RECIPES:
                current = eval_funnel.build_manifest(pool, **config, t5_recipe=recipe)
                self.assertEqual(current.group_ids, original.group_ids)
                self.assertEqual({r["t5_recipe"] for r in current.cases}, {recipe})
                self.assertEqual({shared.T5_CARDINALITIES[r["seed"] % 5] for r in current.cases}, {n})
                if tier != "T0":
                    expected = [shared.balanced_episode_seed(2, "T5", i, t5_recipe=recipe)
                                for i in range(len(current.group_ids))]
                    self.assertEqual([r["seed"] for r in current.cases if r["hand"] == "xhand"], expected)
                self.assertTrue(current.recipe_digest)
                manifests.append(current)
            self.assertEqual(len({m.manifest_id for m in manifests}), 3)
            self.assertEqual(len({m.recipe_digest for m in manifests}), 3)

    def test_modular_schedule_carries_same_seeds_and_preserves_legacy_keys(self):
        original, *params = fixture("T5")
        historical = modular.schedule(original, *params)
        pins = asdict(original)
        pins.pop("t5_recipe")
        self.assertEqual(historical[0].run, modular.digest(["modular-v6-paired-v1", pins]))
        first = asdict(historical[0])
        first.pop("t5_recipe")
        self.assertEqual(historical[0].key, modular.digest(first))
        for recipe, n, _ in RECIPES:
            freeze = replace(original, t5_recipe=recipe)
            rows = modular.schedule(freeze, *params)
            self.assertEqual(len({row.key for row in rows}), 1500)
            self.assertNotEqual(rows[0].run, historical[0].run)
            self.assertEqual({row.bucket for row in rows}, {f"n={n}"})
            self.assertEqual([row.seed for row in rows[:1000]],
                             eval_suite.episode_seeds("T5", "full", 1000, 0, t5_recipe=recipe))
            self.assertTrue(all(row.seed == rows[row.index].seed for row in rows[1000:]))
            self.assertEqual([r.rig for r in rows], [r.rig for r in historical])
            base, split, screening, training, manifest = arguments("T5")
            path = self.root / "journal"
            with self.assertRaises(ValueError):
                operator.Operator(path, replace(base, t5_recipe=recipe), split, screening, training, manifest)
            manifest.update(shared.t5_identity(recipe))
            for pin, row in zip(manifest["scenes"], rows[:1000], strict=True):
                pin["seed"] = row.seed
            frozen = replace(base, t5_recipe=recipe, scene_manifest_sha256=modular.digest(manifest))
            if recipe == PAIR:
                service = operator.Operator(path, frozen, split, screening, training, manifest)
                self.assertEqual(service.claim().row.t5_recipe, PAIR)
                service.close()
            else:
                with self.assertRaisesRegex(ValueError, "journal"):
                    operator.Operator(path, frozen, split, screening, training, manifest)

    def test_unified_plan_freezes_nominal_cases_and_batch(self):
        for recipe, _, prefix in RECIPES:
            argv = ["benchmark", "--out", str(self.root / recipe), "--tasks", "T5", "--plan-only",
                    "--t5-recipe", recipe, "--num-episodes", "4", "--start", "0"]
            with patch.object(sys, "argv", argv):
                eval_benchmark.main()
            rows = json.loads((self.root / recipe / "plan.json").read_text())
            cases = [ev.cap.Case(**row["case"]) for row in rows]
            self.assertEqual(tuple(case.seed for case in cases), prefix)
            self.assertEqual({case.scale_profile for case in cases}, {"nominal"})
            self.assertEqual({row["t5_batch_id"] for row in rows}, {recipe + "-20261218"})

    def test_sharded_journals_reject_mislabelled_workers_and_cross_recipe_resume(self):
        args = options(self.root, "--task", "T5", "--t5-recipe", PAIR)
        assets = [a for a in catalog(100) if compute_cap_train_fold(a.group_id) == args.fold][:3]
        receipt = dict(success=False, n_targets=2, n_objects=3, **shared.t5_identity(PAIR))
        for data in (dict(success=True), dict(receipt, n_targets=3), dict(receipt, t5_batch_id="other")):
            with self.assertRaises(ValueError):
                ev.run_shard(args, assets, "frozen", lambda *_: data)
        replies = iter((dict(receipt, success=True), dict(receipt, termination="policy_error"),
                        dict(status="invalid_asset")))
        self.assertEqual(ev.run_shard(args, assets, "frozen", lambda *_: next(replies)), 3)
        report = ev.merge_shards(self.root)
        self.assertEqual(report["t5_recipe"], PAIR)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["t5_cardinality"]["n=2"]["scheduled"], 3)
        self.assertEqual(report["verified_cardinality_count"], 2)
        self.assertEqual(report["t5_difficulty_tier"]["unknown"]["scheduled"], 1)
        self.assertEqual(report["t5_cardinality"]["n=2"]["policy_failure"], 1)
        for other in (TRIPLE, None):
            args.t5_recipe = other
            with self.assertRaises(ValueError):
                ev.run_shard(args, assets, "frozen", lambda *_: receipt)
        path = self.root / "shards/shard_0000.jsonl"
        rows = path.read_text().replace('"n_targets": 2', '"n_targets": 3')
        path.write_text(rows)
        with self.assertRaisesRegex(ValueError, "cardinality"):
            ev.merge_shards(self.root)

    def test_compilation_matches_identical_legacy_mesh_and_fixed_focal_training(self):
        registry = synthetic_registry(self.root)
        pool = registry.list_assets("train")
        self.enterContext(patch.dict(os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)))
        self.enterContext(patch.object(wiring, "train_registry", return_value=registry))
        for recipe, n, prefix in RECIPES:
            for seed in prefix:
                case = ev.cap.Case("T5", "xhand", "cpu", seed, 3, True, t5_recipe=recipe, scale_profile="nominal")
                bound = wiring.bind_validation(case)
                focal = wiring.focal_asset(bound)
                args = TaskId.T5, "train", seed, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY
                trained = ev.cap.TrainCompiler(case).compile_episode(*args)
                legacy = ev.FrozenCase("T5", "xhand", "train", seed, "cpu")
                reference = ev.FrozenCompiler(legacy, focal, {}, pool).compile_episode(*args)
                tagged = ev.FrozenCompiler(replace(legacy, t5_recipe=recipe), focal, {}, pool).compile_episode(*args)
                self.assertEqual(trained, tagged)
                self.assertEqual(replace(tagged, task_metadata=reference.task_metadata), reference)
                self.assertEqual(tagged.objects[0]["asset_id"], focal.asset_id)
                self.assertEqual(tagged.target_indices, tuple(range(n)))
                self.assertEqual(tagged.protected_indices, (n,))
                self.assertEqual((tagged.hold_s, tagged.max_steps), (1., 3600))
                self.assertEqual(tagged.task_metadata["min_lift_m"], .10)
                self.assertTrue(tagged.task_metadata["require_all_targets_held"])
                self.assertEqual(tagged.task_metadata["min_targets_lifted"], n)
                self.assertEqual(bridge._target_geometry(tagged, sealed=False)["t5_recipe"], recipe)
                for change in (dict(seed_commitment="0"*64), dict(hold_s=.9), dict(protected_indices=()),
                               dict(target_indices=(0,)),
                               dict(task_metadata=dict(tagged.task_metadata, max_robot_force_n=999))):
                    with self.assertRaises(BoundaryViolationError):
                        shared.check_t5_scene(replace(tagged, **change), recipe, seed, focal.asset_id)

    def test_full_geometry_audit_accounts_for_unreadable_targets_without_selection(self):
        registry = synthetic_registry(self.root)
        self.enterContext(patch.dict(os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)))
        pool = registry.list_assets("train")
        pool[-1].metadata["urdf_relpath"] = "missing"
        for recipe, n, _ in RECIPES:
            args = options(self.root, "--task", "T5", "--t5-recipe", recipe)
            result = t5_pair_audit.audit(registry, args)
            self.assertEqual((result["scheduled"], result["compiled"], result["invalid"]), (10, 9, 1))
            self.assertEqual(sum(result["target_stratum_combinations"].values()), 9)
            self.assertGreater(result["distinct_group_combinations"], 1)
            self.assertGreaterEqual(result["geometry_quantiles"]["min_xy_aabb_gap_m"]["min"], .002 - 1e-9)
            self.assertEqual(result["n_targets"], n)
            self.assertEqual(result, t5_pair_audit.audit(registry, args))


def synthetic_registry(folder: Path) -> AssetRegistry:
    registry = AssetRegistry()
    ids = (f"g{i}" for i in range(200) if compute_cap_train_fold(f"g{i}") == 3)
    for i in range(10):
        shape = (.024 + .004 * i, .045, .025 + .007 * i)
        filename = f"{i}.urdf"
        (folder / filename).write_text(
            '<robot name="box"><link name="base"><collision><geometry>'
            f'<box size="{shape[0]} {shape[1]} {shape[2]}"/></geometry></collision></link></robot>')
        registry.register_asset(AssetEntry(f"a{i}", group_id=next(ids), split_name="train", bbox_extents_m=shape,
                                           metadata=dict(urdf_root=str(folder), urdf_relpath=filename)))
    return registry

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import eval_benchmark as benchmark
import eval_suite as suite
from eval_benchmark import cap
from embodiments import matrix


class ScheduleTests(unittest.TestCase):
    def test_budget_prefixes_and_confined_layouts(self):
        for task in suite.TASKS:
            full = suite.episode_seeds(task, "full")
            self.assertEqual(len(set(full)), 100)
            self.assertEqual(suite.episode_seeds(task, "fast"), full[:12])
            self.assertEqual(suite.episode_seeds(task, "standard"), full[:32])
            self.assertEqual(suite.episode_seeds(task, "fast", 67), full[:67])
            if task.startswith("T7"):
                self.assertEqual({seed % 3 for seed in full}, {1 if task.endswith("cabinet") else 2})
                self.assertEqual({seed % 2 for seed in full}, {0, 1})
            with self.assertRaises(ValueError):
                suite.episode_seeds(task, "fast", 0)
            with self.assertRaises(ValueError):
                suite.episode_seeds(task, "unknown", 1)

    def test_four_tier_partition_and_component_leaks(self):
        catalog = list(matrix())
        split = suite.generate_split(catalog, 42)
        self.assertEqual(split, suite.generate_split(catalog[::-1], 42))
        self.assertEqual(len(split["train"]), 330)
        self.assertEqual(sum(len(split[t]) for t in suite.TIERS), 82)
        arms, connectors, hands = map(set, zip(*(key.split("__") for key in split["train"])))
        for i, tier in enumerate(suite.TIERS):
            for item in split[tier]:
                a, c, h = item.split("__")
                self.assertEqual(a in arms, i in (0, 1))
                self.assertEqual(h in hands, i in (0, 2))
                self.assertEqual(c in connectors, i in (1, 2))
            leaked = deepcopy(split)
            leaked[tier][0], leaked["train"][0] = leaked["train"][0], leaked[tier][0]
            with self.assertRaises(ValueError):
                suite.validate_split(catalog, leaked)
        for key in catalog:
            a, c, h = key.split("__")
            if sum((a in arms, c in connectors, h in hands)) == 1:
                self.assertIn(key, split["reserved"])
        with self.assertRaises(ValueError):
            suite.generate_split(["a__c__h"])

    def test_sparse_catalog_preserves_seen_components_for_an_unseen_pair(self):
        catalog = [f"a{i}__c__h{j}" for i in range(4) for j in range(4)]
        catalog.extend(["a0__c__new", "new__c__h0", "new__new__new"])
        split = suite.generate_split(catalog)
        suite.validate_split(catalog, split)
        self.assertEqual(len(split["train"]), 15)
        self.assertEqual(split[suite.TIERS[3]], ["new__new__new"])

    def cli(self, out, *args, succeeds=True):
        result = subprocess.run([sys.executable, "-I", "-B", benchmark.__file__, "--out", out, *args],
                                capture_output=True, text=True)
        if succeeds:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out.exists())

    def test_wave_two_catalog_plans_and_reloads_without_installed_robots(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        catalog = [f"arm_{a}__{c}__hand_{h}" for a in range(13) for c in ("straight", "c1", "c2") for h in range(13)]
        path = folder / "catalog.json"
        path.write_text(json.dumps(catalog))
        args = ("--plan-only", "--tasks", "T5", "--num-episodes", "1")
        out = folder / "plan"
        self.cli(out, "--catalog", path, *args)
        split = json.loads((out / "split.json").read_text())
        suite.validate_split(catalog, split)
        self.assertEqual(suite.split_stats(split), dict(active_count=360, reserved_count=147,
                                                        train_fraction=.8, eval_fraction=.2))
        self.assertNotIn("__straight__", json.dumps(split))
        plan = json.loads((out / "plan.json").read_text())
        self.assertCountEqual([item["case"]["hand"] for item in plan], [k for t in suite.TIERS for k in split[t]])
        self.cli(folder / "reload", "--split-file", out / "split.json", *args)
        self.assertEqual(plan, json.loads((folder / "reload/plan.json").read_text()))
        self.cli(folder / "live", "--catalog", path, succeeds=False)

    def test_reserved_rigs_cannot_hide_a_four_rig_eval_split(self):
        catalog = list(matrix())
        split = suite.generate_split(catalog)
        for tier in suite.TIERS:
            split["reserved"].extend(split[tier][1:])
            split[tier] = split[tier][:1]
        with self.assertRaisesRegex(ValueError, "20%"):
            suite.validate_split(catalog, split)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "split.json"
        path.write_text(json.dumps(split))
        self.cli(folder / "plan", "--split-file", path, "--plan-only", succeeds=False)

    def test_malformed_inputs_leave_no_partial_outputs(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "input.json"
        for flag, data in (("--split-file", "[]"), ("--split-file", '{"train":null}'),
                           ("--baseline", "{"), ("--baseline", '{"rows":{}}'), ("--catalog", '[42]')):
            with self.subTest(flag=flag, data=data):
                path.write_text(data)
                args = ["--matrix"] if flag == "--baseline" else []
                self.cli(folder / "plan", *args, flag, path, "--plan-only", succeeds=False)

    def test_plan_uses_all_held_out_rigs_and_no_training_rigs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan"
            args = ["benchmark", "--out", str(out), "--matrix", "--num-episodes", "2", "--plan-only"]
            with patch.object(sys, "argv", args), patch.object(suite, "load_pinned_train_catalog") as loader:
                benchmark.main()
            loader.assert_not_called()
            plan = json.loads((out / "plan.json").read_text())
            split = json.loads((out / "split.json").read_text())
            self.assertEqual(len(plan), 820)
            self.assertEqual({row["case"]["hand"] for row in plan},
                             {hand for tier in suite.TIERS for hand in split[tier]})
            for row in plan:
                self.assertIn(row["case"]["hand"], split[row["tier"]])
                self.assertTrue(row["case"]["validation"])
                self.assertTrue(row["case"]["shared_entry"])
                self.assertEqual(row["case"], cap.case_wire_dict(cap.Case(**row["case"])))

    def test_legacy_wire_and_profiled_validation(self):
        original = cap.Case("T5", "xhand", "cpu", 0, 3, False)
        self.assertNotIn("scale_profile", cap.case_wire_dict(original))
        with self.assertRaises(ValueError):
            cap.replace(original, scale_profile="wide")
        with patch.object(sys, "argv", ["train", "--out", "unused", "--task", "T7", "--val-tier",
                                        "fast", "--scale-profile", "stress"]), patch.object(cap, "train") as train:
            cap.main()
        args = train.call_args.args[0]
        self.assertEqual(args.scale_profile, "stress")
        self.assertEqual(len(set(args.validation_seeds)), 24)
        self.assertNotIn(0, {seed % 3 for seed in args.validation_seeds})

    def test_pairs_are_matched_by_scene_and_reject_missing_and_duplicate_cases(self):
        def row(seed, success):
            return dict(task="T5", seed=seed, engine="cpu", fold=3, embodiment="xhand", scene_sha256="scene",
                        scale_profile="wide", generalization_tier="single", scale_bucket="flat",
                        aspect_bucket="flat", failure_mode="success" if success else "no_lift", success=success)

        before = [row(1, False), row(2, True), row(3, True)]
        after = [row(3, True), row(2, False), row(1, True)]
        report = benchmark.summarize(after, before)
        for field in benchmark.DIMENSIONS:
            self.assertEqual(sum(g["n"] for g in report[field].values()), 3)
        self.assertEqual(report["overall"]["wilson_ci95"], cap.wilson_ci95(2, 3))
        self.assertEqual(report["overall"]["paired"], dict(rescued=1, regressed=1, retained=1, lost=0,
                                                          union_count=3, net_gain=0))
        self.assertIn("2/3", benchmark.markdown(report))
        stats = suite.split_stats(suite.generate_split(list(matrix())))
        self.assertIn("| 412 | 92 | 80.10% | 19.90% |", benchmark.markdown(report, stats))
        for baseline in (before[:2], before + before, [dict(r, scene_sha256="other") for r in before]):
            with self.assertRaises(ValueError):
                benchmark.summarize(after, baseline)


class SceneReplayTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = suite.AssetRegistry()
        self.group = next(f"group{i}" for i in range(100) if cap.compute_cap_train_fold(f"group{i}") == 3)
        for i in range(10):
            path = self.folder / f"example{i}.urdf"
            path.write_text(f'<robot name="demo"><link name="body"><collision><geometry>'
                            f'<box size="0.0{min(9, i+3)} 0.05 0.04"/></geometry></collision></link></robot>')
            self.registry.register_asset(suite.AssetEntry(
                asset_id=f"mesh{i}", split_name="train", base_model_id="mesh0", parent_id="mesh0" if i else "",
                group_id=self.group, mass_kg=.15, metadata=dict(urdf_root=str(self.folder), urdf_relpath=path.name,
                                                               source_base_model_id="base", source_parent_id="parent")))
        suite._pool.cache_clear()
        self.addCleanup(suite._pool.cache_clear)
        self.loader = self.enterContext(patch.object(suite, "load_pinned_train_catalog", return_value=self.registry))

    def compile(self, task, seed, profile="wide"):
        case = cap.Case(task.split("_")[0], "xhand", "cpu", seed, 3, True, scale_profile=profile)
        return cap.TrainCompiler(case).compile_episode(cap.TaskId(case.task), "train", seed, cap.TRACK,
                                                       cap.ExecutionMode.FROZEN_POLICY)

    def test_selection_rejects_empty_or_unexpected_partition(self):
        with self.assertRaisesRegex(cap.BoundaryViolationError, "empty selection"):
            suite._Selection(self.registry, [])
        selection = suite._Selection(self.registry, [self.registry.get_asset("mesh0")])
        with self.assertRaisesRegex(cap.BoundaryViolationError, "unexpected partition"):
            selection.partition_view("tier0")

    def test_t5_augmented_meshes_keep_span_mass_and_ground_contact(self):
        spans = {"tiny_35mm": .035, "large_105mm": .105, "heavy": .095}
        for profile in ("wide", "stress"):
            for seed, bucket in enumerate(suite.PROFILES[profile]):
                if bucket not in spans:
                    continue
                scene = self.compile("T5", seed, profile)
                self.assertEqual(scene.task_metadata["scale_bucket"], bucket)
                for obj in scene.objects:
                    self.assertAlmostEqual(max(obj["bbox_extents_m"]), spans[bucket])
                    if bucket == "heavy":
                        self.assertAlmostEqual(obj["hidden_props"]["mass_kg"], .85)
                    bottom = obj["spawn_pose"][2] + min(v[2] for v in obj["vertices_local_m"])
                    self.assertAlmostEqual(bottom, scene.table_height_m)

    def test_real_urdf_pipeline_all_layouts_and_lineage(self):
        for task in suite.TASKS:
            buckets = set()
            for seed in suite.episode_seeds(task, "fast", 7):
                scene = self.compile(task, seed)
                buckets.add(scene.task_metadata["scale_bucket"])
                for obj in scene.objects:
                    self.assertEqual((obj["base_model_id"], obj["parent_id"], obj["split_name"], obj["group_id"]),
                                     ("base", "parent", "train", self.group))
                    self.assertGreater(min(obj["diagonal_inertia_kg_m2"]), 0)
                    self.assertNotIn(str(self.folder), json.dumps(obj))
                    if task == "T7_in_box":
                        self.assertLessEqual(math.hypot(*obj["bbox_extents_m"]), .14)
                    if task == "T7_in_cabinet":
                        self.assertLessEqual(max(obj["bbox_extents_m"][:2]), .11)
            self.assertEqual(buckets, set(suite.PROFILES["wide"]))

    def test_only_train_requested_and_unreadable_assets_skipped(self):
        original = suite._source_mesh
        calls = []

        def load(entry):
            calls.append(entry.asset_id)
            if len(calls) == 1:
                raise PermissionError("private")
            return original(entry)

        with patch.object(self.registry, "list_assets", wraps=self.registry.list_assets) as listing:
            with patch.object(suite, "_source_mesh", side_effect=load):
                scene = self.compile("T5", 12)
            listing.assert_called_once_with("train")
        self.loader.assert_called_once_with(cap.ROOT / "assets/splits/xhand_v1_spec.json")
        self.assertEqual(scene.task_metadata["unreadable"], 1)
        self.assertNotIn(calls[0], [o["asset_id"] for o in scene.objects])
        with patch.object(suite, "_source_mesh", side_effect=PermissionError("private")):
            with self.assertRaisesRegex(ValueError, "10 unreadable"):
                self.compile("T3", 12)

    def test_axis_scale_changes_geometry_inertia_mass_and_preserves_source(self):
        obj = suite._source_mesh(self.registry.get_asset("mesh1"))
        original = deepcopy(obj)
        flat = suite.augment(obj, "flat", "T5")
        self.assertEqual(suite.aspect_bucket(flat["bbox_extents_m"]), "flat")
        self.assertAlmostEqual(flat["bbox_extents_m"][2], .019)
        self.assertNotEqual(flat["mesh_pieces"], obj["mesh_pieces"])
        self.assertNotEqual(flat["diagonal_inertia_kg_m2"], obj["diagonal_inertia_kg_m2"])
        self.assertEqual(suite.augment(obj, "heavy", "T5")["hidden_props"]["mass_kg"], .85)
        self.assertEqual(obj, original)
        with self.assertRaises(cap.BoundaryViolationError):
            suite.augment(dict(obj, split_name="sealed-test"), "flat", "T5")

    def test_thin_plate_inertia_roundoff_survives_elongation(self):
        obj = dict(suite._source_mesh(self.registry.get_asset("mesh1")), bbox_extents_m=(.2, .2, .001),
                   diagonal_inertia_kg_m2=(1e-8, 1e-8, 2e-8 + 1e-12))
        scaled = suite.augment(obj, "elongated", "T5")
        inertia = scaled["diagonal_inertia_kg_m2"]
        self.assertTrue(all(type(i) is float and i > 0 for i in inertia))
        self.assertAlmostEqual(inertia[0] + inertia[1], inertia[2], delta=1e-20)
        self.assertTrue(all(type(f) is float for f in scaled["axis_factors"]))

    def test_nominal_box_seed_59_reselects_readable_meshes_without_scaling(self):
        pool = suite.stratify(self.registry.list_assets("train"), 3)
        for asset in pool[:8]:
            (self.folder / asset.metadata["urdf_relpath"]).write_text(
                '<robot name="demo"><link name="body"><collision><geometry>'
                '<box size="0.08 0.08 0.08"/></geometry></collision></link></robot>')
        (self.folder / pool[8].metadata["urdf_relpath"]).unlink()
        source = suite._source_mesh(pool[9])
        scene = self.compile("T7_in_box", 59, "nominal")
        self.assertEqual(scene.objects, self.compile("T7_in_box", 59, "nominal").objects)
        self.assertEqual(scene.task_metadata["unreadable"], 1)
        self.assertEqual(scene.task_metadata["infeasible"], 8)
        self.assertEqual(scene.task_metadata["scale_bucket"], "nominal")
        self.assertTrue(scene.objects)
        for obj in scene.objects:
            for key in ("asset_id", "group_id", "tabletop_scale", "bbox_extents_m", "vertices_local_m", "mesh_pieces"):
                self.assertEqual(obj[key], source[key])

    def test_catalog_cache_respects_urdf_root(self):
        for root in ("first", "first", "second"):
            with patch.dict(os.environ, AG_XHAND_V1_URDF_ROOT=root):
                self.compile("T5", 12)
        self.assertEqual(self.loader.call_count, 2)

    def test_box_retries_empty_bin_pool_but_propagates_other_contract_errors(self):
        compile_episode = suite.TaskCompiler.compile_episode
        attempts = []

        def empty_once(compiler, *args):
            attempts.append(args)
            if len(attempts) == 1:
                raise suite.InvalidContractError("no bin-sized objects in partition")
            return compile_episode(compiler, *args)

        with patch.object(suite.TaskCompiler, "compile_episode", empty_once):
            self.compile("T7_in_box", 59, "nominal")
        self.assertEqual(attempts, [attempts[0]] * 2)
        with patch.object(suite.TaskCompiler, "compile_episode", side_effect=suite.InvalidContractError("unrelated")) as call:
            with self.assertRaisesRegex(suite.InvalidContractError, "unrelated"):
                self.compile("T7_in_box", 59, "nominal")
            call.assert_called_once()

    def test_small_carrier_pool_visits_all_assets_and_both_profiles(self):
        ids = set()
        for seed in range(10):
            scene = self.compile("T6", seed, "stress")
            ids.add(scene.objects[0]["asset_id"])
        self.assertEqual(len(ids), 10)
        self.assertFalse(suite._fits(dict(bbox_extents_m=(.06, .06, .18)), "T7_in_cabinet", 4))
        self.assertFalse(suite._fits(dict(bbox_extents_m=(.09, .09, .09)), "T7_in_box", 2))

    def test_source_parent_cannot_straddle_groups(self):
        self.registry.register_asset(suite.AssetEntry(asset_id="conflict", split_name="train", group_id="other",
                                                      metadata={"source_parent_id": "parent"}))
        with self.assertRaises(cap.BoundaryViolationError):
            self.compile("T5", 12)

    def test_nominal_replay_is_deterministic_and_excludes_other_groups(self):
        other = suite.AssetEntry(asset_id="other", group_id=next(str(i) for i in range(10)
                                 if cap.compute_cap_train_fold(str(i)) != 3), split_name="train")
        self.registry.register_asset(other)
        scene = self.compile("T5", 10, "nominal")
        self.assertEqual(scene.objects, self.compile("T5", 10, "nominal").objects)
        self.assertEqual({o["group_id"] for o in scene.objects}, {self.group})
        self.assertEqual(scene.objects[scene.protected_indices[0]]["tabletop_scale"], 1)
        for i in scene.target_indices:
            obj = scene.objects[i]
            original = suite._source_mesh(self.registry.get_asset(obj["asset_id"]))
            self.assertAlmostEqual(obj["tabletop_scale"] * max(original["bbox_extents_m"][:2]), .040)
            self.assertAlmostEqual(max(obj["bbox_extents_m"][:2]), .040)

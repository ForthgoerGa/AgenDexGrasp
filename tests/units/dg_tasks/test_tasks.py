import hashlib
import unittest
from unittest.mock import patch

from dg_assets import AssetEntry, AssetRegistry
from dg_contracts import (
    BoundaryViolationError,
    ExecutionMode,
    InvalidContractError,
    ObservationTrack,
    TaskId,
)
from dg_records import TrustedTaskCompiler
from dg_tasks import TaskCompiler
from dg_tasks.compiler import _rotated_local_bounds


class TasksTest(unittest.TestCase):
    def setUp(self):
        self.reg = AssetRegistry().load_tier0_catalog()
        self.compiler = TaskCompiler(self.reg)

    def test_t3_clutter_override_and_unchanged_seed_defaults(self):
        for seed in (0, 1):
            args = (TaskId.T3, "tier0", seed, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
            default = self.compiler.compile_episode(*args)
            self.assertEqual(self.compiler.compile_episode(*args, clutter_tier=None), default)
            for tier, minimum, maximum in (("sparse", 4, 8), ("dense", 9, 15), ("ultra", 16, 25)):
                with self.subTest(seed=seed, tier=tier):
                    scene = self.compiler.compile_episode(*args, clutter_tier=tier)
                    self.assertTrue(minimum <= len(scene.objects) <= maximum)
                    self.assertEqual(scene.task_metadata["tier"], tier)
                    self.assertEqual(scene.task_metadata["object_count"], len(scene.objects))
                    if tier == ("dense" if seed == 0 else "ultra"):
                        self.assertEqual(scene, default)

    def test_clutter_override_rejects_other_tasks_and_unknown_tiers(self):
        for task, tier in ((TaskId.T1, "dense"), (TaskId.T3, "unknown")):
            with self.subTest(task=task, tier=tier), self.assertRaises(InvalidContractError):
                self.compiler.compile_episode(task, "tier0", 1, ObservationTrack.G1,
                                              ExecutionMode.FROZEN_POLICY, clutter_tier=tier)

    def test_protocol_and_all_tasks_compile_deterministically(self):
        self.assertIsInstance(self.compiler, TrustedTaskCompiler)
        for task_id in TaskId:
            s1 = self.compiler.compile_episode(
                task_id,
                "tier0",
                seed=42,
                track=ObservationTrack.G1,
                mode=ExecutionMode.FROZEN_POLICY,
            )
            s2 = self.compiler.compile_episode(
                task_id,
                "tier0",
                seed=42,
                track=ObservationTrack.G1,
                mode=ExecutionMode.FROZEN_POLICY,
            )
            self.assertEqual(s1, s2)
            self.assertGreaterEqual(len(s1.target_indices), 1)
            for obj in s1.objects:
                self.assertEqual(obj["split_name"], "tier0")
            if task_id == TaskId.T6:
                self.assertEqual(len(s1.embodiments), 2)
            else:
                self.assertEqual(len(s1.embodiments), 1)
        t6_even = self.compiler.compile_episode(TaskId.T6, "tier0", seed=0, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        t6_odd = self.compiler.compile_episode(TaskId.T6, "tier0", seed=1, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        self.assertEqual(t6_even.task_metadata["subtask"], "6A_handled_carriers")
        self.assertEqual(t6_odd.task_metadata["subtask"], "6B_handle_free_bodies")
        t3_dense = self.compiler.compile_episode(TaskId.T3, "tier0", seed=0, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        t3_ultra = self.compiler.compile_episode(TaskId.T3, "tier0", seed=1, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        self.assertTrue(9 <= len(t3_dense.objects) <= 15)
        self.assertTrue(16 <= len(t3_ultra.objects) <= 25)
        self.assertGreaterEqual(t3_dense.task_metadata["visible_pixels"], 16)
        self.assertGreaterEqual(t3_dense.task_metadata["visible_fraction"], 0.10)
        self.assertEqual(t3_dense.task_metadata["clutter_generation"], "random_drop")
        self.assertEqual(t3_ultra.task_metadata["clutter_generation"], "random_drop")
        drop_orders = sorted(obj["hidden_props"]["drop_order"] for obj in t3_dense.objects)
        self.assertEqual(drop_orders, list(range(len(t3_dense.objects))))
        self.assertTrue(all(obj["spawn_pose"][2] >= 0.025 for obj in t3_dense.objects))
        for obj in t3_dense.objects:
            self.assertGreaterEqual(obj["spawn_pose"][2] + _rotated_local_bounds(obj)[4], .025 - 1e-9)
        self.assertTrue(any(abs(obj["spawn_pose"][4]) > 1e-3 or abs(obj["spawn_pose"][5]) > 1e-3 for obj in t3_dense.objects))
        for seed_idx, expected_card in enumerate((2, 3, 4, 2, 3)):
            t5_s = self.compiler.compile_episode(TaskId.T5, "tier0", seed=seed_idx, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
            self.assertEqual(len(t5_s.target_indices), expected_card)
            self.assertEqual(t5_s.task_metadata["cardinality"], expected_card)
        t7 = self.compiler.compile_episode(TaskId.T7, "tier0", seed=1, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        self.assertEqual(t7.task_metadata["variant"], "multi_scene_constraints")
        self.assertEqual(t7.task_metadata["scene_type"], "shelf")
        t8 = self.compiler.compile_episode(TaskId.T8, "tier0", seed=2, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        self.assertEqual(t8.task_metadata["variant"], "cross_embodiment_transfer")
        self.assertTrue(t8.task_metadata["require_paired_initial_state"])
        t9 = self.compiler.compile_episode(TaskId.T9, "tier0", seed=2, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY)
        self.assertEqual(t9.task_metadata["variant"], "dynamic_scene_grasping")
        self.assertEqual(t9.task_metadata["dynamic_mode"], "rolling_drop")

    def test_t1_odd_seed_top_blocked_side_grasp_variant(self):
        even_scene = self.compiler.compile_episode(
            TaskId.T1,
            "tier0",
            seed=10,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
        )
        odd_scene = self.compiler.compile_episode(
            TaskId.T1,
            "tier0",
            seed=11,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
        )
        self.assertFalse(even_scene.task_metadata["top_blocked"])
        self.assertEqual(even_scene.task_metadata["variant"], "single_object")
        self.assertEqual(len(even_scene.objects), 1)

        self.assertTrue(odd_scene.task_metadata["top_blocked"])
        self.assertEqual(odd_scene.task_metadata["variant"], "top_blocked_side_grasp")
        self.assertEqual(len(odd_scene.objects), 2)
        self.assertEqual(odd_scene.protected_indices, (1,))
        target_z = odd_scene.objects[0]["spawn_pose"][2]
        blocker_z = odd_scene.objects[1]["spawn_pose"][2]
        self.assertGreater(blocker_z, target_z + 0.05)

    def test_seed_commitment_determinism_and_split_isolation(self):
        self.reg.register_asset(AssetEntry("tr_cube", name="cube", split_name="train", group_id="g_tr1"))
        self.reg.register_asset(AssetEntry("tr_cyl", name="cylinder", split_name="train", group_id="g_tr2"))
        self.reg.register_asset(AssetEntry("st_cube", name="cube", split_name="sealed-test", group_id="g_st1"))

        tr_scene = self.compiler.compile_episode(
            TaskId.T3,
            "train",
            seed=7,
            track=ObservationTrack.V_M,
            mode=ExecutionMode.SKILL_CALLING,
        )
        st_scene = self.compiler.compile_episode(
            TaskId.T3,
            "sealed-test",
            seed=7,
            track=ObservationTrack.V_M,
            mode=ExecutionMode.SKILL_CALLING,
        )
        self.assertNotEqual(tr_scene.seed_commitment, st_scene.seed_commitment)
        for obj in tr_scene.objects:
            self.assertEqual(obj["split_name"], "train")
            self.assertIn(obj["asset_id"], {"tr_cube", "tr_cyl"})
        for obj in st_scene.objects:
            self.assertEqual(obj["split_name"], "sealed-test")
            self.assertEqual(obj["asset_id"], "st_cube")

        val_scene = self.compiler.compile_episode(
            TaskId.T1,
            "val",
            seed=3,
            track=ObservationTrack.V_L,
            mode=ExecutionMode.SINGLE_TURN_CODING,
            val_groups={"g_tr2"},
        )
        self.assertEqual(val_scene.objects[0]["asset_id"], "tr_cyl")

        with self.assertRaises(InvalidContractError):
            self.compiler.compile_episode(
                TaskId.T1,
                "dev",
                seed=0,
                track=ObservationTrack.G0,
                mode=ExecutionMode.DIRECT_ACTION,
            )
        with self.assertRaises(InvalidContractError):
            self.compiler.compile_episode(
                TaskId.T1,
                "tier0",
                seed=-1,
                track=ObservationTrack.G0,
                mode=ExecutionMode.DIRECT_ACTION,
            )

        empty_reg = AssetRegistry()
        empty_reg.register_asset(AssetEntry("only_obj", split_name="tier0"))
        with self.assertRaises(BoundaryViolationError):
            TaskCompiler(empty_reg).compile_episode(
                TaskId.T1,
                "tier0",
                seed=0,
                track=ObservationTrack.G1,
                mode=ExecutionMode.FROZEN_POLICY,
            )

    def test_t3_common_spread_and_final_visibility_with_split_specific_seeds(self):
        from dg_tasks.compiler import _compute_overhead_visibility, _simulate_drop_settle

        for split in ("train", "sealed-test"):
            for name in ("cube", "cylinder"):
                key = f"{split}_{name}"
                self.reg.register_asset(AssetEntry(key, name=name, split_name=split, group_id=key))
        commitments, layouts = set(), set()
        for split in ("train", "sealed-test", "tier0"):
            args = TaskId.T3, split, 7, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
            scene = self.compiler.compile_episode(*args)
            self.assertEqual(scene, self.compiler.compile_episode(*args))
            commitments.add(scene.seed_commitment)
            layouts.add(tuple(obj["spawn_pose"] for obj in scene.objects))
            metadata = scene.task_metadata
            zone = metadata["drop_zone_xy_m"]
            self.assertEqual(zone, ((.20, -.38), (.80, .38)))
            boxes = []
            for obj in sorted(scene.objects, key=lambda o: o["hidden_props"]["drop_order"]):
                x, y, z = obj["spawn_pose"][:3]
                lx, ux, ly, uy, lz, uz = _rotated_local_bounds(obj)
                self.assertTrue(zone[0][0] <= x + lx < x + ux <= zone[1][0])
                self.assertTrue(zone[0][1] <= y + ly < y + uy <= zone[1][1])
                self.assertGreaterEqual(z + lz, scene.table_height_m + .025 - 1e-9)
                if not boxes:
                    self.assertAlmostEqual(z + lz, scene.table_height_m + .025)
                for left, right, front, back, top in boxes:
                    if x + lx < right and x + ux > left and y + ly < back and y + uy > front:
                        self.assertGreaterEqual(z + lz, top + .025 - 1e-9)
                boxes.append((x + lx, x + ux, y + ly, y + uy, z + uz))
            max_top = max(b[4] for b in boxes)
            self.assertEqual(metadata["drop_wall_height_m"], round(max(.65, max_top - scene.table_height_m + .18), 3))
            preview = _simulate_drop_settle(list(scene.objects), scene.table_height_m, zone)
            visibility = _compute_overhead_visibility(preview)
            self.assertEqual(visibility[scene.target_indices[0]],
                             (metadata["visible_pixels"], metadata["visible_fraction"]))
        self.assertEqual(len(commitments), 3)
        self.assertEqual(len(layouts), 3)

    def test_forced_target_binds_episode_and_requires_visible_last_drop(self):
        for name in ("one", "two"):
            self.reg.register_asset(AssetEntry(name, split_name="tier0", bbox_extents_m=(.04,) * 3))
        args = TaskId.T3, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
        original, first, second = [self.compiler.compile_episode(*args, forced_target_asset_id=name)
                                   for name in (None, "one", "two")]
        expected = hashlib.sha256(f"dg-seed-v1:T3:tier0:{original.split_digest}:0".encode()).hexdigest()
        self.assertEqual(original.seed_commitment, expected)
        self.assertEqual(len({original.episode_id, first.episode_id, second.episode_id}), 3)
        self.assertTrue(first.episode_id.endswith(first.seed_commitment[:12]))
        self.assertEqual(first.objects[0]["hidden_props"]["drop_order"], len(first.objects) - 1)
        self.assertGreaterEqual(first.task_metadata["visible_pixels"], 16)
        self.assertGreaterEqual(first.task_metadata["visible_fraction"], .10)
        for visibility in ((15, .10), (16, .09)):
            with patch("dg_tasks.compiler._compute_overhead_visibility", return_value=[visibility, (100, 1.)]):
                with self.assertRaisesRegex(InvalidContractError, "forced target is occluded"):
                    self.compiler.compile_episode(*args, forced_target_asset_id="one")

    def test_forced_target_is_placed_before_geometry_and_role_assignment(self):
        self.reg.register_asset(AssetEntry("pinned", split_name="tier0", bbox_extents_m=(.03, .04, .05)))
        for task in TaskId:
            for seed in (range(6) if task == TaskId.T7 else (0, 1)):
                with self.subTest(task=task, seed=seed):
                    args = task, "tier0", seed, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
                    scene = self.compiler.compile_episode(*args, forced_target_asset_id="pinned")
                    target = scene.objects[scene.target_indices[0]]
                    self.assertEqual((target["name"], target["role"], target["asset_id"]),
                                     ("target_0", "target", "pinned"))
                    self.assertEqual(target["bbox_extents_m"], (.03, .04, .05))
                    with self.assertRaises(InvalidContractError):
                        self.compiler.compile_episode(*args, forced_target_asset_id="absent")

    def test_t3_random_drop_non_overlapping_spawns_and_elongated_assets(self):
        for seed in range(10):
            scene = self.compiler.compile_episode(
                TaskId.T3,
                "tier0",
                seed=seed,
                track=ObservationTrack.G1,
                mode=ExecutionMode.FROZEN_POLICY,
            )
            self.assertEqual(scene.task_metadata["clutter_generation"], "random_drop")
            wall_h = float(scene.task_metadata["drop_wall_height_m"])
            boxes = []
            for obj in scene.objects:
                x, y, z = (float(v) for v in obj["spawn_pose"][:3])
                lx0, lx1, ly0, ly1, lz0, lz1 = _rotated_local_bounds(obj)
                self.assertLess(z + lz1 - scene.table_height_m, wall_h)
                boxes.append((x + lx0, x + lx1, y + ly0, y + ly1, z + lz0, z + lz1))
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    overlap = (
                        a[0] < b[1] and a[1] > b[0]
                        and a[2] < b[3] and a[3] > b[2]
                        and a[4] < b[5] and a[5] > b[4]
                    )
                    self.assertFalse(overlap, f"seed {seed} objects {i} and {j} overlap at spawn")

        tall_reg = AssetRegistry.load_tier0_catalog()
        tall_reg.register_asset(
            AssetEntry(
                "tall_rod",
                name="cube",
                split_name="train",
                group_id="g_tall",
                bbox_extents_m=(0.06, 0.06, 0.38),
                vertices_local_m=(),
            )
        )
        tall_reg.register_asset(
            AssetEntry(
                "wide_tray",
                name="cylinder",
                split_name="train",
                group_id="g_wide",
                bbox_extents_m=(0.34, 0.24, 0.04),
                vertices_local_m=(),
            )
        )
        tall_scene = TaskCompiler(tall_reg).compile_episode(
            TaskId.T3,
            "train",
            seed=4,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
        )
        self.assertGreaterEqual(len(tall_scene.objects), 9)

    def test_tabletop_spawns_ground_non_centered_origin_assets_on_table(self):
        def _shifted_box(dx_m: float, dy_m: float, z_lo_m: float, z_hi_m: float) -> tuple[tuple[float, float, float], ...]:
            hx, hy = dx_m * 0.5, dy_m * 0.5
            return tuple(
                (sx, sy, sz)
                for sx in (-hx, hx)
                for sy in (-hy, hy)
                for sz in (z_lo_m, z_hi_m)
            )

        reg = AssetRegistry.load_tier0_catalog()
        reg.register_asset(
            AssetEntry(
                "offset_below_origin",
                name="cube",
                split_name="train",
                group_id="g_offset_below",
                bbox_extents_m=(0.06, 0.05, 0.08),
                vertices_local_m=_shifted_box(0.06, 0.05, -0.545, -0.465),
            )
        )
        reg.register_asset(
            AssetEntry(
                "offset_above_origin",
                name="mug",
                split_name="train",
                group_id="g_offset_above",
                bbox_extents_m=(0.07, 0.06, 0.09),
                vertices_local_m=_shifted_box(0.07, 0.06, 0.21, 0.30),
            )
        )
        compiler = TaskCompiler(reg)
        cases = (
            (TaskId.T1, 0),
            (TaskId.T1, 1),
            (TaskId.T2, 2),
            (TaskId.T4, 3),
            (TaskId.T5, 10230),
            (TaskId.T5, 10231),
            (TaskId.T6, 0),
            (TaskId.T6, 1),
            (TaskId.T7, 0),
            (TaskId.T8, 2),
            (TaskId.T9, 2),
        )
        for task_id, seed in cases:
            with self.subTest(task=task_id.value, seed=seed):
                scene = compiler.compile_episode(
                    task_id,
                    "train",
                    seed=seed,
                    track=ObservationTrack.G1,
                    mode=ExecutionMode.FROZEN_POLICY,
                )
                for obj in scene.objects:
                    _, _, _, _, z0, _ = _rotated_local_bounds(obj)
                    world_z_min = float(obj["spawn_pose"][2]) + z0
                    if obj["hidden_props"].get("fixed"):
                        _, _, _, _, _, tz1 = _rotated_local_bounds(scene.objects[0])
                        expected_blocker_bottom = float(scene.objects[0]["spawn_pose"][2]) + tz1 + 0.12
                        self.assertAlmostEqual(world_z_min, expected_blocker_bottom, places=9)
                    else:
                        self.assertAlmostEqual(world_z_min, scene.table_height_m, places=9)

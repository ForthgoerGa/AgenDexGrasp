import tomllib
import unittest
from pathlib import Path

from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, InvalidContractError, ObservationTrack, TaskId
from dg_tasks import IN_CABINET_VARIANTS, TaskCompiler, build_cabinet_fixtures, in_cabinet_task_rules


class CabinetTasks(unittest.TestCase):
    def test_protocol_and_open_front(self):
        protocol = Path(__file__).resolve().parents[3] / "protocols/tasks/t7_in_cabinet.toml"
        locked = tomllib.loads(protocol.read_text())
        self.assertEqual(set(locked["variants"]), set(IN_CABINET_VARIANTS))
        for name, spec in IN_CABINET_VARIANTS.items():
            rules = in_cabinet_task_rules(name)
            self.assertEqual(rules.metadata["max_cmd_arm_vel_rad_s"], 1.0)
            self.assertEqual(rules.metadata["max_meas_arm_vel_rad_s"], 1.25)
            self.assertEqual((rules.max_steps, rules.hold_s), (3600, 1.0))
            self.assertEqual(rules.max_steps, locked["max_steps"])
            for key in ("min_clearance_m", "min_lift_m", "max_penetration_m", "max_fixture_contact_n"):
                self.assertEqual(rules.metadata[key], locked[key])
            self.assertEqual(spec.clear_height_m, locked["variants"][name]["clear_height_m"])
            panels = build_cabinet_fixtures(name)
            self.assertEqual(len(panels), 5)
            self.assertEqual(panels, rules.metadata["confined_fixtures"])
            limits = {}
            for panel in panels:
                self.assertEqual(set(panel), {"name", "center_m", "size_m", "role"})
                self.assertEqual(panel["role"], "cabinet")
                limits[panel["name"]] = [
                    (round(x - d / 2, 6), round(x + d / 2, 6))
                    for x, d in zip(panel["center_m"], panel["size_m"], strict=True)
                ]
            self.assertEqual(limits["floor"][2], (0., 0.02))
            self.assertEqual(limits["roof"][0][0], 0.46)
            self.assertEqual(limits["roof"][2][0], round(0.02 + spec.clear_height_m, 6))
            self.assertEqual(limits["back"][0], (0.80, 0.82))
            self.assertEqual(limits["left"][1][1], -0.24)
            self.assertEqual(limits["right"][1][0], 0.24)
        with self.assertRaises(InvalidContractError):
            in_cabinet_task_rules("unknown")

    def test_both_seeded_layouts_and_roles(self):
        compiler = TaskCompiler(AssetRegistry().load_tier0_catalog())
        counts = set()
        for seed in range(1, 121, 3):
            args = (TaskId.T7, "tier0", seed, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
            scene = compiler.compile_episode(*args)
            self.assertEqual(scene, compiler.compile_episode(*args))
            self.assertEqual(scene.embodiments[0].base_pose_world.xyz_m, (0., 0., -0.10))
            self.assertEqual(
                (scene.max_steps, scene.budget.max_steps, scene.budget.max_actions, scene.budget.max_wall_s),
                (3600, 3600, 600, 240.0),
            )
            self.assertEqual(scene.task_metadata["scene_type"], "shelf")
            self.assertEqual(scene.target_indices, (0,))
            x, y = scene.objects[0]["spawn_pose"][:2]
            self.assertTrue(0.55 <= x <= 0.68 and abs(y) <= 0.10)
            counts.add(len(scene.objects))
            if seed % 6 == 1:
                self.assertEqual(len(scene.objects), 1)
                self.assertEqual(scene.protected_indices, ())
            else:
                self.assertEqual((scene.forbidden_indices, scene.protected_indices), ((1,), (2,)))
                self.assertIn("distractor", {obj["role"] for obj in scene.objects})
            for obj in scene.objects:
                self.assertAlmostEqual(obj["spawn_pose"][2] + min(v[2] for v in obj["vertices_local_m"]), 0.02)
        self.assertEqual(counts, {1, 4, 5})

import itertools
import math
import random
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, InvalidContractError, ObservationTrack, TaskId
from dg_tasks import BoxGeometrySpec, IN_BOX_VARIANTS, TaskCompiler, build_box_fixtures, in_box_task_rules
from dg_tasks.compiler import _rotated_local_bounds


class InBoxTests(unittest.TestCase):
    def test_forced_target_survives_yaw_retry_and_never_falls_back(self):
        spec = BoxGeometrySpec((.34, .28, .18), (1, 1), True)
        pool = [dict(asset_id="small", bbox_extents_m=(.02, .02, .02), hidden_props={}),
                dict(asset_id="long", bbox_extents_m=(.31, .03, .03), hidden_props={}),
                dict(asset_id="large", bbox_extents_m=(.5, .5, .5), hidden_props={})]
        rng = random.Random(5)
        with patch.object(rng, "uniform", side_effect=(math.pi / 2, 0., .03)) as draw:
            target, = spec.drop_objects(pool, rng, forced_target_asset_id="long")
        self.assertEqual(draw.call_count, 3)
        self.assertEqual((target["asset_id"], target["name"]), ("long", "target_0"))
        for asset_id in ("missing", "large"):
            with self.assertRaises(InvalidContractError):
                spec.drop_objects(pool, rng, forced_target_asset_id=asset_id)

    def test_protocol_matches_geometry_and_rules(self):
        path = Path(__file__).resolve().parents[3] / "protocols/tasks/t7_in_box.toml"
        protocol = tomllib.loads(path.read_text())
        self.assertEqual(set(IN_BOX_VARIANTS), {"box_standard", "box_deep"})
        for name, spec in IN_BOX_VARIANTS.items():
            locked = protocol["variants"][name]
            rules = in_box_task_rules(name)
            self.assertEqual(rules.metadata["max_cmd_arm_vel_rad_s"], 1.0)
            self.assertEqual(rules.metadata["max_meas_arm_vel_rad_s"], 1.25)
            self.assertEqual((rules.max_steps, rules.hold_s), (3600, 1.0))
            self.assertEqual(rules.max_steps, protocol["max_steps"])
            self.assertEqual(list(spec.interior_m), locked["interior_m"])
            self.assertEqual(list(spec.object_count), locked["object_count"])
            for key in ("min_extract_z_m", "min_lift_m", "min_clearance_m"):
                self.assertEqual(rules.metadata[key], locked[key])
            for key in ("drop_settle_steps", "post_wall_settle_steps", "max_penetration_m", "max_fixture_contact_n"):
                self.assertEqual(rules.metadata[key], protocol[key])
            panels = build_box_fixtures(name)
            self.assertEqual(panels, rules.metadata["confined_fixtures"])
            self.assertEqual(len({p["name"] for p in panels}), 5)
            for panel in panels:
                self.assertEqual(set(panel), {"center_m", "size_m", "name", "role"})
                self.assertEqual(panel["role"], "box")
                self.assertEqual(min(panel["size_m"]), 0.015)
                center, size = panel["center_m"][2], panel["size_m"][2]
                if panel["name"] == "bottom":
                    self.assertEqual(center + size / 2, 0.015)
                else:
                    self.assertAlmostEqual(center - size / 2, 0.015)
                    self.assertAlmostEqual(center + size / 2, locked["rim_z_m"])
            for p, q in itertools.combinations(panels, 2):
                self.assertTrue(any(abs(a-b) >= (u+v)/2 - 1e-9 for a,b,u,v in zip(
                    p["center_m"], q["center_m"], p["size_m"], q["size_m"]
                )))
        with self.assertRaises(InvalidContractError):
            in_box_task_rules("unknown")

    def test_seeded_t7_drops_are_disjoint_and_inside_opening(self):
        compiler = TaskCompiler(AssetRegistry().load_tier0_catalog())
        for seed in range(2, 62, 3):
            args = TaskId.T7, "tier0", seed, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
            scene = compiler.compile_episode(*args)
            self.assertEqual(scene, compiler.compile_episode(*args))
            self.assertEqual(scene.task_metadata["scene_type"], "deep_box")
            variant = "box_deep" if seed % 2 else "box_standard"
            spec = IN_BOX_VARIANTS[variant]
            self.assertEqual(scene.task_metadata["variant"], variant)
            self.assertEqual(
                (scene.target_indices, scene.max_steps, scene.budget.max_steps, scene.budget.max_actions, scene.budget.max_wall_s),
                ((0,), 3600, 3600, 600, 240.0),
            )
            self.assertTrue(spec.object_count[0] <= len(scene.objects) <= spec.object_count[1])
            (x0, y0), (x1, y1) = spec.bounds_xy_m
            settled = []
            boxes = []
            for i, obj in enumerate(scene.objects):
                self.assertFalse(obj["hidden_props"]["fixed"])
                x, y, z, *quat = obj["spawn_pose"]
                self.assertAlmostEqual(math.hypot(*quat), 1.)
                a, b, c, d, e, f = _rotated_local_bounds(obj)
                self.assertTrue(x0 < x+a < x+b < x1 and y0 < y+c < y+d < y1)
                self.assertGreater(z+e, spec.thickness_m)
                if spec.wall_adjacent and i == 0:
                    self.assertLess(min(x+a-x0, x1-x-b), 0.005)
                    self.assertLess(min(y+c-y0, y1-y-d), 0.005)
                elif i == 0:
                    self.assertGreaterEqual(min(x+a-x0, x1-x-b, y+c-y0, y1-y-d), 0.025)
                support = max((top for left, right, front, back, top in settled
                               if x+a < right and x+b > left and y+c < back and y+d > front), default=0.015)
                top = support + f - e
                self.assertLessEqual(top, spec.rim_z_m)
                settled.append((x+a, x+b, y+c, y+d, top))
                boxes.append(((x+a, x+b), (y+c, y+d), (z+e, z+f)))
            for p, q in itertools.combinations(boxes, 2):
                self.assertTrue(any(b < c or d < a for (a,b), (c,d) in zip(p, q)))

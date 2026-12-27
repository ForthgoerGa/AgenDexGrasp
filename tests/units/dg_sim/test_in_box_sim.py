import itertools
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from dg_assets import AssetRegistry
from dg_contracts import InvalidContractError, Pose7D, TaskId
from dg_sim import DeterministicCpuSimBackend
from dg_sim._physx_rig import PhysxRig
from dg_sim.cpu_backend import _pose_to_mat
from test_sim import _build_scene


class InBoxSimTests(unittest.TestCase):
    def setUp(self):
        scene = _build_scene(AssetRegistry().load_tier0_catalog(), task_id=TaskId.T7)
        panels = [
            ("base", [0.48, 0., 0.0075], [0.37, 0.31, 0.015]),
            ("left", [0.3025, 0., 0.105], [0.015, 0.31, 0.18]),
            ("right", [0.6575, 0., 0.105], [0.015, 0.31, 0.18]),
            ("front", [0.48, -0.1475, 0.105], [0.34, 0.015, 0.18]),
            ("back", [0.48, 0.1475, 0.105], [0.34, 0.015, 0.18]),
        ]
        self.paths = ["/World/Fixture/" + p[0] for p in panels]
        scene.task_metadata.update(
            confined_fixtures=[dict(name=n, center_m=c, size_m=s, role="box") for n, c, s in panels],
            clutter_generation="random_drop", drop_zone_xy_m=[[0.31, -0.14], [0.65, 0.14]],
            drop_settle_steps=2, post_wall_settle_steps=1, box_rim_z_m=0.195,
        )
        self.scene = scene

    def test_cpu_settles_outside_spawns_and_records_only_target_support(self):
        sim = DeterministicCpuSimBackend()
        start = sim.cold_reset(self.scene)
        self.assertEqual(list(start.link_names[-5:]), self.paths)
        self.assertAlmostEqual(start.object_poses[0].xyz_m[2], 0.015 + 0.0275)
        for pose, obj in zip(start.object_poses, self.scene.objects):
            transform = _pose_to_mat(pose)
            for vertex in obj["vertices_local_m"]:
                x, y, z, _ = transform @ (*vertex, 1.)
                self.assertLessEqual(abs(x - 0.48), 0.170001)
                self.assertLessEqual(abs(y), 0.140001)
                self.assertGreaterEqual(z, 0.014999)
        state = sim.step(self.scene.initial_robot_q, 5)
        self.assertEqual(start.object_poses, state.object_poses)
        self.assertAlmostEqual(state.link_forces_n[-5][2], self.scene.objects[0]["hidden_props"]["mass_kg"] * 9.81)
        record = sim.export_record(self.scene, (), (), "completed")
        self.assertEqual(record.link_names, state.link_names)
        self.assertEqual(record.spawn_poses.tolist(), record.object_poses[0].tolist())

    def test_cpu_permanent_wall_blocks_target_only_below_rim(self):
        sim = DeterministicCpuSimBackend()
        sim.cold_reset(self.scene)
        sim._obj_poses[0][0, 3] = 0.332
        state = sim.step(self.scene.initial_robot_q, 1)
        self.assertAlmostEqual(state.object_poses[0].xyz_m[0], 0.31 + 0.0275)
        self.assertGreater(state.link_forces_n[-4][0], 0.)
        sim._obj_poses[0][:3, 3] = [0.332, 0., 0.3]
        state = sim.step(self.scene.initial_robot_q, 1)
        self.assertEqual(state.object_poses[0].xyz_m[0], 0.332)
        self.assertEqual(state.link_forces_n[-4][0], 0.)

    def test_physx_reset_removes_only_guides_and_reports_contacts(self):
        runtime = MagicMock()
        scene = replace(self.scene, embodiments=(), objects=(), initial_robot_q=())
        rig = PhysxRig(runtime, scene)
        with patch.object(rig, "_id", side_effect=hash), patch.object(rig, "_snapshot"):
            rig.cold_reset()
        removed = [call.args[0] for call in rig.stage.RemovePrim.call_args_list]
        self.assertEqual(removed, [f"/World/DropWall{i}" for i in range(4)])
        for path in self.paths:
            self.assertIn(path, rig.roots)
            self.assertEqual(rig.links[hash(path)], path)
        self.assertEqual(rig.physics.RigidBodyAPI.Apply.call_count, 5)
        rig.objects[13] = 0
        rig._clear_contacts()
        wall = hash(self.paths[1])
        header = SimpleNamespace(actor0=wall, actor1=13, contact_data_offset=0, num_contact_data=1)
        rig._contacts([header], [SimpleNamespace(impulse=(0.1, 0., 0.), separation=0.)])
        self.assertAlmostEqual(abs(rig.forces[wall][0]), 12.)

    def test_settled_drop_uses_rotated_extents_and_bottom_for_off_origin_cube(self):
        rig = PhysxRig(MagicMock(), self.scene)
        rig.vertices = [np.array(list(itertools.product((.01, .05), (-.02, .02), (-.02, .02))))]
        metadata = dict(box_bounds_xy_m=((.33, -.12), (.63, .12)), box_floor_z_m=.015,
                        table_bounds=(.33, .63, .12, .02))
        with patch.object(rig, "_read_object_poses") as read:
            read.return_value = (Pose7D((.323, .097, .035), (1., 0., 0., 0.)),)
            rig._validate_settled_drop(metadata)
            read.return_value = (Pose7D((.383, .097, .035), (0., 0., 0., 1.)),)
            rig._validate_settled_drop(metadata)
            read.return_value = (Pose7D((.318, .097, .035), (1., 0., 0., 0.)),)
            rig._validate_settled_drop(metadata)
            for x, y in ((.3179, .097), (.323, .1021)):
                read.return_value = (Pose7D((x, y, .035), (1., 0., 0., 0.)),)
                with self.assertRaisesRegex(InvalidContractError, "invalid settled drop: object 0 outside box"):
                    rig._validate_settled_drop(metadata)
            read.return_value = (Pose7D((.4, 0., -.001), (1., 0., 0., 0.)),)
            with self.assertRaisesRegex(InvalidContractError, "object 0 spilled"):
                rig._validate_settled_drop(metadata)
            rig.vertices = [np.empty((0, 3))]
            read.return_value = (Pose7D((.4, 0., .035), (1., 0., 0., 0.)),)
            rig._validate_settled_drop(metadata)

    def test_physx_fixture_support_channel_counts_only_target_contacts(self):
        rig = PhysxRig(MagicMock(), self.scene)
        rig.links = {1: "/World/right/palm", 2: "/World/Fixture/floor"}
        rig.robot_index = {1: 0}
        rig.robots = [MagicMock()]
        rig.hand = {1}
        rig.objects = {3: 0, 4: 1}
        poses = tuple(Pose7D.from_sequence(obj["spawn_pose"]) for obj in self.scene.objects)
        q = self.scene.initial_robot_q
        with (patch.object(rig, "_read_object_poses", return_value=poses),
              patch.object(rig, "_read_robots", return_value=(q, q, [], {}))):
            for actor, load, support in ((1, .051, 0.), (1, 10.01, 0.), (1, 20.01, 0.), (3, .051, .051), (4, 1., 0.)):
                rig._clear_contacts()
                header = SimpleNamespace(actor0=actor, actor1=2, contact_data_offset=0, num_contact_data=1)
                rig._contacts([header], [SimpleNamespace(impulse=(load / self.scene.hz, 0., 0.), separation=0.)])
                state = rig._snapshot(0)
                self.assertEqual(state.link_names, (*rig.links.values(), "/World/TargetSupport/fixture"))
                np.testing.assert_allclose(state.link_forces_n[-1], (support, 0., 0.))
                self.assertAlmostEqual(state.link_forces_n[1][0], load if actor != 4 else 0.)

    def test_settle_updates_spawn_poses_opt_in_and_shift_cap(self):
        runtime = MagicMock()
        base_obj = dict(self.scene.objects[0], spawn_pose=(0.45, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0))
        base_meta = {"settle_steps": 3, "settle_updates_spawn_poses": True, "max_settle_shift_m": 0.10}
        scene_ok = replace(
            self.scene, embodiments=(), initial_robot_q=(), objects=(base_obj,), task_metadata=dict(base_meta)
        )
        rig_ok = PhysxRig(runtime, scene_ok)
        rig_ok.max_penetration_m = 0.005
        rig_ok.max_penetration_tick = 5
        settled_ok = (Pose7D((0.45, 0.0, 0.042), (1.0, 0.0, 0.0, 0.0)),)
        with (
            patch.object(rig_ok, "_id", side_effect=hash),
            patch.object(rig_ok, "_snapshot"),
            patch.object(rig_ok, "_read_object_poses", return_value=settled_ok),
        ):
            rig_ok.cold_reset()
        self.assertIsNotNone(rig_ok.settled_spawn_poses)
        self.assertAlmostEqual(float(rig_ok.settled_spawn_poses[0, 2]), 0.042)
        self.assertEqual(rig_ok.max_penetration_m, 0.0)
        self.assertIsNone(rig_ok.max_penetration_tick)

        scene_off = replace(
            scene_ok, task_metadata={"settle_steps": 3, "settle_updates_spawn_poses": False}
        )
        rig_off = PhysxRig(runtime, scene_off)
        with (
            patch.object(rig_off, "_id", side_effect=hash),
            patch.object(rig_off, "_snapshot"),
            patch.object(rig_off, "_read_object_poses", return_value=settled_ok),
        ):
            rig_off.cold_reset()
        self.assertIsNone(rig_off.settled_spawn_poses)

        rig_cat = PhysxRig(runtime, scene_ok)
        settled_far = (Pose7D((0.90, 0.0, -0.40), (1.0, 0.0, 0.0, 0.0)),)
        with (
            patch.object(rig_cat, "_id", side_effect=hash),
            patch.object(rig_cat, "_snapshot"),
            patch.object(rig_cat, "_read_object_poses", return_value=settled_far),
            self.assertRaisesRegex(InvalidContractError, r"unstable settle shift 0\.636m exceeds 0\.100m"),
        ):
            rig_cat.cold_reset()
        self.assertIsNone(rig_cat.settled_spawn_poses)

    def test_default_settle_limit_includes_boundary_and_rejects_nonfinite_shift(self):
        obj = dict(self.scene.objects[0], spawn_pose=(0., 0., .05, 1., 0., 0., 0.))
        scene = replace(self.scene, embodiments=(), initial_robot_q=(), objects=(obj,),
                        task_metadata={"settle_steps": 1, "settle_updates_spawn_poses": True})
        for shift in (.15, .151, float("nan"), float("inf")):
            rig = PhysxRig(MagicMock(), scene)
            pose = MagicMock()
            pose.to_tuple.return_value = (shift, *obj["spawn_pose"][1:])
            with (self.subTest(shift=shift), patch.object(rig, "_id", side_effect=hash),
                  patch.object(rig, "_snapshot"), patch.object(rig, "_read_object_poses", return_value=(pose,))):
                if shift == .15:
                    rig.cold_reset()
                    self.assertEqual(rig.settled_spawn_poses[0, 0], .15)
                else:
                    with self.assertRaisesRegex(InvalidContractError, rf"unstable settle shift {shift:.3f}m exceeds 0\.150m"):
                        rig.cold_reset()

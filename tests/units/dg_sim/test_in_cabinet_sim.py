import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from dg_assets import AssetRegistry
from dg_contracts import InvalidContractError, TaskId
from dg_sim import DeterministicCpuSimBackend
from dg_sim._physx_rig import PhysxRig
from test_sim import _build_scene


class CabinetSim(unittest.TestCase):
    def setUp(self):
        base = _build_scene(AssetRegistry().load_tier0_catalog(), task_id=TaskId.T7)
        fixtures = [
            dict(name=name, center_m=center, size_m=size, role="cabinet")
            for name, center, size in (
                ("floor", [0.67, 0., 0.01], [0.38, 0.48, 0.02]),
                ("roof", [0.67, 0., 0.28], [0.38, 0.48, 0.02]),
                ("back", [0.85, 0., 0.145], [0.02, 0.44, 0.25]),
            )
        ]
        cube = dict(base.objects[0], spawn_pose=(0.64, 0., 0.1, 1., 0., 0., 0.))
        neighbor = dict(base.objects[1], spawn_pose=(0.64, -0.14, 0.1, 1., 0., 0., 0.))
        self.scene = replace(base, objects=(cube, neighbor), task_metadata={
            "confined_fixtures": fixtures, "scene_type": "shelf",
        })
        self.sim = DeterministicCpuSimBackend()

    def test_settled_support_excludes_neighbor_and_ends_at_front(self):
        state = self.sim.cold_reset(self.scene)
        self.assertAlmostEqual(state.object_poses[0].xyz_m[2], 0.0475)
        self.assertAlmostEqual(state.object_poses[1].xyz_m[2], 0.0675)
        state = self.sim.step(self.scene.initial_robot_q, 12)
        floor = state.link_names.index("/World/Fixture/floor")
        weight = self.scene.objects[0]["hidden_props"]["mass_kg"] * 9.81
        self.assertAlmostEqual(state.link_forces_n[floor][2], weight)
        self.assertLess(state.penetration_m, 1e-9)
        cube = dict(self.scene.objects[0], spawn_pose=(0.4, 0., 0.1, 1., 0., 0., 0.))
        outside = replace(self.scene, objects=(cube, self.scene.objects[1]))
        state = self.sim.cold_reset(outside)
        self.assertAlmostEqual(state.object_poses[0].xyz_m[2], 0.0275)
        self.assertEqual(state.link_forces_n[floor], (0., 0., 0.))

    def test_roof_and_back_clip_motion_and_record_forces(self):
        for name, axis, origin, limit in (("roof", 2, 0.25, 0.27), ("back", 0, 0.82, 0.84)):
            state = self.sim.cold_reset(self.scene)
            self.sim._obj_poses[0][axis, 3] = origin
            state = self.sim.step(self.scene.initial_robot_q, 1)
            self.assertAlmostEqual(state.object_poses[0].xyz_m[axis] + 0.0275, limit)
            self.assertGreater(state.penetration_m, 0.002)
            link = state.link_names.index("/World/Fixture/" + name)
            self.assertLess(state.link_forces_n[link][axis], 0.)
            record = self.sim.export_record(self.scene, (), (), "completed")
            np.testing.assert_allclose(record.link_forces_n[-1, link], state.link_forces_n[link])

    def test_physx_kinematic_material_and_registration(self):
        runtime = MagicMock()
        rig = PhysxRig(runtime, self.scene)
        rig.material = MagicMock()
        runtime.tools.sdfPathToInt.side_effect = [1, 2, 3]
        rig._build_fixtures(self.scene.task_metadata)
        self.assertEqual(rig.roots, ["/World/Fixture/" + name for name in ("floor", "roof", "back")])
        self.assertEqual(list(rig.links.values()), rig.roots)
        rigid = runtime.physics.RigidBodyAPI.Apply.return_value
        self.assertEqual(rigid.CreateKinematicEnabledAttr.call_count, 3)
        rigid.CreateKinematicEnabledAttr.assert_called_with(True)
        bind = runtime.shade.MaterialBindingAPI.Apply.return_value.Bind
        self.assertEqual(bind.call_count, 3)
        self.assertIs(bind.call_args.args[0], rig.material)

    def test_physx_fixture_impulses_from_target_and_arm(self):
        rig = PhysxRig(MagicMock(), self.scene)
        rig.links = {1: "/World/Fixture/roof", 2: "/World/Robot/palm"}
        rig.objects = {3: 0, 4: 1}
        rig.robot_index[2] = 0
        rig.arm_links.add(2)
        rig._clear_contacts()
        for actor in (2, 3, 4):
            header = SimpleNamespace(actor0=actor, actor1=1, contact_data_offset=0, num_contact_data=1)
            contact = SimpleNamespace(impulse=(0., 0., 0.1), separation=-0.003)
            rig._contacts([header], [contact])
        np.testing.assert_allclose(rig.forces[1], [0., 0., 24.])
        np.testing.assert_allclose(rig.forces[2], [0., 0., 0.])
        self.assertEqual(rig.penetration_m, 0.003)

    def test_bad_fixture_rejected(self):
        self.scene.task_metadata["confined_fixtures"][0]["size_m"][0] = -1.
        with self.assertRaises(InvalidContractError):
            self.sim.cold_reset(self.scene)

import math
import tomllib
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from dg_assets import AssetRegistry
from dg_sim import _physx_rig as physx


def joint(parent, child, kind="fixed"):
    return physx._joint(ET.fromstring(
        f'<joint name="{child}" type="{kind}"><parent link="{parent}"/><child link="{child}"/></joint>'))


class MotionContactsTest(unittest.TestCase):
    def setUp(self):
        self.scene = SimpleNamespace(hz=120., target_indices=(0,), task_metadata={}, embodiments=(None, None))
        self.runtime = MagicMock()
        self.runtime.sdf = self.runtime.Articulation = None
        self.rig = physx.PhysxRig(self.runtime, self.scene)
        self.rig.stage = MagicMock()

    def test_smooth_and_legacy_joint_attributes(self):
        path = Path(__file__).resolve().parents[3] / "protocols/safety/motion_safety_v1.toml"
        smooth = tomllib.loads(path.read_text())["drive"]
        legacy = dict(arm=dict(type="acceleration", stiffness=5000., damping=140., max_velocity_rad_s=3.14),
                      finger=dict(type="force", stiffness=5., damping=.12, armature=.00035,
                                  max_velocity_rad_s=3., effort_cap_nm=.85))
        for metadata, profile in (({}, legacy), ({"smooth_drive": False}, legacy),
                                  ({"smooth_drive": True}, smooth),
                                  ({"environment_id": "tabletop_v1", "smooth_drive": True}, legacy)):
            self.scene.task_metadata = metadata
            for part, expected in profile.items():
                with self.subTest(metadata=metadata, part=part):
                    self.runtime.reset_mock()
                    self.rig._joint_prim("/joint", joint("a", "b", "revolute"),
                                         {"a": "/a", "b": "/b"}, part == "finger")
                    drive = self.runtime.physics.DriveAPI.Apply.return_value
                    schema = self.runtime.schema.PhysxJointAPI.Apply.return_value
                    drive.CreateTypeAttr.assert_called_once_with(expected["type"])
                    drive.CreateStiffnessAttr.assert_called_once_with(math.radians(expected["stiffness"]))
                    drive.CreateDampingAttr.assert_called_once_with(math.radians(expected["damping"]))
                    schema.CreateMaxJointVelocityAttr.assert_called_once_with(
                        math.degrees(expected["max_velocity_rad_s"]))
                    if "armature" in expected:
                        schema.CreateArmatureAttr.assert_called_once_with(expected["armature"])
                    else:
                        schema.CreateArmatureAttr.assert_not_called()
                    if part == "finger":
                        drive.CreateMaxForceAttr.assert_called_once_with(expected["effort_cap_nm"])

    def test_urdf_fixed_mount_and_wrist_siblings(self):
        edges = (joint("base_link", "base_link_inertia"), joint("base_link_inertia", "adapter"),
                 joint("adapter", "wrist", "revolute"), joint("wrist", "link_eef"),
                 joint("link_eef", "camera"), joint("wrist", "palm"), joint("palm", "finger", "revolute"),
                 joint("finger", "tip"))
        joints = {j.name: j for j in reversed(edges)}
        rig = self.rig
        base = AssetRegistry.load_tier0_catalog().get_embodiment("xarm7_xhand_2camfe_right").base_pose_world
        emb = SimpleNamespace(side="right", palm_link="palm", arm_dof=1, joint_names=("wrist", "finger"),
                              joint_limits_rad=((-1., 1.),) * 2, base_pose_world=base)
        self.runtime.tools.sdfPathToInt.side_effect = iter(range(9))
        with patch.object(physx, "_robot", return_value=("base_link", joints, {})), patch.object(
                physx, "_robot_masses", return_value={}):
            rig._build_robot(1, emb, (0., 0.), (None, None))
        paths = rig.robots[0].paths
        for actors, names in ((rig.base_links, ("base_link", "base_link_inertia", "adapter")),
                              (rig.arm_links, ("wrist", "link_eef", "camera")),
                              (rig.hand, ("palm", "finger", "tip"))):
            self.assertEqual({rig.links[a] for a in actors}, {paths[n] for n in names})
        self.assertEqual(rig.robot_index, dict.fromkeys(range(9), 1))

    def prepare_contacts(self):
        rig = self.rig
        rig.links = {i: f"/World/Robot/link{i}" for i in range(1, 8)}
        rig.links.update({8: "/World/Table", 9: "/World/Fixture/floor"})
        rig.base_links = {1}
        rig.table_links = {8}
        rig.arm_links = {2, 3, 4}
        rig.hand = {5, 6, 7}
        rig.robot_index = {1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0, 7: 1}
        rig.objects = {10: 0}
        rig._clear_contacts()
        return rig

    def contact(self, a, b, *loads_n):
        header = SimpleNamespace(actor0=a, actor1=b, contact_data_offset=0, num_contact_data=len(loads_n))
        data = [SimpleNamespace(impulse=(load / self.scene.hz, 0., 0.), separation=-.003) for load in loads_n]
        self.rig._contacts([header], data)

    def test_mount_exemption_preserves_base_object_forces_and_penetration(self):
        rig = self.prepare_contacts()
        self.contact(1, 8, 100.)
        self.contact(9, 1, 100.)
        self.assertEqual((rig.penetration_m, rig.table_load_n, rig.arm_load_n), (0., 0., 0.))
        self.contact(10, 1, 7.)
        self.assertEqual(rig.penetration_m, .003)
        np.testing.assert_allclose(rig.forces[1], [7., 0., 0.])
        self.contact(2, 8, 4.)
        self.contact(9, 2, 5.)
        self.assertAlmostEqual(rig.arm_load_n, 9.)
        self.assertAlmostEqual(rig.table_load_n, 4.)

    def test_self_and_bimanual_arm_contacts_count_each_point_once(self):
        rig = self.prepare_contacts()
        for a, b in ((2, 3), (2, 4), (2, 5), (7, 2), (4, 6), (10, 2)):
            with self.subTest(a=a, b=b):
                rig._clear_contacts()
                self.contact(a, b, 4., -3.)
                self.assertAlmostEqual(rig.arm_load_n, 7.)

    def test_cross_robot_hand_contact_counts_but_same_hand_contact_does_not(self):
        rig = self.prepare_contacts()
        for _ in range(5):
            rig._clear_contacts()
            self.contact(5, 7, 150.)
            self.contact(5, 6, 80.)
            rig._record_contact_loads()
        for channel in (rig.hand_net_force_n, rig.hand_scalar_force_n):
            np.testing.assert_allclose(channel[-5:], [[150., 150.]] * 5)

    def test_opposed_loads_cancel_across_links_only_for_same_hand_net_force(self):
        rig = self.prepare_contacts()
        self.contact(5, 10, 40., -40.)
        self.contact(7, 10, 12.)
        rig._record_contact_loads()
        self.assertEqual(rig.hand_net_force_n[-1], [0., 12.])
        self.assertEqual(rig.hand_scalar_force_n[-1], [80., 12.])
        rig._clear_contacts()
        self.contact(5, 10, 40.)
        self.contact(10, 6, 40.)
        self.contact(9, 7, 8.)
        rig._record_contact_loads()
        self.assertEqual(rig.hand_net_force_n[-1], [0., 8.])
        self.assertEqual(rig.hand_scalar_force_n[-1], [80., 8.])

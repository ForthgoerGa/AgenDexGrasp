"""Synthetic checks for the dynamic grasp experiment."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dynamic_grasping.candidate4 import PROFILES, Dynamic, _velocity
from dynamic_grasping.scene import (
    Layout,
    configure,
    deck,
    environment,
    sample_layout,
    spawn,
)


class DynamicTest(unittest.TestCase):
    def setUp(self):
        self.cloud = np.random.default_rng(2).normal(0, 0.03, (8192, 3)).astype("f")
        self.policy = Dynamic({}, {}, PROFILES["XHand"])

    def test_speed_and_profiles(self):
        self.assertEqual(set(PROFILES), {"XHand", "Shadow", "Wuji"})
        for p in PROFILES.values():
            self.assertEqual(set(p), {"belt", "bowl"})
        for speed in [0.09, 0.12, 0.15]:
            centers = np.zeros((25, 3))
            centers[:, 1] = 0.21 - np.arange(25) * speed / 120
            self.assertAlmostEqual(_velocity(centers), speed)
        self.assertTrue(self.policy.ready(self.cloud, environment("belt")))

    def test_wait_for_translation_and_rotation(self):
        env = environment("bowl")
        for i in range(20):
            self.assertFalse(self.policy.ready(self.cloud + [0.001 * i, 0, 0], env))
        for i in range(20):
            self.assertFalse(
                self.policy.ready(
                    Rotation.from_euler("z", 0.05 * i).apply(self.cloud), env
                )
            )
        for _ in range(9):
            self.assertFalse(self.policy.ready(self.cloud, env))
        self.assertTrue(self.policy.ready(self.cloud, env))

    def test_support_only_and_seed(self):
        g = sample_layout(1219)
        self.assertEqual(g, sample_layout(1219))
        for kind in ["belt", "bowl"]:
            m = deck(kind, g)
            self.assertTrue(m.is_volume)
            pts = environment(kind, g)
            self.assertEqual(pts.shape, (32768, 3))
            self.assertEqual(pts.dtype, np.float32)
            self.assertTrue((pts >= m.bounds[0] - 1e-6).all())
            self.assertTrue((pts <= m.bounds[1] + 1e-6).all())
            self.assertFalse(pts.flags.writeable)

    def test_support_collision_and_spawn(self):
        corners = np.array(np.meshgrid(*[[-0.025, 0.025]] * 3)).reshape(3, -1).T
        for kind in ["belt", "bowl"]:
            g = Layout(radius=0.32, depth=0.15, width=0.40, half=0.38, speed=0.15)
            x = spawn({"h0": corners, "quat": np.array([1.0, 0.0, 0.0, 0.0])}, kind, g)
            root = ET.Element("mujoco")
            ET.SubElement(root, "compiler", angle="radian")
            assets = ET.SubElement(root, "asset")
            world = ET.SubElement(root, "worldbody")
            configure(kind, g, world, assets)
            body = ET.SubElement(
                world,
                "body",
                pos=" ".join(map(str, x["xyz"])),
                quat=" ".join(map(str, x["quat"])),
            )
            ET.SubElement(body, "freejoint")
            ET.SubElement(body, "geom", type="box", size=".025 .025 .025")
            m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            d = mj.MjData(m)
            mj.mj_forward(m, d)
            self.assertEqual(d.ncon, 0)
            mj.mj_step(m, d, nstep=25)
            self.assertGreater(d.ncon, 0)


if __name__ == "__main__":
    unittest.main()

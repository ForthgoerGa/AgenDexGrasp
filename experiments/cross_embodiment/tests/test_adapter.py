"""Synthetic contract tests. No device, simulator, asset directory or network."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from cloud_grasp import Attempt, load_robot
from cloud_grasp.robot import transform


def synthetic(directory: Path):
    model = ET.Element("robot", name="synthetic")

    def joint(name, parent, xyz, axis):
        link = ET.SubElement(model, "link", name=name)
        j = ET.SubElement(model, "joint", name=name, type="revolute")
        ET.SubElement(j, "origin", xyz=xyz)
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=name)
        ET.SubElement(j, "axis", xyz=axis)
        ET.SubElement(j, "limit", lower="-3.1", upper="3.1")
        return link

    ET.SubElement(model, "link", name="base")
    ET.SubElement(model, "link", name="palm")
    names = []
    for i, z in enumerate([0.3, 0, 0.32, 0, 0.33, 0, 0.06]):
        name = f"a{i}"
        joint(
            name, names[-1] if i else "base", f"0 0 {z}", "0 1 0" if i % 2 else "0 0 1"
        )
        names.append(name)
    for i, y in enumerate([0, 0.03, 0.01, -0.01, -0.03]):
        for j in range(3):
            pos = "0 0 .04" if j else (f"0 {y} .09" if i else ".10 0 .06")
            link = joint(
                f"f{i}_{j}",
                "palm" if not j else f"f{i}_{j - 1}",
                pos,
                "0 1 0" if i else "0 -1 0",
            )
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz="0 0 .02")
        ET.SubElement(ET.SubElement(visual, "geometry"), "box", size=".015 .015 .04")
    ET.ElementTree(model).write(directory / "example.urdf")
    config = directory / "robot.json"
    config.write_text(
        json.dumps(
            {
                "arm_urdf": "example.urdf",
                "hand_urdf": "example.urdf",
                "arm_base": "base",
                "hand_root": "palm",
                "arm_joints": names,
                "T_world_base": np.eye(4).tolist(),
                "T_link7_palm": np.eye(4).tolist(),
            }
        )
    )
    return load_robot(config)


class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.robot = synthetic(Path(folder))
        cls.q = np.r_[[0, 0.4, 0.1, 1.6, 0.1, 0.95, 0], np.zeros(15)]
        x, y = np.mgrid[-0.12:0.12:20j, -0.12:0.12:20j].reshape(2, -1)
        cls.env = np.column_stack([x + 0.48, y, 0 * x])
        rng = np.random.default_rng(30)
        sphere = rng.normal(size=(512, 3))
        cls.xyz = sphere / np.linalg.norm(sphere, axis=1)[:, None] * [
            0.04,
            0.03,
            0.04,
        ] + [0.48, 0, 0.04]

    def attempt(self):
        return Attempt(self.robot, "shared", self.robot.names)

    def test_full_ordered_episode_in_shared_and_legacy_profiles(self):
        for profile in ("shared", "a063", "wuji"):
            with self.subTest(profile=profile):
                attempt = Attempt(self.robot, profile, self.robot.names[::-1])
                q = self.q[::-1]
                for tick in range(481):
                    q = attempt.step(tick, self.xyz, self.env, q)
                    if tick == 0:
                        np.testing.assert_allclose(q, self.q[::-1])
                self.assertTrue(np.isfinite(q).all())
                self.assertGreater(np.linalg.norm(q[:-7]), 0.1)
                self.assertEqual(
                    attempt.controller.profile, "p0" if profile == "wuji" else None
                )
                with self.assertRaises(ValueError):
                    attempt.step(481, self.xyz, self.env, q)

    def test_duplicate_names_and_bad_transform(self):
        with self.assertRaises(ValueError):
            Attempt(self.robot, "shared", self.robot.names[:-1] + self.robot.names[:1])
        with self.assertRaises(ValueError):
            transform(np.diag([-1, 1, 1, 1]), "reflection")

    def test_invalid_observations_invalidate_attempt(self):
        for xyz, env, q in [
            (self.xyz * np.nan, self.env, self.q),
            (self.xyz, self.env + 2, self.q),
            (self.xyz[:15], self.env, self.q),
            (self.xyz * 0.1 + [0.43, 0, 0], self.env, self.q),
            (self.xyz, self.env, self.q + 10),
            (self.xyz, self.env, self.q + 0.2),
        ]:
            attempt = self.attempt()
            with self.assertRaises(ValueError):
                attempt.step(0, xyz, env, q)
            with self.assertRaises(ValueError):
                attempt.step(0, self.xyz, self.env, self.q)

    def test_out_of_order_rejected(self):
        with self.assertRaises(ValueError):
            self.attempt().step(1, self.xyz, self.env, self.q)

    def test_unreachable_target_has_no_fallback_action(self):
        with self.assertRaises(RuntimeError):
            self.attempt().step(0, self.xyz + [4, 0, 0], self.env + [4, 0, 0], self.q)

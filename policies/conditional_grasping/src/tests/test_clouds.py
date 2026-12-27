"""Regression checks for the full-surface observation and profile contracts."""

import unittest
import numpy as np
import trimesh as tm

from cloud_grasp.clouds import bench, environment_pc, sample_object, world_object
from cloud_grasp.profiles import program, read
from cotrain import CELLS, proposals
from simulation.criterion import consecutive


class TestClouds(unittest.TestCase):
    def test_persistent_world_samples(self):
        mesh = tm.creation.box((0.04, 0.06, 0.08))
        pc = sample_object(mesh, 9)
        self.assertEqual(pc.shape, (8192, 3))
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        xyz = world_object(pc, r.ravel(), [0.4, 0.0, 0.05])
        self.assertEqual(xyz.dtype, np.float32)
        np.testing.assert_allclose(
            xyz - [0.4, 0.0, 0.05],
            np.column_stack((-pc[:, 1], pc[:, 0], pc[:, 2])),
            atol=3e-8,
        )
        np.testing.assert_array_equal(pc, sample_object(mesh, 9))

    def test_wall_appends_surface_with_same_table(self):
        table = environment_pc(bench("Table"))
        wall = environment_pc(bench("Wall"))
        self.assertEqual(wall.shape, (65536, 3))
        np.testing.assert_array_equal(table, wall[:32768])
        np.testing.assert_allclose(table[:, 2].min(), -0.045)
        self.assertEqual(table[:, 2].max(), 0)
        self.assertGreater(wall[:, 2].max(), 0.8)

    def test_frozen_choices(self):
        self.assertIn(program(), proposals())
        choices = read("few.json")
        self.assertEqual(len(choices), 56)
        self.assertFalse(set(CELLS).intersection(choices))
        for key in choices:
            self.assertEqual(program("shared", key), program())
            self.assertIn("preview", program("few", key))
        with self.assertRaises(KeyError):
            program("few", CELLS[0])

    def test_contact_and_height_must_coincide(self):
        self.assertEqual(consecutive(120, 0.1, True), 121)
        self.assertEqual(consecutive(120, 0.1, False), 0)
        self.assertEqual(consecutive(120, 0.099, True), 0)

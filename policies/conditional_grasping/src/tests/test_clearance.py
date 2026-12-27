import unittest
from itertools import product

import numpy as np

from cloud_grasp.clearance import clearance


class TestClearance(unittest.TestCase):
    def test_oversize_flat_object_depends_on_direction(self):
        box = np.array(list(product([0.0, 0.24], [0.0, 0.24], [0.0, 0.035])))
        self.assertEqual(clearance(box, 0.0, [0, 0, -1], 0.16)[0], "too_wide")
        self.assertIsNone(clearance(box, 0.0, [1, 0, -0.05], 0.16)[0])
        self.assertIsNone(clearance(box, 0.0, [0, 0, -1], 0.26)[0])

    def test_table_height_and_rigid_frame_translation(self):
        box = np.array(list(product([0.0, 0.08], [0.0, 0.07], [0.0, 0.003])))
        self.assertEqual(
            clearance(box + 0.6, 0.6, [1, 0, -0.001], 0.16)[0], "below_pad"
        )
        self.assertIsNone(clearance(box, 0.0, [0, 0, -1], 0.16)[0])

    def test_long_thin_shape_can_use_wrist_roll(self):
        box = np.array(list(product([0.0, 0.32], [0.0, 0.04], [0.0, 0.08])))
        self.assertIsNone(clearance(box, 0.0, [0, 0, -1], 0.14)[0])
        with self.assertRaises(ValueError):
            clearance(box, 0.0, [1, 0, 0], 0.14)

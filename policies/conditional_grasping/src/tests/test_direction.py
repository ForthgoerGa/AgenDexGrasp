"""Independent checks on directional planning and measured success."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from cloud_grasp.direction import CELLS, align, conditioned, downward
from simulation.alignment import GRIP, Alignment
from simulation.criterion import SAMPLES


class TestDirection(unittest.TestCase):
    def test_invalid_or_non_descending(self):
        for value in (
            [0, 0, 0],
            [1, 2, 0],
            [0, 0, 1],
            [0, -1],
            [np.nan, 0, -1],
            [0, 0, -np.inf],
            [[0, 0, -1]],
        ):
            with self.assertRaises(ValueError):
                downward(value)
        np.testing.assert_allclose(downward([3, 0, -4]), [0.6, 0, -0.8])
        with self.assertRaises(ValueError):
            conditioned("XHand.xArm7.Table.Parallel", [0, 0, -1])

    def test_all_fitted_rotations_preserve_the_cone(self):
        p = np.array([[0.0, 0.0, 0.14]])
        r = np.array([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]])
        hand = {
            "poses": {False: (None, None, np.array([0.08, 0.0, 0.09]))},
            "paths": {False: np.zeros((20, 5, 3))},
        }
        for cell in CELLS:
            for d in ([0, 0, -1], [1, 0, -0.001], [0, -2, -1]):
                cfg = conditioned(cell, d)
                for opt in [cfg["alignment"], *cfg["alternatives"]]:
                    c = SimpleNamespace(
                        cfg=dict(cfg, alignment=opt), h=0.06, floor=0.0, hand=hand
                    )
                    _, frame, _, _, _ = align(
                        c, p, r, p + [0.0, 0.0, 0.089], np.zeros(1), None
                    )
                    self.assertAlmostEqual(np.linalg.det(frame[0]), 1.0)
                    self.assertGreater(
                        frame[0, :, 0] @ downward(d), math.cos(math.radians(15))
                    )

    def test_side_search_is_limited_to_steep_tilts(self):
        for cell in CELLS:
            for degrees, active in [(0, False), (54, False), (76, True), (89, True)]:
                a = math.radians(degrees)
                cfg = conditioned(cell, [-math.sin(a), 0, -math.cos(a)])
                self.assertEqual(
                    any(o.get("multistart") for o in cfg["alternatives"]), active
                )

    def test_strict_grip_and_continuous_hold(self):
        d = downward([0, 0, -1])
        boundary = np.array([math.sin(math.pi / 12), 0.0, -math.cos(math.pi / 12)])
        for grip, gap, expected in (
            (d, None, True),
            (boundary, None, False),
            (-d, None, False),
            (d, boundary, False),
            (d, False, False),
        ):
            metric = Alignment(d)
            metric.update(GRIP, grip, False)
            for i in range(SAMPLES):
                normal = boundary if gap is boundary and i == 20 else d
                metric.update(340 + i, normal, not (gap is False and i == 20))
                if i == SAMPLES - 2:
                    self.assertFalse(metric.result(i + 1, True)["success"])
            self.assertEqual(metric.result(SAMPLES, True)["success"], expected)

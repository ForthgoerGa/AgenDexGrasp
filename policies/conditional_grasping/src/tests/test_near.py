import unittest

import numpy as np

from cloud_grasp.near import pair, require_near


class NearTests(unittest.TestCase):
    def test_offset_base_and_reflection_preserve_tilt(self):
        base = np.eye(4)
        base[:2, 3] = [1.0, 3.0]
        cloud = np.tile([1.0, 2.0, 0.03], (40, 1))
        near, far = pair([1, 2, -3], base, cloud)
        np.testing.assert_allclose(near, np.array([1.0, -2.0, -3.0]) / np.sqrt(14))
        self.assertEqual(near[2], far[2])
        require_near(near, base, cloud)
        with self.assertRaises(ValueError):
            require_near(far, base, cloud)
        require_near([0, 0, -1], base, cloud)
        require_near([1, 0, -1], base, cloud)

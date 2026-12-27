import unittest
from types import SimpleNamespace

import numpy as np

from cloud_grasp.direction import CELLS
from cloud_grasp.feedback import respond
from cloud_grasp.robust_search import from_cloud


class TestFeedback(unittest.TestCase):
    def test_side_depends_on_object_location(self):
        c = CELLS[1]
        menu = {c: {"low": {"0": {"tag": "near"}, "1": {"tag": "far"}}}}
        for x, expected in [(0.5, "near"), (-0.5, "far")]:
            cfg = from_cloud(
                c, [0.4, 0.0, -1.0], menu, np.eye(4), np.array([[x, 0.0, 0.04]])
            )
            self.assertEqual(cfg["robust_search"]["tag"], expected)

    def test_motion_reschedules_once_and_keeps_lift(self):
        init = np.zeros((481, 2))
        init[:, 0] = np.minimum(np.arange(481) / 189, 1.0)
        init[:, 1] = np.clip((np.arange(481) - 199) / 48, 0, 1)
        c = SimpleNamespace(
            cmd=init.copy(),
            mix=None,
            n=1,
            grip=265,
            ref=np.zeros(3),
            feedback={"trigger_mm": 7, "brake": True, "lead": 12, "track": []},
        )
        respond(c, 162, np.array([[0.005, 0, 0]]))
        np.testing.assert_array_equal(init, c.cmd)
        respond(c, 165, np.array([[0.010, 0, 0]]))
        self.assertLess(c.cmd[181, 0], init[181, 0])
        self.assertGreater(c.cmd[215, 1], init[215, 1])
        np.testing.assert_array_equal(c.cmd[265:], init[265:])
        copy = c.cmd.copy()
        respond(c, 168, np.array([[0.013, 0, 0]]))
        np.testing.assert_array_equal(copy, c.cmd)

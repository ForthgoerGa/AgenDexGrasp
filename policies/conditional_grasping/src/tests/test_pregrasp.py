"""Motion and fallback invariants for full-approach previews."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cloud_grasp.direction import CELLS
from cloud_grasp.pregrasp import approaches, refine, reshape
from cloud_grasp.profiles import read
from cloud_grasp.robust_search import configure, from_cloud


class LinearArm:
    def fk(self, q):
        xyz = np.atleast_2d(q)
        return xyz, np.eye(3)[None], None, np.repeat(xyz[:, None], 2, axis=1)

    def ik(self, seed, targets, rot, iterations):
        return targets

    def check(self, joints, targets, rot):
        return np.linalg.norm(joints - targets, axis=1), None


class TestApproach(unittest.TestCase):
    def setUp(self):
        cmd = np.tile([0.38, 0.0, 0.18, 0.35, 0.25], (481, 1))
        cmd[0, :3] = [0.23, 0.0, 0.4]
        cmd[265:, -2:] = 1
        self.plan = SimpleNamespace(
            cmd=cmd,
            mix=cmd[:, 3:].copy(),
            n=3,
            grip=265,
            applied=np.zeros(3),
            open=cmd[145, 3:],
            closed=cmd[265, 3:],
            hand={
                "flex": [[0]],
                "thumb": [1],
                "limits": np.array([[0.0, 0.0], [1.0, 1.0]]),
            },
            arm=LinearArm(),
            floor=0.0,
            original_cfg={},
            ok=True,
        )
        self.settings = {"paths": [[50, 0, 20, 8, 0.5, 0.2]], "hands": [[0.8, 0.2]]}

    def test_retract_then_insert_with_bounded_hand_and_unchanged_lift(self):
        before = self.plan.cmd.copy()
        (trial,) = approaches(self.plan, self.settings)
        np.testing.assert_allclose(trial.cmd[160, :3], [0.33, 0.0, 0.20])
        self.assertLess(trial.cmd[160, 3], self.plan.open[0])
        self.assertTrue((trial.cmd[:, 3:] >= 0).all())
        np.testing.assert_array_equal(trial.mix, trial.cmd[:, 3:])
        np.testing.assert_array_equal(trial.cmd[265:], before[265:])
        np.testing.assert_array_equal(self.plan.cmd, before)

    def test_bad_waypoint_and_failed_preview_leave_plan_intact(self):
        before = self.plan.cmd.copy()
        self.settings["paths"][0][2] = -120
        self.assertEqual(list(approaches(self.plan, self.settings)), [])
        with patch("cloud_grasp.pregrasp.score", return_value=-1.0):
            refine(self.plan, None, [], [], self.settings)
        np.testing.assert_array_equal(self.plan.cmd, before)

    def test_finger_only_preserves_arm_and_does_not_alias_mix(self):
        trial = reshape(self.plan, 0.9, 0.6)
        np.testing.assert_array_equal(trial.cmd[:, :3], self.plan.cmd[:, :3])
        self.assertFalse(np.shares_memory(trial.mix, self.plan.mix))
        self.assertEqual(trial.cmd[160, 4], 0)

    def test_three_hand_replay_matches_simulation_and_rejects_far_side(self):
        profiles = read("pregrasp.json")
        for cell in CELLS:
            for d in [[1.0, 0.0, -0.1], [1.0, 0.0, -0.5], [0.0, 0.0, -1.0]]:
                direct = configure(cell, d, profiles)
                routed = from_cloud(
                    cell, d, profiles, np.eye(4), np.array([[0.4, 0.0, 0.0]])
                )
                self.assertEqual(direct["robust_search"], routed["robust_search"])
                self.assertEqual("pregrasp" in routed["robust_search"], d[0] > 0)
            with self.assertRaises(ValueError):
                from_cloud(
                    cell,
                    [-1.0, 0.0, -0.1],
                    profiles,
                    np.eye(4),
                    np.array([[0.4, 0.0, 0.0]]),
                )

    def test_initial_detour_preserves_home_grasp_and_lift(self):
        from cloud_grasp.initial_lift import detour
        self.plan.cmd[:106,:3] = np.linspace(self.plan.cmd[0,:3], self.plan.cmd[105,:3],106)
        before = self.plan.cmd.copy()
        diag = dict(early_fingers=52,early_thumb=None)
        for h in ("XHand","Shadow","Wuji"):
            trial = detour(self.plan,h,diag)
            np.testing.assert_array_equal(trial.cmd[0],before[0])
            np.testing.assert_array_equal(trial.cmd[105:],before[105:])
            self.assertGreater(trial.cmd[52,2],before[52,2]+.06)
            np.testing.assert_array_equal(self.plan.cmd,before)

    def test_initial_detour_rejects_low_wrist(self):
        from cloud_grasp.initial_lift import detour
        self.plan.floor = .16
        self.plan.cmd[:106,:3] = np.linspace(self.plan.cmd[0,:3], self.plan.cmd[105,:3],106)
        self.assertIsNone(detour(self.plan,"Shadow",dict(early_fingers=48,early_thumb=None)))

    def test_squeeze_preserves_arm_and_early_pose_and_caps_finger_targets(self):
        from cloud_grasp.thin_pinch import squeeze
        self.plan.tune = {}
        self.plan.cmd[245:,3:] = .92
        self.plan.closed = np.ones(2)
        old = self.plan.cmd.copy()
        for hand in ("XHand","Shadow","Wuji"):
            trial = squeeze(self.plan,hand)
            np.testing.assert_array_equal(trial.cmd[:246],old[:246])
            np.testing.assert_array_equal(trial.cmd[:,:3],old[:,:3])
            self.assertTrue(np.all(trial.cmd[280,3:] > old[280,3:]))
            self.assertLessEqual(trial.cmd[:,3:].max(),1.)
            np.testing.assert_array_equal(self.plan.cmd,old)
            self.assertEqual(self.plan.tune,{})

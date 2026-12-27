"""Deterministic controller checks independent of the rollout engine."""

import unittest

import numpy as np
from cloud_grasp.policy import Controller


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.c = Controller.__new__(Controller)
        self.c.fit = {}
        self.c.h = 0.03
        self.c.n = 2
        self.c.start = 199
        self.c.grip = 265

    def test_surface_normal_ranking_and_symmetric_entry(self):
        paths = np.zeros((20, 2, 3))
        paths[:, 0, 0] = -0.04
        paths[:, 1, 0] = 0.04
        self.c.hand = {"paths": {True: paths}}
        uv = (
            np.array(np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))).reshape(2, -1).T
            * 0.001
        )
        plane = np.column_stack([np.zeros(len(uv)), uv])
        points = np.vstack(
            [
                plane + [-0.04, 0, 0],
                plane + [0.04, 0, 0],
                plane + [-0.04, 1, 0],
                plane[:, ::-1] + [0.04, 1, 0],
                plane + [-0.04, 2, 0],
            ]
        )
        p = np.zeros((6, 3))
        p[:, 1] = [0, 0, 1, 1, 2, 2]
        r = np.tile(np.eye(3), (6, 1, 1))
        score = self.c.cones(points, p, r)
        np.testing.assert_equal(score[::2], score[1::2])
        self.assertLess(score[0], score[2])
        self.assertLess(score[2], score[4])
        np.testing.assert_allclose(score, self.c.cones(points[::-1], p, r), atol=1e-10)

    def test_stagger_uses_final_hand_target_and_preserves_arm(self):
        c = self.c
        c.open = np.array([0.1, 0.2, 0.3])
        c.hand = {"thumb": np.array([1])}
        c.cmd = np.arange(481 * 5, dtype=float).reshape(-1, 5)
        target = np.array([0.8, -0.45, 1.0])
        c.cmd[c.grip, c.n :] = target
        old = c.cmd.copy()
        c.stagger()
        np.testing.assert_equal(c.cmd[:, : c.n], old[:, : c.n])
        np.testing.assert_equal(c.cmd[: c.start], old[: c.start])
        np.testing.assert_equal(c.cmd[c.grip + 1 :], old[c.grip + 1 :])
        x = c.cmd[c.start : c.grip + 1, c.n :]
        np.testing.assert_allclose(x[6], c.open)
        np.testing.assert_allclose(x[10, 1], c.open[1])
        self.assertGreater(x[10, 0], c.open[0])
        np.testing.assert_allclose(x[42], target)
        self.assertTrue(np.all(np.diff(x, axis=0) * (target - c.open) >= 0))

    def test_corrected_drift_and_unreachable_drift_ignored(self):
        c = self.c
        c.ref = np.zeros(3)
        c.applied = np.array([0.012, 0, 0])
        c.corrected = False
        for dx in [0.013, 0.120]:
            c.correct(222, np.array([[dx, 0.0, 0.0]]), True)
        self.assertFalse(c.corrected)

    def test_side_support_rejects_squat_and_missing_center(self):
        c = self.c
        c.h = 0.10
        c.floor = 0.0
        c.narrow = 0.06
        z = np.linspace(0, 0.10, 30)
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        points = np.array(
            [[0.03 * np.cos(t), 0.03 * np.sin(t), h] for t in a for h in z]
        )
        self.assertTrue(c.supports_tilt(points))
        self.assertFalse(c.supports_tilt(points[abs(points[:, 2] - 0.05) > 0.018]))
        c.narrow = 0.12
        self.assertFalse(c.supports_tilt(points))

    def test_opposite_rolls_preserve_contact_frame_and_enter_from_wrist_side(self):
        c = self.c
        c.floor = 0.0
        c.h = 0.1
        c.cfg = {"diversity": 0.24}
        c.hand = {
            "paths": {False: np.zeros((20, 5, 3))},
            "poses": {False: (None, None, np.array([0.03, 0, -0.06]), 0)},
        }
        p = np.array([[0.0, 0.0, 0.12]] * 2)
        r = np.tile(np.eye(3), (2, 1, 1))
        info = np.array([[0.06, 0.07, 0.0, 0.12]] * 2)
        target, frame, pre, _, _, elev, roll = c.side_options(
            np.array([[0.0, 0.0, 0.0]]), p, r, np.ones(2), info, [58], 0.52, 0.20
        )[0]
        np.testing.assert_allclose(np.linalg.det(frame), 1.0)
        np.testing.assert_allclose(
            (target + frame @ c.hand["poses"][False][2])[:, 2], 0.052
        )
        np.testing.assert_allclose(np.linalg.norm(pre - target, axis=1), 0.089)
        np.testing.assert_allclose(np.rad2deg(np.arcsin(frame[:, 2, 1])), roll)
        self.assertTrue(np.all((pre - target)[:, 1] * roll < 0))
        self.assertTrue(np.all(elev < 15))


class TestPower(unittest.TestCase):
    def test_wrap_preserves_approach_arm_and_limits(self):
        c = Controller.__new__(Controller)
        c.fit = {}
        c.n = 2
        c.start = 199
        c.h = 0.06
        c.open = np.zeros(3)
        c.closed = np.array([0.5, 0.5, 0.5])
        c.cmd = np.zeros((481, 5))
        c.cmd[:, 2:] = c.closed
        c.hand = {
            "thumb": np.array([0]),
            "flex": [np.array([1, 2])],
            "limits": np.array([np.zeros(3), np.ones(3)]),
            "wrap_targets": {False: np.array([0.7])},
            "shape": lambda t, a, b: np.array([t[0], a, b]),
        }
        before = c.cmd.copy()
        c.envelop()
        np.testing.assert_equal(c.cmd[:, :2], before[:, :2])
        np.testing.assert_equal(c.cmd[:216], before[:216])
        self.assertGreater(c.cmd[220, 4], c.cmd[220, 3])
        self.assertTrue((c.cmd[:, 2:] <= 1).all())
        np.testing.assert_allclose(c.cmd[-1, 2:], [0.7, 1, 1])

    def test_measured_joint_tracking_bound(self):
        c = Controller.__new__(Controller)
        c.n = 2
        c.start = 199
        c.power = c.ok = True
        c.cmd = np.tile([0.3, -0.4, 0.7, 0.6, -0.5], (481, 1))
        c.hand = {"limits": np.array([np.full(3, -1.0), np.ones(3)])}
        action = c.step(310, None, None, np.array([0.1, 0.1, 0.2, 0.58, -0.2]))
        np.testing.assert_allclose(action, [0.3, -0.4, 0.31, 0.6, -0.31])
        np.testing.assert_equal(c.cmd[310], [0.3, -0.4, 0.7, 0.6, -0.5])


class TestAdaptive(unittest.TestCase):
    def setUp(self):
        c = self.c = Controller.__new__(Controller)
        self.c.fit = {}
        c.cfg = {
            "adaptive": {
                "draw": 0.0,
                "transition": 0.1,
                "relief": 0.5,
                "support": 0.4,
                "cap": 0.15,
                "start": 0.5,
                "band": 0.5,
            }
        }
        c.hand = {
            "aperture": {False: 0.07},
            "scale": 1.0,
            "draw": {False: 0.009},
            "limits": np.array([[-1.0, -1.0], [1.0, 1.0]]),
        }
        c.info = [0.12]
        c.h = 0.08
        c.start = c.n = 1
        c.mix = np.tile([0.2, 0.4], (60, 1))
        c.cmd = np.tile([0.5, 0.9, -0.9], (60, 1))
        c.gain = c.initial_gain = 1.0
        c.ref = c.applied = np.zeros(3)

    def test_relative_span_and_thumb_reach(self):
        c = self.c
        self.assertEqual(c.preference(), 1.0)
        c.info = [0.05]
        self.assertTrue(0 < c.preference() < 1)
        c.info = [0.01]
        self.assertLess(c.preference(), 0.3)
        c.info = [0.12]
        c.hand["draw"][False] = 0.0
        self.assertLess(c.preference(), 0.3)

    def test_blending_keeps_arm_command_and_reaches_endpoints(self):
        c = self.c
        for gain in (0.0, 0.25, 1.0):
            c.gain = c.initial_gain = gain
            a = c.hybrid(41, np.zeros(2))
            self.assertEqual(a[0], 0.5)
            np.testing.assert_allclose(
                a[1:],
                (1 - gain) * np.array([0.15, 0.15]) + gain * np.array([0.11, -0.11]),
            )

    def test_push_or_obstruction_relaxes_only_future_closure(self):
        c = self.c
        c.adapt(np.zeros((4, 3)), c.mix[24], 24)
        self.assertEqual(c.gain, 1.0)
        for pts, q in [
            (np.ones((2, 3)) * 0.025, c.mix[24]),
            (np.zeros((2, 3)), np.zeros(2)),
        ]:
            c.adapt(pts, q, 24)
            self.assertEqual(c.gain, 0.5)
            np.testing.assert_allclose(c.hybrid(24, np.zeros(2)), [0.5, 0.11, -0.11])
            np.testing.assert_allclose(c.hybrid(36, np.zeros(2)), [0.5, 0.13, 0.02])


class TestSupportPlane(unittest.TestCase):
    def test_resists_slab_underside_and_high_clutter(self):
        from cloud_grasp.policy import support_plane

        for n in (95, 100, 105):
            self.assertEqual(
                support_plane(
                    np.repeat([-0.045, 0.0], 100), np.r_[np.full(99, -0.002), 0.025]
                ),
                0.0,
            )
            z = np.repeat([-0.045, 0.0, 0.1], [n, 100, 15])
            self.assertEqual(support_plane(z, np.linspace(-0.002, 0.04, 100)), 0.0)
            self.assertAlmostEqual(
                support_plane(z + 0.08, np.linspace(0.078, 0.12, 100)), 0.08
            )


class TestRobustClosure(unittest.TestCase):
    def test_wrist_motion_and_relative_slip(self):
        class Wrist:
            def fk(self, q):
                return q[None, :], np.eye(3)[None]

        c = Controller.__new__(Controller)
        c.grip = 265
        c.n = 3
        c.arm = Wrist()
        c.tune = {"slip": 0.08}
        c.slip = c.extra = 0.0
        for t in range(265, 278):
            wrist = np.array([0.4, 0.1, (t - 265) * 0.001])
            pts = wrist + np.array([[0.0, 0.01, -0.01], [0.01, -0.01, 0.01]])
            c.recover(t, pts, wrist)
            self.assertEqual(c.extra, 0.0)
        c.recover(283, pts - [0.0, 0.0, 0.012], wrist)
        self.assertAlmostEqual(c.extra, 0.003)
        c.recover(289, pts - [0.0, 0.0, 0.05], wrist)
        self.assertAlmostEqual(c.extra, 0.0)

    def test_perturbation_cost_for_parallel_entry_signs(self):
        c = Controller.__new__(Controller)
        c.h = 0.03
        rng = np.random.default_rng(42)
        c.hand = {"paths": {True: rng.normal(0, 0.02, (20, 5, 3))}}
        points = rng.normal(0, 0.03, (350, 3))
        p = np.repeat(rng.normal(0, 0.02, (8, 3)), 2, axis=0)
        r = np.tile(np.eye(3), (16, 1, 1))
        before = p.copy()
        cost = c.robust_cost(points, p, r)
        self.assertEqual(cost.shape, (16,))
        self.assertTrue(np.isfinite(cost).all())
        np.testing.assert_equal(cost[::2], cost[1::2])
        np.testing.assert_equal(p, before)

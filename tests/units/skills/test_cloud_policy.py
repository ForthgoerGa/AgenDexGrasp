import unittest
from dataclasses import fields, replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, Pose7D
from skills import CloudAttempt, CloudFrame


class TestCloudPolicy(unittest.TestCase):
    def setUp(self):
        self.body = EmbodimentPublicSpec("hand", "right", Pose7D((0., 0., 0.), (1., 0., 0., 0.)),
                                          ("arm", "finger"), ((-1., 1.),) * 2, "palm", ("tip",), 1, 1)
        self.xyz = np.random.default_rng(1).uniform(-.05, .05, (64, 3))
        self.q = np.array([.15, .2])

    def test_full_replay_only_delivers_clouds_and_joint_positions(self):
        seen = []

        def controller(frame):
            self.assertEqual([f.name for f in fields(frame)], ["tick", "targets_m", "environment_m", "q_rad"])
            self.assertFalse(frame.targets_m[0].flags.writeable)
            self.assertFalse(frame.q_rad.flags.writeable)
            self.assertEqual(frame.environment_m.dtype, np.float32)
            self.assertFalse(np.shares_memory(frame.targets_m[0], self.xyz))
            seen.append(frame.tick)
            return frame.q_rad

        attempt = CloudAttempt("T3", (self.body,), controller)
        for tick in range(481):
            np.testing.assert_array_equal(attempt.step(tick, self.xyz, self.xyz, self.q), self.q)
        self.assertEqual(seen, list(range(481)))
        with self.assertRaises(ValueError):
            attempt.step(481, self.xyz, self.xyz, self.q)

    def test_pair_and_dual_hand_have_different_axes(self):
        pair = CloudAttempt("T5", (self.body,), lambda f: f.q_rad)
        pair.step(0, (self.xyz, self.xyz + .1), self.xyz, self.q)
        with self.assertRaises(ValueError):
            pair.step(1, self.xyz, self.xyz, self.q)
        both = CloudAttempt("T6", (self.body, replace(self.body, side="left")), lambda f: f.q_rad)
        both.step(0, self.xyz, self.xyz, np.tile(self.q, 2))
        with self.assertRaises(ValueError):
            both.step(1, self.xyz, self.xyz, self.q)

    def test_bad_input_or_output_ends_attempt(self):
        for tick, cloud, out in ((1, self.xyz, self.q), (0, self.xyz[:31], self.q),
                                 (0, self.xyz * np.nan, self.q), (0, self.xyz, [0., 2.]),
                                 (0, self.xyz.astype(int), self.q), (0, self.xyz, [np.inf, 0.])):
            attempt = CloudAttempt("T3", (self.body,), lambda f: out)
            with self.assertRaises(ValueError):
                attempt.step(tick, cloud, self.xyz, self.q)
            with self.assertRaises(ValueError):
                attempt.step(0, self.xyz, self.xyz, self.q)

    def test_simulated_soft_limit_error_is_measured_but_never_commanded(self):
        drifted = np.array([.12, 1.000107])
        def observe(frame):
            np.testing.assert_array_equal(frame.q_rad, drifted)
            return self.q

        sim = CloudAttempt("T3", (self.body,), observe, simulated=True)
        np.testing.assert_array_equal(sim.step(0, self.xyz, self.xyz, drifted), self.q)
        with self.assertRaises(ValueError):
            sim.step(1, self.xyz, self.xyz, np.array([.12, 1.01]))
        strict = CloudAttempt("T3", (self.body,), observe)
        with self.assertRaises(ValueError):
            strict.step(0, self.xyz, self.xyz, drifted)
        echo = CloudAttempt("T3", (self.body,), lambda f: f.q_rad, simulated=True)
        with self.assertRaises(ValueError):
            echo.step(0, self.xyz, self.xyz, drifted)

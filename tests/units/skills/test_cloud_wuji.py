import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from skills import CloudAttempt, CloudFrame
from skills.cloud_wuji import HandFeedback


def _wuji(side: str = "right") -> EmbodimentPublicSpec:
    zero = (0.,) * 3
    joints = [KinematicJointSpec("arm", "base", "wrist", "revolute", zero, zero,
                                 (0., 1., 0.), (-1., 1.)),
              KinematicJointSpec("offset", "wrist", "palm", "fixed", (.2, 0., 0.), zero)]
    tips = []
    for digit in range(5):
        parent = "palm"
        for link in range(4):
            name = f"finger{digit}_{link}"
            limits = (-.5, .5) if link == 1 else ((-1., 0.) if digit == 0 else (0., 1.))
            joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute",
                                             (.02, .01 * digit, 0.), zero, (0., 1., 0.), limits))
            parent = joints[-1].child
        tips.append(parent)
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec("wuji", side, Pose7D(zero, (1., 0., 0., 0.)),
                                 tuple(j.name for j in active), tuple(j.limits_rad for j in active),
                                 "palm", tuple(tips), 1, 20, tuple(joints))


class TestWujiFeedback(unittest.TestCase):
    def setUp(self):
        self.body = _wuji()
        self.q = np.array([0.] + [-.2, 0., -.4, -.4] + [.2, 0., .4, .4] * 4)
        self.target = np.array(list(product(np.linspace(.18, .22, 4), (-.02, .02), np.linspace(.01, .06, 4))))
        self.table = self.target * [1., 1., 0.]

    def test_relative_drop_with_rising_wrist_exceeds_matched_lift_and_preserves_proximal_joints(self):
        def lift(rise_m):
            feedback = HandFeedback("T3", (self.body,))
            for tick in range(25):
                q = self.q.copy()
                q[0] = -.1 * tick / 24
                target = self.target + [0., 0., rise_m * tick / 24]
                result = feedback.adjust(CloudFrame(tick, (target,), self.table, q), q,
                                         "lift" if tick else "close")
                self.assertEqual(result[0], q[0])
            return result

        matched, slipping = lift(.02), lift(0.)
        self.assertLess(slipping[3], matched[3])
        self.assertGreater(slipping[7], matched[7])
        np.testing.assert_array_equal(slipping[1:].reshape(5, 4)[:, :2], self.q[1:].reshape(5, 4)[:, :2])

    def test_pair_separation_is_independent_of_point_and_mask_order(self):
        def run(spread, shuffle):
            feedback = HandFeedback("T5", (self.body,))
            for tick in range(25):
                pair = (self.target, self.target + [.05 + spread * tick / 24, 0., 0.])
                if shuffle and tick % 2:
                    pair = tuple(p[::-1] for p in reversed(pair))
                result = feedback.adjust(CloudFrame(tick, pair, self.table, self.q), self.q, "hold")
            return result

        moving = run(.02, True)
        np.testing.assert_array_equal(moving, run(.02, False))
        self.assertGreater(moving[7], run(0., True)[7])

    def test_pair_detects_a_single_falling_target_at_constant_mean_height_and_span(self):
        feedback = HandFeedback("T5", (self.body,))
        for tick in range(25):
            dz_m = .016 * tick / 24
            half_gap_m = np.sqrt(.04 ** 2 - dz_m ** 2)
            offset = np.array([half_gap_m, 0., dz_m])
            pair = (self.target - offset, self.target + offset)
            row = feedback.adjust(CloudFrame(tick, pair, self.table, self.q), self.q, "hold")
        self.assertGreater(row[7] - self.q[7], .04)

    def test_clutter_and_confinement_reduce_extra_flexion_without_changing_the_plan(self):
        def close(task, environment):
            feedback = HandFeedback(task, (self.body,))
            for tick in range(10):
                result = feedback.adjust(CloudFrame(tick, (self.target,), environment, self.q), self.q, "close")
            return result

        for task in ("T3", "T7_in_box", "T7_in_cabinet"):
            with self.subTest(task=task):
                wall = self.target + [.041, 0., 0.]
                confined = close(task, wall)
                self.assertGreater(confined[7], self.q[7])
                self.assertLess(confined[7], close(task, self.table)[7])
                self.assertEqual(self.q[7], .4)

    def test_two_hands_track_independently_and_bound_the_reference_during_replay(self):
        bodies = (self.body, replace(self.body, side="left"))
        feedback = HandFeedback("T6", bodies)
        nominal = np.tile(self.q, 2)
        nominal[4] = -1.
        measured = nominal.copy()
        measured[7] -= .2
        attempt = CloudAttempt("T6", bodies, lambda f: feedback.adjust(f, nominal, "hold" if f.tick else "grasp"))
        previous = nominal
        for tick in range(481):
            row = attempt.step(tick, self.target, self.table, measured)
            self.assertLessEqual(np.max(np.abs(row - previous)), .003001)
            self.assertEqual(row[4], -1.)
            self.assertEqual(row[7], nominal[7])
            previous = row
        self.assertGreater(row[28], nominal[28])

    def test_missing_tree_uses_observed_closure_direction_and_resets_outside_grasp(self):
        body = replace(self.body, kinematic_joints=(), joint_limits_rad=((-1., 1.),) * 21)
        feedback = HandFeedback("T1", (body,))
        frame = CloudFrame(0, (self.target,), self.table, self.q)
        opened = np.zeros_like(self.q)
        np.testing.assert_array_equal(feedback.adjust(frame, opened, "pregrasp"), opened)
        closed = feedback.adjust(replace(frame, tick=1), self.q, "close")
        self.assertLess(closed[3], self.q[3])
        self.assertGreater(closed[7], self.q[7])
        np.testing.assert_array_equal(feedback.adjust(replace(frame, tick=2), self.q, "release"), self.q)

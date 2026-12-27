from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from skills import CloudAttempt, CloudFrame
from skills.cloud_shadow import HandFeedback


class TestShadowCloud(unittest.TestCase):
    def setUp(self) -> None:
        names = ("arm",) + tuple(f"rh_{digit}J{i}" for digit in ("FF", "MF", "RF", "LF", "TH")
                                 for i in range(5 if digit in ("LF", "TH") else 4, 0, -1))
        self.body = EmbodimentPublicSpec("shadow", "right", Pose7D((0.,) * 3, (1., 0., 0., 0.)),
                                          names, ((-1., 1.),) * len(names), "palm", (), 1, 22)
        self.nominal = np.full(len(names), .5)
        self.nominal.setflags(write=False)
        self.xyz = np.tile(list(product((-.02, .02), repeat=3)), (8, 1)) + [.15, 0., 0.]
        self.table = self.xyz.copy()
        self.table[:, 2] = -.02

    def test_absolute_rows_preserve_arm_spread_and_opposition_and_bound_extra_curl(self) -> None:
        controller = HandFeedback("T3", (self.body,))
        nominal = self.nominal.copy()
        nominal[-1] = .999
        attempt = CloudAttempt("T3", (self.body,), lambda f: controller.adjust(f, nominal, phase))
        previous = nominal
        for tick in range(481):
            phase = ("reach", "pregrasp", "grasp", "close", "lift")[tick] if tick < 5 else "hold"
            height_m = 0. if tick < 4 else .04 if tick == 4 else .02
            target = self.xyz + [0., 0., height_m]
            command = attempt.step(tick, target, self.table, nominal)
            if tick < 3:
                np.testing.assert_array_equal(command, nominal)
            np.testing.assert_array_equal(command[[0, 1, 5, 9, 13, 14, 18, 19, 20]], .5)
            self.assertLessEqual(np.max(np.abs(command - previous)), .006001)
            previous = command
        self.assertGreater(command[3], .55)
        self.assertLess(command[3], .61)
        self.assertEqual(command[-1], 1.)
        self.assertEqual(nominal[-1], .999)
        self.assertEqual(nominal[3], .5)

    def test_nearby_clutter_and_walls_limit_extra_curl_above_the_table(self) -> None:
        wall = self.xyz + [.05, 0., 0.]
        for task in ("T3", "T7_in_box", "T7_in_cabinet"):
            def close(environment: np.ndarray) -> np.ndarray:
                frame = CloudFrame(0, (self.xyz,), environment, self.nominal)
                return HandFeedback(task, (self.body,)).adjust(frame, self.nominal, "close")

            clear = close(self.table)
            narrow = close(np.vstack((self.table, wall)))
            self.assertGreater(narrow[3], self.nominal[3])
            self.assertLess(narrow[3], clear[3])
            np.testing.assert_array_equal(narrow, close(np.vstack((wall, self.table))[::-1]))

    def test_pair_reacts_to_one_drop_despite_equal_opposite_motion_and_shuffled_points(self) -> None:
        first = self.xyz + [0., 0., .05]
        second = first + [0., .09, 0.]

        def hold(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            controller = HandFeedback("T5", (self.body,))
            controller.adjust(CloudFrame(0, (first, second), self.table, self.nominal), self.nominal, "lift")
            return controller.adjust(CloudFrame(1, (a, b), self.table, self.nominal), self.nominal, "hold")

        lower, higher = first - [0., 0., .02], second + [0., 0., .02]
        slipping = hold(lower, higher)
        self.assertGreater(slipping[3], hold(first, second)[3])
        np.testing.assert_array_equal(slipping, hold(higher[::-1], np.roll(lower, 13, axis=0)))

    def test_two_hands_use_independent_measured_tracking_errors(self) -> None:
        left = replace(self.body, side="left", joint_names=tuple(n.replace("rh_", "lh_") for n in self.body.joint_names))
        controller = HandFeedback("T6", (self.body, left))
        measured = np.tile(self.nominal, 2)
        measured[len(self.nominal) + 3] = .1
        frame = CloudFrame(0, (self.xyz,), self.table, measured)
        right, left_row = controller.adjust(frame, np.tile(self.nominal, 2), "close").reshape(2, -1)
        self.assertGreater(right[3], left_row[3])
        self.assertGreater(left_row[3], .5)
        np.testing.assert_array_equal(right[4:], left_row[4:])

    def test_turning_wrist_distinguishes_rigid_carry_from_target_left_behind(self) -> None:
        zero = (0.,) * 3
        joints = (KinematicJointSpec("arm", "base", "palm", "revolute", zero, zero, (0., 1., 0.), (-1., 1.)),
                  KinematicJointSpec("rh_FFJ2", "palm", "tip", "revolute", zero, zero, (0., 1., 0.), (0., 1.)))
        body = replace(self.body, joint_names=("arm", "rh_FFJ2"), joint_limits_rad=((-1., 1.), (0., 1.)),
                       fingertip_links=("tip",), hand_dof=1, kinematic_joints=joints)
        target = np.vstack((self.xyz, np.tile([.24, 0., .085], (16, 1))))

        def lift(angle_rad: float, cloud: np.ndarray) -> float:
            controller = HandFeedback("T3", (body,))
            q = np.array([0., .5])
            controller.adjust(CloudFrame(0, (target,), self.table, q), q, "close")
            q = np.array([angle_rad, .5])
            return controller.adjust(CloudFrame(1, (cloud,), self.table, q), q, "lift")[1]

        angle = -.16
        c, s = np.cos(angle), np.sin(angle)
        rotated = target @ np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
        self.assertEqual(lift(angle, rotated), lift(0., target))
        self.assertGreater(lift(angle, target), lift(angle, rotated))

import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics
from skills import CloudAttempt, CloudFrame
from skills.cloud_xhand import HandFeedback


class TestXHandFeedback(unittest.TestCase):
    def setUp(self) -> None:
        self.chain = default_xarm7_xhand_chain()
        self.body = EmbodimentPublicSpec(
            "xhand", "right", self.chain.base_pose, self.chain.joint_names,
            ((-3., 3.),) * 7 + ((0., 1.),) * 12, "palm", ("tip",), 7, 12,
        )
        self.q = np.r_[np.zeros(7), np.full(12, .65)]
        self.q.setflags(write=False)
        self.points = np.random.default_rng(2).uniform(-.02, .02, (64, 3))
        self.floor = self.points.copy()
        self.floor[:, 2] = -.02

    def test_rigid_transport_preserves_grip_while_a_drop_relative_to_palm_increases_it(self) -> None:
        feedback = HandFeedback("T1", (self.body,))
        nominal = self.q.copy()
        start, basis = forward_kinematics(self.chain, self.q[:7], self.body.base_pose_world)
        local = (self.points - [0., 0., .08]) @ basis
        for tick in range(25):
            measured = self.q.copy()
            measured[1] = .02 * tick
            palm, rotation = forward_kinematics(self.chain, measured[:7], self.body.base_pose_world)
            xyz = palm + local @ rotation.T
            frame = CloudFrame(tick, (xyz[::-1],), self.floor, measured)
            row = feedback.adjust(frame, nominal, "close" if tick < 8 else "lift")
            if tick == 7:
                steady = row
            elif tick > 7:
                np.testing.assert_allclose(row, steady)
        self.assertGreater(np.linalg.norm(palm - start), .01)
        xyz -= .012 * (rotation @ basis[2])
        for tick in range(25, 55):
            previous = row
            row = feedback.adjust(CloudFrame(tick, (xyz,), self.floor, measured), nominal, "hold")
            self.assertLessEqual(np.max(abs(row - previous)), .00501)
        self.assertGreater(row[12], steady[12] + .05)
        np.testing.assert_array_equal(nominal, self.q)
        np.testing.assert_array_equal(row[:8], nominal[:8])
        self.assertEqual(row[10], nominal[10])

    def test_pair_responds_to_either_drop_regardless_of_point_or_mask_order(self) -> None:
        def grip(dropped: int, reverse: bool) -> np.ndarray:
            feedback = HandFeedback("T5", (self.body,))
            attempt = CloudAttempt("T5", (self.body,), lambda f: feedback.adjust(f, self.q, "lift"))
            for tick in range(30):
                pair = [self.points, self.points + [.05, 0., .03]]
                if tick >= 8 and dropped >= 0:
                    pair[dropped] = pair[dropped] - [0., 0., .012]
                if reverse and tick % 2:
                    pair = [p[::-1] for p in reversed(pair)]
                row = attempt.step(tick, tuple(pair), self.floor, self.q)
            return row

        steady = grip(-1, True)
        for index in (0, 1):
            row = grip(index, True)
            np.testing.assert_array_equal(row, grip(index, False))
            self.assertGreater(row[12], steady[12])

    def test_clutter_walls_and_ceiling_reduce_extra_flexion_above_support(self) -> None:
        wall = self.points.copy()
        wall[:, 0] = .023
        ceiling = self.points.copy()
        ceiling[:, 2] = .023
        for task, obstacle in (("T3", wall), ("T7_in_box", wall), ("T7_in_cabinet", ceiling)):
            rows = []
            for scene in (self.floor, np.vstack((obstacle, self.floor))):
                feedback = HandFeedback(task, (self.body,))
                for tick in range(10):
                    frame = CloudFrame(tick, (self.points,), scene, self.q)
                    row = feedback.adjust(frame, self.q, "close")
                rows.append(row)
            self.assertGreater(rows[0][12], rows[1][12])
            self.assertGreater(rows[1][12], self.q[12])

    def test_dual_tracking_lag_and_limits_are_local_to_each_joint(self) -> None:
        left = replace(self.body, side="left", base_pose_world=default_xarm7_xhand_chain("left").base_pose)
        feedback = HandFeedback("T6", (left, self.body))
        nominal = np.tile(self.q, 2)
        nominal[14] = .999
        measured = nominal.copy()
        measured[12] -= .2
        for tick, phase in enumerate(("reach", "pregrasp", "grasp", "unknown", "close", "lift")):
            frame = CloudFrame(tick, (self.points,), self.floor, measured)
            row = feedback.adjust(frame, nominal, phase)
            if tick < 4:
                np.testing.assert_array_equal(row, nominal)
        self.assertEqual(row[12], nominal[12])
        self.assertEqual(row[14], 1.)
        self.assertGreater(row[16], nominal[16])
        self.assertGreater(row[31], nominal[31])
        np.testing.assert_array_equal(row[19:26], nominal[19:26])

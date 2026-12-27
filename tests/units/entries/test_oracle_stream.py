from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from dg_contracts import (
    ActionReceipt, EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState,
    ObservationFrame, ObservationTrack, SensorFrameView, TaskId, TaskPublicSpec,
)
from dg_primitives import default_xarm7_xhand_chain
from dg_sdk import PolicyClient, ReplayGatewayDouble
from entries.oracle_cloud import run_episode


class CloudStream(unittest.TestCase):
    def setUp(self):
        chain = default_xarm7_xhand_chain()
        limits = ((-6., 6.),) * 7 + ((0., 1.2),) * 12
        body = EmbodimentPublicSpec("xhand", "right", chain.base_pose, chain.joint_names, limits,
                                     "palm", ("tip",), 7, 12)
        budget = ExecutionBudget(481, 481, 240.)
        self.spec = TaskPublicSpec(TaskId.T3, "ep", ("target_0",), (), (), ("right",), chain.joint_names,
                                   limits, 120., ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY,
                                   budget, (body,))
        q = JointState("right", chain.joint_names, (0.,) * 19)
        rng = np.random.default_rng(15)
        cloud = rng.uniform([.18, -.205, .22], [.22, -.155, .28], (256, 3)).astype("<f4")
        table = rng.uniform(-.5, .5, (256, 3)).astype("<f4")
        table[:, 2] = .22
        sensor = SensorFrameView("target_0", (1, 256, 3), "digest", True, target_xyz_f32le=cloud.tobytes(),
                                 environment_xyz_f32le=table.tobytes())
        self.frame = ObservationFrame(0, 0., self.spec.track, "surface", True, {}, (q,), (), (sensor,), budget)

    def test_controller_runs_to_last_observation_without_extra_command(self):
        frames = [replace(self.frame, obs_seq=tick, sim_time_s=tick / 120.) for tick in range(481)]
        replay = ReplayGatewayDouble(self.spec, frames)
        summary = run_episode(PolicyClient(replay))
        self.assertEqual(summary.reason, "submitted_pending_judgment")
        self.assertEqual(len(replay.actions), 480)
        rows = np.array([a.targets_rad[0] for a in replay.actions])
        self.assertGreater(np.max(np.ptp(rows[:, :7], axis=0)), .1)
        self.assertGreater(np.max(rows[:, 7:]), .2)
        self.assertTrue(np.isfinite(rows).all())
        np.testing.assert_allclose(np.ptp(rows[360:, :7], axis=0), 0., atol=1e-8)

    def test_incompatible_track_or_wrong_measured_order_never_moves(self):
        joints, = self.frame.robot_joints
        wrong = replace(joints, joint_names=joints.joint_names[::-1])
        for spec, frame in ((replace(self.spec, track=ObservationTrack.G1), self.frame),
                            (self.spec, replace(self.frame, robot_joints=(wrong,)))):
            replay = ReplayGatewayDouble(spec, [frame])
            self.assertTrue(run_episode(PolicyClient(replay)).terminated_early)
            self.assertFalse(replay.actions)

    def test_bad_applied_tick_stops_before_next_read(self):
        replay = ReplayGatewayDouble(self.spec, [self.frame])
        with patch.object(replay, "submit_action", return_value=ActionReceipt("cloud_0", True, 3, "late")):
            self.assertEqual(run_episode(PolicyClient(replay)).reason, "invalid cloud action receipt")

    def test_extended_stream_can_retry_and_finish_without_sending_a_terminal_command(self):
        budget = ExecutionBudget(3601, 3601, 1800.)
        spec = replace(self.spec, budget=budget)
        frames = [replace(self.frame, obs_seq=tick, sim_time_s=tick / 120., remaining_budget=budget)
                  for tick in range(3601)]
        replay = ReplayGatewayDouble(spec, frames)
        summary = run_episode(PolicyClient(replay))
        self.assertFalse(summary.terminated_early)
        self.assertGreater(summary.steps_executed, 480)
        self.assertLessEqual(summary.steps_executed, 3600)
        self.assertEqual(summary.steps_executed, len(replay.actions))
        self.assertEqual(replay.actions[-1].obs_seq, summary.steps_executed - 1)

    def test_extended_stream_rejects_wrong_task_or_unbalanced_budgets_before_moving(self):
        for steps, actions in ((1321, 1321), (3600, 3600), (3601, 481), (3602, 3602)):
            spec = replace(self.spec, budget=ExecutionBudget(steps, actions, 1800.))
            replay = ReplayGatewayDouble(spec, [self.frame])
            self.assertEqual(run_episode(PolicyClient(replay)).reason, "unsupported cloud budget")
            self.assertFalse(replay.actions)

from dataclasses import replace
from math import dist
import unittest
from unittest.mock import patch

from dg_contracts import (
    ActionChunk, EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, KinematicJointSpec, ObjectGeometryView,
    ObservationFrame, ObservationTrack, Pose7D, SensorFrameView, TaskId, TaskPublicSpec,
)
from dg_sdk import PolicyClient, ReplayGatewayDouble
from entries import t5_multi


def _scene(max_actions: int = 12, handles: tuple[str, ...] = ("a", "b")):
    budget = ExecutionBudget(180, max_actions, 30.)
    names, limits = ("flex", "arm"), ((-.62, .62), (-1., 1.))
    pose = Pose7D((0., 0., 0.), (1., 0., 0., 0.))
    body = EmbodimentPublicSpec("hand", "right", pose, names[::-1], limits[::-1], "palm", ("tip",), 1, 1)
    spec = TaskPublicSpec(TaskId.T5, "episode", handles, (), (), ("hand",), names, limits, 20.,
                          ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, (body,))
    targets = tuple(ObjectGeometryView(h, pose_world=replace(pose, xyz_m=(.05*i, 0., .02)),
                                       bbox_extents_m=(.04,)*3) for i, h in enumerate(handles))
    state = JointState("hand", names, (0., 0.))
    frames = [ObservationFrame(i, i*.5, spec.track, "synthetic", True, {}, (state,), targets[::-1], (), budget)
              for i in range(max_actions+1)]
    return spec, frames


def _plan(spec, obs, targets, blockers):
    phases = ("reach", "pregrasp", "grasp", "close", "lift", "hold")
    return tuple(ActionChunk(f"{obs.obs_seq}:{phase}", obs.obs_seq, ((0. if i<3 else -.6, .5),)*10,
                             .5, spec.robot_names, spec.joint_names) for i, phase in enumerate(phases))


def _move(frame: ObservationFrame, dx_m: float, dz_m: float = 0.):
    def moved(obj):
        x, y, z = obj.pose_world.xyz_m
        return replace(obj, pose_world=replace(obj.pose_world, xyz_m=(x+dx_m, y, z+dz_m)))
    return replace(frame, objects=tuple(map(moved, frame.objects)))


class PairEntryTests(unittest.TestCase):
    def test_miss_replans_once_from_fresh_midpoint_and_counts_every_submission(self):
        spec, frames = _scene()
        frames[5:] = [_move(frame, .011) for frame in frames[5:]]
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan) as planner:
            result = t5_multi.run_episode(PolicyClient(gateway))
        self.assertEqual(planner.call_count, 2)
        _, obs, aimed, _ = planner.call_args.args
        self.assertEqual(obs, frames[5])
        self.assertEqual(tuple(obj.handle_id for obj in aimed), spec.target_handles)
        a, b = (obj.pose_world.xyz_m for obj in aimed)
        self.assertAlmostEqual((a[0]+b[0])/2, .036)
        self.assertAlmostEqual(dist(a, b), .05)
        self.assertNotEqual(a[1], b[1])
        self.assertEqual([a.obs_seq for a in gateway.actions], list(range(11)))
        self.assertEqual(len({a.action_id for a in gateway.actions}), 11)
        self.assertEqual(result.metrics["actions_submitted"], 11)
        self.assertEqual(result.steps_executed, 110)
        self.assertEqual(result.reason, "submitted_pending_judgment")
        self.assertFalse(result.success)

    def test_drift_recenters_before_contact_but_an_airborne_object_prevents_reopening(self):
        spec, frames = _scene()
        frames[1:] = [_move(frame, .012) for frame in frames[1:]]
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan) as planner:
            t5_multi.run_episode(PolicyClient(ReplayGatewayDouble(spec, frames)))
            self.assertEqual(planner.call_count, 2)
            self.assertEqual(planner.call_args.args[2], frames[1].objects[::-1])
        spec, frames = _scene()
        lifted = _move(frames[5], 0., .13)
        frames[5] = replace(frames[5], objects=(lifted.objects[0], frames[5].objects[1]))
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan) as planner:
            t5_multi.run_episode(PolicyClient(ReplayGatewayDouble(spec, frames)))
            self.assertEqual(planner.call_count, 1)

    def test_one_contact_tightens_only_the_closing_joint_and_preserves_its_limit(self):
        spec, frames = _scene(max_actions=6)
        sensor = SensorFrameView("oracle", (1, 1, 1), "digest", hand_contact_targets={"hand": ("a",)})
        frames[4] = replace(frames[4], sensors=(sensor,))
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan):
            t5_multi.run_episode(PolicyClient(gateway))
        lift, hold = gateway.actions[-2:]
        self.assertEqual(lift.targets_rad[-1], (-.62, .5))
        self.assertEqual(hold.targets_rad, ((-.62, .5),)*10)
        self.assertTrue(all(-.62 <= hand <= -.6 and arm == .5 for hand, arm in lift.targets_rad))

    def test_slow_actuator_constrains_feedback_speed(self):
        spec, frames = _scene(max_actions=6)
        axis = KinematicJointSpec("flex", "palm", "tip", "revolute", (0.,)*3, (0.,)*3, velocity_limit_rad_s=.015)
        body = replace(spec.embodiments[0], kinematic_joints=(axis,))
        spec = replace(spec, embodiments=(body,))
        sensor = SensorFrameView("oracle", (1, 1, 1), "digest", hand_contact_targets={"hand": ("b",)})
        frames[4] = replace(frames[4], sensors=(sensor,))
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan):
            t5_multi.run_episode(PolicyClient(gateway))
        q = [-.6] + [row[0] for row in gateway.actions[4].targets_rad]
        self.assertLess(q[-1], q[0])
        self.assertLessEqual(max(abs(b-a)*spec.control_hz for a, b in zip(q, q[1:])), .015)

    def test_exhausted_budget_keeps_hold_and_stale_frame_stops_before_submission(self):
        spec, frames = _scene(max_actions=6)
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan) as planner:
            t5_multi.run_episode(PolicyClient(gateway))
            self.assertEqual(planner.call_count, 1)
        self.assertEqual(gateway.actions[-1].action_id, "0:hold")
        frames[1] = frames[0]
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(t5_multi, "plan_multi_grasp", side_effect=_plan):
            result = t5_multi.run_episode(PolicyClient(gateway))
        self.assertEqual(len(gateway.actions), 1)
        self.assertEqual(result.reason, "invalid observation")

    def test_cluster_delegates_without_an_extra_task_description(self):
        spec, frames = _scene(handles=("a", "b", "c"))
        frames[0] = replace(frames[0], objects=())
        gateway = ReplayGatewayDouble(spec, frames)
        with patch.object(PolicyClient, "describe_task", return_value=spec) as describe:
            result = t5_multi.run_episode(PolicyClient(gateway))
        self.assertEqual(describe.call_count, 1)
        self.assertEqual(result.reason, "missing target")

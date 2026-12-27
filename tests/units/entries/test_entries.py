import io
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from dg_contracts import (
    ActionChunk, ActionReceipt, EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, ObjectGeometryView, ObservationFrame,
    ObservationTrack, Pose7D, TaskId, TaskPublicSpec, to_json_dict,
)
from dg_primitives import default_xarm7_xhand_chain
from dg_sdk import PolicyClient, ReplayGatewayDouble
from dg_sdk.sandbox_worker import main
from entries import (
    ENTRY_REGISTRY, resolve_entry, run_episode, run_t3_clutter, run_t5_multi, run_t6_bimanual,
)


class EntryTests(unittest.TestCase):
    def setUp(self):
        names = default_xarm7_xhand_chain().joint_names
        budget = ExecutionBudget(90, 5, 10)
        self.spec = TaskPublicSpec(
            TaskId.T1, "ep", ("obj",), (), (), ("right",), names, ((-3., 3.),)*19,
            10, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget,
        )
        target = ObjectGeometryView("obj", pose_world=Pose7D((.2, -.18, .25), (1, 0, 0, 0)),
                                    bbox_extents_m=(.04, .05, .06))
        state = JointState("right", names, (0.,)*19)
        self.frames = [ObservationFrame(i, i*.4, self.spec.track, "cpu", True, {}, (state,),
                                       (target,), (), budget) for i in range(5)]

    def test_frozen_registry(self):
        self.assertEqual(resolve_entry("t1_general").task_id, TaskId.T1)
        with self.assertRaises(TypeError):
            ENTRY_REGISTRY["other"] = resolve_entry("t1_general")

    def test_fresh_observations_and_pending_judgment(self):
        gateway = ReplayGatewayDouble(self.spec, self.frames)
        summary = run_episode(PolicyClient(gateway))
        self.assertFalse(summary.terminated_early)
        self.assertEqual(summary.reason, "submitted_pending_judgment")
        self.assertEqual([a.obs_seq for a in gateway.actions], list(range(5)))
        self.assertEqual(summary.steps_executed, sum(len(a.targets_rad) for a in gateway.actions))

    def test_missing_object_gives_up(self):
        gateway = ReplayGatewayDouble(self.spec, [replace(self.frames[0], objects=())])
        self.assertTrue(run_episode(PolicyClient(gateway)).terminated_early)
        self.assertFalse(gateway.actions)

    def test_rejected_action_stops_episode(self):
        gateway = ReplayGatewayDouble(self.spec, self.frames)
        with patch.object(gateway, "submit_action", return_value=ActionReceipt("0:reach", False, 0, "denied")):
            self.assertEqual(run_episode(PolicyClient(gateway)).reason, "denied")

    def test_worker_loads_registered_entry(self):
        replies = [self.spec]
        for frame, phase in zip(self.frames, ("reach", "pregrasp", "grasp", "close", "lift")):
            replies.extend([frame, ActionReceipt("0:"+phase, True, frame.obs_seq+1, "ok")])
        lines = "".join(json.dumps({"ok": True, "result": to_json_dict(r)})+"\n" for r in replies)
        entry = resolve_entry("t1_general")
        with patch("sys.stdin", io.StringIO(lines)), patch("sys.stdout", new_callable=io.StringIO) as out:
            code = main(["--entrypoint", entry.entrypoint])
        messages = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(code, 0, messages[-1])
        self.assertTrue(messages[-1]["ok"])
        self.assertEqual(messages[-1]["summary"]["metrics"]["actions_submitted"], 5)

    def test_frozen_task_routing_and_lost_target(self):
        self.assertEqual(set(ENTRY_REGISTRY), {"t1_general", "t3_clutter", "t5_multi", "t6_bimanual"})
        for run in (run_t3_clutter, run_t5_multi, run_t6_bimanual):
            gateway = ReplayGatewayDouble(self.spec, self.frames)
            self.assertTrue(run(PolicyClient(gateway)).terminated_early)
            self.assertFalse(gateway.actions)
        moved = replace(self.frames[0].objects[0], pose_world=Pose7D((.3, -.18, .25), (1, 0, 0, 0)))
        for frame in (replace(self.frames[1], valid=False), replace(self.frames[1], objects=(moved,)),
                      replace(self.frames[1], remaining_budget=ExecutionBudget(1, 1, 1))):
            gateway = ReplayGatewayDouble(replace(self.spec, task_id=TaskId.T3), [self.frames[0], frame])
            self.assertTrue(run_t3_clutter(PolicyClient(gateway)).terminated_early)
            self.assertEqual(len(gateway.actions), 1)

    def test_clutter_and_multi_refresh_observations(self):
        budget = ExecutionBudget(110, 6, 10)
        target = self.frames[0].objects[0]
        other = replace(target, handle_id="other", pose_world=Pose7D((.23, -.18, .25), (1, 0, 0, 0)))
        for task, run, objects in ((TaskId.T3, run_t3_clutter, (target,)),
                                   (TaskId.T5, run_t5_multi, (target, other))):
            spec = replace(self.spec, task_id=task, budget=budget,
                           target_handles=tuple(o.handle_id for o in objects))
            frames = [replace(self.frames[0], obs_seq=i, objects=objects, remaining_budget=budget)
                      for i in range(6)]
            gateway = ReplayGatewayDouble(spec, frames)
            result = run(PolicyClient(gateway))
            self.assertFalse(result.terminated_early, result.reason)
            self.assertEqual([a.obs_seq for a in gateway.actions], list(range(6)))
            self.assertEqual(gateway.actions[-1].action_id, "0:hold")

    def test_bimanual_feedback_only_on_lag(self):
        budget = ExecutionBudget(110, 6, 10)
        bodies = tuple(EmbodimentPublicSpec(
            side, side, default_xarm7_xhand_chain(side).base_pose,
            tuple(side + "_" + n for n in self.spec.joint_names), self.spec.joint_limits_rad,
            "palm", ("tip",), 7, 12,
        ) for side in ("left", "right"))
        states = tuple(JointState(b.side, b.joint_names, (0.,)*19) for b in bodies)
        spec = replace(self.spec, task_id=TaskId.T6, robot_names=("left", "right"), budget=budget,
                       joint_names=bodies[0].joint_names + bodies[1].joint_names, embodiments=bodies,
                       joint_limits_rad=self.spec.joint_limits_rad*2)
        for rise in (0., .15):
            frames = []
            for i in range(6):
                z = .15 + (rise if i == 5 else 0.)
                obj = ObjectGeometryView("obj", pose_world=Pose7D((.2, 0., z), (1, 0, 0, 0)),
                                         bbox_extents_m=(.18, .24, .1))
                frames.append(replace(self.frames[0], obs_seq=i, robot_joints=states,
                                      objects=(obj,), remaining_budget=budget))
            gateway = ReplayGatewayDouble(spec, frames)
            result = run_t6_bimanual(PolicyClient(gateway))
            self.assertFalse(result.terminated_early, result.reason)
            lift, hold = gateway.actions[-2:]
            self.assertEqual(hold.obs_seq, 5)
            for j in (12, 31):
                self.assertAlmostEqual(hold.targets_rad[-1][j] - lift.targets_rad[-1][j],
                                       .07 if rise == 0. else 0.)

    def test_pitch_follow_receives_catch_up_only_on_g1(self):
        initial = self.frames[0].objects[0].pose_world
        for track in (ObservationTrack.G0, ObservationTrack.G1):
            spec = replace(self.spec, task_id=TaskId.T6, track=track, robot_names=("right", "left"),
                           joint_names=self.spec.joint_names*2, joint_limits_rad=self.spec.joint_limits_rad*2)
            obs = replace(self.frames[0], track=track)
            gateway = ReplayGatewayDouble(spec, [obs])
            hold = ActionChunk("0:hold", 0, ((0.,)*38,), .1, spec.robot_names, spec.joint_names)
            caught = replace(hold, targets_rad=((.01,)*38,))
            corrected = replace(hold, targets_rad=((.02,)*38,))
            with (patch("entries._episode.plan_bimanual_grasp", return_value=(hold,)),
                  patch("entries._episode.apply_bimanual_catch_up", return_value=caught) as catch,
                  patch("entries._episode.apply_bimanual_pitch_follow", return_value=corrected) as follow):
                result = run_t6_bimanual(PolicyClient(gateway))
            self.assertFalse(result.terminated_early)
            self.assertEqual(result.steps_executed, 1)
            catch.assert_called_once_with(spec, obs, initial.xyz_m[2], hold)
            if track == ObservationTrack.G1:
                follow.assert_called_once_with(spec, obs, initial, caught)
                self.assertEqual(gateway.actions[0], corrected)
            else:
                follow.assert_not_called()
                self.assertEqual(gateway.actions[0], caught)

import unittest
from dataclasses import replace

from dg_contracts import (
    EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, KinematicJointSpec,
    ObjectGeometryView, ObservationFrame, ObservationTrack, Pose7D, TaskId, TaskPublicSpec,
)
from dg_primitives import default_xarm7_xhand_chain
from dg_sdk import PolicyClient, ReplayGatewayDouble
from entries import run_t6_bimanual
from entries.shadow_cap import _XHAND_LIMITS_RAD, _shadow_targets, _xhand_positions, run_episode


_ARM = tuple(f"joint{i}" for i in range(1, 8))
_HAND = (
    "FFJ4 FFJ3 FFJ2 FFJ1 MFJ4 MFJ3 MFJ2 MFJ1 RFJ4 RFJ3 RFJ2 RFJ1 "
    "LFJ5 LFJ4 LFJ3 LFJ2 LFJ1 THJ5 THJ4 THJ3 THJ2 THJ1"
)


def _gateway(task: TaskId, order: tuple[str, ...], shadow: bool = True, *, mixed: bool = False) -> ReplayGatewayDouble:
    bodies = []
    for side in order:
        chain = default_xarm7_xhand_chain(side)
        is_shadow = shadow and (side == "right" or not mixed)
        names = _ARM + tuple(_HAND.split()) if is_shadow else chain.joint_names
        if side == "left" or order[0] == "left":
            names = tuple(side + "_" + name for name in names)
        bound = .1 if side == "left" else .2
        limits = ((-3., 3.),)*7 + (((-bound, bound),)*22 if is_shadow else _XHAND_LIMITS_RAD)
        bodies.append(EmbodimentPublicSpec(side, side, chain.base_pose, names, limits, "palm",
                                            ("tip",), 7, len(names) - 7))
    budget = ExecutionBudget(110, 6, 10)
    spec = TaskPublicSpec(
        task, "ep", ("obj", "other") if task == TaskId.T5 else ("obj",), (), (), order,
        tuple(name for body in bodies for name in body.joint_names),
        tuple(limit for body in bodies for limit in body.joint_limits_rad),
        10, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, tuple(bodies),
    )
    target = ObjectGeometryView("obj", pose_world=Pose7D((.2, -.18, .25), (1, 0, 0, 0)),
                                bbox_extents_m=(.04, .05, .06))
    objects = (target,)
    if task == TaskId.T5:
        objects += (replace(target, handle_id="other", pose_world=Pose7D((.23, -.18, .25), (1, 0, 0, 0))),)
    elif task == TaskId.T6:
        objects = (replace(target, pose_world=Pose7D((.2, 0., .15), (1, 0, 0, 0)),
                           bbox_extents_m=(.18, .24, .1)),)
    states = tuple(JointState(b.side, b.joint_names, (0.,)*len(b.joint_names)) for b in bodies)
    frames = [ObservationFrame(i, i*.4, spec.track, "cpu", True, {}, states, objects, (), budget)
              for i in range(6)]
    return ReplayGatewayDouble(spec, frames)


class ShadowCapTests(unittest.TestCase):
    def test_finger_order_distal_coupling_and_thumb_direction(self):
        arm = (.01, -.2, .1, .5, .9, .8, .7)
        hand = (.6, .4, .7, -.1, .3, .75, .5, 1.125, .2, .375, .1, 1.5)
        shadow = _shadow_targets(arm + hand)
        self.assertEqual(shadow, arm + (
            -.1, .3, .75, .5,
            0., .5, 1.125, .75,
            0., .2, .375, .25,
            0., 0., .1, 1.5, 1.,
            .6, .4, 0., 0., -.7,
        ))
        self.assertEqual(_xhand_positions(shadow), arm + hand)

    def test_single_shadow_preserves_receipt_sequence_and_clips_targets(self):
        for task in (TaskId.T3, TaskId.T5, TaskId.T7):
            with self.subTest(task=task):
                gateway = _gateway(task, ("right",))
                result = run_episode(PolicyClient(gateway))
                self.assertEqual(result.reason, "submitted_pending_judgment")
                self.assertFalse(result.success)
                self.assertEqual([a.obs_seq for a in gateway.actions], list(range(6)))
                for action in gateway.actions:
                    self.assertEqual(action.joint_names, _ARM + tuple(_HAND.split()))
                    for row in action.targets_rad:
                        self.assertEqual(len(row), 29)
                        self.assertTrue(all(-.2 <= q <= .2 for q in row[7:]))
                self.assertIn(.2, gateway.actions[-1].targets_rad[-1][7:])

    def test_bimanual_retargets_both_hands_with_independent_limits_in_either_order(self):
        for order in (("left", "right"), ("right", "left")):
            with self.subTest(order=order):
                nominal = _gateway(TaskId.T6, order, shadow=False)
                gateway = _gateway(TaskId.T6, order)
                self.assertFalse(run_t6_bimanual(PolicyClient(nominal)).terminated_early)
                result = run_episode(PolicyClient(gateway))
                self.assertEqual(result.reason, "submitted_pending_judgment")
                self.assertEqual(len(gateway.actions), 6)
                for ref, action in zip(nominal.actions, gateway.actions, strict=True):
                    self.assertEqual(action.robot_ids, order)
                    self.assertEqual(action.joint_names, gateway.describe_task().joint_names)
                    for baseline, row in zip(ref.targets_rad, action.targets_rad, strict=True):
                        self.assertEqual(len(row), 58)
                        for i, side in enumerate(order):
                            bound = .1 if side == "left" else .2
                            expected = _shadow_targets(baseline[i*19:(i+1)*19])
                            actual = row[i*29:(i+1)*29]
                            self.assertEqual(actual[:7], expected[:7])
                            self.assertEqual(actual[7:], tuple(max(-bound, min(bound, q)) for q in expected[7:]))
                for i, side in enumerate(order):
                    fingers = gateway.actions[-1].targets_rad[-1][i*29+7:(i+1)*29]
                    self.assertIn(.1 if side == "left" else .2, fingers)

    def test_rejects_mixed_t6_before_submission(self):
        gateway = _gateway(TaskId.T6, ("right", "left"), mixed=True)
        self.assertTrue(run_episode(PolicyClient(gateway)).terminated_early)
        self.assertFalse(gateway.actions)

    def test_rejects_nominal_right_or_unsupported_task_before_submission(self):
        for task, shadow in ((TaskId.T3, False), (TaskId.T1, True)):
            gateway = _gateway(task, ("right",), shadow)
            self.assertTrue(run_episode(PolicyClient(gateway)).terminated_early)
            self.assertFalse(gateway.actions)

    def test_native_shadow_kinematics_executes_without_thumb_clipping(self):
        chain = default_xarm7_xhand_chain("right")
        arm_joints = [
            KinematicJointSpec(
                f"joint{i+1}", "base" if i == 0 else f"l{i}", f"l{i+1}", "revolute",
                chain.origins[i], (0.0, 0.0, 0.0), chain.axes[i], (-3.0, 3.0), 3.14,
            )
            for i in range(7)
        ]
        mount = KinematicJointSpec("mount", "l7", "palm", "fixed", (0.0, 0.0, 0.12), (0.0, 0.0, 0.0))
        hand_names = tuple(_HAND.split())
        hand_joints = [
            KinematicJointSpec(
                name, "palm", f"h_{name}", "revolute",
                (0.03 if name.startswith("TH") else 0.0, 0.0, 0.095), (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0), (-0.2618, 1.5708), 3.0,
            )
            for name in hand_names
        ]
        tip_joints = [
            KinematicJointSpec("th_tip_j", "h_THJ1", "thtip", "fixed", (0.0, 0.0, 0.06), (0.0, 0.0, 0.0)),
            KinematicJointSpec("ff_tip_j", "h_FFJ1", "fftip", "fixed", (0.0, 0.0, 0.09), (0.0, 0.0, 0.0)),
        ]
        limits = ((-3.0, 3.0),) * 7 + ((-0.2618, 1.5708),) * 22
        emb = EmbodimentPublicSpec(
            "xarm7_shadow_right", "right", chain.base_pose, _ARM + hand_names, limits,
            "palm", ("thtip", "fftip"), 7, 22, tuple(arm_joints + [mount] + hand_joints + tip_joints),
        )
        budget = ExecutionBudget(180, 8, 10.0)
        spec = TaskPublicSpec(
            TaskId.T3, "ep_nat", ("obj",), (), (), ("right",), emb.joint_names, limits,
            20.0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, (emb,),
        )
        target = ObjectGeometryView("obj", pose_world=Pose7D((0.25, -0.18, 0.18), (1, 0, 0, 0)),
                                    bbox_extents_m=(0.05, 0.05, 0.06))
        states = (JointState("right", emb.joint_names, (0.0,) * 29),)
        frames = [ObservationFrame(i, i * 0.2, spec.track, "cpu", True, {}, states, (target,), (), budget)
                  for i in range(8)]
        gateway = ReplayGatewayDouble(spec, frames)
        result = run_episode(PolicyClient(gateway))
        self.assertEqual(result.reason, "submitted_pending_judgment")
        self.assertGreater(gateway.actions[-1].targets_rad[-1][-1], 0.3)

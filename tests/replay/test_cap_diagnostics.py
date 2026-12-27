import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from cap_diagnostics import build_causal_diagnostics


def _robot(side):
    zero = (0., 0., 0.)
    return EmbodimentPublicSpec(
        "private", side, Pose7D(zero, (1., 0., 0., 0.)), ("a", "h"), ((-2., 2.),) * 2,
        "palm", ("tip",), 1, 1,
        (KinematicJointSpec("a", "base", "palm", "prismatic", zero, zero),
         KinematicJointSpec("h", "palm", "tip", "prismatic", (.2, 0., 0.), zero)),
    )


class CausalDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.scene = SimpleNamespace(
            split_name="train", embodiments=(_robot("left"), _robot("right")), target_indices=(1, 0),
            objects=({"bbox_extents_m": [.02] * 3}, {"bbox_extents_m": [.04] * 3}),
            task_metadata={"min_extract_z_m": .15},
        )
        poses = np.zeros((16, 2, 7))
        poses[:, :, 3] = 1
        poses[:, :, 0] = .2
        poses[:, :, 2] = .1
        poses[8:, 1, 2] = .18
        poses[10:, 0, 2] = .155
        self.record = SimpleNamespace(
            hz=10., hold_s=.2, q=np.zeros((16, 2, 2)), object_poses=poses,
            actions_applied=({"action_id": "0:home", "duration_s": .2, "targets_rad": [[0.] * 4]},
                             {"action_id": "1:lift", "duration_s": 2., "targets_rad": [[0., .2, 0., 0.]]}),
            link_names=("/World/left/robot0/link1_tip", "right_palm", "/World/Fixture/wall"),
            link_forces_n=np.zeros((16, 3, 3)), max_penetration_m=.001,
            task_metadata={"t5_body_hand_contact_n": [[1., 0.], [1., 1.], [1., 0.]]},
            hidden_object_props=({"private": "secret"},), termination_reason="/private/secret",
        )
        self.record.link_forces_n[4:8, 0, 2] = 3.
        self.record.link_forces_n[6, 1, 2] = 5.
        self.record.link_forces_n[9, 2, 0] = 12.
        self.record.q[5:, 1, 0] = .1

    def test_anonymous_targets_t5_tail_window_and_t6_hand_attribution(self):
        result = build_causal_diagnostics(self.scene, self.record, {"failures": ["not_extracted"]})
        self.assertEqual(result["executed_action_ticks"], 13)
        self.assertEqual(result["failure_stage"], "extract")
        self.assertEqual(result["first_failure_tick"], 13)
        self.assertEqual(result["first_failure_time_s"], 1.3)
        first, second = result["per_target"]
        self.assertEqual((first["role"], first["contact_ticks"], second["contact_ticks"]), ("target_0", 3, 1))
        self.assertTrue(first["extracted"])
        self.assertFalse(second["extracted"])
        left, right = result["per_hand"]
        self.assertEqual((left["side"], right["side"]), ("left", "right"))
        self.assertEqual((left["peak_upward_force_n"], right["peak_net_force_n"]), (3., 5.))
        self.assertEqual((left["contact_ticks"], right["contact_ticks"]), (4, 1))
        self.assertEqual((left["max_tracking_err_rad"], right["max_tracking_err_rad"]), (.2, .1))
        self.assertEqual(right["min_tip_to_target_m"], 0.)
        self.assertEqual(result["safety_hotspots"]["fixture_contact_n"], {"tick": 9, "value": 12.})
        self.assertEqual(result["safety_hotspots"]["arm_accel_rad_s2"], {"tick": 5, "value": 10.})
        self.assertIsNone(result["safety_hotspots"]["penetration_m"]["tick"])
        frames = result["keyframes"]
        self.assertEqual(len(frames), 8)
        self.assertTrue({0, 4, 5, 6, 8, 15} <= {f["tick"] for f in frames})
        body = json.dumps(result, allow_nan=False)
        self.assertLess(len(body), 6144)
        self.assertNotIn("private", body)
        self.assertNotIn("secret", body)

    def test_t7_reject_is_distinct_from_idle_timeout_and_policy_failure(self):
        self.record.actions_applied = ()
        for reason, expected in (("no collision-free box extraction trajectory", "planner_rejected"),
                                 ("completed", "zero_action_early_exit"), ("timeout", "budget_or_timeout"),
                                 ("policy_error", "policy_error"), ("/private/error", "zero_action_early_exit")):
            self.record.termination_reason = reason
            result = build_causal_diagnostics(self.scene, self.record, {"termination": "terminated"})
            self.assertEqual(result["executed_action_ticks"], 0)
            self.assertEqual(result["raw_termination_hint"], expected)
            if expected in ("planner_rejected", "zero_action_early_exit"):
                self.assertEqual(result["failure_stage"], "zero_action_planner_reject")

    def test_extraction_uses_world_bounds_and_full_hold(self):
        self.scene.task_metadata = {"extraction_aabb_m": [[.19, -.1, .15], [.21, .1, .17]]}
        self.record.object_poses[14:, 1, 0] = .4
        result = build_causal_diagnostics(self.scene, self.record, {"success": True})
        self.assertFalse(result["per_target"][0]["extracted"])
        self.assertEqual(result["failure_stage"], "success")
        self.assertIsNone(result["first_failure_tick"])
        self.record.object_poses[13, 1, 0] = .4
        result = build_causal_diagnostics(self.scene, self.record, {"success": True})
        self.assertTrue(result["per_target"][0]["extracted"])

    def test_missing_optional_data_sealed_guard_and_safety(self):
        result = build_causal_diagnostics(None, None, {})
        self.assertEqual(result["executed_action_ticks"], 0)
        self.record.task_metadata = {"penetration_m": [0.] * 3 + [.005] * 13}
        result = build_causal_diagnostics(self.scene, self.record, {}, SimpleNamespace(failed_checks=("penetration",)))
        self.assertEqual(result["failure_stage"], "safety_violation")
        self.assertEqual(result["first_failure_tick"], 3)
        self.scene.split_name = "sealed-test"
        self.assertEqual(build_causal_diagnostics(self.scene, self.record, {}), {})

    def test_robot_force_breach_uses_first_complete_per_channel_median(self):
        for channel in ("arm_contact_n", "hand_net_force_n"):
            with self.subTest(channel=channel):
                arm = np.zeros(16)
                net = np.zeros((16, 2))
                net[[0, 2], 0] = 200.
                net[[1, 3], 1] = 200.
                self.record.task_metadata.update(max_robot_force_n=100., hand_net_force_n=net,
                                                 arm_contact_n=arm, hand_scalar_force_n=net + 150.)
                self.record.task_metadata[channel][8:13] = 120.
                result = build_causal_diagnostics(self.scene, self.record, {"failures": ["excessive_robot_force"]})
                self.assertEqual(result["failure_stage"], "safety_violation")
                self.assertEqual(result["first_failure_tick"], 10)

    def test_first_safety_breach_uses_relevant_channel_before_peak(self):
        self.scene.task_metadata["max_fixture_contact_n"] = 5.
        self.record.link_forces_n[7, 2, 0] = 6.
        result = build_causal_diagnostics(self.scene, self.record, {"failures": ["wall_jamming"]})
        self.assertEqual(result["first_failure_tick"], 7)
        self.assertEqual(result["safety_hotspots"]["fixture_contact_n"]["tick"], 9)
        self.scene.task_metadata["max_cmd_hand_vel_rad_s"] = 1.
        result = build_causal_diagnostics(self.scene, self.record, {"failures": ["excessive_velocity"]})
        self.assertEqual(result["first_failure_tick"], 3)

    def test_phase_classification_from_public_failures_and_distance(self):
        self.record.link_forces_n.fill(0.)
        self.record.task_metadata.clear()
        for failure, expected in (("no_contact", "close"), ("lost_contact", "hold"), ("no_lift", "lift")):
            result = build_causal_diagnostics(self.scene, self.record, {"failures": [failure]})
            self.assertEqual(result["failure_stage"], expected)
        self.record.object_poses[:, :, 0] += .3
        result = build_causal_diagnostics(self.scene, self.record, {"failures": ["no_contact"]})
        self.assertEqual(result["failure_stage"], "approach")

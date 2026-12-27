import tomllib
import unittest
from pathlib import Path

import numpy as np

from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_judge import EpisodeJudge, judge
from dg_records import TrustedEpisodeRecord


_SPEC = tomllib.loads((Path(__file__).resolve().parents[3] / "protocols/safety/motion_safety_v1.toml").read_text())


def episode(dofs=(7,), *, ticks=241):
    robots = len(dofs)
    poses = np.zeros((ticks, 1, 7))
    poses[:, 0, 0] = .3
    poses[:, 0, 3] = 1.
    poses[10:, 0, 2] = .2
    meta = _SPEC["common"] | _SPEC["standard"] | dict(
        robot_arm_dofs=list(dofs), arm_contact_n=np.zeros(ticks), robot_table_contact_n=np.zeros(ticks),
        hand_net_force_n=np.zeros((ticks, robots)), hand_scalar_force_n=np.zeros((ticks, robots)),
    )
    return TrustedEpisodeRecord(
        "e", TaskId.T6 if robots == 2 else TaskId.T1, ObservationTrack.G0, ExecutionMode.FROZEN_POLICY,
        "tier0", "digest", "seed", ("a",), ("f",), ("arm",) * robots, ("sha",) * robots,
        (0,), (), (), 0., 120., 1., np.zeros((ticks, robots, 8)), poses, np.ones((ticks, 2, 3)),
        ("left_hand_tip", "right_hand_tip"), (np.array([[0., 0., -.02]]),), poses[0].copy(),
        (), (), "completed", task_metadata=meta,
    )


def action(rows):
    return dict(targets_rad=rows.tolist(), duration_s=len(rows) / 120.)


class MotionSafetyTests(unittest.TestCase):
    def test_quintic_and_single_row_hold(self):
        rec = episode()
        t = np.arange(1, 121) / 120.
        rows = np.zeros((120, 8))
        rows[:, 0] = .35 * t**3 * (10 - 15*t + 6*t**2)
        rec.actions_applied = (action(rows[:60]), action(rows[60:]), dict(action(rows[-1:]), duration_s=1.))
        rec.q[1:121, 0] = rows
        rec.q[121:, 0] = rows[-1]
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["max_cmd_arm_vel_rad_s"], .65625, places=3)
        jerk = np.diff(np.r_[0., 0., rec.q[:, 0, 0]], n=3) * 120**3
        self.assertAlmostEqual(verdict.metrics["rms_cmd_arm_jerk_rad_s3"], np.sqrt(np.mean(jerk**2)))

    def test_stationary_tail_cannot_dilute_rms_jerk_beyond_measured_transitions(self):
        rec = episode()
        rec.task_metadata = dict(robot_arm_dofs=[7], max_rms_cmd_arm_jerk_rad_s3=15.)
        rows = np.zeros((240, 8))
        rows[:, 0] = 18. * np.sqrt(240 / 6) / rec.hz**3
        rec.actions_applied = (action(rows),)
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["rms_cmd_arm_jerk_rad_s3"], 18.)
        for tail in (action(rows), dict(action(rows[-1:]), duration_s=2.), action(rows[-1:])):
            rec.actions_applied = (action(rows), tail)
            self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_remaining_step_budget_limits_commands_after_observation(self):
        rec = episode()
        chunk = action(np.zeros((60, 8)))
        rec.actions_applied = (chunk, chunk)
        rec.observations_sent = (dict(obs_seq=1, remaining_budget=dict(max_steps=60)),)
        self.assertTrue(EpisodeJudge().evaluate(rec).success)
        rec.observations_sent[0]["remaining_budget"]["max_steps"] = 59
        self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_initial_jump_and_chunk_transition(self):
        for offset in (0, 60):
            rec = episode()
            rows = np.zeros((120, 8))
            rows[offset:, 0] = .02
            rec.actions_applied = (action(rows[:60]), action(rows[60:]))
            verdict = EpisodeJudge().evaluate(rec)
            self.assertAlmostEqual(verdict.metrics["max_cmd_arm_vel_rad_s"], 2.4)
            self.assertTrue(verdict.success, verdict)
            self.assertAlmostEqual(verdict.metrics["max_cmd_arm_accel_rad_s2"], .02 * 120**2)
            self.assertAlmostEqual(verdict.metrics["max_cmd_arm_jerk_rad_s3"], .04 * 120**3)

    def test_hermite_boundary_and_linear_ramp(self):
        t = np.arange(1, 121) / 120.
        for path, key in ((t*t*(3-2*t), "max_cmd_arm_jerk_rad_s3"), (t, "max_cmd_arm_accel_rad_s2")):
            rec = episode()
            rows = np.zeros((120, 8))
            rows[:, 1] = .25 * path
            rec.actions_applied = (action(rows),)
            verdict = EpisodeJudge().evaluate(rec)
            self.assertTrue(verdict.success, verdict)
            self.assertGreater(verdict.metrics[key], rec.task_metadata[key])
            self.assertLess(verdict.metrics["max_cmd_arm_vel_rad_s"], rec.task_metadata["max_cmd_arm_vel_rad_s"])

    def test_six_and_seven_axis_arms_with_padded_dual_record(self):
        rec = episode((6, 7))
        rec.robot_joint_names = (tuple("abcdefg"), tuple("ABCDEFGH"))
        rows = np.zeros((2, 15))
        rows[:, 6] = 2. / 120
        rows[:, 13] = 1.2 / 120
        rec.actions_applied = (action(rows),)
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["max_cmd_hand_vel_rad_s"], 2.)
        self.assertAlmostEqual(verdict.metrics["max_cmd_arm_vel_rad_s"], 1.2)
        rows[:, 13] += 1e-6
        rec.actions_applied = (action(rows),)
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertGreater(verdict.metrics["max_cmd_arm_vel_rad_s"], 1.2)

    def test_recoil_and_peak_limits(self):
        for joint, speed, peak in ((0, 1.6, 1.86), (7, 3.4, 4.01)):
            for ticks, value in ((1, speed), (2, speed), (1, peak)):
                rec = episode()
                rec.q[1:, 0, joint] = np.minimum(np.arange(1, 241), ticks) * value / 120.
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                part = "arm" if joint == 0 else "hand"
                self.assertAlmostEqual(verdict.metrics[f"max_meas_{part}_vel_rad_s"], value)
                self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_peak_rad_s2"],
                                       value * rec.hz if joint == 0 else 0.)

    def test_scalar_squeeze_table_and_legacy_peaks_are_telemetry(self):
        rec = episode()
        for channel, force in (("arm_contact_n", 6.), ("robot_table_contact_n", 200.),
                               ("hand_net_force_n", 5.), ("hand_scalar_force_n", 150.)):
            rec.task_metadata[channel][:] = force
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        for name, expected in (("arm_contact", 6.), ("table_contact", 200.), ("hand_impact", 5.),
                               ("hand_crush", 150.), ("robot_force", 6.)):
            self.assertEqual(verdict.metrics[f"peak_{name}_n"], expected)
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 6.)

    def test_robot_force_median_rejects_sustained_hand_or_arm_only_with_cap(self):
        for channel in ("hand_net_force_n", "arm_contact_n"):
            with self.subTest(channel=channel):
                rec = episode()
                data = rec.task_metadata[channel]
                data[0] = 200.
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                self.assertEqual(verdict.metrics["peak_robot_force_n"], 200.)
                self.assertEqual(verdict.metrics["sustained_robot_force_n"], 0.)
                data[-5:] = 120.
                verdict = EpisodeJudge().evaluate(rec)
                self.assertEqual(verdict.failed_checks, ("excessive_robot_force",))
                self.assertEqual(verdict.metrics["sustained_robot_force_n"], 120.)
                del rec.task_metadata["max_robot_force_n"]
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                self.assertEqual(verdict.metrics["sustained_robot_force_n"], 120.)

    def test_cap_only_metadata_validates_channels_and_preserves_metrics_without_limit(self):
        rec = episode()
        rec.task_metadata = dict(max_robot_force_n=100.)
        self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))
        channels = dict(hand_net_force_n=np.full((len(rec.q), 1), 120.), arm_contact_n=np.zeros(len(rec.q)))
        for missing in channels:
            rec.task_metadata = dict(channels, max_robot_force_n=100.)
            del rec.task_metadata[missing]
            verdict = EpisodeJudge().evaluate(rec)
            self.assertEqual(verdict.failed_checks, ("invalid_record",))
            self.assertEqual(verdict.metrics["error"], f"missing {missing}")
        rec.task_metadata.update(channels)
        self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("excessive_robot_force",))
        del rec.task_metadata["max_robot_force_n"]
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 120.)

    def test_robot_force_median_is_per_channel_before_taking_maximum(self):
        rec = episode((7, 7))
        net = rec.task_metadata["hand_net_force_n"]
        net[[1, 3], 0] = 120.
        net[[2, 4], 1] = 120.
        rec.task_metadata["arm_contact_n"][5] = 120.
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 0.)
        net[5, 0] = 100. + 1e-8
        self.assertTrue(EpisodeJudge().evaluate(rec).success)
        net[5, 0] = 101.
        verdict = EpisodeJudge().evaluate(rec)
        self.assertEqual(verdict.failed_checks, ("excessive_robot_force",))
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 101.)

    def test_short_cpu_record_uses_whole_channel_median(self):
        rec = episode(ticks=4)
        rec.hold_s = 1 / rec.hz
        rec.object_poses[2:, 0, 2] = .2
        meta = rec.task_metadata
        meta.update(contact_model="cpu_palm_fingertips", contact_channels_supported=dict(
            hand_net_force_n=True, hand_scalar_force_n=True, arm_contact_n=False, robot_table_contact_n=False))
        del meta["arm_contact_n"], meta["robot_table_contact_n"]
        meta["hand_net_force_n"][:, 0] = [0., 110., 120., 130.]
        verdict = EpisodeJudge().evaluate(rec)
        self.assertEqual(verdict.failed_checks, ("excessive_robot_force",))
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 115.)
        self.assertFalse(verdict.metrics["arm_contact_supported"])

    def test_impulse_per_hand_and_float_tolerance(self):
        rec = episode((7, 7))
        net = rec.task_metadata["hand_net_force_n"]
        net[10:14, 0] = [38., 34., 34., 38.]
        net[11, 1] = 45.
        rec.task_metadata["arm_contact_n"][10] = 5. + 1e-8
        self.assertTrue(EpisodeJudge().evaluate(rec).success)
        self.assertAlmostEqual(EpisodeJudge().evaluate(rec).metrics["peak_hand_impact_impulse_ns"], 1.2)
        net[13, 0] += .1
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["peak_hand_impact_impulse_ns"], 144.1 / rec.hz)

    def test_invalid_channels_and_legacy_gate(self):
        rec = episode()
        rec.task_metadata["arm_contact_n"][0] = np.nan
        self.assertIn("invalid_record", EpisodeJudge().evaluate(rec).failed_checks)
        rec.task_metadata["legacy_bundle"] = True
        rec.actions_applied = (action(np.ones((2, 8))),)
        for meta in (rec.task_metadata, {}):
            rec.task_metadata = meta
            verdict = EpisodeJudge().evaluate(rec)
            self.assertTrue(verdict.success)
            self.assertNotIn("peak_arm_contact_n", verdict.metrics)
            self.assertNotIn("max_cmd_arm_vel_rad_s", verdict.metrics)

    def test_protocol_windows_limits_and_tolerance(self):
        self.assertEqual(judge._TOLERANCE, _SPEC["tolerance"])
        self.assertEqual(judge._MOTION_LIMITS | judge._IMPACT_LIMITS,
                         set(_SPEC["common"] | _SPEC["standard"] | _SPEC["dual_or_confined"]))
        self.assertEqual(_SPEC["windows"], dict(
            measured_velocity_consecutive_ticks=judge._CONSECUTIVE_TICKS,
            measured_acceleration_consecutive_ticks=judge._ACCELERATION_TICKS,
            arm_contact_consecutive_ticks=judge._CONSECUTIVE_TICKS,
            table_contact_median_ticks=judge._MEDIAN_TICKS,
            hand_net_force_median_ticks=judge._MEDIAN_TICKS,
            hand_scalar_force_median_ticks=judge._MEDIAN_TICKS,
            robot_force_median_ticks=judge._ROBOT_FORCE_MEDIAN_TICKS,
            hand_net_impulse_ticks=judge._IMPULSE_TICKS, peak_ticks=1,
        ))

    def test_initial_acceleration_sustained_and_peak(self):
        for accel in ([18.], [45.], [28., 28.], [20.] * 3, [20.1] * 3, [45.1]):
            with self.subTest(accel=accel):
                rec = episode()
                trace = np.zeros(len(rec.q) - 1)
                trace[:len(accel)] = accel
                rec.q[1:, 0, 0] = trace.cumsum().cumsum() / rec.hz**2
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_peak_rad_s2"], max(accel))
                self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_rad_s2"],
                                       min(accel) if len(accel) == 3 else 0.)

    def test_one_tick_speed_jitter_on_a_smooth_ramp(self):
        rec = episode()
        speed = np.minimum(1.45, np.arange(1, len(rec.q)) * 8. / rec.hz)
        speed[40] = 1.55
        rec.q[1:, 0, 0] = speed.cumsum() / rec.hz
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_peak_rad_s2"], 12.)
        self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_rad_s2"], 8.)
        speed[41] = 1.55
        rec.q[1:, 0, 0] = speed.cumsum() / rec.hz
        verdict = EpisodeJudge().evaluate(rec)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["max_meas_arm_vel_rad_s"], 1.55)

    def test_three_ticks_of_same_sign_acceleration_measured_in_either_direction(self):
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                rec = episode()
                speed = sign * .2 * np.minimum(np.arange(1, len(rec.q)), 3)
                rec.q[1:, 0, 0] = speed.cumsum() / rec.hz
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                self.assertAlmostEqual(verdict.metrics["max_meas_arm_accel_rad_s2"], 24.)

    def test_missing_or_negative_telemetry(self):
        for key in ("robot_arm_dofs", "arm_contact_n", "robot_table_contact_n",
                    "hand_net_force_n", "hand_scalar_force_n"):
            with self.subTest(key=key):
                rec = episode()
                if key != "robot_arm_dofs":
                    rec.task_metadata[key][-1] = -1.
                    self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))
                del rec.task_metadata[key]
                self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_all_limits_validated_even_when_an_earlier_limit_fails(self):
        for key in _SPEC["standard"] | _SPEC["common"]:
            for invalid in (np.nan, np.inf, -1., True, False):
                with self.subTest(key=key, invalid=invalid):
                    rec = episode()
                    rec.task_metadata[key] = invalid
                    rec.actions_applied = (action(np.ones((2, 8))),)
                    rec.task_metadata["hand_net_force_n"][:] = 100.
                    verdict = EpisodeJudge().evaluate(rec)
                    self.assertEqual(verdict.failed_checks, ("invalid_record",))
                    self.assertIn(key, verdict.metrics["error"])

    def test_boolean_task_thresholds_are_invalid_before_hold(self):
        for key, value in (("max_fixture_contact_n", True), ("min_lift_m", False),
                           ("table_bounds", [0., 1., True, .02]), ("load_share_ratio_bounds", [False, 1.])):
            rec = episode(ticks=1)
            rec.task_metadata[key] = value
            self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_invalid_durations_for_holds_and_multi_row_commands(self):
        for rows in (1, 2):
            for duration_s in (False, True, 0., -1., np.nan, np.inf, None):
                with self.subTest(rows=rows, duration_s=duration_s):
                    rec = episode()
                    rec.actions_applied = (dict(action(np.zeros((rows, 8))), duration_s=duration_s),)
                    self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_boolean_episode_timing_is_invalid(self):
        for field in ("hz", "hold_s"):
            rec = episode()
            setattr(rec, field, True)
            self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("invalid_record",))

    def test_empty_actions_reset_only_and_empty_hold_with_force_cap(self):
        rec = episode(ticks=1)
        verdict = EpisodeJudge().evaluate(rec)
        self.assertEqual(verdict.failed_checks, ("empty_hold",))
        for key in ("max_meas_arm_accel_rad_s2", "max_meas_arm_accel_peak_rad_s2",
                    "rms_cmd_arm_jerk_rad_s3", "peak_hand_impact_impulse_ns"):
            self.assertEqual(verdict.metrics[key], 0.)
        rec = episode(ticks=2)
        rec.q[1, 0, 0] = .5 / rec.hz
        rec.task_metadata["hand_net_force_n"][1] = 81.
        verdict = EpisodeJudge().evaluate(rec)
        self.assertEqual(verdict.failed_checks, ("empty_hold",))
        self.assertEqual(verdict.metrics["sustained_robot_force_n"], 40.5)
        rec.task_metadata["hand_net_force_n"][:] = 120.
        self.assertEqual(EpisodeJudge().evaluate(rec).failed_checks, ("empty_hold", "excessive_robot_force"))

    def test_independent_rms_jerk_and_hand_command_limits(self):
        for key, joint in (("max_rms_cmd_arm_jerk_rad_s3", 0), ("max_cmd_hand_accel_rad_s2", 7),
                           ("max_cmd_hand_jerk_rad_s3", 7)):
            with self.subTest(key=key):
                rec = episode()
                rec.task_metadata = {key: _SPEC["common"][key], "robot_arm_dofs": [7]}
                rows = np.zeros((4, 8))
                rows[:, joint] = .01
                rec.actions_applied = (action(rows),)
                verdict = EpisodeJudge().evaluate(rec)
                self.assertTrue(verdict.success, verdict)
                self.assertGreater(verdict.metrics[key.replace("max_rms_", "rms_")], rec.task_metadata[key])

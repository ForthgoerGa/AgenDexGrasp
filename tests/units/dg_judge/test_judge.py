import math
import unittest

import numpy as np

from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_judge import EpisodeJudge, compare_paired_runs, wilson_ci95
from dg_records import TrustedEpisodeRecord, TrustedJudge


def record(task=TaskId.T1, robots=1):
    poses = np.zeros((6, 2, 7))
    poses[:, :, 0] = [0.3, 0.5]
    poses[:, :, 2] = 0.03
    poses[:, :, 3] = 1
    poses[2:, 0, 2] = 0.2
    forces = np.zeros((6, 3, 3))
    forces[:, :, 2] = 1
    return TrustedEpisodeRecord(
        "e", task, ObservationTrack.G0, ExecutionMode.FROZEN_POLICY, "dev", "digest", "seed",
        ("a", "b"), ("f", "g"), ("arm",) * robots, ("sha",) * robots,
        (0,), (), (), 0., 10., 0.21, np.zeros((6, robots, 2)), poses, forces,
        ("left_hand_tip", "right_hand_tip", "arm"), (np.array([[0., 0., -0.02]]),) * 2,
        poses[0].copy(), (), (), "completed",
    )


def hold_record(task: TaskId = TaskId.T1) -> TrustedEpisodeRecord:
    r = record(task, 2 if task == TaskId.T6 else 1)
    r.hz, r.hold_s = 120., 1.
    for field in ("q", "object_poses", "link_forces_n"):
        data = getattr(r, field)
        setattr(r, field, np.concatenate((data[:2], np.repeat(data[-1:], 121, axis=0))))
    return r


def t5_hold_record(n: int, gaps: list[int] | range) -> TrustedEpisodeRecord:
    r = hold_record(TaskId.T5)
    r.object_poses = np.repeat(r.object_poses[:, :1], n, axis=1)
    r.spawn_poses = r.object_poses[0].copy()
    r.asset_ids = ("a", "b", "c")[:n]
    r.family_ids = ("f",) * n
    r.object_vertices_local = (r.object_vertices_local[0],) * n
    r.target_indices = tuple(range(n))
    direct = np.ones((121, n))
    if n == 3:
        direct[:, 2] = 0.
        pair = np.zeros((121, n, n))
        pair[:, 1, 2] = 1.
        pair[gaps, 1, 2] = 0.
        r.task_metadata["t5_pair_contact_n"] = pair.tolist()
    else:
        direct[gaps, 1] = 0.
    r.task_metadata["t5_body_hand_contact_n"] = direct.tolist()
    return r


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.judge = EpisodeJudge()

    def assertFailure(self, r, reason):
        verdict = self.judge.evaluate(r)
        self.assertFalse(verdict.success)
        self.assertIn(reason, verdict.failed_checks)

    def success_metrics(self, r):
        verdict = self.judge.evaluate(r)
        self.assertTrue(verdict.success, verdict)
        self.assertEqual(verdict.failed_checks, ())
        return verdict.metrics

    def test_dispatch_all_tasks(self):
        self.assertIsInstance(self.judge, TrustedJudge)
        for task in TaskId:
            with self.subTest(task=task):
                verdict = self.judge.evaluate(record(task, 2 if task == TaskId.T6 else 1))
                self.assertTrue(verdict.success, verdict)

    def test_mutated_invalid_record(self):
        for attr in ("q", "object_poses", "link_forces_n", "spawn_poses"):
            r = record()
            getattr(r, attr).flat[0] = np.nan
            self.assertFailure(r, "invalid_record")
        r = record()
        r.object_poses[-1, 0, 3] = 0
        self.assertFailure(r, "invalid_record")
        r = record()
        r.max_penetration_m = np.nan
        self.assertFailure(r, "invalid_record")

    def test_reset_and_penetration(self):
        r = record()
        r.spawn_poses[0, 1] = 0.03
        r.max_penetration_m = 0.002
        self.assertTrue(self.judge.evaluate(r).success)
        r.spawn_poses[0, 1] += 1e-4
        r.max_penetration_m += 1e-4
        self.assertFailure(r, "reset_drift")
        r.spawn_poses[0, 1] = 0.
        self.assertAlmostEqual(self.success_metrics(r)["max_penetration_m"], .0021)

    def test_interval_includes_both_endpoints(self):
        r = record()
        r.object_poses[-4, 0, 2] = 0.03
        self.assertFailure(r, "lost_lift")
        r.hold_s = 0.2
        self.assertTrue(self.judge.evaluate(r).success)
        r.hold_s = 0.6
        self.assertFailure(r, "empty_hold")

    def test_lift_override_and_multiple_targets(self):
        r = record()
        r.task_metadata["lift_m"] = 0.18
        self.assertFailure(r, "no_lift")
        r.task_metadata.clear()
        r.task_metadata["min_lift_m"] = 0.18
        self.assertFailure(r, "no_lift")
        r.task_metadata.clear()
        r.task_metadata["min_clearance_m"] = 0.25
        self.assertAlmostEqual(self.success_metrics(r)["min_clearance_m"], .18)
        r.task_metadata.clear()
        r.target_indices = (0, 1)
        self.assertFailure(r, "no_lift")

    def test_max_tilt_override_on_non_t6(self):
        r = record(TaskId.T2)
        r.task_metadata["max_tilt_deg"] = 15.0
        a = math.radians(8.0)
        r.object_poses[-2, 0, 3:] = [math.cos(a), math.sin(a), 0, 0]
        self.assertAlmostEqual(self.success_metrics(r)["max_tilt_deg"], 16.)

    def test_rotated_lowest_vertex(self):
        r = record()
        r.object_vertices_local = (np.array([[0.12, 0., 0.]]), r.object_vertices_local[1])
        self.assertTrue(self.judge.evaluate(r).success)
        r.object_poses[-2, 0, 3:] = [math.sqrt(0.5), 0, math.sqrt(0.5), 0]
        self.assertAlmostEqual(self.success_metrics(r)["min_clearance_m"], .08)

    def test_no_contact_and_intermittent_contact(self):
        r = record()
        r.link_forces_n[:, :2, 2] = 0.01
        self.assertFailure(r, "no_contact")
        r.link_forces_n[-3:, 0, 1] = 1
        self.assertFailure(r, "lost_contact")

    def test_only_an_extra_object_held_above_lift_for_the_entire_window_fails(self):
        for task in (TaskId.T1, TaskId.T3, TaskId.T4):
            with self.subTest(task=task):
                r = record(task)
                if task == TaskId.T4:
                    r.forbidden_indices = (1,)
                r.object_poses[1, 1, 2] = .3
                self.success_metrics(r)
                r.object_poses[-3:, 1, 2] = .3
                self.success_metrics(r)
                r.object_poses[-4, 1, 2] = .3
                self.assertFailure(r, "extra_pick")

    def test_forbidden_and_protected_displacements_are_telemetry(self):
        r = record(TaskId.T4)
        r.forbidden_indices = (1,)
        r.protected_indices = (1,)
        r.object_poses[1, 1, 1] = .011
        r.object_poses[2:, 1, 2] += .09
        metrics = self.success_metrics(r)
        self.assertAlmostEqual(metrics["max_forbidden_disp_m"], .09)
        self.assertAlmostEqual(metrics["max_protected_disp_m"], .09)
        r.forbidden_indices = ()
        self.assertNotIn("max_forbidden_disp_m", self.success_metrics(r))
        r.object_poses[2:, 1, 2] = .3
        self.assertFailure(r, "extra_pick")
        r.protected_indices = ()
        self.assertNotIn("max_protected_disp_m", self.success_metrics(r))

    def test_protected_nudge_passes_but_held_lift_is_an_extra_pick(self):
        for task in (TaskId.T5, TaskId.T7):
            with self.subTest(task=task):
                r = hold_record(task)
                r.protected_indices = (1,)
                r.object_poses[2:, 1, 2] += .02
                self.assertAlmostEqual(self.success_metrics(r)["max_protected_disp_m"], .02)
                r.object_poses[2:, 1, 2] += .10
                self.assertEqual(self.judge.evaluate(r).failed_checks, ("extra_pick",))

    def test_external_support_uses_three_ticks_only_within_hold(self):
        r = hold_record()
        r.link_names = ("left_hand_tip", "right_hand_tip", "table")
        loads = r.link_forces_n[:, 2, 2]
        loads[2:] = .05
        loads[2] = 20.
        self.success_metrics(r)
        loads[4] = .051
        self.assertFailure(r, "external_support")
        loads[2:5] = .051
        self.assertFailure(r, "external_support")
        r.hold_s = 1. / r.hz
        loads[-1] = .051
        self.assertFailure(r, "external_support")

    def test_external_support_tolerates_ten_percent_but_rejects_periodic_propping(self):
        r = hold_record()
        r.link_names = ("left_hand_tip", "right_hand_tip", "table")
        loads = r.link_forces_n[-121:, 2, 2]
        loads[:] = 0.
        loads[:120:10] = 10.
        self.success_metrics(r)
        loads[-1] = 10.
        self.assertFailure(r, "external_support")
        loads[-1] = 0.
        loads[:120] = [10., 0., 0.] * 40
        self.assertFailure(r, "external_support")

    def test_contact_and_support_dropout_limits_in_121_frame_hold(self):
        for failure in ("lost_contact", "left_no_contact", "right_no_contact",
                        "missing_direct_support", "support_chain"):
            for gaps, lost in (([0], False), (range(117, 121), False), (range(5), True),
                               (range(0, 120, 10), False), (range(0, 121, 10), True)):
                with self.subTest(failure=failure, gaps=gaps):
                    if failure in ("missing_direct_support", "support_chain"):
                        r = t5_hold_record(3 if failure == "support_chain" else 2, gaps)
                    else:
                        r = hold_record(TaskId.T1 if failure == "lost_contact" else TaskId.T6)
                        hand = {"lost_contact": slice(2), "left_no_contact": 0, "right_no_contact": 1}[failure]
                        r.link_forces_n[-121:][gaps, hand] = 0.
                    if lost:
                        self.assertEqual(self.judge.evaluate(r).failed_checks, (failure,))
                    else:
                        self.assertEqual(self.success_metrics(r)["hold_frames"], 121)

    def test_staggered_four_tick_gaps_break_simultaneous_contact(self):
        r = hold_record(TaskId.T6)
        r.link_forces_n[-8:-4, 0] = 0.
        r.link_forces_n[-4:, 1] = 0.
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("lost_contact",))
        r = t5_hold_record(2, range(4))
        for tick in range(4, 8):
            r.task_metadata["t5_body_hand_contact_n"][tick][0] = 0.
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("missing_direct_support",))

    def test_ragged_support_metadata_and_unmediated_brief_contact(self):
        for channel in ("t5_body_hand_contact_n", "t5_pair_contact_n"):
            r = t5_hold_record(3, [])
            r.task_metadata[channel][-1].pop()
            self.assertFailure(r, "invalid_support_metadata")
        r = t5_hold_record(3, range(121))
        r.task_metadata["t5_body_hand_contact_n"][0][2] = 1.
        verdict = self.judge.evaluate(r)
        self.assertEqual(verdict.failed_checks, ("support_chain",))
        self.assertEqual(verdict.metrics["mediated_supported_targets"], 0)

    def test_t5_chain_dropout_is_measured_across_targets(self):
        r = t5_hold_record(3, range(3))
        for tick in (3, 4):
            r.task_metadata["t5_body_hand_contact_n"][tick][0] = 0.
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("support_chain",))

    def test_table_bounds(self):
        for axis, value in ((0, 0.09), (0, 0.86), (1, -0.46), (2, -0.021)):
            r = record()
            r.object_poses[1, 1, axis] = value
            self.assertFailure(r, "spill")
            r.task_metadata["table_bounds"] = (0, 1, 1, 0.1)
            self.assertTrue(self.judge.evaluate(r).success)

    def test_table_spill_uses_rotated_center_and_bottom_for_every_object(self):
        for idx in (0, 1):
            r = record()
            r.object_vertices_local = (np.array([[.04, 0., -.02], [.08, 0., 0.]]),) * 2
            r.object_poses[1, idx, 0] = .08
            self.assertTrue(self.judge.evaluate(r).success)
            r.object_poses[1, idx, 0] = .14
            r.object_poses[1, idx, 3:] = [0., 0., 0., 1.]
            self.assertFailure(r, "spill")
            r.object_poses[1, idx, 0] = .3
            r.object_poses[1, idx, 2] = -.001
            self.assertFailure(r, "spill")

    def test_t6_support_and_load_per_frame(self):
        self.assertFailure(record(TaskId.T6), "requires_two_robots")
        r = record(TaskId.T6, 2)
        r.link_forces_n[-1, 0, 2] = 0
        self.assertFailure(r, "left_no_contact")
        r.link_forces_n[-1, :2, 2] = [-.5, 1.]
        r.link_forces_n[-2, :2, 2] = [1., -.5]
        r.link_forces_n[-3, :2, 2] = [1., -1.]
        metrics = self.success_metrics(r)
        self.assertEqual(metrics["min_left_share"], -1.)
        self.assertEqual(metrics["max_left_share"], 2.)
        r.link_forces_n[-4:, :2, 2] = [4., 1.]
        self.assertAlmostEqual(self.success_metrics(r)["min_left_share"], .8)

    def test_t6_tilt(self):
        r = record(TaskId.T6, 2)
        a = math.radians(5)
        r.object_poses[-2, 0, 3:] = [math.cos(a), math.sin(a), 0, 0]
        self.assertAlmostEqual(self.success_metrics(r)["max_tilt_deg"], 10.)

    def test_t6_usd_links_and_t5_support_graph(self):
        r6 = record(TaskId.T6, 2)
        r6.link_names = ("/World/Table", "/World/left/left_hand_tip", "/World/right/right_hand_tip")
        self.assertFailure(r6, "external_support")
        r6.link_forces_n[:, 0, :] = 0.0
        v6 = self.judge.evaluate(r6)
        self.assertTrue(v6.success, v6)

        r5 = record(TaskId.T5, 1)
        r5.object_poses = np.repeat(r5.object_poses[:, :1, :], 3, axis=1)
        r5.object_poses[:, 1, 0] = 0.35
        r5.object_poses[:, 2, 0] = 0.40
        r5.spawn_poses = r5.object_poses[0].copy()
        r5.asset_ids = ("a", "b", "c")
        r5.family_ids = ("f", "f", "f")
        r5.object_vertices_local = (r5.object_vertices_local[0],) * 3
        r5.target_indices = (0, 1, 2)
        r5.task_metadata["t5_body_hand_contact_n"] = np.array([[2.0, 2.0, 0.0]] * 6).tolist()
        pair = np.zeros((6, 3, 3), dtype=np.float64)
        pair[:, 1, 2] = 1.0
        pair[:, 2, 1] = 1.0
        r5.task_metadata["t5_pair_contact_n"] = pair.tolist()
        v5 = self.judge.evaluate(r5)
        self.assertTrue(v5.success, v5)
        self.assertEqual(v5.metrics["direct_supported_targets"], 2)
        self.assertEqual(v5.metrics["mediated_supported_targets"], 1)
        r5.task_metadata["t5_pair_contact_n"] = np.zeros((6, 3, 3), dtype=np.float64).tolist()
        self.assertFailure(r5, "support_chain")

    def test_statistics(self):
        self.assertAlmostEqual(wilson_ci95(5, 10)[0], 0.236593, places=6)
        self.assertEqual(wilson_ci95(0, 1)[0], 0)
        self.assertEqual(wilson_ci95(1, 1)[1], 1)
        for k, n in ((0, 0), (-1, 1), (3, 2)):
            with self.assertRaises(ValueError):
                wilson_ci95(k, n)
        self.assertEqual(compare_paired_runs([1, 1, 0, 0, 0], [0, 1, 1, 1, 0]),
                         dict(rescued=2, regressed=1, retained=1, lost=1, union_count=4, net_gain=1))
        with self.assertRaises(ValueError):
            compare_paired_runs([True], [])

    def test_t5_invalid_metadata_fails_closed_and_ignores_non_targets(self):
        r = record(TaskId.T5, 1)
        r.object_poses = np.repeat(r.object_poses[:, :1, :], 4, axis=1)
        for col in range(4):
            r.object_poses[:, col, 0] = 0.3 + 0.05 * col
        r.spawn_poses = r.object_poses[0].copy()
        r.asset_ids = ("a", "b", "c", "d")
        r.family_ids = ("f", "f", "f", "f")
        r.object_vertices_local = (r.object_vertices_local[0],) * 4
        r.target_indices = (0, 1, 2)

        r.task_metadata["t5_body_hand_contact_n"] = np.array([[2.0, 2.0, 0.0]] * 2).tolist()
        self.assertFailure(r, "invalid_support_metadata")

        bh_nan = np.array([[2.0, 2.0, 0.0]] * 6)
        bh_nan[-1, 0] = np.nan
        r.task_metadata["t5_body_hand_contact_n"] = bh_nan.tolist()
        self.assertFailure(r, "invalid_support_metadata")

        r.task_metadata["t5_body_hand_contact_n"] = np.array([[2.0, 2.0, 0.0]] * 6).tolist()
        r.task_metadata["t5_pair_contact_n"] = np.zeros((2, 4, 4), dtype=np.float64).tolist()
        self.assertFailure(r, "invalid_support_metadata")

        pair = np.zeros((6, 4, 4), dtype=np.float64)
        pair[:, 2, 3] = 2.0
        pair[:, 3, 2] = 2.0
        pair[:, 0, 3] = 2.0
        pair[:, 3, 0] = 2.0
        r.task_metadata["t5_pair_contact_n"] = pair.tolist()
        self.assertFailure(r, "support_chain")

    def test_workbench_table_shadowhand_links_and_tabletop_v1_bounds(self):
        r = record()
        r.link_names = ("/World/right/robot0/link8_ffproximal", "/World/Table/Worktop")
        r.link_forces_n = np.zeros((6, 2, 3), dtype=np.float64)
        r.link_forces_n[:, 0, 2] = 2.0
        self.assertTrue(self.judge.evaluate(r).success)
        r.link_forces_n[-4:, 1, 2] = 0.2
        self.assertFailure(r, "external_support")

        t6 = record(TaskId.T6, robots=2)
        t6.link_names = (
            "/World/left/robot1/link8_left_hand_thumb_tip",
            "/World/right/robot0/link8_ffdistal",
            "/World/right/robot0/link1_link1",
        )
        t6.link_forces_n = np.zeros((6, 3, 3), dtype=np.float64)
        t6.link_forces_n[:, 0, 2] = 2.0
        t6.link_forces_n[:, 1, 2] = 2.0
        t6.link_forces_n[:, 2, 2] = 5.0
        t6.task_metadata["load_share_ratio_bounds"] = [0.4, 0.6]
        verdict = self.judge.evaluate(t6)
        self.assertTrue(verdict.success, verdict)
        t6.task_metadata["load_share_ratio_bounds"] = [0.6, 0.8]
        self.assertAlmostEqual(self.success_metrics(t6)["max_left_share"], .5)

        edge = record()
        edge.object_poses[:, 0, 0] = 0.90
        edge.spawn_poses[0, 0] = 0.90
        self.assertFailure(edge, "spill")
        edge.task_metadata["environment_id"] = "tabletop_v1"
        self.assertTrue(self.judge.evaluate(edge).success)

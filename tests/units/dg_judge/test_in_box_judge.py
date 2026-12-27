import itertools
import unittest

import numpy as np

from dg_contracts import TaskId
from dg_judge import EpisodeJudge
from test_judge import record


class InBoxJudgeTests(unittest.TestCase):
    def setUp(self):
        self.judge = EpisodeJudge()
        r = self.r = record(TaskId.T7)
        r.hz = 3.
        r.hold_s = 1.
        r.link_names = ("hand", "/World/Fixture/bottom", "/World/Fixture/x_min")
        r.link_forces_n[:, 1:] = 0.
        r.object_poses[:, 0, 0] = 0.48
        r.spawn_poses[0, 0] = 0.48
        r.object_poses[2:, 0, 2] = 0.235
        r.task_metadata.update(scene_type="deep_box", require_clear_extraction_zone=True,
                               min_extract_z_m=0.215, max_fixture_contact_n=20.,
                               box_bounds_xy_m=[[0.31, -0.14], [0.65, 0.14]])

    def test_full_hold_includes_first_frame_and_all_rotated_targets(self):
        r = self.r
        self.assertTrue(self.judge.evaluate(r).success)
        r.target_indices = (0, 1)
        r.object_poses[2:, 1, 2] = 0.235
        r.object_vertices_local = (r.object_vertices_local[0], np.array([[0.03, 0., -0.02]]))
        self.assertTrue(self.judge.evaluate(r).success)
        r.object_poses[2, 1, 3:] = np.array([1., 0., 1., 0.]) / np.sqrt(2)
        self.assertIn("not_extracted", self.judge.evaluate(r).failed_checks)
        r.task_metadata["require_clear_extraction_zone"] = False
        self.assertTrue(self.judge.evaluate(r).success)

    def test_support_threshold_and_no_fixture_as_hand(self):
        r = self.r
        r.link_forces_n[2, 2, 0] = 0.05
        self.assertTrue(self.judge.evaluate(r).success)
        r.link_forces_n[2, 2, 0] += 0.001
        self.assertTrue(self.judge.evaluate(r).success)
        r.link_forces_n[3, 2, 0] = .051
        r.link_forces_n[2, 0] = 0.
        self.assertEqual(set(self.judge.evaluate(r).failed_checks), {"external_support", "lost_contact"})

    def test_target_support_channel_separates_palm_load_from_fixture_support(self):
        r = self.r
        r.link_names = ("hand", "/World/Fixture/floor", "/World/TargetSupport/fixture")
        r.link_forces_n[2, 1, 0] = .051
        self.assertTrue(self.judge.evaluate(r).success)
        for scene_type, limit in (("shelf", 10.), ("deep_box", 20.)):
            r.task_metadata.update(scene_type=scene_type, max_fixture_contact_n=limit)
            r.link_forces_n[2:, 1, 0] = limit + .01
            verdict = self.judge.evaluate(r)
            self.assertTrue(verdict.success, verdict)
            self.assertAlmostEqual(verdict.metrics["peak_fixture_contact_n"], limit + .01)
        r.link_forces_n[2:5, 1:, 0] = .051
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("external_support",))
        r.link_names = ("arm", *r.link_names[1:])
        r.link_forces_n[2, 0] = 0.
        self.assertEqual(set(self.judge.evaluate(r).failed_checks), {"external_support", "lost_contact"})

    def test_non_target_spill_uses_rotated_collision_center_across_all_frames(self):
        r = self.r
        r.task_metadata["box_bounds_xy_m"] = [[.33, -.12], [.63, .12]]
        cube = np.array(list(itertools.product((.01, .05), (-.02, .02), (-.02, .02))))
        r.object_vertices_local = (r.object_vertices_local[0], cube)
        r.object_poses[:, 1, :3] = (.323, .097, .035)
        r.spawn_poses[1] = r.object_poses[0, 1]
        self.assertTrue(self.judge.evaluate(r).success)
        r.object_poses[1, 1, 0] = .315
        self.assertTrue(self.judge.evaluate(r).success)
        r.object_poses[1, 1, 0] = .34
        r.object_poses[1, 1, 3:] = (0., 0., 0., 1.)
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("spill",))

    def test_fixture_peaks_before_hold_are_telemetry(self):
        r = self.r
        r.link_forces_n[1, 1] = (12., 16., 0.)
        self.assertTrue(self.judge.evaluate(r).success)
        r.link_forces_n[1, 1, 0] = 13.
        for scene_type in ("in_box", "deep_box", "shelf", "tabletop"):
            r.task_metadata["scene_type"] = scene_type
            verdict = self.judge.evaluate(r)
            self.assertTrue(verdict.success, verdict)
            self.assertAlmostEqual(verdict.metrics["peak_fixture_contact_n"], np.hypot(13., 16.))

    def test_only_target_can_leave_perimeter(self):
        r = self.r
        r.object_poses[-1, 0, 0] = 0.75
        self.assertTrue(self.judge.evaluate(r).success)
        for pos in ((0.7, 0., 0.3), (0.4, -0.15, 0.3), (0.4, 0., -0.021)):
            r.object_poses[1, 1, :3] = pos
            self.assertIn("spill", self.judge.evaluate(r).failed_checks)

import math
import unittest

import numpy as np

from dg_contracts import TaskId
from dg_judge import EpisodeJudge
from test_judge import record


class CabinetJudge(unittest.TestCase):
    def setUp(self):
        r = record(TaskId.T7)
        r.hz, r.hold_s = 3.0, 1.0
        r.link_names = ("hand", "/World/Fixture/roof", "/World/Fixture/back")
        r.link_forces_n[:, 1:] = 0.
        r.object_vertices_local = (np.array([[0., 0.06, 0.], [0., -0.06, 0.]]), r.object_vertices_local[1])
        r.task_metadata.update(
            scene_type="shelf", max_fixture_contact_n=10.0, require_clear_extraction_zone=True,
            extraction_box_aabb_m=[[0.48, -0.22, 0.02], [0.84, 0.22, 0.27]],
        )
        r.object_poses[:2, 0, 0] = 0.64
        r.spawn_poses[0, 0] = 0.64
        self.r = r
        self.judge = EpisodeJudge()

    def test_peak_before_hold_and_support_during_hold(self):
        r = self.r
        r.link_forces_n[1, 1] = (6., 8., 0.)
        r.link_forces_n[2, 2, 1] = 0.05
        self.assertTrue(self.judge.evaluate(r).success)
        r.link_forces_n[1, 1, 2] = 1.
        verdict = self.judge.evaluate(r)
        self.assertTrue(verdict.success, verdict)
        self.assertAlmostEqual(verdict.metrics["peak_fixture_contact_n"], math.sqrt(101))
        r.task_metadata["scene_type"] = "in_cabinet"
        r.link_forces_n[2:5, 2, 1] = .051
        verdict = self.judge.evaluate(r)
        self.assertEqual(verdict.failed_checks, ("external_support",))
        self.assertAlmostEqual(verdict.metrics["peak_fixture_contact_n"], math.sqrt(101))
        r.link_forces_n[:, 0] = 0.
        self.assertIn("no_contact", self.judge.evaluate(r).failed_checks)

    def test_rotated_vertex_reentry_at_first_hold_frame(self):
        r = self.r
        r.object_poses[2, 0, 0] = 0.44
        self.assertTrue(self.judge.evaluate(r).success)
        r.object_poses[2, 0, 3:] = [math.sqrt(0.5), 0., 0., math.sqrt(0.5)]
        self.assertEqual(self.judge.evaluate(r).failed_checks, ("not_extracted",))
        r.object_poses[2, 0, 1] = 0.30
        self.assertTrue(self.judge.evaluate(r).success)

    def test_all_targets_must_clear_until_last_frame(self):
        self.r.target_indices = (0, 1)
        self.r.object_poses[2:, 1, :3] = [0.38, 0., 0.19]
        self.assertTrue(self.judge.evaluate(self.r).success)
        self.r.object_poses[-1, 1, 0] = 0.48
        self.assertEqual(self.judge.evaluate(self.r).failed_checks, ("not_extracted",))

    def test_invalid_bounds_and_force_limit(self):
        self.r.task_metadata["max_fixture_contact_n"] = math.nan
        self.assertEqual(self.judge.evaluate(self.r).failed_checks, ("invalid_record",))
        self.r.task_metadata.pop("max_fixture_contact_n")
        self.r.task_metadata["extraction_box_aabb_m"] = [[0.1], [0.2]]
        self.assertEqual(self.judge.evaluate(self.r).failed_checks, ("invalid_record",))

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cloud_grasp.thumb_entry import routes, refine


class TestEntry(unittest.TestCase):
    def setUp(self):
        self.frame = np.eye(3)
        self.center = np.array([[0.45, 0, 0.06]])
        self.points = self.center + np.array([[-0.02, -0.03, -0.04], [0.02, 0.03, 0.04]])
        self.pads = np.array([[0, -0.035, -0.057], [0, 0.04, 0.01],
                              [0, 0.035, 0.02], [0, 0.030, 0.03]])
        self.plan = SimpleNamespace(
            ok=True, n=3, grip=265, start=199, floor=0, cmd=np.zeros((481, 5)),
            arm=SimpleNamespace(fk=lambda q: (self.center, self.frame[None], None, None)),
            hand={"pad_fk": lambda q: self.pads},
            original_cfg={"robust_search": {"section": "principal"}},
        )

    def test_clearance_and_translation_invariance(self):
        for hand in ("Shadow", "Wuji", "XHand"):
            before = routes(self.plan, self.points, hand)
            self.assertGreaterEqual(before[0][5] + 1e-10, 6.0)
            self.assertLessEqual(before[0][5], 10.0)
            lower_cloud = self.points - [0, 0, 0.02]
            self.assertAlmostEqual(routes(self.plan, lower_cloud, hand)[0][5], 6.0)
            self.assertGreater(before[0][5], 6.0)
            translation = np.array([0.5, -0.5, 0])
            self.center += translation
            self.points += translation
            np.testing.assert_allclose(routes(self.plan, self.points, hand), before, atol=1e-10)

    def test_vertical_and_previously_routed_plans(self):
        self.frame = np.array([[0,0,1],[0,1,0],[-1,0,0]])
        self.assertEqual(routes(self.plan, self.points, "XHand"), [])
        self.plan.pregrasp_mode = "path0"
        with patch("cloud_grasp.thumb_entry.score", side_effect=AssertionError):
            refine(self.plan, self.points, None, [], "Wuji")

    def test_reject_when_second_preview_fails(self):
        trial = SimpleNamespace(arm_route=0, cmd=np.ones_like(self.plan.cmd))
        before = self.plan.cmd.copy()
        with patch("cloud_grasp.thumb_entry.score", side_effect=[-1, 0.82, -1]), patch(
            "cloud_grasp.thumb_entry.arm_paths", return_value=[trial]
        ), patch("cloud_grasp.thumb_entry.reshape", return_value=trial):
            refine(self.plan, self.points, object(), [(object(), None)], "XHand")
        np.testing.assert_array_equal(self.plan.cmd, before)


    def test_audit_distinguishes_unreachable_and_rejected(self):
        trial = SimpleNamespace(arm_route=0, cmd=np.ones_like(self.plan.cmd))
        for options, reason in [([], "no_feasible_route"), ([trial], "preview_rejected")]:
            with patch("cloud_grasp.thumb_entry.score", return_value=-1), patch(
                "cloud_grasp.thumb_entry.arm_paths", return_value=options
            ), patch("cloud_grasp.thumb_entry.reshape", return_value=trial):
                refine(self.plan, self.points, object(), [(object(), None)], "XHand")
            self.assertEqual(self.plan.entry_audit["branch"], reason)
            self.assertEqual(len(self.plan.entry_audit["routes"]), len(options))
            self.assertFalse(self.plan.cmd.any())

    def test_late_entry_requires_both_previews(self):
        from cloud_grasp.thumb_entry import fallback
        for scores, enabled in [([0.8,-1], False), ([-1], False), ([0.8,0.9], True)]:
            plan = SimpleNamespace(cmd=np.zeros((481,5)))
            trial = SimpleNamespace(cmd=np.ones_like(plan.cmd))
            audit = {}
            with patch("cloud_grasp.thumb_entry.approaches", return_value=[trial]), patch(
                "cloud_grasp.thumb_entry.score", side_effect=scores
            ):
                fallback(plan, "Wuji", None, None, None, audit, 0.42)
            self.assertEqual(audit["recovery"] == "accepted", enabled)
            self.assertEqual(bool(plan.cmd.any()), enabled)

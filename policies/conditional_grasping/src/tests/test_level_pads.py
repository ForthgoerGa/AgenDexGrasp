import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cloud_grasp.level_pads import level_frames, refine, targets


class TestLevelPads(unittest.TestCase):
    def test_rotation_and_gap_for_two_rolls(self):
        gap = np.array([0.02, 0.01, 0.07])
        for tilt in (55, 75, 89.8):
            a = np.deg2rad(tilt)
            normal = np.array([0., np.sin(a), -np.cos(a)])
            frames = level_frames(normal, gap)
            for frame in frames:
                np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(frame), 1.0)
                np.testing.assert_allclose(frame[:, 0], normal)
                self.assertAlmostEqual((frame @ gap)[2], 0.)
            self.assertLess((frames[0] @ gap)[0] * (frames[1] @ gap)[0], 0.)

    def test_degenerate_geometry(self):
        self.assertIsNone(level_frames(np.array([0.,0.,-1.]), np.ones(3)))
        self.assertIsNone(level_frames(np.array([1.,0.,0.]), np.zeros(3)))

    def test_clearance_on_both_sides_and_translation(self):
        pads = np.array([[.11,0.,.04],[.12,.03,.13],[.12,0.,.13],[.12,-.03,.13]])
        paths = np.tile(pads, (20,1,1))
        ctrl = SimpleNamespace(hand={"paths": {False: paths}}, floor=0., h=.06,
                               cfg={"direction": np.array([.8,0.,-.6])})
        cloud = np.array([[.3,-.04,0.],[.4,.02,.06]])
        offset = np.array([.22, -.27, .13])
        for name in ("XHand", "Shadow", "Wuji"):
            ctrl.floor = 0.
            base, rot, *_ = targets(ctrl, cloud, name, None, range(16), None, None, None)
            self.assertGreaterEqual(np.min((rot @ pads.T)[:,2] + base[:,2,None]), .008 - 1e-10)
            ctrl.floor = offset[2]
            moved, *_ = targets(ctrl, cloud + offset, name, None, range(16), None, None, None)
            np.testing.assert_allclose(moved, base + offset, atol=1e-10)

    def test_preserves_previously_chosen_path(self):
        for mode in ("grip_center", "late_entry"):
            plan = SimpleNamespace(h=0.15, entry_audit={"original_preview":{"reason":"low"},
                                   "branch":"preview_rejected"}, pregrasp_mode=mode)
            with patch("cloud_grasp.level_pads.score", side_effect=AssertionError):
                refine(plan,None,None,None,"Wuji",None,None)
            self.assertEqual(plan.pregrasp_mode, mode)

    def test_wrist_lift_keeps_safe_pose_unchanged(self):
        from cloud_grasp.level_pads import wrist_rise
        arm = SimpleNamespace(lo=np.zeros(7), hi=np.ones(7),
                              fk=lambda q: (np.zeros((1,3)),np.eye(3)[None],None,
                                            np.array([[[0.,0.,-.05]]])))
        goal = np.array([[.32,0.,.09],[.32,0.,.23]])
        frame = np.tile(np.eye(3), (2,1,1))
        rise = wrist_rise(arm, frame, goal, 0.)
        self.assertGreaterEqual(goal[0,2] + rise[0] - .05, .060)
        self.assertEqual(rise[1], 0.)
        np.testing.assert_allclose(rise, wrist_rise(arm, frame, goal + [.4, .1, .32], .32))

    def test_descending_preserves_azimuth_and_direction_margin(self):
        from cloud_grasp.level_pads import descending
        for tilt in (0., 1., 55., 75., 89.999):
            a = np.deg2rad(tilt)
            d = np.array([.8*np.sin(a), .6*np.sin(a), -np.cos(a)])
            for hand in ("XHand","Shadow","Wuji"):
                v = descending(d,hand)
                self.assertAlmostEqual(np.linalg.norm(v), 1.)
                self.assertLessEqual(v[2], d[2])
                self.assertGreater(v @ d, np.cos(np.deg2rad(12.)))
                self.assertAlmostEqual(.8*v[1]-.6*v[0],0.)

    def test_missing_thumb_and_missing_fingers_move_in_opposite_directions(self):
        from cloud_grasp.level_pads import balance_offset
        for hand in ("XHand","Shadow","Wuji"):
            self.assertEqual(balance_offset({},hand),0)
            self.assertLess(balance_offset({"thumb":202},hand),0)
            self.assertGreater(balance_offset({"fingers":202},hand),0)

    def test_roll_preserves_command_and_raises_low_wrist(self):
        from cloud_grasp.level_pads import raise_wrist
        arm = SimpleNamespace(lo=np.zeros(7), hi=np.ones(7),
                              fk=lambda q: (np.zeros((1,3)),np.eye(3)[None],None,
                                            np.array([[[0.,.08,-.05]]])))
        old = np.stack([np.eye(3),np.diag([1.,-1.,-1.])])
        anchor = np.array([.1,0.,.08])
        vector = np.array([0.,.08,-.05])-anchor
        for hand in ("XHand","Shadow","Wuji"):
            new = raise_wrist(old,anchor,arm,hand)
            np.testing.assert_allclose(new[:,:,0],old[:,:,0])
            self.assertTrue(np.all((new@vector)[:,2] > (old@vector)[:,2]))

    def test_span_fit_is_translation_invariant_and_wider_objects_open_further(self):
        from cloud_grasp.level_pads import span_fit
        paths = np.zeros((20, 5, 3))
        paths[:,1:,2] = np.linspace(.12, .015, 20)[:,None]
        cloud = np.zeros((101,3))
        cloud[:,1] = np.linspace(-.025,.025,101)
        side = np.array([0.,1.,0.])
        for hand in ("XHand", "Shadow", "Wuji"):
            narrow = span_fit(paths,cloud,side,hand)
            wider = span_fit(paths,cloud*2,side,hand)
            np.testing.assert_allclose(narrow,span_fit(paths,cloud+[.7,-.12,.3],side,hand))
            self.assertGreater(wider[3],narrow[3])
            self.assertLess(wider[1],narrow[1])
            self.assertLessEqual(wider[3],1.)
            self.assertGreaterEqual(wider[4],0.)

import unittest
import numpy as np
from cloud_grasp.slice_grip import section, stable


class TestSliceGrip(unittest.TestCase):
    def test_section_finds_narrow_supported_height_after_translation(self):
        t = np.linspace(0., 2*np.pi, 100)
        cloud = np.vstack([np.stack([radius*np.sin(t), .05*np.cos(t), np.full_like(t,h)],1)
                           for h,radius in ((.076,.07),(.102,.07),(.128,.036),(.154,.08))])
        for shift in (np.zeros(3),np.array([.7,-.5,.2])):
            z, slab = section(cloud+shift,shift[2],.2,np.eye(3)[:,:2],.09)
            self.assertAlmostEqual(z-shift[2],.128)
            self.assertLess(np.ptp(slab[:,0]),.09)

    def test_rejects_loss_early_contact_or_high_load(self):
        both = dict(lift=3,desk_n=[0.,15.,10.],early_thumb=None,early_fingers=None)
        self.assertTrue(stable(both))
        for change in (dict(lift=2),dict(early_thumb=0),dict(early_fingers=99),dict(desk_n=[0.,51.,0.])):
            self.assertFalse(stable(dict(both,**change)))

    def test_roll_preserves_normal_and_raises_thumb_for_opposite_rolls(self):
        from cloud_grasp.slice_grip import thumb_up
        gap = np.array([.01,.07,.015])
        frames = np.array([np.eye(3),np.diag([1.,-1.,-1.])])
        adjusted = thumb_up(frames, gap, 14.)
        np.testing.assert_allclose(adjusted[:,:,0], frames[:,:,0])
        np.testing.assert_allclose(np.linalg.det(adjusted), np.ones(2))
        self.assertTrue(np.all((adjusted @ -gap)[:,2] > (frames @ -gap)[:,2]))

    def test_preserves_clear_path_and_catches_early_touch_at_zero(self):
        from cloud_grasp.slice_grip import clearance_edit
        clear = dict(early_thumb=None,early_fingers=None,desk_n=[0.,0.,0.],thumb=221,fingers=222)
        for hand in ("XHand","Shadow","Wuji"):
            self.assertIsNone(clearance_edit(clear, hand))
            self.assertTrue(clearance_edit(dict(clear,early_fingers=0), hand)["early"])
            self.assertGreater(clearance_edit(dict(clear,thumb=None), hand)["feed"], 0.)

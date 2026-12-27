import unittest
from types import SimpleNamespace

import numpy as np
from cloud_grasp.thin_pinch import fit, narrow_axis


class TestThinPinch(unittest.TestCase):
    def test_axis_and_pose_follow_rotated_object(self):
        cloud = np.array([[x,y,z] for x in (-.06,.06) for y in (-.02,.02) for z in (0.,.03)])
        pads = np.array([[.115,0.,.04],[.12,.02,.13],[.12,0.,.13],[.12,-.02,.13]])
        paths = np.tile(pads,(20,1,1))
        ctrl = SimpleNamespace(cfg={"direction":np.array([0.,0.,-1.])},floor=0.,h=.03,
                               hand={"paths":{True:paths}})
        for a in (0.,.37,1.4):
            rot = np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
            pts = cloud@rot.T + [.33,.11,0.]
            self.assertAlmostEqual(abs(narrow_axis(pts)@rot[:,1]),1.)
            for hand in ("Shadow","XHand","Wuji"):
                goal,frame,*_ = fit(ctrl,pts,hand,range(16),None)
                np.testing.assert_allclose(np.linalg.det(frame),1.)
                self.assertLess(np.max(abs(frame[:,:,0]-ctrl.cfg["direction"])),1e-8)
                self.assertGreaterEqual((goal[:,2,None]+frame[:,2]@pads.T).min(),.004-1e-10)

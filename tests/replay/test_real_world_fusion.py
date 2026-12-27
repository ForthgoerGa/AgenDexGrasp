import unittest
import numpy as np

from real_world import (
    CameraCalibration,
    CameraObservation,
    backproject_masked_depth,
    fuse_multiview_frame,
    sample_tabletop_plane,
)


class RealWorldPointCloudFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.k = np.array(
            [[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.t_wc = np.array(
            [
                [1.0, 0.0, 0.0, 0.5],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.8],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.cal = CameraCalibration("cam0", self.k, self.t_wc)

    def test_backproject_principal_ray_hits_expected_world_point(self) -> None:
        depth = np.zeros((240, 320), dtype=np.float32)
        mask = np.zeros((240, 320), dtype=bool)
        depth[120, 160] = 0.72
        mask[120, 160] = True
        pts = backproject_masked_depth(depth, mask, self.cal)
        self.assertEqual(pts.shape, (1, 3))
        np.testing.assert_allclose(pts[0], [0.5, 0.0, 0.08], atol=1e-5)

    def test_fuse_multiview_general_and_clutter_modes(self) -> None:
        depth = np.full((240, 320), 0.74, dtype=np.float32)
        target_mask = np.zeros((240, 320), dtype=bool)
        target_mask[110:130, 150:170] = True
        depth[60:80, 90:110] = 0.75
        obs = CameraObservation(self.cal, depth, target_mask)

        obj_gen, env_gen = fuse_multiview_frame(
            [obs],
            table_z_m=0.0,
            include_clutter_obstacles=False,
            target_num_points=512,
            environment_num_points=1024,
        )
        self.assertEqual(obj_gen.shape, (512, 3))
        self.assertEqual(env_gen.shape, (1024, 3))
        self.assertTrue(np.allclose(env_gen[:, 2], 0.0))

        obj_clutter, env_clutter = fuse_multiview_frame(
            [obs],
            table_z_m=0.0,
            include_clutter_obstacles=True,
            target_num_points=512,
            environment_num_points=1024,
        )
        self.assertEqual(obj_clutter.shape, (512, 3))
        self.assertEqual(env_clutter.shape, (1024, 3))
        self.assertGreater(float(env_clutter[:, 2].max()), 0.04)

    def test_sample_tabletop_plane_bounds(self) -> None:
        plane = sample_tabletop_plane((0.2, 0.8), (-0.4, 0.4), table_z_m=0.01, num_points=256)
        self.assertEqual(plane.shape, (256, 3))
        self.assertTrue(np.all((plane[:, 0] >= 0.2) & (plane[:, 0] <= 0.8)))
        self.assertTrue(np.all((plane[:, 1] >= -0.4) & (plane[:, 1] <= 0.4)))
        self.assertTrue(np.allclose(plane[:, 2], 0.01))


if __name__ == "__main__":
    unittest.main()

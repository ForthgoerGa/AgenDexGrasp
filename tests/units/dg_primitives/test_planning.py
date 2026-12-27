import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, ObjectGeometryView, Pose7D
from dg_primitives import (
    arm_hand_chain_from_embodiment, default_xarm7_xhand_chain, estimate_point_cloud_normals,
    euler_xyz_to_matrix, forward_kinematics, kinematic_tree_from_embodiment,
    plan_collision_free_joint_path, query_point_cloud_sdf, sample_antipodal_grasp_candidates,
    smoothstep_quintic, solve_collision_avoiding_ik, solve_surface_compensated_closure,
    swept_clearance_profile, verify_waypoints_kinematics,
)


_ZERO = (0., 0., 0.)
_X, _Y, _Z = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)
_IDENTITY = (1., 0., 0., 0.)


def _cartesian(extra: int = 0) -> EmbodimentPublicSpec:
    axes = [_X, _Y, _Z] + [_Z] * extra + [_Z, _Y, _X]
    n = len(axes)
    names = tuple(f"q{i}" for i in range(n)) + ("close",)
    joints = tuple(KinematicJointSpec(
        names[i], f"link{i}", f"link{i+1}", "prismatic" if i < n - 3 else "revolute",
        _ZERO, _ZERO, axis) for i, axis in enumerate(axes))
    palm = f"link{n}"
    finger = KinematicJointSpec("close", palm, "tip", "prismatic", (0., 0., -.03),
                                 _ZERO, (0., 0., -1.))
    return EmbodimentPublicSpec(
        "test", "single", Pose7D((0., 0., .15), _IDENTITY), names,
        ((-.5, .5),) * n + ((0., .2),), palm, ("tip",), n, 1, (finger, *joints[::-1]),
        ((palm, _ZERO, .02), ("tip", _ZERO, .01)))


def _rotary() -> EmbodimentPublicSpec:
    model = default_xarm7_xhand_chain()
    joints = tuple(KinematicJointSpec(
        name, f"link{i}", f"link{i+1}", "revolute", origin, _ZERO, axis)
        for i, (name, origin, axis) in enumerate(zip(model.arm_joint_names, model.origins,
                                                    model.axes, strict=True)))
    mount = KinematicJointSpec("mount", "link7", "palm", "fixed", model.palm_offset, _ZERO)
    finger = KinematicJointSpec("finger", "palm", "tip", "prismatic", _ZERO, _ZERO, (0., 0., -1.))
    return EmbodimentPublicSpec(
        "test", "right", model.base_pose, (*model.arm_joint_names, "finger"),
        ((-3., 3.),) * 7 + ((0., .2),), "palm", ("tip",), 7, 1, (*joints, mount, finger),
        (("palm", _ZERO, .02), ("tip", _ZERO, .012)))


class PointCloudTest(unittest.TestCase):
    def test_symmetric_sparse_cloud_supports_vertical_pinches(self):
        points = .03 * np.vstack((np.eye(3), -np.eye(3))) + [0., 0., .05]
        candidates = sample_antipodal_grasp_candidates(points)
        self.assertEqual(len(candidates), 3)
        vertical = max(candidates, key=lambda row: abs(row["grasp_axis"][2]))
        self.assertAlmostEqual(abs(vertical["grasp_axis"][2]), 1.)
        for rotation in vertical["palm_rot_candidates"]:
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)
            self.assertAlmostEqual(rotation[2, 2], 0.)

    def test_local_sphere_normals_and_signed_nearest_samples(self):
        rng = np.random.default_rng(27)
        radii = rng.normal(size=(600, 3))
        radii /= np.linalg.norm(radii, axis=1, keepdims=True)
        center = np.array([.23, -.12, .18])
        points = center + .05 * radii
        normals = estimate_point_cloud_normals(points)
        self.assertEqual(normals.dtype, np.float64)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertGreater(np.min(np.sum(normals * radii, axis=1)), .95)
        queries = points[0] + np.array([.003, -.004, 0.])[:, None] * radii[0]
        distances, closest, outward = query_point_cloud_sdf(queries, points)
        np.testing.assert_allclose(distances, [.003, -.004, 0.])
        np.testing.assert_allclose(closest, points[[0, 0, 0]])
        np.testing.assert_allclose(outward, normals[[0, 0, 0]])

    def test_plane_outward_center_and_single_query_euclidean_distance(self):
        plane = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
        normals = estimate_point_cloud_normals(plane, outward_center_m=[0., 0., 2.])
        np.testing.assert_allclose(normals, [[0., 0., -1.]] * 3)
        distances, closest, outward = query_point_cloud_sdf([.3, 0., .6], plane, surface_normals=2 * normals)
        np.testing.assert_allclose(distances, [.5])
        np.testing.assert_allclose(closest, plane[:1])
        np.testing.assert_allclose(outward, normals[:1])

    def test_grasp_quality_geometry_table_filter_and_palm_axes(self):
        points = np.array([[x, y, z] for x in (-.03, .03)
                           for y in np.linspace(-.02, .02, 11) for z in np.linspace(.01, .07, 13)])
        options = dict(table_height_m=.011, min_table_clearance_m=.004,
                       min_aperture_m=.05, max_aperture_m=.067, max_candidates=8)
        results = sample_antipodal_grasp_candidates(points, **options)
        self.assertEqual(len(results), 8)
        scores = [r["quality_score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(results[0]["friction_cone_margin"], 0.)
        again = sample_antipodal_grasp_candidates(points, **options)
        for row, repeated in zip(results, again, strict=True):
            p, q, axis = row["p1_m"], row["p2_m"], row["grasp_axis"]
            np.testing.assert_array_equal(row["center_m"], repeated["center_m"])
            np.testing.assert_allclose((p + q) / 2, row["center_m"])
            np.testing.assert_allclose(q - p, row["width_m"] * axis)
            self.assertTrue(.05 <= row["width_m"] <= .067)
            self.assertAlmostEqual(row["table_clearance_m"], min(p[2], q[2]) - .011)
            self.assertGreaterEqual(row["table_clearance_m"], .004)
            cosine = min(-row["n1"] @ axis, row["n2"] @ axis)
            self.assertAlmostEqual(row["antipodal_cos"], cosine)
            self.assertAlmostEqual(row["friction_cone_margin"], cosine - 1 / np.hypot(1., .6))
            offset = np.linalg.norm(np.cross(row["center_m"] - points.mean(axis=0), axis))
            self.assertAlmostEqual(row["com_offset_m"], offset)
            self.assertTrue(row["palm_rot_candidates"])
            for rotation in row["palm_rot_candidates"]:
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(rotation), 1.)
                np.testing.assert_allclose(rotation[:, 0], axis)
                self.assertLessEqual(rotation[2, 2], 0.)
        self.assertEqual(sample_antipodal_grasp_candidates(points, table_height_m=.08), [])
        self.assertEqual(sample_antipodal_grasp_candidates(points, max_aperture_m=.02), [])

    def test_invalid_cloud_parameters(self):
        for points in (np.zeros((2, 3)), np.zeros((4, 2)), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                estimate_point_cloud_normals(points)
        with self.assertRaises(ValueError):
            estimate_point_cloud_normals(np.eye(3), k=2)
        with self.assertRaises(ValueError):
            query_point_cloud_sdf(_ZERO, np.eye(3), surface_normals=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            sample_antipodal_grasp_candidates(np.eye(3), friction_mu=-1.)


class PlanningTest(unittest.TestCase):
    def test_world_pose_for_six_and_eight_axes_with_fixed_hand(self):
        for extra in (0, 2):
            emb = _cartesian(extra)
            target = euler_xyz_to_matrix(.12, -.14, .2)
            for initial, hand in ((np.zeros(emb.arm_dof), [.04]), (np.r_[np.zeros(emb.arm_dof), .04], None)):
                arm, info = solve_collision_avoiding_ik(emb, initial, [.12, .06, .2], target, q_hand=hand)
                self.assertEqual(info["converged"], 1.)
                self.assertEqual(arm.shape, (emb.arm_dof,))
                frames = kinematic_tree_from_embodiment(emb).link_transforms(
                    np.r_[.04, arm[::-1]], emb.base_pose_world)
                np.testing.assert_allclose(frames[emb.palm_link][:3, :3], target, atol=1e-4)
                np.testing.assert_allclose(frames[emb.palm_link][:3, 3], [.12, .06, .2], atol=1e-4)
                self.assertAlmostEqual(info["min_clearance_m"], frames["tip"][2, 3] - .01)

    def test_redundant_arm_moves_link_away_from_fixture_at_fixed_palm_pose(self):
        emb = replace(_cartesian(1), link_collision_spheres=(("link3", _ZERO, .01),))
        box = ObjectGeometryView("shelf", pose_world=Pose7D((0., 0., .13), _IDENTITY),
                                 bbox_extents_m=(.2, .2, .03))
        for scene in (dict(fixtures=iter([box])), dict(obstacle_boxes=iter([box])),
                      dict(table_height_m=.145)):
            arm, info = solve_collision_avoiding_ik(emb, np.zeros(7), [0., 0., .15], np.eye(3), **scene)
            self.assertEqual(info["converged"], 1.)
            self.assertGreaterEqual(info["min_clearance_m"], .015)
            self.assertGreaterEqual(arm[2], .02)
            self.assertAlmostEqual(arm[2] + arm[3], 0.)

    def test_conflicting_table_and_unreachable_target_report_nonconvergence(self):
        emb = _cartesian()
        arm, info = solve_collision_avoiding_ik(emb, np.zeros(6), [0., 0., .15], np.eye(3),
                                                 q_hand=[.14])
        self.assertEqual(info["converged"], 0.)
        self.assertGreater(arm[2], 0.)
        self.assertGreaterEqual(info["min_clearance_m"], .015)
        report = swept_clearance_profile(emb, [np.r_[arm, .14]])
        self.assertAlmostEqual(info["min_clearance_m"], report.min_clearance_m)
        arm, info = solve_collision_avoiding_ik(emb, np.ones(6), [2., 0., .15], np.eye(3),
                                                 limit_margin_rad=.03)
        self.assertEqual(info["converged"], 0.)
        self.assertLessEqual(np.max(np.abs(arm)), .47)

    def test_direct_quintic_and_carried_hull_detour_are_repeatable(self):
        emb = _cartesian()
        start, goal = np.zeros(7), np.zeros(7)
        start[0], goal[0] = -.2, .2
        obstacle = dict(center_m=[0., 0., .07], size_m=[.05, .1, .04])
        direct, report = plan_collision_free_joint_path(emb, start, goal, obstacle_boxes=[obstacle])
        phase = np.r_[0., smoothstep_quintic(63)]
        np.testing.assert_allclose(direct, start + phase[:, None] * (goal - start), atol=1e-15)
        self.assertGreater(report.min_clearance_m, .004)
        scene = dict(obstacle_boxes=[obstacle], carried_hull_local_m=[[0., 0., -.08]])
        _, blocked = plan_collision_free_joint_path(emb, start, goal, max_samples=0, **scene)
        self.assertLess(blocked.min_clearance_m, 0.)
        self.assertEqual(blocked.worst_link, "carried_hull")
        path, report = plan_collision_free_joint_path(emb, start, goal, seed=6, **scene)
        self.assertEqual(path.shape, (64, 7))
        self.assertGreaterEqual(report.min_clearance_m, .004)
        self.assertEqual(report, swept_clearance_profile(emb, path, sample_stride=1, **scene))
        np.testing.assert_array_equal(path[[0, -1]], [start, goal])
        np.testing.assert_array_equal(path[:, -1], np.zeros(64))
        repeated, _ = plan_collision_free_joint_path(emb, start, goal, seed=6, **scene)
        np.testing.assert_array_equal(path, repeated)

    def test_wide_obstacle_requires_separate_lift_and_descent(self):
        emb = _cartesian()
        start = np.zeros(7)
        start[0] = -.2
        box = dict(center_m=[0., 0., .1], size_m=[.31, .24, .27])
        path, report = plan_collision_free_joint_path(
            emb, start, -start, obstacle_boxes=iter([box]), max_samples=12)
        self.assertGreaterEqual(report.min_clearance_m, .004)
        self.assertEqual(report, swept_clearance_profile(emb, path, obstacle_boxes=[box], sample_stride=1))
        np.testing.assert_array_equal(path[[0, -1]], [start, -start])
        self.assertTrue(np.all(path[np.abs(path[:, 0]) < .155, 2] > .125))

    def test_infeasible_endpoint_is_reported_and_joint_limits_are_respected(self):
        emb = _cartesian()
        start = np.zeros(7)
        start[2] = -1.
        path, report = plan_collision_free_joint_path(emb, start, np.zeros(7), steps=11)
        self.assertEqual(report.worst_tick, 0)
        self.assertLess(report.min_clearance_m, 0.)
        self.assertEqual(path[0, 2], -.5)
        self.assertEqual(len(report.per_tick_min_m), 11)

    def test_rotary_arm_ik_and_compensated_closure_preserve_palm_orientation(self):
        emb = _rotary()
        chain = arm_hand_chain_from_embodiment(emb)
        arm = np.array([.1, .6, -.2, -1.1, .3, .5, 0.])
        pos, rot = forward_kinematics(chain, arm)
        solved, info = solve_collision_avoiding_ik(emb, arm + .06, pos, rot)
        self.assertEqual(info["converged"], 1.)
        np.testing.assert_allclose(forward_kinematics(chain, solved)[0], pos, atol=1e-4)
        table = pos[2] - .055
        path = solve_surface_compensated_closure(emb, arm, [0.], [.08], support_height_m=table)
        self.assertEqual(path.shape, (48, 8))
        np.testing.assert_allclose(path[0], np.r_[arm, 0.])
        self.assertAlmostEqual(path[-1, -1], .08)
        self.assertTrue(np.all(np.diff(path[:, -1]) >= 0))
        positions, rotations = forward_kinematics(chain, path[:, :7])
        self.assertGreater(positions[-1, 2], pos[2] + .03)
        self.assertLess(np.max(abs(rotations - rot)), 1e-4)
        self.assertLess(np.max(abs(positions[:, :2] - pos[:2])), 1e-4)
        report = swept_clearance_profile(emb, path, table_height_m=table, sample_stride=1)
        self.assertGreaterEqual(report.min_clearance_m, .0025)
        self.assertTrue(verify_waypoints_kinematics(emb, path, table_height_m=table, sample_stride=1).ok)

    def test_closure_catches_between_knot_dip_and_ignores_arm_spheres(self):
        emb = _cartesian()
        joints = (replace(emb.kinematic_joints[0], joint_type="revolute",
                          origin_xyz_m=_ZERO, axis=_Y), *emb.kinematic_joints[1:])
        emb = replace(emb, kinematic_joints=joints, joint_limits_rad=(*emb.joint_limits_rad[:-1], (0., 3.2)),
                      link_collision_spheres=(("tip", (.15, 0., 0.), .01), ("link1", _ZERO, .16)))
        path = solve_surface_compensated_closure(emb, np.zeros(6), [0.], [np.pi], knots=2, steps=31)
        self.assertGreaterEqual(path[15, 2], .0125)
        self.assertLess(path[:, 2].max(), .02)
        self.assertAlmostEqual(path[15, -1], np.pi / 2)

    def test_invalid_planner_inputs(self):
        emb = _cartesian()
        for options in (dict(damping=0.), dict(limit_margin_rad=.6), dict(q_hand=[np.nan])):
            with self.assertRaises(ValueError):
                solve_collision_avoiding_ik(emb, np.zeros(6), _ZERO, np.eye(3), **options)
        with self.assertRaises(ValueError):
            plan_collision_free_joint_path(emb, np.zeros(7), np.zeros(7), steps=1)
        with self.assertRaises(ValueError):
            solve_surface_compensated_closure(emb, np.zeros(6), [0.], [.1], knots=1)

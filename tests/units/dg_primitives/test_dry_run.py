import unittest
from dataclasses import FrozenInstanceError, dataclass, replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, ObjectGeometryView, Pose7D
from dg_primitives import (
    SweptClearanceReport, TrajectoryDryRunReport, batch_grasp_sweep, check_pose_clearance,
    hand_collision_spheres, swept_clearance_profile,
    kinematic_tree_from_embodiment, verify_waypoints_kinematics,
)


class DryRunTest(unittest.TestCase):
    def setUp(self):
        zero = (0., 0., 0.)
        self.emb = EmbodimentPublicSpec(
            "test", "single", Pose7D((.1, 0., .4), (1., 0., 0., 0.)),
            ("arm", "slide"), ((-2., 2.), (-.2, .2)), "palm", ("tip",), 1, 1,
            (KinematicJointSpec("slide", "palm", "finger", "prismatic", (.1, 0., 0.), zero),
             KinematicJointSpec("arm", "base", "wrist", "revolute", zero, zero),
             KinematicJointSpec("mount", "wrist", "palm", "fixed", (.2, 0., 0.), zero),
             KinematicJointSpec("curl", "finger", "distal", "revolute", zero, zero,
                                mimic_joint="slide", mimic_multiplier=-2., mimic_offset_rad=.1),
             KinematicJointSpec("end", "distal", "tip", "fixed", (.05, 0., 0.), zero)),
            (("wrist", (.1, 0., -.1), .04), ("tip", (.01, 0., 0.), .02)),
        )
        self.panel = ObjectGeometryView("panel", pose_world=Pose7D((.1, .1, .3), (1., 0., 0., 0.)),
                                        bbox_extents_m=(.1, .1, .1))

    def test_batched_world_fk_matches_public_tree_with_mimic_and_reordered_joints(self):
        tree = kinematic_tree_from_embodiment(self.emb)
        q = np.array([1.2, -.18])
        frames = tree.link_transforms(q[::-1], self.emb.base_pose_world)
        tip = frames["tip"][:3, 3]
        pose = check_pose_clearance(self.emb, q, target_centers_m=[tip], table_height_m=.1)
        self.assertAlmostEqual(pose["min_tip_to_target_m"], 0.)
        self.assertAlmostEqual(pose["min_palm_to_target_m"], np.linalg.norm(tip - frames["palm"][:3, 3]))
        self.assertAlmostEqual(pose["min_table_clearance_m"], .1)
        self.assertTrue(np.isinf(pose["min_fixture_clearance_m"]))
        report = verify_waypoints_kinematics(self.emb, [[0., 0.], q], target_centers_m=[tip])
        self.assertAlmostEqual(report.min_tip_to_target_m, 0.)

    def test_arm_sphere_inside_box_at_unscheduled_end_tick(self):
        q = np.zeros((6, 2))
        q[-1, 0] = np.pi / 2
        report = verify_waypoints_kinematics(self.emb, q, fixtures=[self.panel], dt_s=2.)
        self.assertFalse(report.ok)
        self.assertEqual(report.violations, ("fixture_clearance",))
        self.assertEqual(report.worst_tick, 5)
        self.assertAlmostEqual(report.min_fixture_clearance_m, -.09)
        self.assertAlmostEqual(report.min_table_clearance_m, .26)

    def test_fixed_mount_and_fully_enclosed_sweep_only_exempt_from_table(self):
        @dataclass
        class Sphere:
            link: str
            center: tuple
            radius: float

        zero = (0., 0., 0.)
        mount = KinematicJointSpec("anchor", "floor", "base", "fixed", zero, zero)
        emb = replace(self.emb, kinematic_joints=(mount, *self.emb.kinematic_joints),
                      link_collision_spheres=(
                          dict(link="base", center=(0., .1, -.1), radius=.2),
                          Sphere("wrist", (.02, 0., -.1), .03),
                          dict(link="palm", center_m=zero, radius_m=.02)))
        result = check_pose_clearance(emb, [0., 0.], table_height_m=.31, fixtures=[self.panel])
        self.assertAlmostEqual(result["min_table_clearance_m"], .07)
        self.assertAlmostEqual(result["min_fixture_clearance_m"], -.25)
        exposed = replace(emb, link_collision_spheres=(*emb.link_collision_spheres, ("wrist", (.2, 0., -.1), .03)))
        self.assertAlmostEqual(check_pose_clearance(exposed, [0., 0.], table_height_m=.31)["min_table_clearance_m"], -.04)
        base = replace(emb, link_collision_spheres=emb.link_collision_spheres[:1])
        self.assertTrue(np.isinf(check_pose_clearance(base, [0., 0.])["min_table_clearance_m"]))

    def test_swept_signed_witness_and_final_sample(self):
        q = np.zeros((6, 2))
        q[-1, 0] = np.pi / 2
        report = swept_clearance_profile(self.emb, q, fixtures=[self.panel])
        self.assertIsInstance(report, SweptClearanceReport)
        self.assertEqual((report.worst_tick, report.worst_link, report.worst_obstacle), (5, "wrist", "panel"))
        self.assertEqual(len(report.per_tick_min_m), 4)
        self.assertAlmostEqual(report.min_clearance_m, -.09)
        self.assertAlmostEqual(np.linalg.norm(report.separation_normal), 1.)
        np.testing.assert_allclose(np.subtract(report.witness_robot_m, report.witness_obstacle_m),
                                   np.multiply(report.min_clearance_m, report.separation_normal))
        with self.assertRaises(FrozenInstanceError):
            report.worst_tick = 1
        with self.assertRaises(ValueError):
            swept_clearance_profile(self.emb, q, sample_stride=0)

    def test_swept_mount_exemption_and_carried_vertices(self):
        emb = replace(self.emb, link_collision_spheres=(("base", (0., 0., -.4), .1),
                                                       ("wrist", (0., 0., -.4), .05),
                                                       ("palm", (0., 0., 0.), .01)))
        report = swept_clearance_profile(emb, [[0., 0.]], carried_hull_local_m=[[.1, 0., -.35]])
        self.assertEqual((report.worst_link, report.worst_obstacle), ("carried_hull", "table"))
        self.assertAlmostEqual(report.min_clearance_m, .05)
        np.testing.assert_allclose(report.witness_obstacle_m, [.4, 0., 0.])

    def test_batch_rotated_box_opposition_collision_and_limits(self):
        emb = replace(self.emb, fingertip_links=("palm", "finger"))
        target = Pose7D((.35, 0., .4), (2**-.5, 0., 0., 2**-.5))
        rows = batch_grasp_sweep(emb, [[0., 0.], [np.pi/2, 0.], [0., .3]],
                                 target_pose_world=target, target_extents_m=(.2, .04, .1),
                                 obstacle_boxes=[((.05, .05, .25), (.15, .15, .35))])
        self.assertEqual([row["feasible"] for row in rows], [True, False, False])
        self.assertAlmostEqual(rows[0]["min_tip_to_surface_gap_m"], .03)
        self.assertAlmostEqual(rows[0]["opposing_span_m"], .1)
        self.assertAlmostEqual(rows[1]["min_fixture_clearance_m"], -.09)
        self.assertEqual(rows[1]["limiting_link"], "wrist")

    def test_batch_grasp_sweep_float32_tolerance_at_both_joint_limits(self):
        low, high = self.emb.joint_limits_rad[0]
        q = np.array([[low - 5e-7, 0.], [low - 2e-6, 0.], [high + 5e-7, 0.], [high + 2e-6, 0.]],
                     dtype=np.float32)
        rows = batch_grasp_sweep(self.emb, q, target_pose_world=self.panel.pose_world,
                                 target_extents_m=self.panel.bbox_extents_m)
        self.assertEqual([row["feasible"] for row in rows], [True, False, True, False])

    def test_every_row_checked_for_joint_motion_and_limits(self):
        report = verify_waypoints_kinematics(
            self.emb, [[0., 0.], [0., .21], [.1, 0.], [.1, 0.]], dt_s=.05,
            arm_vel_limit_rad_s=1.2, arm_accel_limit_rad_s2=6.0,
            arm_jerk_limit_rad_s3=45.0, hand_vel_limit_rad_s=2.5)
        self.assertEqual(set(report.violations), {"joint_limit", "arm_velocity", "arm_acceleration",
                                                  "arm_jerk", "hand_velocity"})
        self.assertAlmostEqual(report.max_arm_vel_rad_s, 2.)
        self.assertAlmostEqual(report.max_arm_accel_rad_s2, 40.)
        self.assertAlmostEqual(report.max_arm_jerk_rad_s3, 1600.)
        self.assertAlmostEqual(report.max_hand_vel_rad_s, 4.2)
        self.assertAlmostEqual(report.min_joint_margin_rad, -.01)
        self.assertEqual(report.worst_tick, 1)

    def test_fallback_hand_matches_existing_primitive(self):
        emb = replace(self.emb, link_collision_spheres=())
        tree = kinematic_tree_from_embodiment(emb)
        palm = tree.link_transforms([-.1, .3], emb.base_pose_world)["palm"]
        centers, radii = hand_collision_spheres(tree, [-.1], palm_link="palm", palm_frame=palm)
        report = verify_waypoints_kinematics(emb, [[.3, -.1]])
        self.assertIsInstance(report, TrajectoryDryRunReport)
        self.assertTrue(report.ok)
        self.assertAlmostEqual(report.min_table_clearance_m, min(centers[:, 2] - radii))
        with self.assertRaises(FrozenInstanceError):
            report.ok = False

    def test_table_margin_and_invalid_inputs(self):
        report = verify_waypoints_kinematics(self.emb, [[0., 0.]], table_height_m=.259,
                                             clearance_margin_m=0.002)
        self.assertEqual(report.violations, ("table_clearance",))
        for q in ([], [0., 0.], [[0.]], [[0., np.nan]]):
            with self.assertRaises(ValueError):
                verify_waypoints_kinematics(self.emb, q)
        for kwargs in (dict(dt_s=0), dict(sample_stride=0), dict(target_centers_m=[[1., 2.]]),
                       dict(clearance_margin_m=-1), dict(arm_jerk_limit_rad_s3=np.nan)):
            with self.assertRaises(ValueError):
                verify_waypoints_kinematics(self.emb, [[0., 0.]], **kwargs)

    def test_default_limits_allow_agile_motion_but_reject_penetration_and_joint_overtravel(self):
        q = [[0., 0.], [0., .1], [.15, -.1], [.15, 0.]]
        report = verify_waypoints_kinematics(self.emb, q, dt_s=.05, table_height_m=.259)
        self.assertTrue(report.ok)
        self.assertAlmostEqual(report.max_arm_vel_rad_s, 3.)
        self.assertAlmostEqual(report.min_table_clearance_m, .001)
        penetration = verify_waypoints_kinematics(self.emb, q, dt_s=.05, table_height_m=.261)
        self.assertEqual(penetration.violations, ("table_clearance",))
        overtravel = verify_waypoints_kinematics(self.emb, [[2.01, 0.]])
        self.assertEqual(overtravel.violations, ("joint_limit",))

    def test_float32_joint_limit_boundary_rounding_tolerated(self):
        upper = float(self.emb.joint_limits_rad[1][1])
        report = verify_waypoints_kinematics(self.emb, [[0., upper + 5e-8]])
        self.assertNotIn("joint_limit", report.violations)
        report_bad = verify_waypoints_kinematics(self.emb, [[0., upper + 1e-4]])
        self.assertIn("joint_limit", report_bad.violations)

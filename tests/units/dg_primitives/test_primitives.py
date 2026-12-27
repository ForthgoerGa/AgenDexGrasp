from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, ObjectGeometryView, Pose7D
from dg_primitives import (
    UrdfKinematicTree, arm_hand_chain_from_embodiment, hand_collision_spheres, hand_kinematic_frame,
    kinematic_tree_from_embodiment, screen_six_yaw_reachability, solve_independent_dls_ik,
    xhand_collision_spheres,
    grasp_approach_basis, smoothstep_quintic, xhand_self_collision_filtered_pairs,
    UrdfArmHandChain, chord_depth_flatness, compute_bounds, corridor_clearance_m,
    default_xarm7_xhand_chain, euler_xyz_to_matrix, forward_kinematics,
    inverse_kinematics, linear_joint_trajectory, matrix_to_pose7d, matrix_to_quat_wxyz,
    normalize_quat_wxyz, phase_ramp, point_cloud_extents, pose7d_to_matrix,
    quat_wxyz_to_matrix, top_clearance_blocked, transform_points,
)


class PrimitiveTests(unittest.TestCase):
    def test_quaternion_round_trip_near_pi(self):
        for angles in [(np.pi, 0, 0), (0, np.pi, 0), (0, 0, np.pi), (.7, -1., 2.8)]:
            rotation = euler_xyz_to_matrix(angles)
            q = matrix_to_quat_wxyz(rotation)
            np.testing.assert_allclose(quat_wxyz_to_matrix(q), rotation, atol=1e-14)
        with self.assertRaises(ValueError):
            normalize_quat_wxyz([0] * 4)
        with self.assertRaises(ValueError):
            matrix_to_quat_wxyz(-np.eye(3))

    def test_pose_world_transform(self):
        pose = Pose7D((1, 2, 3), (0, 0, 0, 1))
        matrix = pose7d_to_matrix(pose)
        self.assertEqual(matrix_to_pose7d(matrix), pose)
        np.testing.assert_allclose(transform_points([[1, 1, 1]], matrix), [[0, 1, 4]])

    def test_cloud_and_world_bounds(self):
        cloud = ((0, 0, 1), (3, 4, 1))
        np.testing.assert_equal(point_cloud_extents(cloud), [3, 4, 0])
        self.assertEqual(chord_depth_flatness(cloud), (5, 0, 1))
        obj = ObjectGeometryView("obj", cloud, Pose7D((1, 0, 0), (0, 0, 0, 1)))
        np.testing.assert_equal(np.stack(compute_bounds(obj)), [[-2, -4, 1], [1, 0, 1]])

    def test_corridor_distance(self):
        def box(z):
            return ObjectGeometryView("box", pose_world=Pose7D((0, 0, z), (1, 0, 0, 0)),
                                      bbox_extents_m=(.1, .1, .1))
        self.assertTrue(top_clearance_blocked(box(0), (box(.2),)))
        self.assertFalse(top_clearance_blocked(box(0), (box(.5),)))
        self.assertAlmostEqual(corridor_clearance_m((-1, .2, 0), (1, .2, 0), (box(0),)), .15)

    def test_default_neutral_pose(self):
        for side, y in [("left", .58), ("right", -.58)]:
            chain = default_xarm7_xhand_chain(side)
            self.assertEqual((chain.arm_dof, chain.hand_dof), (7, 12))
            p, r = forward_kinematics(chain, np.zeros(7))
            np.testing.assert_allclose(p, [.206, y, 1.1195])
            np.testing.assert_array_equal(r, np.eye(3))

    def test_urdf_rotation_and_palm(self):
        xml = """<robot>
        <joint name="joint1" type="continuous"><axis xyz="0 0 2"/>
        <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/></joint>
        <joint name="palm" type="fixed"><origin xyz="1 0 0"/></joint>
        <joint name="index1" type="revolute"/></robot>"""
        chain = UrdfArmHandChain.from_urdf_xml(xml)
        self.assertEqual(chain.joint_names, ("joint1", "index1"))
        p, _ = forward_kinematics(chain, [np.pi/2])
        np.testing.assert_allclose(p, np.zeros(3), atol=1e-12)

    def test_urdf_base_and_override(self):
        xml = """<robot>
        <joint name="joint1" type="revolute"><parent link="arm"/><child link="wrist"/></joint>
        <joint name="mount" type="fixed"><parent link="world"/><child link="arm"/>
        <origin xyz="1 2 3"/></joint></robot>"""
        chain = UrdfArmHandChain.from_urdf_xml(xml)
        np.testing.assert_array_equal(forward_kinematics(chain, [0])[0], [1, 2, 3])
        np.testing.assert_array_equal(forward_kinematics(chain, [0], np.eye(4))[0], [0, 0, 0])

    def test_urdf_xhand_joint_suffixes(self):
        arm_xml = "".join(
            f'<joint name="right_joint{i}" type="revolute">'
            f'<parent link="right_link{i - 1}"/><child link="right_link{i}"/>'
            f'<origin xyz="0 0 0.1"/><axis xyz="0 0 1"/></joint>'
            for i in range(1, 8)
        )
        hand_xml = (
            '<joint name="right_hand_thumb_bend_joint" type="revolute">'
            '<parent link="right_hand_palm_link"/><child link="right_hand_thumb_bend_link"/></joint>'
            '<joint name="right_hand_thumb_joint1" type="revolute">'
            '<parent link="right_hand_palm_link"/><child link="right_hand_thumb_link1"/></joint>'
            '<joint name="right_hand_index_spread_joint" type="revolute">'
            '<parent link="right_hand_palm_link"/><child link="right_hand_index_link0"/></joint>'
            '<joint name="right_hand_middle_joint1" type="revolute">'
            '<parent link="right_hand_palm_link"/><child link="right_hand_middle_link1"/></joint>'
            '<joint name="right_hand_index_joint1" type="revolute">'
            '<parent link="right_hand_palm_link"/><child link="right_hand_index_rota_link1"/></joint>'
        )
        chain = UrdfArmHandChain.from_urdf_xml(f"<robot>{arm_xml}{hand_xml}</robot>")
        self.assertEqual(chain.arm_dof, 7)
        self.assertEqual(chain.hand_dof, 5)
        self.assertEqual(
            chain.hand_joint_names,
            (
                "right_hand_thumb_bend_joint",
                "right_hand_thumb_joint1",
                "right_hand_index_spread_joint",
                "right_hand_middle_joint1",
                "right_hand_index_joint1",
            ),
        )

    def test_single_iteration_reduces_pose_error(self):
        chain = default_xarm7_xhand_chain()
        initial = np.zeros(7)
        start, _ = forward_kinematics(chain, initial)
        p, r = forward_kinematics(chain, [.1]*7)
        q = inverse_kinematics(chain, initial, p, r, max_iters=1)
        achieved, _ = forward_kinematics(chain, q)
        self.assertLess(np.linalg.norm(achieved-p), np.linalg.norm(start-p))

    def test_fk_ik_fk_accuracy_and_exact_batch_invariance(self):
        chain = default_xarm7_xhand_chain()
        q = np.random.default_rng(31).uniform(-.65, .65, (8, 7))
        p, r = forward_kinematics(chain, q)
        initial = q + .09
        batch = inverse_kinematics(chain, initial, p, r)
        achieved, rotation = forward_kinematics(chain, batch)
        self.assertLess(np.linalg.norm(achieved-p, axis=1).max(), .001)
        np.testing.assert_allclose(rotation, r, atol=1e-4)
        for i in range(len(batch)):
            one = slice(i, i+1)
            p1, r1 = forward_kinematics(chain, q[one])
            np.testing.assert_array_equal(p1, p[one])
            np.testing.assert_array_equal(r1, r[one])
            np.testing.assert_array_equal(inverse_kinematics(chain, initial[one], p1, r1),
                                          batch[one])
            np.testing.assert_array_equal(inverse_kinematics(chain, initial[i], p[i], r[i]),
                                          batch[i])

    def test_trajectory_excludes_start(self):
        np.testing.assert_array_equal(phase_ramp(2), [.5, 1])
        np.testing.assert_array_equal(linear_joint_trajectory([1, 2], [3, 4], 2), [[2, 3], [3, 4]])

    def test_grasp_basis_is_right_handed(self):
        for yaw in np.linspace(-np.pi, np.pi, 9):
            for pitch in (0, 22, 90):
                r, u, v = grasp_approach_basis(yaw, pitch)
                np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
                self.assertAlmostEqual(np.linalg.det(r), 1.)
                np.testing.assert_allclose(u, [np.cos(yaw), np.sin(yaw), 0.])
                np.testing.assert_allclose(v, [-np.sin(yaw), np.cos(yaw), 0.])
                np.testing.assert_allclose(r[:, 1], -v)
                a = np.deg2rad(pitch)
                np.testing.assert_allclose(r[:, 2], np.sin(a)*u - [0., 0., np.cos(a)])

    def test_quintic_excludes_start_and_eases_ends(self):
        t = smoothstep_quintic(20)
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertTrue(0 < t[0] < .005)
        self.assertAlmostEqual(t[9], .5)
        self.assertAlmostEqual(t[-1], 1.)
        self.assertAlmostEqual(t[0], 1. - t[-2])
        with self.assertRaisesRegex(ValueError, "positive step count required"):
            smoothstep_quintic(0)

    def test_bounded_ik_exact_batch_invariance(self):
        chain = default_xarm7_xhand_chain()
        q = np.random.default_rng(17).uniform(-.6, .6, (8, 7))
        p, r = forward_kinematics(chain, q)
        limits = ((-.45, .45),)*7 + ((0., 1.),)*12
        kwargs = dict(joint_limits_rad=limits, limit_margin_rad=.05, max_iters=12)
        batch = inverse_kinematics(chain, q, p, r, **kwargs)
        self.assertEqual(np.abs(batch).max(), .4)
        for i in range(8):
            row = slice(i, i+1)
            one = inverse_kinematics(chain, q[row], p[row], r[row], **kwargs)
            np.testing.assert_array_equal(one, batch[row])
        for invalid in (limits[:6], ((1., 0.),)*7, ((0., .01),)*7):
            with self.assertRaises(ValueError):
                inverse_kinematics(chain, q, p, r, joint_limits_rad=invalid, limit_margin_rad=.05)

    def test_xhand_pair_exclusions(self):
        names = [f"arm{i}" for i in range(9)] + [
            "palm", "thumb_link1", "thumb_link2", "thumb_link3", "index_spread",
            "index_link2", "mid_link1", "ring_link4",
        ]
        pairs = xhand_self_collision_filtered_pairs(names)
        self.assertEqual(pairs, tuple(sorted(set(pairs))))
        for pair in (("arm7", "palm"), ("palm", "thumb_link2"), ("thumb_link1", "thumb_link3"),
                     ("index_spread", "mid_link1"), ("palm", "mid_link1")):
            self.assertIn(pair, pairs)
        for pair in (("arm6", "palm"), ("palm", "thumb_link3"), ("thumb_link1", "mid_link1"),
                     ("palm", "ring_link4"), ("index_link2", "mid_link1")):
            self.assertNotIn(pair, pairs)


class TreeTests(unittest.TestCase):
    xml = """<robot name="branch">
    <link name="root"/><link name="base"/><link name="elbow"/><link name="spacer"/>
    <link name="palm"/><link name="thumb"/><link name="tip"/>
    <joint name="slide" type="prismatic"><parent link="palm"/><child link="tip"/>
    <axis xyz="0 2 0"/><limit lower="0" upper=".1"/></joint>
    <joint name="mount" type="fixed"><parent link="root"/><child link="base"/>
    <origin xyz="0 0 1"/></joint>
    <joint name="yaw" type="continuous"><parent link="base"/><child link="elbow"/>
    <axis xyz="0 0 1"/></joint>
    <joint name="offset" type="fixed"><parent link="elbow"/><child link="spacer"/>
    <origin xyz=".2 0 0" rpy="0 0 1.5707963267948966"/></joint>
    <joint name="wrist" type="revolute"><parent link="spacer"/><child link="palm"/>
    <limit lower="-1" upper="1"/></joint>
    <joint name="opposition" type="revolute"><parent link="palm"/><child link="thumb"/>
    <origin xyz=".04 0 0"/></joint></robot>"""

    def test_branch_order_fixed_offsets_and_linear_motion(self):
        tree = UrdfKinematicTree.from_urdf_xml(self.xml)
        self.assertEqual(tree.root_link, "root")
        self.assertEqual(tree.leaf_links, ("thumb", "tip"))
        self.assertEqual(tree.active_joint_names, ("slide", "yaw", "wrist", "opposition"))
        self.assertEqual(tree.hand_joint_names, ("slide", "opposition"))
        self.assertEqual(tree.arm_joint_names, ("yaw", "wrist"))
        self.assertEqual(tree.joint_limits_rad[0], (0., .1))
        frames = tree.link_transforms([.05, np.pi/2, .2, .3])
        self.assertEqual(set(frames), set(tree.link_names))
        position, rotation = forward_kinematics(tree.arm_hand_chain(), [np.pi/2, .2])
        np.testing.assert_allclose(position, [0, .2, 1.], atol=1e-14)
        np.testing.assert_allclose(rotation, frames["palm"][:3, :3], atol=1e-14)
        np.testing.assert_allclose(frames["tip"][:3, 3], position+.05*rotation[:, 1], atol=1e-14)
        shifted = tree.link_transforms([0., np.pi/2, .2, .3], Pose7D((1, 0, 0), (1, 0, 0, 0)))
        np.testing.assert_allclose(shifted["thumb"][:3, 3], frames["thumb"][:3, 3]+[1, 0, 0])

    def test_reject_cycles_disconnected_and_symlinks(self):
        for xml in (self.xml.replace('parent link="root"', 'parent link="tip"'),
                    self.xml.replace('</robot>', '<link name="orphan"/></robot>'),
                    self.xml.replace('child link="tip"', 'child link="thumb"')):
            with self.assertRaises(ValueError):
                UrdfKinematicTree.from_urdf_xml(xml)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"robot.urdf"
            path.write_text(self.xml)
            self.assertEqual(UrdfKinematicTree.from_urdf_path(path).root_link, "root")
            alias = path.with_name("alias")
            alias.symlink_to(path)
            with self.assertRaises(ValueError):
                UrdfKinematicTree.from_urdf_path(alias)

    def test_six_yaw_hand_screen_and_unreachable_arm(self):
        xml = """<robot><link name="palm"/><link name="tip"/>
        <joint name="tip_fixed" type="fixed"><parent link="palm"/><child link="tip"/>
        <origin xyz="0 0 .07"/></joint></robot>"""
        tree = UrdfKinematicTree.from_urdf_xml(xml)
        result = screen_six_yaw_reachability(tree, [[0., 0., .12]])
        np.testing.assert_allclose(result["yaws_rad"], np.arange(6)*np.pi/3)
        self.assertEqual(result["reachable"], 6)
        self.assertEqual(result["within_12mm"], 6)
        self.assertEqual(screen_six_yaw_reachability(
            UrdfKinematicTree.from_urdf_xml(self.xml), [[10., 10., 0.]])["reachable"], 0)
        hand_joints = "".join(
            f'<link name="h{i}"/><joint name="hj{i}" type="revolute"><parent link="palm"/>'
            f'<child link="h{i}"/><origin xyz="0 0 .07"/><limit lower="{lo}" upper="{hi}"/></joint>'
            for i, (lo, hi) in enumerate([(0., 1.8326), *((-0.7, 1.57),)*11])
        )
        pos_tree = UrdfKinematicTree.from_urdf_xml(f'<robot><link name="palm"/>{hand_joints}</robot>')
        self.assertEqual(screen_six_yaw_reachability(pos_tree, [[0., 0., .12]])["reachable"], 6)

    def test_sphere_frame_and_digit_independence(self):
        points, radii = xhand_collision_spheres(np.zeros(12))
        self.assertEqual(points.shape, (len(radii), 3))
        self.assertTrue(np.all((radii >= .005) & (radii <= .021)))
        pose = Pose7D((.1, .2, .3), (0., 0., 1., 0.))
        moved, sizes = xhand_collision_spheres(np.zeros(12), pose)
        np.testing.assert_allclose(moved, transform_points(points, pose))
        np.testing.assert_array_equal(sizes, radii)
        bent, _ = xhand_collision_spheres([0.]*11+[.6])
        self.assertEqual(np.count_nonzero(np.linalg.norm(bent-points, axis=1)), 3)
        with self.assertRaises(ValueError):
            xhand_collision_spheres([0.]*11)

    def test_dls_exact_independence_and_bounds(self):
        chain = default_xarm7_xhand_chain()
        seed = np.array([.5, .35, 0., 1.25, 0., .9, 0.])
        goals = np.array([seed, seed+.03, seed-.1])
        p, r = forward_kinematics(chain, goals)
        q = solve_independent_dls_ik(chain, seed, p, r)
        np.testing.assert_array_equal(q[0], seed)
        for row, pos, rot in zip(q, p, r):
            single = solve_independent_dls_ik(chain, seed, pos, rot)
            np.testing.assert_array_equal(row, single)
            np.testing.assert_allclose(forward_kinematics(chain, row)[0], pos, atol=8e-5)
        bounded = solve_independent_dls_ik(chain, seed, p, r, joint_limits_rad=[(-.5, .5)]*7)
        self.assertLessEqual(np.abs(bounded).max(), .485)

    def test_from_kinematic_joints_explicit_palm_mimic_and_hand_frame(self):
        joints = (
            KinematicJointSpec("j1", "world", "l1", "revolute", (0.0, 0.0, 0.267), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0), (-3.14, 3.14), 3.14),
            KinematicJointSpec("m1", "l1", "bracket", "fixed", (-0.0375, 0.0375, 0.0), (1.57, 0.0, 0.0)),
            KinematicJointSpec("m2", "bracket", "right_hand_link", "fixed", (0.085, 0.07, 0.039),
                               (1.57, 0.0, 1.571592654)),
            KinematicJointSpec("thumb", "right_hand_link", "thumb_tip", "revolute",
                               (0.01, 0.04, 0.08), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.5), 3.0),
            KinematicJointSpec("mid1", "right_hand_link", "mid_prox", "revolute",
                               (0.0065, 0.004, 0.1082), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.9), 3.0),
            KinematicJointSpec("mid2", "mid_prox", "mid_dist", "revolute",
                               (0.0, 0.0, 0.0558), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.9), 3.0,
                               mimic_joint="mid1", mimic_multiplier=0.5, mimic_offset_rad=0.1),
            KinematicJointSpec("mid_tip_j", "mid_dist", "mid_tip", "fixed", (0.0, 0.0, 0.042248), (0.0, 0.0, 0.0)),
        )
        emb = EmbodimentPublicSpec(
            "xarm7_xhand_right", "right", Pose7D((0.1, -0.2, 0.0), (1.0, 0.0, 0.0, 0.0)),
            ("j1", "thumb", "mid1"), ((-3.14, 3.14), (0.0, 1.5), (0.0, 1.9)),
            "right_hand_link", ("thumb_tip", "mid_tip"), 1, 2, joints,
        )
        tree = kinematic_tree_from_embodiment(emb)
        self.assertEqual(tree.palm_link, "right_hand_link")
        self.assertEqual(tree.arm_joint_names, ("j1",))
        self.assertEqual(tree.hand_joint_names, ("thumb", "mid1"))
        chain = arm_hand_chain_from_embodiment(emb)
        pos, rot = forward_kinematics(chain, [0.4], emb.base_pose_world)
        frames = tree.link_transforms([0.4, 0.0, 0.0], emb.base_pose_world)
        np.testing.assert_allclose(pos, frames["right_hand_link"][:3, 3], atol=1e-12)
        np.testing.assert_allclose(rot, frames["right_hand_link"][:3, :3], atol=1e-12)
        bent = tree.link_transforms([0.0, 0.5, 0.8])
        open_f = tree.link_transforms([0.0, 0.0, 0.0])
        self.assertGreater(
            np.linalg.norm(bent["mid_tip"][:3, 3] - open_f["mid_tip"][:3, 3]), 0.05
        )
        hf = hand_kinematic_frame(tree, "right_hand_link", ("thumb_tip", "mid_tip"),
                                  q_open=[0.0, 0.0], q_closed=[0.6, 0.8])
        self.assertAlmostEqual(hf["finger_reach_m"], 0.1082 + 0.0558 + 0.042248 * np.cos(0.1), places=6)
        np.testing.assert_allclose(hf["curl_axis_palm"], [1.0, 0.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(hf["canonical_to_palm_rot"], np.eye(3), atol=1e-3)
        pts, radii = hand_collision_spheres(tree, [0.0, 0.0], palm_link="right_hand_link")
        self.assertEqual(pts.shape[0], len(radii))
        self.assertGreater(pts[:, 2].max(), 0.19)

    def test_arm_hand_chain_rejects_prismatic_and_mimic_trunk_joints(self):
        prismatic = (
            KinematicJointSpec("j1", "base", "l1", "prismatic", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0), (0.0, 0.5)),
        )
        p_tree = UrdfKinematicTree.from_kinematic_joints(prismatic, palm_link="l1")
        with self.assertRaises(ValueError):
            p_tree.arm_hand_chain()

        mimic_trunk = (
            KinematicJointSpec("j1", "base", "l1", "revolute", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0), (-1.0, 1.0)),
            KinematicJointSpec("j2", "l1", "palm", "revolute", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0), (-1.0, 1.0), mimic_joint="j1"),
        )
        m_tree = UrdfKinematicTree.from_kinematic_joints(mimic_trunk, palm_link="palm")
        with self.assertRaises(ValueError):
            m_tree.arm_hand_chain()

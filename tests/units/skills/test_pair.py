from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from dg_contracts import (
    EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, KinematicJointSpec, ObjectGeometryView,
    ObservationFrame, ObservationTrack, Pose7D, TaskId, TaskPublicSpec,
)
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics
from skills import plan_multi_grasp
from skills._motion import arms_for
from skills._pair import pair_poses


def _fixture(mimic: bool = True) -> tuple[TaskPublicSpec, ObservationFrame]:
    chain = default_xarm7_xhand_chain()
    zero = (0., 0., 0.)
    arm = tuple(KinematicJointSpec(name, f"l{i}", f"l{i+1}", "revolute", origin, zero, axis, (-3., 3.))
                for i, (name, origin, axis) in enumerate(zip(chain.arm_joint_names, chain.origins, chain.axes)))
    wrist = KinematicJointSpec("mount", "l7", "palm", "fixed", chain.palm_offset, zero)
    axis = (0., 1., 0.)
    hand = (
        KinematicJointSpec("a", "palm", "left", "revolute", (.04, 0., 0.), zero, axis, (-1., 0.)),
        KinematicJointSpec("b", "palm", "right", "revolute", (-.04, 0., 0.), zero, axis,
                           (0., 1.), mimic_joint="a" if mimic else None, mimic_multiplier=-1.),
        KinematicJointSpec("pad_a", "left", "thumb_tip", "fixed", (0., 0., .05), zero),
        KinematicJointSpec("pad_b", "right", "finger_tip", "fixed", (0., 0., .05), zero),
    )
    active = arm + hand[:1 if mimic else 2]
    names = tuple(j.name for j in active)
    limits = tuple(j.limits_rad for j in active)
    body = EmbodimentPublicSpec("hand", "right", chain.base_pose, names, limits, "palm",
                                ("thumb_tip", "finger_tip"), len(arm), len(active)-len(arm), (*arm, wrist, *hand))
    budget = ExecutionBudget(480, 6, 20)
    spec = TaskPublicSpec(TaskId.T5, "episode", ("a", "b"), (), (), ("hand",), names, limits, 20.,
                          ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, (body,), table_height_m=.12)
    targets = tuple(ObjectGeometryView(handle, pose_world=Pose7D((x, -.18, .136), (1., 0., 0., 0.)),
                                       bbox_extents_m=(.018, .026, .032))
                    for handle, x in zip(spec.target_handles, (.189, .211)))
    state = JointState("hand", names, (0.,) * len(names))
    obs = ObservationFrame(4, 0., spec.track, "synthetic", True, {}, (state,), targets, (), budget)
    return spec, obs


class PairTests(unittest.TestCase):
    def test_opposing_jaws_straddle_both_objects_then_collapse_the_gap(self) -> None:
        for mimic in (True, False):
            with self.subTest(mimic=mimic):
                spec, obs = _fixture(mimic)
                arm, = arms_for(spec, obs)
                chunks = plan_multi_grasp(spec, obs, obs.objects)
                self.assertEqual([chunk.action_id for chunk in chunks],
                                 ["4:reach", "4:pregrasp", "4:grasp", "4:close", "4:lift", "4:hold"])
                grasp = np.array(chunks[2].targets_rad[-1])
                closed = np.array(chunks[3].targets_rad[-1])
                lift = np.array(chunks[-1].targets_rad[-1])
                for q, opened in ((grasp, True), (closed, False)):
                    frames = arm.tree.link_transforms(q, arm.base)
                    pads = np.stack([frames[name][:3, 3] for name in arm.fingertip_links])
                    self.assertAlmostEqual(pads[:, 0].mean(), .2, delta=.002)
                    self.assertLess(np.ptp(pads[:, 2]), .002)
                    self.assertGreater(pads[:, 2].min()-.010, spec.table_height_m)
                    self.assertLess(pads[:, 2].max(), .152)
                    gap = np.ptp(pads[:, 0]) - .020
                    if opened:
                        self.assertGreater(gap, .040)
                    else:
                        self.assertLess(gap, .036)
                np.testing.assert_allclose(lift[arm.arm_dof:], closed[arm.arm_dof:])
                p, _ = forward_kinematics(arm.chain, grasp[:arm.arm_dof], arm.base)
                raised, _ = forward_kinematics(arm.chain, lift[:arm.arm_dof], arm.base)
                self.assertGreater(raised[2] - p[2], .15)

    def test_gap_changes_opening_and_height_difference_tilts_the_pads(self) -> None:
        spec, obs = _fixture()
        arm, = arms_for(spec, obs)
        box = np.array(list(product((-.5, .5), repeat=3)))
        def best(gap_m: float, height_m: float):
            centers = np.array([[.20, 0., .136], [.218+gap_m, 0., .12+height_m/2]])
            clouds = [box*[.018, .026, h]+c for h, c in zip((.032, height_m), centers)]
            return min(pair_poses(arm, clouds, centers, spec.table_height_m), key=lambda pose: pose.score)
        close = best(.003, .032)
        far = best(.020, .032)
        tall = best(.003, .065)
        self.assertGreater(far.opened[0], close.opened[0])
        self.assertGreater(abs(tall.rotation[2, 0]), .05)
        np.testing.assert_allclose(tall.rotation.T @ tall.rotation, np.eye(3), atol=1e-8)

    def test_gap_drives_inward_wrist_travel_without_a_separate_action(self) -> None:
        spec, obs = _fixture()
        arm, = arms_for(spec, obs)
        for gap_m, lower_m, upper_m in ((.004, 0., .0001), (.020, .003, .008)):
            with self.subTest(gap_m=gap_m):
                targets = tuple(replace(t, pose_world=replace(t.pose_world, xyz_m=(x, -.18, .136)))
                                for x, t in zip((.191-gap_m/2, .209+gap_m/2), obs.objects))
                chunks = plan_multi_grasp(spec, obs, targets)
                self.assertEqual(len(chunks), 6)
                rows = np.array([chunks[2].targets_rad[-1], *chunks[3].targets_rad])
                pos, rot = forward_kinematics(arm.chain, rows[:, :arm.arm_dof], arm.base)
                travel_m = pos[0, 0] - pos[-1, 0]
                self.assertGreaterEqual(travel_m, lower_m)
                self.assertLess(travel_m, upper_m)
                self.assertLessEqual(np.max(np.diff(pos[:, 0])), .0001)
                for q, xyz, basis in zip(rows, pos, rot, strict=True):
                    points, radii = arm.collision_spheres(q[arm.arm_dof:])
                    self.assertGreaterEqual(np.min(points @ basis[2] + xyz[2] - radii), spec.table_height_m)

    def test_degenerate_kinematics_and_rejected_motion_fall_back_to_the_existing_plan(self) -> None:
        spec, obs = _fixture()
        with patch("skills._pair.pair_poses", return_value=()):
            expected = plan_multi_grasp(spec, obs, obs.objects)
        with patch("skills._pair._tips", side_effect=ValueError("missing calibration")):
            self.assertEqual(plan_multi_grasp(spec, obs, obs.objects), expected)
        with patch("skills._pair._contact_frame", return_value=None):
            self.assertEqual(plan_multi_grasp(spec, obs, obs.objects), expected)
        with patch("skills._pair.trajectory", side_effect=ValueError("unreachable")):
            self.assertEqual(plan_multi_grasp(spec, obs, obs.objects), expected)

    def test_unequal_vertex_counts_keep_the_same_projected_outer_faces(self) -> None:
        spec, obs = _fixture()
        points = tuple(product((-.009, .009), (-.013, .013), (-.016, .016)))
        a, b = obs.objects
        targets = (replace(a, vertices_local_m=points),
                   replace(b, vertices_local_m=points + ((.008, .009, .011),)*31))
        old = plan_multi_grasp(spec, obs, obs.objects)
        new = plan_multi_grasp(spec, obs, targets)
        np.testing.assert_allclose(new[2].targets_rad[-1], old[2].targets_rad[-1], atol=1e-7)

    def test_pose_order_and_budget(self) -> None:
        spec, obs = _fixture()
        self.assertEqual(plan_multi_grasp(spec, obs, obs.objects), plan_multi_grasp(spec, obs, obs.objects[::-1]))
        with self.assertRaises(ValueError):
            plan_multi_grasp(spec, replace(obs, remaining_budget=ExecutionBudget(3, 2, 1)), obs.objects)
        with self.assertRaises(ValueError):
            plan_multi_grasp(spec, obs, (obs.objects[0], replace(obs.objects[1], pose_world=None)))

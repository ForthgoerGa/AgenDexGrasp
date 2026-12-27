import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics
from skills import CloudAttempt, CloudFrame
from skills.opc_t5_wuji import Candidate, _opposed


def _calibration() -> EmbodimentPublicSpec:
    zero = (0., 0., 0.)
    chain = default_xarm7_xhand_chain()
    joints = []
    parent = "base"
    for name, origin, axis in zip(chain.arm_joint_names, chain.origins, chain.axes, strict=True):
        joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", origin,
                                         zero, axis, (-3., 3.), 3.14))
        parent = joints[-1].child
    joints.append(KinematicJointSpec("offset", parent, "palm", "fixed", chain.palm_offset, zero))
    tips = []
    for digit in range(5):
        parent = "palm"
        root = (.02, .060, .018) if digit == 0 else (0., .021 * (digit - 2.5), .074)
        for index, offset in enumerate((root, (0., 0., .004), (0., 0., .037), (0., 0., .026))):
            name = f"digit{digit}_{index}"
            axis = (-1., 0., 0.) if index == 1 else (0., 1., 0.)
            limits = (-.55, .55) if index == 1 else (0., 1.55)
            joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", offset,
                                             zero, axis, limits, 4.5))
            parent = joints[-1].child
        tips.append(f"tip{digit}")
        joints.append(KinematicJointSpec(f"end{digit}", parent, tips[-1], "fixed", (0., 0., .019), zero))
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec("synthetic", "right", Pose7D(zero, (1., 0., 0., 0.)),
                                 tuple(j.name for j in active), tuple(j.limits_rad for j in active),
                                 "palm", tuple(tips), 7, 20, tuple(joints))


def _scene() -> CloudFrame:
    box = np.array(list(product(np.linspace(-.016, .016, 9), np.linspace(-.013, .013, 9),
                                np.linspace(0., .039, 9))))
    table = np.array(list(product(np.linspace(.2, .65, 16), np.linspace(-.3, .3, 16), [0.])))
    q_rad = np.r_[0., .35, 0., 1.25, 0., .9, 0., np.zeros(20)]
    return CloudFrame(0, (box + [.43, 0., 0.], box + [.474, 0., 0.]), table, q_rad)


class TestWujiPair(unittest.TestCase):
    def setUp(self) -> None:
        self.body = _calibration()
        self.scene = _scene()

    def test_sparse_edges_outside_the_pinch_band_keep_a_finite_opening(self) -> None:
        cloud = np.repeat([[-.0125, -.005, .009], [-.0125, .005, .009]], 8, axis=0)
        goals = np.array([[[0., -.019, .010], [0., .019, .010]],
                          [[0., -.005, .010], [0., .005, .010]]])
        chosen, gain = _opposed(cloud, goals, 0., np.full(2, .012))
        self.assertTrue(np.isfinite(chosen).all())
        self.assertGreaterEqual(gain, 0.)
        self.assertGreater(np.linalg.norm(chosen[0, 0] - chosen[0, 1]),
                           np.linalg.norm(chosen[1, 0] - chosen[1, 1]))

    def test_lost_mask_freezes_the_last_command_even_if_points_return(self) -> None:
        controller = Candidate((self.body,))
        for tick in range(12):
            last = controller(replace(self.scene, tick=tick))
        missing = (self.scene.targets_m[0], np.empty((0, 3)))
        for tick, masks in ((12, missing), (13, ()), (14, self.scene.targets_m)):
            command = controller(replace(self.scene, tick=tick, targets_m=masks))
            np.testing.assert_array_equal(command, last)
            command[:] = 0.

    def test_two_low_opposed_pinches_then_stationary_raised_wrist_for_last_121_samples(self) -> None:
        controller = Candidate((self.body,))
        attempt = CloudAttempt("T5", (self.body,), controller, simulated=True)
        measured = self.scene.q_rad
        rows = []
        for tick in range(481):
            clouds = self.scene.targets_m
            if tick % 2:
                clouds = tuple(c[::-1] for c in clouds[::-1])
            measured = attempt.step(tick, clouds, self.scene.environment_m, measured)
            rows.append(measured)
        plan = controller.plan
        self.assertIsNotNone(plan)
        rows = np.asarray(rows)
        self.assertTrue((np.abs(np.diff(rows, axis=0)) <= controller.step_rad + 1.e-8).all())
        xyz_m, rotations = forward_kinematics(controller.chain, rows[:, :7], self.body.base_pose_world)
        self.assertGreater(np.min(xyz_m[-121:, 2]) - xyz_m[plan.closing, 2], .145)
        self.assertLess(np.ptp(xyz_m[-121:], axis=0).max(), 1.e-6)
        for tick, aperture_m in ((plan.closing, .054), (plan.lifting - 1, .026)):
            tips_m = controller.hand.pads(rows[tick, 7:], rotations[tick])[0] + xyz_m[tick]
            for x_m in (.43, .474):
                opposed_m = tips_m[abs(tips_m[:, 0] - x_m) < .005]
                self.assertEqual(len(opposed_m), 2)
                self.assertTrue((opposed_m[:, 2] < .023).all())
                self.assertTrue((opposed_m[:, 2] > .008).all())
                self.assertAlmostEqual(np.ptp(opposed_m[:, 1]), aperture_m, delta=.008)

    def test_only_fingers_on_dropping_target_increase_preload_despite_mask_swaps(self) -> None:
        def response(drop_m: float, swap: bool) -> np.ndarray:
            controller = Candidate((self.body,))
            controller(self.scene)
            plan = controller.plan
            self.assertIsNotNone(plan)
            start_m = plan.fit.position_m[2]
            for tick in range(plan.lifting - 1, plan.lifting + 42):
                q_rad = plan.rows_rad[tick]
                xyz_m, rotation = forward_kinematics(controller.chain, q_rad[:7], controller.base)
                dz_m = xyz_m[2] - start_m
                clouds = tuple(p + [0., 0., dz_m - (drop_m if i == 0 and tick >= plan.lifting else 0.)]
                               for i, p in enumerate(self.scene.targets_m))
                if swap and tick % 2:
                    clouds = tuple(p[::-1] for p in clouds[::-1])
                row = q_rad.copy()
                controller._adjust(CloudFrame(tick, clouds, self.scene.environment_m, q_rad), plan, row)
            pads_m = controller.hand.pads(row[7:], rotation)[0] + xyz_m
            return np.array([np.ptp(pads_m[abs(pads_m[:, 0] - x) < .008, 1]) for x in (.43, .474)])

        matched = response(0., False)
        slipped = response(.012, True)
        np.testing.assert_allclose(slipped, response(.012, False), atol=1.e-9)
        self.assertLess(slipped[0], matched[0] - .003)
        self.assertAlmostEqual(slipped[1], matched[1], delta=.0001)

    def test_obstacle_intersecting_both_approaches_keeps_initial_pose(self) -> None:
        wall_m = np.array(list(product(np.linspace(.39, .52, 24), np.linspace(-.05, .05, 20), [.080])))
        blocked = np.vstack((self.scene.environment_m, wall_m))
        low, high = np.array(self.body.joint_limits_rad).T
        interior = np.clip(self.scene.q_rad, low + .0001, high - .0001)
        for start in (interior, self.scene.q_rad):
            controller = Candidate((self.body,))
            for tick in (0, 120, 360, 480):
                result = controller(CloudFrame(tick, self.scene.targets_m, blocked, start))
                np.testing.assert_array_equal(result, interior)

    def test_sparse_swapped_masks_at_reset_keep_the_same_unequal_height_contacts(self) -> None:
        poses = []
        short, tall = self.scene.targets_m
        clouds = (short[::7] * [1., 1., .58], tall[::6] * [1., 1., 1.35])
        for points in (clouds, tuple(p[::-1] for p in clouds[::-1])):
            controller = Candidate((self.body,))
            controller(CloudFrame(0, points, self.scene.environment_m[::-1], self.scene.q_rad))
            self.assertIsNotNone(controller.plan)
            fit = controller.plan.fit
            pads_m = controller.hand.pads(fit.closed_rad, fit.rotation)[0] + fit.position_m
            lower_m = pads_m[abs(pads_m[:, 0] - .43) < .006]
            upper_m = pads_m[abs(pads_m[:, 0] - .474) < .006]
            self.assertEqual(len(lower_m), 2)
            self.assertEqual(len(upper_m), 2)
            self.assertGreater(upper_m[:, 2].min() - lower_m[:, 2].max(), .006)
            poses.append(controller.plan.rows_rad)
        np.testing.assert_array_equal(*poses)

    def test_hinge_and_fixed_alias_report_the_same_distal_contact_and_jacobian(self) -> None:
        distal = tuple(f"digit{i}_3_link" for i in range(5))
        spheres = tuple((link, (0., 0., .0095), .008 / .48) for link in distal)
        joints = tuple(replace(j, origin_xyz_m=(0., 0., 0.)) if j.name.startswith("end") else j
                       for j in self.body.kinematic_joints)
        body = replace(self.body, kinematic_joints=joints, link_collision_spheres=spheres)
        hand = Candidate((self.body,)).hand
        expected = hand.pads(hand.bent, np.eye(3))
        for tips in (distal, body.fingertip_links):
            calibrated = Candidate((replace(body, fingertip_links=tips),)).hand
            pads_m, jacobian, _ = calibrated.pads(hand.bent, np.eye(3))
            np.testing.assert_allclose(pads_m, expected[0], atol=1.e-10)
            np.testing.assert_allclose(jacobian, expected[1], atol=1.e-10)

    def test_resampling_curved_masks_keeps_both_pinches_steady_until_shared_drop(self) -> None:
        controller = Candidate((self.body,))
        attempt = CloudAttempt("T5", (self.body,), controller, simulated=True)
        rng = np.random.default_rng(20)
        q_rad = self.scene.q_rad
        spans_m = []
        for tick in range(481):
            rise_m = 0.
            plan = controller.plan
            if plan is not None and tick >= plan.lifting:
                pos_m, _ = forward_kinematics(controller.chain, q_rad[:7], controller.base)
                rise_m = pos_m[2] - plan.fit.position_m[2]
            centers_m = np.array([[.43, 0., .0195], [.474, 0., .0195]])
            centers_m[:, 2] += rise_m - (.012 if tick > 410 else 0.)
            rays = rng.normal(size=(2, 32 if tick else 8192, 3))
            rays /= np.linalg.norm(rays, axis=2, keepdims=True)
            clouds = rays * [.016, .013, .0195] + centers_m[:, None]
            masks = tuple(clouds[::-1] if tick % 2 else clouds)
            q_rad = attempt.step(tick, masks, self.scene.environment_m, q_rad)
            if tick >= 360:
                self.assertIsNotNone(plan)
                pos_m, rot = forward_kinematics(controller.chain, q_rad[:7], controller.base)
                self.assertGreater(pos_m[2] - plan.fit.position_m[2], .145)
                pads_m = controller.hand.pads(q_rad[7:], rot)[0] + pos_m
                spans_m.append([np.ptp(pads_m[abs(pads_m[:, 0] - x) < .007, 1]) for x in (.43, .474)])
        stable_m = np.array(spans_m[:50])
        tightened_m = np.array(spans_m[-25:])
        self.assertLess(np.ptp(stable_m, axis=0).max(), .0007)
        self.assertTrue((stable_m.min(0) - tightened_m.max(0) > .004).all())

    def test_rotated_thin_and_broad_parts_use_short_opposing_faces_with_table_clearance(self) -> None:
        for angle_deg, separation_m, thickness_m in ((45., .066, .008), (-35., .070, .010)):
            with self.subTest(angle_deg=angle_deg):
                angle_rad = np.deg2rad(angle_deg)
                c, s = np.cos(angle_rad), np.sin(angle_rad)
                rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                targets = []
                for i, extent_m in enumerate(((.054, .024, thickness_m), (.030, .053, .022))):
                    shape_m = self.scene.targets_m[i] - [(.43, .474)[i], 0., 0.]
                    points_m = shape_m * (np.asarray(extent_m) / [.032, .026, .039])
                    points_m[:, 0] += (i - .5) * separation_m
                    targets.append(points_m @ rotation.T + [.452, 0., 0.])
                controller = Candidate((self.body,))
                controller(replace(self.scene, targets_m=tuple(targets)))
                plan = controller.plan
                self.assertIsNotNone(plan)
                fit = plan.fit
                first_m = controller.hand.pads(fit.opened_rad, fit.rotation)[0] + fit.position_m
                for points_m in targets:
                    distances_m = np.linalg.norm(first_m[1:, None, :2] - points_m[:, :2], axis=2)
                    self.assertGreater((distances_m.min(1) - controller.hand.radii_m[1:]).min(), .0004)
                for row in plan.rows_rad[plan.closing:plan.lifting + 1]:
                    palm_m, rot = forward_kinematics(controller.chain, row[:7], controller.base)
                    pads_m = controller.hand.pads(row[7:], rot)[0] + palm_m
                    self.assertGreater((pads_m[:, 2] - controller.hand.radii_m).min(), .0001)
                local_m = (pads_m[1:] - [.452, 0., 0.]) @ rotation
                low_m, high_m = local_m[local_m[:, 0] < 0.], local_m[local_m[:, 0] > 0.]
                self.assertEqual(len(low_m), 2)
                self.assertEqual(len(high_m), 2)
                self.assertLess(low_m[:, 2].max(), .0095)
                self.assertLess(np.ptp(low_m[:, 0]), .004)
                self.assertGreater(np.ptp(low_m[:, 1]), .020)
                self.assertGreater(np.ptp(high_m[:, 0]), .025)
                self.assertLess(np.ptp(high_m[:, 1]), .004)

    def test_thin_pair_with_no_room_between_targets_keeps_all_pads_outside_the_gap(self) -> None:
        unit = (self.scene.targets_m[0] - [.43, 0., 0.]) / [.032, .026, .039]
        targets = (unit * [.05, .021, .009] + [.424, 0., 0.],
                   unit * [.032, .052, .023] + [.474, 0., 0.])
        controller = Candidate((self.body,))
        controller(replace(self.scene, targets_m=targets))
        self.assertIsNotNone(controller.plan)
        fit = controller.plan.fit
        pads_m = controller.hand.pads(fit.opened_rad, fit.rotation)[0] + fit.position_m
        self.assertGreater(np.abs(pads_m[1:, 1]).min(), .018)
        self.assertLess(np.abs(pads_m[1:, 0, None] - [.424, .474]).min(1).max(), .006)

    def test_distal_frame_and_surface_clear_the_table_during_low_asymmetric_closure(self) -> None:
        spheres = tuple((f"tip{i}", (0., 0., -.009), .013) for i in range(5))
        body = replace(self.body, link_collision_spheres=spheres)
        unit = (self.scene.targets_m[0] - [.43, 0., 0.]) / [.032, .026, .039]
        targets = (unit * [.045, .016, .011] + [.424, 0., 0.],
                   unit * [.032, .039, .037] + [.478, 0., 0.])
        controller = Candidate((body,))
        controller(replace(self.scene, targets_m=targets))
        plan = controller.plan
        self.assertIsNotNone(plan)
        heights_m = []
        for row in plan.rows_rad[plan.closing:plan.lifting + 1]:
            poses = controller.hand.tree.link_transforms(row[controller.hand.order], body.base_pose_world)
            tips_m = np.stack([poses[k][:3, 3] for k in body.fingertip_links[1:]])
            self.assertGreater(tips_m[:, 2].min(), .0001)
            centers_m = np.stack([(poses[k] @ [0., 0., -.009, 1.])[:3] for k in body.fingertip_links[1:]])
            self.assertGreater(centers_m[:, 2].min(), .008)
            heights_m.append(centers_m[:, 2].min())
        self.assertGreater(min(heights_m[:len(heights_m) // 2]), .010)
        self.assertGreater(heights_m[0] - heights_m[-1], .0005)
        low_m = centers_m[abs(centers_m[:, 0] - .424) < .008]
        self.assertEqual(len(low_m), 2)
        self.assertLess(low_m[:, 2].max(), .011)
        self.assertLess(np.ptp(low_m[:, 1]), .021)

    def test_missing_or_ambiguous_tip_spheres_preserve_the_uncalibrated_path(self) -> None:
        tips = tuple((f"tip{i}", (0., 0., -.009), .013) for i in range(5))
        other = tuple((f"tip{i}", (0., 0., -.006), .010) for i in range(5))
        unit = (self.scene.targets_m[0] - [.43, 0., 0.]) / [.032, .026, .039]
        scene = replace(self.scene, targets_m=(unit * [.045, .016, .011] + [.424, 0., 0.],
                                               unit * [.032, .039, .037] + [.478, 0., 0.]))
        fallback = Candidate((self.body,))
        fallback(scene)
        self.assertIsNotNone(fallback.plan)
        for spheres in (tips[:1], tips + other):
            with self.subTest(spheres=len(spheres)):
                controller = Candidate((replace(self.body, link_collision_spheres=spheres),))
                controller(scene)
                self.assertIsNotNone(controller.plan)
                np.testing.assert_array_equal(controller.plan.rows_rad, fallback.plan.rows_rad)
        partial = Candidate((replace(self.body, link_collision_spheres=tips + other[:2] + other[3:]),))
        partial(scene)
        self.assertIsNotNone(partial.plan)
        fit = partial.plan.fit
        self.assertIsNotNone(fit.low)
        self.assertGreater(partial._closure_clearance(fit, 0.), 0.)
        self.assertEqual(fallback._closure_clearance(fit, 0.), 0.)

    def test_early_slip_lowers_only_stalled_pair_and_keeps_preload_after_recovery(self) -> None:
        def response(stalled: bool) -> np.ndarray:
            controller = Candidate((self.body,))
            controller(self.scene)
            plan = controller.plan
            self.assertIsNotNone(plan)
            snapshots = []
            for tick in range(plan.lifting - 2, 481):
                measured = plan.rows_rad[tick]
                palm_m, rot = forward_kinematics(controller.chain, measured[:7], controller.base)
                rise_m = max(0., palm_m[2] - plan.fit.position_m[2])
                lag_m = min(.012, rise_m) if stalled and rise_m <= .055 else 0.
                targets = tuple(points + [0., 0., rise_m - (lag_m if i == 0 else 0.)]
                                for i, points in enumerate(self.scene.targets_m))
                if tick % 2:
                    targets = targets[::-1]
                row = measured.copy()
                controller._adjust(CloudFrame(tick, targets, self.scene.environment_m, measured), plan, row)
                if (not snapshots and rise_m >= .016) or tick == 480:
                    centers_m = controller.hand.pads(row[7:], rot)[0] + palm_m
                    snapshots.append([centers_m[abs(centers_m[:, 0] - x) < .008] for x in (.43, .474)])
            return np.array(snapshots)

        following = response(False)
        recovering = response(True)
        np.testing.assert_allclose(recovering[:, 1], following[:, 1], atol=1.e-8)
        self.assertLess(recovering[0, 0, :, 2].mean(), following[0, 0, :, 2].mean() - .001)
        self.assertLess(np.ptp(recovering[1, 0, :, 1]), np.ptp(following[1, 0, :, 1]) - .002)
        self.assertAlmostEqual(recovering[1, 0, :, 2].mean(), following[1, 0, :, 2].mean(), delta=.001)

    def test_unequal_height_grasp_balances_stalled_pad_without_disturbing_tall_pair(self) -> None:
        controller = Candidate((self.body,))
        targets = (self.scene.targets_m[0] * [1., 1., .43], self.scene.targets_m[1] * [1., 1., 1.75])
        controller(replace(self.scene, targets_m=targets))
        plan = controller.plan
        self.assertIsNotNone(plan)
        fit = plan.fit
        active = fit.contacts.active
        low = np.flatnonzero(active & (fit.contacts.owners == 0))
        high = np.flatnonzero(active & (fit.contacts.owners == 1))
        normal = fit.contacts.goals_m[1] - fit.contacts.goals_m[0]
        normal /= np.maximum(.001, np.linalg.norm(normal, axis=1, keepdims=True))

        def response(blocked: int | None) -> np.ndarray:
            candidate = Candidate((self.body,))
            candidate(replace(self.scene, targets_m=targets[::-1]))
            for tick in range(plan.lifting - 20, plan.lifting):
                measured = plan.rows_rad[tick].copy()
                if blocked is not None:
                    mask = candidate.hand.owner == blocked
                    measured[7:][mask] = fit.opened_rad[mask]
                pair = targets[::-1] if tick % 2 else targets
                row = plan.rows_rad[tick].copy()
                candidate._adjust(CloudFrame(tick, pair, self.scene.environment_m, measured), plan, row)
            pads_m = candidate.hand.pads(row[7:], fit.rotation)[0]
            nominal_m = candidate.hand.pads(fit.closed_rad, fit.rotation)[0]
            return ((pads_m - nominal_m) * normal).sum(1)

        free = response(None)
        self.assertGreater(free[low].min(), free[high].max() + .0005)
        for blocked, opposing in (low, low[::-1]):
            with self.subTest(blocked=blocked):
                adjusted = response(blocked)
                np.testing.assert_allclose(adjusted[high], free[high], atol=1.e-8)
                self.assertLess(adjusted[blocked], 0.)
                self.assertGreater(adjusted[opposing], .001)

    def test_calibrated_short_digit_changes_grasp_side_when_both_approaches_are_reachable(self) -> None:
        center_m = np.array([.452, 0., 0.])
        for shorter in (1, 2):
            joints = tuple(replace(j, origin_xyz_m=(0., j.origin_xyz_m[1], .057))
                           if j.name == f"digit{shorter}_0" else j for j in self.body.kinematic_joints)
            body = replace(self.body, kinematic_joints=joints)
            for sizes in ((.43, 1.75), (1.75, .43)):
                with self.subTest(shorter=shorter, heights=sizes):
                    pair = tuple((p - center_m)[:, [1, 0, 2]] * [1., 1., z] + center_m
                                 for p, z in zip(self.scene.targets_m, sizes, strict=True))
                    controller = Candidate((body,))
                    controller(replace(self.scene, targets_m=pair[::-1]))
                    self.assertIsNotNone(controller.plan)
                    row = controller.plan.rows_rad[controller.plan.lifting]
                    frames = controller.hand.tree.link_transforms(row[controller.hand.order], body.base_pose_world)
                    tip_m = frames[body.fingertip_links[shorter]][:3, 3]
                    tall_m = pair[np.argmax(sizes)].mean(0)
                    low_m = pair[np.argmin(sizes)].mean(0)
                    self.assertLess(abs(tip_m[1] - tall_m[1]), .012)
                    self.assertGreater(abs(tip_m[1] - low_m[1]), .032)

    def test_short_digit_preference_allows_only_reachable_wrist_orientation(self) -> None:
        joints = tuple(replace(j, origin_xyz_m=(0., j.origin_xyz_m[1], .057))
                       if j.name == "digit1_0" else j for j in self.body.kinematic_joints)
        body = replace(self.body, kinematic_joints=joints)
        pair = (self.scene.targets_m[0] * [1., 1., 1.75], self.scene.targets_m[1] * [1., 1., .43])
        controller = Candidate((body,))
        controller(replace(self.scene, targets_m=pair))
        self.assertIsNotNone(controller.plan)
        row = controller.plan.rows_rad[controller.plan.lifting]
        frames = controller.hand.tree.link_transforms(row[controller.hand.order], body.base_pose_world)
        self.assertLess(abs(frames["tip1"][0, 3] - pair[1].mean(0)[0]), .012)

    def test_visual_surfaces_below_table_still_use_upper_support_plane_for_closure(self) -> None:
        table = self.scene.environment_m
        scene = replace(self.scene, environment_m=np.vstack((table, table - [0., 0., .034])),
                        targets_m=tuple(p - [0., 0., .008] for p in self.scene.targets_m))
        candidate = Candidate((self.body,))
        candidate(scene)
        self.assertIsNotNone(candidate.plan)
        fit = candidate.plan.fit
        pads_m = candidate.hand.pads(fit.closed_rad, fit.rotation)[0] + fit.position_m
        self.assertGreater((pads_m[:, 2] - candidate.hand.radii_m).min(), .001)

    def test_partial_resistance_tightens_one_pair_before_lift_and_yields_under_heavy_deflection(self) -> None:
        candidate = Candidate((self.body,))
        candidate(self.scene)
        plan = candidate.plan
        self.assertIsNotNone(plan)
        fit = plan.fit
        contacts = fit.contacts
        first = contacts.active & (contacts.owners == 0)
        second = contacts.active & (contacts.owners == 1)
        normal = contacts.goals_m[1] - contacts.goals_m[0]
        normal /= np.maximum(.001, np.linalg.norm(normal, axis=1, keepdims=True))

        def response(tick: int, lag: float) -> np.ndarray:
            row = plan.rows_rad[tick].copy()
            measured = row.copy()
            hold = np.where(first[candidate.hand.owner], lag, .65)
            measured[7:] += hold * (fit.opened_rad - fit.closed_rad)
            masks = self.scene.targets_m[::-1] if tick % 2 else self.scene.targets_m
            candidate._adjust(CloudFrame(tick, masks, self.scene.environment_m, measured), plan, row)
            before_m = candidate.hand.pads(plan.rows_rad[tick, 7:], fit.rotation)[0]
            after_m = candidate.hand.pads(row[7:], fit.rotation)[0]
            return ((after_m - before_m) * normal).sum(1)

        for tick in range(plan.lifting - 15, plan.lifting):
            stroke_m = response(tick, .17)
        self.assertGreater(stroke_m[first].min(), .0015)
        self.assertLess(stroke_m[first].max(), .005)
        self.assertLess(np.abs(stroke_m[second]).max(), .0001)
        for tick in range(plan.lifting, plan.lifting + 14):
            stroke_m = response(tick, .85)
        self.assertLess(np.abs(stroke_m[first]).max(), .0005)

    def test_recovery_follows_only_stalled_target_then_releases_without_disturbing_supported_pair(self) -> None:
        def commands(stall: int | None, swap: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            candidate = Candidate((self.body,))
            candidate(self.scene)
            plan = candidate.plan
            self.assertIsNotNone(plan)
            rows = []
            pad_z_m = []
            rise_m = []
            for tick in range(1, 481):
                measured = plan.rows_rad[tick]
                pos_m, rot = forward_kinematics(candidate.chain, measured[:7], candidate.base)
                height_m = max(0., pos_m[2] - plan.fit.position_m[2]) if tick >= plan.lifting else 0.
                rise_m.append(height_m)
                masks = tuple(p + [0., 0., 0. if i == stall and height_m < .026 else height_m]
                              for i, p in enumerate(self.scene.targets_m))
                if swap and tick % 2:
                    masks = tuple(p[::-1] for p in masks[::-1])
                command = candidate(replace(self.scene, tick=tick, q_rad=measured, targets_m=masks))
                rows.append(command)
                points_m = candidate.hand.pads(command[7:], rot)[0] + pos_m
                pad_z_m.append(points_m[:, 2])
            rows = np.asarray(rows)
            self.assertTrue((rows >= candidate.limits[:, 0]).all())
            self.assertTrue((rows <= candidate.limits[:, 1]).all())
            self.assertTrue((abs(np.diff(rows, axis=0)) <= candidate.step_rad + 1.e-9).all())
            return rows, np.asarray(pad_z_m), np.asarray(rise_m)

        controller = Candidate((self.body,))
        controller(self.scene)
        contacts = controller.plan.fit.contacts
        stable, normal_z_m, rise_m = commands(None, False)
        for target in (0, 1):
            with self.subTest(stall=target):
                rows, pads_z_m, _ = commands(target, True)
                np.testing.assert_array_equal(rows, commands(target, False)[0])
                affected = contacts.active & (contacts.owners == target)
                protected = np.r_[np.ones(7, dtype=bool), ~affected[controller.hand.owner]]
                np.testing.assert_array_equal(rows[:, protected], stable[:, protected])
                np.testing.assert_array_equal(rows[rise_m == 0.], stable[rise_m == 0.])
                early = (rise_m > .012) & (rise_m < .022)
                self.assertGreater((normal_z_m - pads_z_m)[early][:, affected].mean(), .002)
                self.assertGreater(pads_z_m[early][:, affected].min(), .008)
                self.assertLess(abs((normal_z_m - pads_z_m)[-1, affected]).max(), .001)

    def test_shallow_bevel_shifts_both_opposing_pads_to_a_vertical_section_before_lift(self) -> None:
        import skills.opc_t5_wuji as wuji

        x_m, side, z_m = np.array(list(product(np.linspace(-.024, .024, 65), (-1., 1.),
                                                np.linspace(0., .016, 33)))).T
        width_m = np.where(x_m < .003, .018 - .85 * z_m, .012)
        cloud_m = np.column_stack((x_m, side * width_m, z_m))
        goals_m = np.array([[[0., -.030, .009], [0., .030, .009]],
                            [[0., -.016, .009], [0., .016, .009]]])
        radii_m = np.full(2, .006)
        selected_m, gain = wuji._opposed(cloud_m, goals_m, 0., radii_m)
        self.assertGreater(gain, .25)
        self.assertGreater(selected_m[1, :, 0].min(), .003)
        np.testing.assert_array_equal(selected_m, wuji._opposed(cloud_m[::-1], goals_m, 0., radii_m)[0])
        upright_m = np.column_stack((x_m, side * .012, z_m))
        np.testing.assert_array_equal(wuji._opposed(upright_m, goals_m, 0., radii_m)[0], goals_m)

    def test_release_before_lift_requires_both_pads_to_deflect_upward_under_opposing_load(self) -> None:
        scene = replace(self.scene, targets_m=tuple(p * [1., 1., .4] for p in self.scene.targets_m))
        candidate = Candidate((self.body,))
        candidate(scene)
        contacts = candidate.plan.fit.contacts
        first = np.flatnonzero(contacts.active & (contacts.owners == 0))
        lag_m = np.full(5, .005)
        blocked_m = np.zeros(5)
        blocked_m[first[0]] = .002
        candidate._unweight(contacts, lag_m, blocked_m, 10)
        np.testing.assert_array_equal(candidate.release_m, np.zeros(2))
        blocked_m[first[1]] = .002
        candidate._unweight(contacts, np.zeros(5), blocked_m, 9)
        np.testing.assert_array_equal(candidate.release_m, np.zeros(2))
        for remaining in range(8, 0, -1):
            candidate._unweight(contacts, lag_m, blocked_m, remaining)
        self.assertGreater(candidate.release_m[0], .001)
        self.assertLessEqual(candidate.release_m[0], .0015)
        self.assertEqual(candidate.release_m[1], 0.)
        for remaining in range(0, -18, -1):
            candidate._unweight(contacts, lag_m, blocked_m, remaining)
        np.testing.assert_array_equal(candidate.release_m, np.zeros(2))

    def test_partial_hold_lowers_one_load_and_fresh_retry_relifts_both(self) -> None:
        controller = Candidate((self.body,))
        controller(self.scene)
        q = controller.plan.rows_rad[-1]
        controller.previous_rad = q.copy()
        raised = tuple(p + [0., 0., .145] for p in self.scene.targets_m)
        low, high = np.asarray(self.body.joint_limits_rad).T
        commands = []
        for tick in range(355, 481):
            masks = raised if tick <= 370 else (raised[0], self.scene.targets_m[1])
            if tick >= 455:
                masks = self.scene.targets_m
            row = controller(replace(self.scene, tick=tick, targets_m=masks, q_rad=q))
            self.assertTrue(np.all((row >= low + .0001) & (row <= high - .0001)))
            self.assertTrue(np.all(abs(row - q) <= controller.step_rad + 1.e-9))
            commands.append(row)
            q = row
        xyz_m, _ = forward_kinematics(controller.chain, np.array(commands)[:, :7], controller.base)
        self.assertLess(np.ptp(xyz_m[:16], axis=0).max(), 1.e-8)
        self.assertGreater(xyz_m[0, 2] - xyz_m[:, 2].min(), .10)
        with self.assertRaisesRegex(ValueError, "fresh"):
            controller.begin_retry(1)
        retry = Candidate((self.body,))
        retry.begin_retry(1)
        commands = []
        for tick in range(481):
            row = retry(replace(self.scene, tick=tick, q_rad=q))
            self.assertTrue(np.all((row >= low + .0001) & (row <= high - .0001)))
            self.assertTrue(np.all(abs(row - q) <= controller.step_rad + 1.e-9))
            commands.append(row)
            q = row
        xyz_m, _ = forward_kinematics(controller.chain, np.array(commands)[:, :7], controller.base)
        self.assertGreater(xyz_m[-121:, 2].min() - xyz_m[:, 2].min(), .120)

    def test_two_thin_targets_seat_the_pads_before_the_final_squeeze(self) -> None:
        spheres = tuple((tip, (0., 0., -.009), .014) for tip in self.body.fingertip_links)
        controller = Candidate((replace(self.body, link_collision_spheres=spheres),))
        targets = tuple(p * [1., 1., .36] for p in self.scene.targets_m)
        controller(replace(self.scene, targets_m=targets))
        plan = controller.plan
        self.assertIsNotNone(plan)
        self.assertTrue(plan.fit.contacts.thin[plan.fit.contacts.active].all())
        fit = plan.fit
        pads = controller.hand.pads(fit.closed_rad, fit.rotation, fit.low)[0]
        ends = controller.hand.pads(fit.closed_rad, fit.rotation, ends=True)[0]
        stroke = fit.contacts.goals_m[1] - fit.contacts.goals_m[0]
        for lane in (0, 1):
            pair = fit.contacts.active & (fit.contacts.owners == lane)
            self.assertGreater(np.sum((ends - pads)[pair] * stroke[pair]), 0.)
        closure = plan.rows_rad[plan.closing:plan.lifting + 1]
        wrist, rot = forward_kinematics(controller.chain, closure[:, :7], controller.base)
        midpoint = len(wrist) // 2
        self.assertGreater(wrist[0, 2] - wrist[midpoint, 2], .001)
        self.assertLess(wrist[midpoint, 2] - wrist[-1, 2], .0006)
        for row, pos, orientation in zip(closure, wrist, rot, strict=True):
            tips = controller.hand.pads(row[7:], orientation, ends=True)[0]
            self.assertGreater(pos[2] + tips[:, 2].min(), 0.)

    def test_separated_pinches_seek_opposed_patches_away_from_a_narrow_stem(self) -> None:
        from skills.opc_t5_wuji import _pair_goals

        x_m = np.linspace(-.04, .04, 81)
        y_m = np.where(abs(x_m) < .012, .003, .018)
        points_m = np.vstack([np.column_stack((x_m, sign * y_m, np.full_like(x_m, z)))
                              for sign in (1., -1.) for z in np.linspace(0., .026, 17)])
        for scale in (.8, 1.2):
            radii_m = np.full(2, .007 * scale)
            goals = _pair_goals(points_m * scale, radii_m, False, True, True)
            np.testing.assert_array_equal(goals, _pair_goals(points_m[::-1] * scale, radii_m, False, True, True))
            self.assertGreater(abs(goals[1, 0, 0]), .012 * scale)
            self.assertAlmostEqual(goals[1, 0, 0], goals[1, 1, 0])
            self.assertGreater(np.ptp(goals[1, :, 1]), .02 * scale)
            self.assertGreater(np.ptp(goals[0, :, 1]), np.ptp(goals[1, :, 1]))

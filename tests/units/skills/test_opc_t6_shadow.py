from dataclasses import replace
import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics
from skills import CloudAttempt
from skills.opc_t6_shadow import Candidate, _fit, _timeline


def _box(size_m: tuple[float, float, float], center_m: tuple[float, float, float]) -> np.ndarray:
    points = []
    for face in range(3):
        for side in (-.5, .5):
            panel = np.zeros((225, 3))
            panel[:, face] = side
            grid = np.meshgrid(*(np.linspace(-.5, .5, 15),) * 2)
            panel[:, [(face + 1) % 3, (face + 2) % 3]] = np.array(grid).reshape(2, 225).T
            points.append(panel)
    return np.array(np.vstack(points) * size_m + center_m, dtype=np.float32)


def _body(side: str) -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain(side)
    zero = (0., 0., 0.)
    joints = []
    parent = "base"
    tips = []
    rotations = chain.origin_rpys or (zero,) * chain.arm_dof
    for n, xyz, rpy, axis in zip(chain.arm_joint_names, chain.origins, rotations, chain.axes, strict=True):
        joints.append(KinematicJointSpec(n, parent, n + "_link", "revolute", xyz, rpy, axis, (-3.1, 3.1)))
        parent = n + "_link"
    joints.append(KinematicJointSpec("tool", parent, "palm", "fixed", (0., 0., .08), zero))
    for k, digit in enumerate(("FF", "MF", "RF", "LF", "TH")):
        parent = "palm"
        count = 4 if k < 3 else 5
        for j in range(count, 0, -1):
            name = digit + "J" + str(j)
            origin = (0., .03 - k * .02, .05 if k < 4 else .0) if j == count else (0., 0., .022)
            limit = (-.3, .3) if j > 3 else (0., 1.57)
            axis = (1., 0., 0.) if j > 3 else (0., 1., 0.)
            joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", origin, zero, axis, limit))
            parent = name + "_link"
        tip = digit + "_tip"
        tips.append(tip)
        joints.append(KinematicJointSpec(digit + "_end", parent, tip, "fixed", (0., 0., .02), zero))
    active = [j for j in joints if j.joint_type != "fixed"]
    base = Pose7D((0., .35 if side == "left" else -.35, 0.), (1., 0., 0., 0.))
    return EmbodimentPublicSpec(side, side, base, tuple(j.name for j in active),
                                 tuple(j.limits_rad for j in active), "palm", tuple(tips), 7, 22, tuple(joints))


class TestT6Shadow(unittest.TestCase):
    def test_bilateral_support_extends_a_short_lift_and_braces_before_a_large_drop(self) -> None:
        bodies = (_body("right"), _body("left"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        box = _box((.14, .28, .10), (.41, 0., .05))
        for supported in (True, False):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            for tick in range(420):
                lift_m = .105 * candidate.lift[tick - 1] if tick else 0.
                drop_m = .012 if tick >= 390 else 0.
                xyz = box + [0., 0., lift_m - drop_m if supported else 0.]
                row = attempt.step(tick, xyz, table, q)
                self.assertTrue(np.all(abs(row - q) <= candidate.step_rad + 1e-8))
                q = row
                if tick == 389:
                    self.assertEqual(candidate.brace_m, 0.)
            if supported:
                self.assertGreater(candidate.extension_m, .010)
                self.assertLessEqual(candidate.extension_m, .024)
                self.assertGreater(candidate.brace_m, .005)
            else:
                self.assertEqual(candidate.extension_m, 0.)
                self.assertEqual(candidate.brace_m, 0.)

    def test_low_uneven_handles_raise_only_the_pad_row_facing_the_upper_bar(self) -> None:
        base = _box((.11, .21, .034), (.42, 0., .017))
        low = _box((.09, .018, .024), (.42, -.16, .013))
        high = _box((.09, .018, .022), (.42, .16, .046))
        for sign in (1., -1.):
            cloud = np.vstack((base, low, high)) * [1., sign, 1.]
            grasp = _fit(cloud[::-1], np.array([0., 1., 0.]), 0.)
            self.assertTrue(grasp.thin)
            upper = int(np.argmax(sign * grasp.contacts_m[:, 1]))
            self.assertAlmostEqual(grasp.contacts_m[upper, 2], .034)
            self.assertEqual(grasp.contacts_m[1 - upper, 2], 0.)

    def test_rotated_rails_and_walls_fit_from_unordered_surfaces(self) -> None:
        center = (.36, 0., .05)
        box = _box((.14, .24, .10), center)
        rails = [_box((.11, .024, .018), (.36, sign * .16, .09)) for sign in (-1., 1.)]
        rotation = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
        for has_rails, points in ((False, box), (True, np.vstack([box, *rails]))):
            xyz = points @ rotation.T
            fit = _fit(xyz, np.array([0., 1., 0.]), 0.)
            self.assertEqual(fit.rails, has_rails)
            self.assertGreater(fit.normal @ rotation[:, 1], .999)
            self.assertTrue((fit.contacts_m[:, 2] < .08).all())
            flipped = _fit(xyz[::-1], np.array([0., -1., 0.]), 0.)
            np.testing.assert_allclose(fit.contacts_m, flipped.contacts_m[::-1], atol=.001)

    def test_synthetic_two_arm_reference_reaches_and_holds_with_bounded_joint_steps(self) -> None:
        bodies = (_body("left"), _body("right"))
        candidate = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, candidate)
        xyz = _box((.14, .28, .1), (.41, 0., .05))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        rows = []
        for tick in range(481):
            lift_m = .162 * candidate.lift[tick - 1] if tick else 0.
            cloud = np.roll(xyz, 17 * tick, axis=0) + [0., 0., lift_m]
            row = attempt.step(tick, cloud, table, q)
            self.assertTrue(np.all(np.abs(row - q) <= candidate.step_rad + 1e-8))
            rows.append(row)
            q = row
        for arm in candidate.arms:
            idx = arm.indices[:arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, np.array(rows)[:, idx], arm.base)
            self.assertGreater(palms[360:, 2].min() - palms[:, 2].min(), .14)
            self.assertLess(np.ptp(palms[360:, 2]), .003)
            self.assertGreater(q[arm.indices[arm.arm_dof:]].max(), .2)

    def test_raised_handles_correct_tilt_then_tighten_when_carrier_slips(self) -> None:
        bodies = (_body("right"), _body("left"))
        candidate = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, candidate)
        xyz = np.vstack([_box((.14, .24, .10), (.41, 0., .05)),
                         *[_box((.11, .024, .018), (.41, sign * .16, .09)) for sign in (-1., 1.)]])
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        rows = []
        for tick in range(481):
            height_m = .162 * candidate.lift[tick - 1] if tick else 0.
            angle_rad = .065 if tick >= 380 else 0.
            c, s = np.cos(angle_rad), np.sin(angle_rad)
            cloud = xyz @ np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])
            cloud[:, 2] += height_m - (.040 if tick >= 430 else 0.)
            q = attempt.step(tick, cloud[::-1], table, q)
            rows.append(q)
            if tick == 421:
                self.assertEqual(candidate.brace_m, 0.)
        self.assertGreater(candidate.brace_m, .005)
        for sign, arm in zip((-1., 1.), candidate.arms, strict=True):
            idx = arm.indices[:arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, np.array(rows)[[370, 421, 480]][:, idx], arm.base)
            self.assertLess(sign * (palms[1, 2] - palms[0, 2]), -.002)
            self.assertLess(sign * (palms[2, 1] - palms[1, 1]), -.004)

    def test_closure_seats_both_rows_under_tall_and_low_carrier_handles(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        for rail_z_m in (.154, .074):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            xyz = np.vstack([_box((.199, .206, .209), (.41, 0., .1045)),
                             *[_box((.094, .018, .021), (.41, sign * .1435, rail_z_m))
                               for sign in (-1., 1.)]])
            attempt.step(0, xyz, table, q)
            self.assertTrue(candidate.grasp.rails)
            for arm, path in zip(candidate.arms, candidate.paths, strict=True):
                closed = path.stages[2][-1]
                links = arm.tree.link_transforms(closed[list(arm.active_order)], arm.base)
                tips = np.array([links[t][:3, 3] for t in arm.fingertip_links[:4]])
                gap_m = rail_z_m - .0105 - tips[:, 2]
                depth_m = .1525 - np.abs(tips[:, 1])
                seated = (gap_m >= .010) & (gap_m < .035) & (depth_m > .008) & (depth_m < .029)
                self.assertGreaterEqual(np.count_nonzero(seated), 3)
                self.assertGreater(abs(links[arm.palm_link][1, 3]), .1525 + .014)

    def test_thin_edge_grasp_tracks_lateral_drift_with_both_palms(self) -> None:
        bodies = (_body("left"), _body("right"))
        candidate = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, candidate)
        table = _box((1., 1., .02), (.4, 0., -.01))
        xyz = _box((.08, .26, .034), (.41, 0., .017))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        rows = []
        for tick in range(481):
            rise_m = .162 * candidate.lift[tick - 1] if tick else 0.
            drift_m = min(.032, max(0., (tick - 370) * .0005))
            cloud = np.roll(xyz, tick, axis=0) + [drift_m, 0., rise_m]
            command = attempt.step(tick, cloud, table, q)
            self.assertTrue(np.all(np.abs(command - q) <= candidate.step_rad + 1e-8))
            rows.append(command)
            q = command
        self.assertTrue(candidate.grasp.thin)
        for arm in candidate.arms:
            idx = arm.indices[:arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, np.array(rows)[[360, 480]][:, idx], arm.base)
            delta = palms[1] - palms[0]
            self.assertGreater(delta[0], .013)
            self.assertLess(delta[0], .027)
            self.assertLess(np.linalg.norm(delta[1:]), .004)

    def test_small_drop_relative_to_palms_tightens_both_grasps_before_absolute_lift_is_lost(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        box = _box((.23, .25, .11), (.41, 0., .055))
        handles = [_box((.095, .02, .016), (.41, sign * .16, .09)) for sign in (-1., 1.)]
        for xyz in (box, np.vstack([box, *handles])):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            rows = []
            for tick in range(481):
                rise_m = .162 * candidate.lift[tick - 1] if tick else 0.
                drop_m = np.clip((tick - 380) * .0003, 0., .012)
                cloud = np.roll(xyz, 11 * tick, axis=0) + [0., 0., rise_m - drop_m]
                row = attempt.step(tick, cloud, table, q)
                self.assertTrue(np.all(np.abs(row - q) <= candidate.step_rad + 1e-8))
                rows.append(row)
                q = row
            for sign, arm in zip((1., -1.), candidate.arms, strict=True):
                idx = arm.indices[:arm.arm_dof]
                palms, _ = forward_kinematics(arm.chain, np.array(rows)[[355, 378, 425, 480]][:, idx], arm.base)
                self.assertLess(np.linalg.norm(palms[1] - palms[0]), .0005)
                self.assertGreater(sign * (palms[1, 1] - palms[2, 1]), .004)
                self.assertLess(np.linalg.norm(palms[3] - palms[2]), .001)
                distal = arm.indices[arm.distal_local_indices()]
                self.assertGreater(np.median(rows[425][distal] - rows[378][distal]), .05)

    def test_low_bars_require_a_recess_behind_both_ends(self) -> None:
        base = _box((.12, .21, .036), (.42, .01, .018))
        baseline = np.array([0., 1., 0.])
        bars = [_box((.09, .015, .017), (.42, .01 + sign * .148, height))
                for sign, height in ((1., .021), (-1., .032))]
        free = np.vstack([base, *bars])
        supported = np.vstack([free, _box((.07, .026, .023), (.42, .132, .0115))])
        self.assertTrue(_fit(free[::-1], baseline, 0.).rails)
        self.assertFalse(_fit(supported, baseline, 0.).rails)
        self.assertFalse(_fit(np.vstack([base, bars[0]]), baseline, 0.).rails)

    def test_tilted_high_end_keeps_wall_closure_instead_of_thin_edge_retreat(self) -> None:
        base = _box((.11, .22, .14), (.4, 0., .07))
        ends = [_box((.09, .019, .023), (.4, .14, .012)),
                _box((.09, .019, .023), (.4, -.14, .127))]
        grasp = _fit(np.vstack([base, *ends]), np.array([0., 1., 0.]), 0.)
        self.assertFalse(grasp.thin)
        self.assertGreater(grasp.contacts_m[1, 2] - grasp.contacts_m[0, 2], .08)

    def test_steep_carrier_seats_the_lower_hand_and_extends_both_lifts(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        for sign in (-1., 1.):
            cloud = np.vstack([_box((.11, .22, .14), (.4, 0., .07)),
                               _box((.09, .019, .023), (.4, sign * .14, .012)),
                               _box((.09, .019, .023), (.4, -sign * .14, .157))])
            candidate = Candidate(bodies)
            CloudAttempt("T6", bodies, candidate).step(0, cloud, table, q)
            self.assertTrue(candidate.grasp.steep)
            for arm, path in zip(candidate.arms, candidate.paths, strict=True):
                idx = arm.indices[:arm.arm_dof]
                rows = candidate.rows[[candidate.close_tick, 360]][:, idx]
                palms, _ = forward_kinematics(arm.chain, rows, arm.base)
                self.assertAlmostEqual(palms[1, 2] - palms[0, 2], .177, delta=.001)
                if sign * arm.base.xyz_m[1] > 0.:
                    closure = path.stages[2][:, :arm.arm_dof]
                    wrist, _ = forward_kinematics(arm.chain, closure, arm.base)
                    self.assertAlmostEqual(sign * (wrist[0, 1] - wrist[-1, 1]), .045, delta=.001)

    def test_receding_lower_handle_advances_only_the_unloaded_lower_wrist(self) -> None:
        bodies = (_body("right"), _body("left"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        cloud = np.vstack([_box((.11, .22, .14), (.4, 0., .07)),
                           _box((.09, .019, .023), (.4, -.14, .012)),
                           _box((.09, .019, .023), (.4, .14, .157))])
        offsets = []
        for drift_m in (0., .024):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            q = attempt.step(0, cloud, table, q)
            for tick in range(1, candidate.close_tick + 32):
                moved = cloud + [0., drift_m, 0.] if tick >= candidate.close_tick else cloud
                command = attempt.step(tick, moved, table, q)
                self.assertTrue(np.all(abs(command - q) <= candidate.step_rad + 1e-10))
                q = command
            offsets.append(candidate.adjust_m[:, 0].copy())
        self.assertGreater(offsets[1][0] - offsets[0][0], .009)
        self.assertAlmostEqual(offsets[1][1], offsets[0][1], delta=.0001)

    def test_asymmetric_feet_leave_both_finger_rows_above_the_base(self) -> None:
        cloud = np.vstack([_box((.12, .22, .023), (.4, .015, .032)),
                           _box((.12, .27, .012), (.4, 0., .006))])
        grasp = _fit(cloud, np.array([0., -1., 0.]), 0.)
        self.assertTrue(grasp.recessed)
        np.testing.assert_allclose(grasp.contacts_m[:, 1], [-.095, .125], atol=.001)
        self.assertTrue(np.all(grasp.contacts_m[:, 2] > .025))
        bodies = (_body("right"), _body("left"))
        candidate = Candidate(bodies)
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        CloudAttempt("T6", bodies, candidate).step(0, cloud, table, q)
        self.assertTrue(candidate.grasp.recessed)
        for arm, path in zip(candidate.arms, candidate.paths, strict=True):
            rows = path.stages[2][:, :arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, rows, arm.base)
            advance_m = (palms[0] - palms[-1]) @ path.normal
            self.assertGreater(advance_m, .028)
            self.assertLess(advance_m, .041)

    def test_narrow_wall_braces_both_ends_before_ten_mm_of_lift(self) -> None:
        bodies = (_body("right"), _body("left"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        for width_m in (.065, .14):
            cloud = _box((width_m, .28, .028), (.41, 0., .014))
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            q = attempt.step(0, cloud, table, q)
            for tick in range(1, candidate.close_tick + 16):
                rise_m = .006 if tick >= candidate.close_tick else 0.
                q = attempt.step(tick, cloud + [0., 0., rise_m], table, q)
            if width_m < .07:
                self.assertGreater(candidate.brace_m, .005)
                self.assertTrue(np.all(candidate.adjust_m[:, 0] > .003))
            else:
                self.assertEqual(candidate.brace_m, 0.)

    def test_fingers_fit_recessed_wall_without_deepening_contact_on_the_shoulders(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        flat = _box((.16, .28, .100), (.41, 0., .05))
        center = _box((.16, .23, .100), (.41, 0., .05))
        shoulders = [_box((.05, .025, .10), (.41 + x * .055, y * .1275, .05))
                     for x in (-1., 1.) for y in (-1., 1.)]
        recessed = np.vstack([center, *shoulders])
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        paths = []
        for xyz in (flat, recessed, recessed[::-1]):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            attempt.step(0, xyz, table, q)
            paths.append(candidate.paths)
        for i, arm in enumerate(candidate.arms):
            for stage in (2, 3):
                def depth_m(path) -> np.ndarray:
                    row = path.stages[stage][-1]
                    frames = arm.tree.link_transforms(row[list(arm.active_order)], arm.base)
                    return np.array([.14 - abs(frames[t][1, 3]) for t in arm.fingertip_links[:4]])

                original, adapted, shuffled = (depth_m(pair[i]) for pair in paths)
                np.testing.assert_allclose(adapted, shuffled, atol=1e-8)
                np.testing.assert_allclose(adapted[[0, 3]], original[[0, 3]], atol=.001)
                self.assertGreater(np.min(adapted[1:3] - original[1:3]), .004)

    def test_closing_palms_follow_transverse_motion_in_both_directions_without_opening(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        xyz = _box((.16, .24, .115), (.41, 0., .0575))
        for drift in (-.016, .016):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            for tick in range(350):
                ratio = np.clip((tick - 130) / 36., 0., 1.)
                cloud = np.roll(xyz, tick, axis=0) + [ratio * drift, 0., 0.]
                command = attempt.step(tick, cloud, table, q)
                self.assertTrue(np.all(np.abs(command - q) <= candidate.step_rad + 1e-8))
                q = command
                if tick + 1 == candidate.close_tick:
                    break
            for arm in candidate.arms:
                idx = arm.indices[:arm.arm_dof]
                pair = np.array([candidate.rows[tick, idx], q[idx]])
                pos, _ = forward_kinematics(arm.chain, pair, arm.base)
                delta = pos[1] - pos[0]
                self.assertGreater(np.sign(drift) * delta[0], .005)
                self.assertLess(np.linalg.norm(delta[1:]), .001)

    def test_low_handle_slots_accept_two_fingers_and_outward_tension(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        base = _box((.130, .208, .022), (.40, 0., .011))
        rails = [_box((.092, .016, .016), (.40, sign * .15, .019)) for sign in (1., -1.)]
        struts = [_box((.014, .046, .016), (.40 + x * .039, y * .123, .019))
                  for x in (1., -1.) for y in (1., -1.)]
        xyz = np.vstack([base, *rails, *struts])
        candidate = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, candidate)
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        attempt.step(0, xyz, table, q)
        for sign, arm, path in zip((1., -1.), candidate.arms, candidate.paths, strict=True):
            pre, grip = path.stages[1][-1], path.stages[2][-1]
            links = arm.tree.link_transforms(pre[list(arm.active_order)], arm.base)
            tips = np.array([links[name][:3, 3] for name in arm.fingertip_links[:4]])
            inside = sign * tips[1:3, 1]
            self.assertTrue(np.all((inside > .112) & (inside < .134)))
            self.assertGreater(tips[1:3, 2].min(), .002)
            self.assertLess(tips[1:3, 2].max(), .012)
            self.assertGreater(tips[[0, 3], 2].min(), .027)
            final = arm.tree.link_transforms(grip[list(arm.active_order)], arm.base)
            self.assertGreater(sign * (final["palm"][1, 3] - links["palm"][1, 3]), .021)
        blocked = np.vstack([xyz, _box((.04, .04, .015), (.4, .12, .008))])
        self.assertFalse(_fit(blocked, np.array([0., 1., 0.]), 0.).slots_m)

    def test_slot_entry_clears_distal_spheres_and_retains_overlap_on_both_rails(self) -> None:
        table = _box((1., 1., .02), (.4, 0., -.01))
        base = _box((.13, .208, .022), (.40, 0., .011))
        rails = [_box((.092, .016, .016), (.4, sign * .15, .019)) for sign in (1., -1.)]
        xyz = np.vstack([base, *rails])
        spheres = tuple((name, (0., 0., 0.), .0092) for name in ("MF_tip", "RF_tip"))
        bodies = tuple(replace(_body(side), link_collision_spheres=spheres) for side in ("left", "right"))
        candidate = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, candidate)
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        attempt.step(0, xyz, table, q)
        self.assertEqual(len(candidate.grasp.slots_m), 2)
        for arm in candidate.arms:
            positions, rotations = forward_kinematics(arm.chain, candidate.rows[:, arm.indices[:7]], arm.base)
            for link, _, radius in spheres:
                tip = arm.open_tips_palm_m[arm.fingertip_links.index(link)]
                height_m = positions[:, 2] + rotations[:, 2, :] @ tip
                self.assertGreaterEqual(height_m.min() - radius, .001)
                self.assertLess(height_m[candidate.close_tick - 1], .027 - .005)

    def test_slot_rejection_on_either_hand_replans_both_wrist_directions(self) -> None:
        table = _box((1., 1., .02), (.4, 0., -.01))
        base = _box((.13, .208, .022), (.40, 0., .011))
        rails = [_box((.092, .016, .016), (.4, sign * .15, .019)) for sign in (1., -1.)]
        xyz = np.vstack([base, *rails])
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        self.assertEqual(len(_fit(xyz, np.array([0., 1., 0.]), 0.).slots_m), 2)
        for side, condition in (("left", "empty"), ("right", "empty"), ("right", "blocked")):
            bodies = [_body("left"), _body("right")]
            idx = int(side == "right")
            body = bodies[idx]
            if condition == "empty":
                edges = tuple(replace(j, origin_xyz_m=(0., j.origin_xyz_m[1] * 3., j.origin_xyz_m[2]))
                              if j.parent == "palm" else j for j in body.kinematic_joints)
                bodies[idx] = replace(body, kinematic_joints=edges)
            else:
                spheres = (("MF_tip", (0., 0., 0.), .026),)
                bodies[idx] = replace(body, link_collision_spheres=spheres)
            candidate = Candidate(tuple(bodies))
            attempt = CloudAttempt("T6", tuple(bodies), candidate)
            attempt.step(0, xyz, table, q)
            self.assertFalse(candidate.grasp.slots_m)
            self.assertTrue(np.isfinite(candidate.rows).all())
            for sign, path in zip((1., -1.), candidate.paths, strict=True):
                self.assertGreater(sign * path.normal[1], .99)

    def test_supported_lift_keeps_fingertips_on_the_vertical_path_as_distal_links_turn(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        for height_m in (.043, .108):
            xyz = _box((.12, .29, height_m), (.41, 0., .5 * height_m))
            candidate = Candidate(bodies)
            CloudAttempt("T6", bodies, candidate).step(0, xyz, table, q)
            for arm, path in zip(candidate.arms, candidate.paths, strict=True):
                lift = path.stages[-1]
                tips = []
                for knot in lift:
                    frames = arm.tree.link_transforms(knot[list(arm.active_order)], arm.base)
                    tips.append(np.array([frames[l][:3, 3] for l in arm.fingertip_links[:4]]))
                offsets = np.median(np.array(tips) - tips[0], axis=1)
                self.assertLess(np.max(np.abs(offsets[:, 2] - np.linspace(0., offsets[-1, 2], len(lift)))), .001)
                self.assertGreater(offsets[-1, 2], .16)
                self.assertLess(np.max(np.linalg.norm(offsets[:, :2], axis=1)), .013)
                distal = arm.distal_local_indices()
                middle = lift[len(lift) // 2]
                self.assertGreater(np.median(middle[distal] - lift[0, distal]), .25)
                self.assertLess(np.median(abs(lift[-1, distal] - middle[distal])), .01)

    def test_fast_curl_requires_early_sustained_rise_on_both_ends_and_wrist_tracking(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        xyz = _box((.12, .29, .108), (.41, 0., .054))
        for mode in ("supported", "one_end", "blocked_wrist", "intermittent", "late"):
            with self.subTest(mode=mode):
                candidate = Candidate(bodies)
                attempt = CloudAttempt("T6", bodies, candidate)
                q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
                for tick in range(350):
                    measured = q.copy()
                    cloud = xyz.copy()
                    rise_m = .162 * candidate.lift[tick - 1] if tick else 0.
                    if mode == "late" and rise_m < .04 or mode == "intermittent" and tick % 3 == 0:
                        rise_m = 0.
                    if mode == "one_end":
                        cloud[:, 2] += rise_m * np.clip(.5 + xyz[:, 1] / .25, 0., 1.)
                    else:
                        cloud[:, 2] += rise_m
                    if mode == "blocked_wrist" and rise_m > 0.:
                        arm = candidate.arms[1]
                        measured[arm.indices[:arm.arm_dof]] -= .012 * candidate.paths[1].grip_rad_m[0]
                    row = attempt.step(tick, np.roll(cloud, tick, axis=0), table, measured)
                    self.assertTrue(np.all(np.abs(row - q) <= candidate.step_rad + 1e-8))
                    q = row
                    if candidate.lift[tick] >= .5:
                        break
                self.assertGreaterEqual(candidate.lift[tick], .5)
                for arm, path in zip(candidate.arms, candidate.paths, strict=True):
                    distal = arm.distal_local_indices()
                    flexion = q[arm.indices[distal]] - path.stages[2][-1, distal]
                    if mode == "supported":
                        self.assertGreater(np.median(flexion), .25)
                    else:
                        self.assertLess(np.median(flexion), .20)

    def test_unreachable_curl_on_one_side_preserves_the_symmetric_pinch(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        xyz = _box((.12, .29, .108), (.41, 0., .054))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        candidate = Candidate(bodies)
        CloudAttempt("T6", bodies, candidate).step(0, xyz, table, q)
        left, right = candidate.paths
        self.assertIsNotNone(left.pinch_lift)
        self.assertIsNotNone(right.pinch_lift)
        self.assertGreater(np.abs(candidate.curl_delta).max(), .1)
        right = replace(right, stages=(*right.stages[:-1], right.pinch_lift), pinch_lift=None)
        rows, lift, curl = _timeline((left, right), candidate.step_rad, False)
        np.testing.assert_array_equal(rows, candidate.rows)
        np.testing.assert_array_equal(lift, candidate.lift)
        np.testing.assert_array_equal(curl, 0.)

    def test_retry_closes_from_outside_low_rails_without_changing_first_slot_plan(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        base = _box((.13, .208, .022), (.4, 0., .011))
        rails = [_box((.092, .016, .016), (.4, sign * .15, .019)) for sign in (1., -1.)]
        xyz = np.vstack([base, *rails])
        first, retry, fresh = (Candidate(bodies) for _ in range(3))
        CloudAttempt("T6", bodies, first).step(0, xyz, table, q)
        retry.begin_retry(1)
        attempt = CloudAttempt("T6", bodies, retry)
        measured = q.copy()
        for tick in range(481):
            command = attempt.step(tick, np.roll(xyz, tick, axis=0), table, measured)
            self.assertTrue(np.all(np.abs(command - measured) <= retry.step_rad + 1e-8))
            measured = command
        CloudAttempt("T6", bodies, fresh).step(0, xyz[::-1], table, q)
        np.testing.assert_array_equal(first.rows, fresh.rows)
        self.assertEqual(len(first.grasp.slots_m), 2)
        self.assertFalse(retry.grasp.slots_m)
        for sign, arm, original, alternate in zip((1., -1.), first.arms, first.paths, retry.paths, strict=True):
            def wrist_m(path) -> np.ndarray:
                rows = np.array([path.stages[s][-1, :arm.arm_dof] for s in (1, 2)])
                positions, _ = forward_kinematics(arm.chain, rows, arm.base)
                return sign * positions[:, 1]

            entry, grip = wrist_m(original)
            self.assertLess(entry, .135)
            self.assertGreater(grip - entry, .021)
            entry, grip = wrist_m(alternate)
            self.assertGreater(entry, .18)
            self.assertGreater(entry - grip, .030)
            self.assertGreater(sign * alternate.normal[1], .99)
            self.assertLess(sign * original.normal[1], -.99)

    def test_retry_fits_lower_wall_band_and_reduces_clearance_only_under_raised_rails(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        wall = _box((.14, .24, .17), (.41, 0., .085))
        rails = [_box((.11, .024, .018), (.41, sign * .16, .115)) for sign in (-1., 1.)]
        for raised, xyz in ((False, wall), (True, np.vstack([wall, *rails]))):
            first, retry, shuffled = (Candidate(bodies) for _ in range(3))
            retry.begin_retry(1)
            shuffled.begin_retry(1)
            for candidate, points in ((first, xyz), (retry, xyz), (shuffled, xyz[::-1])):
                CloudAttempt("T6", bodies, candidate).step(0, points, table, q)
            np.testing.assert_allclose(retry.rows, shuffled.rows, atol=1e-8)
            for arm, original, alternate in zip(first.arms, first.paths, retry.paths, strict=True):
                def tips_m(path) -> np.ndarray:
                    row = path.stages[2][-1]
                    links = arm.tree.link_transforms(row[list(arm.active_order)], arm.base)
                    return np.array([links[k][:3, 3] for k in arm.fingertip_links[:4]])

                old, new = tips_m(original), tips_m(alternate)
                if raised:
                    self.assertTrue(np.all(new[:, 2] > old[:, 2] + .003))
                    self.assertTrue(np.all(new[:, 2] < .106))
                    self.assertTrue(np.all(np.abs(new[:, 1]) < .164))
                else:
                    self.assertTrue(np.all(new[:, 2] < old[:, 2] - .020))
                    self.assertTrue(np.all(new[:, 2] > 0.))

    def test_first_hook_flattens_only_below_the_lower_of_two_shifted_bars(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        for side in (-1., 1.):
            center = (.42, .018, .011)
            base = _box((.13, .208, .022), center)
            rails = [_box((.092, .016, .016), (center[0], center[1] + sign * .15,
                                             .031 if side == sign else .090)) for sign in (1., -1.)]
            xyz = np.vstack([base, *rails])
            candidate = Candidate(bodies)
            CloudAttempt("T6", bodies, candidate).step(0, xyz[::-1], table, q)
            self.assertTrue(candidate.grasp.rails)
            self.assertFalse(candidate.grasp.slots_m)
            for sign, arm, path in zip((1., -1.), candidate.arms, candidate.paths, strict=True):
                row = path.stages[2][-1]
                links = arm.tree.link_transforms(row[list(arm.active_order)], arm.base)
                tips = np.array([links[k][:3, 3] for k in arm.fingertip_links[:4]])
                depth_m = .158 - sign * (tips[:, 1] - center[1])
                self.assertTrue(np.all((depth_m > .008) & (depth_m < .030)))
                self.assertGreater(tips[:, 2].min(), .002)
                if side == sign:
                    self.assertLess(np.median(tips[:, 2]), .039)
                    self.assertLess(tips[:, 2].min(), .020)
                else:
                    self.assertGreater(np.median(tips[:, 2]), .050)
                    self.assertLess(tips[:, 2].max(), .082)

    def test_low_edge_corrects_early_unilateral_slip_but_relaxes_a_blocked_wrist(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        xyz = _box((.12, .29, .04), (.41, 0., .02))
        for blocked in (False, True):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            rows = []
            tested = False
            for tick in range(481):
                height_m = .155 * candidate.lift[tick - 1] if tick else 0.
                cloud = xyz.copy()
                cloud[:, 2] += height_m
                measured = q.copy()
                if .007 < height_m < .045:
                    cloud[:, 2] -= (height_m - .007) * np.clip(.5 + xyz[:, 1] / .20, 0., 1.)
                    if blocked:
                        arm = candidate.arms[0]
                        measured[arm.indices[:arm.arm_dof]] -= .033 * candidate.paths[0].grip_rad_m[0]
                command = attempt.step(tick, np.roll(cloud, 13 * tick, axis=0), table, measured)
                self.assertTrue(np.all(np.abs(command - q) <= candidate.step_rad + 1e-8))
                rows.append(command)
                q = command
                if .020 < height_m < .024:
                    tested = True
                    left, right = candidate.arms
                    fingers = left.indices[left.distal_local_indices()]
                    other = right.indices[right.distal_local_indices()]
                    curl = np.median(command[fingers] - command[other])
                    if blocked:
                        self.assertLess(abs(curl), .001)
                    else:
                        self.assertGreater(curl, .02)
            self.assertTrue(tested)
            self.assertLess(np.abs(np.array(rows[420:]) - q).max(), .001)

    def test_slipping_rail_slows_both_wrists_and_grounded_miss_releases_compression(self) -> None:
        bodies = (_body("left"), _body("right"))
        table = _box((1., 1., .02), (.4, 0., -.01))
        base = _box((.13, .208, .022), (.41, .01, .011))
        bars = [_box((.092, .016, .016), (.41, .01 + sign * .15, .031)) for sign in (1., -1.)]
        xyz = np.vstack([base, *bars])
        histories = {}
        for mode in ("carried", "tilted", "permuted", "grounded"):
            candidate = Candidate(bodies)
            attempt = CloudAttempt("T6", bodies, candidate)
            q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
            rows = []
            for tick in range(481):
                height_m = .162 * candidate.lift[tick - 1] if tick else 0.
                cloud = xyz.copy()
                if mode != "grounded":
                    cloud[:, 2] += height_m
                if mode in ("tilted", "permuted") and height_m < .080:
                    cloud[:, 2] -= height_m * np.clip(.5 + cloud[:, 1] / .20, 0., 1.)
                if mode == "permuted":
                    cloud = np.roll(cloud[::-1], 13 * tick, axis=0)
                command = attempt.step(tick, cloud, table, q)
                self.assertTrue(np.all(np.abs(command - q) <= candidate.step_rad + 1e-8))
                rows.append(command)
                q = command
            histories[mode] = np.array(rows)
        np.testing.assert_array_equal(histories["tilted"], histories["permuted"])
        mid = int(np.argmax(candidate.lift > .40))
        for sign, arm in zip((1., -1.), candidate.arms, strict=True):
            idx = arm.indices[:arm.arm_dof]
            palms = {mode: forward_kinematics(arm.chain, rows[:, idx], arm.base)[0]
                     for mode, rows in histories.items()}
            self.assertGreater(palms["carried"][mid, 2] - palms["tilted"][mid, 2], .008)
            self.assertGreater(palms["tilted"][360, 2] - palms["tilted"][candidate.close_tick, 2], .14)
            self.assertLess(np.ptp(palms["grounded"][420:, 2]), .001)
            self.assertGreater(sign * (palms["grounded"][-1, 1] - palms["grounded"][mid, 1]), .004)

    def test_thin_retry_extends_after_closure_and_reserves_joint_margin(self) -> None:
        from skills import CloudFrame

        candidate = Candidate((_body("right"), _body("left")))
        candidate.begin_retry(1)
        cloud = _box((.13, .28, .026), (.41, 0., .013))
        table = _box((1., 1., .02), (.4, 0., -.01))
        q = np.tile(np.r_[[0., .35, 0., 1.25, 0., .9, 0.], np.zeros(22)], 2)
        low, high = np.array([limit for body in candidate.bodies for limit in body.joint_limits_rad]).T
        for tick in range(481):
            height_m = .125 * candidate.lift[tick - 1] if tick else 0.
            measured = q.copy()
            if tick == 164:
                measured[12] = low[12] - .009
            row = candidate(CloudFrame(tick, (cloud + [0., 0., height_m],), table, measured))
            self.assertTrue(np.all((row >= low + 1e-4) & (row <= high - 1e-4)))
            self.assertTrue(np.all(abs(row - q) <= candidate.step_rad + 1e-10))
            q = row
        self.assertGreater(candidate.brace_m, .005)
        for arm in candidate.arms:
            idx = arm.indices[:arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, candidate.rows[[candidate.close_tick, 360]][:, idx], arm.base)
            self.assertAlmostEqual(palms[1, 2] - palms[0, 2], .180, delta=.001)

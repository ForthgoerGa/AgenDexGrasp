import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import default_xarm7_xhand_chain, euler_xyz_to_matrix, forward_kinematics
from skills import CloudAttempt, make_cloud_attempt
from skills.opc_t6_xhand import Candidate, _carrier, _long_ends


def _box(half_m: tuple[float, float, float], center_m: tuple[float, float, float]) -> np.ndarray:
    rng = np.random.default_rng(17)
    points = rng.uniform(-1., 1., (1024, 3))
    points[np.arange(len(points)), rng.integers(0, 3, len(points))] = rng.choice([-1., 1.], len(points))
    return np.asarray(points * half_m + center_m, dtype=np.float32)


def _body(side: str) -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain(side)
    return EmbodimentPublicSpec(
        "xhand", side, chain.base_pose, chain.joint_names, ((-3.14, 3.14),) * 7 + ((0., 1.6),) * 12,
        "palm", ("tip",), 7, 12,
    )


class TestT6XHand(unittest.TestCase):
    def setUp(self) -> None:
        self.bodies = (_body("left"), _body("right"))
        self.wall = _box((.075, .15, .05), (.22, 0., .05))
        self.floor = _box((.4, .5, 0.), (.22, 0., 0.))

    def test_opposed_raised_bars_are_found_on_unevenly_sampled_rotated_carrier(self) -> None:
        angle = np.deg2rad(26.)
        rotation = euler_xyz_to_matrix(0., 0., angle)
        ends = [_box((.04, .01, .01), (.22, sign * .19, .08)) for sign in (-1., 1.)]
        cloud = np.vstack([self.wall, *ends, self.wall[self.wall[:, 0] < .21]]) @ rotation.T
        cloud = np.vstack((cloud, [[2., 2., 2.]]))
        a = _carrier(cloud, self.floor, np.array([0., 1., 0.]))
        b = _carrier(cloud[::-1], self.floor[::-1], np.array([0., -1., 0.]))
        self.assertTrue(a.handles)
        np.testing.assert_allclose(a.axis, rotation[:, 1], atol=.02)
        np.testing.assert_allclose(a.ends_m, b.ends_m[::-1], atol=.001)
        np.testing.assert_allclose(a.ends_m @ rotation, [[.22, .2, .056], [.22, -.2, .056]], atol=.003)
        self.assertFalse(_carrier(self.wall, self.floor, a.axis).handles)

    def test_both_wrists_lift_together_and_respond_to_drop_without_exceeding_rates(self) -> None:
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        commands = [q]
        for tick in range(481):
            height_m = 0.
            if tick and tick > controller.lift_tick:
                arm = controller.arms[0]
                reference = controller.path[controller.lift_tick - 1, :7]
                positions, _ = forward_kinematics(arm.chain, [q[:7], reference], arm.base)
                height_m = positions[0, 2] - positions[1, 2]
            if tick >= 390:
                height_m -= .022
            points = self.wall[::1 if tick % 2 else -1] + [0., 0., height_m]
            q = attempt.step(tick, points, self.floor, q)
            commands.append(q)
        path = np.asarray(commands)
        self.assertEqual(path.shape, (482, 38))
        self.assertTrue(np.isfinite(path).all())
        np.testing.assert_array_equal(path[-1], path[-2])
        for offset, body in zip((0, 19), self.bodies, strict=True):
            arms = path[:, offset:offset + 7]
            hands = path[:, offset + 7:offset + 19]
            self.assertLessEqual(np.max(abs(np.diff(arms, axis=0))) * 120., 3.140001)
            self.assertLessEqual(np.max(abs(np.diff(hands, axis=0))) * 120., 5.000001)
            positions, _ = forward_kinematics(default_xarm7_xhand_chain(body.side), arms, body.base_pose_world)
            rise = positions[360:, 2] - positions[controller.lift_tick, 2]
            self.assertGreater(np.min(rise), .14)
            self.assertLess(np.ptp(rise), .004)
            self.assertGreater(hands[-1, 7], hands[389, 7] + .07)

    def test_unequal_reach_uses_shorter_rise_for_both_arms(self) -> None:
        center = np.array([.22, 0., 0.])
        cloud = (self.wall - center) @ euler_xyz_to_matrix(0., 0., .75).T + center
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        attempt.step(0, cloud, self.floor, np.zeros(38))
        levels = []
        for arm in controller.arms:
            q = controller.path[controller.lift_tick - 1:361, arm.indices[:arm.arm_dof]]
            positions, _ = forward_kinematics(arm.chain, q, arm.base)
            levels.append(positions[:, 2] - positions[0, 2])
        self.assertGreater(min(rise[-1] for rise in levels), .13)
        np.testing.assert_allclose(*levels, atol=.003)

    def test_handles_and_tall_walls_preserve_shared_commands_with_shuffled_clouds(self) -> None:
        bars = [_box((.04, .01, .01), (.22, sign * .19, .08)) for sign in (-1., 1.)]
        tall = _box((.09, .16, .11), (.22, 0., .11))
        for cloud in (np.vstack([self.wall, *bars]), tall):
            original = make_cloud_attempt("T6", "xhand", self.bodies)
            revised = CloudAttempt("T6", self.bodies, Candidate(self.bodies))
            q = np.zeros(38)
            expected, actual = [], []
            for tick in range(481):
                rise_m = .14 * np.clip((tick - 310) / 50., 0., 1.) - .012 * (tick >= 410)
                points = cloud + [0., 0., rise_m]
                expected.append(original.step(tick, points, self.floor, q))
                actual.append(revised.step(tick, points[::-1], self.floor[::-1], q))
                q += .72 * (expected[-1] - q)
            low, high = np.array([lim for b in self.bodies for lim in b.joint_limits_rad]).T
            np.testing.assert_allclose(actual, np.clip(expected, low + 1e-4, high - 1e-4), rtol=0., atol=1e-9)

    def test_flared_wall_uses_opposed_lower_contacts_and_preloads_before_rise(self) -> None:
        points = _box((.07, .125, .04), (.22, 0., .04))
        points[:, 1] *= .9 + 2.5 * points[:, 2]
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        low, high = np.array([lim for b in self.bodies for lim in b.joint_limits_rad]).T
        for tick in range(361):
            q = attempt.step(tick, np.roll(points, tick, axis=0), self.floor, q)
            self.assertTrue(np.all((q >= low + 1e-4) & (q <= high - 1e-4)))
            if tick == controller.lift_tick - 1:
                break
        self.assertTrue(controller.carrier.flared)
        self.assertFalse(controller.carrier.handles)
        self.assertIsNone(controller.shared_feedback)
        np.testing.assert_allclose(controller.carrier.ends_m[:, 2], .0304, atol=.001)
        for side, arm in enumerate(controller.arms):
            idx = arm.indices[:arm.arm_dof]
            pair = np.stack((controller.path[tick, idx], q[idx]))
            p, _ = forward_kinematics(arm.chain, pair, arm.base)
            self.assertGreater((2 * side - 1) * (p[1] - p[0]) @ controller.carrier.axis, .0015)

    def test_offset_end_walls_share_a_contact_line_where_pad_ranges_overlap(self) -> None:
        cloud = np.vstack((
            _box((.09, .11, .04), (.22, 0., .04)),
            _box((.046, .015, .03), (.25, .15, .08)),
            _box((.046, .015, .03), (.22, -.15, .04)),
        ))
        result = _carrier(cloud, self.floor, np.array([0., 1., 0.]))
        self.assertFalse(result.handles)
        first, second = result.ends_m
        np.testing.assert_allclose(first - second, [0., .33, 0.], atol=.001)
        self.assertGreaterEqual(first[0], .232 - 1e-6)
        self.assertLessEqual(first[0], .238 + 1e-6)

    def test_low_rails_keep_the_pinch_posture_and_joint_lift_schedule(self) -> None:
        tray = _box((.06, .10, .026), (.22, 0., .026))
        rails = [_box((.04, .011, .008), (.22, sign * .15, .042)) for sign in (-1., 1.)]
        cloud = np.vstack([tray, *rails])
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        attempt.step(0, cloud, self.floor, np.zeros(38))
        self.assertTrue(controller.carrier.handles)
        self.assertIsNone(controller.shared_feedback)
        for offset in (0, 19):
            hands = controller.path[:, offset + 7:offset + 19]
            closed = hands[controller.lift_tick - 1]
            self.assertGreater(closed[7], .12)
            self.assertLess(closed[7], .16)
            self.assertGreater(hands[359, 7] - closed[7], .3)
            self.assertAlmostEqual(hands[359, 6], closed[6], delta=.001)

    def test_thin_tray_uses_floor_limited_vertical_entry_on_both_ends(self) -> None:
        cloud = _box((.045, .13, .015), (.22, 0., .015))
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        attempt.step(0, cloud, self.floor, np.zeros(38))
        self.assertIsNone(controller.shared_feedback)
        for arm in controller.arms:
            wrist = controller.path[controller.lift_tick - 1, arm.indices[:arm.arm_dof]]
            _, rotation = forward_kinematics(arm.chain, wrist, arm.base)
            self.assertLess(rotation[2, 2], -.999)

    def test_mid_height_narrow_walls_use_wrap_and_limit_a_blocked_finger(self) -> None:
        cloud = _box((.055, .14, .042), (.22, 0., .042))
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        for tick in range(361):
            q[14] = 0.
            q = attempt.step(tick, cloud, self.floor, q)
            self.assertLessEqual(q[14], .600001)
        self.assertIsNotNone(controller.shared_feedback)
        self.assertGreater(q[33], q[14] + .1)

    def test_vertical_slip_after_lift_braces_both_wrists_without_an_abrupt_step(self) -> None:
        cloud = _box((.09, .16, .11), (.22, 0., .11))
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        for tick in range(450):
            height_m = .14 * np.clip((tick - 300) / 60., 0., 1.) - .04 * (tick >= 385)
            previous = q
            q = attempt.step(tick, cloud + [0., 0., height_m], self.floor, q)
            if tick == 380:
                steady = q
            if tick == 399:
                early = q
            if tick >= 385:
                self.assertLess(np.max(np.abs(q[:7] - previous[:7])), .002)
        for i, body in enumerate(self.bodies):
            arm = slice(i * 19, i * 19 + 7)
            poses = np.array([steady[arm], early[arm], q[arm]])
            palms, _ = forward_kinematics(default_xarm7_xhand_chain(body.side), poses, body.base_pose_world)
            self.assertGreater(abs(palms[0, 1]) - abs(palms[1, 1]), .0024)
            self.assertGreater(abs(palms[0, 1]) - abs(palms[2, 1]), .003)
            self.assertLess(np.ptp(palms[:, 2]), .001)

    def test_low_supported_bar_keeps_pads_below_the_bar_during_entry(self) -> None:
        tray = _box((.065, .10, .014), (.22, 0., .014))
        rails = [_box((.04, .011, .008), (.22, sign * .15, .018)) for sign in (-1., 1.)]
        points = np.vstack([tray, *rails])
        result = _carrier(points, self.floor, np.array([0., 1., 0.]))
        self.assertTrue(result.handles)
        self.assertTrue(result.tray)
        self.assertTrue(np.all(result.ends_m[:, 2] < .010))

    def test_a_wide_gap_between_two_horns_does_not_count_as_a_supported_contact(self) -> None:
        center = np.array([.22, 0., .04])
        points = np.vstack((
            _box((.105, .080, .04), tuple(center)),
            _box((.022, .040, .04), (.13, .12, .04)),
            _box((.022, .040, .04), (.31, .12, .04)),
            _box((.038, .040, .04), (.22, -.12, .04)),
        ))
        result = _carrier(points, self.floor, np.array([0., 1., 0.]))
        for end in result.ends_m:
            self.assertLess(np.min(np.linalg.norm(points - end, axis=1)), .030)

    def test_pinch_takes_up_the_gap_before_a_stalled_or_slipping_load_clears_the_table(self) -> None:
        def run(stop_m: float) -> np.ndarray:
            controller = Candidate(self.bodies)
            attempt = CloudAttempt("T6", self.bodies, controller)
            q = np.zeros(38)
            palms = []
            for tick in range(360):
                rise_m = 0.
                if tick and tick > controller.lift_tick:
                    arm = controller.arms[0]
                    reference = controller.path[controller.lift_tick - 1, :7]
                    pair = np.array([reference, q[:7]])
                    positions, _ = forward_kinematics(arm.chain, pair, arm.base)
                    rise_m = min(stop_m, positions[1, 2] - positions[0, 2])
                q = attempt.step(tick, self.wall + [0., 0., rise_m], self.floor, q)
                palms.append(q)
            chain = default_xarm7_xhand_chain("left")
            positions, _ = forward_kinematics(chain, np.asarray(palms)[:, :7], chain.base_pose)
            return positions[:, 1]

        steady = run(.20)
        stalled = run(0.)
        slipping = run(.055)
        self.assertGreater(steady[-1] - stalled[-1], .006)
        self.assertGreater(steady[-1] - slipping[-1], .005)
        self.assertGreater(np.max(slipping - stalled), .003)

    def test_stationary_target_under_rising_wrists_triggers_wrap_feedback_before_hold(self) -> None:
        wall = _box((.09, .16, .11), (.22, 0., .11))
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        for tick in range(360):
            q = attempt.step(tick, wall, self.floor, q)
        for offset, body in zip((0, 19), self.bodies, strict=True):
            arm = slice(offset, offset + 7)
            poses = np.array([controller.path[359, arm], q[arm]])
            palms, _ = forward_kinematics(default_xarm7_xhand_chain(body.side), poses, body.base_pose_world)
            self.assertGreater(abs(palms[0, 1]) - abs(palms[1, 1]), .003)
            self.assertLess(abs(palms[0, 2] - palms[1, 2]), .001)

    def test_matching_vertical_walls_above_a_flat_flange_receive_the_pads(self) -> None:
        lip = _box((.105, .155, .008), (.22, 0., .008))
        walls = _box((.095, .132, .045), (.22, 0., .045))
        points = np.vstack((walls, lip))
        baseline = np.array([0., 1., 0.])
        result = _carrier(points, self.floor, baseline)
        self.assertFalse(result.low_edge)
        np.testing.assert_allclose(result.ends_m[:, 1], [.132, -.132], atol=.004)
        self.assertTrue(np.all(result.ends_m[:, 2] > .024))
        np.testing.assert_allclose(result.ends_m, _carrier(points[::-1], self.floor, baseline).ends_m)
        one_side = np.vstack((lip, walls[walls[:, 1] > 0.]))
        rejected = _carrier(one_side, self.floor, baseline)
        self.assertTrue(rejected.low_edge)
        np.testing.assert_allclose(rejected.ends_m[:, 1], [.155, -.155], atol=.004)

    def test_low_handle_wrist_remains_vertical_through_contact(self) -> None:
        tray = _box((.065, .10, .014), (.22, 0., .014))
        rails = [_box((.04, .011, .008), (.22, sign * .15, .018)) for sign in (-1., 1.)]
        controller = Candidate(self.bodies)
        CloudAttempt("T6", self.bodies, controller).step(0, np.vstack([tray, *rails]), self.floor, np.zeros(38))
        for arm in controller.arms:
            row = controller.path[controller.lift_tick - 1, arm.indices[:arm.arm_dof]]
            _, rotation = forward_kinematics(arm.chain, row, arm.base)
            self.assertLess(rotation[2, 2], -.999)

    def test_opposed_taper_keeps_both_wrists_advancing_while_flat_walls_hold_span(self) -> None:
        def travel(slope: float) -> np.ndarray:
            points = _box((.075, .15, .02), (.22, 0., .02))
            points[:, 1] -= np.sign(points[:, 1]) * slope * points[:, 2]
            controller = Candidate(self.bodies)
            attempt = CloudAttempt("T6", self.bodies, controller)
            attempt.step(0, points, self.floor, np.zeros(38))
            self.assertIsNone(controller.shared_feedback)
            rows = controller.path[controller.start_tick:361]
            self.assertTrue(np.all(abs(np.diff(rows, axis=0)) <= controller.step_rad + 1e-7))
            inward = []
            for arm in controller.arms:
                palms, _ = forward_kinematics(arm.chain, rows[:, arm.indices[:arm.arm_dof]], arm.base)
                self.assertGreater(palms[-1, 2] - palms[0, 2], .14)
                inward.append(abs(palms[0, 1]) - abs(palms[-1, 1]))
            return np.array(inward)

        flat, slope = travel(0.), travel(.75)
        self.assertTrue(np.all(slope - flat > .006))
        self.assertLess(abs(slope[0] - slope[1]), .001)

    def test_high_corners_outside_pad_span_do_not_raise_the_contact_row(self) -> None:
        ledge = _box((.105, .14, .009), (.22, 0., .009))
        posts = [_box((.010, .14, .047), (.22 + direction * .095, 0., .047))
                 for direction in (-1., 1.)]
        cloud = np.vstack((ledge, *posts))
        result = _carrier(cloud, self.floor, np.array([0., 1., 0.]))
        self.assertTrue(result.scoop)
        self.assertTrue(np.all(result.ends_m[:, 2] < .009))
        np.testing.assert_allclose(result.ends_m[:, 1], [.14, -.14], atol=.003)
        wall = _box((.105, .14, .047), (.22, 0., .047))
        self.assertFalse(_carrier(wall, self.floor, np.array([0., 1., 0.])).scoop)

    def test_one_recessed_end_advances_to_the_face_under_the_pad_row(self) -> None:
        slab = _box((.090, .12, .017), (.22, 0., .017))
        corners = [_box((.012, .008, .017), (.22 + sign * .078, .128, .017))
                   for sign in (-1., 1.)]
        points = np.vstack((slab, *corners))
        result = _carrier(points, self.floor, np.array([0., 1., 0.]))
        self.assertFalse(result.scoop)
        self.assertLess(result.ends_m[0, 1], .128)
        self.assertAlmostEqual(result.ends_m[1, 1], -.12, delta=.002)
        reversed_order = _carrier(points[::-1], self.floor, np.array([0., 1., 0.]))
        np.testing.assert_allclose(result.ends_m, reversed_order.ends_m, atol=1e-8)

    def test_offset_vertical_strips_are_preferred_over_a_thin_flange(self) -> None:
        flange = _box((.095, .14, .008), (.22, 0., .008))
        walls = [_box((.036, .011, .025), (.255, sign * .117, .025)) for sign in (-1., 1.)]
        points = np.vstack((flange, *walls))
        result = _carrier(points, self.floor, np.array([0., 1., 0.]))
        self.assertFalse(result.scoop)
        self.assertGreater(result.ends_m[:, 0].min(), .23)
        self.assertGreater(result.ends_m[:, 2].min(), .018)
        np.testing.assert_allclose(result.ends_m[:, 1], [.128, -.128], atol=.003)
        reverse = _carrier(points[::-1], self.floor, np.array([0., -1., 0.]))
        np.testing.assert_allclose(result.ends_m, reverse.ends_m[::-1], atol=.006)

    def test_tilted_rails_need_matching_slopes_and_clear_space_behind_both_bars(self) -> None:
        tray = _box((.065, .10, .016), (.22, 0., .016))
        rails = [_box((.04, .010, .008), (.22, sign * .160, .024)) for sign in (-1., 1.)]
        for rail in rails:
            rail[:, 2] += .35 * (rail[:, 0] - .22)
        points = np.vstack((tray, *rails))
        axis = np.array([0., 1., 0.])
        result = _carrier(points, self.floor, axis)
        self.assertTrue(result.handles)
        self.assertTrue(result.tray)
        self.assertFalse(result.shallow)
        np.testing.assert_allclose(result.ends_m[:, 2], .002, atol=.003)
        reverse = _carrier(points[::-1], self.floor[::-1], -axis)
        np.testing.assert_allclose(result.ends_m, reverse.ends_m[::-1], atol=1e-8)
        web = _box((.030, .02, .012), (.22, .126, .012))
        self.assertFalse(_carrier(np.vstack((points, web)), self.floor, axis).handles)
        rails[0][:, 2] -= .70 * (rails[0][:, 0] - .22)
        self.assertFalse(_carrier(np.vstack((tray, *rails)), self.floor, axis).handles)

    def test_vertical_end_of_a_shallow_tray_keeps_its_low_contact_row(self) -> None:
        slab = _box((.075, .13, .018), (.22, 0., .018))
        result = _carrier(slab, self.floor, np.array([0., 1., 0.]))
        self.assertTrue(result.low_edge)
        self.assertFalse(result.lip)
        np.testing.assert_allclose(result.ends_m[:, 2], 0., atol=.001)

    def test_only_two_broad_thin_ends_support_an_inclined_entry(self) -> None:
        slab = _box((.075, .13, .009), (.22, 0., .009))
        axis = np.array([0., 1., 0.])
        self.assertTrue(_carrier(slab, self.floor, axis).lip)
        raised = _box((.075, .010, .020), (.22, .120, .020))
        self.assertFalse(_carrier(np.vstack((slab, raised)), self.floor, axis).lip)
        narrow = _box((.018, .13, .009), (.22, 0., .009))
        self.assertFalse(_carrier(narrow, self.floor, axis).lip)

    def test_retry_changes_the_support_line_and_preserves_the_original_plan(self) -> None:
        def run(retry: bool, reverse: bool) -> tuple[Candidate, np.ndarray]:
            controller = Candidate(self.bodies)
            if retry:
                controller.begin_retry(1)
            attempt = CloudAttempt("T6", self.bodies, controller)
            q = np.zeros(38)
            commands = [q]
            for tick in range(481):
                samples = self.wall[::-1] if reverse else self.wall
                row = attempt.step(tick, samples, self.floor, q)
                commands.append(row)
                q = q + .6 * (row - q)
            return controller, np.array(commands)

        first, path = run(False, False)
        retry, other = run(True, True)
        _, repeated = run(False, True)
        np.testing.assert_array_equal(path, repeated)
        np.testing.assert_allclose(first.carrier.ends_m[:, 1], [.15, -.15], atol=.001)
        self.assertLess(abs(first.carrier.axis @ retry.carrier.axis), .5)
        self.assertGreater(np.max(abs(path[:, :7] - other[:, :7])), .10)
        np.testing.assert_array_equal(other[-1], other[-2])
        self.assertTrue(np.isfinite(other).all())
        self.assertTrue(np.all(other >= retry.limits[:, 0]))
        self.assertTrue(np.all(other <= retry.limits[:, 1]))
        self.assertTrue(np.all(np.abs(np.diff(other, axis=0)) <= retry.step_rad + 1e-8))
        for side, arm in enumerate(retry.arms):
            pair = other[[retry.lift_tick, 361], :][:, arm.indices[:arm.arm_dof]]
            palms, _ = forward_kinematics(arm.chain, pair, arm.base)
            motion = palms[1] - palms[0]
            self.assertGreater(motion[2], .135)
            self.assertGreater((1 - 2 * side) * retry.carrier.axis @ motion, .012)
        with self.assertRaises(ValueError):
            first.begin_retry(1)

    def test_retry_uses_the_new_cloud_and_respects_a_stalled_finger(self) -> None:
        cloud = _box((.055, .14, .042), (.22, 0., .042))
        plans = []
        for offset_m in (0., .018):
            controller = Candidate(self.bodies)
            controller.begin_retry(1)
            attempt = CloudAttempt("T6", self.bodies, controller)
            q = np.zeros(38)
            for tick in range(481):
                measured = q.copy()
                measured[14] = 0.
                previous = q
                q = attempt.step(tick, cloud + [offset_m, 0., 0.], self.floor, measured)
                self.assertLessEqual(q[14], .600001)
                self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-8))
            self.assertGreater(q[33], q[14] + .15)
            plans.append(controller.carrier.ends_m.mean(axis=0))
        self.assertAlmostEqual(plans[1][0] - plans[0][0], .018, delta=.003)

    def test_retry_callback_requires_one_positive_index_before_planning(self) -> None:
        controller = Candidate(self.bodies)
        with self.assertRaises(ValueError):
            controller.begin_retry(0)
        controller.begin_retry(2)
        with self.assertRaises(ValueError):
            controller.begin_retry(1)

    def test_early_wrap_loss_braces_rising_wrists_before_the_surface_falls_fifteen_mm(self) -> None:
        cloud = _box((.09, .16, .11), (.22, 0., .11))

        def run(drop_m: float, blocked: bool) -> float:
            controller = Candidate(self.bodies)
            attempt = CloudAttempt("T6", self.bodies, controller)
            q = np.zeros(38)
            for tick in range(360):
                height_m = .07 if tick > 200 else 0.
                if tick and tick > controller.lift_tick:
                    arm = controller.arms[0]
                    origin = controller.path[controller.lift_tick - 1, :7]
                    p, _ = forward_kinematics(arm.chain, np.array([origin, q[:7]]), arm.base)
                    height_m += p[1, 2] - p[0, 2]
                    if p[1, 2] - p[0, 2] > .010:
                        height_m = .07 - drop_m if drop_m else height_m
                measured = q.copy()
                if blocked:
                    measured[14] = 0.
                previous = q
                q = attempt.step(tick, cloud + [0., 0., height_m], self.floor, measured)
                self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-8))
                self.assertTrue(np.all(q >= controller.limits[:, 0]))
                self.assertTrue(np.all(q <= controller.limits[:, 1]))
                if tick > controller.lift_tick + 20:
                    return controller.hold_squeeze_mm
            self.fail("lift did not start")

        self.assertAlmostEqual(run(0., False), 0., delta=.001)
        self.assertGreater(run(.009, False), 1.)
        self.assertAlmostEqual(run(.009, True), 0., delta=.001)

    def test_filtered_relative_loss_ignores_a_single_noisy_height_sample(self) -> None:
        controller = Candidate(self.bodies)
        self.assertEqual(controller._early_slip(.012, .010), 0.)
        for _ in range(6):
            self.assertEqual(controller._early_slip(.020, 0.), 0.)
        for _ in range(6):
            loss = controller._early_slip(.035, .012)
        self.assertGreater(loss, .5)
        self.assertLessEqual(loss, 1.)

    def test_long_end_contact_is_order_invariant_and_clears_the_floor_during_lift(self) -> None:
        tray = _box((.040, .16, .012), (.22, 0., .012))
        baseline = np.array([0., 1., 0.])
        across = _carrier(tray, self.floor, np.array([1., 0., 0.]))
        choice = _long_ends(tray, across, baseline)
        reverse = _long_ends(tray[::-1], across, -baseline)
        self.assertIsNotNone(choice)
        self.assertIsNotNone(reverse)
        np.testing.assert_allclose(choice.ends_m, reverse.ends_m[::-1], atol=.001)
        np.testing.assert_allclose(choice.ends_m[:, 1], [.16, -.16], atol=.001)
        self.assertIsNone(_long_ends(self.wall, _carrier(self.wall, self.floor, baseline), baseline))
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        attempt.step(0, tray, self.floor, np.zeros(38))
        for arm in controller.arms:
            pair = controller.path[[controller.lift_tick, 360]][:, arm.indices[:arm.arm_dof]]
            palms, _ = forward_kinematics(arm.chain, pair, arm.base)
            self.assertGreater(palms[1, 2] - palms[0, 2], .13)

    def test_grounded_exit_relaxes_only_clear_unloaded_hands_at_bounded_speed(self) -> None:
        tray = _box((.075, .13, .015), (.22, 0., .015))
        for blocked, carried in ((False, False), (True, False), (False, True)):
            controller = Candidate(self.bodies)
            attempt = CloudAttempt("T6", self.bodies, controller)
            q = np.zeros(38)
            for tick in range(481):
                measured = q.copy()
                if blocked and tick >= 370:
                    measured[14] = 0.
                rise_m = .15 if carried and tick >= 355 else 0.
                previous = q
                q = attempt.step(tick, tray + [0., 0., rise_m], self.floor, measured)
                self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-8))
                self.assertTrue(np.all(q >= controller.limits[:, 0]))
                self.assertTrue(np.all(q <= controller.limits[:, 1]))
                if tick == 370:
                    hold = q.copy()
            np.testing.assert_array_equal(q, previous)
            if blocked or carried:
                self.assertEqual(controller.open_fraction, 0.)
            else:
                for finger in (14, 33):
                    self.assertLess(q[finger], .35 * hold[finger])

    def test_recessed_wall_fit_requires_support_across_both_pad_rows(self) -> None:
        from skills.opc_t6_xhand import _walls_above_feet

        axis = np.array([0., -1., 0.])
        ends = np.array([[.22, -.135, 0.], [.22, .135, 0.]])
        foot = _box((.065, .135, .006), (.22, 0., .006))
        wall = _box((.065, .11, .011), (.22, .015, .032))
        points = np.vstack([foot, wall])
        contacts = _walls_above_feet(points, ends, axis, 0.)
        np.testing.assert_allclose(contacts[:, 1], [-.095, .125], atol=.001)
        np.testing.assert_array_equal(contacts, _walls_above_feet(points[::-1], ends, axis, 0.))
        missing = points[(points[:, 1] < .08) | (points[:, 2] < .015)]
        self.assertIsNone(_walls_above_feet(missing, ends, axis, 0.))

    def test_recessed_wall_closes_to_within_a_pad_radius_on_each_side(self) -> None:
        from skills.opc_t6_xhand import _Carrier, _approach

        controller = Candidate(self.bodies)
        CloudAttempt("T6", self.bodies, controller).step(0, self.wall, self.floor, np.zeros(38))
        axis = np.array([0., 1., 0.])
        ends_m = np.array([[.22, .125, .031], [.22, -.095, .031]])
        carrier = _Carrier(axis, ends_m, 0., False, False, True, False, False, recessed=True)
        for side, arm in enumerate(controller.arms):
            waypoints = _approach(arm, carrier, side)
            rows = np.array(waypoints[2:4])[:, :arm.arm_dof]
            palms, _ = forward_kinematics(arm.chain, rows, arm.base)
            travel_m = (palms[0] - palms[1]) @ ((1 - 2 * side) * axis)
            self.assertGreater(travel_m, .027)
            self.assertLess(travel_m, .041)

    def test_tilted_handles_align_with_bases_and_keep_low_contact_above_table(self) -> None:
        from skills.opc_t6_xhand import _tilted_handles

        bars = [_box((.04, .01, .012), (.22, -.16, .016)),
                _box((.04, .01, .012), (.23, .16, .15))]
        points = np.vstack([self.wall, *bars])
        baseline = np.array([0., -.72, 0.])
        carrier = _tilted_handles(points, baseline, 0.)
        np.testing.assert_allclose(carrier.ends_m[:, :2], [[.22, -.17], [.23, .17]], atol=.002)
        self.assertGreater(carrier.ends_m[0, 2], 0.)
        self.assertLess(carrier.ends_m[1, 2], bars[1][:, 2].min())
        self.assertIsNone(_tilted_handles(self.wall, baseline, 0.))

    def test_reject_single_hand(self) -> None:
        with self.assertRaises(ValueError):
            Candidate(self.bodies[:1])

    def test_high_rail_brace_precedes_peak_and_persists_through_hold(self) -> None:
        bars = [_box((.045, .022, .008), (.22, sign * .17, .158)) for sign in (-1., 1.)]
        wall = _box((.09, .12, .105), (.22, 0., .105))
        points = np.vstack([wall, *bars])
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = np.zeros(38)
        for tick in range(481):
            rise_m = .16 * np.clip((tick - 320) / 40., 0., 1.)
            row = attempt.step(tick, points + [0., 0., rise_m], self.floor, q)
            self.assertTrue(np.all(abs(row - q) <= controller.step_rad + 1e-10))
            if tick >= 350:
                self.assertGreater(controller.hold_squeeze_mm, 4.)
            q = row

import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import arm_hand_chain_from_embodiment, forward_kinematics, kinematic_tree_from_embodiment
from skills import CloudAttempt, CloudFrame
from skills.opc_t7_in_box_wuji import (
    Candidate, _Box, _balance_cost_m, _box_levels, _carry_pressure, _carry_reserve_m, _edge_correction, _height_map,
    _face_angles, _inset_band, _lift_fraction, _limit_squeeze, _opposition_error,
    _pad_clearance_m, _pad_correction, _patch, _seat_pads, _section, _settling_delay, _shallow_grasp,
)


def _calibration() -> EmbodimentPublicSpec:
    zero = (0., 0., 0.)
    x, y, z = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)
    joints = []
    parent = "base"
    for index, axis in enumerate((z, y, y, x, y, z)):
        link = "palm" if index == 5 else f"arm_{index}"
        origin = (.31, 0., 0.) if index in (2, 3) else zero
        joints.append(KinematicJointSpec(link, parent, link, "revolute", origin, zero,
                                         axis, (-3., 3.), 2.8))
        parent = link
    tips = []
    for digit in range(5):
        parent = "palm"
        thumb = digit == 0
        root = (-.06, 0., -.055) if thumb else (.06, (digit - 1.5) * .021, -.055)
        for part in range(4):
            name = f"finger_{digit}_{part}"
            origin = root if part == 0 else (0., 0., -.018)
            axis = x if part == 1 else y
            limits = (-.35, .35) if part == 1 else ((-1.2, 0.) if thumb else (0., 1.2))
            joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis, limits))
            parent = name
        tip = "thumb_tip" if thumb else f"tip_{digit}"
        joints.append(KinematicJointSpec(tip, parent, tip, "fixed", (0., 0., -.016), zero))
        tips.append(tip)
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec("synthetic", "right", Pose7D((0., 0., .28), (1., 0., 0., 0.)),
                                 tuple(j.name for j in active), tuple(j.limits_rad for j in active),
                                 "palm", tuple(tips), 6, 20, tuple(joints))


def _box(depth_m: float) -> np.ndarray:
    axis = np.linspace(-.145, .145, 17)
    height = np.linspace(0., depth_m, 12)
    sides = (-.145, .145)
    walls = np.array([*product(axis, sides, height), *product(sides, axis, height),
                      *product(axis, axis, [0.])])
    blocker = np.array(list(product([-.09, -.08], [.09, .10], np.linspace(0., .23, 37))))
    return np.vstack((walls, blocker)) + [.42, 0., .04]


class TestInBoxWuji(unittest.TestCase):
    def test_face_axes_follow_rotated_flat_sides_despite_uneven_surface_sampling(self) -> None:
        corners = np.array(list(product([-.035, .035], [-.05, .05], [.015, .039])))
        points = np.vstack((corners, np.repeat(corners[:1], 80, axis=0)))
        angle = np.deg2rad(26.5)
        c, s = np.cos(angle), np.sin(angle)
        points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]])
        axes = _face_angles(points[::-1] + [.42, -.026, .01])
        np.testing.assert_allclose(axes, [angle, angle + np.pi / 2.])

    def test_wall_adjacent_strip_finds_an_interior_contact_from_either_side(self) -> None:
        box = _Box(np.array([-.16, -.14]), np.array([.16, .14]), .015, .215)
        band = np.array(list(product(np.linspace(.055, .157, 60), [-.01, .01], [.026])))
        inset = _inset_band(band, box)
        self.assertGreaterEqual(len(inset), 32)
        self.assertLess(inset[:, 0].max(), .106)
        reflected = band * [-1., 1., 1.]
        np.testing.assert_allclose(_inset_band(reflected[::-1], box), inset[::-1] * [-1., 1., 1.])
        self.assertEqual(len(_inset_band(band - [.065, 0., 0.], box)), 0)
        self.assertEqual(len(_inset_band(band[-8:], box)), 0)

    def test_carry_pressure_only_advances_underloaded_pads_and_limits_increment(self):
        jac = np.zeros((3, 6, 3))
        jac[0, :2, 0] = [.08, .06]
        jac[1, 2:4, 0] = [.08, .06]
        axis = np.array([1., 0., 0.])
        request = np.array([.07, .07, 0., 0., .01, .02])
        np.testing.assert_array_equal(_carry_pressure(jac, axis, request, 0.), request)
        supported = _carry_pressure(jac, axis, request, 1.)
        np.testing.assert_array_equal(supported[:2], request[:2])
        np.testing.assert_array_equal(supported[4:], request[4:])
        self.assertAlmostEqual(supported @ jac[1] @ axis, -.004)
        self.assertLessEqual(np.max(np.abs(supported - request)), .035)

    def test_balanced_three_pad_grasp_penalizes_torque_and_overextension(self) -> None:
        tips = np.array([[-.025, 0., .01], [.025, -.011, .01], [.025, .011, .01]])
        center = np.array([0., 0., .022])
        self.assertEqual(_balance_cost_m(tips, center, .012), 0.)
        self.assertGreater(_balance_cost_m(tips * [2., 1., 1.], center, .012), 0.)
        shifted = center + [0., .025, 0.]
        penalty = _balance_cost_m(tips, shifted, .012)
        self.assertGreater(penalty, 0.)
        offset = [.42, -.21, .08]
        self.assertAlmostEqual(_balance_cost_m(tips[:, [1, 0, 2]] + offset,
                                             shifted[[1, 0, 2]] + offset, .012), penalty)

    def test_fk_clearance_includes_rigid_mount_and_floor_and_stops_at_the_rim(self):
        base = _calibration()
        spheres = (("arm_4", (0., 0., 0.), .022), ("palm", (0., 0., -.05), .008))
        body = replace(base, link_collision_spheres=spheres)
        controller = Candidate((body,))
        box = _Box(np.array([.40, -.12]), np.array([.64, .12]), .225, .31)
        floor, wall = controller._clearance(box, np.zeros(6), np.zeros(20))
        self.assertAlmostEqual(floor, -.003)
        self.assertAlmostEqual(wall, -.002)
        corner = replace(box, rim_m=.265)
        self.assertAlmostEqual(controller._clearance(corner, np.zeros(6), np.zeros(20))[1], .003)
        _, margin_m = controller._clearance(corner, np.zeros(6), np.zeros(20), conservative=True)
        self.assertAlmostEqual(margin_m, -.002)
        above = replace(box, floor_m=.05, rim_m=.15)
        floor, wall = controller._clearance(above, np.zeros(6), np.zeros(20))
        self.assertGreater(min(floor, wall), .05)

    def test_retry_rotates_the_grasp_and_finishes_the_lift_before_hold(self) -> None:
        body = _calibration()
        target = np.array(list(product([.40, .44], np.linspace(-.03, .03, 8), np.linspace(.04, .08, 8))))
        env = _box(.12)
        paths = []
        for index in (0, 1):
            controller = Candidate((body,))
            if index:
                controller.begin_retry(index)
            q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
            rows = []
            for tick in range(480):
                previous = q
                q = controller(CloudFrame(tick, (target,), env, q))
                self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-10))
                rows.append(q)
            path = np.array(rows)
            paths.append(path)
            palms, _ = forward_kinematics(controller.chain, path[:, :6], controller.base)
            self.assertGreater(palms[360, 2] - palms[202, 2], .12)
            np.testing.assert_allclose(np.ptp(path[360:, :6], axis=0), 0., atol=1e-9)
        self.assertGreater(np.max(abs(paths[0][202, :6] - paths[1][202, :6])), .01)

    def test_measured_stop_excursion_cannot_escape_command_inset_or_velocity_limits(self):
        body = _calibration()
        target = np.array(list(product([.40, .44], np.linspace(-.03, .03, 8), np.linspace(.04, .08, 8))))
        env = _box(.12)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        controller = Candidate((body,))
        low, high = np.asarray(body.joint_limits_rad).T
        for tick in range(481):
            measured = q.copy()
            if tick in (163, 170):
                measured[23] = low[23] - .034
            previous = q
            q = controller(CloudFrame(tick, (target,), env, measured))
            self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-10))
            self.assertTrue(np.all(q >= low + .0001))
            self.assertTrue(np.all(q <= high - .0001))

    def test_sparse_vertical_panel_blocks_descent_between_samples_but_not_a_wide_opening(self) -> None:
        wall = np.array(list(product([.10], np.arange(-.12, .121, .03), [.01, .06, .12])))
        grid = _height_map(wall, np.zeros(3))
        np.testing.assert_array_equal(grid, _height_map(wall[::-1], np.zeros(3)))
        np.testing.assert_allclose(grid[70, 26:75], .12)
        self.assertEqual(grid[69, 50], 0.)
        gap = wall[abs(wall[:, 1]) > .02]
        self.assertEqual(_height_map(gap, np.zeros(3))[70, 50], 0.)

    def test_preshape_reserves_joint_travel_and_reverses_an_outward_deflection(self) -> None:
        body = _calibration()
        cloud = np.array(list(product([.40, .44], np.linspace(-.032, .032, 8), np.linspace(.04, .09, 9))))
        env = _box(.12)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        controller = Candidate((body,))
        episode = CloudAttempt("T7_in_box", (body,), controller)
        path = []
        for tick in range(481):
            measured = q.copy()
            if 163 <= tick <= 165:
                measured[6] = -.005
            previous = q
            q = episode.step(tick, cloud, env, measured)
            self.assertTrue(np.all(abs(q - previous) <= controller.step_rad + 1e-9))
            path.append(q)
        rows = np.asarray(path)
        lower, upper = controller.limits[6:].T
        self.assertGreaterEqual(np.minimum(rows[145:190, 6:] - lower, upper - rows[145:190, 6:]).min(), .059)
        self.assertEqual(controller.delay, 6)
        self.assertFalse(controller.retreat)
        palm, _ = forward_kinematics(controller.chain, rows[:, :6], controller.base)
        self.assertGreater(palm[165, 2], palm[162, 2])
        self.assertLess(palm[208, 2], palm[162, 2])
        self.assertGreater(palm[360:, 2].min() - palm[208, 2], .12)

    def test_persistent_rim_load_cancels_closure_without_exceeding_joint_rates(self) -> None:
        body = _calibration()
        cloud = np.array(list(product([.40, .44], np.linspace(-.032, .032, 8), np.linspace(.04, .09, 9))))
        env = _box(.12)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        controller = Candidate((body,))
        episode = CloudAttempt("T7_in_box", (body,), controller)
        for tick in range(481):
            measured = q.copy()
            if 163 <= tick <= 173:
                measured[6] = -.005
            command = episode.step(tick, cloud, env, measured)
            self.assertTrue(np.all(abs(command - q) <= controller.step_rad + 1e-9))
            q = command
        self.assertTrue(controller.retreat)
        np.testing.assert_allclose(q[:6], controller._vertical(controller.entry_fraction), atol=1e-9)
        np.testing.assert_allclose(q[6:], controller.open, atol=1e-9)

    def test_raised_thumb_descends_to_thin_edge_and_only_reachable_fingers_advance(self):
        tips = np.array([[-.020, 0., .012], [.023, -.011, .009], [.023, .011, .009]])
        cloud = np.array(list(product([-.012, .012], np.linspace(-.020, 0., 24), [.008, .009])))
        axis = np.array([1., 0., 0.])
        move = _edge_correction(tips, cloud, axis, 0.)
        self.assertAlmostEqual(move[0, 2], -.003)
        self.assertLess(move[1, 0], -.002)
        self.assertEqual(move[1, 2], 0.)
        np.testing.assert_array_equal(move[2], np.zeros(3))
        np.testing.assert_array_equal(move, _edge_correction(tips, cloud[::-1], axis, 0.))

    def test_a_missed_edge_reopens_above_the_rim_and_a_carried_edge_remains_held(self):
        body = _calibration()
        env = _box(.12)
        target = np.array(list(product([.401, .439], np.linspace(-.032, .032, 24),
                                       np.linspace(.04, .056, 12))))
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), controller)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        for tick in range(360):
            q = attempt.step(tick, target, env, q)
        held = q.copy()
        for tick in range(360, 385):
            q = attempt.step(tick, target[::-1] + [0., 0., .18], env, q)
        self.assertIsNone(controller.release_tick)
        for tick in range(385, 481):
            previous = q
            q = attempt.step(tick, target, env, q)
            self.assertTrue(np.all(np.abs(q - previous) <= controller.step_rad + 1e-10))
        self.assertIsNotNone(controller.release_tick)
        self.assertGreater(np.linalg.norm(held[6:] - q[6:]), .1)
        np.testing.assert_allclose(q[6:], controller.open, atol=.001)

    def test_low_grasp_sweeps_above_floor_and_raises_unused_fingers_over_the_target(self):
        pads = Candidate((_calibration(),)).pads
        rotation, palm, opened, closed, snug, _ = pads.fit(.028, .012, .074, .009)
        path = np.vstack((np.linspace(opened, closed, 17), np.linspace(closed, snug, 9)))
        tips = np.asarray([pads.geometry(q)[0] for q in path]) @ rotation.T + palm
        self.assertGreater(tips[:, :3, 2].min(), .0088)
        self.assertLess(tips[16, :3, 2].max(), .012)
        self.assertGreater(tips[16:, 3:, 2].min(), .020)
        self.assertLess(tips[16, 0, 0], -.014)
        self.assertGreater(tips[16, 1:3, 0].min(), .014)

    def test_shallow_wall_shift_clears_an_obstacle_and_penalizes_a_low_shelf(self):
        cloud = np.array(list(product([-.016, .016], np.linspace(-.055, .055, 111),
                                      np.linspace(.001, .018, 18))))
        pads = np.array([[-.020, 0., .010], [.020, -.011, .010], [.020, .011, .010]])
        blocker = np.array([[-.020, -.001, .040]])
        shift, _ = _seat_pads(cloud, pads, .110, sweep_m=pads, columns_m=blocker)
        self.assertGreaterEqual(_pad_clearance_m(blocker, pads + shift), .013)
        center, cost = _seat_pads(cloud, pads, .110, sweep_m=pads)
        np.testing.assert_allclose(center, np.zeros(3), atol=1e-9)
        shelf = cloud[cloud[:, 2] < .005]
        _, shelf_cost = _seat_pads(shelf, pads, .110, sweep_m=pads)
        self.assertGreater(shelf_cost, cost + .010)
        reversed_shift, _ = _seat_pads(cloud[::-1], pads, .110, sweep_m=pads, columns_m=blocker)
        np.testing.assert_array_equal(reversed_shift, shift)

    def test_fingers_curl_further_inward_to_hold_a_shallow_sidewall(self):
        pads = Candidate((_calibration(),)).pads

        def inward_m(height_m: float) -> np.ndarray:
            rotation, palm, _, closed, _, _ = pads.fit(.028, height_m, .074, .009)
            tips, pivots, _ = pads.geometry(closed)
            fingers = tips[:3] - pivots[pads.distal[:3]]
            self.assertGreater((tips[:3] @ rotation.T + palm)[:, 2].min(), .008)
            return (fingers @ rotation[0]) * np.array([1., -1., -1.])

        self.assertTrue(np.all(inward_m(.012) > inward_m(.030)))

    def test_closing_pads_delay_lift_without_increasing_peak_speed_or_losing_hold_time(self):
        radius_m = .012
        settled = _settling_delay(.001, radius_m)
        moving = _settling_delay(.008, radius_m)
        self.assertEqual(settled, 0.)
        self.assertEqual(_settling_delay(-.008, radius_m), 0.)
        self.assertGreater(moving, settled)
        shallow = _shallow_grasp(.014, radius_m)
        tall = _shallow_grasp(.060, radius_m)
        ticks = range(481)
        baseline = np.array([_lift_fraction(t) for t in ticks])
        for low, closing in ((tall, moving), (shallow, settled), (shallow, moving)):
            lift = np.array([_lift_fraction(t, low, closing) for t in ticks])
            self.assertLess(lift[270], baseline[270])
            self.assertTrue(np.all(np.diff(lift) >= 0.))
            self.assertLessEqual(np.diff(lift).max(), np.diff(baseline).max())
            np.testing.assert_array_equal(lift[360:], np.ones(121))
        self.assertEqual(_lift_fraction(255, tall, moving), 0.)
        self.assertEqual(_lift_fraction(270, tall, settled), baseline[270])

    def test_lateral_reposition_avoids_an_unsupported_pad_at_a_notch(self):
        cloud = np.array(list(product([-.016, .020], np.linspace(-.044, .044, 89), [.012])))
        cloud = cloud[(cloud[:, 0] < 0.) | (np.abs(cloud[:, 1] - .011) > .009)]
        tips = np.array([[-.020, 0., .012], [.020, -.011, .012], [.020, .011, .012]])
        shift, cost = _seat_pads(cloud, tips, .088)
        _, fixed_cost = _seat_pads(cloud, tips, .040)
        self.assertLess(cost, fixed_cost)
        self.assertGreaterEqual(abs(shift[1]), .008)
        self.assertAlmostEqual(shift[0], .002, delta=.0005)
        self.assertEqual(shift[2], 0.)
        np.testing.assert_array_equal(_seat_pads(cloud[::-1], tips, .088)[0], shift)

    def test_descending_pad_checks_tall_obstacles_even_when_their_tops_are_above_it(self):
        pads = np.array([[.012, .016, .012], [-.012, .016, .012]])
        columns = np.array([[.012, .020, .160], [-.012, .016, .003]])
        self.assertAlmostEqual(_pad_clearance_m(columns, pads), .004)
        self.assertAlmostEqual(_pad_clearance_m(columns[1:], pads), .009)
        self.assertGreater(_pad_clearance_m(columns[:0], pads), .012)

    def test_combined_squeeze_from_stalled_joints_is_limited_without_impeding_release(self):
        jac = np.zeros((3, 6, 3))
        jac[0, :2, 0] = [.080, .060]
        jac[1, 2:4, 0] = [.070, .060]
        jac[2, 4:, 0] = [.075, .060]
        requested = np.array([.04, .04, -.04, -.04, .04, .04])
        axis = np.array([1., 0., 0.])
        actual = _limit_squeeze(jac, axis, requested)
        self.assertAlmostEqual(actual @ jac[0] @ axis, .004)
        self.assertAlmostEqual(actual @ jac[1] @ axis, -.004)
        np.testing.assert_array_equal(actual[4:], requested[4:])
        np.testing.assert_array_equal(_limit_squeeze(jac, axis, requested * .5), requested * .5)

    def test_carry_adds_bounded_opposition_without_increasing_outward_commands(self):
        jac = np.zeros((3, 6, 3))
        jac[0, :2, 0] = [.08, .06]
        jac[1, 2:4, 0] = [.08, .06]
        jac[2, 4:, 0] = [.08, .06]
        requested = np.array([.07, .07, -.07, -.07, .07, .07])
        axis = np.array([1., 0., 0.])
        carry = _limit_squeeze(jac, axis, requested, 1.)
        np.testing.assert_allclose((jac @ axis) @ carry, [.007, -.007, .0098])
        self.assertTrue(np.all(abs(carry) <= abs(requested)))

    def test_proximal_stall_above_floor_preserves_seating_height_and_closure(self):
        body = _calibration()
        controller = Candidate((body,))
        cloud = np.array(list(product([.40, .44], np.linspace(-.03, .03, 12), [.04, .09])))
        env = _box(.12)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        rows = []
        for tick in range(250):
            measured = q.copy()
            if 193 <= tick <= 195:
                measured[10] += .060
            q = controller(CloudFrame(tick, (cloud,), env, measured))
            rows.append(q)
        self.assertGreater(controller.seat_fraction, 0.)
        self.assertFalse(controller.retreat)
        np.testing.assert_allclose(rows[202][:6], rows[194][:6])
        self.assertGreater(np.linalg.norm(rows[249][6:] - rows[202][6:]), .1)

    def test_opposing_pads_advance_independently_when_one_digit_stalls_and_one_misses(self):
        axis = np.array([.8, .6, 0.])
        jac = np.zeros((3, 6, 3))
        for digit in range(3):
            jac[digit, digit * 2] = .05 * axis + [0., 0., .01]
            jac[digit, digit * 2 + 1] = [0., 0., .03]
        trim = np.zeros(6)
        lag = np.array([0., 0., -.042, 0., 0., 0.])
        for _ in range(48):
            trim = _pad_correction(jac, axis, lag, trim, np.array([.008, .008, .03]))
        advance = trim @ jac[0]
        self.assertGreater(advance @ axis, .002)
        self.assertLessEqual(advance @ axis, .003001)
        self.assertLess(abs(advance[2]), .0002)
        np.testing.assert_array_equal(trim[2:], np.zeros(4))
        for _ in range(12):
            trim = _pad_correction(jac, axis, np.zeros(6), trim, np.full(3, .008))
        self.assertLess((trim @ jac[1]) @ axis, -.001)
        self.assertLess((trim @ jac[2]) @ axis, -.001)

    def test_low_profile_contact_height_tracks_target_height_with_a_floor_clearance(self):
        target = np.array(list(product([-.016, .016], np.linspace(-.03, .03, 12), [.0, .012])))
        _, low = _section(target, 0.)
        _, high = _section(target * [1., 1., 2.], 0.)
        self.assertGreaterEqual(low, .009)
        self.assertLess(low, high)

    def test_carry_allowance_covers_a_tilting_long_object_and_ignores_camera_offset(self):
        rod = np.array(list(product([-.057, .057], [-.012, .012], [0., .046])))
        upright = rod[:, [2, 1, 0]]
        reserve_m = _carry_reserve_m(rod)
        self.assertGreater(reserve_m, .015)
        self.assertLess(_carry_reserve_m(upright), reserve_m)
        self.assertAlmostEqual(_carry_reserve_m(rod[::-1] + [.51, -.01, .02]), reserve_m)

    def test_skewed_contact_strips_are_disfavored_independently_of_sampling_order(self):
        flat = np.array(list(product([-.017, .017], np.linspace(-.045, .045, 80))))
        skewed = flat.copy()
        skewed[:, 0] += .55 * skewed[:, 1]
        self.assertLess(_opposition_error(flat, .034), .001)
        self.assertGreater(_opposition_error(skewed, .034), .010)
        self.assertAlmostEqual(_opposition_error(skewed, .034), _opposition_error(skewed[::-1], .034))

    def test_lift_begins_with_a_small_displacement_and_finishes_before_the_hold(self):
        lift_m = .25 * np.array([_lift_fraction(tick) for tick in range(481)])
        self.assertTrue(np.all(np.diff(lift_m) >= 0.))
        self.assertLess(lift_m[260], .003)
        self.assertGreater(lift_m[320], .2)
        np.testing.assert_array_equal(lift_m[360:], np.full(121, .25))

    def test_contact_section_tracks_thick_end_of_a_tapered_shape_and_stays_below_a_low_top(self):
        stem = list(product([-.009, .009], np.linspace(-.080, .010, 12), np.linspace(0., .014, 8)))
        head = list(product([-.018, .018], np.linspace(.010, .055, 32), np.linspace(0., .016, 8)))
        points = np.array(stem + head)
        band, level_m = _section(points, 0.)
        width_m, _, center_m = _patch(band[::-1])
        self.assertLess(level_m, .013)
        self.assertGreater(level_m, .008)
        self.assertGreater(center_m[1], .010)
        self.assertAlmostEqual(width_m, .036, places=5)

    def test_panel_heights_exclude_taller_clutter_and_follow_box_depth(self):
        for depth in (.07, .125):
            target = np.array([[.4, -.02, .04], [.44, .02, .08]])
            box = _Box.observe(_box(depth)[::-1], target)
            floor, rim = _box_levels(_box(depth)[::-1], np.array([.42, 0., .04]))
            np.testing.assert_allclose((box.floor_m, box.rim_m), (floor, rim), atol=1e-6)
            self.assertAlmostEqual(floor, .04, places=5)
            self.assertAlmostEqual(rim, floor + depth, places=5)

    def test_tall_flared_target_uses_local_contact_width_and_distal_link_calibration(self):
        body = _calibration()
        spheres = tuple((f"finger_{digit}_3", (0., 0., -.019), .008) for digit in range(5))
        body = replace(body, link_collision_spheres=spheres)
        foot = list(product([-.019, .019], np.linspace(-.0435, .0435, 16), np.linspace(0., .009, 6)))
        stem = list(product([-.011, .011], np.linspace(-.033, .033, 16), np.linspace(.009, .106, 22)))
        target = np.array(foot + stem) + [.42, 0., .04]
        env = _box(.145)
        episode = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        tree = kinematic_tree_from_embodiment(body)
        order = [body.joint_names.index(name) for name in tree.active_joint_names]
        for tick in range(250):
            q = episode.step(tick, target, env, q)
            if tick in (180, 236, 249):
                frames = tree.link_transforms(q[order], body.base_pose_world)
                tips = np.array([frames[name][:3, :3] @ center + frames[name][:3, 3]
                                 for name, center, _ in spheres[:3]]) - [.42, 0., .04]
                self.assertLess(tips[0, 0] * tips[1, 0], 0., tips)
                self.assertTrue(np.all(np.abs(tips[:, 1]) < .033), tips)
                if tick == 180:
                    self.assertGreater(np.abs(tips[:, 0]).min(), .019, tips)
                else:
                    self.assertTrue(np.all((tips[:, 2] > .025) & (tips[:, 2] < .099)), tips)
                    self.assertLess(np.abs(tips[:, 0]).max(), .019, tips)

    def test_staggered_knuckles_keep_neighboring_digits_in_order_while_reaching_and_closing(self):
        body = _calibration()
        joints = tuple(replace(j, origin_xyz_m=(.065, -.0105, -.055)) if j.name == "finger_1_0" else j
                       for j in body.kinematic_joints)
        body = replace(body, kinematic_joints=joints)
        tree = kinematic_tree_from_embodiment(body)
        order = [body.joint_names.index(name) for name in tree.active_joint_names]
        cloud = np.array(list(product([.40, .44], np.linspace(-.043, .043, 12), np.linspace(.04, .11, 9))))
        env = _box(.12)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        episode = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        for tick in range(251):
            q = episode.step(tick, cloud, env, q)
            if tick % 5 == 0:
                poses = tree.link_transforms(q[order], body.base_pose_world)
                tips = np.array([poses[link][:3, 3] for link in body.fingertip_links[1:]])
                across = poses["finger_4_0"][:3, 3] - poses["finger_1_0"][:3, 3]
                separation = np.diff(tips, axis=0) @ across / np.linalg.norm(across)
                self.assertGreater(separation.min(), .015, (tick, separation))

    def test_stationary_arm_and_hand_bound_the_preshape_tracking_error(self):
        body = _calibration()
        env = _box(.12)
        cloud = np.array(list(product([.38, .46], np.linspace(-.048, .048, 8), np.linspace(.04, .094, 9))))
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        episode = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        for tick in range(203):
            row = episode.step(tick, cloud, env, q)
            self.assertLessEqual(np.max(np.abs(row[:6] - q[:6])), .085001)
            self.assertLessEqual(np.max(np.abs(row[6:] - q[6:])), .065001)

    def test_close_blocker_changes_the_selected_grasp_axis(self):
        body = _calibration()
        edges = np.linspace(-.022, .022, 12)
        top = np.linspace(.04, .098, 12)
        cloud = np.array([*product([-.022, .022], edges, top),
                          *product(edges, [-.022, .022], top)]) + [.42, 0., 0.]
        blocker = np.array(list(product([.459, .46], np.linspace(-.016, .016, 8), np.linspace(.04, .17, 16))))
        env = np.vstack((_box(.12), blocker))
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        episode = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        tree = kinematic_tree_from_embodiment(body)
        order = [body.joint_names.index(name) for name in tree.active_joint_names]
        for tick in range(240):
            q = episode.step(tick, cloud, env, q)
            if tick in (180, 210, 239):
                frames = tree.link_transforms(q[order], body.base_pose_world)
                pads = np.array([frames[tip][:3, 3] for tip in body.fingertip_links[:3]])
                self.assertLess(pads[0, 1] * pads[1, 1], 0., pads)
                self.assertGreater(np.linalg.norm(pads[:, None] - blocker, axis=2).min(), .010)

    def test_shuffled_partial_surfaces_replay_a_rate_limited_vertical_lift_with_a_stable_hold(self):
        body = _calibration()
        cloud = np.array(list(product([.40, .44], np.linspace(-.032, .032, 8), np.linspace(.04, .09, 9))))
        env = _box(.10)
        q = np.r_[0., -.9, 1.5, 0., -.6, 0., np.zeros(20)]
        initial = q.copy()
        controller = Candidate((body,))
        episode = CloudAttempt("T7_in_box", (body,), controller)
        path = []
        for tick in range(481):
            sky = max(0., min(1., (tick - 251) / 95.))
            mask = cloud + [0., 0., .167 * sky**2 * (3. - 2. * sky)]
            stride = -1 if tick % 2 else 1
            q = episode.step(tick, mask[::stride], env[::stride], q)
            path.append(q)
        path = np.array(path)
        np.testing.assert_array_equal(path[0], np.clip(initial, *controller.safe_rad))
        self.assertLessEqual(abs(np.diff(path[:, :6], axis=0)).max() * 120., 2.800001)
        self.assertLessEqual(abs(np.diff(path[:, 6:], axis=0)).max() * 120., 4.000001)
        self.assertGreater(np.linalg.norm(path[245, 6:] - path[202, 6:]), .1)
        chain = arm_hand_chain_from_embodiment(body)
        palm, _ = forward_kinematics(chain, path[:, :6], body.base_pose_world)
        self.assertGreater(palm[360:, 2].min() - palm[245, 2], .12)
        self.assertGreater(palm[360:, 2].min() - palm[112, 2], .005)
        self.assertLess(np.abs(palm[245:, :2] - palm[245, :2]).max(), .004)
        self.assertLess(np.ptp(path[360:], axis=0).max(), 1e-6)
        tree = kinematic_tree_from_embodiment(body)
        order = [body.joint_names.index(name) for name in tree.active_joint_names]
        def aperture_m(tick: int) -> float:
            frames = tree.link_transforms(path[tick, order], body.base_pose_world)
            thumb, index, middle = [frames[tip][:3, 3] for tip in body.fingertip_links[:3]]
            return float(np.linalg.norm(thumb - (index + middle) / 2.))

        self.assertGreater(aperture_m(202) - aperture_m(233), .018)
        self.assertGreater(aperture_m(233) - aperture_m(260), .002)
        self.assertLessEqual(aperture_m(480), aperture_m(260) + .0005)
        contacts = tree.link_transforms(path[245, order], body.base_pose_world)
        pads = np.array([contacts[tip][:3, 3] for tip in body.fingertip_links[:3]])
        self.assertLess((pads[0, 0] - .42) * (pads[1, 0] - .42), 0.)
        self.assertLess(np.linalg.norm(pads[0, 1:] - pads[1:, 1:].mean(0)), .004)
        pivots = np.array([contacts[f"finger_{i}_3"][:3, 3] for i in range(3)])
        self.assertTrue(np.all((pads[:, 0] - .42) * (pads[:, 0] - pivots[:, 0]) < 0.), pads)
        self.assertTrue(np.all((pads[:, 2] > .049) & (pads[:, 2] < .09)), pads)
        self.assertLess(np.max(np.abs(pads[:, 0] - .42)), .031)
        stalled = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        for tick in range(245):
            measured = path[max(0, min(tick - 1, 202))]
            row = stalled.step(tick, cloud[::-1], env[::-1], measured)
            if tick <= 202:
                np.testing.assert_allclose(row, path[tick], atol=1e-10)
            else:
                self.assertLessEqual(np.max(np.abs(row[6:] - measured[6:])), .045001)

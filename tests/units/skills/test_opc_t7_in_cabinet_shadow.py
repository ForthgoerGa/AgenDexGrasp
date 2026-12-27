import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from skills import CloudAttempt, CloudFrame
from skills import opc_t7_in_cabinet_shadow as cabinet


def _panel(lower: tuple, upper: tuple, axis: int, count: int = 21) -> np.ndarray:
    samples = [np.linspace(a, b, 1 if i == axis else count)
               for i, (a, b) in enumerate(zip(lower, upper))]
    return np.asarray(list(product(*samples)))


def _cabinet() -> np.ndarray:
    low, high = (.34, -.23, .025), (.62, .23, .3)
    panels = [_panel(low, high, axis) for axis in (1, 2)]
    for axis in (0, 1, 2):
        lower = list(low)
        lower[axis] = high[axis]
        panels.append(_panel(tuple(lower), high, axis))
    table = _panel((-.2, -.4, 0.), (.72, .4, 0.), 2, 31)
    return np.vstack([*panels, table])


def _hand() -> EmbodimentPublicSpec:
    zero = (0., 0., 0.)
    x, y, z = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)
    joints = []
    spheres = []
    parent = "base"
    for i, axis in enumerate((z, y, x, y, x, y, z)):
        link = "palm" if i == 6 else f"arm{i}"
        origin = (0., 0., .24) if not i else (.125 if i <= 4 else .04, 0., 0.)
        joints.append(KinematicJointSpec(link, parent, link, "revolute", origin, zero, axis, (-3., 3.)))
        spheres.append((link, zero, .022))
        parent = link
    tips = []
    for i, digit in enumerate(("FF", "MF", "RF", "LF", "TH")):
        parent = "palm"
        for j in range(5 if i >= 3 else 4, 0, -1):
            name = f"rh_{digit}J{j}"
            origin = (0., 0., .022)
            if parent == "palm":
                origin = (.034, -.048, .025) if i == 4 else (0., .022 * (i - 1.5), .065)
            joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero,
                                             x if j >= 4 else y, (-.4, .4) if j >= 4 else (0., 1.5)))
            spheres.append((name, zero, .008))
            parent = name
        tip = f"{digit}tip"
        joints.append(KinematicJointSpec(tip, parent, tip, "fixed", (0., 0., .022), zero))
        tips.append(tip)
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec(
        "shadow", "right", Pose7D(zero, (1., 0., 0., 0.)), tuple(j.name for j in active),
        tuple(j.limits_rad for j in active), "palm", tuple(tips), 7, 22, tuple(joints), tuple(spheres)
    )


class TestCabinetShadow(unittest.TestCase):
    def setUp(self) -> None:
        self.target = np.tile(list(product((.453, .522), (-.021, .021), (.025, .074))), (8, 1))
        self.env = _cabinet()

    def test_interior_faces_and_separate_obstacles_survive_shuffling_and_translation(self) -> None:
        block = _panel((.39, -.035, .084), (.444, .035, .084), 2)
        env = np.vstack((block, self.env, block + [0., .13, 0.]))
        offset = np.array([.3, -.135, .14])
        rng = np.random.default_rng(620)
        for shift in (np.zeros(3), offset):
            box, panels, obstacles, table = cabinet._scene(rng.permutation(env) + shift, self.target + shift)
            np.testing.assert_allclose(box[0], np.array([.34, -.23, .025]) + shift, atol=.001)
            np.testing.assert_allclose(box[1], np.array([.62, .23, .30]) + shift, atol=.001)
            self.assertEqual(len(obstacles), 2)
            self.assertEqual(len(panels), 5)
            self.assertAlmostEqual(table, shift[2])

    def test_contact_band_and_exit_lane_follow_observed_geometry(self) -> None:
        block = _panel((.39, -.035, .12), (.44, .035, .12), 2)
        frame = CloudFrame(0, (self.target,), np.vstack((block, self.env)), np.zeros(29))
        model = cabinet._Model(_hand(), frame)
        rise, lane = model.exit_lane()
        self.assertTrue(rise > .095 or abs(lane) > .056)
        center = cabinet.contact_band(model.points, model.axes)
        width, shift = cabinet.cross_section(model.points, model.axes[1], center)
        self.assertAlmostEqual(width, .042)
        np.testing.assert_allclose(shift, 0., atol=1e-6)

    def test_absolute_commands_obey_slew_and_hold_over_full_attempt(self) -> None:
        body = _hand()
        candidate = cabinet.Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), candidate)
        q = np.zeros(29)
        q[:7] = [0., -1.12, 0., 1.8, 0., .86, 0.]
        rows = [q.copy()]
        for tick in range(481):
            cmd = attempt.step(tick, self.target[::-1], self.env, q)
            rows.append(cmd)
            q = q + .4 * (cmd - q)
        self.assertIsNone(candidate.extraction)
        self.assertTrue(np.all(np.abs(np.diff(rows, axis=0)) <= candidate.rate + 1e-9))
        self.assertGreater(np.ptp(rows, axis=0)[:7].max(), .2)
        self.assertGreater(np.ptp(rows, axis=0)[7:].max(), .1)
        np.testing.assert_allclose(np.ptp(rows[-126:], axis=0), 0., atol=1e-8)
        q_arm = np.array([rows[candidate.close + 1], rows[-1]])[:, :body.arm_dof]
        position, rotation = candidate.model.arm_fk(q_arm)[:2]
        payload = (self.target - position[0]) @ rotation[0] @ rotation[1].T + position[1]
        self.assertLess(payload[:, 0].max(), .34)
        self.assertGreater(payload[:, 2].min() - self.target[:, 2].min(), .05)

    def test_stalled_arm_relaxes_and_a_brief_obstruction_resumes_before_hold(self) -> None:
        body = _hand()
        q = np.zeros(29)
        q[:7] = [0., -1.12, 0., 1.8, 0., .86, 0.]
        candidate = cabinet.Candidate((body,))
        candidate(CloudFrame(0, (self.target,), self.env, q))
        paused = deepcopy(candidate)
        blocked = []
        for tick in range(1, 129):
            blocked.append(candidate(CloudFrame(tick, (self.target,), self.env, q)))
        self.assertLess(np.max(np.abs(np.asarray(blocked)[:, :7] - q[:7])), .18)
        low, high = np.array(body.joint_limits_rad).T
        np.testing.assert_allclose(blocked[-1], np.clip(q, low + 2e-4, high - 2e-4), atol=1e-8)
        gap = cabinet._clearance(paused.model, paused.rows[25:paused.close])
        self.assertGreater(gap[:, 2].min(), 0.)
        self.assertGreater(gap[:, 0].min(), 0.)
        peak_rad = 0.
        for tick in range(1, 360):
            cmd = paused(CloudFrame(tick, (self.target,), self.env, q))
            peak_rad = max(peak_rad, np.max(abs(cmd[:7] - q[:7])))
            if tick < 35 or tick > 50:
                q += .4 * (cmd - q)
        self.assertLess(peak_rad, .18)
        np.testing.assert_allclose(q[:7], paused.rows[-1, :7], atol=.025)

    def test_raised_ridge_pinches_across_the_short_faces_above_the_flange(self) -> None:
        shelf = np.array([.34, -.23, .025]), np.array([.62, .23, .3])
        flange = _panel((-.05, -.035, .015), (.05, .012, .015), 2)
        ridge = np.array(list(product(np.linspace(-.04, .04, 33), (-.010, .010),
                                      np.linspace(.015, .053, 17))))
        angle = .35
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        points = np.vstack((flange, ridge)) @ axes + [.48, 0., .025]
        for cloud in (points, points[::-1]):
            center, width = cabinet._ridge_pinch(cloud, axes, shelf)
            self.assertAlmostEqual(width, .020)
            np.testing.assert_allclose(center[:2], [.48, 0.], atol=1e-6)
            self.assertGreater(center[2], .025 + .015 + .011)
            self.assertLess(center[2], .025 + .053 - .009)
        blocked = points + [0., .21, 0.]
        self.assertIsNone(cabinet._ridge_pinch(blocked, axes, shelf))
        self.assertIsNone(cabinet._ridge_pinch(ridge, np.eye(3), shelf))
        broken = points[np.abs((points - [.48, 0., .025]) @ axes[0]) > .018]
        self.assertIsNone(cabinet._ridge_pinch(broken, axes, shelf))

    def test_tall_straight_walls_leave_room_for_upper_fingers(self) -> None:
        target = np.array(list(product((.455, .515), (-.024, .024),
                                       np.linspace(.025, .145, 35))))
        model = cabinet._Model(_hand(), CloudFrame(0, (target,), self.env, np.zeros(29)))
        center, _ = cabinet._lateral_band(model)
        self.assertGreater(center[2] - target[:, 2].min(), .06)
        self.assertGreater(target[:, 2].max() - center[2], .025)

    def test_low_pinch_prefers_short_side_unless_a_panel_blocks_the_pad(self) -> None:
        surface = np.array(list(product((-.021, .021), np.linspace(-.052, .052, 50), (.0, .019))))
        shelf = np.array([.34, -.23, .025]), np.array([.62, .23, .3])
        for angle in (0., .37, 1.4):
            c, s = np.cos(angle), np.sin(angle)
            basis = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
            points = surface @ basis + [.48, 0., .025]
            center, axis, width = cabinet._low_pinch(points, basis, points.mean(0), shelf)
            self.assertEqual(axis, 0)
            self.assertAlmostEqual(width, .042)
            self.assertGreaterEqual(center[2], .033)
            self.assertLess(center[2], .044)
        blocked = surface + [.595, 0., .025]
        _, axis, _ = cabinet._low_pinch(blocked, np.eye(3), blocked.mean(0), shelf)
        self.assertEqual(axis, 1)

    def test_shallow_pinch_prefers_a_reachable_span_despite_a_flatter_end_wall(self) -> None:
        wall = np.array(list(product(np.linspace(-.05, .05, 61), (-.020, .020),
                                     np.linspace(0., .032, 17))))
        wall[:, 1] *= 1. + 12. * wall[:, 2]
        ends = np.array(list(product((-.05, .05), np.linspace(-.020, .020, 31),
                                     np.linspace(0., .032, 17))))
        shelf = np.array([.34, -.23, .025]), np.array([.62, .23, .3])
        surface = np.vstack((wall, ends)) + [.48, 0., .025]
        for points in (surface, surface[::-1]):
            center, axis, width_m = cabinet._low_pinch(points, np.eye(3), surface.mean(0), shelf)
            self.assertEqual(axis, 1)
            self.assertLess(width_m, .055)
            self.assertLess(abs(center[1]), .001)

    def test_vertical_descent_includes_an_overhang_but_excludes_the_lower_flange(self) -> None:
        center = np.array([.45, .01, .045])
        axis = np.array([1., 0., 0.])
        wall = np.array(list(product((-.020, .020), (-.0105, 0., .0105), (0.,))))
        overhang = np.array([.031, .0105, .014])
        flange = np.array([-.050, 0., -.015])
        points = np.vstack((wall, overhang, flange)) + center
        np.testing.assert_allclose(cabinet._pad_envelope(points, center, axis), .031)
        room_m = cabinet._opening_room(points, center, axis, .04)
        np.testing.assert_allclose(room_m, [.040, .051])
        np.testing.assert_allclose(cabinet._opening_room(points[::-1], center, -axis, .04), room_m[::-1])

    def test_shallow_pinch_settles_before_lift_at_fixed_wrist(self) -> None:
        path = np.zeros((10, 9))
        path[-5:, 7:] = [.6, .2]
        path[-4:, 2] = .25
        limits = np.tile([-1., 1.], (9, 1))
        rows, close = cabinet._timeline(cabinet._seat(path, limits), np.full(9, .025), seat=True)
        seated = np.flatnonzero(rows[:, 7] >= .60)[0]
        self.assertGreater(close - seated, 6)
        self.assertLess(rows[seated, 2], .001)
        self.assertTrue(np.all(np.diff(rows[seated:close, 7]) >= -1e-8))
        self.assertGreater(rows[-1, 2], .2)

    def test_route_scoring_reserves_arm_tracking_time_for_extraction(self) -> None:
        model = cabinet._Model(_hand(), CloudFrame(0, (self.target,), self.env, np.zeros(29)))
        paths = np.zeros((3, 10, 29))
        paths[:, 1:, 0] = 1.5
        paths[:, 2:, 1] = 1.5
        paths[:, 3:, 2] = 1.5
        paths[1, 4:, 3] = 1.5
        paths[2, 3:, 3] = 1.5
        direct, delayed, concurrent = cabinet._travel_cost(model, paths)
        self.assertAlmostEqual(direct, concurrent)
        self.assertGreater(delayed - direct, direct)

    def test_entry_correction_clears_panel_without_changing_endpoints_or_finger_motion(self) -> None:
        start = np.r_[[-1.133, -.781, .774, 2.184, -1.793, 1.106, 1.514], np.full(22, .2)]
        finish = np.r_[[.226, -.703, -1.288, .637, -1.128, 2.148, 1.299], np.full(22, .2)]
        model = cabinet._Model(_hand(), CloudFrame(0, (self.target,), self.env, start))
        rows = np.linspace(start, finish, 180)
        self.assertLess(cabinet._clearance(model, rows)[:, 0].min(), -.010)
        cabinet._clear_entry(model, rows)
        np.testing.assert_array_equal(rows[[0, -1]], np.stack((start, finish)))
        np.testing.assert_array_equal(rows[:, 7:], .2)
        self.assertTrue(np.all(abs(np.diff(rows, axis=0)) <= model.rate + 1e-12))
        self.assertGreater(cabinet._clearance(model, rows).min(), .002)

    def test_pressure_closes_the_gap_between_opposing_pads_with_bounded_joint_offsets(self) -> None:
        start = np.r_[[0., -1.12, 0., 1.8, 0., .86, 0.], np.zeros(22)]
        model = cabinet._Model(_hand(), CloudFrame(0, (self.target,), self.env, start))
        q = cabinet._plan(model)[-5]
        delta = cabinet._opposed_pressure(model, q)
        self.assertLessEqual(np.max(abs(delta)), .085)
        _, rotation = model.arm_fk(q[None, :model.n])[:2]
        hand = np.stack((q[model.n:], q[model.n:] + delta))
        pads = model.hand(hand, np.repeat(rotation, 2, axis=0))[0][:, model.pads]
        gap = np.linalg.norm(pads - pads[:, model.opposing, None], axis=2)
        self.assertGreaterEqual(np.count_nonzero(gap[0] - gap[1] > .003), 2)


    def test_extra_closure_requires_downward_slip_and_available_finger_travel(self) -> None:
        self.assertEqual(cabinet._slip_response(.008, .05, False), 0.)
        self.assertEqual(cabinet._slip_response(-.008, .05, True), 0.)
        self.assertEqual(cabinet._slip_response(.001, .05, True), 0.)
        self.assertEqual(cabinet._slip_response(.008, .21, True), 0.)
        free = cabinet._slip_response(.008, .05, True)
        resisted = cabinet._slip_response(.008, .16, True)
        self.assertEqual(free, 1.)
        self.assertGreater(resisted, 0.)
        self.assertLess(resisted, free)

    def test_horizontal_withdrawal_tracks_the_payload_between_arm_waypoints(self) -> None:
        q = np.zeros(29)
        q[:7] = [0., -1.12, 0., 1.8, 0., .86, 0.]
        env = self.env * [1.2, 1., 1.5]
        model = cabinet._Model(_hand(), CloudFrame(0, (self.target + [0., 0., .0125],), env, q))
        knots = np.tile(q, (3, 1))
        local = np.array([.01, 0., .04])
        rotation = model.arm_fk(knots[:, :7])[1]
        goal = np.array([[.52, 0., .19], [.41, 0., .19], [.30, 0., .19]])
        knots[:, :7] = model.solve(knots[:, :7], goal, rotation, np.tile(local, (3, 1)), 36)
        rows = cabinet._straighten(model, knots, local)
        pos, rot = model.arm_fk(rows[:, :7])[:2]
        carried = pos + rot @ local
        self.assertGreater(len(rows), len(knots))
        np.testing.assert_array_equal(rows[[0, -1]], knots[[0, -1]])
        np.testing.assert_array_equal(rows[:, 7:], 0.)
        self.assertTrue(np.all(np.diff(carried[:, 0]) < 0.))
        self.assertLess(np.ptp(carried[:, 2]), .001)
        self.assertGreater(cabinet._clearance(model, rows).min(), .005)

    def test_thin_payload_clears_the_shelf_before_the_high_lift(self) -> None:
        target = np.array(list(product((.453, .522), np.linspace(-.021, .021, 25),
                                       np.linspace(.025, .042, 5))))
        q = np.zeros(29)
        q[:7] = [0., -1.12, 0., 1.8, 0., .86, 0.]
        model = cabinet._Model(_hand(), CloudFrame(0, (target,), self.env, q))
        path = cabinet._plan(model)
        rows, close = cabinet._timeline(path, model.rate, seat=True)
        position, rotation = model.arm_fk(rows[close:, :model.n])[:2]
        local = (target - position[0]) @ rotation[0]
        swept = local @ rotation.transpose(0, 2, 1) + position[:, None]
        inside = swept[:, :, 0].max(1) >= model.box[0][0]
        rise_m = swept[:, :, 2].mean(1) - target[:, 2].mean()
        self.assertTrue(inside[0])
        self.assertFalse(inside[-1])
        self.assertGreater(rise_m[inside].max(), .015)
        self.assertLess(rise_m[inside].max(), .060)
        self.assertGreater(rise_m[-1], .100)
        self.assertGreater(cabinet._clearance(model, rows[close:])[:, 2].min(), 0.)

    def test_thin_pad_fit_respects_shelf_support_on_both_sides(self) -> None:
        target = np.array(list(product((.453, .522), np.linspace(-.021, .021, 25),
                                       np.linspace(.025, .038, 5))))
        model = cabinet._Model(_hand(), CloudFrame(0, (target,), self.env, np.zeros(29)))
        pos, rot, opened, closed, quality, center = cabinet._fit(model, model.points, model.axes)
        best = int(quality.argmin())
        fingers = np.linspace(opened[best], closed[best], 9)
        rotation = np.broadcast_to(rot[best], (len(fingers), 3, 3))
        pads = model.hand(fingers, rotation, derivatives=False)[0][:, model.pads] + pos[best]
        floor_m = model.box[0][2]
        self.assertGreater(center[2] - floor_m, .009)
        self.assertGreater(pads[:, :, 2].min() - floor_m, .007)
        self.assertLess(np.median(np.sort(pads[-1, :, 2])[:3]) - floor_m, .014)

    def test_roof_check_includes_finger_motion_while_arm_tracks_earlier_pose(self) -> None:
        model = cabinet._Model(_hand(), CloudFrame(0, (self.target,), self.env, np.zeros(29)))
        rows = np.zeros((8, 29))
        rows[1:, 1] = .48
        rows[1:, 8:11] = .8
        xyz, radii, _, _ = cabinet._spheres(model, rows)
        delayed = rows[1].copy()
        delayed[:7] = rows[0, :7]
        combined, _, _, _ = cabinet._spheres(model, delayed[None])
        distance = np.linalg.norm(combined[0, :, None] - xyz[[0, 1], None], axis=3)
        clearance_m = (distance - radii).min((0, 2))
        point = combined[0, clearance_m.argmax()]
        model.panels[-1] = point - .002, point + .002
        self.assertGreater(clearance_m.max(), .003)
        self.assertLess(cabinet._roof_gap(model, rows), -.005)

    def test_pad_envelope_separates_opposite_edges_and_excludes_a_low_flange(self) -> None:
        center = np.array([.45, .01, .018])
        axis = np.array([1., 0., 0.])
        strip = np.array(list(product((-.012, .008), (-.0105, 0., .0105), (-.004, 0., .004))))
        strip[strip[:, 0] > 0., 0] += strip[strip[:, 0] > 0., 1] * .20
        flange = np.array(list(product((-.038, .038), (-.0105, 0., .0105), (-.014,))))
        points = np.vstack([strip, flange]) + center
        edges = cabinet._pad_envelope(points, center, axis)
        np.testing.assert_allclose(edges[:, 0], .023, atol=1e-8)
        np.testing.assert_allclose(edges[:, 1], [.019, .0211, .0169], atol=1e-8)
        np.testing.assert_array_equal(edges, cabinet._pad_envelope(points[::-1], center, axis))
        np.testing.assert_allclose(edges, cabinet._pad_envelope(points, center, -axis)[[0, 2, 1], ::-1])

    def test_submerged_target_outlier_does_not_turn_the_shelf_into_clutter(self) -> None:
        target = self.target.copy()
        target[0, 2] -= .006
        bounds, _, obstacles, table = cabinet._scene(self.env, target)
        self.assertAlmostEqual(bounds[0][2], .025)
        self.assertEqual(obstacles, [])
        self.assertEqual(table, 0.)

    def test_edge_loss_prefers_a_full_side_to_a_shallow_lip_or_missing_corner(self) -> None:
        strip = np.array(list(product((-.025, .025), np.linspace(-.017, .017, 33),
                                      np.linspace(-.008, .008, 9))))
        x, y = np.eye(3)[:2]
        center = np.zeros(3)
        full = cabinet._edge_loss(strip, x, y, center, .05)
        lip = strip[(strip[:, 0] < 0) | (strip[:, 2] > .003)]
        notch = strip[(strip[:, 0] < 0) | (strip[:, 1] <= .002)]
        self.assertLess(full, cabinet._edge_loss(lip, x, y, center, .05))
        self.assertLess(full, cabinet._edge_loss(notch, x, y, center, .05))

    def test_loaded_withdrawal_recovers_delay_without_running_past_real_time(self) -> None:
        phase = 234.
        for tick in range(280, 360):
            phase = cabinet._advance(phase, tick, 200, .31, True)
            self.assertLessEqual(phase, tick)
        self.assertGreater(phase, 335.)
        self.assertEqual(cabinet._advance(234., 280, 200, 1., True), 234.)
        self.assertEqual(cabinet._advance(234., 280, 200, .31, False), 235.)

    def test_exit_correction_uses_rear_corner_and_rejects_unnecessary_motion(self) -> None:
        body = _hand()
        q = np.zeros(29)
        q[:7] = [0., -1.12, 0., 1.8, 0., .86, 0.]
        model = cabinet._Model(body, CloudFrame(0, (self.target,), self.env, q))
        outside = self.target + [-.29, 0., .11]
        np.testing.assert_array_equal(cabinet._exit_extension(model, q, q, outside), 0.)
        partly_inside = self.target + [-.173, 0., .11]
        extra = cabinet._exit_extension(model, q, q, partly_inside)
        pos, rot = model.arm_fk(np.stack([q[:7], q[:7] + extra]))[:2]
        carried = (partly_inside - pos[0]) @ rot[0] @ rot[1].T + pos[1]
        self.assertLess(carried[:, 0].max(), model.box[0][0] - .025)
        self.assertLess(abs(pos[1, 2] - pos[0, 2]), .003)

    def test_missing_cabinet_panels_do_not_make_the_table_edge_a_withdrawal_goal(self) -> None:
        table = _panel((-.45, -.5, 0.), (.90, .5, 0.), 2, 55)
        box, _, obstacles, table_m = cabinet._scene(table, self.target)
        reach = self.target[:, 0].max() - box[0][0]
        self.assertGreater(reach, .15)
        self.assertLess(reach, .32)
        self.assertAlmostEqual(box[0][2], self.target[:, 2].min())
        self.assertEqual(table_m, 0.)
        self.assertEqual(obstacles, [])

    def test_thin_profile_places_pads_below_the_upper_edge(self) -> None:
        profile = np.array(list(product((-.028, .028), np.linspace(-.06, .06, 50), (.0, .013))))
        shelf = np.array([.32, -.23, .015]), np.array([.71, .23, .3])
        points = profile + [.54, .025, .015]
        center, _, _ = cabinet._low_pinch(points, np.eye(3), points.mean(0), shelf)
        self.assertGreaterEqual(center[2] - .015, .005)
        self.assertLessEqual(center[2] - .015, .007)

    def test_table_points_outside_opening_do_not_shift_front_edge(self) -> None:
        rng = np.random.default_rng(175)
        panels = np.repeat(self.env, 5, axis=0)
        points = panels + rng.normal(0., .0005, size=panels.shape)
        points = np.vstack([points, np.tile([-.1, .23, 0.], (16, 1))])
        box, _, obstacles, _ = cabinet._scene(points, self.target)
        np.testing.assert_allclose(box[0], [.34, -.23, .025], atol=.003)
        self.assertEqual(obstacles, [])

    def test_lateral_band_tracks_translated_support_under_submerged_target_and_reversal(self) -> None:
        target = np.random.default_rng(42).uniform([.40, -.03, .0], [.49, .03, .105], (2048, 3))
        q = np.zeros(29)
        centers = []
        for shift in (np.zeros(3), np.array([.03, -.05, .011])):
            frame = CloudFrame(0, (target[::-1] + shift,), self.env[::-1] + shift, q)
            model = cabinet._Model(_hand(), frame)
            center, width = cabinet._lateral_band(model)
            centers.append(center - shift)
            self.assertAlmostEqual(model.box[0][2] - shift[2], .025)
            self.assertAlmostEqual(center[2] - shift[2], .057, delta=.001)
            self.assertGreater(width, .05)
        np.testing.assert_allclose(centers[0], centers[1], atol=1e-8)

    def test_nonfinite_goals_hold_only_the_invalid_joints_and_preserve_slew(self) -> None:
        limits = np.tile([-1., 1.], (6, 1))
        previous = np.array([-.4, .1, .8, -.99, .99, -1.])
        target = np.array([np.nan, -np.inf, np.inf, -2., 2., .5])
        rate = np.full(6, .02)
        result = cabinet._bounded_step(previous, target, rate, limits)
        np.testing.assert_allclose(result, [-.4, .1, .8, -.9998, .9998, -.98])
        self.assertTrue(np.all(abs(result - previous) <= rate + 1e-12))

    def test_retries_change_depth_and_height_after_the_original_shadow_grasp(self) -> None:
        body = _hand()
        q = np.r_[0., -1.12, 0., 1.8, 0., .86, 0., np.zeros(22)]
        frame = CloudFrame(0, (self.target,), self.env, q)
        centers = []
        seats = []
        for index in (1, 2):
            candidate = cabinet.Candidate((body,))
            self.assertIsNone(candidate.begin_retry(index))
            candidate(frame)
            centers.append(candidate.extraction.center)
            seats.append(candidate.extraction.seat)
        self.assertGreater(centers[0][0], centers[1][0])
        self.assertLess(centers[0][2], centers[1][2])
        self.assertGreater(np.max(abs(seats[0] - seats[1])), .01)

    def test_rotating_the_short_axis_changes_the_approach_only_beyond_pad_clearance(self) -> None:
        points = self.target
        self.assertFalse(cabinet._prefer_pinch(points, .009))
        sideways = points[:, [1, 0, 2]]
        self.assertTrue(cabinet._prefer_pinch(sideways, .009))
        self.assertTrue(cabinet._prefer_pinch(sideways[::-1] + [.25, -.20, .02], .009))
        self.assertFalse(cabinet._prefer_pinch(sideways, .016))

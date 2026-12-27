import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import arm_hand_chain_from_embodiment, default_xarm7_xhand_chain, forward_kinematics
from skills import CloudAttempt, CloudFrame
from skills.opc_t7_in_box_xhand import (
    Candidate, _Approach, _Box, _Hand, _Pinch, _Shape, _clearance_reserve, _nearby_grasps, _opposed_gap,
    _edge_support, _grip_deficit, _needs_support, _purchase, _retime, _rim_crossing, _rim_inset, _sections, _shape, _shorten_wrist, _tilt_risk, _upright,
)


def _body() -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain()
    edges = []
    parent = "base"
    for i, name in enumerate(chain.arm_joint_names):
        child = f"arm{i}"
        edges.append(KinematicJointSpec(name, parent, child, "revolute", chain.origins[i],
                                        (0., 0., 0.), chain.axes[i], (-3.1, 3.1), 3.14))
        parent = child
    edges.append(KinematicJointSpec("mount", parent, "palm", "fixed", chain.palm_offset, (0., 0., 0.)))
    tips = []
    actuators = iter(chain.hand_joint_names)
    for digit, y in enumerate((.021, .03, .01, -.01, -.03)):
        sign = 1. if digit == 0 else -1.
        offset = (sign * .052, y, .05)
        parent = "palm"
        if digit in (0, 1):
            edges.append(KinematicJointSpec(next(actuators), parent, f"spread{digit}", "revolute",
                                            offset, (0., 0., 0.), (0., 0., 1.), (-.45, .45), 5.))
            parent = f"spread{digit}"
            offset = (0., 0., 0.)
        for link in range(2):
            name = next(actuators)
            edges.append(KinematicJointSpec(name, parent, name, "revolute", offset,
                                            (0., 0., 0.), (0., -sign, 0.), (0., 1.5), 5.))
            parent = name
            offset = (0., 0., .046)
        tips.append(f"tip{digit}")
        edges.append(KinematicJointSpec(f"pad{digit}", parent, tips[-1], "fixed", offset, (0., 0., 0.)))
    limits = tuple(edge.limits_rad for edge in edges if edge.joint_type != "fixed")
    return EmbodimentPublicSpec("xhand", "right", Pose7D((-.42, 0., 0.), (1., 0., 0., 0.)),
                                 chain.joint_names, limits, "palm", tuple(tips), 7, 12, tuple(edges),
                                 (("palm", (0., 0., 0.), .028),))


def _scene() -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(-.16, .16, 21), np.linspace(-.16, .16, 21))
    x, y = u.ravel(), v.ravel()
    z = .02 + (y + .16) * .625
    panels = [np.column_stack((x, y, np.full_like(x, .02)))]
    for side in (-.16, .16):
        panels.append(np.column_stack((x, np.full_like(x, side), z)))
        panels.append(np.column_stack((np.full_like(x, side), x, z)))
    target = np.column_stack((.15 * x, .20 * y, .02 + (x + .16) * .16))
    return np.vstack([target, target[::-1] * (1., 1., -1.) + (0., 0., .0912)]), np.vstack(panels)


class TestBoxXHand(unittest.TestCase):
    def test_descending_pad_needs_room_at_projected_rim_crossing(self):
        box = _Box(np.zeros(2), np.full(2, .30), 0., .18, np.empty((0, 3)))
        pads = np.array([[-.010, .15, .196], [.15, .15, .196]])
        self.assertTrue(_rim_crossing(box, pads - [.001, 0., -.002], pads))
        self.assertFalse(_rim_crossing(box, pads - [.003, 0., -.002], pads))
        self.assertFalse(_rim_crossing(box, pads - [0., 0., .002], pads))
        self.assertFalse(_rim_crossing(box, pads, pads))

    def test_upright_clearance_depends_on_aspect_ratio_and_gravity(self) -> None:
        rod = np.array([[-.012, -.014, 0.], [.012, .014, .114]])
        self.assertTrue(_upright(rod))
        self.assertTrue(_upright(rod[::-1] * .6 + [.41, .08, .02]))
        self.assertFalse(_upright(rod[:, [2, 1, 0]]))
        self.assertFalse(_upright(rod * [1., 1., .25]))

    def test_near_wall_uses_parallel_axis_and_corner_draws_toward_both_open_sides(self):
        target, env = _scene()
        box = _Box.observe(env, target)
        side = _Approach.observe(target + [.10, 0., 0.], box.lower_m, box.upper_m, box.floor_m)
        np.testing.assert_array_equal(side.parallel(np.eye(2)), [False, True])
        np.testing.assert_allclose(side.inward, [-1., 0.])
        corner = _Approach.observe(target + [.10, -.10, 0.], box.lower_m, box.upper_m, box.floor_m)
        self.assertTrue(corner.scoop)
        self.assertLess(corner.inward[0], 0.)
        self.assertGreater(corner.inward[1], 0.)

    def test_spare_wall_clearance_allows_a_pinch_across_the_short_axis(self):
        target, env = _scene()
        box = _Box.observe(env, target)
        target[:, 0] += box.upper_m[0] - target[:, 0].max() - .040
        self.assertTrue(_Approach.for_pinch(target, box).parallel(np.eye(2)).all())
        target[:, 0] += .025
        np.testing.assert_array_equal(_Approach.for_pinch(target, box).parallel(np.eye(2)), [False, True])

    def test_invalid_measured_flexion_cannot_escape_output_inset_on_hold_or_retry(self):
        body = _body()
        lower, upper = np.array(body.joint_limits_rad).T
        q = np.where(np.arange(len(lower)) % 2, lower - .021, upper + .021)
        controller = Candidate((body,))
        target, _ = _scene()
        controller.begin_retry(1)
        for tick in (0, 160, 479, 480):
            result = controller(CloudFrame(tick, (target,), np.empty((0, 3)), q))
            self.assertTrue(np.all(result >= lower + 2.e-4))
            self.assertTrue(np.all(result <= upper - 2.e-4))

    def test_rim_deflection_reverses_descent_but_shallow_contact_allows_lift(self):
        target, env = _scene()
        for trigger in (100, 160):
            controller = Candidate((_body(),))
            q = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
            for tick in range(481):
                measured = q.copy()
                if tick == trigger:
                    measured[12] += .12
                q = controller(CloudFrame(tick, (target,), env, measured))
            if trigger == 100:
                self.assertEqual(controller.reverse_tick, trigger)
                np.testing.assert_allclose(q[:7], controller.path[controller.entry_tick, :7])
            else:
                self.assertIsNone(controller.reverse_tick)
                self.assertGreater(controller.extra_lift, .5)

    def test_retry_requires_a_positive_index_before_the_first_frame(self) -> None:
        candidate = Candidate((_body(),))
        with self.assertRaises(ValueError):
            candidate.begin_retry(0)
        target, env = _scene()
        home = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        candidate(CloudFrame(0, (target,), env, home))
        with self.assertRaises(ValueError):
            candidate.begin_retry(1)

    def test_extra_closure_requires_an_opposing_pad_and_material_inside_the_jaw(self) -> None:
        pads = np.array([[.030, 0., .016], [-.022, 0., .016], [-.022, .030, .016]])
        edge = np.array([[.014, 0., .016], [-.014, 0., .016]])
        self.assertEqual(_grip_deficit(edge, pads, 0), 1.)
        self.assertEqual(_grip_deficit(edge[::-1], pads, 0), 1.)
        self.assertEqual(_grip_deficit(edge * [1., 1., 2.], pads, 0), 0.)
        self.assertEqual(_grip_deficit(np.array([[.046, 0., .016], [-.030, 0., .016]]), pads, 0), 0.)
        pads[0, 0] = .022
        self.assertEqual(_grip_deficit(edge, pads, 0), 0.)
        pads[0, 0] = .060
        self.assertEqual(_grip_deficit(edge, pads, 0), 0.)

    def test_measured_aperture_tightens_only_after_weak_opposition(self) -> None:
        body = _body()
        hand = _Hand(body, np.zeros(19))
        target, env = _scene()
        target[:, 2] = .02 + .20 * (target[:, 2] - .02)
        home = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]

        def replay(blocked: bool, reverse: bool) -> tuple[np.ndarray, int]:
            controller = Candidate((body,))
            attempt = CloudAttempt("T7_in_box", (body,), controller)
            q = home.copy()
            rows = [q]
            for tick in range(481):
                measured = q.copy()
                if tick and blocked and tick >= controller.closure_tick + 4:
                    measured[7:] = rows[controller.closure_tick - 30][7:]
                command = attempt.step(tick, target[::-1] if reverse else target,
                                       env[::-1] if reverse else env, measured)
                q = command
                rows.append(q)
            return np.asarray(rows), controller.closure_tick

        free, close = replay(False, False)
        reversed_free, _ = replay(False, True)
        opposed, _ = replay(True, True)
        self.assertLess(close, 300)
        np.testing.assert_allclose(free, reversed_free, atol=1.e-8)
        np.testing.assert_allclose(free[:close + 5], opposed[:close + 5], atol=1.e-8)
        self.assertGreater(np.linalg.norm(free[close + 15, 7:] - opposed[close + 15, 7:]), .01)
        for rows in (free, opposed):
            self.assertTrue(np.all(abs(np.diff(rows, axis=0)) * 120. <= hand.speed + 1.e-6))
            self.assertTrue(np.all(rows >= hand.limits[:, 0]))
            self.assertTrue(np.all(rows <= hand.limits[:, 1]))

    def test_three_opposed_pads_require_material_above_each_closing_tip(self) -> None:
        tips = np.array([[.009, 0., 0.], [-.009, -.010, 0.], [-.009, .010, 0.]])
        sides = np.array([1., -1., -1.])
        edge = np.array([[.015, 0., -.012], [-.015, -.010, -.013], [-.015, .010, -.004]])
        self.assertAlmostEqual(_purchase(edge, tips, sides), .004)
        edge[2, 1] += .020
        self.assertLess(_purchase(edge[::-1], tips, sides), 0.)

    def test_grounded_retry_uses_a_different_section_and_preserves_speed_and_hold(self) -> None:
        body = _body()
        home = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        y, z = np.meshgrid(np.linspace(-.06, .06, 61), np.linspace(.02, .036, 9))
        side = np.column_stack((np.full(y.size, .009), y.ravel(), z.ravel()))
        rail = np.vstack((side, side * [-1., 1., 1.]))
        _, env = _scene()
        hand = _Hand(body, home)
        paths = []
        for retry in (0, 1):
            controller = Candidate((body,))
            if retry:
                controller.begin_retry(retry)
            attempt = CloudAttempt("T7_in_box", (body,), controller)
            q = home
            rows = []
            for tick in range(481):
                q = attempt.step(tick, rail[::-1], env, q)
                rows.append(q)
            path = np.array(rows)
            self.assertLess(controller.closure_tick, 300)
            self.assertTrue((abs(np.diff(path, axis=0)) * 120. <= hand.speed + 1.e-6).all())
            self.assertLess(np.max(abs(path[360:, :7] - path[-1, :7])), 1.e-8)
            paths.append(path)
        self.assertGreater(np.max(abs(paths[0] - paths[1])), .01)
        with self.assertRaises(ValueError):
            controller.begin_retry(2)

    def test_retry_holds_if_target_still_above_the_floor(self) -> None:
        body = _body()
        home = np.zeros(19)
        controller = Candidate((body,))
        controller.begin_retry(1)
        attempt = CloudAttempt("T7_in_box", (body,), controller)
        target, env = _scene()
        for tick in range(3):
            command = attempt.step(tick, target + [0., 0., .05], env, home)
            np.testing.assert_array_equal(command, np.clip(home, *controller.safe_rad))

    def test_sunken_target_keeps_box_floor_above_lower_table(self) -> None:
        target, panels = _scene()
        env = np.vstack((panels, panels[:441] - (0., 0., .05)))
        target[:, 2] -= .022
        box = _Box.observe(env[::-1], target[::-1])
        self.assertAlmostEqual(box.floor_m, .02)
        self.assertEqual(len(box.clutter_m), 0)

    def test_thin_rail_needs_two_row_fingers_near_the_occupied_center(self) -> None:
        y, z = np.meshgrid(np.linspace(-.06, .06, 61), np.linspace(.02, .036, 9))
        side = np.column_stack((np.full(y.size, .009), y.ravel(), z.ravel()))
        rail = np.vstack((side, side * [-1., 1., 1.]))
        pads = np.array([[.006, 0., .025], [-.006, -.010, .025], [-.006, .010, .025]])
        self.assertFalse(_needs_support(rail, pads, 0))
        self.assertTrue(_needs_support(rail[::-1], pads + [0., .024, 0.], 0))
        pads[2, 2] += .050
        self.assertTrue(_needs_support(rail, pads, 0))

    def test_only_material_along_the_closing_pad_can_support_each_finger(self) -> None:
        pads = np.array([[.008, 0., 0.], [-.008, -.010, 0.], [-.008, .010, 0.]])
        sides = np.array([1., -1., -1.])
        points = np.array([[.015, 0., -.003], [-.014, -.010, 0.],
                           [-.015, .010, .008], [-.015, .030, -.003]])
        support = _edge_support(points, pads, sides)
        np.testing.assert_allclose(support[:2], [.007, .006])
        self.assertLess(support[2], 0.)

    def test_narrow_bridge_supports_two_row_pads_without_opening_across_the_ends(self) -> None:
        hand = _Hand(_body(), np.zeros(19))
        box = _Box(np.full(2, -.16), np.full(2, .16), .02, .22, np.empty((0, 3)))
        y, z = np.meshgrid(np.linspace(-.06, .06, 61), np.linspace(.02, .036, 9))
        x = np.where(abs(y) > .033, .036, .012)
        side = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        points = np.vstack((side, side * [-1., 1., 1.]))
        best = min(_sections(hand, box, points), key=lambda p: p.cost)
        reversed_best = min(_sections(hand, box, points[::-1]), key=lambda p: p.cost)
        np.testing.assert_allclose(best.entry_m, reversed_best.entry_m)
        np.testing.assert_allclose(best.rotation, reversed_best.rotation)
        entry = hand.pads(best.shape.opened[0], best.rotation)[0] + best.entry_m
        contact = hand.pads(best.shape.closed[0], best.rotation)[0] + best.grip_m
        active = contact[:, 2] < .036
        self.assertTrue(active[hand.opponent])
        self.assertEqual(np.count_nonzero(active), 3)
        self.assertLess(np.max(abs(contact[active, 1])), .02)
        self.assertTrue(np.all(abs(contact[active, 0]) < .012))
        self.assertTrue(np.all(abs(entry[active, 0]) > .019))
        self.assertTrue(np.all(abs(entry[active, 0]) < .036))
        self.assertGreater(min(entry[:, 2].min(), contact[:, 2].min()), box.floor_m + .003)

    def test_hollow_center_requires_a_supported_pinch_on_an_unblocked_end(self) -> None:
        hand = _Hand(_body(), np.zeros(19))
        y = np.linspace(-.04, .04, 41)
        full = np.column_stack((np.full_like(y, .018), y, np.full_like(y, .03)))
        ends = full[abs(y) >= .027] * (-1., 1., 1.)
        points = np.vstack((full, ends))
        entry = np.array([[.035, 0., .03], [-.035, 0., .03]])
        contact = np.array([[.018, 0., .03], [-.018, 0., .03]])
        q, p = np.zeros(12), np.zeros(3)
        shape = _Shape(np.eye(3), (q, p, entry), (q, p, contact), q,
                       np.vstack((entry, contact)), np.full(4, .01), 0.)
        grasp = _Pinch(0., p, np.eye(3), p, p, shape)
        box = _Box(np.full(2, -.15), np.full(2, .15), .02, .20,
                   np.array([[.035, -.03, .05], [.035, -.04, .05]]))
        self.assertGreater(_opposed_gap(points, contact, 0), .02)
        choices = _nearby_grasps(hand, box, points[::-1], grasp)
        self.assertTrue(choices)
        for option in choices:
            self.assertGreater(option.center_m[1], .015)
            self.assertLessEqual(_opposed_gap(points, contact + option.center_m, 0), .01)
            self.assertGreater(box.obstacle_gap(entry + option.center_m, np.full(2, .01)), 0.)

    def test_box_planes_ignore_interior_clutter_and_lower_support(self) -> None:
        target, panels = _scene()
        clutter = np.random.default_rng(9).uniform((.06, .06, .02), (.09, .11, .26), (300, 3))
        env = np.vstack((panels, clutter, panels[:441] - (0., 0., .02)))
        box = _Box.observe(env[::-1], target)
        np.testing.assert_allclose(box.lower_m, (-.16, -.16))
        np.testing.assert_allclose(box.upper_m, (.16, .16))
        self.assertAlmostEqual(box.floor_m, .02)
        self.assertAlmostEqual(box.rim_m, .22)
        self.assertLess(box.obstacle_gap(np.array([[.075, .08, .05]]), np.array([.01])), 0.)
        self.assertGreater(box.obstacle_gap(np.array([[0., 0., .05]]), np.array([.01])), .04)

    def test_incomplete_box_observation_holds_measured_pose(self) -> None:
        body = _body()
        target, env = _scene()
        initial = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), controller)
        np.testing.assert_array_equal(attempt.step(0, target, env[:441], initial),
                                      np.clip(initial, *controller.safe_rad))

    def test_equivalent_wrist_turn_preserves_fk_and_obeys_the_entire_route(self) -> None:
        body = _body()
        limits = list(body.joint_limits_rad)
        limits[6] = (-6., 6.)
        hand = _Hand(replace(body, joint_limits_rad=tuple(limits)), np.zeros(19))
        phase = np.zeros((3, 19))
        phase[:, 6] = (4.5, 4., 3.75)
        before = phase.copy()
        blocked = np.zeros((1, 19))
        _shorten_wrist(hand, (phase, blocked))
        np.testing.assert_array_equal(phase, before)
        _shorten_wrist(hand, (phase,))
        self.assertLess(np.max(abs(phase[:, 6])), 3.)
        for a, b in zip(forward_kinematics(hand.chain, before[:, :7], body.base_pose_world),
                        forward_kinematics(hand.chain, phase[:, :7], body.base_pose_world), strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-8)

    def test_thin_target_keeps_pad_clearance_and_lag_pause_preserves_hold(self) -> None:
        body = _body()
        target, env = _scene()
        target[:, 2] = .02 + .47 * (target[:, 2] - .02)
        q = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        hand = _Hand(body, q)
        attempt = CloudAttempt("T7_in_box", (body,), Candidate((body,)))
        rows = []
        for tick in range(481):
            measured = q.copy()
            if 110 <= tick < 116:
                measured[6] -= .40
            q = attempt.step(tick, target, env, measured)
            rows.append(q)
        rows = np.asarray(rows)
        np.testing.assert_allclose(rows[110:116], np.tile(rows[109], (6, 1)))
        low = min(hand.frames(row)[name][2, 3] for row in rows[120:240:4] for name in body.fingertip_links)
        self.assertGreater(low, .023)
        self.assertLess(low, target[:, 2].max())
        palms, _ = forward_kinematics(hand.chain, rows[:, :7], body.base_pose_world)
        self.assertGreater(palms[-121:, 2].min() - palms[:, 2].min(), .22)
        self.assertLess(np.ptp(palms[-121:], axis=0).max(), 1.e-8)

    def test_rigid_translation_leaves_tilt_signal_zero_and_a_rolled_edge_increases_it(self) -> None:
        target, _ = _scene()
        target[:, 2] *= .25
        span = float(np.ptp(target[:, 2]))
        moved = target[::-1] + [.012, .005, .22]
        self.assertEqual(_tilt_risk(moved, span), 0.)
        rolled = moved[:, [0, 2, 1]]
        self.assertGreater(_tilt_risk(rolled, span), .9)

    def test_deeper_target_with_insufficient_predicted_clearance_uses_the_lift_reserve(self) -> None:
        body = _body()
        q = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        target, env = _scene()
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), controller)
        rows = [q]
        for tick in range(481):
            rows.append(attempt.step(tick, target, env, rows[-1]))
        self.assertGreater(controller.initial_span_m, .038)
        self.assertIsNotNone(controller.reserve)
        self.assertGreater(controller.extra_lift, .5)
        path = np.asarray(rows)
        self.assertTrue(np.all(abs(np.diff(path, axis=0)) * 120. <= controller.model.speed + 1.e-6))
        self.assertLess(np.ptp(path[-121:, :7], axis=0).max(), 1.e-8)

    def test_extra_extraction_travel_is_vertical_and_continuous_through_hold(self) -> None:
        body = _body()
        q = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        hand = _Hand(body, q)
        path = np.tile(q, (481, 1))
        delta = _clearance_reserve(hand, path, 285, .045)
        np.testing.assert_allclose(delta[:286], 0., atol=1.e-9)
        p, r = forward_kinematics(hand.chain, path[:, :7] + delta, body.base_pose_world)
        self.assertGreater(p[-1, 2] - p[0, 2], .04)
        self.assertLess(np.ptp(p[:, :2], axis=0).max(), .0015)
        self.assertLess(np.ptp(r, axis=0).max(), .005)
        self.assertLess(np.ptp(p[359:], axis=0).max(), 1.e-8)
        self.assertTrue(np.all(abs(np.diff(delta, axis=0)) * 120. <= hand.speed[:7]))

    def test_large_wrist_move_settles_before_the_arm_descends(self) -> None:
        hand = _Hand(_body(), np.zeros(19))
        overhead = hand.home.copy()
        overhead[6] = 2.9
        lowered = overhead.copy()
        lowered[1] = .6
        grasp = lowered.copy()
        grasp[9] = .4
        lifted = grasp.copy()
        lifted[1] = -.2
        knots = (hand.home, overhead, lowered, grasp, grasp, grasp, lifted)
        rows, close = _retime(hand, [np.stack((a, b)) for a, b in zip(knots[:-1], knots[1:], strict=True)])
        descent = np.flatnonzero(rows[:, 1] > .01)[0]
        self.assertLess(descent, close)
        self.assertLess(close, 354)
        self.assertLessEqual(abs(np.diff(rows[:, 6])).max() * 120., 2.)
        self.assertAlmostEqual(rows[descent, 6], overhead[6], places=4)
        np.testing.assert_allclose(rows[359:], np.tile(lifted, (122, 1)))

    def test_inset_counters_outward_travel_only_while_crossing_the_rim(self) -> None:
        target, env = _scene()
        box = _Box.observe(env, target)
        pads = np.array([[.11, .13, .22], [.14, .04, .22]])
        inset = _rim_inset(box, pads, np.array([.10, .25]))
        moved = pads[:, :2] + inset
        self.assertGreaterEqual((box.upper_m - moved).min(), .05)
        np.testing.assert_array_equal(_rim_inset(box, pads, np.array([-.1, -.25])), [0., 0.])
        np.testing.assert_array_equal(_rim_inset(box, pads - [.1, .1, 0.], np.array([.1, .25])), [0., 0.])

    def test_width_fit_opposes_thumb_and_row_across_target(self) -> None:
        hand = _Hand(_body(), np.zeros(19))
        shape = _shape(hand, .048, .020, 0., .020, 0., False, .85)
        start, end = shape.opened[2], shape.closed[2]
        self.assertGreater(start[0, 0], .030)
        self.assertLess(start[1:, 0].max(), -.030)
        self.assertTrue(0. < end[0, 0] < .024)
        self.assertTrue(-.024 < end[1, 0] < 0.)
        self.assertLess(abs(end[0, 2] - end[1, 2]), .003)

    def test_shuffled_clouds_give_the_same_lift_and_slip_tightens_grip(self) -> None:
        body = _body()
        chain = arm_hand_chain_from_embodiment(body)
        target, env = _scene()
        initial = np.r_[[0., .20, 0., 1.4, 0., 1.35, 0.], np.zeros(12)]
        rng = np.random.default_rng(81)

        def replay(drop: bool) -> np.ndarray:
            controller = Candidate((body,))
            attempt = CloudAttempt("T7_in_box", (body,), controller)
            rows = [initial]
            for tick in range(481):
                points = target.copy()
                if tick > 0 and tick >= controller.closure_tick:
                    palm, basis = forward_kinematics(chain, rows[-1][:7], body.base_pose_world)
                    if tick == controller.closure_tick:
                        relative = (target - palm) @ basis
                    points = relative @ basis.T + palm
                    if drop and tick >= 400:
                        points[:, 2] -= .012
                if drop:
                    points = rng.permutation(points)
                rows.append(attempt.step(tick, points, env[::-1] if drop else env, rows[-1]))
            return np.asarray(rows)

        steady = replay(False)
        slipped = replay(True)
        np.testing.assert_allclose(steady[:401], slipped[:401], atol=1.e-8)
        np.testing.assert_allclose(steady[:, :7], slipped[:, :7])
        self.assertGreater(np.linalg.norm(steady[-1, 7:] - slipped[-1, 7:]), .03)
        p, _ = forward_kinematics(chain, steady[:, :7], body.base_pose_world)
        lowest = p[:, 2].argmin()
        self.assertGreater(p[:lowest, 2].max() - p[lowest, 2], .20)
        self.assertGreater(p[-121:, 2].min() - p[lowest, 2], .22)
        self.assertLess(np.ptp(p[-121:], axis=0).max(), 1.e-8)
        limits = np.array([3.14] * 7 + [5.] * 12)
        self.assertTrue((abs(np.diff(slipped, axis=0)) * 120. <= limits + 1.e-6).all())

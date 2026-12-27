import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics, arm_hand_chain_from_embodiment
from skills import CloudAttempt, CloudFrame
from skills.opc_t7_in_box_shadow import (
    Candidate, _Hand, _InsertionGuard, _proposals, _box, _ease_lift, _opposing_gap_m, _pad_support, _section_cost_m,
    _seat_step_m, _settle_above_rim, _thumb_step_m, _upright_reserve_m,
)


def _scene() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    low, high = np.array([.25, -.20, .06]), np.array([.65, .20, .20])
    walls = []
    for axis, edge in ((0, low), (0, high), (1, low), (1, high), (2, low)):
        face = rng.uniform(low, high, (1500, 3))
        face[:, axis] = edge[axis]
        walls.append(face)
    target = rng.uniform([.43, -.035, .06], [.47, .035, .105], (480, 3))
    return target, np.vstack(walls)


def _body() -> EmbodimentPublicSpec:
    zero = (0., 0., 0.)
    chain = default_xarm7_xhand_chain()
    edges = []
    parent = "base"
    for name, offset, axis in zip(chain.arm_joint_names, chain.origins, chain.axes, strict=True):
        edges.append(KinematicJointSpec(name, parent, name, "revolute", offset, zero, axis, (-3.14, 3.14)))
        parent = name
    edges.append(KinematicJointSpec("adapter", parent, "palm", "fixed", (0., 0., .075), zero))
    tips = []
    for digit, lateral in zip(("FF", "MF", "RF", "LF", "TH"), (-.03, -.01, .01, .03, .0), strict=True):
        parent = "palm"
        thumb = digit == "TH"
        count = 5 if digit in ("TH", "LF") else 4
        sign = -1. if thumb else 1.
        for i in range(count, 0, -1):
            name = f"rh_{digit}J{i}"
            offset = (-.046 * sign, lateral, .035) if i == count else (0., 0., .022)
            axis = (0., sign, 0.) if i < 4 else (1., 0., 0.)
            limits = (-.3, 1.5) if i < 4 else (-.35, .35)
            edges.append(KinematicJointSpec(name, parent, name, "revolute", offset, zero, axis, limits))
            parent = name
        tips.append(f"{digit}_tip")
        edges.append(KinematicJointSpec(tips[-1], parent, tips[-1], "fixed", (0., 0., .022), zero))
    names = tuple(j.name for j in edges if j.joint_type != "fixed")
    limits = tuple(j.limits_rad for j in edges if j.joint_type != "fixed")
    return EmbodimentPublicSpec("shadow", "right", Pose7D(zero, (1., 0., 0., 0.)),
                                 names, limits, "palm", tuple(tips), 7, 22, tuple(edges))


class TestBoxShadow(unittest.TestCase):
    def test_upright_reserve_increases_for_slender_parts_and_caps_extra_travel(self):
        self.assertEqual(_upright_reserve_m(np.array([.07, .08, .05])), 0.)
        self.assertAlmostEqual(_upright_reserve_m(np.array([.03, .04, .12])), .020)
        self.assertAlmostEqual(_upright_reserve_m(np.array([.03, .02, .18])), .035)

    def test_compact_fallback_moves_the_grip_inward_on_both_corner_axes(self):
        target, env = _scene()
        target += [.17, .15, 0.]
        box = _box(env, np.quantile(target, [.002, .998], axis=0))
        hand = _Hand(_body(), np.zeros(29))
        options = _proposals(hand, box, target, focus=False, retry=True, compact=True)
        self.assertTrue(options)
        shift_m = target[:, :2].mean(0) - options[0].center_m[:2]
        self.assertTrue(np.all(shift_m > .004))
        self.assertLess(np.linalg.norm(shift_m), .020)

    def test_slender_target_seats_thumb_below_midpoint_with_alignment_enabled(self) -> None:
        target, env = _scene()
        target[:, 0] = .45 + .45 * (target[:, 0] - .45)
        box = _box(env, np.quantile(target, [.002, .998], axis=0))
        pose = _proposals(_Hand(_body(), np.zeros(29)), box, target)[0]
        self.assertTrue(pose.align_thumb)
        self.assertGreater(pose.center_m[2], box.floor_m + .006)
        self.assertLess(pose.center_m[2], target[:, 2].mean())

    def test_wall_parallel_proposals_leave_the_thumb_out_of_the_narrow_gap(self):
        target, env = _scene()
        target[:, 0] += .15
        box = _box(env, np.quantile(target, [.002, .998], axis=0))
        options = _proposals(_Hand(_body(), np.zeros(29)), box, target)
        self.assertTrue(options)
        for pose in options:
            self.assertAlmostEqual(pose.frame[0, 0], 0., places=8)

    def test_grounded_retry_can_turn_across_the_short_axis_before_the_next_hold(self):
        target, env = _scene()
        target[:, 0] += .14
        box = _box(env, np.quantile(target, [.002, .998], axis=0))
        options = _proposals(_Hand(_body(), np.zeros(29)), box, target, retry=True)
        self.assertTrue(any(abs(p.frame[0, 0]) > .9 for p in options))

    def test_late_grounded_motion_does_not_interrupt_either_attempt_hold(self) -> None:
        target, env = _scene()
        body = _body()
        initial = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        paths = []
        for index in (0, 1):
            controller = Candidate((body,))
            if index:
                controller.begin_retry(index)
            q = initial
            rows = []
            for tick in range(480):
                points = target if tick < 380 else target - [.025, 0., 0.]
                q = controller(CloudFrame(tick, (points,), env, q))
                rows.append(q)
            path = np.array(rows)
            paths.append(path)
            self.assertTrue(np.all(abs(np.diff(path, axis=0)) <= controller.step_rad + 1e-10))
            self.assertLessEqual(controller.guard.hold, 360)
            np.testing.assert_allclose(np.ptp(path[360:, :7], axis=0), 0., atol=1e-9)
        self.assertGreater(np.max(abs(paths[0][:240] - paths[1][:240])), .01)

    def test_free_row_pad_tracks_a_braced_edge_without_chasing_material_outside_the_grip(self) -> None:
        pads = np.array([[.020, 0., .010], [-.028, 0., .010], [-.029, .003, .010]])
        edge = np.array([[.012, 0., .010], [-.011, 0., .010]])
        move = _seat_step_m(edge, pads, 0, 1, .01)
        self.assertGreater(move[0], .005)
        self.assertEqual(move[2], 0.)
        np.testing.assert_array_equal(move, _seat_step_m(edge[::-1], pads, 0, 1, .01))
        np.testing.assert_array_equal(_seat_step_m(edge, pads, 0, 1, .10), np.zeros(3))
        np.testing.assert_array_equal(_seat_step_m(edge[1:], pads, 0, 1, .01), np.zeros(3))
        edge[1, 0] = -.041
        np.testing.assert_array_equal(_seat_step_m(edge, pads, 0, 1, .01), np.zeros(3))

    def test_extraction_uses_only_spare_ticks_and_retains_the_final_hold(self) -> None:
        for hold in (348, 357, 360):
            lift = 262
            path = np.zeros((481, 2))
            path[lift:hold] = np.linspace([.01, -.02], [.65, -.22], hold - lift)
            path[hold:] = path[hold - 1]
            original = path.copy()
            end = _ease_lift(path, lift, hold)
            self.assertLessEqual(end, 360)
            np.testing.assert_array_equal(path[:lift], original[:lift])
            np.testing.assert_array_equal(path[end - 1:], original[end - 1:])
            self.assertTrue(np.all(abs(np.diff(path, axis=0)).max(0)
                                   <= abs(np.diff(original, axis=0)).max(0) + 1e-10))
            if hold < 360:
                self.assertLess(path[lift + 20, 0], original[lift + 20, 0])

    def test_pad_support_detects_eccentric_load_and_losing_a_second_finger(self) -> None:
        pads = np.array([[.022, 0., .008], [-.022, -.008, .008], [-.022, .012, .008]])
        edges = np.array([[.017, 0., .008], [-.017, -.008, .008], [-.017, .012, .008]])
        full = np.vstack((edges, np.zeros((24, 3))))
        gap, lever = _pad_support(full, pads, 0)
        displaced = full.copy()
        displaced[3:, 1] += .027
        distances, offset = _pad_support(displaced, pads, 0)
        self.assertGreater(offset, lever + .01)
        np.testing.assert_allclose(distances, gap)
        reversed_gap, reversed_offset = _pad_support(displaced[::-1], pads, 0)
        np.testing.assert_array_equal(reversed_gap, distances)
        self.assertEqual(offset, reversed_offset)
        displaced[2, 2] += .025
        self.assertGreater(_pad_support(displaced, pads, 0)[0][2], .014)

    def test_thumb_tracks_a_moving_edge_only_while_opposed_and_unloaded(self) -> None:
        pads = np.array([[.031, 0., .009], [-.025, .004, .009], [-.025, -.004, .009]])
        cloud = np.array([[.015, .003, .009], [.015, .004, .010], [.016, .002, .011],
                          [-.018, .004, .009], [-.018, -.004, .009]])
        step = _thumb_step_m(cloud, pads, 0, .005)
        self.assertLess(step[0], 0.)
        self.assertGreater(step[1], 0.)
        self.assertEqual(step[2], 0.)
        self.assertLessEqual(np.linalg.norm(step), .009)
        np.testing.assert_array_equal(_thumb_step_m(cloud[::-1], pads[::-1], 2, .005), step)
        moved = cloud - [0., .006, 0.]
        self.assertLess(_thumb_step_m(moved, pads, 0, .005)[1], 0.)
        partial = _thumb_step_m(cloud, pads, 0, .065)
        self.assertLess(np.linalg.norm(partial), np.linalg.norm(step))
        np.testing.assert_array_equal(_thumb_step_m(cloud, pads, 0, .11), 0.)
        np.testing.assert_array_equal(_thumb_step_m(cloud[:3], pads, 0, .005), 0.)

    def test_raised_edge_prefers_the_supported_end_and_is_order_independent(self) -> None:
        body = _body()
        target, env = _scene()
        target[:, 2] = .060 + .1 * (target[:, 2] - .060)
        ridge = target.copy()
        ridge[:, 1] = .026 + .35 * ridge[:, 1]
        ridge[:, 2] += .017
        surface = np.vstack((target, ridge))
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        first, second = Candidate((body,)), Candidate((body,))
        first(CloudFrame(0, (surface,), env, q))
        second(CloudFrame(0, (surface[::-1],), env[::-1], q))
        self.assertGreater(first.retention.offset_m[1], .01)
        np.testing.assert_array_equal(first.path, second.path)

    def test_opposed_section_prefers_two_supported_fingers_without_an_off_axis_load(self) -> None:
        pads = np.array([[.020, 0., .01], [-.020, -.01, .01], [-.020, .01, .01], [-.020, .04, .01]])
        cloud = pads.copy()
        cloud[:, 0] *= .75
        aligned = _section_cost_m(cloud, pads, 0)
        one_finger = cloud.copy()
        one_finger[2, 2] += .025
        self.assertGreater(_section_cost_m(one_finger, pads, 0), aligned)
        skew = pads.copy()
        skew[1:, 1] += .042
        self.assertGreater(_section_cost_m(skew, skew, 0), aligned)
        self.assertEqual(_section_cost_m(cloud[::-1], pads[::-1], 3), aligned)

    def test_wide_flat_part_reserves_thumb_travel_through_a_full_attempt(self) -> None:
        body = _body()
        target, env = _scene()
        target[:, 0] = .45 + (target[:, 0] - .45) * 2.
        target[:, 1] *= 1.4
        target[:, 2] = .06 + (target[:, 2] - .06) * .32
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        rows = [q]
        for tick in range(481):
            rows.append(attempt.step(tick, target, env, rows[-1]))
        path = np.asarray(rows)
        self.assertTrue(np.all(abs(np.diff(path, axis=0)) * 120 <= candidate.speed + 1.e-8))
        lower, upper = candidate.limits[:, -5:]
        thumb = path[candidate.guard.seat + 1:, -5:]
        self.assertGreater(np.minimum(thumb - lower, upper - thumb).min(), .09)
        self.assertLessEqual(candidate.guard.hold, 360)

    def test_floor_is_upper_panel_face_even_with_an_elevated_patch_and_denser_underside(self) -> None:
        target, env = _scene()
        upper = env[env[:, 2] == .06]
        lower = np.vstack((upper, upper[:80])) - [0., 0., .015]
        patch = upper[:425] + [0., 0., .003]
        both = np.vstack((lower, env, patch))
        bounds = np.stack((target.min(axis=0), target.max(axis=0)))
        self.assertAlmostEqual(_box(both, bounds).floor_m, .06)
        self.assertAlmostEqual(_box(both[::-1], bounds).floor_m, .06)

    def test_swing_brake_opposes_either_direction_and_releases_before_closure(self) -> None:
        body = _body()
        pose = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        path = np.tile(pose, (481, 1))
        phases = 90 * ["reach"] + 80 * ["insert"] + 60 * ["close"] + 120 * ["lift"] + 131 * ["hold"]
        for direction in (-1., 0., 1.):
            guard = _InsertionGuard(body, path, phases, False)
            measured = pose.copy()
            command = pose.copy()
            for tick in range(guard.start - 20, guard.seat + 2):
                measured[0] = pose[0] + direction * .006 * np.clip(tick - guard.start, -20, 5)
                command = guard.adjust(tick, measured, command, pose.copy())
                if tick == guard.start:
                    if direction:
                        self.assertLess((command[0] - pose[0]) * direction, -.01)
                    else:
                        np.testing.assert_array_equal(command, pose)
                if tick >= guard.seat:
                    np.testing.assert_array_equal(command[:7], pose[:7])

    def test_touch_gap_requires_material_on_both_sides_at_pad_height(self) -> None:
        pads = np.array([[.025, 0., .012], [-.025, .008, .012], [-.025, -.008, .012]])
        supported = np.array([[.020, 0., .012], [-.020, -.008, .012], [-.020, .008, .012]])
        one_side = supported.copy()
        one_side[0, 2] += .035
        self.assertAlmostEqual(_opposing_gap_m(supported, pads, 0), .005)
        self.assertGreater(_opposing_gap_m(one_side, pads, 0), .030)
        self.assertAlmostEqual(_opposing_gap_m(one_side[::-1], pads[::-1], 2),
                               _opposing_gap_m(one_side, pads, 0))

    def test_tight_rim_pause_preserves_motion_budget_seat_and_joint_rates(self) -> None:
        initial = np.array([.2, -.1])
        rows = np.linspace(initial, [.65, -.35], 91)
        path = np.vstack((rows, rows[-1]))
        labels = ["reach"] + 90 * ["insert"] + ["close"]
        rates = np.array([1.2, .8])
        retimed, phases = _settle_above_rim(path.copy(), labels.copy(), rates)
        np.testing.assert_array_equal(retimed[8], initial)
        np.testing.assert_allclose(retimed[-2:], path[-2:])
        self.assertTrue(np.all(abs(np.diff(retimed, axis=0)) * 120 <= rates + 1e-8))
        self.assertEqual(phases, labels)

    def test_wall_floor_and_obstacle_columns_do_not_depend_on_sample_order(self) -> None:
        target, env = _scene()
        blocker = np.random.default_rng(12).uniform([.51, -.04, .061], [.55, .04, .28], (400, 3))
        env = np.vstack((env, blocker))
        bounds = np.stack((target.min(axis=0), target.max(axis=0)))
        box = _box(env, bounds)
        np.testing.assert_allclose(box.low_m, [.25, -.2])
        np.testing.assert_allclose(box.high_m, [.65, .2])
        self.assertAlmostEqual(box.floor_m, .06)
        self.assertAlmostEqual(box.rim_m, .2, delta=.002)
        self.assertLess(box.gaps(np.array([[.53, 0., .16]]), np.array([.01]))[1], 0.)
        self.assertGreater(box.gaps(np.array([[.53, 0., .32]]), np.array([.01]))[1], 0.)
        np.testing.assert_array_equal(box.clutter_m, _box(env[::-1], bounds).clutter_m)

    def test_wall_crossing_depends_on_rim_height_and_sphere_radius(self) -> None:
        target, env = _scene()
        box = _box(env, np.stack((target.min(0), target.max(0))))
        spheres = np.array([[.249, .02, .205], [.45, 0., .10]])
        self.assertLess(box.sweep_m(spheres, np.array([.012, .01])), 0.)
        spheres[0, 2] = .225
        self.assertGreater(box.sweep_m(spheres, np.array([.012, .01])), 0.)

    def test_shallow_opposed_contact_and_slip_reinforce_only_the_closing_direction(self) -> None:
        body = _body()
        cloud, env = _scene()
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        controller = Candidate((body,))
        CloudAttempt("T7_in_box", (body,), controller).step(0, cloud, env, q)
        correction = controller.retention
        self.assertIsNotNone(correction)
        self.assertGreater(correction.offset_m[2], .069)
        closed = controller.path[controller.phases.index("lift") - 1]
        signal = correction.squeeze_rad

        def gain(offset_m: float, drop_m: float) -> float:
            center = np.array([*correction.offset_m[:2], .08])
            target = cloud - cloud.mean(0) + center + [offset_m, 0., 0.]
            correction.adjust(CloudFrame(0, (target,), env, closed), closed, "close")
            for tick in range(1, 31):
                frame = CloudFrame(tick, (target[::-1] - [0., 0., drop_m],), env, closed)
                desired = correction.adjust(frame, closed, "lift")
            extra = desired - closed
            np.testing.assert_array_equal(extra[:body.arm_dof], 0.)
            self.assertLessEqual(np.max(abs(extra)), .140001)
            self.assertTrue(np.all(extra * signal >= 0.))
            return float(extra @ signal)

        stable = gain(0., 0.)
        eccentric = gain(.025, 0.)
        self.assertGreater(eccentric, stable)
        self.assertGreater(gain(.025, .016), eccentric)

    def test_thin_grasp_unloads_a_stalled_thumb_without_driving_deeper(self) -> None:
        body = _body()
        cloud, env = _scene()
        cloud[:, 2] = .06 + .38 * (cloud[:, 2] - .06)
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        rows = [q]
        rows.append(attempt.step(0, cloud, env, q))
        trigger = candidate.phases.index("close") + 4
        thumb = body.joint_names.index("rh_THJ5")
        for tick in range(1, 481):
            measured = rows[-1].copy()
            if trigger <= tick < trigger + 4:
                measured[thumb] += -.21 if measured[thumb] > 0. else .21
            rows.append(attempt.step(tick, cloud, env, measured))
        path = np.array(rows[1:])
        self.assertTrue(np.all(abs(np.diff(path, axis=0)) * 120 <= candidate.speed + 1.e-8))
        self.assertTrue(np.all(path[:, -5:] > candidate.limits[0, -5:] + .03))
        self.assertTrue(np.all(path[:, -5:] < candidate.limits[1, -5:] - .03))
        chain = arm_hand_chain_from_embodiment(body)
        for tick in (trigger + 8, candidate.phases.index("lift") - 1):
            relieved = forward_kinematics(chain, path[tick, :7])[0]
            planned = forward_kinematics(chain, candidate.path[tick, :7])[0]
            self.assertGreater(relieved[2], planned[2] + .0005)
        np.testing.assert_allclose(path[-1, :7], candidate.path[-1, :7])

    def test_recovered_grip_restarts_descent_once_tracking_stabilizes(self) -> None:
        body = _body()
        cloud, env = _scene()
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        last = attempt.step(0, cloud, env, q)
        trigger = candidate.phases.index("insert") + 12
        close = candidate.phases.index("close")
        lift = candidate.phases.index("lift")
        chain = arm_hand_chain_from_embodiment(body)
        heights = []
        for tick in range(1, 481):
            measured = last.copy()
            if tick == trigger:
                joint = body.joint_names.index("rh_FFJ4")
                measured[joint] = .20 if last[joint] < 0. else -.20
            row = attempt.step(tick, cloud, env, measured)
            self.assertTrue(np.all(abs(row - last) * 120 <= candidate.speed + 1.e-8))
            heights.append(forward_kinematics(chain, row[:7])[0][2])
            last = row
        self.assertGreater(max(heights[trigger:trigger + 12]), heights[trigger - 2] + .001)
        seat_m = forward_kinematics(chain, candidate.path[close - 1, :7])[0]
        self.assertLess(min(heights[close:lift]), seat_m[2] + .005)
        self.assertGreater(heights[-1], seat_m[2] + .16)

    def test_stalled_arm_uses_measured_height_even_with_no_finger_error(self) -> None:
        body = _body()
        cloud, env = _scene()
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        last = attempt.step(0, cloud, env, q)
        start = candidate.phases.index("insert")
        close = candidate.phases.index("close")
        stop = start + (close - start) // 3
        for tick in range(1, close + 21):
            measured = last.copy()
            if tick >= stop:
                measured[:7] = candidate.path[stop, :7]
            last = attempt.step(tick, cloud, env, measured)
        chain = arm_hand_chain_from_embodiment(body)
        held = forward_kinematics(chain, last[:7])[0]
        stalled = forward_kinematics(chain, candidate.path[stop, :7])[0]
        self.assertGreater(held[2], stalled[2] - .008)

    def test_little_finger_at_the_lip_unloads_and_cancels_remaining_descent(self) -> None:
        body = _body()
        cloud, env = _scene()
        cloud[:, 2] = .06 + 1.6 * (cloud[:, 2] - .06)
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        last = attempt.step(0, cloud, env, q)
        start = candidate.phases.index("insert")
        close = candidate.phases.index("close")
        trigger = start + (close - start) // 2
        joint = body.joint_names.index("rh_LFJ4")
        for tick in range(1, 481):
            measured = last.copy()
            if tick == trigger:
                measured[joint] = .33 if last[joint] < 0. else -.33
            reference = attempt.step(tick, cloud, env, measured)
            if tick == trigger:
                self.assertLess(abs(reference[joint] - measured[joint]), abs(last[joint] - measured[joint]))
            if tick == close - 1:
                chain = arm_hand_chain_from_embodiment(body)
                stopped = forward_kinematics(chain, reference[:7])[0]
                planned = forward_kinematics(chain, candidate.path[tick, :7])[0]
                self.assertGreater(stopped[2] - planned[2], .04)
            self.assertTrue(np.all(abs(reference - last) * 120 <= candidate.speed + 1.e-8))
            last = reference
        np.testing.assert_allclose(last[:7], candidate.path[-1, :7])

    def test_tall_grasp_keeps_original_feedback_without_extra_squeeze(self) -> None:
        body = _body()
        cloud, env = _scene()
        cloud[:, 2] = .06 + 1.6 * (cloud[:, 2] - .06)
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        controller = Candidate((body,))
        CloudAttempt("T7_in_box", (body,), controller).step(0, cloud, env, q)
        self.assertIsNone(controller.retention)

    def test_box_attempt_extracts_palm_and_preserves_terminal_hold_and_rates(self) -> None:
        body = _body()
        target, env = _scene()
        q = np.r_[[0., .36, 0., 1.35, 0., 1.43, 0.], np.zeros(22)]
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_box", (body,), candidate)
        rows = [q]
        for tick in range(481):
            rows.append(attempt.step(tick, target[::-1], env, rows[-1]))
        control = Candidate((body,))
        replay = CloudAttempt("T7_in_box", (body,), control)
        replay.step(0, target, env[::-1], q)
        np.testing.assert_array_equal(control.path, candidate.path)
        path = np.array(rows)
        lower, upper = np.asarray(body.joint_limits_rad).T
        self.assertTrue(np.all(path[1:] >= lower + .0001))
        self.assertTrue(np.all(path[1:] <= upper - .0001))
        self.assertTrue(np.all(abs(np.diff(path, axis=0)) * 120 <= candidate.speed + 1.e-8))
        np.testing.assert_allclose(np.ptp(path[-121:, :7], axis=0), 0., atol=1e-9)
        chain = arm_hand_chain_from_embodiment(body)
        z = [forward_kinematics(chain, q[:7])[0][2] for q in path]
        self.assertGreater(z[-1] - min(z), .16)

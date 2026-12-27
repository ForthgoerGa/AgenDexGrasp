import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics, inverse_kinematics
from skills import CloudAttempt, CloudFrame
from skills.opc_t5_xhand import Candidate, _narrow_waist, _Pair, _rim_edges


def _body() -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain()
    zero = (0., 0., 0.)
    joints = []
    limits = ((-3.14, 3.14),) * 7 + ((-.25, .25), (-.8, 1.35), (0., 1.65), (-.25, .25)) + ((0., 1.7),) * 8
    for i in range(7):
        joints.append(KinematicJointSpec(chain.joint_names[i], f"a{i}", f"a{i + 1}", "revolute",
                                         chain.origins[i], zero, chain.axes[i], limits[i], 2.8))
    joints.append(KinematicJointSpec("tool", "a7", "palm", "fixed", chain.palm_offset, zero))
    tips = tuple(f"tip{i}" for i in range(5))
    for i, y in enumerate((0., .03, .01, -.01, -.03)):
        parent = "palm"
        index = (7, 10, 13, 15, 17)[i]
        for j in range(3 if i < 2 else 2):
            idx = index + j
            axis = (1., 0., 0.) if idx in (7, 10) else (0., -1. if i == 0 else 1., 0.)
            origin = (0., 0., .046 if j == (2 if i < 2 else 1) else .004)
            if not j:
                origin = (.071 if i == 0 else 0., y, .018 if i == 0 else .075)
            child = f"p{idx}"
            joints.append(KinematicJointSpec(chain.joint_names[idx], parent, child, "revolute", origin, zero,
                                             axis, limits[idx], 4.))
            parent = child
        joints.append(KinematicJointSpec(f"pad{i}", parent, tips[i], "fixed", (0., 0., .037), zero))
    return EmbodimentPublicSpec("synthetic", "right", chain.base_pose, chain.joint_names, limits, "palm", tips,
                                 7, 12, tuple(joints), tuple((tip, (0., 0., -.008), .012) for tip in tips))


class TestXHandPair(unittest.TestCase):
    def setUp(self) -> None:
        self.body = _body()
        self.q = np.r_[1.25, .20, 0., 1.15, 0., .45, 0., np.zeros(12)]
        xyz = np.array(np.meshgrid(*([np.linspace(-1., 1., 9)] * 3))).reshape(3, -1).T
        surface = xyz[np.max(abs(xyz), axis=1) == 1.]
        self.targets = (surface * [.018, .016, .015] + [0., -.145, .215],
                        surface * [.021, .019, .022] + [0., -.095, .222])
        self.env = np.vstack([surface * [.35, .35, 0.] + [0., 0., .2],
                              surface * [.02, .02, .025] + [.20, -.11, .225]])

    def test_nonfinite_observation_is_rejected_before_planning(self) -> None:
        frame = CloudFrame(0, self.targets, self.env, np.full_like(self.q, np.nan))
        with self.assertRaisesRegex(ValueError, "joint frame"):
            Candidate((self.body,))(frame)

    def test_full_attempt_respects_joint_rates_and_lifts_vertically_before_hold(self) -> None:
        controller = Candidate((self.body,))
        attempt = CloudAttempt("T5", (self.body,), controller, simulated=True)
        rows = [self.q]
        for tick in range(481):
            clouds = tuple(p[::-1] for p in reversed(self.targets)) if tick % 2 else self.targets
            rows.append(attempt.step(tick, clouds, self.env, rows[-1]))
        self.assertTrue(np.all(np.abs(np.diff(rows, axis=0)) <= controller.step + 1e-8))
        wrist, _ = forward_kinematics(controller.chain, np.array(rows)[:, :7], controller.base)
        low = wrist[:, 2].argmin()
        self.assertGreater(low, 0)
        self.assertGreater(wrist[360, 2] - wrist[low, 2], .145)
        self.assertLess(np.ptp(wrist[360:, 2]), 1e-8)
        self.assertLess(np.ptp(wrist[300:, :2], axis=0).max(), .002)
        lift_m = wrist[controller.motion.lift_tick:360, 2]
        self.assertLess(np.max(abs(np.diff(lift_m, n=2))) * 120.**2, 2.)
        self.assertGreater(np.diff(lift_m)[15:-15].min(), .0005)
        np.testing.assert_allclose(rows[481], rows[480])
        for row in rows[1:360]:
            frames = controller.pads.tree.link_transforms(row[controller.pads.order], controller.base)
            for link, offset, radius in self.body.link_collision_spheres:
                low = frames[link][2, 3] + frames[link][2, :3] @ offset - radius
                self.assertGreater(low, .2005)

    def test_sparse_support_beats_dense_low_protected_surface_and_isolated_pixel(self) -> None:
        floor = self.env[self.env[:, 2] == .2][::5]
        protected = self.env[self.env[:, 2] > .2].copy()
        protected[:, 2] = .2 + .24 * (protected[:, 2] - .2)
        env = np.vstack((floor, np.tile(protected, (3, 1)), [0., -.12, .205]))
        frame = CloudFrame(0, self.targets, env[::-1], self.q)
        pair = _Pair.observe(frame)
        self.assertAlmostEqual(pair.center_m[2], .2)
        self.assertAlmostEqual(pair.obstacle_m[0, 0], .18)
        self.assertAlmostEqual(pair.obstacle_m[1, 2], .212)

    def test_invalid_fingertip_calibration_fails_before_replay(self) -> None:
        for tips in (("palm",) * 5, ("palm", *self.body.fingertip_links[1:])):
            with self.assertRaisesRegex(ValueError, "fingertip"):
                Candidate((replace(self.body, fingertip_links=tips),))

    def test_visual_shell_below_table_does_not_promote_the_lower_shelf_to_support(self) -> None:
        top = self.env[self.env[:, 2] == .2]
        lower = top - [0., 0., .046]
        masks = (self.targets[0] - [0., 0., .0045], self.targets[1] + [0., 0., .001])
        for height in (0., .071):
            offset = np.array([0., 0., height])
            frame = CloudFrame(0, tuple(p + offset for p in masks), np.vstack((lower, self.env)) + offset, self.q)
            pair = _Pair.observe(frame)
            self.assertAlmostEqual(pair.center_m[2], .2 + height)
            self.assertAlmostEqual(pair.obstacle_m[0, 0], .18)
            command = Candidate((self.body,))(frame)
            self.assertTrue(np.isfinite(command).all())

    def test_off_axis_pair_gets_a_reachable_vertical_lift_within_joint_speed_limits(self) -> None:
        angle = 1.5
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        targets = tuple((p - [0., -.12, .2]) @ turn.T + [-.13, -.02, .2] for p in self.targets)
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, targets, self.env, self.q))
        motion = candidate.motion
        points, _ = forward_kinematics(candidate.chain, motion.rows[:, :7], candidate.base)
        stroke = points[360] - points[motion.lift_tick]
        self.assertGreater(stroke[2], .125)
        self.assertLess(np.linalg.norm(stroke[:2]), .003)
        self.assertTrue(np.all(abs(np.diff(np.vstack((self.q, motion.rows)), axis=0)) <= candidate.step + 1e-8))

    def test_broad_pair_prefers_clear_preshape_and_demands_both_contact_faces(self) -> None:
        targets = tuple(p * [2., 1., 1.] for p in self.targets)
        pair = _Pair.observe(CloudFrame(0, targets, self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        goals = pair.goals(basis, .02)
        opened, closed = pair.center_m + goals @ basis.T
        error = pair.fit_error_m(opened, closed, goals, basis)
        blocked = opened.copy()
        blocked[0] += .018 * pair.axis
        self.assertGreater(pair.fit_error_m(blocked, closed, goals, basis), error + .005)
        missed = closed.copy()
        missed[0] -= .015 * pair.axis
        self.assertGreater(pair.fit_error_m(opened, missed, goals, basis), error + .010)
        missed = closed.copy()
        missed[1:] += .015 * pair.axis
        self.assertGreater(pair.fit_error_m(opened, missed, goals, basis), error + .010)

    def test_grasp_preserves_two_sided_low_contact_after_density_and_mask_changes(self) -> None:
        controller = Candidate((self.body,))
        for targets in (self.targets, tuple(p[::2] for p in reversed(self.targets))):
            frame = CloudFrame(0, targets, self.env[::-1], self.q)
            pair = _Pair.observe(frame)
            np.testing.assert_allclose(pair.center_m, [0., -.12, .2])
            self.assertAlmostEqual(pair.obstacle_m[0, 0], .18)
            plan = controller._plan(pair, self.q, pair.axis)
            row = plan.rows[plan.lift_tick - 1]
            pos, rot = forward_kinematics(controller.chain, row[:7], controller.base)
            ends = pos + controller.pads.evaluate(row[7:], rot)[0]
            self.assertLess(ends[0, 1], -.14)
            self.assertGreater(ends[2:4, 1].min(), -.10)
            self.assertLess(ends[:, 2].max(), .22)
            self.assertGreater(ends[:, 2].min(), .203)
            self.assertLess(ends[1, 0] * ends[-1, 0], 0.)

    def test_wrist_drift_opens_only_the_threatened_lane_and_unwinds_before_preload(self) -> None:
        def replay(sign: int, reverse: bool) -> np.ndarray:
            ctrl = Candidate((self.body,))
            ctrl(CloudFrame(0, self.targets, self.env, self.q))
            motion = ctrl.motion
            previous = motion.rows[motion.lift_tick - 116]
            shifts = []
            for tick in range(motion.lift_tick - 115, motion.lift_tick - 30):
                measured = motion.rows[tick - 1].copy()
                remaining = motion.lift_tick - tick
                if 60 < remaining <= 105 and sign:
                    pos, rot = forward_kinematics(ctrl.chain, measured[:7], ctrl.base)
                    goal = pos + sign * .021 * motion.basis[:, 0]
                    measured[:7] = inverse_kinematics(ctrl.chain, measured[:7], goal, rot, ctrl.base,
                                                      joint_limits_rad=ctrl.limits[:7], damping=.012)
                masks = self.targets
                if reverse and tick % 2:
                    masks = tuple(p[::-1] for p in reversed(masks))
                row = ctrl(CloudFrame(tick, masks, self.env, measured))
                nominal = motion.rows[tick]
                np.testing.assert_array_equal(row[:7], nominal[:7])
                if remaining > 105 or remaining == 31 or not sign:
                    np.testing.assert_array_equal(row, nominal)
                self.assertTrue(np.all(abs(row - previous) <= ctrl.step + 1e-8))
                self.assertTrue(np.all((row >= ctrl.limits[:, 0]) & (row <= ctrl.limits[:, 1])))
                palm, rotation = forward_kinematics(ctrl.chain, row[:7], ctrl.base)
                self.assertGreater(palm[2] + ctrl.pads.lowest_pad_m(row[7:], rotation), .2005)
                before = ctrl.pads.evaluate(nominal[7:], rotation)[0]
                after = ctrl.pads.evaluate(row[7:], rotation)[0]
                shifts.append((after - before) @ motion.basis[:, 0])
                previous = row
            return np.stack(shifts)

        np.testing.assert_allclose(replay(0, False), 0.)
        rear = replay(1, False)
        front = replay(-1, False)
        np.testing.assert_allclose(front, replay(-1, True))
        self.assertLess(rear[:, 0].min(), -.001)
        np.testing.assert_allclose(rear[:, 1:], 0.)
        self.assertGreater(front[:, 2:4].min(1).max(), .002)
        np.testing.assert_allclose(front[:, [0, 1, 4]], 0.)

    def test_retry_reverses_opposition_and_refits_the_moved_lower_face(self) -> None:
        near, far = self.targets
        moved = far - [0., .050, 0.], near + [.009, .047, 0.]
        pair = _Pair.observe(CloudFrame(0, moved, self.env, self.q))
        first = Candidate((self.body,))
        first.begin_retry(1)
        first(CloudFrame(0, moved, self.env, self.q))
        retry = first.motion
        self.assertLess(retry.basis[:, 0] @ pair.axis, -.9)
        self.assertGreater(abs(retry.basis[0, 0]), .1)
        second = Candidate((self.body,))
        second.begin_retry(1)
        reversed_masks = tuple(p[::-1] for p in reversed(moved))
        previous = self.q
        for tick in range(481):
            row = second(CloudFrame(tick, reversed_masks if tick % 2 == 0 else moved, self.env, previous))
            self.assertTrue(np.all(abs(row - previous) <= second.step + 1e-8))
            self.assertTrue(np.all((second.limits[:, 0] <= row) & (row <= second.limits[:, 1])))
            previous = row
        np.testing.assert_allclose(second.motion.rows, retry.rows)
        with self.assertRaisesRegex(ValueError, "fresh"):
            second.begin_retry(2)
        original = pair.goals(retry.basis, first.pads.spacing_m)
        updated = original.copy()
        self.assertTrue(pair.seat_goals(updated, retry.basis, first.pads.spacing_m, retry=True))
        np.testing.assert_array_equal(original[0], updated[0])
        self.assertGreater(updated[1, 0, 0], original[1, 0, 0])
        self.assertLess(updated[1, 3, 0], original[1, 3, 0])
        self.assertLess(np.ptp(updated[1, [0, 2, 3], 2]), .001)

    def test_retry_requires_both_targets_on_the_table_before_moving(self) -> None:
        for raised in ((0,), (1,), (0, 1)):
            ctrl = Candidate((self.body,))
            with self.assertRaisesRegex(ValueError, "positive"):
                ctrl.begin_retry(0)
            ctrl.begin_retry(1)
            masks = tuple(p + [0., 0., .025 if i in raised else 0.] for i, p in enumerate(self.targets))
            frame = CloudFrame(0, masks, self.env, self.q)
            with self.assertRaisesRegex(ValueError, "grounded"):
                ctrl.prepare(frame)
            np.testing.assert_array_equal(ctrl(frame), self.q)
            self.assertIsNone(ctrl.motion)

    def test_fingertip_chord_accounts_for_bevel_only_on_the_receding_edge(self) -> None:
        y_m = np.array([-.020, -.016, .020, .020])
        z_m = np.array([.001, .009, .001, .009])
        cloud = np.tile(np.column_stack((np.zeros(4), y_m, z_m)), (8, 1))
        edges = np.array([-.020, .020])
        for points in (cloud, cloud[::-1]):
            contact = _rim_edges(points, 0., .009, .008, edges)
            np.testing.assert_allclose(contact, [-.016, .020])
            np.testing.assert_array_equal(_rim_edges(points, .015, .009, .008, edges), edges)

    def test_degenerate_masks_and_missing_table_hold_the_bounded_reset_pose(self) -> None:
        first = self.targets[0]
        point = np.repeat(first[:1], 8, axis=0)
        limits = np.asarray(self.body.joint_limits_rad)
        initial = limits[:, 1] + .001
        for targets, env in (((first, first), self.env), ((first, point), self.env),
                             (self.targets, self.env[:0]), ((first, first[:0]), self.env)):
            controller = Candidate((self.body,))
            for tick in (0, 1, 480):
                row = controller(CloudFrame(tick, targets, env, initial))
                np.testing.assert_array_equal(row, limits[:, 1])
            self.assertIsNone(controller.motion)

    def test_stalled_lower_rims_reseat_an_opposed_grasp_before_the_same_hold(self) -> None:
        def replay(stalled: bool, error_rad: float, reverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
            ctrl = Candidate((self.body,))
            ctrl(CloudFrame(0, self.targets, self.env, self.q))
            motion = ctrl.motion
            nominal = motion.rows[motion.lift_tick:]
            position, _ = forward_kinematics(ctrl.chain, nominal[:, :7], ctrl.base)
            commands = []
            for i, rise_m in enumerate(position[:, 2] - position[0, 2]):
                measured = nominal[i].copy()
                if i:
                    measured[7:] = commands[-1][7:] - error_rad * np.sign(motion.pressure)
                surfaces = []
                for cloud in self.targets:
                    weight = (cloud[:, 2] - .2) / np.ptp(cloud[:, 2]) if stalled else 1.
                    target = cloud.copy()
                    target[:, 2] += weight * rise_m
                    surfaces.append(target)
                if reverse and i % 2:
                    surfaces = [p[::-1] for p in reversed(surfaces)]
                commands.append(ctrl(CloudFrame(i + motion.lift_tick, tuple(surfaces), self.env, measured)))
            rows = np.array(commands)
            self.assertTrue(np.all(abs(np.diff(rows, axis=0)) <= ctrl.step + 1e-8))
            wrist, _ = forward_kinematics(ctrl.chain, rows[:, :7], ctrl.base)
            self.assertGreaterEqual(wrist[:, 2].min(), position[0, 2] - .0001)
            np.testing.assert_array_equal(rows[-126:, :7], nominal[-126:, :7])
            return rows, wrist[:, 2]

        normal, normal_z = replay(False, .06)
        recovered, recovered_z = replay(True, .06)
        np.testing.assert_allclose(recovered, replay(True, .06, True)[0])
        self.assertGreater(np.max(normal_z - recovered_z), .010)
        self.assertLess(np.diff(recovered_z).min(), -.0001)
        self.assertGreater(np.linalg.norm(recovered[35, 7:] - normal[35, 7:]), .04)
        for lag in (0., .30):
            np.testing.assert_array_equal(replay(True, lag)[1], normal_z)

    def test_partial_transfer_reseats_both_faces_once_within_the_original_lift_budget(self) -> None:
        ctrl = Candidate((self.body,))
        ctrl(CloudFrame(0, self.targets, self.env, self.q))
        motion = ctrl.motion
        nominal = motion.rows.copy()
        lift = motion.lift_tick
        wrist, _ = forward_kinematics(ctrl.chain, nominal[lift:, :7], ctrl.base)
        for tick in range(lift, 355):
            gain_m = wrist[tick - lift, 2] - wrist[0, 2]
            targets = self.targets[0], self.targets[1] + [0., 0., gain_m]
            ctrl(CloudFrame(tick, targets[::-1] if tick % 2 else targets, self.env, nominal[tick]))
        self.assertTrue(ctrl.recovery.reseated)
        revised, _ = forward_kinematics(ctrl.chain, motion.rows[lift:, :7], ctrl.base)
        self.assertLess(np.diff(revised[:, 2]).min(), -.0001)
        self.assertGreaterEqual(revised[:, 2].min(), wrist[0, 2] - .0001)
        self.assertTrue(np.all(abs(np.diff(motion.rows[:, :7], axis=0)) <= ctrl.step[:7] + 1.e-9))
        np.testing.assert_array_equal(motion.rows[354:], nominal[354:])

    def test_slip_of_either_mask_adds_squeeze_with_no_change_to_arm_reference(self) -> None:
        def replay(dropped: int, swap: bool) -> np.ndarray:
            candidate = Candidate((self.body,))
            candidate(CloudFrame(0, self.targets, self.env, self.q))
            motion = candidate.motion
            measured = motion.rows[motion.lift_tick].copy()
            for tick in range(motion.lift_tick, motion.lift_tick + 60):
                pair = tuple(p - [0., 0., .013 if i == dropped and tick > motion.lift_tick + 10 else 0.]
                             for i, p in enumerate(self.targets))
                if swap and tick % 2:
                    pair = tuple(p[::-1] for p in reversed(pair))
                command = candidate(CloudFrame(tick, pair, self.env, measured))
            return command - motion.rows[tick]

        rigid = replay(-1, False)
        for i in range(2):
            response = replay(i, True)
            np.testing.assert_allclose(response, replay(i, False))
            np.testing.assert_array_equal(response[:7], np.zeros(7))
            self.assertGreater(np.linalg.norm(response), np.linalg.norm(rigid) + .03)

    def test_protected_surface_intersecting_closure_rejects_the_path(self) -> None:
        protected = self.targets[0] + [0., .003, .005]
        frame = CloudFrame(0, self.targets, np.vstack((self.env[:300], protected)), self.q)
        pair = _Pair.observe(frame)
        with self.assertRaisesRegex(ValueError, "blocked approach"):
            Candidate((self.body,))._plan(pair, self.q, pair.axis)

    def test_transverse_pinch_spans_both_masks_and_rejects_a_gap_beyond_thumb_span(self) -> None:
        candidate = Candidate((self.body,))
        pair = _Pair.observe(CloudFrame(0, self.targets, self.env, self.q))
        basis = np.column_stack(([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]))
        opened, closed = pair.transverse_goals(basis, candidate.pads.spacing_m)
        for j, target in enumerate(self.targets):
            lanes = slice(1 + j * 2, 3 + j * 2)
            outer = target[:, 0].max() - pair.center_m[0]
            self.assertTrue(np.all(opened[lanes, 0] > outer))
            self.assertTrue(np.all(closed[lanes, 0] < outer))
            y = closed[lanes, 1] + pair.center_m[1]
            self.assertTrue(np.all(y > target[:, 1].min()))
            self.assertTrue(np.all(y < target[:, 1].max()))
        separated = self.targets[0], self.targets[1] + [0., .04, 0.]
        with self.assertRaisesRegex(ValueError, "thumb span"):
            replace(pair, surfaces=separated).transverse_goals(basis, candidate.pads.spacing_m)

    def test_thin_rear_face_gets_additional_closure_before_lift(self) -> None:
        rear, front = self.targets
        thin = (rear - [0., 0., .2]) * [1., 1., .3] + [0., 0., .2]
        pair = _Pair.observe(CloudFrame(0, (thin, front), self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        opened, closed = pair.goals(basis, .02)
        normal = replace(pair, surfaces=self.targets).goals(basis, .02)
        np.testing.assert_allclose(opened[:, 0], normal[0, :, 0])
        self.assertGreater(closed[0, 0], normal[1, 0, 0] + .001)
        self.assertLess(closed[3, 0], normal[1, 3, 0] - .001)

    def test_unequal_height_pair_reduces_torque_by_aligning_opposing_rim_heights(self) -> None:
        rear, front = self.targets
        short = (rear - [0., 0., .2]) * [1., 1., .4] + [0., 0., .2]
        pair = _Pair.observe(CloudFrame(0, (short, front), self.env, self.q))
        for axis in (pair.axis, -pair.axis):
            basis = np.column_stack((axis, np.cross([0., 0., 1.], axis), [0., 0., 1.]))
            _, closed = pair.goals(basis, .02)
            self.assertLessEqual(abs(closed[0, 2] - closed[3, 2]), .00201)
            self.assertGreater(closed[:, 2].min(), .003)

    def test_unbalanced_gap_advances_only_the_distant_pad_before_the_same_final_pinch(self) -> None:
        ctrl = Candidate((self.body,))
        pair = _Pair.observe(CloudFrame(0, self.targets, self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        hands, palms, rotation = ctrl.pads.fit(pair.goals(basis, .02), self.q[7:])
        positions = pair.center_m + np.linspace(*palms, 5) @ basis.T
        regular = np.linspace(*hands, 5)
        close = regular.copy()
        shifted = replace(pair, surfaces=(self.targets[0] + pair.axis * .012, self.targets[1]))
        ctrl._synchronize(shifted, basis, basis @ rotation, positions, close)
        np.testing.assert_array_equal(close[[0, -1]], regular[[0, -1]])
        np.testing.assert_array_equal(close[:, 3:], regular[:, 3:])
        self.assertGreater(np.linalg.norm(close[2] - regular[2]), .01)
        self.assertTrue(np.all(np.diff(close, axis=0) * (hands[1] - hands[0]) >= -1e-9))

    def test_low_wide_pair_descends_clear_of_front_rim_with_two_engaged_lanes(self) -> None:
        flat = tuple((p - [0., 0., .2]) * [1.15, 1., .45] + [0., 0., .2] for p in self.targets)
        pair = _Pair.observe(CloudFrame(0, flat, self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        opened, closed = pair.goals(basis, .02)
        front = (flat[1] - pair.center_m) @ basis
        edge = front[:, 0].max()
        for lane in (2, 3):
            self.assertGreater(opened[lane, 0], edge + .010)
            self.assertLess(closed[lane, 0], edge - .006)
            self.assertLess(closed[lane, 2], .5 * front[:, 2].max())
        self.assertLess(closed[2, 1], 0.)
        self.assertGreater(closed[3, 1], 0.)
        swapped = _Pair.observe(CloudFrame(0, tuple(p[::-1] for p in flat[::-1]), self.env, self.q))
        np.testing.assert_allclose(swapped.goals(basis, .02), [opened, closed])

    def test_folded_guard_clears_either_side_and_keeps_the_opposing_pads_active(self) -> None:
        candidate = Candidate((self.body,))
        pair = _Pair.observe(CloudFrame(0, self.targets, self.env, self.q))
        original = candidate._plan(pair, self.q, pair.axis)
        for side, guard in ((-1., 4), (1., 1)):
            center = np.array([side * .039, -.115, .215])
            extent = np.array([.004, .012, .015])
            blocked = replace(pair, obstacle_m=np.stack((center - extent, center + extent)))
            self.assertFalse(candidate._clear(original.rows[::4], blocked))
            plan = candidate._plan(blocked, self.q, pair.axis)
            self.assertTrue(candidate._clear(plan.rows[:360], blocked))
            joints = candidate.pads.cols[candidate.pads.rows == guard]
            np.testing.assert_array_equal(plan.pressure[joints], 0.)
            np.testing.assert_array_equal(plan.brace[:, joints], 0.)
            self.assertGreater(np.linalg.norm(plan.pressure), .1)
            self.assertTrue(np.all(abs(np.diff(np.vstack((self.q, plan.rows)), axis=0)) <= candidate.step + 1e-8))
            np.testing.assert_allclose(plan.rows[:, :7], original.rows[:, :7])

    def test_four_finger_front_contact_closes_below_the_lower_third_of_a_broad_face(self) -> None:
        wide = tuple(p * [2., 1., 1.] for p in self.targets)
        pair = _Pair.observe(CloudFrame(0, wide, self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        opened, closed = pair.goals(basis, .02)
        self.assertTrue(np.all(closed[1:, 2] < .044 / 3.))
        self.assertLess(closed[0, 2], .030 / 3.)
        self.assertTrue(np.all(opened[1:, 0] > .044 + .015))
        self.assertTrue(np.all(closed[1:, 0] < .044 - .012))
        self.assertGreater(closed[0, 0], -.041 + .012)

    def test_sideways_roll_engages_the_guard_on_the_escape_side(self) -> None:
        for sign in (-1., 1.):
            candidate = Candidate((self.body,))
            candidate(CloudFrame(0, self.targets, self.env, self.q))
            motion = candidate.motion
            measured = motion.rows[motion.lift_tick]
            pos, rot = forward_kinematics(candidate.chain, measured[:7], candidate.base)
            for i in range(65):
                shift = [.008 * sign if i > 30 else 0., 0., 0.]
                pair = tuple(p + shift for p in self.targets)
                if i % 2:
                    pair = tuple(p[::-1] for p in reversed(pair))
                row = candidate(CloudFrame(motion.lift_tick + i, pair, self.env, measured))
                if i == 30:
                    before = pos + candidate.pads.evaluate(row[7:], rot)[0]
                if i > 30:
                    self.assertLessEqual(np.max(abs(row[7:] - last[7:])), .00601)
                last = row
            after = pos + candidate.pads.evaluate(row[7:], rot)[0]
            guard = np.argmax(sign * before[:, 0])
            self.assertLess(sign * (after[guard, 0] - before[guard, 0]), -.00005)
            np.testing.assert_allclose(after[0], before[0])

    def test_loaded_grasp_keeps_preload_but_relaxes_on_excess_tracking_error(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.env, self.q))
        motion = candidate.motion
        nominal = motion.rows[motion.lift_tick]
        for i in range(80):
            measured = nominal.copy()
            if i >= 30:
                measured[7:] -= (.10 if i < 55 else .34) * direction
            cmd = candidate(CloudFrame(motion.lift_tick + i, self.targets, self.env, measured))
            correction = cmd[7:] - nominal[7:]
            if i == 29:
                direction = np.sign(correction)
                preload = np.linalg.norm(correction)
                self.assertGreater(preload, .08)
            if i == 54:
                self.assertGreaterEqual(np.linalg.norm(correction), .95 * preload)
        self.assertLess(np.linalg.norm(correction), .02)

    def test_preload_precedes_liftoff_only_for_unresisted_digits(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.env, self.q))
        motion = candidate.motion
        constrained = 7 + candidate.pads.cols[candidate.pads.rows == 3]
        free = 7 + candidate.pads.cols[candidate.pads.rows == 2]
        for tick in range(motion.lift_tick - 20, motion.lift_tick):
            measured = motion.rows[tick - 1].copy()
            measured[constrained] -= .08 * np.sign(motion.pressure[constrained - 7])
            row = candidate(CloudFrame(tick, self.targets[::-1], self.env, measured))
            np.testing.assert_allclose(row[:7], motion.rows[tick, :7])
        np.testing.assert_allclose(row[constrained], motion.rows[tick, constrained])
        self.assertGreater(np.linalg.norm(row[free] - motion.rows[tick, free]), .03)

    def test_closure_refits_the_receding_face_before_lift_without_chasing_it_with_the_wrist(self) -> None:
        def close(shift_m: float, reverse: bool) -> np.ndarray:
            ctrl = Candidate((self.body,))
            ctrl(CloudFrame(0, self.targets, self.env, self.q))
            motion = ctrl.motion
            previous = motion.rows[motion.lift_tick - 31]
            for tick in range(motion.lift_tick - 30, motion.lift_tick):
                masks = self.targets[0], self.targets[1] - [0., shift_m, 0.]
                if reverse and tick % 2:
                    masks = tuple(p[::-1] for p in reversed(masks))
                row = ctrl(CloudFrame(tick, masks, self.env, previous))
                self.assertTrue(np.all(abs(row - previous) <= ctrl.step + 1e-8))
                np.testing.assert_array_equal(row[:7], motion.rows[tick, :7])
                previous = row
            pos, rot = forward_kinematics(ctrl.chain, row[:7], ctrl.base)
            return pos + ctrl.pads.evaluate(row[7:], rot)[0]

        steady = close(0., False)
        moved = close(.016, True)
        np.testing.assert_allclose(moved, close(.016, False))
        np.testing.assert_allclose(moved[0], steady[0])
        self.assertLess(moved[2:4, 1].mean(), steady[2:4, 1].mean() - .001)

    def test_shallow_thumb_purchase_lowers_opposing_lanes_without_changing_the_opening(self) -> None:
        pair = _Pair.observe(CloudFrame(0, self.targets, self.env, self.q))
        basis = np.column_stack((pair.axis, np.cross([0., 0., 1.], pair.axis), [0., 0., 1.]))
        goals = pair.goals(basis, .020)
        self.assertFalse(pair.seat_goals(goals, basis, .020, retry=False))
        goals[1, 0, 0] -= .010
        before = goals.copy()
        self.assertTrue(pair.seat_goals(goals, basis, .020, retry=False))
        np.testing.assert_array_equal(before[0], goals[0])
        self.assertGreater(goals[1, 0, 0] - before[1, 0, 0], .004)
        self.assertTrue(np.all(goals[1, 2:4, 0] < before[1, 2:4, 0]))
        self.assertTrue(np.all(goals[1, [0, 2, 3], 2] < before[1, [0, 2, 3], 2]))

    def test_seated_closure_takes_up_only_the_receding_finger_lane(self) -> None:
        controller = Candidate((self.body,))
        controller(CloudFrame(0, self.targets, self.env, self.q))
        motion = replace(controller.motion, seated=True)
        q = motion.rows[motion.lift_tick]
        pos, rot = forward_kinematics(controller.chain, q[:7], controller.base)
        pads = (pos + controller.pads.evaluate(q[7:], rot)[0]) @ motion.basis
        patch = np.column_stack((np.zeros(12), np.linspace(-.002, .002, 12), np.zeros(12)))
        rear = patch + pads[0] - [.008, 0., 0.]
        front = np.vstack((patch + pads[2] - [.004, 0., 0.], patch + pads[3] + [.008, 0., 0.]))
        clouds = front @ motion.basis.T, rear @ motion.basis.T
        controller._take_up_gap(CloudFrame(motion.lift_tick - 3, clouds, self.env, q), motion)
        lanes = controller.pads
        free = lanes.cols[lanes.rows == 2]
        self.assertTrue(np.all(controller.takeup[free] > .35))
        np.testing.assert_array_equal(np.delete(controller.takeup, free), 0.)

    def test_fresh_retry_refits_moved_masks_and_holds_through_local_tick_480(self) -> None:
        controller = Candidate((self.body,))
        controller(CloudFrame(0, self.targets, self.env, self.q))
        with self.assertRaisesRegex(ValueError, "frame tick"):
            controller(CloudFrame(481, self.targets, self.env, self.q))
        controller = Candidate((self.body,))
        controller.begin_retry(2)
        q = self.q
        moved = tuple(p + [.008, -.003, 0.] for p in self.targets)
        low, high = np.asarray(self.body.joint_limits_rad).T
        commands = []
        for tick in range(481):
            masks = moved if tick % 2 else tuple(p[::-1] for p in reversed(moved))
            row = controller(CloudFrame(tick, masks, self.env, q))
            self.assertTrue(np.all((row >= low + .0001) & (row <= high - .0001)))
            self.assertTrue(np.all(abs(row - q) <= controller.step + 1.e-9))
            commands.append(row)
            q = row
        np.testing.assert_allclose(controller.scene.center_m, [.008, -.123, .200])
        xyz_m, _ = forward_kinematics(controller.chain, np.array(commands)[:, :7], controller.base)
        self.assertGreater(xyz_m[-121:, 2].min() - xyz_m[:, 2].min(), .120)
        self.assertLess(np.ptp(xyz_m[-121:], axis=0).max(), 1.e-8)

    def test_shallow_or_overlapping_faces_expand_yaw_search_independently_of_mask_order(self) -> None:
        a, b = self.targets
        flat = tuple((p - [0., 0., .2]) * [1., 1., .24] + [0., 0., .2] for p in self.targets)
        overlap = a, b - [0., .030, 0.]
        for masks, expected, low in ((self.targets, False, False), (flat, True, True), (overlap, True, False)):
            for targets in (masks, masks[::-1]):
                pair = _Pair.observe(CloudFrame(0, targets, self.env, self.q))
                self.assertEqual(pair.needs_alignment(.020), expected)
                self.assertEqual(pair.flat(), low)

    def test_flat_enclosure_seats_outer_guards_above_the_table_and_below_the_rim(self) -> None:
        flat = tuple((p - [0., 0., .2]) * [1.4, 1., .012 / np.ptp(p[:, 2])] + [0., 0., .2]
                     for p in self.targets)
        controller = Candidate((self.body,))
        controller(CloudFrame(0, flat, self.env, self.q))
        motion = controller.motion
        rows = motion.rows[motion.closing:motion.lift_tick + 1]
        positions, rotations = forward_kinematics(controller.chain, rows[:, :7], controller.base)
        for row, pos, rot in zip(rows, positions, rotations, strict=True):
            self.assertGreater(pos[2] + controller.pads.lowest_pad_m(row[7:], rot), .2)
        pads = positions[-1] + controller.pads.evaluate(rows[-1, 7:], rotations[-1])[0]
        self.assertLess(pads[:, 2].max(), .209)

    def test_narrow_waist_only_redirects_widely_separated_pinches_to_opposition(self) -> None:
        first, second = self.targets
        stem = first.copy()
        stem[abs(first[:, 1] + .145) < .012, 0] *= .25
        far = second + [0., .04, 0.]
        for targets, expected in (((first, far), False), ((stem, second), False),
                                  ((stem, far), True), ((far, stem), True)):
            bounds = np.array([[p.min(0), p.max(0)] for p in targets])
            self.assertEqual(_narrow_waist(targets, bounds, .008), expected)

    def test_parallel_flat_parts_close_across_common_faces_despite_offset_and_rotation(self) -> None:
        surface = (self.targets[0] - [0., -.145, .215]) / [.018, .016, .015]
        for angle_rad, scale in ((.4, .8), (-.7, 1.1)):
            axis = np.array([np.cos(angle_rad), np.sin(angle_rad), 0.])
            side = np.cross([0., 0., 1.], axis)
            basis = np.column_stack((axis, side, [0., 0., 1.]))
            points = surface * [.006, .035, .005] * scale
            targets = tuple((points + sign * scale * np.array([.015, .009, 0.])) @ basis.T
                            + [0., -.12, .2 + .005 * scale] for sign in (-1., 1.))
            for masks in (targets, targets[::-1]):
                pair = _Pair.observe(CloudFrame(0, masks, self.env, self.q))
                self.assertGreater(abs(pair.parallel_faces() @ axis), .99)
                goals = pair.parallel_goals(basis, .020)
                np.testing.assert_allclose(goals[:, 0, 1], 0., atol=1.e-9)
                self.assertLess(goals[0, 0, 0], -.021 * scale)
                self.assertGreater(goals[0, 1:, 0].min(), .021 * scale)
                self.assertGreater(goals[1, 0, 0], goals[0, 0, 0])
                self.assertLess(goals[1, 1:, 0].max(), goals[0, 1:, 0].min())

    def test_waist_search_requires_room_for_two_pads_between_targets(self) -> None:
        first, second = self.targets
        stem = first.copy()
        stem[abs(first[:, 1] + .145) < .012, 0] *= .25
        for radius_m in (.006, .009):
            for diameters, expected in ((1.75, False), (2.25, True)):
                gap_m = 2. * radius_m * diameters
                shift_m = gap_m - (second[:, 1].min() - first[:, 1].max())
                masks = stem, second + [0., shift_m, 0.]
                bounds = np.array([[p.min(0), p.max(0)] for p in masks])
                self.assertEqual(_narrow_waist(masks, bounds, radius_m), expected)

    def test_shared_thumb_edge_tracks_the_seam_and_rejects_disjoint_lanes(self) -> None:
        thin = (self.targets[0] - [0., 0., .2]) * [1., 1., .3] + [0., .007, .2]
        high = self.targets[1] - [.003, .007, 0.]
        for masks in ((thin, high), (high[::-1], thin[::-1])):
            pair = _Pair.observe(CloudFrame(0, masks, self.env, self.q))
            edge, cost = pair.shared_edge(np.eye(3), .020)
            self.assertLess(cost, .008)
            self.assertLess(edge[2], thin[:, 2].max() - .2)
            for cloud in masks:
                self.assertLess(np.linalg.norm(cloud - pair.center_m - edge, axis=1).min(), .009)
            separated = thin, high + [0., .04, 0.]
            pair = _Pair.observe(CloudFrame(0, separated, self.env, self.q))
            self.assertIsNone(pair.shared_edge(np.eye(3), .020))

    def test_overhang_requires_an_upper_surface_crossing_the_gap_between_bases(self) -> None:
        rear, front = self.targets
        axis = np.array([0., 1., 0.])
        lip = rear[rear[:, 2] > .22] + [0., .025, 0.]
        targets = (np.vstack((rear, lip)), front)
        for masks in (targets, targets[::-1]):
            pair = _Pair.observe(CloudFrame(0, masks, self.env, self.q))
            self.assertAlmostEqual(pair.overhang_m(axis), .010)
            self.assertEqual(pair.overhang_m(-axis), 0.)

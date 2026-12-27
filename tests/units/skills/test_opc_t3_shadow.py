from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics
from skills import CloudAttempt, CloudFrame, make_cloud_candidate
from skills.opc_t3_shadow import Candidate, _Clutter, _Pads, _contact_fit, _near_sections, _sections, _support, _surface


def _calibration() -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain()
    zero = (0., 0., 0.)
    joints = []
    parent = "base"
    for name, origin, axis in zip(chain.arm_joint_names, chain.origins, chain.axes, strict=True):
        joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis, (-3., 3.), 2.6))
        parent = name
    joints.append(KinematicJointSpec("tool", parent, "palm", "fixed", chain.palm_offset, zero))
    tips = []
    spheres = [("palm", (0., 0., .05), .022)]
    for i, digit in enumerate(("FF", "MF", "RF", "LF", "TH")):
        parent = "palm"
        for j in range(5 if i >= 3 else 4, 0, -1):
            name = f"rh_{digit}J{j}"
            axis = (0., 1., 0.)
            origin = (0., 0., .033 if j == 2 else .025) if j <= 2 else zero
            limits = (0., 1.57)
            if j >= 4:
                axis, limits = (1., 0., 0.), (-.34, .34)
            if parent == "palm":
                origin = (.046, -.02, .02) if i == 4 else (0., (i - 1.5) * .021, .085)
            joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis, limits, 4.))
            parent = name
        tips.append(f"{digit}_tip")
        spheres.append((tips[-1], zero, .007))
        joints.append(KinematicJointSpec(tips[-1], parent, tips[-1], "fixed", (0., 0., .022), zero))
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec(
        "shadow", "right", Pose7D(zero, (1., 0., 0., 0.)), tuple(j.name for j in active),
        tuple(j.limits_rad for j in active), "palm", tuple(tips), 7, 22, tuple(joints), tuple(spheres),
    )


class TestShadowClutter(unittest.TestCase):
    def setUp(self) -> None:
        self.body = _calibration()
        self.q = np.r_[0., .20, 0., 1.25, 0., .9, 0., np.zeros(22)]
        self.table = np.array(list(product(np.linspace(.23, .84, 25), np.linspace(-.25, .25, 25), [0.])))
        self.target = np.array(list(product((.54, .58), np.linspace(-.05, .05, 17), np.linspace(0., .046, 9))))

    def test_rising_target_keeps_original_grip_after_gateway_window(self) -> None:
        gateway = make_cloud_candidate("T3", "shadow", (self.body,), simulated=True, max_ticks=3600)
        q = self.q
        limits = np.asarray(self.body.joint_limits_rad)
        rates = np.array([joint.velocity_limit_rad_s for joint in self.body.kinematic_joints
                          if joint.joint_type != "fixed"])
        for tick in range(702):
            cloud = self.target + [0., 0., .12 * np.clip((tick - 275) / 95., 0., 1.)]
            previous = q
            q = gateway.step(tick, cloud, self.table, previous)
            self.assertTrue(np.all(abs(q - previous) <= rates / 120. + 1e-10))
            self.assertTrue(np.all(q >= limits[:, 0]))
            self.assertTrue(np.all(q <= limits[:, 1]))
            if gateway.finished:
                break
        self.assertTrue(gateway.finished)
        self.assertGreaterEqual(tick, 480)

    def test_low_mask_outliers_do_not_move_the_support_to_the_table_underside(self) -> None:
        environment = np.vstack((self.table, self.table - [0., 0., .034]))
        for points in (environment, environment[::-1]):
            self.assertEqual(_support(points, -.0075), 0.)

    def test_dual_view_overlap_cannot_turn_dense_clutter_into_the_support(self) -> None:
        block = np.tile([.56, .09, .035], (8000, 1))
        environment = np.vstack((block, self.table))
        self.assertEqual(_support(environment, .036), 0.)
        clutter = _Clutter(environment[::-1], np.array([.56, 0., .022]), 0.)
        clear, blocked = clutter.gap(np.array([[[.56, -.09, .022], [.56, .09, .022]]]), np.full(2, .007))[0]
        self.assertGreater(clear, .01)
        self.assertLess(blocked, 0.)

    def test_opposing_pads_follow_offset_sidewalls_below_a_wide_upper_flange(self) -> None:
        sign = np.array([-1., 1., 1., 1., 1.])
        tips = np.zeros((9, 5, 3))
        tips[:, :, 0] = np.linspace(.052, .021, 9)[:, None] * sign
        tips[:, :, 1] = [0., -.03, -.01, .01, .03]
        tips[:, :, 2] = .022
        body = np.array(list(product((-.032, .032), np.linspace(-.045, .045, 41), (.019, .024))))
        flange = np.array(list(product((-.045, .045), np.linspace(-.045, .045, 41), (.054, .06))))
        self.assertEqual(_contact_fit(np.vstack((body, flange)), tips, sign), (0., 0.))
        for displacement in (-.011, .011):
            surface = np.vstack((body + [displacement, 0., 0.], flange))
            shift, _ = _contact_fit(surface, tips, sign)
            self.assertGreater(shift * np.sign(displacement), .005)
            self.assertLessEqual(abs(shift), .008)
            self.assertEqual(_contact_fit(surface[::-1], tips, sign), _contact_fit(surface, tips, sign))
        self.assertEqual(_contact_fit(flange, tips, sign), (0., 0.))

    def test_partial_wall_without_thumb_contact_costs_more_than_opposed_contacts(self) -> None:
        sign = np.array([-1., 1., 1., 1., 1.])
        tips = np.zeros((9, 5, 3))
        tips[:, :, 0] = np.linspace(.050, .020, 9)[:, None] * sign
        tips[:, :, 1] = [0., -.03, -.01, .01, .03]
        tips[:, :, 2] = .02
        target = np.array(list(product((-.030, .030), np.linspace(-.05, .05, 51), (.015, .025))))
        cost = _contact_fit(target, tips, sign)[1]
        tips[:, 0, 1] = .075
        self.assertGreater(_contact_fit(target, tips, sign)[1], cost)

    def test_stalled_arm_stops_advancing_and_thumb_drive_keeps_limit_margin(self) -> None:
        controller = Candidate((self.body,))
        controller.last_rad = self.q.copy()
        target = self.q.copy()
        target[2:5] += .6
        target[-1] = controller.limits[-1, 1]
        measured = self.q.copy()
        for _ in range(42):
            command = controller._track(measured, target)
            measured[2:4] = command[2:4]
        self.assertLess(command[4] - measured[4], .09)
        self.assertLess(command[-1] - measured[-1], .15)
        measured[4] -= .23
        held = controller._track(measured, target)
        self.assertLess(held[4], command[4])
        np.testing.assert_array_equal(held[2:4], command[2:4])
        for _ in range(82):
            measured = controller._track(held, target)
            held = measured
        np.testing.assert_allclose(held[2:5], target[2:5])
        self.assertGreater(held[-1], target[-1] - .03)
        self.assertLess(held[-1], target[-1] - .01)

    def test_closed_grip_reserves_three_finger_steps_and_two_thumb_steps_at_flexion_stops(self) -> None:
        controller = Candidate((self.body,))
        controller.last_rad = self.q.copy()
        target = self.q.copy()
        joints = [i for i, name in enumerate(self.body.joint_names)
                  if name.endswith(("FFJ2", "MFJ2", "RFJ2", "LFJ2", "THJ5"))]
        target[joints] = controller.limits[joints, 1]
        measured = self.q.copy()
        for _ in range(80):
            measured = controller._track(measured, target)
        steps = np.array([2. if self.body.joint_names[i].endswith("THJ5") else 3. for i in joints])
        np.testing.assert_allclose(target[joints] - measured[joints], steps * controller.step_rad[joints])
        np.testing.assert_array_equal(measured[:7], self.q[:7])

    def test_distal_fingers_back_off_a_measured_stop_while_preserving_arm_position(self) -> None:
        controller = Candidate((self.body,))
        goal = self.q.copy()
        distal = np.array([i for i, name in enumerate(self.body.joint_names) if name.endswith("J1")])
        goal[distal] = controller.limits[distal, 1]
        controller.last_rad = goal.copy()
        controller.last_rad[distal] -= .024
        row = controller._track(goal, goal)
        self.assertTrue((row[distal] < goal[distal] - .03).all())
        np.testing.assert_array_equal(row[:7], goal[:7])

    def test_horizontal_reserve_closes_the_aperture_without_rolling_over_the_edge(self) -> None:
        pads = _Pads(self.body, self.q)
        arc = pads.seat(.055, .048, 32.)
        delta = pads.squeeze(arc.closed_rad, arc.rotation, arc.wrist_m)
        actual = pads._fk(arc.closed_rad + delta, arc.rotation)[0] + arc.wrist_m
        travel = actual[:5] - arc.sweep_m[-1, :5]
        self.assertLess(travel[pads.thumb, 0] * pads.sign[pads.thumb], -.001)
        self.assertGreaterEqual(np.count_nonzero(travel[:, 0] * pads.sign < -.001), 3)
        self.assertLess(abs(travel[:, 2]).max(), .002)
        self.assertGreaterEqual((actual[:, 2] - pads.radii_m).min(), -.0005)

    def test_approach_brakes_residual_motion_and_damps_offset_before_closing(self) -> None:
        controller = Candidate((self.body,))
        lower_plane = self.table - [0., 0., .045]
        controller(CloudFrame(0, (self.target,), lower_plane, self.q))
        motion = controller.motion
        self.assertIsNotNone(motion)
        self.assertGreaterEqual(controller.floor_m, self.target[:, 2].min() - .003)
        grasp = motion.grip
        goal = motion.path_rad[motion.close].copy()
        offset = grasp.rotation.T @ (grasp.sweep_m[0, :5].mean(0) - grasp.xyz_m)

        def position(row: np.ndarray) -> np.ndarray:
            p, rotation = forward_kinematics(controller.chain, row[None, :7], controller.base)
            return p[0] + rotation[0] @ offset

        baseline = position(goal)
        for direction in (-1., 1.):
            shift = np.array([direction * .014, 0., 0.])
            measured = goal.copy()
            controller.previous_m = None
            controller.velocity_m_s.fill(0.)
            for back in range(6, -1, -1):
                xyz = grasp.xyz_m + shift + [0., 0., back * .004]
                q, error = controller._ik(goal[None, :7], xyz[None], grasp.rotation[None])
                self.assertLess(error[0], .001)
                measured[:7] = q[0]
                frame = CloudFrame(motion.close - back, (self.target,), lower_plane, measured)
                command = goal.copy()
                controller._settle(frame, motion, command)
            response = position(command) - baseline
            self.assertLess(response[0] * direction, -.003)
            self.assertGreater(response[2], .005)
            np.testing.assert_array_equal(command[7:], goal[7:])
            self.assertLessEqual(np.max(abs(command - goal)), .038001)
            controller.last_rad = measured.copy()
            stalled = measured.copy()
            stalled[0] += .14
            held = controller._track(stalled, command)
            np.testing.assert_array_equal(held[1:7], measured[1:7])

    def test_robust_short_axis_ignores_uneven_sampling_and_a_mask_outlier(self) -> None:
        angle = .47
        c, s = np.cos(angle), np.sin(angle)
        rotated = self.target @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        cloud = np.vstack((rotated, np.tile(rotated[:80], (15, 1)), [.1, .3, .2]))
        section = _sections(_surface(cloud), .046)[0]
        self.assertAlmostEqual(section.width_m, .04, delta=.003)
        self.assertAlmostEqual(np.sin(section.yaw_rad - angle), 0., delta=.035)

    def test_acquisition_pairs_a_free_pad_with_a_stalled_opponent_and_respects_new_clutter(self) -> None:
        controller = Candidate((self.body,))
        controller(CloudFrame(0, (self.target,), self.table, self.q))
        motion = controller.motion
        self.assertIsNotNone(motion)
        grip = motion.grip
        across = (grip.rotation @ grip.arc.rotation.T)[:, 0]
        tick = (motion.close + motion.lift) // 2
        command = motion.path_rad[tick]
        stroke = grip.arc.closed_rad - grip.arc.open_rad
        thumb = controller.pads.drives[controller.pads.thumb]
        measured = command.copy()
        measured[7:][thumb] -= .105 * np.sign(stroke[thumb])
        controller.last_rad = command.copy()
        shift = .010 * across
        target = self.target + shift
        palm, rotation = forward_kinematics(controller.chain, measured[None, :7], controller.base)
        tips = controller.pads._fk(measured[7:], rotation[0])[0][:5] + palm[0]

        def acquire(points: np.ndarray, clutter: np.ndarray) -> np.ndarray:
            frame = CloudFrame(tick, (points,), clutter, measured)
            result = command.copy()
            controller._acquire(frame, motion, controller.initial_m + shift, result)
            np.testing.assert_array_equal(result[:7], command[:7])
            return (result[7:] - command[7:]) * np.sign(stroke)

        response = acquire(target, self.table)
        self.assertTrue((response[thumb] <= 0.).all())
        self.assertLess(response[thumb].min(), -.001)
        controller.approach_rad.fill(0.)
        np.testing.assert_array_equal(response, acquire(target[::-1], self.table[::-1]))
        controller.approach_rad.fill(0.)
        measured[:] = command
        controller.last_rad = command.copy()
        shift *= -1.
        free = acquire(self.target + shift, self.table)
        self.assertGreater(free[~thumb].max(), .001)
        blocked = acquire(self.target + shift, np.vstack((self.table, tips[0] + [0., 0., .02])))
        self.assertLessEqual(blocked.max(), 0.)

    def test_retry_repeats_the_exposed_strip_until_new_clutter_blocks_it(self) -> None:
        def plan(target: np.ndarray, clutter: np.ndarray, retry: int) -> Candidate:
            controller = Candidate((self.body,))
            if retry:
                controller.begin_retry(retry)
            controller(CloudFrame(0, (target,), clutter, self.q))
            self.assertIsNotNone(controller.motion)
            return controller

        first = plan(self.target, self.table, 0)
        retry = plan(self.target, self.table, 1)
        other = plan(self.target, self.table, 2)
        self.assertGreater(abs(retry.motion.grip.xyz_m[1] - other.motion.grip.xyz_m[1]), .015)
        repeat = plan(self.target[::-1], self.table[::-1], 1)
        np.testing.assert_array_equal(retry.motion.path_rad, repeat.motion.path_rad)
        opening = retry.motion.grip.sweep_m[0, retry.pads.thumb]
        original = first.motion.grip.sweep_m[0, first.pads.thumb]
        self.assertGreater(abs(opening[1] - original[1]), .012)
        block = opening + np.array([[0., 0., h] for h in (.002, .012, .024)])
        clutter = np.vstack((self.table, block))
        moved = plan(self.target, clutter, 1)
        swept = moved.motion.grip.sweep_m
        self.assertGreater(np.linalg.norm(swept[0, moved.pads.thumb] - opening), .015)
        self.assertGreaterEqual(moved.field.gap(swept, moved.pads.radii_m).min(), .002)
        self.assertLess(moved.field.gap(retry.motion.grip.sweep_m, retry.pads.radii_m).min(), 0.)
        self.assertGreater((swept[:, :, 2] - moved.pads.radii_m).min(), 0.)
        with self.assertRaises(ValueError):
            moved.begin_retry(2)

    def test_retry_unloads_only_the_stalled_finger_before_lift(self) -> None:
        controller = Candidate((self.body,))
        controller.begin_retry(1)
        controller(CloudFrame(0, (self.target,), self.table, self.q))
        motion = controller.motion
        self.assertIsNotNone(motion)
        measured = motion.path_rad[motion.close].copy()
        arc = motion.grip.arc
        direction = np.sign(arc.closed_rad - arc.open_rad)
        finger = controller.pads.drives[0]
        controller.last_rad = measured.copy()
        stalled = np.argmax(abs(arc.closed_rad - arc.open_rad) * finger)
        controller.last_rad[7 + stalled] += direction[stalled] * .11
        goal = motion.path_rad[motion.lift].copy()
        frame = CloudFrame(motion.close + 6, (self.target,), self.table, measured)
        before = goal.copy()
        controller._unload(frame, motion, goal)
        self.assertTrue(controller.jammed[0])
        self.assertTrue(np.all(((goal[7:] - measured[7:]) * direction)[finger] <= 0.))
        np.testing.assert_array_equal(before[7:][~finger], goal[7:][~finger])
        np.testing.assert_array_equal(before[:7], goal[:7])
        controller.last_rad = measured.copy()
        controller._unload(frame, motion, before)
        self.assertFalse(controller.jammed.any())

    def test_compact_pinch_seats_below_the_lip_with_clear_pad_spheres(self) -> None:
        spheres = tuple((link, pos, .014 if link in self.body.fingertip_links else radius)
                        for link, pos, radius in self.body.link_collision_spheres)
        pads = _Pads(replace(self.body, link_collision_spheres=spheres), self.q)
        arc = pads.seat(.105, .014, 25., compact=True)
        heights = arc.sweep_m[:, :, 2]
        self.assertGreaterEqual((heights - pads.pad_radii_m).min(), .0005 - 1.e-10)
        self.assertGreaterEqual((heights - pads.radii_m).min(), -.003 - 1.e-10)
        self.assertLess(np.median(heights[4, :5]), .014)

    def test_low_rectangular_edge_preserves_bilateral_finger_travel(self) -> None:
        cloud = np.array(list(product((.53, .59), np.linspace(-.06, .06, 29), np.linspace(0., .018, 7))))
        controller = Candidate((self.body,))
        controller(CloudFrame(0, (cloud,), self.table, self.q))
        self.assertIsNotNone(controller.motion)
        grip = controller.motion.grip
        sweep = grip.sweep_m[:, :5]
        self.assertFalse(grip.arc.rounded)
        self.assertTrue((np.abs(sweep[0, :, 0] - .56) > .03).all())
        self.assertTrue((np.abs(sweep[-1, :, 0] - .56) < .029).all())
        self.assertLess(sweep[-1, :, 2].max(), .018)
        self.assertGreater((grip.sweep_m[:, :, 2] - controller.pads.radii_m).min(), 0.)

    def test_alternate_grips_follow_the_near_side_without_using_point_correspondence(self) -> None:
        edge = np.array(list(product(np.linspace(.52, .60, 17), np.linspace(-.06, .06, 17), (0., .019))))
        center = np.array([.56, 0.])
        for base in (np.array([0., .21, 0.]), np.array([.95, -.32, 0.])):
            candidates = _near_sections(edge, base)
            reversed_order = _near_sections(edge[::-1], base)
            self.assertGreater(len(candidates), 2)
            distances = []
            for grip, repeat in zip(candidates, reversed_order, strict=True):
                np.testing.assert_array_equal(grip.center_m, repeat.center_m)
                self.assertLessEqual(np.max(abs(grip.center_m - center)), .04)
                self.assertGreater(grip.width_m, .03)
                distances.append(np.linalg.norm(grip.center_m - base[:2]))
            self.assertLess(min(distances), np.linalg.norm(center - base[:2]) - .01)

    def test_reordered_overlapping_clouds_preserve_a_bounded_vertical_lift_and_hold(self) -> None:
        controller = Candidate((self.body,))
        attempt = CloudAttempt("T3", (self.body,), controller, simulated=True)
        repeat = Candidate((self.body,))
        other = CloudAttempt("T3", (self.body,), repeat, simulated=True)
        rows = [self.q]
        for tick in range(481):
            target = self.target + [0., 0., np.clip((tick - 245) / 95., 0., 1.) * .165]
            q = attempt.step(tick, target, self.table, rows[-1])
            duplicate = np.vstack((target, target[:85], target[35:100]))
            alternate = other.step(tick, np.roll(duplicate[::-1], tick, axis=0), self.table[::-1], rows[-1])
            np.testing.assert_array_equal(q, alternate)
            rows.append(q)
        self.assertIsNotNone(controller.motion)
        motion = controller.motion
        self.assertLess(motion.close, motion.lift)
        rows = np.asarray(rows)
        velocity = 120. * abs(np.diff(rows, axis=0))
        self.assertLessEqual(velocity[:, :7].max(), 2.600001)
        self.assertLessEqual(velocity[:, 7:].max(), 4.000001)
        palm, _ = forward_kinematics(controller.chain, rows[:, :7], controller.base)
        rise = palm[-121:, 2] - palm[motion.close, 2]
        self.assertGreater(rise.min(), .13)
        self.assertLess(np.ptp(rise), 1e-6)
        self.assertGreater(np.linalg.norm(rows[motion.close, 7:] - rows[motion.lift, 7:]), .1)

        drift = np.array([.006, .004, 0.])
        before, _ = forward_kinematics(controller.chain, motion.path_rad[[motion.close, -1], :7], controller.base)
        frame = CloudFrame(72, (self.target + drift,), self.table, rows[72])
        controller._recenter(frame, motion, controller.initial_m + drift)
        after, _ = forward_kinematics(controller.chain, motion.path_rad[[motion.close, -1], :7], controller.base)
        np.testing.assert_allclose(after - before, np.tile(drift, (2, 1)), atol=.001)

    def test_all_links_clear_the_cylinder_before_opposing_pads_close(self) -> None:
        links = tuple((f"rh_{digit}J{joint}", (0., 0., .012), .011)
                      for digit in ("FF", "MF", "RF", "LF", "TH") for joint in (1, 2, 3))
        body = replace(self.body, link_collision_spheres=self.body.link_collision_spheres + links)
        theta = np.linspace(-np.pi, np.pi, 90)
        xy = np.column_stack((.56 + .036 * np.cos(theta), .036 * np.sin(theta)))
        cloud = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in np.linspace(0., .058, 15)])
        controller = Candidate((body,))
        controller(CloudFrame(0, (cloud,), self.table, self.q))
        motion = controller.motion
        self.assertIsNotNone(motion)
        sweep = motion.grip.sweep_m
        self.assertTrue(motion.grip.arc.rounded)
        radial = np.linalg.norm(sweep[:, :, :2] - [.56, 0.], axis=2)
        gaps = np.maximum(radial - .036, sweep[:, :, 2] - .058) - controller.pads.radii_m
        self.assertGreater(gaps[0].min(), .001)
        self.assertLess(gaps[-1, 4], 0.)
        self.assertGreaterEqual(np.count_nonzero(gaps[-1, :4] < 0.), 2)
        closed = sweep[-1, :5, :2] - [.56, 0.]
        self.assertLess(np.mean(closed[:4], axis=0) @ closed[4], 0.)

        tick = (motion.close + motion.lift) // 2
        arc = motion.grip.arc
        stroke = arc.closed_rad - arc.open_rad
        across = (motion.grip.rotation @ arc.rotation.T)[:, 0]
        measured = motion.path_rad[tick]
        controller.last_rad = measured
        for sign in (-1., 1.):
            shifted = cloud + sign * .01 * across
            frame = CloudFrame(tick, (shifted,), self.table, measured)
            command = measured.copy()
            controller.balance_rad.fill(0.)
            controller._balance(frame, motion, controller.initial_m + sign * .01 * across, command)
            response = (command[7:] - measured[7:]) * stroke * sign
            self.assertGreater(response[:-5].sum(), 0.)
            self.assertLess(response[-5:].sum(), 0.)

    def test_slip_adds_preload_but_a_rising_neighbour_relaxes_its_finger(self) -> None:
        controller = Candidate((self.body,))
        controller(CloudFrame(0, (self.target,), self.table, self.q))
        motion = controller.motion
        self.assertIsNotNone(motion)
        command = motion.path_rad[-1]
        arm_m, _ = forward_kinematics(controller.chain, motion.path_rad[[motion.lift, -1], :7], controller.base)
        carried = controller.initial_m + arm_m[1] - arm_m[0]
        near = motion.grip.sweep_m[-1, 0] + [.014, 0., 0.]
        self.assertGreater(near[0], self.target[:, 0].max())
        rest = np.vstack((self.table, near))
        controller.field = _Clutter(rest, controller.initial_m, controller.floor_m)
        moving = np.vstack((self.table, near + arm_m[1] - arm_m[0]))
        trial = CloudFrame(motion.lift - 1, (self.target,), rest, motion.path_rad[motion.lift])
        controller._load(trial, motion, controller.initial_m, trial.q_rad.copy())

        def drive(environment: np.ndarray, slip_m: float) -> np.ndarray:
            controller.bias_rad.fill(0.)
            controller.takeup_rad.fill(0.)
            controller.last_rad = command.copy()
            frame = CloudFrame(408, (self.target,), environment, command)
            row = command.copy()
            for _ in range(12):
                row = command.copy()
                controller._load(frame, motion, carried - [0., 0., slip_m], row)
            return (row[7:] - command[7:]) * np.sign(motion.grip.arc.closed_rad - motion.grip.arc.open_rad)

        stable = drive(rest, 0.)
        slip = drive(rest, .018)
        neighbour = drive(moving[::-1], .018)
        self.assertGreater(slip[1], stable[1])
        self.assertLess(neighbour[1], 0.)
        np.testing.assert_array_equal(neighbour[-5:], slip[-5:])

        controller.last_rad = command.copy()
        controller.takeup_rad = .6 * controller.reserve_rad
        initial = controller.takeup_rad.copy()
        lagging = command.copy()
        lagging[7:] -= .075 * np.sign(initial)
        lifted = CloudFrame(412, (self.target + carried - controller.initial_m,), rest, lagging)
        controller.relief.fill(False)
        controller._load(lifted, motion, carried, command.copy())
        self.assertTrue(controller.loaded)
        self.assertGreater(np.linalg.norm(initial), .01)
        np.testing.assert_array_equal(controller.takeup_rad, initial)
        lagging[7:] = command[7:] - .19 * np.sign(initial)
        controller._load(lifted, motion, carried, command.copy())
        self.assertLess(np.linalg.norm(controller.takeup_rad), np.linalg.norm(initial))

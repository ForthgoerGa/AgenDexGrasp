import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import (
    default_xarm7_xhand_chain, forward_kinematics, kinematic_tree_from_embodiment, solve_independent_dls_ik,
)
from skills import CloudAttempt, CloudFrame
from skills.opc_t3_xhand import _footprint
from skills.opc_t3_wuji import _low_edge, Candidate, _Clearance, _Digits, _contact_insets, _proposals, _touch_progress


def _body() -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain()
    zero = (0., 0., 0.)
    joints = []
    parent = "base"
    for name, origin, axis in zip(chain.arm_joint_names, chain.origins, chain.axes, strict=True):
        joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", origin, zero, axis,
                                         (-3.14, 3.14), 3.0))
        parent = joints[-1].child
    joints.append(KinematicJointSpec("mount", parent, "palm", "fixed", chain.palm_offset, zero))
    tips = []
    for i in range(5):
        digit = "thumb" if not i else f"finger{i}"
        parent = "palm"
        root = (-.047, -.011, .015) if not i else (.045, (i - 1.5) * .021, .025)
        for j in range(4):
            name = f"{digit}_{j}"
            offset = root if not j else (0., 0., (.009, .034, .023)[j - 1])
            axis = (1., 0., 0.) if j == 1 else (0., -1. if i else 1., 0.)
            limits = (-.35, .35) if j == 1 else (-.3, 1.25)
            joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", offset,
                                             zero, axis, limits, 4.5))
            parent = joints[-1].child
        tips.append(digit + "_tip")
        joints.append(KinematicJointSpec(digit + "_end", parent, tips[-1], "fixed", (0., 0., .016), zero))
    active = [j for j in joints if j.joint_type == "revolute"]
    return EmbodimentPublicSpec("wuji", "right", Pose7D((0., -.58, 0.), (1., 0., 0., 0.)),
                                 tuple(j.name for j in active), tuple(j.limits_rad for j in active),
                                 "palm", tuple(tips), 7, 20, tuple(joints))


def _frame() -> CloudFrame:
    target = np.array(list(product((-.021, .021), np.linspace(-.028, .028, 8), np.linspace(.0, .064, 8))))
    table = np.array(list(product(np.linspace(-.3, .3, 14), np.linspace(-.3, .3, 14), (0.,))))
    return CloudFrame(0, (target,), table, np.r_[[1.45, .35, .1, 1.25, .1, 1., 0.], np.zeros(20)])


class TestWujiClutter(unittest.TestCase):
    def test_low_edge_detects_a_sloping_wall_independent_of_heading_and_sample_order(self):
        part = np.array(list(product(np.linspace(-.02, .02, 17), np.linspace(-.06, .06, 21), (0., .045))))
        self.assertFalse(_low_edge(part, 0., _footprint(part)))
        part[:, 2] *= .6 + 20. * part[:, 0]
        self.assertTrue(_low_edge(part, 0., _footprint(part)))
        rotated = part[::-1, [1, 0, 2]] * [-1., 1., 1.]
        self.assertTrue(_low_edge(rotated, 0., _footprint(rotated)))

    def test_sloping_part_seats_the_thumb_at_the_low_edge_in_either_point_order(self):
        target = np.array(list(product(np.linspace(-.02, .02, 17), np.linspace(-.06, .06, 21), (0., .045))))
        target[:, 2] *= .6 + 20. * target[:, 0]
        paths = []
        for order in (1, -1):
            candidate = Candidate((_body(),))
            candidate(replace(_frame(), targets_m=(target[::order],)))
            self.assertTrue(candidate.low_part)
            row = candidate.path[220]
            palm, rot = forward_kinematics(candidate.chain, row[candidate.arm], candidate.body.base_pose_world)
            tips = candidate.hand.evaluate(row[candidate.hand.indices][None])[0][0, :3, -1] @ rot.T + palm
            low = tips[np.argmin(tips[:, 0])]
            self.assertLess(low[0], -.02)
            self.assertLess(low[2], .014)
            self.assertGreater(low[2], candidate.floor_m)
            paths.append(candidate.path)
        np.testing.assert_array_equal(*paths)

    def test_overhang_exposes_a_shorter_grasp_strip_independent_of_sample_order(self):
        frame = _frame()
        controller = Candidate((_body(),))
        target = frame.targets_m[0].copy()
        target[:, 1] *= 2.
        cover = target[target[:, 1] > 0.] + [0., 0., .08]
        scene = np.vstack((frame.environment_m, cover))
        for order in (1, -1):
            view = replace(frame, targets_m=(target[::order],), environment_m=scene[::order])
            exposed = controller._planning_frame(view).targets_m[0]
            self.assertGreater(len(exposed), 32)
            self.assertLess(exposed[:, 1].max(), 0.)
            self.assertAlmostEqual(np.ptp(exposed[:, 0]), .042)

    def test_live_heightmap_blocks_motion_of_a_palm_sphere_above_the_fingers(self):
        body, frame = _body(), _frame()
        body = replace(body, link_collision_spheres=(("palm", (0., 0., 0.), .022),))
        candidate = Candidate((body,))
        candidate(frame)
        sweep = candidate.sweep
        approach = candidate.path[[150, 198]]
        points = sweep.points(approach)
        self.assertGreater(sweep.gap(points).min(), .0)
        wall = points[-1, -1] - [0., 0., .010]
        scene = np.vstack((frame.environment_m, wall))
        for environment in (scene, scene[::-1]):
            changed = replace(frame, environment_m=environment, tick=156)
            held = sweep.safe(changed, approach[0], approach[1])
            np.testing.assert_array_equal(held, approach[0])
            self.assertLess(sweep.gap(points[-1])[-1], 0.)

    def test_calibrated_pads_and_jacobians_agree_with_public_tree_in_body_order(self):
        body = _body()
        order = np.r_[np.arange(7), np.arange(7, 27)[::-1]]
        body = replace(body, joint_names=tuple(body.joint_names[i] for i in order),
                       joint_limits_rad=tuple(body.joint_limits_rad[i] for i in order))
        hand = _Digits(body)
        tree = kinematic_tree_from_embodiment(body)
        q = np.random.default_rng(4).uniform(-.25, .25, 27)
        frames = tree.link_transforms(q[[body.joint_names.index(n) for n in tree.active_joint_names]])
        inv = np.linalg.inv(frames["palm"])
        expected = np.array([(inv @ frames[tip])[:3, 3] for tip in body.fingertip_links])
        digit_q = q[hand.indices][None]
        points, jac = hand.evaluate(digit_q)
        np.testing.assert_allclose(points[0, :, -1], expected, atol=1e-10)
        for j in range(4):
            step = digit_q.copy()
            step[:, :, j] += 1e-6
            delta = (hand.evaluate(step)[0] - points) / 1e-6
            np.testing.assert_allclose(jac[0, :, :, j], delta[0, :, -1], atol=1e-7)

    def test_mask_order_and_duplicate_density_preserve_grasps_and_clearance(self):
        frame = _frame()
        xyz, = frame.targets_m
        hand = _Digits(_body())
        wall = xyz + [.06, 0., 0.]
        clutter = np.vstack((frame.environment_m, wall))
        nominal = _proposals(replace(frame, environment_m=clutter), hand)
        rng = np.random.default_rng(23)
        dense = rng.permutation(np.vstack((xyz, np.tile(xyz[:7], (31, 1)))))
        changed = replace(frame, targets_m=(dense,), environment_m=rng.permutation(np.vstack((clutter, wall))))
        for a, b in zip(nominal, _proposals(changed, hand), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)
        sparse = xyz.reshape(2, 8, 8, 3)[:, [0, 2, 5, 7]][:, :, [0, 2, 5, 7]].reshape(-1, 3)
        costs, palm, *_ = _proposals(replace(changed, targets_m=(sparse,)), hand)
        np.testing.assert_allclose(palm[costs.argmin()], nominal[1][nominal[0].argmin()], atol=.004)
        self.assertGreater(np.max(nominal[0] - _proposals(frame, hand)[0]), .03)

    def test_vertical_sweep_avoids_neighbour_at_closure_and_clears_above_it(self):
        frame = _frame()
        wall = frame.targets_m[0] + [.06, 0., 0.]
        clearance = _Clearance(np.vstack((frame.environment_m, wall)), np.zeros(3), 0.)
        risk = clearance.penalty(np.array([[[.039, 0., .045]], [[.039, 0., .09]], [[-.039, 0., .045]]]))
        self.assertGreater(risk[0], .02)
        np.testing.assert_array_equal(risk[1:], 0.)

    def test_complete_attempt_closes_then_lifts_and_holds_with_bounded_references(self):
        body, frame = _body(), _frame()
        controller = Candidate((body,))
        attempt = CloudAttempt("T3", (body,), controller, simulated=True)
        measured = frame.q_rad
        rows = []
        for tick in range(481):
            xyz = frame.targets_m[0]
            if tick % 2:
                xyz = xyz[::-1]
            measured = attempt.step(tick, xyz, frame.environment_m, measured)
            rows.append(measured)
        q = np.asarray(rows)
        max_rate = 120. * np.abs(np.diff(np.vstack((frame.q_rad, q)), axis=0)).max(axis=0)
        self.assertLessEqual(max_rate[:7].max(), 3.000001)
        self.assertLessEqual(max_rate[7:].max(), 4.500001)
        wrist, _ = forward_kinematics(controller.chain, q[:, :7], body.base_pose_world)
        self.assertGreater(np.min(wrist[360:, 2]) - wrist[240, 2], .15)
        self.assertLess(np.max(np.linalg.norm(wrist[240:, :2] - wrist[240, :2], axis=1)), .005)
        hand = controller.hand
        pads = hand.evaluate(q[[197, 241]][:, hand.indices])[0][:, :, -1]
        aperture = np.linalg.norm(pads[:, 0] - pads[:, 1:3].mean(axis=1), axis=1)
        self.assertGreater(aperture[0] - aperture[1], .008)
        np.testing.assert_allclose(q[360:, :7], np.tile(q[360, :7], (121, 1)), atol=1e-9)

    def test_relative_drop_tightens_tracking_digits_and_stalled_digits_stop(self):
        frame = _frame()

        def trim(drop_m: float, lag_rad: float) -> np.ndarray:
            candidate = Candidate((_body(),))
            candidate.travel_rad.fill(.2)
            neutral = np.full((5, 4), .2)
            measured = frame.q_rad.copy()
            measured[candidate.hand.indices] = neutral - lag_rad
            for tick in range(40):
                moved = frame.targets_m[0] - (0., 0., tick / 39 * drop_m)
                command = candidate._tighten(replace(frame, tick=244 + tick, targets_m=(moved,),
                                                     q_rad=measured), neutral)
            return command - neutral

        self.assertTrue(np.all(trim(.025, 0.) > trim(0., 0.) + .02))
        np.testing.assert_array_equal(trim(.025, .2), 0.)

    def test_opposed_pads_clear_sidewalls_then_close_below_the_top_of_a_thin_part(self):
        hand = _Digits(_body())
        frame = _frame()
        for width, height in ((.048, .013), (.062, .016), (.072, .019)):
            with self.subTest(width=width, height=height):
                part = frame.targets_m[0] * [width / .042, 2., height / .064]
                cost, palm, rotation, opened, closed = _proposals(replace(frame, targets_m=(part,)), hand)
                i = cost.argmin()
                sweep = np.linspace(opened[i], closed[i], 11)
                pads = hand.evaluate(sweep)[0][:, :, -1] @ rotation[i].T + palm[i]
                self.assertGreater(float(np.min(pads[:, :, 2] - hand.radii_m)), 0.)
                self.assertTrue(np.all(pads[0, 0, 0] * pads[0, 1:3, 0] < 0.))
                gap = np.abs(pads[:, :3, 0]) - width * .5 - hand.radii_m[:3]
                self.assertGreater(float(np.min(gap[0])), .001)
                self.assertLess(float(np.max(gap[-1])), -.002)
                self.assertLess(float(np.max(pads[-1, :3, 2])), height)

    def test_digit_yield_reduces_sustained_error_without_stopping_opposite_fingers(self):
        candidate = Candidate((_body(),))
        travel = np.array([.45, -.35, .12, .15])
        candidate.travel_rad[:] = travel
        desired = np.tile(travel, (5, 1))
        measured = desired.copy()
        measured[0] = 0.
        first = candidate._yield(measured, desired)
        for _ in range(15):
            held = candidate._yield(measured, desired)
        self.assertLess(np.max(np.abs(held[0])), .13)
        self.assertLess(np.max(np.abs(held[0])), np.max(np.abs(first[0])))
        np.testing.assert_array_equal(held[1:], desired[1:])
        np.testing.assert_array_equal(candidate._yield(desired - .03, desired), desired)

    def test_measured_collision_pad_offsets_follow_the_distal_link(self):
        body = _body()
        offsets = [(.002, -.001, .012), (.003, .002, .014)]
        spheres = tuple(("thumb_3_link", offset, .008) for offset in offsets)
        calibrated = replace(body, link_collision_spheres=spheres)
        hand = _Digits(calibrated)
        q = np.linspace(.01, .25, 27)
        tree = kinematic_tree_from_embodiment(calibrated)
        frames = tree.link_transforms(q[[body.joint_names.index(n) for n in tree.active_joint_names]])
        local = np.linalg.inv(frames[body.palm_link]) @ frames["thumb_3_link"]
        expected = local[:3, :3] @ offsets[1] + local[:3, 3]
        actual = hand.evaluate(q[hand.indices][None])[0][0, 0, -1]
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        self.assertAlmostEqual(hand.radii_m[0], .008)

    def test_rotated_low_part_uses_tip_offsets_to_get_below_the_top_edge(self):
        body = _body()
        spheres = tuple((name, (0., 0., -.006), .013) for name in body.fingertip_links)
        hand = _Digits(replace(body, link_collision_spheres=spheres))
        frame = _frame()
        yaw = np.deg2rad(7.)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                             [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        xyz = (frame.targets_m[0] * [1.2, 2., .014 / .064]) @ rotation.T
        score, palm, rot, opened, closed = _proposals(replace(frame, targets_m=(xyz,)), hand)
        i = int(score.argmin())
        sweep = np.linspace(opened[i], closed[i], 7)
        pads = (hand.evaluate(sweep)[0][:, :, -1] @ rot[i].T + palm[i]) @ rotation
        self.assertLess(np.max(pads[-1, :3, 2]), .014)
        self.assertGreater(np.min(pads[:, :, 2] - hand.contact_m), -.0003)
        self.assertGreater(np.min(np.abs(pads[0, :3, 0])), .0252 + .007)
        self.assertLess(np.max(np.abs(pads[-1, :3, 0])), .0252 + .004)

    def test_low_part_releases_a_blocked_joint_without_preventing_normal_tracking(self):
        candidate = Candidate((_body(),))
        candidate.low_part = True
        candidate.travel_rad.fill(.4)
        current = np.zeros((5, 4))
        desired = np.full_like(current, .05)
        desired[1, 2] = .3
        command = candidate._yield(current, desired)
        self.assertLess(command[1, 2], .1)
        self.assertAlmostEqual(command[1, 1], .05)
        np.testing.assert_array_equal(command[2:], desired[2:])

    def test_recessed_side_adjusts_only_the_pad_facing_the_recess(self):
        xyz = np.array(list(product((-.03, .03), np.linspace(-.04, .04, 45), (.01, .02))))
        xyz[(xyz[:, 0] > 0.) & (xyz[:, 1] > .004), 0] -= .011
        coords = np.array([[[0., -.014, .014]]])

        def insets(points):
            return _contact_insets(points, np.array([[0., 0., .015]]), np.eye(3)[None],
                                   np.array([.06]), coords)

        result = insets(xyz)
        np.testing.assert_array_equal(result[0, :2], 0.)
        self.assertGreater(result[0, 2], .008)
        np.testing.assert_array_equal(insets(xyz[::-1]), result)

    def test_blocked_opening_during_descent_eases_before_closure(self):
        candidate = Candidate((_body(),))
        candidate.travel_rad.fill(.2)
        frame = _frame()
        index = candidate.hand.indices[0, 0]
        candidate.path = np.tile(frame.q_rad, (481, 1))
        candidate.previous = frame.q_rad.copy()
        candidate.previous[index] = -.20
        candidate.path[:, index] = -.24
        for tick in range(160, 176):
            ref = candidate(replace(frame, tick=tick))
        self.assertGreater(ref[index], -.13)
        self.assertLess(ref[index], 0.)
        np.testing.assert_array_equal(ref[candidate.arm], frame.q_rad[candidate.arm])

    def test_arm_stall_bounds_lead_while_independent_joints_continue(self):
        for tick, limit in ((60, .17), (260, .11)):
            with self.subTest(tick=tick):
                candidate = Candidate((_body(),))
                frame = _frame()
                candidate.path = np.tile(frame.q_rad, (481, 1))
                candidate.previous = frame.q_rad.copy()
                candidate.path[:, :2] += [-1., .06]
                for step in range(tick, tick + 20):
                    command = candidate(replace(frame, tick=step))
                self.assertLess(abs(command[0] - frame.q_rad[0]), limit)
                self.assertAlmostEqual(command[1] - frame.q_rad[1], .06)
                for step in range(tick + 20, tick + 65):
                    command = candidate(replace(frame, tick=step, q_rad=command))
                self.assertAlmostEqual(command[0] - frame.q_rad[0], -1.)

    def test_sustained_arm_stall_relaxes_only_the_stationary_joint(self):
        frame = _frame()
        controller = Candidate((_body(),))
        controller.path = np.tile(frame.q_rad, (481, 1))
        controller.previous = frame.q_rad.copy()
        controller.path[:, :2] += [.4, .05]
        commands = np.stack([controller(replace(frame, tick=tick)) for tick in range(260, 270)])
        lead = commands - frame.q_rad
        self.assertGreater(lead[4, 0], .10)
        self.assertLess(lead[-1, 0], .06)
        np.testing.assert_allclose(lead[4:, 1], .05)
        self.assertTrue(np.all(abs(np.diff(commands, axis=0)) <= controller.step_rad + 1.e-10))

    def test_opposing_grip_keeps_moderate_lag_and_eases_sustained_large_lag(self):
        candidate = Candidate((_body(),))
        desired = np.tile([.16, -.18, .065, -.05], (5, 1))
        for _ in range(20):
            command = candidate._yield(np.zeros_like(desired), desired)
        self.assertLess(np.abs(command).max(), .11)
        np.testing.assert_array_equal(command[:, 2:], desired[:, 2:])

    def test_low_part_seating_reduces_height_and_fades_before_lift(self):
        body = _body()
        candidate = Candidate((body,))
        frame = _frame()
        q = frame.q_rad.copy()
        q[7:] = np.tile([.18, .04, .14, .03], 5)
        indices = candidate.hand.indices
        p, rot = forward_kinematics(candidate.chain, q[:7][None], body.base_pose_world)
        points = candidate.hand.evaluate(q[indices][None])[0][0, :3, -1] @ rot[0].T + p[0]
        high = float(points[0, 2])
        candidate.floor_m = high - .015
        target = frame.targets_m[0] * [1., 1., .015 / .064] + [0., 0., candidate.floor_m]
        observed = replace(frame, targets_m=(target,), q_rad=q)
        for tick in range(205, 218):
            command = candidate._seat(replace(observed, tick=tick), q[indices])
        adjusted = candidate.hand.evaluate(command[None])[0][0, :3, -1] @ rot[0].T + p[0]
        self.assertLess(adjusted[0, 2], high - .0005)
        np.testing.assert_array_equal(command[3:], q[indices][3:])
        for tick in range(239, 251):
            command = candidate._seat(replace(observed, tick=tick), q[indices])
        np.testing.assert_allclose(command, q[indices], atol=1e-10)

    def test_thumb_nearest_to_middle_knuckle_preserves_finger_order(self):
        body = _body()
        shifted = tuple(replace(j, origin_xyz_m=(-.047, .009, .015)) if j.name == "thumb_0" else j
                        for j in body.kinematic_joints)
        shuffled = tuple(body.fingertip_links[i] for i in (4, 2, 0, 3, 1))
        hand = _Digits(replace(body, kinematic_joints=shifted, fingertip_links=shuffled))
        np.testing.assert_array_equal(hand.indices[:, 0], [7, 11, 15, 19, 23])
        score, _, _, opened, closed = _proposals(_frame(), hand)
        i = score.argmin()
        points = hand.evaluate(np.linspace(opened[i], closed[i], 9))[0][:, 1:, -1]
        self.assertGreater(np.min(np.linalg.norm(np.diff(points, axis=1), axis=2)), .012)

    def test_reversing_fingertip_list_preserves_physical_grasp_plan(self):
        body = _body()
        mirrored = replace(body, fingertip_links=tuple(reversed(body.fingertip_links)))
        frame = _frame()
        for before, after in zip(_proposals(frame, _Digits(body)), _proposals(frame, _Digits(mirrored)),
                                 strict=True):
            np.testing.assert_allclose(before, after, atol=1e-10)

    def test_uneven_first_contact_is_synchronized_without_reversing_fingers(self):
        surface = np.array(list(product((-.02, .02), np.linspace(-.03, .03, 61), (.01,))))
        sweep = np.zeros((17, 5, 3))
        sweep[:, :3, 2] = .01
        sweep[:, :3, 1] = [0., -.01, .01]
        sweep[:, :3, 0] = np.linspace([-.035, .039, .037], [-.015, .019, .017], 17)
        phase = np.linspace(0., 1., 101)
        progress = _touch_progress(sweep, surface, np.full(5, .008), phase)
        first = np.argmax(progress[:, :3] >= [.35, .55, .45], axis=0)
        self.assertLessEqual(np.ptp(first), 1)
        self.assertTrue(np.all(np.diff(progress, axis=0) > 0.))
        np.testing.assert_array_equal(progress[[0, -1]], np.array([[0.] * 5, [1.] * 5]))
        np.testing.assert_array_equal(progress[:, 3], phase)
        np.testing.assert_array_equal(progress, _touch_progress(sweep, surface[::-1], np.full(5, .008), phase))

    def test_missing_opposition_keeps_nominal_closure(self):
        surface = np.zeros((32, 3))
        sweep = np.zeros((17, 5, 3))
        sweep[:, 0, 0] = np.linspace(-.04, 0., 17)
        sweep[:, 1:, 0] = .10
        phase = np.linspace(0., 1., 41)
        actual = _touch_progress(sweep, surface, np.full(5, .009), phase)
        np.testing.assert_array_equal(actual, np.tile(phase[:, None], (1, 5)))

    def test_low_pad_moves_off_the_table_even_when_flexion_is_blocked(self):
        body = _body()
        frame = _frame()
        candidate = Candidate((body,))
        q = frame.q_rad.copy()
        q[7:] = np.tile([.27, .06, .22, .07], 5)
        indices = candidate.hand.indices
        p, rot = forward_kinematics(candidate.chain, q[:7][None], body.base_pose_world)

        def height(fingers):
            pad = candidate.hand.evaluate(fingers[None])[0][0, 0, -1]
            return (rot[0] @ pad + p[0])[2]

        initial = height(q[indices])
        candidate.floor_m = initial - candidate.hand.contact_m[0] + .002
        target = frame.targets_m[0] * [1., 1., .25] + [0., 0., candidate.floor_m]
        observed = replace(frame, targets_m=(target,), q_rad=q)
        desired = q[indices].copy()
        desired[0, 1] += .1
        for tick in range(205, 218):
            command = candidate._seat(replace(observed, tick=tick), desired)
        self.assertGreater(height(command), height(desired))
        self.assertLessEqual(np.max(np.abs(command - desired)), .055001)

    def test_free_closure_adds_opposition_before_lift_but_stalled_grip_keeps_plan(self):
        body = _body()
        frame = _frame()
        target = frame.targets_m[0] * [1., 1., .25]
        frame = replace(frame, targets_m=(target,))
        candidate = Candidate((body,))
        candidate(frame)
        hand = candidate.hand
        nominal = candidate.path.copy()
        for digit in range(3):
            with self.subTest(stalled_digit=digit):
                measured = nominal[240].copy()
                measured[hand.indices[digit, 0]] -= .08
                candidate._recover(replace(frame, tick=240, q_rad=measured), candidate.path)
                np.testing.assert_array_equal(candidate.path, nominal)
        candidate(replace(frame, tick=240, q_rad=nominal[240]))
        path = candidate.path
        np.testing.assert_array_equal(path[:240], nominal[:240])
        np.testing.assert_array_equal(path[:, hand.indices[3:]], nominal[:, hand.indices[3:]])
        np.testing.assert_array_equal(path[360:], np.tile(path[360], (121, 1)))
        np.testing.assert_array_equal(path[360, candidate.arm], nominal[360, candidate.arm])
        self.assertLessEqual(np.max(np.abs(path[:, hand.indices] - nominal[:, hand.indices])), .160001)
        window = path[240:256]
        p, rot = forward_kinematics(candidate.chain, window[:, candidate.arm], body.base_pose_world)
        np.testing.assert_allclose(p, np.tile(p[0], (len(window), 1)), atol=1e-10)
        pads = hand.evaluate(window[:, hand.indices])[0][:, :, -1] @ rot.transpose(0, 2, 1) + p[:, None]
        distance = np.linalg.norm(pads[:, 0, None] - pads[:, 1:3], axis=2)
        self.assertTrue(np.all(distance[0] - distance[-1] > .005))
        self.assertGreater(np.min(pads[:, :3, 2] - hand.contact_m[:3]), 0.)
        self.assertGreater(np.min(distance - hand.contact_m[0] - hand.contact_m[1:3]), 0.)

    def test_unreachable_vertical_lift_retreats_toward_base_only_after_clearing_grasp(self):
        body = _body()
        frame = _frame()
        candidate = Candidate((body,))

        first_step = None

        def workspace_limited(chain, q, position, rotation, base, **kwargs):
            solved = solve_independent_dls_ik(chain, q, position, rotation, base, **kwargs)
            nonlocal first_step
            if first_step is None:
                first_step = position
            delta = position - first_step
            outside = (delta[:, 2] > .105) & (delta[:, 1] > -.025)
            return np.where(outside[:, None], q, solved)

        with patch("skills.opc_t3_wuji.solve_independent_dls_ik", workspace_limited):
            candidate(frame)
        p, _ = forward_kinematics(candidate.chain, candidate.path[:, candidate.arm], body.base_pose_world)
        self.assertGreater(p[360, 2] - p[240, 2], .14)
        self.assertLess(p[360, 1] - p[240, 1], -.03)
        self.assertLess(np.linalg.norm(p[275, :2] - p[240, :2]), .003)

    def test_retry_changes_contact_region_and_keeps_initial_planner_unchanged(self):
        body, frame = _body(), _frame()
        initial = Candidate((body,))
        initial(frame)
        initial_path = initial.path.copy()
        for index in (0, -1):
            with self.assertRaises(ValueError):
                Candidate((body,)).begin_retry(index)
        with self.assertRaises(ValueError):
            initial.begin_retry(1)
        retry = Candidate((body,))
        retry.begin_retry(1)
        with self.assertRaises(ValueError):
            retry.begin_retry(2)
        retry(frame)
        self.assertTrue(retry.travel_rad.any())

        def center(q):
            palm, rot = forward_kinematics(initial.chain, q[initial.arm][None], body.base_pose_world)
            pads = initial.hand.evaluate(q[initial.hand.indices][None])[0][0, :3, -1]
            return (pads[0] + pads[1:].mean(0)) @ rot[0].T * .5 + palm[0]

        self.assertLess(np.linalg.norm(center(initial.path[198])[:2]), .003)
        self.assertGreater(np.linalg.norm(center(retry.path[198]) - center(initial.path[198])), .005)
        np.testing.assert_array_equal(initial.path, initial_path)

    def test_retry_rejects_moved_clutter_at_pads_and_wrist_regardless_of_point_order(self):
        frame = _frame()
        hand = _Digits(_body())

        def geometry(proposals, k):
            _, palm, rotations, opened, closed = proposals
            sweep = np.linspace(opened[k], closed[k], 9)
            pads = hand.evaluate(sweep)[0][:, :, -1] @ rotations[k].T + palm[k]
            wrist = np.linspace(palm[k], palm[k] + rotations[k] @ hand.wrist_m, 5)
            return pads, wrist

        initial = _proposals(frame, hand, 1)
        choice = int(initial[0].argmin())
        pads, wrist = geometry(initial, choice)
        for point, radius, part in ((pads[0, 0], .010, 0), (wrist[2], .035, 1)):
            with self.subTest(part=part):
                wall = np.tile(point, (9, 1))
                wall[:, 2] += np.linspace(0., .02, 9)
                scene = np.vstack((frame.environment_m, wall))
                moved = replace(frame, environment_m=scene)
                fresh = _proposals(moved, hand, 1)
                shuffled = _proposals(replace(moved, targets_m=(frame.targets_m[0][::-1],),
                                              environment_m=scene[::-1]), hand, 1)
                for before, after in zip(fresh, shuffled, strict=True):
                    np.testing.assert_array_equal(before, after)
                self.assertTrue(np.isinf(fresh[0][choice]))
                k = int(fresh[0].argmin())
                self.assertTrue(np.isfinite(fresh[0][k]))
                path = geometry(fresh, k)[part].reshape(-1, 3)
                self.assertGreater(np.min(np.linalg.norm(path[:, None] - wall, axis=2)), radius)

    def test_retry_does_not_tighten_a_stalled_digit_or_close_against_an_arm_obstruction(self):
        candidate = Candidate((_body(),))
        candidate.begin_retry(1)
        frame = _frame()
        candidate.travel_rad.fill(.3)
        desired = np.zeros((5, 4))
        desired[0, 2] = .3
        desired[1] = .02
        for _ in range(10):
            command = candidate._yield(np.zeros_like(desired), desired)
        self.assertLess(command[0, 2], .04)
        np.testing.assert_array_equal(command[1:], desired[1:])
        candidate.path = np.tile(frame.q_rad, (481, 1))
        candidate.path[199:, candidate.hand.indices] += .25
        candidate.path[199:207, candidate.arm[0]] += .45
        candidate.previous = frame.q_rad.copy()
        commands = np.array([candidate(replace(frame, tick=tick)) for tick in range(199, 281)])
        self.assertTrue(np.all(np.abs(np.diff(commands, axis=0)) <= candidate.step_rad + 1e-10))
        np.testing.assert_allclose(commands[-1, candidate.hand.indices], frame.q_rad[candidate.hand.indices])
        np.testing.assert_array_equal(candidate.trim_rad, 0.)

    def test_displaced_wrist_needs_a_missing_side_and_obstruction_or_severe_stall(self):
        body, frame = _body(), _frame()
        candidate = Candidate((body,))
        q = frame.q_rad
        p, rot = forward_kinematics(candidate.chain, q[None, candidate.arm], body.base_pose_world)
        pads = candidate.hand.evaluate(q[candidate.hand.indices][None])[0][0, :3, -1] @ rot[0].T + p[0]
        candidate.floor_m = pads[:, 2].min() - .04
        radius = np.linalg.norm(p[0, :2] - np.array(body.base_pose_world.xyz_m)[:2])
        planned = q.copy()
        planned[0] += 2. * np.arcsin(.010 / radius)
        target = pads[[0]] + np.linspace(-.001, .001, 40)[:, None]
        obstacle = pads[[2]] + np.linspace(-.002, .002, 40)[:, None]
        for reverse in (False, True):
            order = slice(None, None, -1 if reverse else 1)
            observed = replace(frame, targets_m=(target[order],), environment_m=obstacle[order])
            self.assertTrue(candidate._missed_side(observed, planned))
            self.assertFalse(candidate._missed_side(observed, q))
            supported = np.vstack((target, pads[[1]]))
            self.assertFalse(candidate._missed_side(replace(observed, targets_m=(supported,)), planned))
            clear = replace(observed, environment_m=obstacle + [1., 0., 0.])
            self.assertFalse(candidate._missed_side(clear, planned))
            severe = planned.copy()
            severe[0] += 2. * np.arcsin(.010 / radius)
            self.assertTrue(candidate._missed_side(clear, severe))

    def test_first_attempt_drops_stalled_closure_and_waits_for_clear_withdrawal(self):
        body, frame = _body(), _frame()
        candidate = Candidate((body,))
        q = frame.q_rad
        fingers = candidate.hand.indices
        candidate.travel_rad.fill(.2)
        candidate.previous = q.copy()
        candidate.path = np.tile(q, (481, 1))
        candidate.path[200:, fingers] += .2
        candidate.path[200:, 0] += .25
        candidate.path[248:284, 1] += .06
        palm, _ = forward_kinematics(candidate.chain, candidate.path[[199, 248]][:, candidate.arm],
                                     body.base_pose_world)
        if palm[1, 2] > palm[0, 2]:
            candidate.path[248:284, 1] -= .12
        with patch.object(candidate, "_missed_side", side_effect=[True, True, False, True, True, True]):
            commands = np.array([candidate(replace(frame, tick=k)) for k in range(200, 321)])
        self.assertGreater(commands[3, fingers[0, 0]], .05)
        np.testing.assert_allclose(commands[20:80], np.tile(q, (60, 1)), atol=1e-10)
        self.assertAlmostEqual(commands[-1, 0] - q[0], .104)
        np.testing.assert_allclose(commands[-1, fingers], q[fingers])
        self.assertTrue(np.all(np.abs(np.diff(commands, axis=0)) <= candidate.step_rad + 1e-10))
        np.testing.assert_array_equal(candidate.trim_rad, 0.)

    def test_incompatible_calibration_is_rejected_before_motion(self):
        with self.assertRaises(ValueError):
            Candidate((replace(_body(), hand_dof=12),))
        with self.assertRaises(ValueError):
            Candidate((replace(_body(), fingertip_links=("thumb_tip",)),))

from copy import deepcopy
from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics, inverse_kinematics
from skills import CloudAttempt, CloudFrame
from skills.opc_t5_shadow import Candidate, _Bank, _plan


def _synthetic() -> EmbodimentPublicSpec:
    arm = default_xarm7_xhand_chain()
    zero = (0.,) * 3
    joints = []
    parent = "base"
    for name, offset, axis in zip(arm.arm_joint_names, arm.origins, arm.axes, strict=True):
        joints.append(KinematicJointSpec(name, parent, name, "revolute", offset, zero, axis, (-3.14, 3.14)))
        parent = name
    joints.append(KinematicJointSpec("tool", parent, "palm", "fixed", arm.palm_offset, zero))
    tips = []
    for digit, y in zip(("FF", "MF", "RF", "LF", "TH"), (-.033, -.011, .011, .033, .066), strict=True):
        parent = "palm"
        for i in range(5 if digit in ("TH", "LF") else 4, 0, -1):
            name = f"rh_{digit}J{i}"
            offset = (0., y, .080) if parent == "palm" else (0., 0., {1: .025, 2: .045}.get(i, .0))
            axis = (1., 0., 0.) if i == 4 else (0., 1., 0.)
            limits = (-.37, .37) if i >= 4 else (0., 1.57)
            joints.append(KinematicJointSpec(name, parent, name, "revolute", offset, zero, axis, limits))
            parent = name
        tips.append(digit)
        joints.append(KinematicJointSpec(digit, parent, digit, "fixed", (0., 0., .026), zero))
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec("shadow", "right", Pose7D((-.5, 0., 0.), (1., 0., 0., 0.)),
                                 tuple(j.name for j in active), tuple(j.limits_rad for j in active),
                                 "palm", tuple(tips), 7, 22, tuple(joints))


class TestShadowPair(unittest.TestCase):
    def setUp(self) -> None:
        self.body = _synthetic()
        self.q = np.r_[0., .35, 0., 1.25, 0., .9, 0., np.zeros(22)]
        self.table = np.zeros((64, 3))
        box = np.tile(list(product((-.018, .018), (-.012, .012), (0., .03))), (8, 1))
        self.targets = box - [.024, 0., 0.], box + [.024, 0., 0.]

    def test_spread_joints_leave_room_for_contact_deflection_and_preserve_reset(self) -> None:
        limits = np.asarray(self.body.joint_limits_rad)
        spreads = np.flatnonzero((limits[:, 0] < 0.) & (np.ptp(limits, axis=1) < 1.))
        self.assertGreater(len(spreads), 1)
        initial = self.q.copy()
        first = spreads[0]
        initial[first] = limits[first, 1] - .003
        bank = _Bank(self.body, initial)
        self.assertAlmostEqual(bank.start[first], initial[first])
        for index in spreads[1:]:
            self.assertGreaterEqual(bank.spread_limits[index - 7, 0] - limits[index, 0], .020)
            self.assertGreaterEqual(limits[index, 1] - bank.spread_limits[index - 7, 1], .020)
        np.testing.assert_allclose(bank.limits[:7], limits[:7] + [.0001, -.0001])

    def test_nonfinite_observation_is_rejected_before_planning(self) -> None:
        frame = CloudFrame(0, self.targets, self.table, np.full_like(self.q, np.nan))
        with self.assertRaisesRegex(ValueError, "joint frame"):
            Candidate((self.body,))(frame)

    def test_full_attempt_carries_both_pinches_above_table_and_holds_arm(self) -> None:
        candidate = Candidate((self.body,))
        attempt = CloudAttempt("T5", (self.body,), candidate, simulated=True)
        rows = [self.q]
        for tick in range(481):
            clouds = tuple(p[::-1] for p in self.targets[::-1]) if tick % 2 else self.targets
            rows.append(attempt.step(tick, clouds, self.table, rows[-1]))
        rows = np.array(rows)
        self.assertTrue(np.all(abs(np.diff(rows, axis=0)) <= candidate.bank.step + 1.e-8))
        pos, _ = forward_kinematics(candidate.bank.arm.chain, rows[:, :7], self.body.base_pose_world)
        self.assertGreater(pos[-121:, 2].min() - pos[:, 2].min(), .125)
        self.assertLess(np.ptp(rows[-121:, :7], axis=0).max(), 1.e-8)
        grip = candidate.grip
        bank = candidate.bank
        op = bank.evaluate(grip.opened, grip.rotation)[0]
        cl = bank.evaluate(grip.closed, grip.rotation)[0]
        self.assertTrue(np.all(np.sum((cl - op) * grip.inward, axis=1) > .004))
        np.testing.assert_array_equal(np.bincount(grip.lanes), [2, 2])

    def test_protected_blocker_covering_both_targets_prevents_descent(self) -> None:
        block = np.tile(list(product((-.1, .1), (-.1, .1), (.005, .110))), (8, 1))
        attempt = CloudAttempt("T5", (self.body,), Candidate((self.body,)), simulated=True)
        env = np.vstack([block, self.table])
        with self.assertRaisesRegex(ValueError, "no clear reachable"):
            _plan(_Bank(self.body, self.q), CloudFrame(0, self.targets, env, self.q))
        for tick in range(481):
            np.testing.assert_array_equal(attempt.step(tick, self.targets, env, self.q), self.q)

    def test_close_centers_and_sparse_support_hold_without_starting_a_pinch(self) -> None:
        near = (self.targets[0], self.targets[0] + [.008, 0., 0.])
        for targets, env in ((near, self.table), (self.targets, self.table[:4])):
            controller = Candidate((self.body,))
            controller.begin_retry(1)
            for tick in (0, 1, 480):
                row = controller(CloudFrame(tick, targets, env, self.q))
                np.testing.assert_array_equal(row, self.q)

    def test_unbalanced_pinch_reaches_with_one_pad_and_leaves_wrist_and_other_pair_still(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        bank, grip = candidate.bank, candidate.grip
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 9)] * 3), axis=-1).reshape(-1, 3)
        block = grid * [.018, .012, .015] + [0., 0., .015]
        for far in range(4):
            control = deepcopy(candidate)
            lane = grip.lanes[far]
            clouds = [block - [.024, 0., 0.], block + [.024, 0., 0.]]
            clouds[lane] = clouds[lane] + .014 * grip.inward[far]
            control.previous = control.rows[control.lift - 19].copy()
            for tick in range(control.lift - 18, control.lift):
                before = control.previous.copy()
                points = tuple(clouds) if tick % 2 else tuple(p[::-1] for p in clouds[::-1])
                command = control(CloudFrame(tick, points, self.table, control.rows[control.lift - 1]))
                np.testing.assert_allclose(command[:7], control.rows[tick, :7], atol=1.e-9)
                self.assertTrue(np.all(abs(command - before) <= bank.step + 1.e-8))
            nominal = control.rows[control.lift - 1, 7:]
            delta = bank.evaluate(command[7:], grip.rotation)[0] - bank.evaluate(nominal, grip.rotation)[0]
            self.assertGreater(delta[far] @ grip.inward[far], .0001)
            np.testing.assert_allclose(np.delete(delta, far, axis=0), 0., atol=1.e-9)

    def test_both_pads_move_around_a_displaced_corner_without_releasing_the_other_object(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        bank, grip = candidate.bank, candidate.grip
        measured = candidate.rows[candidate.lift - 1]
        pair = grip.lanes == 0
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 13)] * 3), axis=-1).reshape(-1, 3)
        surface = grid[(abs(grid) == 1.).any(axis=1)]
        stable = surface * [.018, .006, .012] + [.024, 0., .012]

        def response(shift_m: float, reverse: bool) -> np.ndarray:
            control = deepcopy(candidate)
            control.previous = control.rows[control.lift - 19].copy()
            small = surface * [.006, .008, .012] + [-.024 + shift_m, 0., .012]
            targets = (stable[::-1], small[::-1]) if reverse else (small, stable)
            for tick in range(control.lift - 18, control.lift):
                previous = control.previous
                command = control(CloudFrame(tick, targets, self.table, measured))
                np.testing.assert_allclose(command[:7], control.rows[tick, :7], atol=1.e-9)
                self.assertTrue(np.all(abs(command - previous) <= bank.step + 1.e-8))
            return bank.evaluate(command[7:], grip.rotation)[0]

        nominal = response(0., False)
        for sign in (-1., 1.):
            shifted = response(sign * .014, False)
            np.testing.assert_allclose(shifted, response(sign * .014, True), atol=1.e-9)
            delta = shifted - nominal
            self.assertTrue(np.all(sign * delta[pair, 0] > .001))
            self.assertTrue(np.all(np.sum(delta[pair] * grip.inward[pair], axis=1) > 0.))
            np.testing.assert_allclose(delta[~pair], 0., atol=1.e-9)

    def test_early_closure_realigns_a_displaced_pair_before_the_final_squeeze(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        bank, grip = candidate.bank, candidate.grip
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 13)] * 3), axis=-1).reshape(-1, 3)
        surface = grid[(abs(grid) == 1.).any(axis=1)]
        broad = surface * [.018, .012, .015] + [.024, 0., .015]
        narrow = surface * [.006, .009, .015] + [-.024, 0., .015]

        def response(shift_m: float, reverse: bool) -> np.ndarray:
            control = deepcopy(candidate)
            control.previous = control.rows[control.lift - 46].copy()
            for tick in range(control.lift - 45, control.lift - 18):
                offset = shift_m if tick >= control.lift - 34 else 0.
                clouds = (narrow + [offset, 0., 0.], broad)
                if reverse:
                    clouds = tuple(p[::-1] for p in clouds[::-1])
                previous = control.previous
                command = control(CloudFrame(tick, clouds, self.table, control.rows[tick - 1]))
                if not offset:
                    np.testing.assert_allclose(command, control.rows[tick], atol=1.e-9)
                self.assertTrue(np.all(abs(command - previous) <= bank.step + 1.e-8))
                self.assertTrue(np.all(command >= bank.limits[:, 0]))
                self.assertTrue(np.all(command <= bank.limits[:, 1]))
                np.testing.assert_allclose(command[:7], control.rows[tick, :7], atol=1.e-9)
            return bank.evaluate(command[7:], grip.rotation)[0]

        nominal = response(0., False)
        pair = grip.lanes == 0
        for sign in (-1., 1.):
            shifted = response(sign * .017, False)
            np.testing.assert_allclose(shifted, response(sign * .017, True), atol=1.e-9)
            delta = shifted - nominal
            self.assertGreater(np.min(sign * delta[pair, 0]), .001)
            self.assertGreater(np.sum(delta[pair] * grip.inward[pair]), .001)
            np.testing.assert_allclose(delta[~pair], 0., atol=1.e-9)

    def test_asymmetric_pinch_lands_low_and_settles_with_both_pairs_closed(self) -> None:
        narrow = self.targets[0] * [1., .70, .85]
        thin = self.targets[1] * [1., 1.7, .43]
        control = Candidate((self.body,))
        control(CloudFrame(0, (narrow, thin), self.table, self.q))
        grip, bank = control.grip, control.bank
        pair = grip.lanes == 1
        opened = grip.palm_m + bank.evaluate(grip.opened, grip.rotation)[0]
        closed = grip.palm_m + bank.evaluate(grip.closed, grip.rotation)[0]
        gap = abs(opened[pair, 1]) - bank.radii[pair] - thin[:, 1].max()
        self.assertGreater(gap.min(), .0055)
        preload = narrow[:, 1].max() + bank.radii[~pair] - abs(closed[~pair, 1])
        self.assertGreater(preload.min(), .0055)
        dwell = control.rows[control.lift - 9:control.lift - 1]
        self.assertLess(np.ptp(dwell, axis=0).max(), 1.e-8)
        poses = bank.tree.link_transforms(dwell[-1, bank.order], self.body.base_pose_world)
        clearance = bank.pads(poses)[bank.rank][pair, 2] - bank.radii[pair]
        self.assertGreater(clearance.min(), .0)
        self.assertLess(clearance.max(), .0013)

    def test_balanced_side_contacts_do_not_bias_the_other_fingers_during_closure(self) -> None:
        control = Candidate((self.body,))
        control(CloudFrame(0, self.targets, self.table, self.q))
        measured = control.rows[control.lift - 1].copy()
        control.previous = control.rows[control.lift - 19].copy()
        centerline = np.column_stack((np.zeros(32), np.repeat([-.012, .012], 16),
                                      np.tile(np.linspace(0., .03, 16), 2)))
        clouds = tuple(np.vstack((p, centerline + p.mean(axis=0) * [1., 1., 0.])) for p in self.targets)
        for tick in range(control.lift - 18, control.lift):
            command = control(CloudFrame(tick, clouds, self.table, measured))
            np.testing.assert_allclose(command, control.rows[tick], atol=1.e-9)

    def test_shallow_pair_reaches_the_low_edge_without_lowering_the_tall_pair(self) -> None:
        low = self.targets[0] * [1., 1.3, .22]
        high = self.targets[1] * [1., .75, 2.2]
        control = Candidate((self.body,))
        control(CloudFrame(0, (low, high), self.table, self.q))
        grip, bank = control.grip, control.bank
        frames = bank.tree.link_transforms(control.rows[control.lift - 1, bank.order], self.body.base_pose_world)
        z = np.array([frames[tip][2, 3] for tip in bank.tips])[bank.rank]
        self.assertGreater(z.min(), 0.)
        self.assertLess(z[grip.lanes == 0].max(), .003)
        self.assertGreater(z[grip.lanes == 1].min(), .012)
        for lane in (0, 1):
            np.testing.assert_allclose(grip.inward[grip.lanes == lane].sum(axis=0), 0., atol=1.e-8)

    def test_lateral_drift_moves_only_the_narrow_pair_and_respects_point_order(self) -> None:
        narrow = self.targets[0] * [1., .70, .85]
        other = self.targets[1]
        control = Candidate((self.body,))
        control(CloudFrame(0, (narrow, other), self.table, self.q))
        q = control.rows[control.lift]
        control.previous = q.copy()

        def response(targets: tuple[np.ndarray, ...]) -> np.ndarray:
            candidate = deepcopy(control)
            command = q
            for tick in range(control.lift, control.lift + 16):
                command = candidate(CloudFrame(tick, targets, self.table, q))
            return candidate.bank.evaluate(command[7:], candidate.grip.rotation)[0]

        moved = narrow - [.008, 0., 0.]
        shifted = response((moved, other))
        np.testing.assert_allclose(shifted, response((other[::-1], moved[::-1])), atol=1.e-9)
        delta = shifted - response((narrow, other))
        self.assertLess(delta[control.grip.lanes == 0, 0].mean(), -.0005)
        np.testing.assert_allclose(delta[control.grip.lanes == 1], 0., atol=1.e-9)

    def test_low_pair_follows_a_stalled_target_without_displacing_the_loaded_tall_pair(self) -> None:
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 9)] * 3), axis=-1).reshape(-1, 3)
        low = grid * [.018, .017, .008] + [-.024, 0., .008]
        tall = grid * [.018, .011, .031] + [.024, 0., .031]
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, (low, tall), self.table, self.q))
        bank, grip = candidate.bank, candidate.grip
        loaded = grip.lanes == 1
        q = candidate.rows[candidate.lift].copy()
        resisted = -.006 * grip.inward * loaded[:, None]
        q[7:] = np.clip(q[7:] + candidate.projection @ resisted.ravel(), *bank.limits[7:].T)
        candidate.previous = candidate.rows[candidate.lift].copy()
        candidate(CloudFrame(candidate.lift, (low, tall), self.table, q))

        def response(stalled: bool, reverse: bool) -> np.ndarray:
            control = deepcopy(candidate)
            start, _ = forward_kinematics(bank.arm.chain, q[:7], bank.arm.base)
            for tick in range(control.lift + 1, control.lift + 21):
                measured = q.copy()
                measured[:7] = control.rows[tick - 1, :7]
                current, _ = forward_kinematics(bank.arm.chain, measured[:7], bank.arm.base)
                shift = current - start
                clouds = (low if stalled else low + shift, tall + shift)
                if reverse:
                    clouds = tuple(p[::-1] for p in clouds[::-1])
                command = control(CloudFrame(tick, clouds, self.table, measured))
            return bank.evaluate(command[7:], grip.rotation)[0]

        stationary = response(False, False)
        following = response(True, False)
        np.testing.assert_allclose(following, response(True, True), atol=1.e-9)
        np.testing.assert_allclose(stationary[loaded], following[loaded], atol=1.e-9)
        self.assertLess((following - stationary)[~loaded, 2].mean(), -.0002)

    def test_support_loss_with_equal_finger_tracking_only_follows_the_grounded_object(self) -> None:
        candidate = Candidate((self.body,))
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 11)] * 3), axis=-1).reshape(-1, 3)
        surface = grid[(abs(grid) == 1.).any(axis=1)]
        block = surface * [.018, .012, .015] + [0., 0., .015]
        targets = block - [.024, 0., 0.], block + [.024, 0., 0.]
        candidate(CloudFrame(0, targets, self.table, self.q))
        bank, grip = candidate.bank, candidate.grip
        q = candidate.rows[candidate.lift].copy()
        candidate.previous = q.copy()
        candidate(CloudFrame(candidate.lift, targets, self.table, q))
        start, _ = forward_kinematics(bank.arm.chain, q[:7], bank.arm.base)

        def response(stalled: int | None, reverse: bool) -> np.ndarray:
            control = deepcopy(candidate)
            for tick in range(control.lift + 1, control.lift + 21):
                measured = control.rows[tick - 1]
                current, _ = forward_kinematics(bank.arm.chain, measured[:7], bank.arm.base)
                clouds = tuple(p if lane == stalled else p + (current - start) for lane, p in enumerate(targets))
                if reverse:
                    clouds = tuple(p[::-1] for p in clouds[::-1])
                previous = control.previous
                command = control(CloudFrame(tick, clouds, self.table, measured))
                np.testing.assert_allclose(command[:7], control.rows[tick, :7], atol=1.e-9)
                self.assertTrue(np.all(abs(command - previous) <= bank.step + 1.e-8))
                self.assertTrue(np.all(command >= bank.limits[:, 0]))
                self.assertTrue(np.all(command <= bank.limits[:, 1]))
                if current[2] - start[2] < .002:
                    self.assertIsNone(control.stalled)
            self.assertEqual(control.stalled, stalled)
            return bank.evaluate(command[7:], grip.rotation)[0]

        carried = response(None, False)
        for lane in (0, 1):
            recovered = response(lane, False)
            np.testing.assert_allclose(recovered, response(lane, True), atol=1.e-9)
            delta = recovered - carried
            pair = grip.lanes == lane
            np.testing.assert_allclose(delta[~pair], 0., atol=1.e-9)
            self.assertLess(delta[pair, 2].mean(), -.0005)
            self.assertGreater(np.sum(delta[pair] * grip.inward[pair]), .0005)

    def test_oblique_low_part_closes_before_the_taller_neighbor(self) -> None:
        grid = np.stack(np.meshgrid(*[np.linspace(-1., 1., 9)] * 3), axis=-1).reshape(-1, 3)
        surface = grid[(abs(grid) == 1.).any(axis=1)]
        c, s = np.cos(.48), np.sin(.48)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        low = (surface * [.022, .010, .008]) @ rotation.T + [-.029, 0., .008]
        high = surface * [.014, .012, .023] + [.029, 0., .023]
        control = Candidate((self.body,))
        control(CloudFrame(0, (low, high), self.table, self.q))
        bank, grip = control.bank, control.grip
        lower = grip.lanes == 0
        self.assertGreater(abs(grip.inward[lower] @ rotation[:, 1]).min(), .98)
        self.assertLess(abs(grip.inward[~lower, 0]).max(), .05)
        clouds = np.array([low, high])[grip.lanes]
        contact = np.full(4, control.lift)
        for tick in range(0, control.lift):
            frames = bank.tree.link_transforms(control.rows[tick, bank.order], self.body.base_pose_world)
            pads = bank.pads(frames)[bank.rank]
            separation = np.linalg.norm(clouds - pads[:, None], axis=2).min(1) - bank.radii
            contact[separation <= 0.] = np.minimum(contact[separation <= 0.], tick)
        self.assertLess(contact[lower].max(), contact[~lower].min())
        self.assertLess(contact.max(), control.lift)
        swapped = Candidate((self.body,))
        swapped(CloudFrame(0, (high[::-1], low[::-1]), self.table, self.q))
        np.testing.assert_allclose(swapped.rows, control.rows, atol=1.e-9)

    def test_sparse_masks_and_mixed_environment_keep_same_plan_after_permutation(self) -> None:
        rng = np.random.default_rng(19)
        a, b = (rng.uniform(p.min(0), p.max(0), (32, 3)) for p in self.targets)
        env = np.vstack([self.table[:24], np.tile([.2, .3, .03], (8, 1))])

        def plan(targets: tuple[np.ndarray, ...], environment: np.ndarray) -> np.ndarray:
            control = Candidate((self.body,))
            attempt = CloudAttempt("T5", (self.body,), control, simulated=True)
            attempt.step(0, targets, environment, self.q)
            return control.rows

        np.testing.assert_allclose(plan((a, b), env), plan((b[::-1], a[::-1]), env[::-1]), atol=1.e-10)

    def test_calibrated_distal_hinges_match_fixed_pad_frames(self) -> None:
        tips = tuple("rh_" + digit + "J1" for digit in self.body.fingertip_links)
        active = tuple(j for j in self.body.kinematic_joints if j.name not in self.body.fingertip_links)
        spheres = tuple((tip, (0., 0., .013), .0085 / .48) for tip in tips)
        body = replace(self.body, fingertip_links=tips[::-1], kinematic_joints=active, link_collision_spheres=spheres)
        fixed, hinged = Candidate((self.body,)), Candidate((body,))
        for control in (fixed, hinged):
            control(CloudFrame(0, self.targets, self.table, self.q))
        np.testing.assert_allclose(hinged.rows, fixed.rows, atol=1.e-7)

    def test_stored_correction_does_not_exceed_calibrated_travel_under_sustained_slip(self) -> None:
        control = Candidate((self.body,))
        control(CloudFrame(0, self.targets, self.table, self.q))
        q = control.rows[control.lift]
        control.previous = q.copy()
        control(CloudFrame(control.lift, self.targets, self.table, q))
        dropped = tuple(p - [0., 0., .02] for p in self.targets)
        for tick in range(control.lift + 1, control.lift + 81):
            row = control(CloudFrame(tick, dropped, self.table, q))
            np.testing.assert_allclose(row[7:] - control.grip.closed, control.bias, atol=1.e-12)
        self.assertGreater(np.max(abs(control.bias)), .01)

    def test_drop_adjusts_only_affected_pair_despite_mask_and_point_permutation(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        q = candidate.rows[candidate.lift]
        candidate.previous = q.copy()
        candidate(CloudFrame(candidate.lift, self.targets, self.table, q))
        a, b = self.targets
        falling = a - [0., 0., .018]

        def observe(clouds: tuple[np.ndarray, ...]) -> np.ndarray:
            control = deepcopy(candidate)
            command = q
            for tick in range(candidate.lift + 1, candidate.lift + 17):
                command = control(CloudFrame(tick, clouds, self.table, q))
            grip = control.grip
            return control.bank.evaluate(command[7:], grip.rotation)[0]

        stable = observe((a, b))
        early = observe((a - [0., 0., .006], b))
        moved = observe((falling, b))
        np.testing.assert_allclose(moved, observe((b[::-1], falling[::-1])), atol=1.e-10)
        delta = np.sum((moved - stable) * candidate.grip.inward, axis=1)
        early_delta = np.sum((early - stable) * candidate.grip.inward, axis=1)
        self.assertTrue(np.all(early_delta[candidate.grip.lanes == 0] > .00005))
        np.testing.assert_allclose(early_delta[candidate.grip.lanes == 1], 0., atol=1.e-10)
        self.assertTrue(np.all(delta[candidate.grip.lanes == 0] > .0001))
        np.testing.assert_allclose(delta[candidate.grip.lanes == 1], 0., atol=1.e-10)

    def test_wrist_drift_across_pinch_is_corrected_before_load_transfer(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        arm = candidate.bank.arm
        direction = candidate.grip.inward[0]
        start = candidate.lift - 60
        candidate.previous = candidate.rows[start - 1].copy()
        for tick in range(start, candidate.lift):
            measured = candidate.rows[tick - 1].copy()
            pos, rot = forward_kinematics(arm.chain, measured[:7], arm.base)
            measured[:7] = inverse_kinematics(arm.chain, measured[:7], pos + .015 * direction, rot,
                                              arm.base, joint_limits_rad=candidate.bank.limits[:7])
            previous = candidate.previous
            command = candidate(CloudFrame(tick, self.targets, self.table, measured))
            self.assertTrue(np.all(abs(command - previous) <= candidate.bank.step + 1.e-9))
        actual, _ = forward_kinematics(arm.chain, command[:7], arm.base)
        nominal, _ = forward_kinematics(arm.chain, candidate.rows[tick, :7], arm.base)
        self.assertLess((actual - nominal) @ direction, -.004)
        self.assertLess(abs(actual[2] - nominal[2]), .001)
        self.assertLessEqual(np.linalg.norm(candidate.wrist_offset_m), candidate.travel_m + 1.e-9)

    def test_partial_lift_returns_vertically_before_opening_then_retries_on_fresh_controller(self) -> None:
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, self.targets, self.table, self.q))
        q = candidate.rows[-1]
        candidate.previous = q.copy()
        commands = []
        low, high = np.asarray(self.body.joint_limits_rad).T
        for tick in range(355, 481):
            rise_m = .14 if tick < 440 else 0.
            masks = self.targets[0], self.targets[1] + [0., 0., rise_m]
            row = candidate(CloudFrame(tick, masks, self.table, q))
            self.assertTrue(np.all((row >= low + .0001) & (row <= high - .0001)))
            self.assertTrue(np.all(abs(row - q) <= candidate.bank.step + 1.e-9))
            commands.append(row)
            q = row
        xyz_m, _ = forward_kinematics(candidate.bank.arm.chain, np.array(commands)[:, :7], self.body.base_pose_world)
        self.assertLess(np.ptp(xyz_m[:75, :2], axis=0).max(), .003)
        self.assertGreater(xyz_m[0, 2] - xyz_m[75, 2], .1)
        self.assertIn(candidate.recovery.phase, ("open", "retreat"))
        with self.assertRaisesRegex(ValueError, "fresh"):
            candidate.begin_retry(1)
        retry = Candidate((self.body,))
        retry.begin_retry(1)
        commands = []
        for tick in range(481):
            row = retry(CloudFrame(tick, self.targets, self.table, q))
            self.assertTrue(np.all((row >= low + .0001) & (row <= high - .0001)))
            self.assertTrue(np.all(abs(row - q) <= candidate.bank.step + 1.e-9))
            commands.append(row)
            q = row
        xyz_m, _ = forward_kinematics(candidate.bank.arm.chain, np.array(commands)[:, :7], self.body.base_pose_world)
        self.assertGreater(xyz_m[-121:, 2].min() - xyz_m[:, 2].min(), .120)

    def test_wide_separated_lanes_use_independent_openings_without_changing_mask_order(self) -> None:
        wide = tuple(p * [1.2, 1.7, 1.] for p in self.targets)
        far = wide[0], wide[1] + [.012, 0., 0.]
        paths = []
        for targets, independent in ((wide, False), (far, True), (far[::-1], True)):
            controller = Candidate((self.body,))
            controller(CloudFrame(0, targets, self.table, self.q))
            self.assertEqual(controller.grip.independent, independent)
            paths.append(controller.rows)
        np.testing.assert_allclose(paths[1], paths[2])

    def test_broad_lower_face_closes_first_even_at_moderate_height_contrast(self) -> None:
        short, tall = self.targets
        targets = short * [1., 2.4, 1.2], tall * [1., 1., 1.9]
        controller = Candidate((self.body,))
        controller(CloudFrame(0, targets, self.table, self.q))
        grip = controller.grip
        self.assertGreater(grip.lead.max(), .1)
        self.assertLess(grip.lead.min(), -.05)
        pads = grip.palm_m + controller.bank.evaluate(grip.closed, grip.rotation)[0]
        self.assertLess(pads[grip.lanes == 0, 2].max(), .013)

    def test_flat_parts_receive_independent_opposing_contacts_across_their_short_faces(self) -> None:
        grid = np.array(list(product(np.linspace(-.028, .028, 19), (-.006, .006), (0., .010))))
        for angle_rad in (-.6, .6):
            c, s = np.cos(angle_rad), np.sin(angle_rad)
            local = grid @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
            masks = tuple(local + [x, 0., 0.] for x in (-.032, .032))
            candidate = Candidate((self.body,))
            candidate(CloudFrame(0, masks, self.table, self.q))
            self.assertIsNone(candidate.enclosure)
            grip = candidate.grip
            for i in range(2):
                inward = grip.inward[grip.lanes == i]
                np.testing.assert_allclose(inward.sum(0), 0., atol=1.e-10)
                self.assertGreater(abs(inward[0] @ [-s, c, 0.]), .99)

    def test_touching_flat_parts_keep_open_fingers_clear_of_the_center_seam(self) -> None:
        plate = np.array(list(product(np.linspace(-.018, .018, 13), np.linspace(-.029, .029, 13), (0., .01))))
        targets = plate - [.018, 0., 0.], plate + [.018, 0., 0.]
        candidate = Candidate((self.body,))
        candidate(CloudFrame(0, targets, self.table, self.q))
        grip = candidate.grip
        pads = grip.palm_m + candidate.bank.evaluate(grip.opened, grip.rotation)[0]
        self.assertTrue(np.all(abs(pads[:, 1]) > .029 + candidate.bank.radii))

    def test_oblique_lower_lane_keeps_its_opening_on_its_own_side(self) -> None:
        grid = np.array(list(product(np.linspace(-.028, .028, 19), (-.007, .007), (0., .010))))
        for angle_rad in (-.7, .7):
            c, s = np.cos(angle_rad), np.sin(angle_rad)
            low = grid @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) - [.021, 0., 0.]
            high = np.array(list(product((.006, .036), (-.018, .018), (0., .036))))
            controller = Candidate((self.body,))
            controller(CloudFrame(0, (low, high), self.table, self.q))
            grip, bank = controller.grip, controller.bank
            tips = grip.palm_m + bank.evaluate(grip.opened, grip.rotation)[0]
            self.assertLess(tips[grip.lanes == 0, 0].max(), -bank.radii.min())
            self.assertGreater(tips[grip.lanes == 1, 0].min(), bank.radii.min())

    def test_unloaded_pair_displaced_to_one_side_tracks_both_edges_within_clearance(self) -> None:
        controller = Candidate((self.body,))
        controller(CloudFrame(0, self.targets, self.table, self.q))
        grip = controller.grip
        pair = grip.lanes == 0
        pads = grip.palm_m + controller.target
        across = np.cross(grip.inward[pair][0], [0., 0., 1.])
        toward = .011 * grip.inward + .008 * across
        gap = np.where(pair, .006, 0.)
        correction = np.zeros_like(pads)
        controller._seat(pads, toward, gap, np.zeros(4), correction)
        self.assertTrue(np.all(correction[pair] @ across > 0.))
        self.assertTrue(np.all(np.linalg.norm(correction, axis=1) <= controller.travel_m + 1.e-10))
        np.testing.assert_array_equal(correction[~pair], 0.)
        correction.fill(0.)
        controller._seat(pads, toward, gap, np.full(4, .008), correction)
        np.testing.assert_array_equal(correction, 0.)

    def test_narrow_oblique_parts_need_separate_openings_despite_small_gap(self) -> None:
        grid = np.array(list(product(np.linspace(-.024, .024, 19), (-.006, .006), (0., .032))))
        for angle_rad in (-.8, .8):
            c, s = np.cos(angle_rad), np.sin(angle_rad)
            local = grid @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
            masks = tuple(local + [x, 0., 0.] for x in (-.024, .024))
            controller = Candidate((self.body,))
            controller(CloudFrame(0, masks, self.table, self.q))
            self.assertTrue(controller.grip.independent)

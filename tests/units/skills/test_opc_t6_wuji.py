import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec
from dg_primitives import default_xarm7_xhand_chain, kinematic_tree_from_embodiment
from skills import CloudAttempt, CloudFrame
from skills.opc_t6_wuji import Candidate


def _body(side: str) -> EmbodimentPublicSpec:
    arm = default_xarm7_xhand_chain(side)
    joints = []
    parent = "base"
    zero = (0., 0., 0.)
    for name, origin, axis in zip(arm.arm_joint_names, arm.origins, arm.axes):
        joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis, (-3.5, 3.5), 3.))
        parent = name
    joints.append(KinematicJointSpec("mount", parent, "palm", "fixed", arm.palm_offset, zero))
    sign = 1. if side == "right" else -1.
    limits = (0., 1.55) if sign > 0 else (-1.55, 0.)
    tips = []
    spheres = []
    for digit in range(5):
        parent = "palm"
        for link in range(4):
            name = f"digit{digit}_{link}"
            origin = (0., sign * (digit - 2.5) * .018, .07 if digit else .03) if not link else (
                0., 0., (0., .032, .006, .024)[link])
            axis = (0., sign, 0.) if link != 1 else (1., 0., 0.)
            joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis,
                                              limits if link != 1 else (-.35, .35), 2.5))
            parent = name
        tip = f"tip{digit}"
        joints.append(KinematicJointSpec(tip, parent, tip, "fixed", (0., 0., .015), zero))
        tips.append(tip)
        spheres.append((tip, zero, .009))
    active = [j for j in joints if j.joint_type == "revolute"]
    return EmbodimentPublicSpec("wuji", side, arm.base_pose, tuple(j.name for j in active),
                                 tuple(j.limits_rad for j in active), "palm", tuple(tips), 7, 20,
                                 tuple(joints), tuple(spheres))


def _scene(rails: bool, yaw_rad: float = .0) -> tuple[np.ndarray, np.ndarray]:
    wall = list(product(np.linspace(-.09, .09, 6), np.linspace(-.135, .135, 7), (0., .080)))
    if rails:
        for sign in (1., -1.):
            wall.extend(product(np.linspace(-.05, .05, 6), sign * np.linspace(.135, .17, 4), (.058, .075)))
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    points = np.array(wall) @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) + [.43, 0., 0.]
    return points, points * [1., 1., 0.]


def _initial() -> np.ndarray:
    return np.tile([0., .35, 0., 1.25, 0., .9, 0.] + [0.] * 20, 2)


def _pads(body: EmbodimentPublicSpec, q_rad: np.ndarray) -> np.ndarray:
    tree = kinematic_tree_from_embodiment(body)
    order = [body.joint_names.index(name) for name in tree.active_joint_names]
    frames = tree.link_transforms(q_rad[order], body.base_pose_world)
    return np.stack([frames[tip][:3, 3] for tip in body.fingertip_links[1:]])


class TestWujiCarrier(unittest.TestCase):
    def setUp(self):
        self.bodies = (_body("right"), _body("left"))
        self.points, self.table = _scene(False)

    def _safe_reset(self) -> np.ndarray:
        low, high = np.array([lim for b in self.bodies for lim in b.joint_limits_rad]).T
        return np.clip(_initial(), low + 1e-4, high - 1e-4)

    def _replay(self, rails=False, yaw=.0, reverse=False, disturbance=""):
        bodies = self.bodies[::-1] if reverse else self.bodies
        points, table = _scene(rails, yaw)
        controller = Candidate(bodies)
        attempt = CloudAttempt("T6", bodies, controller)
        rng = np.random.default_rng(43)
        q = _initial()
        rows = []
        for tick in range(481):
            phase = np.clip((tick - 244.) / 106., 0., 1.)
            lift = .153 * phase**2 * (3. - 2. * phase)
            surface = points + [0., 0., lift]
            measured = q.copy()
            if tick >= 360:
                if disturbance == "drift":
                    surface[:, 1] += .012
                if disturbance == "tilt":
                    surface[:, 2] += .1 * points[:, 1]
                if disturbance == "slip":
                    surface[:, 2] -= .019
                if disturbance == "stall":
                    measured[11] = 0.
                    measured[13] = 0.
            if reverse:
                surface, table = rng.permutation(surface), rng.permutation(table)
            q = attempt.step(tick, surface, table, measured)
            rows.append(q)
        return np.stack(rows).reshape(481, 2, -1)[:, ::-1 if reverse else 1]

    def _locations(self, row):
        return np.stack([_pads(body, q) for body, q in zip(self.bodies, row)])

    def test_flared_walls_seat_below_the_rim_with_opposing_thumb_braces(self) -> None:
        wall = np.array(list(product(np.linspace(-.07, .07, 15), (-.125, .125), np.linspace(0., .13, 15))))
        wall[:, 1] *= .9 + .2 * wall[:, 2] / .13
        wall[:, 0] += .41
        paths = []
        for surface in (wall, wall[::-1]):
            candidate = Candidate(self.bodies)
            candidate(CloudFrame(0, (surface,), self.table, _initial()))
            self.assertEqual(len(candidate.paths), 2)
            paths.append(np.stack(candidate.paths))
            for hand, end, path in zip(candidate.hands, candidate.ends, candidate.paths, strict=True):
                self.assertEqual(end.ledge_m, 0.)
                self.assertLess(end.face_m[2], .055)
                frames = hand.tree.link_transforms(path[244, hand.order], hand.body.base_pose_world)
                thumb = frames[hand.thumb][:3, 3]
                self.assertGreater(thumb[2] - end.face_m[2], .02)
                self.assertLess(np.linalg.norm(surface - thumb, axis=1).min(), .021)
                self.assertGreater(hand._pads(frames)[:, 2].min(), .02)
        np.testing.assert_array_equal(*paths)

    def test_opposed_wall_pads_lift_together_and_stay_in_limits(self):
        rows = self._replay(yaw=.33)
        self.assertEqual(rows.shape, (481, 2, 27))
        np.testing.assert_array_equal(rows[0].ravel(), self._safe_reset())
        low, high = np.array([lim for b in self.bodies for lim in b.joint_limits_rad]).T
        commands = rows.reshape(481, -1)
        self.assertTrue(np.all((commands >= low + 1e-4) & (commands <= high - 1e-4)))
        velocity = np.abs(np.diff(rows, axis=0)) * 120.
        self.assertLessEqual(velocity[:, :, :7].max(), 3.00001)
        self.assertLessEqual(velocity[:, :, 7:].max(), 2.50001)
        axis = np.array([-np.sin(.33), np.cos(.33), 0.])
        grip = self._locations(rows[244])
        offset = (grip - [.43, 0., 0.]) @ axis
        np.testing.assert_allclose(offset[0], -.1395, atol=.001)
        np.testing.assert_allclose(offset[1], .1395, atol=.001)
        self.assertGreater(grip[:, :, 2].min(), .015)
        lifted = self._locations(rows[360])
        np.testing.assert_allclose(lifted - grip, np.broadcast_to([0., 0., .153], grip.shape), atol=.002)
        self.assertLess(np.ptp(rows[360:], axis=0).max(), .0001)

    def test_both_hands_enter_under_rails_after_clearing_their_outside_edges(self):
        rows = self._replay(rails=True)
        before = self._locations(rows[191])
        grip = self._locations(rows[244])
        self.assertTrue(np.all(np.abs(before[:, :, 1]) > .18))
        self.assertTrue(np.all(grip[:, :, 2] + .009 < .058))
        self.assertTrue(np.all(np.abs(grip[:, :, 1]) < .17))
        self.assertTrue(np.all(np.abs(grip[:, :, 1]) - .009 > .135))
        self.assertTrue(np.all(self._locations(rows[-1])[:, :, 2] > .17))

    def test_low_mounting_posts_do_not_hide_the_rail_and_narrow_gaps_limit_insertion(self):
        for backing_m in (.105, .132):
            with self.subTest(backing_m=backing_m):
                wall = list(product(np.linspace(-.1, .1, 10), (-backing_m, backing_m), np.linspace(0., .21, 18)))
                rails = list(product(np.linspace(-.06, .06, 10), (-.155, .155), (.162, .188)))
                posts = list(product((-.045, .045), (-.155, .155), np.linspace(.076, .175, 9)))
                target = np.array(wall + rails + posts) + [.42, 0., 0.]
                attempt = CloudAttempt("T6", self.bodies, Candidate(self.bodies))
                row = _initial()
                for tick in range(245):
                    row = attempt.step(tick, target, self.table, row)
                pads = self._locations(row.reshape(2, -1))
                depth_m = np.abs(pads[:, :, 1])
                self.assertTrue(np.all(depth_m > backing_m + .011))
                self.assertTrue(np.all(depth_m < (.136 if backing_m < .12 else .149)))
                self.assertGreater(pads[:, :, 2].min(), .134)
                self.assertLess(pads[:, :, 2].max() + .009, .162)

    def test_joint_order_and_independent_point_permutations_preserve_leveling(self):
        rows = self._replay(disturbance="tilt")
        np.testing.assert_allclose(rows, self._replay(reverse=True, disturbance="tilt"), atol=1e-9)
        pads = self._locations(rows[-1])
        self.assertGreater(np.mean(pads[0, :, 2]) - np.mean(pads[1, :, 2]), .006)

    def test_slip_tightens_both_hands_but_stall_releases_only_the_loaded_hand(self):
        tight = self._locations(self._replay(disturbance="slip")[-1])
        relief = self._locations(self._replay(disturbance="stall")[-1])
        self.assertTrue(np.all(np.abs(tight[:, :, 1]) < .136))
        self.assertTrue(np.all(relief[0, :, 1] < -.143))
        np.testing.assert_allclose(relief[1, :, 1], .1395, atol=.001)

    def test_lateral_motion_keeps_the_rail_span_while_following_the_carrier(self):
        rows = self._replay(rails=True, disturbance="drift")
        grip = self._locations(rows[359])
        final = self._locations(rows[-1])
        np.testing.assert_allclose(final[:, :, 1] - grip[:, :, 1], .008, atol=.001)

    def test_offset_pads_converge_on_both_sides_above_the_table_for_short_walls(self):
        bodies = []
        for body in self.bodies:
            joints = tuple(replace(j, origin_xyz_m=(0., 0., .015 - .004 * body.fingertip_links.index(j.child)))
                           if j.child in body.fingertip_links else j for j in body.kinematic_joints)
            spheres = tuple((t, (0., 0., -.006), .012) for t in body.fingertip_links)
            bodies.append(replace(body, kinematic_joints=joints, link_collision_spheres=spheres))
        surface = self.points * [1., 1., .56]
        attempt = CloudAttempt("T6", tuple(bodies), Candidate(tuple(bodies)))
        row = _initial()
        for tick in range(245):
            row = attempt.step(tick, surface, self.table, row)
        for body, q in zip(bodies, np.split(row, 2)):
            tree = kinematic_tree_from_embodiment(body)
            order = [body.joint_names.index(name) for name in tree.active_joint_names]
            frames = tree.link_transforms(q[order], body.base_pose_world)
            centers = np.array([frames[t][:3, :3] @ offset + frames[t][:3, 3]
                                for t, offset, _ in body.link_collision_spheres[1:]])
            self.assertLess(np.ptp(centers[:, 2]), .004)
            self.assertGreater(centers[:, 2].min() - .012, .002)
            np.testing.assert_allclose(np.abs(centers[:, 1]), .1395, atol=.001)

    def test_blocked_spread_and_flexion_yield_independently_and_recover_after_release(self):
        controller = Candidate(self.bodies)
        attempt = CloudAttempt("T6", self.bodies, controller)
        q = _initial()
        rows = []
        baseline = self._replay().reshape(481, -1)
        first = 7 + 2 * 4
        second = 27 + 7 + 3 * 4
        for tick in range(350):
            measured = q.copy()
            if 236 <= tick < 254:
                measured[first + 1] = .19
                measured[second] = -.10
            row = attempt.step(tick, self.points, self.table, measured)
            rows.append(row)
            q = row
        self.assertGreater(rows[251][first + 1], .06)
        self.assertGreater(rows[251][second], -.15)
        unaffected = np.array([j for j in range(len(q)) if j % 27 >= 7 and j not in (first + 1, second)])
        np.testing.assert_allclose(rows[251][unaffected], baseline[251, unaffected], atol=1e-8)
        np.testing.assert_allclose(rows[-1][[first + 1, second]], baseline[349, [first + 1, second]], atol=1e-6)
        self.assertLessEqual(np.abs(np.diff(np.array(rows)[:, first + 1])).max(), .00601)

    def test_wall_slip_closes_early_with_a_bounded_change_in_span(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(305):
            q = controller(CloudFrame(tick, (self.points,), self.table, q))
            if tick == 244:
                grip = self._locations(q.reshape(2, -1))
            if tick == 272:
                early = self._locations(q.reshape(2, -1))
        settled = self._locations(q.reshape(2, -1))
        self.assertTrue(np.all(np.abs(grip[:, :, 1]) - np.abs(early[:, :, 1]) > .002))
        self.assertTrue(np.all(np.abs(grip[:, :, 1]) - np.abs(settled[:, :, 1]) <= .0061))

    def test_supported_load_during_lift_and_hold_preserves_the_closed_posture(self):
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(481):
            phase = np.clip((tick - 244.) / 106., 0., 1.)
            surface = self.points + [0., 0., .153 * phase**2 * (3. - 2. * phase)]
            measured = row.copy()
            if tick >= 300:
                measured[11] -= .06
                measured[27 + 15] += .06
            row = controller(CloudFrame(tick, (surface,), self.table, measured))
            if tick == 299:
                closed = row.reshape(2, -1)[:, 7:].copy()
            if tick >= 300:
                np.testing.assert_allclose(row.reshape(2, -1)[:, 7:], closed, atol=1e-8)

    def test_distal_load_on_a_rail_does_not_open_the_hook_at_liftoff(self):
        controller = Candidate(self.bodies)
        points, table = _scene(True)
        q = _initial()
        for tick in range(260):
            measured = q.copy()
            if tick >= 239:
                measured[14] -= .18
            q = controller(CloudFrame(tick, (points,), table, measured))
            if tick == 238:
                hook = q[14]
            if tick >= 239:
                self.assertAlmostEqual(q[14], hook, places=6)

    def test_low_protrusion_keeps_fingertips_above_the_foot_during_closure(self):
        wall = list(product(np.linspace(-.068, .068, 24), (-.123, .123), np.linspace(.0, .1, 36)))
        foot = list(product(np.linspace(-.05, .05, 20), np.linspace(-.162, -.123, 10), (.012, .025)))
        surface = np.array(wall + foot) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
            if tick >= 191 and tick % 5 == 0:
                right, left = self._locations(row.reshape(2, -1))
                self.assertGreater(right[:, 2].min(), .037)
        self.assertGreater(right[:, 2].mean() - left[:, 2].mean(), .004)
        self.assertLess(abs(right[:, 1]).max(), .14)

    def test_asymmetric_low_rails_get_opposing_contacts_when_only_one_opening_fits(self):
        wall = list(product(np.linspace(-.06, .06, 16), (-.10, .10), np.linspace(.0, .064, 24)))
        rails = list(product(np.linspace(-.05, .05, 16), (-.14,), (.019, .035)))
        rails += list(product(np.linspace(-.05, .05, 16), (.14,), (.042, .058)))
        surface = np.array(wall + rails) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
        grip = self._locations(row.reshape(2, -1))
        np.testing.assert_allclose(abs(grip[:, :, 1]), .1445, atol=.001)
        np.testing.assert_allclose(grip[0, :, 2], .027, atol=.003)
        np.testing.assert_allclose(grip[1, :, 2], .050, atol=.003)

    def test_table_level_rail_pairs_with_the_center_of_the_higher_rail(self) -> None:
        from skills.opc_t6_wuji import _supports

        wall = list(product(np.linspace(-.06, .06, 16), (-.10, .10), np.linspace(.0, .064, 24)))
        rails = list(product(np.linspace(-.05, .05, 16), (-.15,), (.001, .023)))
        rails += list(product(np.linspace(-.05, .05, 16), (.15,), (.036, .060)))
        controller = Candidate(self.bodies)
        for offset_m in (0., .045):
            xyz = np.array(wall + rails) + [.43, 0., offset_m]
            ends = _supports(xyz[::-1], controller.bases_m, offset_m)
            for end in ends:
                expected_m = .012 if end.outward[1] < 0. else .048
                self.assertAlmostEqual(end.face_m[2] - offset_m, expected_m)
                self.assertAlmostEqual(abs(end.face_m[1]), .15)
                self.assertEqual(end.ledge_m, 0.)
                self.assertGreater(end.floor_gap_m, 0.)

    def test_flat_wall_uses_less_preload_than_a_thin_rail(self):
        wall = np.array(list(product(np.linspace(-.08, .08, 25), (-.13, .13), np.linspace(0., .102, 40))))
        surface = wall + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
        pads = self._locations(row.reshape(2, -1))
        self.assertGreater(np.abs(pads[:, :, 1]).min(), .135)
        self.assertLess(np.abs(pads[:, :, 1]).max(), .138)

    def test_early_obstruction_releases_only_the_affected_wrist_and_distal_finger(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(235):
            measured = q.copy()
            if 205 <= tick < 224:
                measured[27 + 21] = q[27 + 21] + .18
            q = controller(CloudFrame(tick, (self.points,), self.table, measured))
            if tick == 220:
                pose = q.reshape(2, -1)
                pads = self._locations(pose)
                self.assertGreater(pose[1, 21], -.20)
                self.assertAlmostEqual(pose[0, 21], .26, delta=.04)
                self.assertGreater(pads[1, 0, 1] + pads[0, 0, 1], .004)
        self.assertLess(abs(q[27 + 21] + .26), .04)

    def test_no_rise_with_unloaded_hands_pauses_lift_and_still_reaches_hold(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(361):
            q = controller(CloudFrame(tick, (self.points,), self.table, q))
            if tick in (244, 256, 261, 360):
                pads = self._locations(q.reshape(2, -1))
                if tick == 244:
                    contact = pads
                if tick == 256:
                    first = pads
                if tick == 261:
                    np.testing.assert_allclose(first[:, :, 2], pads[:, :, 2], atol=.0003)
                    self.assertTrue(np.all(abs(pads[:, :, 1]) < abs(first[:, :, 1])))
                if tick == 360:
                    np.testing.assert_allclose(pads[:, :, 2] - contact[:, :, 2], .153, atol=.001)

    def test_tall_backing_must_not_replace_the_protruding_rim_at_pad_height(self):
        wall = list(product(np.linspace(-.09, .09, 20), (-.105, .105), np.linspace(.0, .076, 40)))
        rail = list(product(np.linspace(-.05, .05, 18), (-.151, .151), (.043, .056)))
        surface = np.array(wall + rail) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
        pads = self._locations(row.reshape(2, -1))
        self.assertTrue(np.all(np.abs(pads[:, :, 1]) > .115))
        self.assertTrue(np.all(pads[:, :, 2] < .043))

    def test_recessed_patch_moves_only_the_unseated_pads_toward_the_surface(self):
        strips = np.linspace(-.075, .075, 91)
        face = list(product(strips, (-.12, .12), np.linspace(.0, .077, 37)))
        wall = np.array(face) + [.43, 0., 0.]
        recess = wall.copy()
        recess[(recess[:, 0] > .43) & (recess[:, 1] > 0.), 1] -= .009
        observed = []
        for points in (wall, recess):
            controller = Candidate(self.bodies)
            q = _initial()
            for tick in range(245):
                q = controller(CloudFrame(tick, (points,), self.table, q))
            observed.append(self._locations(q.reshape(2, -1)))
        plain, fitted = observed
        np.testing.assert_allclose(plain[0], fitted[0], atol=.0001)
        moved = fitted[1, :, 0] > .43
        self.assertEqual(int(moved.sum()), 2)
        self.assertGreater(np.min(plain[1, moved, 1] - fitted[1, moved, 1]), .004)
        self.assertLess(np.max(np.abs(plain[1, :, 2] - fitted[1, :, 2])), .005)

    def test_partial_load_does_not_block_contact_search_in_the_other_fingers(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(288):
            measured = q.copy()
            if tick > 245:
                measured[11] -= .024
                measured[27 + 11] += .024
            q = controller(CloudFrame(tick, (self.points,), self.table, measured))
            if tick == 245:
                start = q.copy()
        np.testing.assert_allclose(q[[11, 38]], start[[11, 38]], atol=.001)
        self.assertGreater(q[15] - start[15], .02)
        self.assertLess(q[42] - start[42], -.02)

    def test_height_loss_tightens_a_loaded_grip_before_total_release(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(411):
            phase = np.clip((tick - 244.) / 106., 0., 1.)
            lift_m = .153 * phase**2 * (3. - 2. * phase)
            measured = q.copy()
            if tick >= 355:
                measured[11] -= .052
                measured[38] += .052
            if tick >= 370:
                lift_m -= .011
            surface = self.points + [0., 0., lift_m]
            q = controller(CloudFrame(tick, (surface,), self.table, measured))
            if tick == 369:
                stable = self._locations(q.reshape(2, -1))
        caught = self._locations(q.reshape(2, -1))
        closure_m = abs(stable[:, :, 1]) - abs(caught[:, :, 1])
        self.assertGreater(closure_m.min(), .004)
        self.assertLess(closure_m.max(), .008)

    def test_an_unloaded_wall_seats_while_the_wrist_is_still_low(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(264):
            q = controller(CloudFrame(tick, (self.points,), self.table, q))
            if tick == 244:
                grip = self._locations(q.reshape(2, -1))
        seated = self._locations(q.reshape(2, -1))
        self.assertLess((seated[:, :, 2] - grip[:, :, 2]).max(), .008)
        self.assertGreater((abs(grip[:, :, 1]) - abs(seated[:, :, 1])).min(), .002)

    def test_missing_section_in_one_wall_moves_only_its_own_support(self):
        from skills.opc_t6_wuji import _seat_wall, _End

        right = _End(np.array([.43, -.14, .045]), np.array([0., -1., 0.]), 0.)
        left = _End(np.array([.43, .14, .045]), np.array([0., 1., 0.]), 0.)
        wall = list(product(np.linspace(.423, .524, 61), (-.14,), np.linspace(.0, .090, 36)))
        wall += list(product(np.linspace(.336, .524, 72), (.14,), np.linspace(.0, .090, 36)))
        points = np.array(wall)
        moved = _seat_wall(points, right)
        self.assertGreater(moved.face_m[0] - right.face_m[0], .020)
        self.assertLess(moved.face_m[0] - right.face_m[0], .040)
        np.testing.assert_array_equal(moved.face_m[1:], right.face_m[1:])
        np.testing.assert_array_equal(_seat_wall(points, left).face_m, left.face_m)
        np.testing.assert_array_equal(_seat_wall(points[::-1], right).face_m, moved.face_m)

    def test_weak_partial_contact_sets_the_free_fingers_before_liftoff(self):
        controller = CloudAttempt("T6", self.bodies, Candidate(self.bodies))
        q = _initial()
        for tick in range(245):
            measured = q.copy()
            if tick >= 235:
                measured[11] -= .026
            q = controller.step(tick, self.points, self.table, measured)
        baseline = self._replay()[244].reshape(-1)
        self.assertAlmostEqual(q[11], baseline[11], places=6)
        self.assertGreater(q[15] - baseline[15], .010)
        self.assertLess(q[15] - baseline[15], .020)
        np.testing.assert_array_equal(q[27:], baseline[27:])

    def test_two_loaded_pads_trigger_early_seating_only_on_the_opposite_wall(self):
        controller = CloudAttempt("T6", self.bodies, Candidate(self.bodies))
        q = _initial()
        for tick in range(252):
            measured = q.copy()
            if tick >= 238:
                measured[11] -= .029
                measured[15] -= .029
            q = controller.step(tick, self.points, self.table, measured)
        baseline = self._replay()[251]
        actual = self._locations(q.reshape(2, -1))
        expected = self._locations(baseline)
        self.assertGreater(np.min(expected[1, :, 1] - actual[1, :, 1]), .001)
        self.assertLess(np.max(expected[1, :, 1] - actual[1, :, 1]), .005)

    def test_narrow_wall_draws_the_overhanging_digit_toward_support(self):
        from skills.opc_t6_wuji import _End, _Hand

        hand = _Hand(self.bodies[0])
        end = _End(np.array([.43, -.13, .06]), np.array([0., -1., 0.]), 0.)
        xyz, rotation, grip = hand._contact(end, 0., 24., 0.)
        before = hand._pads(hand._frames(grip)) @ rotation.T + xyz
        left = before[:, 0].min() + .010
        wall = np.array(list(product(np.linspace(left, .49, 80), (-.13,), np.linspace(.04, .08, 30))))
        after = hand._fit_pads(grip, xyz, rotation, end, wall)
        pads = hand._pads(hand._frames(after)) @ rotation.T + xyz
        self.assertGreater(pads[:, 0].min(), before[:, 0].min() + .003)
        self.assertLess(np.max(abs(pads[:, 2] - before[:, 2])), .005)

    def test_inclined_rails_align_outer_and_inner_pads_to_both_faces(self):
        x_m = np.linspace(-.043, .043, 36)
        wall = list(product(np.linspace(-.08, .08, 20), (-.112, .112), np.linspace(0., .08, 32)))
        rim = [(x, y, .052 + .44 * x + z) for x, y, z in product(x_m, (-.164, .164), (-.008, .008))]
        surface = np.array(wall + rim) + [.43, 0., 0.]
        for points in (surface, surface[::-1]):
            controller = Candidate(self.bodies)
            row = _initial()
            for tick in range(245):
                row = controller(CloudFrame(tick, (points,), self.table, row))
            pads = self._locations(row.reshape(2, -1))
            np.testing.assert_allclose(pads[:, :, 2], .052 + .44 * (pads[:, :, 0] - .43), atol=.003)
            np.testing.assert_allclose(abs(pads[:, :, 1]), .1685, atol=.001)
            if points is surface:
                original = row
            else:
                np.testing.assert_allclose(row, original, atol=1e-9)

    def test_low_shelf_allows_a_flat_hook_with_floor_clearance(self):
        bodies = []
        for body in self.bodies:
            spheres = tuple((tip, (0., 0., -.006), .013) for tip in body.fingertip_links)
            bodies.append(replace(body, link_collision_spheres=spheres))
        wall = list(product(np.linspace(-.08, .08, 24), (-.11, .11), np.linspace(0., .058, 32)))
        rim = list(product(np.linspace(-.042, .042, 24), (-.166, .166), (.035, .051)))
        surface = np.array(wall + rim) + [.43, 0., 0.]
        controller = Candidate(tuple(bodies))
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
        for body, q in zip(bodies, np.split(row, 2)):
            tree = kinematic_tree_from_embodiment(body)
            order = [body.joint_names.index(name) for name in tree.active_joint_names]
            frames = tree.link_transforms(q[order], body.base_pose_world)
            pads = np.array([frames[t][:3, :3] @ offset + frames[t][:3, 3]
                             for t, offset, _ in body.link_collision_spheres[1:]])
            self.assertGreater(np.min(pads[:, 2]), .0135)
            self.assertLess(np.max(pads[:, 2]) + .013, .035 - .0045)
            self.assertLess(np.max(abs(pads[:, 1])), .16)
            self.assertGreater(np.min(abs(pads[:, 1])), .125)

    def test_low_opposing_feet_are_reachable_below_a_recessed_tall_wall(self):
        wall = list(product(np.linspace(-.10, .10, 32), (-.09, .09), np.linspace(0., .10, 24)))
        feet = list(product(np.linspace(-.08, .08, 30), (-.135, .135), np.linspace(0., .018, 12)))
        points = np.array(wall + feet) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (points,), self.table, row))
        pads = self._locations(row.reshape(2, -1))
        np.testing.assert_allclose(abs(pads[:, :, 1]), .1395, atol=.001)
        self.assertGreater(pads[:, :, 2].min(), .010)
        self.assertLess(pads[:, :, 2].max(), .018)

    def test_retry_seats_on_outer_rail_faces_and_leaves_first_hook_unchanged(self):
        wall = list(product(np.linspace(-.09, .09, 24), (-.11, .11), np.linspace(.0, .10, 44)))
        rim = list(product(np.linspace(-.044, .044, 40), (-.161, .161), np.linspace(.065, .081, 8)))
        points = np.array(wall + rim) + [.43, 0., 0.]
        rows = []
        for retry, surface in ((False, points), (True, points), (True, points[::-1]), (False, points)):
            controller = Candidate(self.bodies)
            if retry:
                controller.begin_retry(1)
            q = _initial()
            trace = []
            for tick in range(245):
                q = controller(CloudFrame(tick, (surface,), self.table, q))
                trace.append(q)
            rows.append(np.stack(trace))
        np.testing.assert_array_equal(rows[0], rows[3])
        np.testing.assert_allclose(rows[1], rows[2], atol=1e-9)
        np.testing.assert_array_equal(rows[1][0], self._safe_reset())
        hook = self._locations(rows[0][-1].reshape(2, -1))
        retry = self._locations(rows[1][-1].reshape(2, -1))
        self.assertLess(abs(hook[:, :, 1]).max(), .16)
        self.assertLess(hook[:, :, 2].max(), .065)
        np.testing.assert_allclose(abs(retry[:, :, 1]), .1663, atol=.001)
        self.assertGreater(retry[:, :, 2].min(), .058)
        self.assertLess(retry[:, :, 2].max(), .084)
        self.assertTrue(np.all(np.ptp(retry[:, :, 0], axis=1) < np.ptp(hook[:, :, 0], axis=1) - .004))

    def test_retry_withdraws_together_from_a_grounded_bilateral_stall_only(self):
        for disturbance in ("bilateral", "single", "lifted", "transient"):
            with self.subTest(disturbance=disturbance):
                controller = Candidate(self.bodies)
                controller.begin_retry(1)
                attempt = CloudAttempt("T6", self.bodies, controller)
                q = _initial()
                trace = []
                for tick in range(481):
                    measured = q.copy()
                    if 233 <= tick < (235 if disturbance == "transient" else 242):
                        measured[[11, 15]] -= .10
                        if disturbance != "single":
                            measured[[38, 42]] += .10
                    rise_m = .016 if disturbance == "lifted" and tick >= 225 else 0.
                    q = attempt.step(tick, self.points + [0., 0., rise_m], self.table, measured)
                    trace.append(q)
                rows = np.stack(trace).reshape(481, 2, -1)
                velocity = abs(np.diff(rows, axis=0)) * 120.
                self.assertLessEqual(velocity[:, :, :7].max(), 3.00001)
                self.assertLessEqual(velocity[:, :, 7:].max(), 2.50001)
                final = self._locations(rows[-1])
                if disturbance == "bilateral":
                    before = self._locations(rows[234])
                    self.assertGreater((abs(final[:, :, 1]) - abs(before[:, :, 1])).min(), .021)
                    self.assertLess(abs(final[:, :, 2] - before[:, :, 2]).max(), .004)
                    np.testing.assert_allclose(rows[234, :, 7:], rows[-1, :, 7:], atol=1e-8)
                    np.testing.assert_array_equal(rows[290], rows[-1])
                else:
                    self.assertGreater(final[:, :, 2].min(), .14)

    def test_unreachable_retry_retreat_holds_both_hands_after_bilateral_stall(self):
        for failed in (0, 1):
            with self.subTest(unreachable=self.bodies[failed].side):
                controller = Candidate(self.bodies)
                controller.begin_retry(1)
                attempt = CloudAttempt("T6", self.bodies, controller)
                row = _initial()
                for tick in range(236):
                    measured = row.copy()
                    if tick >= 233:
                        measured[[11, 15]] -= .10
                        measured[[38, 42]] += .10
                    if tick == 235:
                        held = row.copy()
                        rejected = (np.zeros((1, 7)), np.array([.002]))
                        with patch.object(controller.hands[failed], "_solve", return_value=rejected) as solve:
                            row = attempt.step(tick, self.points, self.table, measured)
                        solve.assert_called_once()
                        np.testing.assert_array_equal(row, held)
                    else:
                        row = attempt.step(tick, self.points, self.table, measured)
                for tick in range(236, 481):
                    row = attempt.step(tick, self.points, self.table, row)
                    np.testing.assert_array_equal(row, held)

    def test_flared_base_does_not_intercept_the_lower_pad_during_closure(self):
        from skills.opc_t6_wuji import _End, _first_supports

        ends = tuple(_End(np.array([.43, sign * .1, .025]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        walls = list(product(np.linspace(-.065, .065, 44), (-.10, .10), np.linspace(.020, .044, 24)))
        foot = list(product(np.linspace(-.065, .065, 44), (-.126,), np.linspace(.0, .020, 18)))
        surface = np.array(walls + foot) + [.43, 0., 0.]
        raised, other = _first_supports(surface, ends, 0.)
        self.assertGreaterEqual(raised.face_m[2] - .013, .022)
        np.testing.assert_array_equal(other.face_m, ends[1].face_m)
        np.testing.assert_array_equal(raised.face_m, _first_supports(surface[::-1], ends, 0.)[0].face_m)

    def test_narrow_wall_centers_both_pad_rows_under_the_top_edge(self):
        wall = list(product(np.linspace(-.029, .029, 32), (-.13, .13), np.linspace(.0, .029, 22)))
        surface = np.array(wall) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(245):
            row = controller(CloudFrame(tick, (surface,), self.table, row))
        pads = self._locations(row.reshape(2, -1))
        self.assertLess(np.ptp(pads[:, :, 0], axis=1).max(), .044)
        self.assertLess(pads[:, :, 2].max(), .021)
        self.assertGreater(pads[:, :, 2].min(), .013)
        np.testing.assert_allclose(pads[:, :, 0].mean(axis=1), .43, atol=.001)

    def test_grounded_bilateral_compression_relaxes_only_with_outward_wrist_deflection(self):
        from dg_primitives import forward_kinematics

        spans = []
        for offset_m, lift_m in ((0., 0.), (.003, .014), (.003, 0.)):
            controller = Candidate(self.bodies)
            row = _initial()
            for tick in range(250):
                measured = row.copy()
                if tick >= 234:
                    measured[[11, 15]] -= .066
                    measured[[38, 42]] += .066
                    if offset_m:
                        for hand, end, arm in zip(controller.hands, controller.ends, np.split(measured, 2)):
                            xyz_m, rot = forward_kinematics(hand.chain, arm[hand.arm], hand.body.base_pose_world)
                            xyz_m += end.outward * offset_m
                            joints, error = hand._solve(arm[hand.arm][None], xyz_m[None], rot)
                            self.assertLess(error[0], .0001)
                            arm[hand.arm] = joints[0]
                points = self.points + [0., 0., lift_m if tick >= 230 else 0.]
                row = controller(CloudFrame(tick, (points,), self.table, measured))
            pads = self._locations(row.reshape(2, -1))
            spans.append(abs(pads[:, :, 1]).mean(axis=1))
        self.assertTrue(np.all(spans[2] > spans[0] + .002))
        self.assertTrue(np.all(spans[2] > spans[1] + .002))
        self.assertTrue(np.all(spans[2] < spans[0] + .005))

    def test_empty_lift_clears_both_wall_edges_only_after_measured_pads_pass_the_rim(self):
        wall = list(product(np.linspace(-.065, .065, 30), (-.13, .13), np.linspace(0., .055, 30)))
        points = np.array(wall) + [.43, 0., 0.]
        results = []
        for surface in (points, points[::-1]):
            controller = Candidate(self.bodies)
            q = _initial()
            rows = []
            for tick in range(481):
                q = controller(CloudFrame(tick, (surface,), self.table, q))
                rows.append(q)
            results.append(np.stack(rows))
            grip = self._locations(rows[244].reshape(2, -1))
            final = self._locations(rows[-1].reshape(2, -1))
            self.assertLess(abs(grip[:, :, 1]).max(), .14)
            self.assertGreater(abs(final[:, :, 1]).min(), .15)
            self.assertGreater(final[:, :, 2].min(), .17)
            self.assertLess(np.ptp(results[-1][370:], axis=0).max(), .0001)
            self.assertLessEqual(np.max(abs(np.diff(results[-1], axis=0))) * 120., 3.00001)
        np.testing.assert_allclose(results[0], results[1], atol=1e-9)

    def test_missed_wall_holds_both_wrist_targets_if_one_arm_cannot_clear(self):
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(330):
            q = controller(CloudFrame(tick, (self.points,), self.table, q))
        self.assertIsNotNone(controller.clear_tick)
        failed = (np.zeros((1, 7)), np.array([.002]))
        for side in (0, 1):
            with patch.object(controller.hands[side], "_solve", return_value=failed) as solve:
                row = controller(CloudFrame(330 + side, (self.points,), self.table, q))
            solve.assert_called_once()
            np.testing.assert_array_equal(row, q)

    def test_partial_load_on_rounded_ends_seats_before_lift_without_a_harder_squeeze(self):
        wall = list(product(np.linspace(-.029, .029, 36), (-.13, .13), np.linspace(0., .035, 28)))
        points = np.array(wall) + [.43, 0., 0.]
        controller = Candidate(self.bodies)
        q = _initial()
        for tick in range(253):
            measured = q.copy()
            if tick >= 245:
                measured[11] -= .027
                measured[38] += .027
            q = controller(CloudFrame(tick, (points,), self.table, measured))
            if tick == 244:
                grip = self._locations(q.reshape(2, -1))
        seated = self._locations(q.reshape(2, -1))
        self.assertLess(abs(seated[:, :, 2] - grip[:, :, 2]).max(), .001)
        self.assertLess(abs(seated[:, :, 1] - grip[:, :, 1]).max(), .001)

    def test_unreachable_carrier_keeps_both_arms_at_reset(self):
        controller = Candidate(self.bodies)
        frame = CloudFrame(0, (self.points + [2., 0., 0.],), self.table, _initial())
        np.testing.assert_array_equal(controller(frame), self._safe_reset())
        np.testing.assert_array_equal(controller(CloudFrame(480, frame.targets_m, self.table, _initial())), self._safe_reset())

    def test_wrist_sphere_below_table_rejects_the_entire_paired_path(self) -> None:
        right, left = self.bodies
        wrist = right.kinematic_joints[right.arm_dof - 1].child
        blocked = replace(right, link_collision_spheres=right.link_collision_spheres + (
            (wrist, (0., 0., 0.), .35),))
        controller = Candidate((blocked, left))
        controller(CloudFrame(0, (self.points,), self.table, _initial()))
        self.assertFalse(controller.paths)
        command = controller(CloudFrame(244, (self.points,), self.table, _initial()))
        np.testing.assert_array_equal(command, self._safe_reset())

    def test_protruding_foot_limits_stalled_fingers_and_only_offsets_the_obstructed_wrist(self) -> None:
        from skills.opc_t6_wuji import _End

        wall = list(product(np.linspace(-.06, .06, 24), (-.13, .13), np.linspace(0., .065, 32)))
        foot = list(product(np.linspace(-.04, .04, 12), (-.140,), (.003, .006)))
        points = np.array(wall + foot) + [.43, 0., 0.]
        pair = tuple(_End(np.array([.43, sign * .13, .025]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        controller = Candidate(self.bodies)
        controller.begin_retry(1)
        with patch.object(controller, "_alternatives", return_value=[pair]):
            q = controller(CloudFrame(0, (points,), self.table, _initial()))
        for tick in range(1, 245):
            measured = q.copy()
            if tick == 235:
                blocked = q[14] - .085
            if tick >= 235:
                measured[14] = blocked
            row = controller(CloudFrame(tick, (points,), self.table, measured))
            self.assertTrue(np.all(abs(row - q) <= controller.step_rad + 1e-10))
            q = row
        self.assertLessEqual(abs(q[14] - blocked), .050001)
        self.assertLess(controller.trim_m[0, 0], -.0015)
        self.assertGreater(controller.trim_m[1, 0], -.0005)

    def test_opposed_flared_feet_leave_the_pads_on_the_walls_above_them(self) -> None:
        from skills.opc_t6_wuji import _End, _first_supports, _wall_clearance

        ends = tuple(_End(np.array([.43, sign * .10, .025]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        across_m = np.linspace(-.055, .055, 32)
        walls = list(product(across_m, (-.10, .10), np.linspace(.020, .044, 20)))
        feet = list(product(across_m, (-.135, .135), np.linspace(0., .020, 12)))
        points = np.array(walls + feet) + [.43, 0., 0.]
        for end in _first_supports(points, ends, 0.):
            self.assertAlmostEqual(abs(end.face_m[1]), .10)
            self.assertGreaterEqual(end.face_m[2], .035)
            self.assertEqual(_wall_clearance(points, end), (0., True))

    def test_rounded_surface_seats_both_outer_pads_without_moving_loaded_middle_pads(self) -> None:
        from skills.opc_t6_wuji import _End, _Hand

        hand = _Hand(self.bodies[0])
        end = _End(np.array([.43, -.13, .016]), np.array([0., -1., 0.]), 0., rounded=True)
        xyz_m, rotation, grip = hand._contact(end, 0., 24., 0.)
        angles = np.linspace(-np.pi / 2., np.pi / 2., 100)
        points = np.array([[.43 + .023 * np.sin(a), -.13 + .023 * (1. - np.cos(a)), z]
                           for a, z in product(angles, np.linspace(0., .028, 20))])
        before = hand._pads(hand._frames(grip)) @ rotation.T + xyz_m
        fitted = hand._fit_pads(grip, xyz_m, rotation, end, points)
        after = hand._pads(hand._frames(fitted)) @ rotation.T + xyz_m
        gaps_m = np.linalg.norm(points - after[:, None], axis=2).min(axis=1)
        self.assertTrue(np.all(gaps_m < hand.pad_radii_m))
        np.testing.assert_array_equal(after[1:3], before[1:3])
        self.assertLess(after[:, 2].max(), .023)

    def test_upper_overhang_limits_finger_error_without_forcing_a_wrist_retreat(self) -> None:
        from skills.opc_t6_wuji import _End

        wall = list(product(np.linspace(-.06, .06, 24), (-.13, .13), np.linspace(0., .065, 32)))
        lip = list(product(np.linspace(-.04, .04, 12), (-.14,), (.058, .062)))
        points = np.array(wall + lip) + [.43, 0., 0.]
        pair = tuple(_End(np.array([.43, sign * .13, .03]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        controller = Candidate(self.bodies)
        with patch.object(controller, "_alternatives", return_value=[pair]):
            q = controller(CloudFrame(0, (points,), self.table, _initial()))
        for tick in range(1, 245):
            q = controller(CloudFrame(tick, (points,), self.table, q))
        self.assertGreater(controller.trim_m[0, 0], -.0005)
        measured = q.copy()
        measured[14] -= .063
        for tick in range(245, 249):
            q = controller(CloudFrame(tick, (points,), self.table, measured))
        self.assertLessEqual(abs(q[14] - measured[14]), .034001)

    def test_uneven_low_rims_lower_both_pad_rows_without_crossing_the_table(self) -> None:
        from skills.opc_t6_wuji import _End, _first_supports

        ends = tuple(_End(np.array([.43, sign * .13, .024]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        points = np.array([(x, y, z) for y, top_m in ((-.13, .030), (.13, .017))
                           for x, z in product(np.linspace(.37, .49, 32), np.linspace(0., top_m, 16))])
        pair = _first_supports(points, ends, 0.)
        controller = Candidate(self.bodies)
        for hand, end, top_m in zip(controller.hands, pair, (.030, .017)):
            xyz_m, rotation, grip = hand._contact(end, 0., 24., 0.)
            pads_m = hand._pads(hand._frames(grip)) @ rotation.T + xyz_m
            self.assertLess(np.ptp(pads_m[:, 0]), .044)
            self.assertLess(pads_m[:, 2].max(), top_m - .002)
            self.assertGreater(np.min(pads_m[:, 2] - hand.pad_radii_m), 0.)

    def test_grounded_stall_reduces_pressure_and_partial_carry_extends_lift(self) -> None:
        controller = Candidate(self.bodies)
        row = _initial()
        for tick in range(381):
            phase = np.clip((tick - 244.) / 106., 0., 1.)
            rise_m = .084 * phase**2 * (3. - 2. * phase)
            measured = row.copy()
            if tick == 235:
                stalled = row.copy()
            if 235 <= tick <= 243:
                measured[14] = stalled[14] - .09
                measured[41] = stalled[41] + .09
            previous = row
            surface = self.points + [-.025, 0., rise_m]
            row = controller(CloudFrame(tick, (surface,), self.table, measured))
            self.assertTrue(np.all(abs(row - previous) <= controller.step_rad + 1e-10))
            if tick == 243:
                self.assertTrue(np.all(controller.trim_m[:, 0] < -.001))
                self.assertLess(abs(row[14] - measured[14]), .09)
                self.assertLess(abs(row[41] - measured[41]), .09)
            if tick == 244:
                seated = self._locations(row.reshape(2, -1))
        lifted = self._locations(row.reshape(2, -1))
        self.assertGreater(np.min(lifted[:, :, 2] - seated[:, :, 2]), .18)

    def test_guarded_wall_keeps_finger_lag_bounded_after_liftoff(self) -> None:
        from skills.opc_t6_wuji import _End

        controller = Candidate(self.bodies)
        walls = list(product(np.linspace(-.06, .06, 24), (-.13, .13), np.linspace(0., .065, 32)))
        lip = list(product(np.linspace(-.04, .04, 12), (-.14,), (.058, .062)))
        points = np.array(walls + lip) + [.43, 0., 0.]
        pair = tuple(_End(np.array([.43, sign * .13, .03]), np.array([0., sign, 0.]), 0.)
                     for sign in (-1., 1.))
        with patch.object(controller, "_alternatives", return_value=[pair]):
            q = controller(CloudFrame(0, (points,), self.table, _initial()))
        for tick in range(1, 281):
            surface = points + [0., 0., max(0, tick - 244) * .001]
            measured = q.copy()
            if tick == 270:
                stalled = q[14] - .061
            if tick >= 270:
                measured[14] = stalled
            command = controller(CloudFrame(tick, (surface,), self.table, measured))
            self.assertTrue(np.all(abs(command - q) <= controller.step_rad + 1e-10))
            q = command
        self.assertGreater(controller.peak_m, .030)
        self.assertLessEqual(abs(q[14] - stalled), .043001)

    def test_compact_rim_seats_free_fingers_while_one_finger_bears_the_load(self) -> None:
        controller = Candidate(self.bodies)
        hand = controller.hands[0]
        prior = _initial()[:controller.split]
        measured = prior.copy()
        loaded = hand.paths[0]
        measured[7 + loaded[0]] -= .053
        controller.seating_rad = np.zeros_like(controller.step_rad)
        for tick in range(252, 275):
            goal = prior.copy()
            controller._close_wall(hand, goal, measured, prior, 0, tick, .008, .005, True)
        np.testing.assert_array_equal(goal[7:][list(loaded)], prior[7:][list(loaded)])
        for path in hand.paths[1:]:
            self.assertAlmostEqual(np.max(abs(goal[7:][list(path)])), .075)

    def test_guarded_wall_recruits_unloaded_pads_only_after_the_carrier_slips(self) -> None:
        controller = Candidate(self.bodies)
        controller(CloudFrame(0, (self.points,), self.table, _initial()))
        controller.guard_fingers = True
        hand = controller.hands[0]
        loaded = np.array(hand.paths[0]) + hand.body.arm_dof
        controller.previous = np.concatenate([path[-1] for path in controller.paths])
        for tick in range(360, 390):
            measured = controller.previous.copy()
            measured[loaded[0]] -= .040
            surface = self.points + [0., 0., .142 if tick < 375 else .136]
            goals = [path[-1].copy() for path in controller.paths]
            controller._feedback(CloudFrame(tick, (surface,), self.table, measured), goals)
            if tick < 375:
                np.testing.assert_array_equal(controller.seating_rad, 0.)
        np.testing.assert_array_equal(controller.seating_rad[loaded], 0.)
        self.assertGreater(np.max(abs(controller.seating_rad[:controller.split])), .04)
        np.testing.assert_array_equal(controller.seating_rad[controller.split:], 0.)

    def test_slipping_compact_wall_recruits_unloaded_pads_until_resistance_rises(self) -> None:
        controller = Candidate(self.bodies)
        hand = controller.hands[0]
        prior = _initial()[:controller.split]
        measured = prior.copy()
        loaded = list(hand.paths[1])
        measured[7 + loaded[0]] -= .074
        controller.seating_rad = np.zeros_like(controller.step_rad)
        for tick in range(300, 345):
            goal = prior.copy()
            controller._close_wall(hand, goal, measured, prior, 0, tick, .065, .011, True)
        np.testing.assert_array_equal(goal[7:][loaded], prior[7:][loaded])
        self.assertAlmostEqual(np.max(abs(goal - prior)), .11)
        measured[7 + loaded[0]] -= .030
        released = prior.copy()
        controller._close_wall(hand, released, measured, prior, 0, 345, .065, .011, True)
        self.assertLess(np.max(abs(released - prior)), np.max(abs(goal - prior)))

    def test_retry_waits_for_contact_while_the_carrier_is_stationary(self) -> None:
        controller = Candidate(self.bodies)
        controller.begin_retry(1)
        controller(CloudFrame(0, (self.points,), self.table, _initial()))
        measured = controller.previous.copy()
        for tick in range(245, 277):
            controller._grip_delay(CloudFrame(tick, (self.points,), self.table, measured))
        self.assertGreater(controller.delay, 7)
        self.assertLessEqual(controller.delay, 18)
        controller.delay = 0
        controller._grip_delay(CloudFrame(268, (self.points + [0., 0., .015],), self.table, measured))
        self.assertEqual(controller.delay, 0)

    def test_table_above_lower_environment_plane_preserves_hook(self) -> None:
        points, table = _scene(True)
        points = np.vstack([points, [.43, 0., -.034]])
        candidate = Candidate(self.bodies)
        environment = np.vstack((table, table - [0., 0., .034]))
        candidate(CloudFrame(0, (points,), environment, _initial()))
        self.assertTrue(all(end.ledge_m > .02 for end in candidate.ends))

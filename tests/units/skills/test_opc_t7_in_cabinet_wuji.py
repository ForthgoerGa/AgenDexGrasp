import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import (
    default_xarm7_xhand_chain, forward_kinematics, kinematic_tree_from_embodiment, trajectory_link_frames,
)
from skills import CloudAttempt, CloudFrame, make_cloud_candidate
from skills.opc_t7_in_cabinet_wuji import (
    Candidate, _Digits, _Shelf, _WujiPinch, _opposition_cost, _overhead_pinch, _pinch_section, _schedule, _wrap_goals,
)


def _arm_hand() -> EmbodimentPublicSpec:
    chain = default_xarm7_xhand_chain()
    zero = (0., 0., 0.)
    base = Pose7D(zero, (1., 0., 0., 0.))
    joints = []
    parent = "root"
    for name, offset, axis in zip(chain.arm_joint_names, chain.origins, chain.axes, strict=True):
        joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", offset, zero,
                                         axis, (-3.14, 3.14), 3.))
        parent = joints[-1].child
    joints.append(KinematicJointSpec("tool", parent, "palm", "fixed", chain.palm_offset, zero))
    tips = []
    for i, digit in enumerate(("thumb", "index", "middle", "ring", "little")):
        parent = "palm"
        root = (.065, -.015, .047) if i == 0 else (0., .02 * (i - 2.5), .072)
        for k, offset in enumerate((root, zero, (0., 0., .039), (0., 0., .026))):
            axis = (1., 0., 0.) if k == 1 else (0., 1., 0.)
            limits = (-.3, .3) if k == 1 else ((-1., .3) if i == 0 else (-.2, 1.5))
            name = f"{digit}_{k}"
            joints.append(KinematicJointSpec(name, parent, name + "_link", "revolute", offset,
                                             zero, axis, limits, 4.))
            parent = joints[-1].child
        tips.append(parent)
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec("wuji", "right", base, tuple(j.name for j in active),
                                 tuple(j.limits_rad for j in active), "palm", tuple(tips), 7, 20, tuple(joints))


def _frame() -> CloudFrame:
    rng = np.random.default_rng(8)
    panels = []
    for dim, value in ((0, .68), (1, -.20), (1, .20), (2, 0.), (2, .26)):
        points = rng.uniform([.37, -.20, 0.], [.68, .20, .26], (512, 3))
        points[:, dim] = value
        panels.append(points)
    target = rng.uniform([.49, -.022, .001], [.54, .022, .066], (1024, 3))
    q = np.r_[0., -.52, 0., 1.15, 0., 1.25, 0., np.zeros(20)]
    return CloudFrame(0, (target,), np.vstack(panels), q)


class TestWujiCabinet(unittest.TestCase):
    def test_missing_roof_keeps_current_reference(self):
        frame = _frame()
        env = frame.environment_m[frame.environment_m[:, 2] < .255]
        run = CloudAttempt("T7_in_cabinet", (_arm_hand(),), Candidate((_arm_hand(),)))
        np.testing.assert_array_equal(run.step(0, frame.targets_m, env, frame.q_rad), frame.q_rad)

    def test_opening_and_wall_bounds_follow_the_cloud_under_rotation_and_resampling(self):
        frame = _frame()
        rng = np.random.default_rng(4)
        for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            rotation = np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])
            env = frame.environment_m @ rotation.T
            env += rng.normal(0., .0003, env.shape)
            observed = CloudFrame(0, (frame.targets_m[0][::-1] @ rotation.T,), rng.permutation(env), frame.q_rad)
            shelf = _Shelf.detect(observed)
            self.assertIsNotNone(shelf)
            np.testing.assert_allclose(shelf.low_m, [.37, -.20, 0.], atol=.005)
            np.testing.assert_allclose(shelf.high_m, [.68, .20, .26], atol=.001)
            np.testing.assert_array_equal(shelf.axes, rotation)

    def test_rate_limited_closed_grasp_withdraws_before_final_hold(self):
        body = _arm_hand()
        frame = _frame()
        control = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), control)
        trajectory = [frame.q_rad]
        for tick in range(481):
            trajectory.append(attempt.step(tick, frame.targets_m, frame.environment_m, trajectory[-1]))
        path = np.array(trajectory[1:])
        speeds = 120. * np.max(np.abs(np.diff(trajectory, axis=0)), axis=0)
        self.assertLessEqual(max(speeds[:7]), 3.00001)
        self.assertLessEqual(max(speeds[7:]), 4.00001)
        self.assertLess(control.close_tick, 300)
        self.assertGreater(control.seated_tick, control.close_tick)
        self.assertGreater(np.linalg.norm(path[control.seated_tick, 7:] - path[control.close_tick, 7:]), .1)
        settled = path[control.seated_tick:control.seated_tick + 19, :7]
        self.assertLess(np.ptp(settled, axis=0).max(), 1e-7)
        palm, _ = forward_kinematics(control.chain, path[:, :7], body.base_pose_world)
        advance = palm[control.close_tick] - palm[-1]
        self.assertGreater(advance[0], .18)
        self.assertLess(advance[2], -.07)
        self.assertGreaterEqual(palm[control.close_tick:, 2].min(), palm[control.close_tick, 2] - .001)
        self.assertGreater(np.linalg.norm(path[control.close_tick, 7:] - path[-1, 7:]), .1)
        self.assertLess(np.max(np.ptp(path[360:, :7], axis=0)), 1e-7)

        stalled = Candidate((body,))
        stalled.plan = control.plan
        stalled.previous = frame.q_rad
        stalled.close_tick = control.close_tick
        stalled.chain = control.chain
        blocked = CloudAttempt("T7_in_cabinet", (body,), stalled)
        frozen = path[control.close_tick, 7:]
        for tick, command in enumerate(path):
            measured = command.copy()
            if tick >= control.close_tick:
                measured[7:] = frozen
            proposal = blocked.step(tick, frame.targets_m, frame.environment_m, measured)
            self.assertLessEqual(np.max(np.abs(proposal[7:] - measured[7:])), .236)
        self.assertGreater(np.max(np.abs(proposal[7:] - measured[7:])), .10)

    def test_wide_low_target_clears_roof_and_side_panels_and_stops_under_arm_blockage(self):
        body = _arm_hand()
        frame = _frame()
        rng = np.random.default_rng(32)
        target = rng.uniform([.617, -.0625, .0165], [.661, .0485, .0635], (4096, 3))
        env = frame.environment_m + [.09, 0., .016]
        frame = CloudFrame(0, (target,), env, frame.q_rad)
        control = Candidate((body,))
        control(frame)
        self.assertLess(control.close_tick, 300)
        plan = control.plan
        np.testing.assert_array_equal(plan[:25, 7:], np.tile(frame.q_rad[7:], (25, 1)))
        shelf = _Shelf.detect(frame)
        frames = trajectory_link_frames(body, kinematic_tree_from_embodiment(body), plan)
        pads = np.stack([frames[t][:, :3, 3] + .016 * frames[t][:, :3, 2] for t in body.fingertip_links], axis=1)
        entry = pads[:control.close_tick + 1]
        self.assertGreater(shelf.gap_m(entry, np.full(5, .009)), 0.)
        self.assertGreater(np.max(entry[..., 0]), shelf.target_m[0, 0])
        self.assertLess(np.min(pads[control.close_tick:control.close_tick + 36, :, 2]), shelf.target_m[1, 2])
        stalled = [control(CloudFrame(t, (target,), env, frame.q_rad)) for t in range(1, 70)]
        self.assertLessEqual(np.abs(np.asarray(stalled)[:, :7] - frame.q_rad[:7]).max(), .055001)
        self.assertLessEqual(np.abs(stalled[-1][:7] - frame.q_rad[:7]).max(), .032001)
        self.assertGreater(np.abs(stalled[-1][:7] - frame.q_rad[:7]).max(), .020)
        self.assertGreater(np.linalg.norm(stalled[-1][7:] - frame.q_rad[7:]), .05)

    def test_calibrated_preshape_preserves_lateral_reserve_across_all_long_fingers(self):
        body = _arm_hand()
        pads = tuple((tip, (0., 0., .016), .009) for tip in body.fingertip_links)
        body = replace(body, link_collision_spheres=pads)
        digits = _Digits(body, _frame().q_rad)
        bounds = np.asarray(body.joint_limits_rad[body.arm_dof:])
        lateral = digits.path[1:, 1]
        gap = np.minimum(digits.angles - bounds[:, 0], bounds[:, 1] - digits.angles)
        self.assertGreater(np.min(gap[:, lateral]), .15)
        self.assertGreater(np.min(gap[:, digits.path[1:, 0]]), .10)
        self.assertGreater(np.ptp(digits.angles[:, digits.path[1, 2]]), .8)

    def test_raised_preshape_keeps_low_opposing_contacts_under_cloud_reversal(self):
        body = _arm_hand()
        pads = tuple((tip, (0., 0., .016), .009) for tip in body.fingertip_links)
        body = replace(body, link_collision_spheres=pads)
        frame = _frame()
        shelf = _Shelf.detect(frame)
        digits = _Digits(body, frame.q_rad)
        raised = digits.grasps(shelf, raised=True)
        self.assertTrue(all(g.palm_m[2] >= shelf.low_m[2] + .055 for g in raised))
        q = np.stack([np.r_[frame.q_rad[:7], hand] for g in raised for hand in (g.open_rad, g.close_rad)])
        frames = trajectory_link_frames(body, kinematic_tree_from_embodiment(body), q)
        palm = frames[body.palm_link]
        tips = np.stack([frames[name][:, :3, 3] + .016 * frames[name][:, :3, 2]
                         for name in body.fingertip_links], axis=1)
        local = (tips - palm[:, None, :3, 3]) @ palm[:, :3, :3]
        rotation = np.stack([g.rotation.T for g in raised])
        position = np.stack([g.palm_m for g in raised])[:, None]
        opened = local[::2] @ rotation + position
        closed = local[1::2] @ rotation + position
        closed[:, :, 0] += np.array([g.reach_m for g in raised])[:, None]
        low, high = shelf.target_m
        gap = np.linalg.norm(closed - np.clip(closed, low, high), axis=2) - .009
        across = np.sign(opened[:, 0, 1] - opened[:, 1, 1])
        width = (opened[:, 0, 1] - opened[:, 1, 1]) * across
        pinch = (closed[:, 0, 1] - closed[:, 1, 1]) * across
        self.assertTrue(np.any((width > pinch + .010) & (pinch > .025)
                               & (gap[:, :2].max(axis=1) < .004)))
        reversed_frame = replace(frame, targets_m=(frame.targets_m[0][::-1],),
                                 environment_m=frame.environment_m[::-1])
        repeated = digits.grasps(_Shelf.detect(reversed_frame), raised=True)
        np.testing.assert_allclose([g.open_rad for g in repeated], [g.open_rad for g in raised])
        np.testing.assert_allclose([g.close_rad for g in repeated], [g.close_rad for g in raised])

    def test_pad_correction_tracks_surface_distance_independent_of_point_order(self):
        body = _arm_hand()
        frame = _frame()
        control = Candidate((body,))
        control.tree = kinematic_tree_from_embodiment(body)
        control.paths = np.arange(20).reshape(5, 4)
        control.tip_links = body.fingertip_links
        control.thumb = 0
        control.tip_offset = np.zeros((5, 3))
        control.tip_radius = np.full(5, .009)
        poses = control.tree.link_transforms(frame.q_rad, body.base_pose_world)
        first = poses[body.fingertip_links[0]]
        target = first[:3, 3] + .016 * first[:3, 0]
        target = target + np.random.default_rng(77).uniform(-.0005, .0005, (64, 3))
        control._seat(replace(frame, targets_m=(target,)))
        correction = control.catch_rad.copy()
        control.catch_rad.fill(0.)
        control._seat(replace(frame, targets_m=(target[::-1],)))
        np.testing.assert_allclose(control.catch_rad, correction, atol=1e-13)
        measured = frame.q_rad.copy()
        measured[body.arm_dof:] += correction
        after = control.tree.link_transforms(measured, body.base_pose_world)[body.fingertip_links[0]]
        self.assertLess(np.linalg.norm(after[:3, 3] - target.mean(axis=0)),
                        np.linalg.norm(first[:3, 3] - target.mean(axis=0)))

    def test_delayed_arm_tracking_keeps_side_entry_synchronized_and_recovers_stalled_guard(self):
        body = _arm_hand()
        control = Candidate((body,))
        frame = _frame()
        control.previous = frame.q_rad.copy()
        control.side_entry = True
        direction = np.r_[.021, -.013, .016, .008, -.007, .005, -.009]
        control.plan = np.tile(frame.q_rad, (481, 1))
        control.plan[:, :7] += np.minimum(np.arange(481), 100)[:, None] * direction
        measured = frame.q_rad.copy()
        for tick in range(60):
            command = control(replace(frame, tick=tick, q_rad=measured))
            measured += .22 * (command - measured)
        progress = (measured[:7] - frame.q_rad[:7]) / direction
        self.assertLess(np.ptp(progress), 2.)
        self.assertGreater(progress.min(), 50.)
        for tick in range(60, 90):
            command = control(replace(frame, tick=tick, q_rad=measured))
        self.assertLessEqual(np.abs(command[:7] - measured[:7]).max(), .032001)
        self.assertGreater(np.abs(command[:7] - measured[:7]).min(), .020)

    def test_side_entry_reduces_tracking_load_for_a_blocked_finger(self):
        body = _arm_hand()
        frame = _frame()
        control = Candidate((body,))
        control.chain = default_xarm7_xhand_chain()
        control.plan = np.tile(frame.q_rad, (481, 1))
        control.previous = frame.q_rad.copy()
        control.close_tick = 0
        control.side_entry = True
        control.plan[1:, 15] = .7
        for tick in range(16):
            proposal = control(replace(frame, tick=tick))
            self.assertLessEqual(abs(proposal[15] - frame.q_rad[15]), .236)
        self.assertGreater(proposal[15] - frame.q_rad[15], .20)

    def test_thin_target_feedback_moves_fingertips_toward_support_but_protects_floor(self):
        body = _arm_hand()
        frame = _frame()
        control = Candidate((body,))
        control.tree = kinematic_tree_from_embodiment(body)
        control.paths = np.arange(20).reshape(5, 4)
        control.tip_links = body.fingertip_links
        control.thumb = 0
        control.tip_offset = np.zeros((5, 3))
        control.tip_radius = np.full(5, .009)
        control.thin = True
        control.side_entry = True
        first = control.tree.link_transforms(frame.q_rad, body.base_pose_world)[body.fingertip_links[0]]
        target = first[:3, 3] + .004 * first[:3, 0]
        sample = replace(frame, targets_m=(np.tile(target, (64, 1)),))
        changes = []
        for distance in (.006, .026):
            control.floor_m = first[2, 3] - distance
            control.catch_rad.fill(0.)
            control._seat(sample)
            measured = frame.q_rad.copy()
            measured[body.arm_dof:] += control.catch_rad
            after = control.tree.link_transforms(measured, body.base_pose_world)[body.fingertip_links[0]]
            changes.append(after[2, 3] - first[2, 3])
        self.assertGreater(changes[0], 0.)
        self.assertLess(changes[1], 0.)

    def test_dense_rim_is_open_but_a_solid_front_prevents_entry(self):
        frame = _frame()
        rng = np.random.default_rng(132)
        front = rng.uniform([.37, -.2, 0.], [.37, .2, .26], (3000, 3))
        rim = front[(front[:, 2] < .015) | (front[:, 2] > .245) | (np.abs(front[:, 1]) > .185)]
        open_frame = replace(frame, environment_m=np.vstack((frame.environment_m, rim)))
        shelf = _Shelf.detect(open_frame)
        self.assertIsNotNone(shelf)
        self.assertAlmostEqual(shelf.low_m[0], .37, delta=.004)
        blocked = replace(frame, environment_m=np.vstack((frame.environment_m, front)))
        self.assertIsNone(_Shelf.detect(blocked))

    def test_deflected_lateral_joint_brakes_entry_and_releases_after_recentering(self):
        body = _arm_hand()
        frame = _frame()
        control = Candidate((body,))
        control.support_guard = True
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.previous = frame.q_rad.copy()
        control.plan = np.tile(frame.q_rad, (481, 1))
        control.plan[:, 0] += .1
        hit = frame.q_rad.copy()
        hit[12] = -.22
        guarded = control(replace(frame, q_rad=hit))
        self.assertLess(guarded[0] - frame.q_rad[0], .016)
        recentered = control(replace(frame, tick=1))
        self.assertGreater(recentered[0] - guarded[0], .018)

    def test_surface_cost_rejects_two_close_pads_on_the_same_side_of_a_target(self):
        y, z = np.meshgrid(np.linspace(-.03, .03, 21), np.linspace(.01, .07, 21))
        points = np.vstack([np.column_stack((np.full(y.size, x), y.ravel(), z.ravel()))
                            for x in (-.025, .025)])
        opposed = np.array([[-.032, -.006, .04], [.032, .006, .04]])
        same_side = np.array([[-.032, -.015, .04], [-.032, .015, .04]])
        radii = np.full(2, .012)
        cost = _opposition_cost(opposed, radii, points, 0)
        self.assertLess(cost, _opposition_cost(same_side, radii, points, 0))
        self.assertLess(cost, _opposition_cost(opposed + [.016, 0., 0.], radii, points, 0))
        self.assertAlmostEqual(cost, _opposition_cost(opposed, radii, points[::-1], 0))

    def test_persistent_ring_or_little_finger_deflection_halts_progress(self):
        frame = _frame()
        for joint in (20, 24):
            control = Candidate((_arm_hand(),))
            control.support_guard = True
            control.paths = np.arange(20).reshape(5, 4)
            control.thumb = 0
            control.previous = frame.q_rad.copy()
            control.plan = np.tile(frame.q_rad, (481, 1))
            control.plan[:, 0] += .2
            measured = frame.q_rad.copy()
            measured[joint] = .18
            for tick in range(9):
                result = control(replace(frame, tick=tick, q_rad=measured))
                self.assertAlmostEqual(result[0], measured[0])
            for tick in range(9, 15):
                result = control(replace(frame, tick=tick, q_rad=measured))
                self.assertLessEqual(abs(result[0] - measured[0]), .032001)
            self.assertAlmostEqual(result[joint], measured[joint])
            self.assertGreater(result[0] - measured[0], .020)

    def test_oblique_front_section_finds_diagonal_strip_without_point_order(self):
        frame = _frame()
        shelf = _Shelf.detect(frame)
        angle = -.64
        cosine, sine = np.cos(angle), np.sin(angle)
        basis = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
        x, y, z = np.meshgrid(np.linspace(-.05, .05, 61), [-.008, .008], [.001, .017])
        strip = np.column_stack((x.ravel(), y.ravel(), z.ravel())) @ basis.T + [.55, .04, 0.]
        bounds = np.stack((strip.min(axis=0), strip.max(axis=0)))
        shelf = replace(shelf, target_m=bounds)
        fitted, section = _pinch_section(shelf, strip)
        self.assertLess(np.ptp(section[:, 1]), .020)
        self.assertLess(abs(fitted[:, 1] @ basis[:, 0]), .05)
        rotated, reversed_section = _pinch_section(shelf, strip[::-1])
        np.testing.assert_allclose(rotated, fitted)
        np.testing.assert_allclose(reversed_section, section)

    def test_stationary_wrist_closure_reaches_both_faces_within_joint_rates(self):
        body = _arm_hand()
        pads = tuple((tip, (0., 0., .016), .009) for tip in body.fingertip_links)
        body = replace(body, link_collision_spheres=pads)
        control = Candidate((body,))
        control.tree = kinematic_tree_from_embodiment(body)
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.tip_links = body.fingertip_links
        control.tip_offset = np.array([offset for _, offset, _ in pads])
        control.tip_radius = np.full(5, .009)
        q = _frame().q_rad
        control.plan = np.tile(q, (481, 1))
        control.close_tick, control.seated_tick = 100, 117
        start = control._pads(q[None])[0]
        palm = control.tree.link_transforms(q, body.base_pose_world)[body.palm_link]
        shift = .015 * palm[:3, 0]
        target = np.vstack((start[0] - shift, start[1:] + shift))
        low = target.min(axis=0) - .20
        high = target.max(axis=0) + .20
        control.floor_m = low[2]
        shelf = _Shelf(np.eye(3), low, high, np.stack((target.min(axis=0), target.max(axis=0))),
                       np.empty((0, 3)))
        control._seat_path(shelf, target)
        path = control.plan
        final = control._pads(path[135:136])[0]
        self.assertLess(np.linalg.norm(final[0] - target[0]), .009)
        self.assertLess(np.linalg.norm(final[1:] - target[1:], axis=1).min(), .009)
        np.testing.assert_array_equal(path[:, :7], np.tile(q[:7], (481, 1)))
        np.testing.assert_array_equal(path[:101], np.tile(q, (101, 1)))
        self.assertTrue(np.all(120. * np.abs(np.diff(path, axis=0)) <= control.speed + 1e-8))
        control.plan = np.tile(q, (481, 1))
        control._seat_path(shelf, target[::-1])
        np.testing.assert_allclose(control.plan, path, atol=1e-12)

    def test_closure_waits_for_arm_tracking_at_the_aperture(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.plan = np.tile(frame.q_rad, (481, 1))
        control.previous = frame.q_rad.copy()
        control.close_tick = 4
        control.chain = default_xarm7_xhand_chain()
        control.plan[3:, 0] += .04
        control.plan[5:, 15] += .1
        for tick in range(8):
            result = control(replace(frame, tick=tick))
            self.assertAlmostEqual(result[15], frame.q_rad[15])
        self.assertEqual(control.entry_delay, 4)
        measured = frame.q_rad.copy()
        measured[0] += .04
        control(replace(frame, tick=8, q_rad=measured))
        command = control(replace(frame, tick=9, q_rad=measured))
        self.assertGreater(command[15], measured[15])
        self.assertEqual(control.entry_delay, 4)

    def test_withdrawal_pressure_requires_both_sides_and_relaxes_on_deflection(self):
        frame = _frame()
        body = _arm_hand()
        control = Candidate((body,))
        control.tree = kinematic_tree_from_embodiment(body)
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.tip_links = body.fingertip_links
        control.tip_offset = np.zeros((5, 3))
        control.tip_radius = np.full(5, .009)
        control.previous = frame.q_rad.copy()
        palm = control.tree.link_transforms(frame.q_rad, body.base_pose_world)[body.palm_link]
        control.grip_axis = -palm[:3, 0]
        tips, jac = control._pad_jacobian(frame.q_rad)
        target = np.stack((tips[0] + .008 * control.grip_axis, tips[1] - .008 * control.grip_axis))
        control._hold(replace(frame, targets_m=(target[:1],)))
        np.testing.assert_array_equal(control.catch_rad, np.zeros(20))
        control._hold(replace(frame, targets_m=(target,)))
        offsets = (jac @ control.catch_rad.reshape(5, 4, 1))[..., 0]
        self.assertGreater(offsets[0] @ control.grip_axis, 0.)
        self.assertLess(offsets[1] @ control.grip_axis, 0.)
        self.assertEqual(control.catch_rad[5], 0.)
        control.previous[7:] += 20. * control.catch_rad
        before = control.catch_rad.copy()
        control._hold(replace(frame, targets_m=(target[::-1],)))
        self.assertLess(np.linalg.norm(control.catch_rad), np.linalg.norm(before))

    def test_oblique_surface_retains_inward_pressure_without_overdriving_stalled_joints(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.tip_radius = np.full(5, .009)
        control.side_entry = True
        control.grip_axis = np.array([0., 1., 0.])
        control.previous = frame.q_rad.copy()
        tips = np.array([[0., -.025, .019], [0., .025, .019], [.08, .01, .04],
                         [.08, .03, .04], [.08, .05, .04]])
        jacobian = np.zeros((5, 3, 4))
        jacobian[:, 1, 0] = .075
        jacobian[:, 0, 1] = .060
        jacobian[:, 0, 2] = .052
        control._pad_jacobian = lambda q: (tips.copy(), jacobian.copy())
        cloud = np.array([[.008, -.023, .019], [.008, .023, .019]])
        sample = replace(frame, targets_m=(cloud,))
        control._hold(sample)
        change = control.catch_rad.copy()
        travel = (jacobian @ change.reshape(5, 4, 1))[..., 0]
        self.assertGreater(travel[0, 0], 0.)
        self.assertGreater(travel[1, 0], 0.)
        self.assertGreater(travel[0, 1], 0.)
        self.assertLess(travel[1, 1], 0.)
        self.assertEqual(change[5], 0.)
        self.assertLessEqual(np.max(np.abs(change)), .003)
        np.testing.assert_array_equal(change[8:], np.zeros(12))
        control.catch_rad.fill(0.)
        control._hold(replace(sample, targets_m=(cloud[::-1],)))
        np.testing.assert_allclose(control.catch_rad, change)
        control.previous[9] += .050
        control._hold(sample)
        self.assertLessEqual(control.catch_rad[2], change[2])
        control.previous = frame.q_rad.copy()
        control.previous[7] += .035
        control._hold(sample)
        self.assertLess(control.catch_rad[0], 2. * change[0])

    def test_dense_curved_contacts_keep_identical_feedback_under_independent_permutations(self):
        frame = _frame()
        rng = np.random.default_rng(934)
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.tip_radius = np.full(5, .009)
        control.side_entry = True
        control.grip_axis = np.array([0., 1., 0.])
        control.previous = frame.q_rad.copy()
        control.floor_m = 0.
        tips = np.array([[0., -.029, .019], [0., .029, .019], [.08, .01, .04],
                         [.08, .03, .04], [.08, .05, .04]])
        jacobian = rng.uniform(-.15, .15, (5, 3, 4))
        control._pad_jacobian = lambda q: (tips.copy(), jacobian.copy())
        points = rng.uniform([-.006, -.0005, -.004], [.006, .0005, .004], (2048, 3))
        cloud = np.vstack((points + [.004, -.020, .019], points + [.004, .020, .019]))
        for dtype in (np.float32, np.float64):
            surface = cloud.astype(dtype)
            expected = None
            for ordered in (surface, surface[::-1], rng.permutation(surface)):
                sample = replace(frame, targets_m=(ordered,))
                result = []
                for step in (control._seat, control._brace, control._hold):
                    control.catch_rad.fill(0.)
                    control.loaded_ticks = control.bilateral_ticks = 0
                    step(sample)
                    result.append(control.catch_rad.copy())
                self.assertGreater(np.linalg.norm(result[-1]), 0.)
                if expected is None:
                    expected = result
                np.testing.assert_array_equal(result, expected)

    def test_missed_thumb_replaces_a_route_only_when_the_second_plan_improves_opposition(self):
        frame = _frame()
        body = _arm_hand()
        shelf = _Shelf.detect(frame)
        control = Candidate((body,))
        control.thumb = 0
        control.tip_radius = np.full(5, .009)
        control.plan = np.tile(frame.q_rad, (481, 1))
        original = control.plan
        control.close_tick, control.seated_tick = 230, 260
        control.side_entry = True
        axis = np.array([0., 1., 0.])
        control.grip_axis = axis
        cloud = np.array([[0., -.02, .02], [0., .02, .02]])
        tips = np.array([[0., -.060, .02], [0., .024, .02], [.08, .01, .04],
                         [.08, .03, .04], [.08, .05, .04]])

        def pads(probe):
            result = np.tile(tips, (len(probe), 1, 1))
            result[:, 0, 1] += .036 * probe[:, 7]
            return result

        control._pads = pads
        digits = _Digits(body, frame.q_rad)
        digits.grasps = lambda shelf, raised: []
        for reach in (None, -.1, 1.):
            def select(*args):
                if reach is not None:
                    control.plan = original.copy()
                    control.plan[300:, 7] = reach
                    control.close_tick, control.seated_tick = 240, 282
                    control.side_entry = True
                    control.grip_axis = axis.copy()

            control._choose = select
            control._compare_support(shelf, frame.q_rad, cloud, digits)
            if reach != 1.:
                self.assertIs(control.plan, original)
                self.assertEqual((control.close_tick, control.seated_tick), (230, 260))
                self.assertIs(control.grip_axis, axis)
                self.assertTrue(control.side_entry)
        self.assertEqual((control.close_tick, control.seated_tick), (240, 282))
        self.assertEqual(control.plan[300, 7], 1.)

    def test_four_finger_wrap_follows_local_rear_edges_and_ignores_point_order(self):
        lateral = np.linspace(-.046, .046, 201)
        height = np.linspace(.002, .027, 12)
        y_m, z_m = np.meshgrid(lateral, height)
        front = np.column_stack((np.full(y_m.size, .520), y_m.ravel(), z_m.ravel()))
        back = front.copy()
        back[:, 0] = .562 + .36 * back[:, 1]
        cloud = np.vstack((front, back))
        radii_m = np.full(5, .012)
        goals, opening = _wrap_goals(cloud, 0., radii_m)
        self.assertLess(goals[0, 0], front[0, 0])
        self.assertGreater(np.min(goals[1:, 0]), .546)
        self.assertGreater(np.ptp(goals[1:, 1]), .060)
        self.assertGreater(goals[1, 0] - goals[-1, 0], .020)
        self.assertTrue(np.all(opening[1:, 0] > back[:, 0].max() + radii_m[1:]))
        self.assertTrue(np.all(goals[:, 2] > radii_m))
        after = _wrap_goals(cloud[::-1], 0., radii_m)
        np.testing.assert_allclose(after, (goals, opening))
        back[:, 0] = .562
        straight, _ = _wrap_goals(np.vstack((front, back)), 0., radii_m)
        self.assertLess(np.ptp(straight[1:, 0]), .0001)

    def test_calibrated_transit_leaves_time_for_wrist_rotation_under_actuator_saturation(self):
        knots = np.zeros((12, 27))
        knots[1:, 1] = -1.05
        knots[2:, 6] = 1.65
        knots[2:6, 7:] = .3
        knots[6:, 7:] = .6
        path, close, seated = _schedule(knots, np.full(27, 3.14), 448)
        self.assertEqual(path.shape, (481, 27))
        self.assertLess(np.max(np.abs(np.diff(path[:close, :7], axis=0))), .017)
        np.testing.assert_allclose(path[seated], knots[6], atol=1e-12)
        np.testing.assert_allclose(path[-1], knots[-1], atol=1e-12)

    def test_brace_seats_opposing_fingers_before_lifting_and_resets_after_separation(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.floor_m = 0.
        control.grip_axis = np.array([1., 0., 0.])
        control.tip_radius = np.full(5, .009)
        control.previous = frame.q_rad.copy()
        tips = np.array([[-.025, -.005, .033], [.025, .005, .033], [.09, .015, .06],
                         [.09, .033, .06], [.09, .055, .06]])
        jacobian = np.zeros((5, 3, 4))
        jacobian[:, 0, 0] = .065
        jacobian[:, 1, 2] = .052
        jacobian[:, 2, 3] = .048
        control._pad_jacobian = lambda q: (tips.copy(), jacobian.copy())
        x_m, y_m, z_m = np.meshgrid([-.020, .020], np.linspace(-.02, .02, 21), np.linspace(0., .05, 26))
        cloud = np.column_stack((x_m.ravel(), y_m.ravel(), z_m.ravel()))
        sample = replace(frame, targets_m=(cloud,))
        control._brace(sample)
        first = control.catch_rad.copy()
        self.assertGreater(first[0], 0.)
        self.assertLess(first[4], 0.)
        self.assertLess(first[3], 0.)
        self.assertLess(first[7], 0.)
        self.assertEqual(control.loaded_ticks, 1)
        np.testing.assert_array_equal(first[8:], np.zeros(12))
        control.catch_rad.fill(0.)
        control.loaded_ticks = 0
        control._brace(replace(sample, targets_m=(cloud[::-1],)))
        np.testing.assert_allclose(control.catch_rad, first)
        control._brace(sample)
        control._brace(sample)
        prior = control.catch_rad.copy()
        control._brace(sample)
        self.assertGreater(control.catch_rad[3], prior[3])
        self.assertGreater(control.catch_rad[7], prior[7])
        tips[0, 0] = -.085
        prior = control.catch_rad.copy()
        control._brace(sample)
        np.testing.assert_array_equal(control.catch_rad, prior)
        self.assertEqual(control.loaded_ticks, 0)

    def test_recessed_thumb_closes_toward_the_local_surface_until_deflected(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.floor_m = 0.
        control.grip_axis = np.array([1., 0., 0.])
        control.tip_radius = np.full(5, .009)
        control.previous = frame.q_rad.copy()
        tips = np.array([[-.021, 0., .019], [.025, 0., .019], [.09, .015, .06],
                         [.09, .033, .06], [.09, .055, .06]])
        jacobian = np.zeros((5, 3, 4))
        jacobian[:, 0, 0] = .065
        control._pad_jacobian = lambda q: (tips.copy(), jacobian.copy())
        x, y, z = np.meshgrid([-.020, .020], np.linspace(-.02, .02, 41), np.linspace(0., .05, 51))
        x[(x < 0.) & (np.abs(y) < .012)] = -.011
        cloud = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        control._brace(replace(frame, targets_m=(cloud,)))
        self.assertGreater(control.catch_rad[0], 0.)
        self.assertEqual(control.loaded_ticks, 0)
        first = control.catch_rad.copy()
        control.catch_rad.fill(0.)
        control._brace(replace(frame, targets_m=(cloud[::-1],)))
        np.testing.assert_allclose(control.catch_rad, first)
        control.previous[7] += .05
        control._brace(replace(frame, targets_m=(cloud,)))
        self.assertEqual(control.catch_rad[0], first[0])

    def test_side_closure_uses_remaining_time_only_until_support_or_withdrawal_deadline(self):
        frame = _frame()
        for supported in (True, False):
            control = Candidate((_arm_hand(),))
            control.plan = np.tile(frame.q_rad, (481, 1))
            control.previous = frame.q_rad.copy()
            control.chain = default_xarm7_xhand_chain()
            control.close_tick, control.seated_tick = 100, 115
            control.plan[134:, 0] += .01
            control.entry_delay = 12
            control.side_entry = True
            control.grip_axis = np.array([1., 0., 0.])
            control.paths = np.arange(20).reshape(5, 4)
            control.thumb = 0
            control.floor_m = 0.
            control.tip_radius = np.full(5, .009)
            tips = np.array([[-.040, 0., .019], [.025, 0., .019], [.09, .015, .06],
                             [.09, .033, .06], [.09, .055, .06]])
            control._pad_jacobian = lambda q: (tips.copy(), np.zeros((5, 3, 4)))
            x, y, z = np.meshgrid([-.020, .020], np.linspace(-.02, .02, 21), np.linspace(0., .05, 26))
            cloud = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
            for tick in range(145, 167):
                if supported and tick == 153:
                    tips[0, 0] = -.025
                command = control(replace(frame, tick=tick, targets_m=(cloud,)))
                if command[0] > frame.q_rad[0]:
                    break
            self.assertEqual(tick, 157 if supported else 166)
            self.assertGreater(command[0], frame.q_rad[0])
            self.assertLessEqual(control.entry_delay + control.delay, 32)

    def test_brace_does_not_drive_pads_into_empty_space_between_disconnected_surfaces(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.floor_m = 0.
        control.grip_axis = np.array([1., 0., 0.])
        control.tip_radius = np.full(5, .009)
        control.previous = frame.q_rad.copy()
        tips = np.array([[-.025, -.05, .018], [.025, .05, .018], [.10, .08, .06],
                         [.10, .12, .06], [.10, .14, .06]])
        control._pad_jacobian = lambda q: (tips.copy(), np.full((5, 3, 4), .05))
        cloud = np.repeat([[-.020, -.05, .018], [.020, .05, .018]], 64, axis=0)
        control.loaded_ticks = 3
        control._brace(replace(frame, targets_m=(cloud,)))
        self.assertEqual(control.loaded_ticks, 0)
        np.testing.assert_array_equal(control.catch_rad, np.zeros(20))

    def test_withdrawal_accelerates_once_across_three_segments_and_keeps_rate_limits(self):
        knots = np.zeros((12, 27))
        knots[7:, 1] = .065
        knots[8:, 0] = [.28, .52, .81, .81]
        speed = np.full(27, 3.)
        plan, _, seated = _schedule(knots, speed, 448)
        moving = np.flatnonzero(np.diff(plan[:, 0]) > 1e-9)
        self.assertGreater(moving[0], seated + 18)
        self.assertAlmostEqual(plan[moving[0], 1], .065)
        rates = np.diff(plan[:, 0])[moving]
        ramp = int(np.ceil(len(rates) / 6.))
        self.assertGreater(rates[ramp:-ramp].min(), .65 * rates.max())
        self.assertTrue(np.all(np.abs(np.diff(plan, axis=0)) * 120 <= speed + 1e-9))
        np.testing.assert_allclose(plan[448:], np.tile(knots[-1], (33, 1)))

    def test_lift_waits_for_both_target_surfaces_and_opposing_pads_within_remaining_ticks(self):
        frame = _frame()
        for coupled, separated in ((True, False), (False, False), (True, True)):
            control = Candidate((_arm_hand(),))
            control.chain = default_xarm7_xhand_chain()
            control.plan = np.tile(frame.q_rad, (481, 1))
            control.previous = frame.q_rad.copy()
            control.close_tick, control.seated_tick, control.lift_tick = 90, 110, 150
            control.lift_m = .032
            control.entry_delay, control.delay = 12, 10
            control.plan[151:, 0] += .01
            control.thumb = 0
            control.tip_radius = np.full(5, .009)
            control.grip_axis = np.array([1., 0., 0.])
            control.paths = np.arange(20).reshape(5, 4)
            tips = np.array([[-.025, 0., .030], [.025, 0., .030], [.09, .015, .06],
                             [.09, .033, .06], [.09, .055, .06]])
            control._pad_jacobian = lambda q: (tips.copy(), np.zeros((5, 3, 4)))
            palm, _ = forward_kinematics(control.chain, frame.q_rad[:7], control.body.base_pose_world)
            control.lift_origin_m = np.array([palm[2] - .009, .025, 0.])
            x, y, z = np.meshgrid([-.02, .02], np.linspace(-.02, .02, 21), np.linspace(0., .05, 26))
            surface = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
            for tick in range(173, 184):
                cloud = surface.copy()
                cloud[:, 2] *= 1.24
                if tick >= 176 and coupled:
                    cloud = surface + [0., 0., .006]
                if separated:
                    tips[0, 0] = -.07
                ordered = cloud if tick % 2 else cloud[::-1]
                command = control(replace(frame, tick=tick, targets_m=(ordered,)))
                if command[0] > frame.q_rad[0]:
                    break
            self.assertEqual(tick, 176 if coupled and not separated else 183)
            self.assertGreater(command[0], frame.q_rad[0])
            self.assertLessEqual(control.entry_delay + control.delay, 32)

    def test_slipping_pinch_adds_upward_curl_without_extra_squeeze_or_stalled_joint_load(self):
        frame = _frame()
        control = Candidate((_arm_hand(),))
        control.paths = np.arange(20).reshape(5, 4)
        control.thumb = 0
        control.tip_radius = np.full(5, .009)
        control.grip_axis = np.array([1., 0., 0.])
        control.previous = frame.q_rad.copy()
        tips = np.array([[-.025, 0., .030], [.025, 0., .030], [.09, .015, .06],
                         [.09, .033, .06], [.09, .055, .06]])
        jacobian = np.zeros((5, 3, 4))
        jacobian[:, 0, 0] = .065
        jacobian[:, 2, 3] = .048
        control._pad_jacobian = lambda q: (tips.copy(), jacobian.copy())
        cloud = np.array([[-.020, 0., .030], [.020, 0., .030]])
        sample = replace(frame, targets_m=(cloud,))
        control._hold(sample)
        base = control.catch_rad.copy()
        control.catch_rad.fill(0.)
        self.assertTrue(control._hold(replace(frame, targets_m=(cloud[::-1],)), .010))
        motion = (jacobian @ (control.catch_rad - base).reshape(5, 4, 1))[..., 0]
        np.testing.assert_array_equal(motion[:, :2], np.zeros((5, 2)))
        self.assertTrue(np.all(motion[:2, 2] > 0.))
        np.testing.assert_array_equal(motion[2:], np.zeros((3, 3)))
        self.assertLessEqual(np.abs(control.catch_rad).max(), .003)
        control.previous[10] += .05
        prior = control.catch_rad.copy()
        control._hold(sample, .010)
        self.assertEqual(control.catch_rad[3], prior[3])
        tips[1] = tips[0]
        prior = control.catch_rad.copy()
        self.assertFalse(control._hold(sample, .010))
        np.testing.assert_array_equal(control.catch_rad[[3, 7]], prior[[3, 7]])

    def test_cabinet_lift_respects_the_roof_and_low_wrap_reserve(self):
        shelf = _Shelf.detect(_frame())
        self.assertAlmostEqual(shelf.lift_m(True, False), .032)
        self.assertAlmostEqual(shelf.lift_m(False, False), .012)
        self.assertAlmostEqual(shelf.lift_m(True, True), .007)
        for clearance_m, lift_m in ((.033, .015), (.020, .002), (.010, 0.)):
            roof = shelf.high_m.copy()
            roof[2] = shelf.target_m[1, 2] + clearance_m
            narrow = replace(shelf, high_m=roof)
            self.assertAlmostEqual(narrow.lift_m(True, False), lift_m)

    def test_pinch_selects_narrow_upright_and_long_objects_independent_of_translation(self) -> None:
        points = _frame().targets_m[0]
        self.assertFalse(_overhead_pinch(points))
        for scale in ([2., 1., .55], [1., 1., 1.6], [1., 2., .55]):
            self.assertTrue(_overhead_pinch(points * scale))
            self.assertTrue(_overhead_pinch(points[::-1] * scale + [.7, -.15, .08]))

    def test_short_axis_pinch_keeps_thick_pads_above_the_shelf(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        target = frame.targets_m[0] * [1., 2., .48]
        control = Candidate((body,))
        control(replace(frame, targets_m=(target,)))
        pinch = control.extraction
        model = pinch.model
        q = pinch.rows[pinch.close:pinch.close + 1]
        palm, rotation = model.arm_fk(q[:, :model.n])[:2]
        pads = model.hand(q[:, model.n:], rotation)[0][:, model.pads] + palm[:, None]
        heights_m = pads[0, :, 2] - model.box[0][2]
        self.assertGreater(heights_m.min(), .012)
        self.assertGreaterEqual(np.count_nonzero(heights_m < .020), 3)

    def test_closure_waits_for_arm_tracking_and_limits_stalled_finger_deflection(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        control = Candidate((body,))
        frame = _frame()
        q = control(frame)
        motion = control.extraction
        for tick in range(1, 300):
            q = control(replace(frame, tick=tick, q_rad=q))
            if motion.stage == "insert" and motion.index == len(motion.rows):
                break
        measured = q.copy()
        measured[0] += .04
        for t in range(tick + 1, tick + 5):
            np.testing.assert_array_equal(control(replace(frame, tick=t, q_rad=measured)), q)
            self.assertEqual(motion.stage, "insert")
        measured[0] = q[0]
        peak = 0.
        for t in range(tick + 5, 356):
            q = control(replace(frame, tick=t, q_rad=measured))
            if motion.stage != "close":
                break
            peak = max(peak, abs(q[7:] - measured[7:]).max())
        self.assertEqual(motion.stage, "squeeze")
        self.assertGreater(peak, .10)
        self.assertLessEqual(peak, .145 + 1e-9)

    def test_lift_waits_for_eighteen_mm_with_preload_on_both_sides(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        control = Candidate((body,))
        frame = _frame()
        q = control(frame)
        motion = control.extraction
        waiting = 0
        for tick in range(1, 356):
            shift = .017 if waiting < 4 else .019
            cloud = frame.targets_m[0] + [0., 0., shift]
            if motion.stage == "lift" and motion.index == len(motion.rows):
                waiting += 1
            q = control(replace(frame, tick=tick, q_rad=q, targets_m=(cloud,)))
            if motion.stage == "withdraw":
                self.assertGreaterEqual(shift, .018)
                break
        self.assertEqual(motion.stage, "withdraw")
        self.assertEqual(waiting, 5)
        preload = q[7:] - motion.closed[7:]
        stroke = motion.closed[7:] - motion.seat[7:]
        for finger in (0, 1, 2):
            sl = slice(4 * finger, 4 * finger + 4)
            self.assertGreater(preload[sl] @ stroke[sl], 0.)
            self.assertLessEqual(abs(preload[sl]).max(), .22)

    def test_high_lift_requires_rear_edge_clearance_and_raises_wrist_above_grasp(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        control = Candidate((body,))
        q = control(frame)
        motion = control.extraction
        model = motion.model
        target = frame.targets_m[0]
        stages = []
        waiting = 0
        for tick in range(1, 481):
            cloud = target.copy()
            if motion.stage in ("lift", "withdraw", "raise"):
                cloud[:, 2] += .03
            if motion.stage in ("withdraw", "raise"):
                clearance = .060 if waiting < 3 else .095
                if motion.stage == "withdraw" and motion.index == len(motion.rows):
                    waiting += 1
                cloud[:, 0] += model.box[0][0] - clearance - cloud[:, 0].max()
            previous = q.copy()
            q = control(replace(frame, tick=tick, q_rad=q, targets_m=(cloud,)))
            self.assertTrue(np.all(abs(q - previous) <= model.rate + 1e-12))
            if motion.stage == "raise":
                self.assertLessEqual(cloud[:, 0].max(), model.box[0][0] - .080)
            if not stages or stages[-1] != motion.stage:
                stages.append(motion.stage)
            if motion.stage == "hold":
                break
        self.assertEqual(stages[-3:], ["withdraw", "raise", "hold"])
        self.assertEqual(waiting, 4)
        self.assertLessEqual(tick, 355)
        palm, rot = model.arm_fk(np.stack([motion.closed[:7], q[:7]]))[:2]
        wrist = palm + rot @ model.wrist
        self.assertGreaterEqual(wrist[1, 2] - wrist[0, 2], .110)

    def test_recovery_reseats_on_distinct_bands_when_the_target_stays_on_the_shelf(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        attempt = make_cloud_candidate("T7_in_cabinet", "wuji", (body,), max_ticks=3600)
        q = frame.q_rad
        bands = []
        for tick in range(3600):
            q = attempt.step(tick, frame.targets_m[0], frame.environment_m, q)
            motion = attempt._plan.extraction
            self.assertNotIn(motion.stage, ("withdraw", "raise"))
            if attempt._plan.retry == len(bands):
                bands.append(motion.center)
            if len(bands) == 3:
                break
        self.assertEqual(len(bands), 3)
        self.assertGreater(bands[1][0], bands[0][0])
        self.assertLess(bands[1][2], bands[0][2])
        self.assertGreater(bands[2][2], bands[0][2])

    def test_wuji_pinch_preserves_thumb_opposition_and_recovers_from_arm_lag(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        target = frame.targets_m[0] * [1., 1., 1.4]
        control = Candidate((body,))
        q = control(replace(frame, targets_m=(target,)))
        self.assertIsInstance(control.extraction, _WujiPinch)
        pinch = control.extraction
        model = pinch.model
        thumb_path = model.paths[body.fingertip_links[model.opposing]]
        raw_span = np.ptp(np.asarray(body.joint_limits_rad)[body.arm_dof + thumb_path[1]])
        reserved_span = np.ptp(model.hl[thumb_path[1]])
        self.assertGreater(reserved_span, raw_span - .10)
        lagged = q.copy()
        lagged[0] -= .25
        for tick in range(1, 20):
            q = control(replace(frame, tick=tick, targets_m=(target,), q_rad=lagged))
        self.assertGreater(q[0] - lagged[0], .030)
        self.assertLessEqual(abs(q[0] - lagged[0]), .053)
        for tick in range(20, 340):
            q = control(replace(frame, tick=tick, targets_m=(target,), q_rad=q))
        self.assertGreater(pinch.phase, pinch.close + 20.)

    def test_cluttered_shelf_routes_wuji_to_obstacle_aware_pinch_across_retries(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        rng = np.random.default_rng(19)
        clutter = rng.uniform([.44, .06, .005], [.49, .11, .085], (180, 3))
        cluttered = replace(frame, environment_m=np.vstack((frame.environment_m, clutter)))
        axes_list = []
        for retry in (0, 1, 2):
            control = Candidate((body,))
            if retry:
                control.begin_retry(retry)
            control(cluttered)
            self.assertIsInstance(control.extraction, _WujiPinch)
            axes_list.append(control.extraction.model.axes[0].copy())
        self.assertLess(abs(axes_list[0] @ axes_list[1]), .98)
        self.assertLess(abs(axes_list[1] @ axes_list[2]), .98)

    def test_wuji_pinch_respects_soft_limit_step_rate_and_caps_blocked_arm_force(self) -> None:
        body = _arm_hand()
        arm_links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in arm_links))
        frame = _frame()
        target = frame.targets_m[0] * [1., 1., 1.4]
        limits = np.asarray(body.joint_limits_rad, dtype=float)
        soft_overshoot_q = frame.q_rad.copy()
        soft_overshoot_q[0] = limits[0, 1] + .05
        control = Candidate((body,))
        q0 = control(replace(frame, targets_m=(target,), q_rad=soft_overshoot_q))
        self.assertIsInstance(control.extraction, _WujiPinch)
        model = control.extraction.model
        self.assertTrue(np.all(np.abs(q0 - soft_overshoot_q) <= model.rate + 1e-12))

    def test_upright_entry_uses_compact_pads_and_unloads_a_blocked_wrist(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        upright = replace(frame, targets_m=(frame.targets_m[0] * [1., 1., 1.5],))
        control = Candidate((body,))
        command = control(upright)
        pinch = control.extraction
        self.assertIsInstance(pinch, _WujiPinch)
        self.assertEqual(pinch.model.pad_m, .008)
        blocked = command.copy()
        blocked[0] -= .31
        for tick in range(1, 18):
            next_command = control(replace(upright, tick=tick, q_rad=blocked))
            self.assertTrue(np.all(abs(next_command - command) <= pinch.rate + 1e-12))
            command = next_command
        self.assertAlmostEqual(command[0], blocked[0])
        self.assertEqual(pinch.phase, 0.)

    def test_forced_lateral_spread_brakes_entry_before_the_finger_limit(self) -> None:
        body = _arm_hand()
        links = [joint.child for joint in body.kinematic_joints[:7]]
        body = replace(body, link_collision_spheres=tuple((link, (0., 0., 0.), .02) for link in links))
        frame = _frame()
        upright = replace(frame, targets_m=(frame.targets_m[0] * [1., 1., 1.5],))
        control = Candidate((body,))
        q = control(upright)
        pinch = control.extraction
        self.assertIsInstance(pinch, _WujiPinch)
        index = pinch.lateral[0]
        q[index] = .23
        control(replace(upright, tick=1, q_rad=q))
        self.assertIsNotNone(pinch.unload_rad)
        self.assertEqual(pinch.phase, 0.)

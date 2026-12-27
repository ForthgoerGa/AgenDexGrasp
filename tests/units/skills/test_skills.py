from itertools import product
from pathlib import Path
import tomllib
import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import (
    EmbodimentPublicSpec, ExecutionBudget, ExecutionMode, JointState, ObjectGeometryView, ObservationFrame,
    ObservationTrack, Pose7D, TaskId, TaskPublicSpec,
)
from dg_primitives import (
    default_xarm7_xhand_chain, euler_xyz_to_matrix, forward_kinematics, matrix_to_quat_wxyz,
    xhand_collision_spheres,
)
from skills import _motion
from skills._motion import _default_closed, _finger_paths, _profile, arms_for, cubic_spline_eval, tighten_lift, trajectory
from dg_contracts import KinematicJointSpec
from skills.clutter_grasp import _risk
from skills.multi_grasp import FROZEN, _cluster_candidates, _pair_candidates, _shape_grip, _scoop
from skills import SkillRegistry, SkillSpec, plan_general_grasp
from skills import (
    apply_bimanual_catch_up, apply_bimanual_pitch_follow, default_skill_registry, detect_bimanual_mode,
    plan_bimanual_grasp, plan_clutter_grasp, plan_confined_grasp, plan_multi_grasp,
)


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.chain = default_xarm7_xhand_chain()
        names = self.chain.joint_names
        self.target = ObjectGeometryView("obj", pose_world=Pose7D((.2, -.18, .25), (1, 0, 0, 0)),
                                         bbox_extents_m=(.04, .05, .06))
        budget = ExecutionBudget(320, 5, 10)
        self.spec = TaskPublicSpec(
            TaskId.T1, "ep", ("obj",), (), (), ("right",), names, ((-6., 6.),)*7 + ((0, .65),)*12,
            20, ObservationTrack.G0, ExecutionMode.FROZEN_POLICY, budget,
        )
        state = JointState("right", names, (0.,)*19)
        self.obs = ObservationFrame(7, 0, self.spec.track, "cpu", True, {}, (state,),
                                    (self.target,), (), budget)

    def test_shared_wrist_and_mimic_followers_are_not_finger_controls(self):
        def edge(name, parent, child, mimic=None):
            return KinematicJointSpec(name, parent, child, "revolute", (0.,)*3, (0.,)*3,
                                      (1., 0., 0.), mimic_joint=mimic)

        joints = (edge("wrist", "base", "palm"), edge("flex", "palm", "middle"),
                  edge("follower", "middle", "tip", "flex"), edge("opposition", "palm", "thumb"))
        body = EmbodimentPublicSpec(
            "robot", "right", self.chain.base_pose, ("wrist", "flex", "opposition"),
            ((-1., 1.), (0., 1.), (-1., 0.)), "base", ("thumb", "tip"), 0, 3, joints,
        )
        paths = _finger_paths(body)
        self.assertEqual(paths, ((2,), (1,)))
        closed = _default_closed(_profile(body.joint_names), np.array(body.joint_limits_rad), paths)
        np.testing.assert_allclose(closed, (0., .55, -.55))
        self.assertEqual(_profile(tuple(str(i) for i in range(12))), "generic")

    def opposing_fingers(self, mimic: bool):
        zero = (0., 0., 0.)
        axis = (0., 1., 0.)
        joints = (
            KinematicJointSpec("arm", "base", "palm", "revolute", zero, zero, axis, (-1., 1.), .8),
            KinematicJointSpec("flex", "palm", "thumb", "revolute", (.04, 0., 0.), zero, axis, (-1., 0.), 1.2),
            KinematicJointSpec("opposing", "palm", "finger", "revolute", (-.04, 0., 0.), zero, axis,
                               (0., 1.), 1.5, mimic_joint="flex" if mimic else None, mimic_multiplier=-1.),
            KinematicJointSpec("left", "thumb", "thumb_tip", "fixed", (0., 0., .05), zero),
            KinematicJointSpec("right", "finger", "finger_tip", "fixed", (0., 0., .05), zero),
        )
        active = joints[:2 if mimic else 3]
        body = EmbodimentPublicSpec(
            "opposed", "right", self.chain.base_pose, tuple(j.name for j in active),
            tuple(j.limits_rad for j in active), "palm", ("thumb_tip", "finger_tip"), 1, len(active) - 1, joints,
        )
        spec = replace(self.spec, joint_names=body.joint_names, joint_limits_rad=body.joint_limits_rad,
                       embodiments=(body,))
        state = JointState("right", body.joint_names, (0.,) * len(active))
        obs = replace(self.obs, robot_joints=(state,))
        arm, = arms_for(spec, obs)
        return spec, obs, arm

    def test_opposing_mimic_keeps_shared_flexion_and_reduces_tip_gap(self):
        spec, obs, arm = self.opposing_fingers(mimic=True)
        body, = spec.embodiments
        self.assertEqual(_finger_paths(body), ((0,), (0,)))
        with self.assertRaises(ValueError):
            _finger_paths(replace(body, fingertip_links=("thumb_tip", "missing")))

        def gap(hand):
            frames = arm.tree.link_transforms(np.r_[0., hand])
            return np.linalg.norm(frames["thumb_tip"][:3, 3] - frames["finger_tip"][:3, 3])

        self.assertLess(gap(arm.closed()), gap(arm.opened()))
        goal = np.r_[0., arm.closed()]
        chunks = trajectory(spec, obs, (arm,), [("close", goal), ("lift", goal)])
        tightened = tighten_lift(chunks, (arm,), 11, .038)
        self.assertAlmostEqual(tightened[-1].targets_rad[-1][1], goal[1] - .038)

    def test_nonlinear_thumb_close_respects_each_joint_speed_across_chunks(self):
        spec, obs, arm = self.opposing_fingers(mimic=False)
        phases = [("reach", np.array([.17, 0., 0.])), ("close", np.array([.32, -.8, .6])),
                  ("lift", np.array([.51, -.8, .6]))]
        for steps in (86, 135):
            with self.subTest(steps=steps):
                budget = replace(spec.budget, max_steps=steps)
                chunks = trajectory(spec, replace(obs, remaining_budget=budget), (arm,), phases, thumb_lead=True)
                rows = np.concatenate([c.targets_rad for c in chunks])
                self.assertLessEqual(len(rows), steps)
                speeds = np.abs(np.diff(rows, axis=0, prepend=arm.current[None])) * spec.control_hz
                self.assertTrue(np.all(speeds <= [.8, 1.2, 1.5]), speeds.max(axis=0))
                close = np.asarray(chunks[1].targets_rad)
                np.testing.assert_array_equal(close[-1], phases[1][1])
                self.assertGreater(close[len(close) // 2, 1] / close[-1, 1], .8)

    def test_natural_spline_matches_linear_and_curved_columns(self):
        x = np.array([0., 1., 2.])
        y = np.array([[0., 0.], [1., 1.], [2., 0.]])
        mid = cubic_spline_eval(x, y, np.array([.5, 1.5]))
        np.testing.assert_allclose(mid, [[.5, .6875], [1.5, .6875]])
        np.testing.assert_allclose(cubic_spline_eval(x, y, x), y)
        with self.assertRaises(ValueError):
            cubic_spline_eval(x[::-1], y, x)

    def test_planning_protocol_and_no_joint_velocity_limits(self):
        path = Path(__file__).resolve().parents[3] / "protocols/safety/motion_safety_v1.toml"
        planning = tomllib.loads(path.read_text())["planning"]
        arm, = arms_for(self.spec, self.obs)
        arm = replace(arm, velocity_limits=None)
        self.assertEqual(planning, dict(
            arm_vel_rad_s=arm.arm_speed_rad_s(constrained=False),
            dual_or_confined_arm_vel_rad_s=arm.arm_speed_rad_s(constrained=True),
            arm_accel_rad_s2=_motion._ARM_ACCEL_RAD_S2, arm_jerk_rad_s3=_motion._ARM_JERK_RAD_S3,
            hand_vel_rad_s=arm.hand_speed_rad_s(7), hand_accel_rad_s2=_motion._HAND_ACCEL_RAD_S2,
            hand_jerk_rad_s3=_motion._HAND_JERK_RAD_S3,
        ))

    def test_spline_minimum_knots_and_finite_inputs(self):
        x = np.array([0., 2.])
        y = np.array([1., 7.])
        np.testing.assert_allclose(cubic_spline_eval(x, y, np.array([0., .5, 2.])), [1., 2.5, 7.])
        for knots, values, query in ((x[:1], y[:1], x), ([1., 1.], y, x), (x, 1., x),
                                     (x, y[:1], x), ([0., np.inf], y, x), ([np.nan, 1.], y, x),
                                     (x, [np.nan, 1.], x), (x, [1., np.inf], x),
                                     (x, y, [np.nan]), (x, y, [np.inf])):
            with self.assertRaises(ValueError):
                cubic_spline_eval(knots, values, query)

    def test_cubic_spline_matches_two_derivatives_at_interior_knots(self):
        x = np.array([0., .7, 2., 3.])
        y = np.array([1., 4., -1., 2.])
        for knot in x[1:-1]:
            offsets = np.arange(4) * .1
            sides = []
            for delta in (-offsets, offsets):
                samples = cubic_spline_eval(x, y, knot + delta)
                sides.append(np.polynomial.polynomial.polyfit(delta, samples, 3))
            np.testing.assert_allclose(sides[0][:3], sides[1][:3], atol=1e-10)

    def test_pregrasp_waypoint_survives_tight_budget_or_plan_is_rejected(self):
        arm, = arms_for(self.spec, self.obs)
        phases = [(phase, np.r_[a, b, np.zeros(17)]) for phase, a, b in
                  (("reach", .1, 0.), ("pregrasp", .2, .3), ("grasp", .3, 0.))]
        chunks = trajectory(self.spec, self.obs, (arm,), phases)
        steps = sum(len(c.targets_rad) for c in chunks[:3])
        for extra in (0, 1):
            obs = replace(self.obs, remaining_budget=replace(self.obs.remaining_budget, max_steps=steps + extra))
            tight = trajectory(self.spec, obs, (arm,), phases)
            for chunk, (name, waypoint) in zip(tight[:3], phases, strict=True):
                self.assertTrue(chunk.action_id.endswith(name))
                np.testing.assert_array_equal(chunk.targets_rad[-1], waypoint)
        obs = replace(self.obs, remaining_budget=replace(self.obs.remaining_budget, max_steps=steps - 1))
        with self.assertRaises(ValueError):
            trajectory(self.spec, obs, (arm,), phases)

    def test_compact_approach_interpolates_off_axis_waypoint(self):
        arm, = arms_for(self.spec, self.obs)
        phases = [(name, np.r_[x, y, np.zeros(17)]) for name, x, y in
                  (("reach", .1, 0.), ("pregrasp", .2, .01), ("grasp", .3, 0.))]
        full = trajectory(self.spec, self.obs, (arm,), phases)
        max_steps = sum(len(c.targets_rad) for c in full[:3]) - 1
        obs = replace(self.obs, remaining_budget=replace(self.obs.remaining_budget, max_steps=max_steps))
        compact = trajectory(self.spec, obs, (arm,), phases)
        self.assertLessEqual(sum(len(c.targets_rad) for c in compact), max_steps)
        for chunk, (name, waypoint) in zip(compact[:3], phases, strict=True):
            self.assertTrue(chunk.action_id.endswith(name))
            np.testing.assert_array_equal(chunk.targets_rad[-1], waypoint)
        self.check_motion(self.spec, compact)

    def test_single_hold_overflow(self):
        arm, = arms_for(self.spec, self.obs)
        obs = replace(self.obs, remaining_budget=replace(self.obs.remaining_budget, max_steps=1))
        with self.assertRaises(ValueError):
            trajectory(self.spec, obs, (arm,), [("hold", arm.current)])

    def test_short_budget_cannot_force_linear_motion(self):
        arm, = arms_for(self.spec, self.obs)
        goal = arm.current.copy()
        goal[0] = 1.
        budget = replace(self.spec.budget, max_steps=30)
        with self.assertRaises(ValueError):
            trajectory(self.spec, replace(self.obs, remaining_budget=budget), (arm,), [("reach", goal)])

    def test_registry(self):
        registry = SkillRegistry()
        spec = SkillSpec("general", plan_general_grasp)
        registry.register(spec)
        self.assertIs(registry.resolve("general"), spec)
        with self.assertRaises(ValueError):
            registry.register(spec)

    def test_top_and_side_grasps(self):
        blocker = replace(self.target, handle_id="roof", pose_world=Pose7D((.2, -.18, .39), (1, 0, 0, 0)))
        for blockers, direction in [((), [0, 0, -1]), ((blocker,), [0, 1, 0])]:
            chunks = plan_general_grasp(self.spec, self.obs, self.target, blockers)
            self.check_motion(self.spec, chunks)
            self.assertEqual([c.action_id for c in chunks],
                             ["7:reach", "7:pregrasp", "7:grasp", "7:close", "7:lift"])
            for c in chunks:
                self.assertEqual(c.joint_names, self.spec.joint_names)
                self.assertEqual(c.duration_s, len(c.targets_rad) / self.spec.control_hz)
                self.assertTrue(np.all(np.asarray(c.targets_rad)[:, 7:] <= .65))
            grasp = chunks[2].targets_rad[-1]
            p, r = forward_kinematics(self.chain, grasp[:7])
            np.testing.assert_allclose(r[:, 2], direction, atol=.001)
            self.assertEqual(chunks[3].targets_rad[-1][:7], grasp[:7])
            self.assertGreater(sum(chunks[3].targets_rad[-1][7:]), sum(grasp[7:]))
            lift, _ = forward_kinematics(self.chain, chunks[4].targets_rad[-1][:7])
            self.assertGreater(lift[2], p[2] + .10)

    def test_budget_and_invalid_observation(self):
        for obs in (replace(self.obs, valid=False),
                    replace(self.obs, remaining_budget=ExecutionBudget(4, 5, 10))):
            with self.assertRaises(ValueError):
                plan_general_grasp(self.spec, obs, self.target, ())

    def task(self, task_id):
        budget = ExecutionBudget(360, 7, 10)
        limits = ((-3., 3.),)*7 + ((0., 1.2),)*12
        return (replace(self.spec, task_id=task_id, budget=budget, joint_limits_rad=limits),
                replace(self.obs, remaining_budget=budget))

    def check_motion(self, spec, chunks, home=None):
        rows = np.concatenate([chunk.targets_rad for chunk in chunks])
        initial = np.zeros(rows.shape[1]) if home is None else np.asarray(home)
        widths = [len(b.joint_names) for b in spec.embodiments] or [19] * len(spec.robot_names)
        dofs = [b.arm_dof for b in spec.embodiments] or [7] * len(widths)
        arm = np.concatenate([np.arange(w) < d for w, d in zip(widths, dofs)])
        data = np.vstack((np.tile(initial, (3, 1)), rows))
        for arm_bound, hand_bound in ((.9, 2.5), (4.5, 15.), (35., 120.)):
            data = np.diff(data, axis=0) * spec.control_hz
            self.assertLessEqual(np.max(abs(data[:, arm])), arm_bound)
            self.assertLessEqual(np.max(abs(data[:, ~arm])), hand_bound)
        self.assertLessEqual(np.sqrt(np.mean(data[:, arm]**2, axis=0)).max(), 15.)

    def check_path(self, spec, chunks, closure):
        self.check_motion(spec, chunks)
        self.assertEqual(chunks[-1].action_id, "7:hold")
        self.assertGreaterEqual(len(chunks[-1].targets_rad), 1.15 * spec.control_hz)
        rows = np.concatenate([chunk.targets_rad for chunk in chunks])
        self.assertLessEqual(len(rows), spec.budget.max_steps)
        low, high = np.asarray(spec.joint_limits_rad).T
        self.assertTrue(np.all((rows >= low) & (rows <= high)))
        poses = []
        for i, side in enumerate(spec.robot_names):
            chain = default_xarm7_xhand_chain(side)
            block = rows[:, 19*i:19*(i+1)]
            speed = np.diff(block[:, :7], axis=0, prepend=np.zeros((1, 7))) * spec.control_hz
            self.assertLessEqual(np.abs(speed).max(), 3.5 + 1e-12)
            close = chunks[3].targets_rad[-1][19*i+7:19*(i+1)]
            self.assertGreaterEqual(np.maximum(0., close).mean(), closure)
            self.assertGreaterEqual(np.maximum(0., block[-1, 7:]).mean(), .45)
            grasp = chunks[2].targets_rad[-1][19*i:19*i+7]
            p, r = forward_kinematics(chain, grasp)
            lift, _ = forward_kinematics(chain, block[-1, :7])
            self.assertGreaterEqual(lift[2] - p[2], .15)
            poses.append((p, r))
        return poses

    def test_default_registry(self):
        registry = default_skill_registry()
        for name, planner in (("general", plan_general_grasp), ("clutter", plan_clutter_grasp),
                              ("multi", plan_multi_grasp), ("bimanual", plan_bimanual_grasp)):
            self.assertIs(registry.resolve(name).planner, planner)

    def test_clutter_low_and_side_retraction(self):
        spec, obs = self.task(TaskId.T3)
        low = replace(self.target, bbox_extents_m=(.04, .05, .04))
        roof = replace(low, handle_id="roof", pose_world=Pose7D((.2, -.18, .39), (1, 0, 0, 0)))
        for obstacles in ((), (roof,)):
            chunks = plan_clutter_grasp(replace(spec, protected_handles=("roof",)), obs, low, obstacles)
            (p, r), = self.check_path(spec, chunks, .45)
            self.assertLess(np.linalg.norm(p - low.pose_world.xyz_m), .07)
            self.assertAlmostEqual(chunks[-1].targets_rad[-1][11] - chunks[3].targets_rad[-1][11], .038)
            if obstacles:
                self.assertEqual(chunks[4].action_id, "7:retract")
                self.assertAlmostEqual(r[2, 2], 0., places=4)
            else:
                self.assertGreater(chunks[2].targets_rad[-1][7], 0.)
                self.assertAlmostEqual(p[2], .301, places=4)
        with self.assertRaises(ValueError):
            plan_clutter_grasp(spec, obs, low, (replace(roof, bbox_extents_m=(1., 1., 1.)),))

    def test_multi_cluster_and_thumb_lead(self):
        spec, obs = self.task(TaskId.T5)
        targets = tuple(replace(self.target, handle_id=str(i),
                                pose_world=Pose7D((.2 + x, -.18 + y, .16), (1, 0, 0, 0)))
                        for i, (x, y) in enumerate(product((-.02, .02), (-.03, 0., .03))))
        spec = replace(spec, target_handles=tuple(t.handle_id for t in targets))
        for count in (2, 6):
            chunks = plan_multi_grasp(spec, obs, targets[:count])
            (p, _), = self.check_path(spec, chunks, .55)
            center = np.mean([t.pose_world.xyz_m for t in targets[:count]], axis=0)
            np.testing.assert_allclose(p - center, [0, 0, .06], atol=.005)
            close = np.asarray(chunks[3].targets_rad)
            mid = close[len(close)//2] / np.where(close[-1] == 0., 1., close[-1])
            self.assertGreater(mid[7], mid[12])
        for invalid in ((), (self.target,)):
            with self.assertRaises(ValueError):
                plan_multi_grasp(spec, obs, invalid)

    def test_bimanual_modes_orders_and_catch_up(self):
        spec, obs = self.task(TaskId.T6)
        box = tuple(product((-.09, .09), (-.12, .12), (-.05, .05)))
        rails = tuple(product((-.03, .03), (-.16, .16), (.04, .06)))
        bodies = tuple(EmbodimentPublicSpec(
            side, side, default_xarm7_xhand_chain(side).base_pose,
            tuple(side + "_" + n for n in self.chain.joint_names), spec.joint_limits_rad,
            "palm", ("tip",), 7, 12,
        ) for side in ("right", "left"))
        states = tuple(JointState(b.side, b.joint_names, (0.,)*19) for b in bodies)
        for mode, vertices, order in (("walls", box, bodies), ("handles", box + rails, bodies[::-1])):
            target = ObjectGeometryView("obj", vertices, Pose7D((.2, 0., .15), (1, 0, 0, 0)))
            self.assertEqual(detect_bimanual_mode(target), mode)
            dual = replace(spec, robot_names=tuple(b.side for b in order), embodiments=bodies,
                           joint_names=order[0].joint_names + order[1].joint_names,
                           joint_limits_rad=spec.joint_limits_rad*2)
            frame = replace(obs, robot_joints=states, objects=(target,))
            chunks = plan_bimanual_grasp(dual, frame, target)
            poses = self.check_path(dual, chunks, .50)
            for side, (p, r) in zip(dual.robot_names, poses):
                sign = 1 if side == "left" else -1
                self.assertLess(sign * r[1, 2], 0.)
                self.assertAlmostEqual(sign * p[1], .085 if mode == "walls" else .16, places=4)
            hold = chunks[-1]
            self.assertIs(apply_bimanual_catch_up(dual, frame, .12, hold), hold)
            updated = apply_bimanual_catch_up(dual, frame, .15, hold)
            delta = np.subtract(updated.targets_rad, hold.targets_rad)
            for first in (0, 19):
                np.testing.assert_array_equal(delta[:, first:first+7], 0.)
                self.assertAlmostEqual(delta[-1, first+12], .07)
                self.assertTrue(np.all(np.diff(delta[:, first+12]) > 0))

    def test_low_clearance_and_quintic_reserve(self):
        opened = np.zeros(12)
        closed = np.array([.62, .73, .65, .25] + [.85, .8]*4)
        probe = xhand_collision_spheres(closed)[0][14:15]
        args = (np.zeros(3), np.eye(3), [(probe, 1)], opened, closed, np.full(12, 1.2))
        self.assertGreater(_risk(*args, True), _risk(*args, False))
        spec, obs = self.task(TaskId.T3)
        limits = list(spec.joint_limits_rad)
        limits[13] = (0., .88)
        target = replace(self.target, bbox_extents_m=(.04, .05, .04))
        chunks = plan_clutter_grasp(replace(spec, joint_limits_rad=tuple(limits)), obs, target, ())
        lift = np.array(chunks[4].targets_rad)
        t = np.arange(1, len(lift)+1)/len(lift)
        np.testing.assert_allclose(lift[:, 11], .85+.038*t**3*(10.-15.*t+6.*t**2))
        self.assertAlmostEqual(lift[-1, 13], .87)

    def test_pair_axis_short_tilt_and_aperture(self):
        positions = np.array([[0., 0., 0.], [.05, 0., 0.]])
        box = np.array(list(product((-.02, .02), repeat=3)))
        clouds = [box*[1., 1., .5], box+positions[1]]
        grips = list(_pair_candidates(clouds, positions, positions.mean(axis=0)))
        self.assertEqual(len(grips), 10)
        for grip, yaw in zip(grips, [0., -.18, .18, -.38, .38, np.pi]):
            axis = grip.rotation[:, 2]
            np.testing.assert_allclose(axis[:2]/np.linalg.norm(axis[:2]), [np.cos(yaw), np.sin(yaw)])
        self.assertAlmostEqual(grips[0].rotation[2, 2], -np.cos(np.deg2rad(22.-.02*145)))
        self.assertAlmostEqual(grips[0].closed[4], .245 + .54*(1.08-.245))

    def test_strip_assignment_scoop_and_cardinality(self):
        u, v = np.eye(3)[:2]
        positions = np.array([[-.04, 0., 0.], [.04, 0., 0.], [.04, 0., 0.]])
        clouds = [p[None] for p in positions]
        def rank(points):
            return _shape_grip(FROZEN[3], points, positions, 0, u, v, 0., 0., .08)[0]
        overlap = [clouds[0], clouds[1]-.029*v, clouds[2]-.029*v]
        self.assertGreater(rank(overlap), rank([*overlap[:2], clouds[2]+.034*v]))
        for n in (3, 4, 5, 6, 7):
            centers = positions[np.arange(n)%3]
            grip = next(_cluster_candidates([p[None] for p in centers], centers, centers.mean(0)))
            self.assertIsNotNone(grip.scoop_radius_m)
            self.assertAlmostEqual(grip.grasp[2], .06+FROZEN[min(n, 6)].depth_m-.147)
        rows = _scoop(np.zeros((2, 12)), np.array([[0.]*5, [1.]*5]), .04, np.zeros(5))
        np.testing.assert_allclose(rows[:, 4:6], [[.01, 1.4], [.29, 1.66]])
        np.testing.assert_allclose(rows[:, 10:], [[.30, .93], [.53, 1.39]])
        spec, obs = self.task(TaskId.T5)
        targets = tuple(replace(self.target, handle_id=str(i), bbox_extents_m=(.03, .03, .02),
                                pose_world=Pose7D((.2+x, -.18+y, .16), (1, 0, 0, 0)))
                        for i, (x, y) in enumerate([(-.02, 0.), (.02, .02), (.02, -.02)]))
        spec = replace(spec, target_handles=tuple(o.handle_id for o in targets))
        chunks = plan_multi_grasp(spec, obs, targets)
        self.check_path(spec, chunks, .55)
        self.assertEqual(chunks[3].targets_rad[-1][7:], chunks[-1].targets_rad[-1][7:])

    def test_wall_preload_distal_and_pitch_correction(self):
        spec, obs = self.task(TaskId.T6)
        names = tuple(s+"_"+n for s in ("right", "left") for n in spec.joint_names)
        spec = replace(spec, robot_names=("right", "left"), joint_names=names,
                       joint_limits_rad=spec.joint_limits_rad*2, track=ObservationTrack.G1)
        states = tuple(JointState(side, names[19*i:19*i+19], (0.,)*19)
                       for i, side in enumerate(spec.robot_names))
        initial = Pose7D((.2, 0., .15), (1, 0, 0, 0))
        target = replace(self.target, pose_world=initial, bbox_extents_m=(.18, .24, .1))
        obs = replace(obs, robot_joints=states, objects=(target,), track=spec.track)
        chunks = plan_bimanual_grasp(spec, obs, target)
        lift = np.array(chunks[4].targets_rad)
        t = np.arange(1, len(lift)+1)/len(lift)
        for j, side in enumerate(spec.robot_names):
            chain = default_xarm7_xhand_chain(side)
            grasp, close = [forward_kinematics(chain, c.targets_rad[-1][19*j:19*j+7])[0]
                            for c in chunks[2:4]]
            self.assertAlmostEqual(abs(grasp[1]-close[1]), .057, places=4)
            support, _ = forward_kinematics(chain, lift[-1, 19*j:19*j+7])
            self.assertAlmostEqual(abs(grasp[1]-support[1]), .030, places=4)
            np.testing.assert_allclose(lift[:, 19*j+12], .8+.095*t**3*(10.-15.*t+6.*t**2))
        hold = replace(chunks[-1], targets_rad=(chunks[-1].targets_rad[-1],)*100, duration_s=5.)
        for rise, pitch, expected in ((0., .04, 0.), (0., .12, -.0576), (.08, .12, -.0744)):
            pose = Pose7D((.2, 0., .15+rise), tuple(matrix_to_quat_wxyz(euler_xyz_to_matrix(0, pitch, 0))))
            frame = replace(obs, objects=(replace(target, pose_world=pose),))
            updated = apply_bimanual_pitch_follow(spec, frame, initial, hold)
            if not expected:
                self.assertIs(updated, hold)
                continue
            short = replace(hold, targets_rad=hold.targets_rad[:2], duration_s=.1)
            self.assertIs(apply_bimanual_pitch_follow(spec, frame, initial, short), short)
            self.assertLessEqual(np.max(np.abs(np.diff(updated.targets_rad, axis=0))), .014)
            for j, side in enumerate(spec.robot_names):
                chain = default_xarm7_xhand_chain(side)
                before, after = [forward_kinematics(chain, c.targets_rad[-1][19*j:19*j+7])[1]
                                 for c in (hold, updated)]
                np.testing.assert_allclose(after @ before.T, euler_xyz_to_matrix(0, expected, 0),
                                           atol=.001)

    def test_confined_box_lift_clears_rim_and_cabinet_withdraws(self):
        spec, obs = self.task(TaskId.T7)
        box_fixtures = (
            ObjectGeometryView("fixture_0", pose_world=Pose7D((0.25, -0.18, 0.0075), (1, 0, 0, 0)),
                               role="fixture", bbox_extents_m=(0.30, 0.24, 0.015)),
            ObjectGeometryView("fixture_1", pose_world=Pose7D((0.10, -0.18, 0.125), (1, 0, 0, 0)),
                               role="fixture", bbox_extents_m=(0.015, 0.24, 0.22)),
        )
        box_spec = replace(
            spec,
            fixtures=box_fixtures,
            extraction_min_z_m=0.255,
            budget=ExecutionBudget(1320, 12, 30.0),
        )
        box_obs = replace(obs, remaining_budget=box_spec.budget)
        box_target = replace(self.target, pose_world=Pose7D((0.22, -0.18, 0.05), (1, 0, 0, 0)),
                             bbox_extents_m=(0.05, 0.05, 0.05))
        box_chunks = plan_confined_grasp(box_spec, box_obs, box_target, ())
        self.check_motion(box_spec, box_chunks)
        chain = default_xarm7_xhand_chain()
        grasp_z = forward_kinematics(chain, box_chunks[2].targets_rad[-1][:7])[0][2]
        lift_z = forward_kinematics(chain, box_chunks[4].targets_rad[-1][:7])[0][2]
        self.assertGreaterEqual(lift_z - grasp_z, 0.24)

        cab_fixtures = (
            ObjectGeometryView("fixture_0", pose_world=Pose7D((0.35, -0.18, 0.30), (1, 0, 0, 0)),
                               role="fixture", bbox_extents_m=(0.30, 0.40, 0.02)),
        )
        cab_spec = replace(
            spec,
            fixtures=cab_fixtures,
            extraction_aabb_m=((0.20, -0.35, 0.02), (0.50, 0.05, 0.29)),
            budget=ExecutionBudget(1320, 12, 30.0),
        )
        cab_obs = replace(obs, remaining_budget=cab_spec.budget)
        cab_target = replace(self.target, pose_world=Pose7D((0.28, -0.18, 0.12), (1, 0, 0, 0)),
                             bbox_extents_m=(0.06, 0.06, 0.06))
        cab_chunks = plan_confined_grasp(cab_spec, cab_obs, cab_target, ())
        self.check_motion(cab_spec, cab_chunks)
        grasp_x = forward_kinematics(chain, cab_chunks[2].targets_rad[-1][:7])[0][0]
        retract_x = forward_kinematics(chain, cab_chunks[4].targets_rad[-1][:7])[0][0]
        self.assertLess(retract_x, grasp_x - 0.14)

    def test_confined_full_arm_spheres_and_tabletop_base_z_clearance(self):
        from dg_contracts import KinematicJointSpec
        from skills._motion import arms_for
        from skills.confined_grasp import _min_robot_fixture_clearance, _robot_spheres_world

        arm_specs = [
            ("joint1", "world", "link1", (0, 0, .267), (0, 0, 0), (-6.283, 6.283)),
            ("joint2", "link1", "link2", (0, 0, 0), (-1.5708, 0, 0), (-2.059, 2.0944)),
            ("joint3", "link2", "link3", (0, -.293, 0), (1.5708, 0, 0), (-6.283, 6.283)),
            ("joint4", "link3", "link4", (.0525, 0, 0), (1.5708, 0, 0), (-.19198, 3.927)),
            ("joint5", "link4", "link5", (.0775, -.3425, 0), (1.5708, 0, 0), (-6.283, 6.283)),
            ("joint6", "link5", "link6", (0, 0, 0), (1.5708, 0, 0), (-1.69297, 3.14159)),
            ("joint7", "link6", "link7", (.076, .097, 0), (-1.5708, 0, 0), (-6.283, 6.283)),
        ]
        joints = [KinematicJointSpec(n, p, c, "revolute", xyz, rpy, (0, 0, 1), lim, 3.14)
                  for n, p, c, xyz, rpy, lim in arm_specs] + [
            KinematicJointSpec("m1", "link7", "br", "fixed", (-.0375, .0375, 0), (1.57, 0, 0)),
            KinematicJointSpec("m2", "br", "right_hand_link", "fixed", (.085, .07, .039), (1.57, 0, 1.571592654)),
            KinematicJointSpec("thumb_bend", "right_hand_link", "th0", "revolute", (.0095, .0228, .0305), (0, 0, 0), (0, 0, -1), (0, 1.832), 3.0),
            KinematicJointSpec("thumb_r1", "th0", "th1", "revolute", (.0083, .0286, -.0018), (0, .2618, -.0407), (1, 0, 0), (-.698, 1.57), 3.0),
            KinematicJointSpec("thumb_r2", "th1", "th2", "revolute", (0, .0553, 0), (0, 0, 0), (1, 0, 0), (0, 1.57), 3.0),
            KinematicJointSpec("th_tip", "th2", "right_hand_thumb_rota_tip", "fixed", (0, .0502, 0), (0, 0, 0)),
            KinematicJointSpec("mid1", "right_hand_link", "m1l", "revolute", (.0065, .004, .1082), (0, 0, 0), (0, 1, 0), (0, 1.919), 3.0),
            KinematicJointSpec("mid2", "m1l", "m2l", "revolute", (0, 0, .0558), (0, 0, 0), (0, 1, 0), (0, 1.919), 3.0),
            KinematicJointSpec("m_tip", "m2l", "right_hand_mid_tip", "fixed", (0, 0, .0422), (0, 0, 0)),
        ]
        active = [j for j in joints if j.joint_type != "fixed"]
        emb = EmbodimentPublicSpec(
            "xh_test", "right", Pose7D((0.0, 0.0, -0.10), (1, 0, 0, 0)),
            tuple(j.name for j in active), tuple(j.limits_rad for j in active),
            "right_hand_link", ("right_hand_thumb_rota_tip", "right_hand_mid_tip"), 7, len(active) - 7, tuple(joints),
        )
        budget = ExecutionBudget(1320, 12, 30.0)
        q0 = (-0.41499271, -0.72507228, -0.2062358, 0.82642338, -0.13518598, 1.54091101, -0.56547571) + (
            1.12, 0.42, 0.22, 0.19, 0.18,
        )
        cab_fx = (
            ObjectGeometryView("floor", pose_world=Pose7D((.67, 0, .01), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(.38, .48, .02)),
            ObjectGeometryView("roof", pose_world=Pose7D((.67, 0, .28), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(.38, .48, .02)),
            ObjectGeometryView("left", pose_world=Pose7D((.67, -.23, .145), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(.38, .02, .25)),
            ObjectGeometryView("right", pose_world=Pose7D((.67, .23, .145), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(.38, .02, .25)),
            ObjectGeometryView("back", pose_world=Pose7D((.85, 0, .145), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(.02, .44, .25)),
        )
        cab_t = ObjectGeometryView("obj", pose_world=Pose7D((.66, 0, .045), (1, 0, 0, 0)), bbox_extents_m=(.05, .05, .05))
        spec = TaskPublicSpec(
            TaskId.T7, "ep", ("obj",), (), (), ("right",), emb.joint_names, emb.joint_limits_rad,
            120.0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, (emb,),
            table_height_m=0.0, fixtures=cab_fx, extraction_aabb_m=((.48, -.22, .02), (.84, .22, .27)),
        )
        obs = ObservationFrame(0, 0.0, ObservationTrack.G1, "cpu", True, {},
                               (JointState("right", emb.joint_names, q0),), (cab_t,), (), budget)
        arm, = arms_for(spec, obs)
        pts, radii = _robot_spheres_world(arm, np.asarray(q0, dtype=float))
        self.assertGreaterEqual(float(radii.max()), 0.045)
        self.assertGreater(len(pts), 40)
        chunks = plan_confined_grasp(spec, obs, cab_t, ())
        self.check_motion(spec, chunks, q0)
        self.assertEqual(chunks[0].action_id, "0:stage")
        boxes = [(np.array(fx.pose_world.xyz_m) - np.array(fx.bbox_extents_m) / 2,
                  np.array(fx.pose_world.xyz_m) + np.array(fx.bbox_extents_m) / 2) for fx in cab_fx]
        for ch in chunks:
            for row in ch.targets_rad:
                self.assertGreaterEqual(_min_robot_fixture_clearance(arm, np.asarray(row, dtype=float), boxes), 0.002)

    def test_confined_exact_spheres_and_inter_chunk_midpoint_check(self):
        from dg_contracts import ActionChunk, KinematicJointSpec
        from skills._motion import arms_for
        from skills.confined_grasp import _trajectory_clears_fixtures

        joints = (
            KinematicJointSpec("j1", "world", "link1", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-3.14, 3.14), 3.14),
            KinematicJointSpec("m1", "link1", "palm", "fixed", (0.4, 0.0, 0.0), (0.0, 0.0, 0.0)),
            KinematicJointSpec("f1", "palm", "tip", "revolute", (0.05, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.5), 3.0),
        )
        emb = EmbodimentPublicSpec(
            "tiny", "right", Pose7D((0.0, 0.0, 0.0), (1, 0, 0, 0)),
            ("j1", "f1"), ((-3.14, 3.14), (0.0, 1.5)), "palm", ("tip",), 1, 1,
            kinematic_joints=joints,
            link_collision_spheres=(("palm", (0.0, 0.0, 0.0), 0.02),),
        )
        budget = ExecutionBudget(100, 10, 10.0)
        pillar = ObjectGeometryView("pillar", pose_world=Pose7D((0.40, 0.0, 0.0), (1, 0, 0, 0)), role="fixture", bbox_extents_m=(0.04, 0.04, 0.2))
        target = ObjectGeometryView("obj", pose_world=Pose7D((0.4, 0.2, 0.0), (1, 0, 0, 0)), bbox_extents_m=(0.04, 0.04, 0.04))
        spec = TaskPublicSpec(
            TaskId.T7, "ep", ("obj",), (), (), ("right",), emb.joint_names, emb.joint_limits_rad,
            20.0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, (emb,), fixtures=(pillar,),
        )
        obs = ObservationFrame(0, 0.0, ObservationTrack.G1, "cpu", True, {},
                               (JointState("right", emb.joint_names, (-0.3, 0.0)),), (target,), (), budget)
        arm, = arms_for(spec, obs)
        exact = replace(arm, link_collision_spheres=(("world", (0., 0., 0.), .2),
                                                     ("tip", (.01, 0., 0.), .006)))
        points, radii = exact.collision_spheres(np.array([1.]))
        np.testing.assert_allclose(points, [[.05 + .01 * np.cos(1.), 0., -.01 * np.sin(1.)]], atol=1e-10)
        np.testing.assert_allclose(radii, [.006])
        c1 = ActionChunk("0:a", 0, ((-0.3, 0.0),), 0.05, ("right",), emb.joint_names)
        c2 = ActionChunk("0:b", 0, ((0.3, 0.0),), 0.05, ("right",), emb.joint_names)
        self.assertFalse(_trajectory_clears_fixtures(arm, (c1, c2), (pillar,), margin_m=0.001))

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import kinematic_tree_from_embodiment, trajectory_link_frames
from skills import CloudAttempt, CloudFrame, make_cloud_attempt, make_cloud_candidate
from skills.cloud_candidates import _CANDIDATES
from skills.cloud_recovery import _cabinet_return, _clear_return, _reverse
from skills.opc_t7_in_cabinet_shadow import _clearance, _spheres
from test_opc_t7_in_cabinet_wuji import _arm_hand, _frame


def _body(fingers: int = 1) -> EmbodimentPublicSpec:
    names = ("arm", *(f"finger{i}" for i in range(fingers)))
    origin = (0., 0., 0.)
    edges = tuple(KinematicJointSpec(name, "base", name, "revolute", origin, origin,
                                     velocity_limit_rad_s=.6 if name == "arm" else 1.2) for name in names)
    return EmbodimentPublicSpec("hand", "right", Pose7D(origin, (1., 0., 0., 0.)),
                                 names, ((-1., 1.),) * len(names), "palm", ("tip",), 1, fingers, edges)


class TestCloudRecovery(unittest.TestCase):
    def setUp(self) -> None:
        self.body = _body()
        self.dual = (self.body, replace(self.body, side="left"))
        self.cloud = np.random.default_rng(2).uniform(-.02, .02, (64, 3))
        self.up = self.cloud + (0., 0., .13)
        self.q = np.zeros(2)
        self.plans: list[list[int]] = []
        self.starts: list[CloudFrame] = []

    def _build(self, bodies):
        ticks = []
        self.plans.append(ticks)

        def plan(frame: CloudFrame) -> np.ndarray:
            ticks.append(frame.tick)
            if frame.tick == 0:
                self.starts.append(frame)
            if frame.tick == 480:
                return np.tile([-.9, -.9], len(bodies))
            reach = .3 if frame.tick < 240 else .55
            close = .6 if frame.tick >= 150 else 0.
            return np.tile([reach, close], len(bodies))

        return plan

    def _candidate(self, task: str = "T3") -> CloudAttempt:
        with patch.dict(_CANDIDATES, {(task, "xhand"): self._build}):
            both = task == "T6"
            return make_cloud_candidate(task, "xhand", self.dual if both else (self.body,),
                                        max_ticks=1320 if both else 3600)

    def _carrier(self, spread_m: float = .07) -> CloudAttempt:
        arm, finger = self.body.kinematic_joints
        edges = (replace(arm, child="palm", axis=(0., 1., 0.)),
                 replace(finger, parent="palm", child="tip", origin_xyz_m=(.2, 0., 0.)))
        spheres = (("palm", (.12, 0., 0.), .012), ("tip", (0., 0., 0.), .01))
        bodies = tuple(replace(self.body, side=side, kinematic_joints=edges, link_collision_spheres=spheres,
                               base_pose_world=Pose7D((0., y, .24), (1., 0., 0., 0.)))
                       for side, y in (("right", -spread_m), ("left", spread_m)))

        def build(calibration):
            def plan(frame: CloudFrame) -> np.ndarray:
                if frame.tick == 0:
                    self.starts.append(frame)
                return np.tile([.9 if frame.tick < 220 else .35, .6 if frame.tick >= 150 else 0.], 2)

            return plan

        with patch.dict(_CANDIDATES, {("T6", "xhand"): build}):
            return make_cloud_candidate("T6", "xhand", bodies, max_ticks=1320)

    def _wuji_miss(self, height_scale: float, *, guard: bool = False,
                   delayed_pinch: bool = False) -> tuple[CloudAttempt, CloudFrame]:
        body = _arm_hand()
        spheres = tuple((joint.child, (0., 0., 0.), .02) for joint in body.kinematic_joints[:body.arm_dof])
        if guard:
            adapter = KinematicJointSpec("adapter", body.kinematic_joints[5].child, "guard", "fixed",
                                         (.05, .08, .02), (0., 0., 0.))
            body = replace(body, kinematic_joints=(*body.kinematic_joints, adapter))
            spheres += (("guard", (0., 0., 0.), .01),)
        body = replace(body, link_collision_spheres=spheres)
        first = _frame()
        target = first.targets_m[0] * [1., 1., height_scale]
        attempt = make_cloud_candidate("T7_in_cabinet", "wuji", (body,), max_ticks=3600)
        q = first.q_rad
        history = []
        for tick in range(480):
            q = attempt.step(tick, target, first.environment_m, q)
            if delayed_pinch:
                history.append(q)
                q = history[min(350, max(0, tick + 1 - 12))]
        return attempt, replace(first, tick=480, q_rad=q, targets_m=(target,))

    def test_wuji_pinch_waits_for_measured_pad_clearance_before_moving_the_arm(self) -> None:
        attempt, frame = self._wuji_miss(1.4, delayed_pinch=True)
        model = attempt._plan.extraction.model
        raised = attempt._path[-1]
        xyz, radii = _spheres(model, np.stack((frame.q_rad, raised)))[:2]
        delta = xyz - np.clip(xyz, model.low, model.high)
        measured_gap_m, commanded_gap_m = (np.linalg.norm(delta, axis=2) - radii).min(axis=1)
        self.assertLess(measured_gap_m, 0.)
        self.assertGreater(commanded_gap_m, .005)
        self.assertTrue(np.all(np.abs(raised - frame.q_rad) < attempt._tracking_rad))
        for tick in range(480, 485):
            q = attempt.step(tick, frame.targets_m, frame.environment_m, frame.q_rad)
            np.testing.assert_array_equal(q, raised)
        q = attempt.step(485, frame.targets_m, frame.environment_m, raised)
        self.assertTrue(np.any(q[:model.n] != raised[:model.n]))
        self.assertTrue(np.all(np.abs(q - raised) <= model.rate + 1e-9))

    def test_wuji_checks_fixed_guard_branch_on_a_moving_arm_before_taking_a_shortcut(self) -> None:
        attempt, frame = self._wuji_miss(1.4, guard=True)
        plan, path = attempt._plan, attempt._path
        body = plan.body
        tree = kinematic_tree_from_embodiment(body)

        def guard_m(rows: np.ndarray) -> np.ndarray:
            return trajectory_link_frames(body, tree, rows)["guard"][:, :3, 3]

        direct = _cabinet_return(plan, path, frame, attempt._step_rad, 2000)
        self.assertIsNotNone(direct)
        point_m = guard_m(direct)[11]
        original = _reverse(path, attempt._step_rad)
        self.assertGreater(np.linalg.norm(guard_m(original) - point_m, axis=1).min() - .01, .04)
        scene = np.vstack((frame.environment_m, point_m))
        attempt.step(480, frame.targets_m, scene, frame.q_rad)
        retreat = attempt._retreat
        self.assertIsNotNone(retreat)
        self.assertLess(len(retreat), len(original))
        self.assertGreaterEqual(np.linalg.norm(guard_m(retreat) - point_m, axis=1).min() - .01, .004)

    def test_wuji_waits_for_measured_thumb_release_then_resumes_or_holds_if_jammed(self) -> None:
        for freed in (520, None):
            attempt, frame = self._wuji_miss(1.)
            motion = attempt._plan.extraction
            model = motion.model
            initial = frame.q_rad
            thumb = slice(model.n, model.n + 4)
            fraction = np.ones_like(initial)
            fraction[thumb] = np.maximum(.1, 1. - .24 / np.abs(motion.seat[thumb] - initial[thumb]))
            measured = initial
            for tick in range(480, 700):
                q = attempt.step(tick, frame.targets_m, frame.environment_m, measured)
                if np.any(q[:model.n] != initial[:model.n]):
                    self.assertEqual(tick, freed)
                    xyz, radii = _spheres(model, measured[None])[:2]
                    delta = xyz - np.clip(xyz, model.low, model.high)
                    self.assertGreaterEqual((np.linalg.norm(delta, axis=2) - radii).min(), .005)
                    break
                if tick >= 514:
                    np.testing.assert_allclose(q[model.n:], motion.seat[model.n:])
                if attempt.finished:
                    break
                measured = q if tick + 1 == freed else initial + fraction * (q - initial)
            self.assertEqual(tick, freed if freed else 663)
            self.assertEqual(attempt.finished, freed is None)

    def test_wuji_rejects_out_of_range_opening_before_interpolation(self) -> None:
        attempt, frame = self._wuji_miss(1.)
        plan = attempt._plan
        motion = plan.extraction
        for value in (np.nan, motion.model.limits[-1, 1] + .01):
            motion.seat[-1] = value
            self.assertIsNone(_cabinet_return(plan, attempt._path, frame, attempt._step_rad, 2000))

    def test_wuji_wrap_opens_before_moving_and_pinch_skips_the_missed_descent(self) -> None:
        for scale in (1., 1.4):
            attempt, frame = self._wuji_miss(scale)
            motion = attempt._plan.extraction
            model = motion.model
            home = attempt._path[0]
            original = _reverse(attempt._path, model.rate)
            rows = [frame.q_rad]
            for tick in range(480, 1000):
                reference = attempt.step(tick, frame.targets_m, frame.environment_m, rows[-1])
                if attempt._plan.retry:
                    break
                rows.append(reference)
            self.assertEqual(attempt._plan.retry, 1)
            returned = np.stack(rows)
            np.testing.assert_allclose(returned[-13:], np.tile(home, (13, 1)))
            self.assertTrue(np.all(np.abs(np.diff(returned, axis=0)) <= model.rate + 1e-9))
            self.assertGreaterEqual(_clearance(model, returned).min(), .004)
            moving = np.flatnonzero(np.any(returned[:, :model.n] != frame.q_rad[:model.n], axis=1))[0]
            if scale == 1.:
                self.assertGreater(moving, 1)
                np.testing.assert_allclose(returned[moving - 1, model.n:], motion.seat[model.n:])
            else:
                self.assertLess(len(returned), len(original))
            for path, shortcut in ((original, False), (returned[moving:], True)):
                centers, radii = _spheres(model, path)[:2]
                delta = centers - np.clip(centers, model.low, model.high)
                clearance = np.linalg.norm(delta, axis=-1) - radii
                if shortcut:
                    self.assertGreaterEqual(clearance.min(), .005)
                else:
                    self.assertLess(clearance.min(), 0.)

    def test_wuji_shortcut_rejects_obstructed_arm_or_insufficient_time_and_stops_on_motion(self) -> None:
        attempt, frame = self._wuji_miss(1.4)
        plan, path = attempt._plan, attempt._path
        model = plan.extraction.model
        self.assertIsNone(_cabinet_return(plan, path, frame, model.rate, 1))
        wrist = _spheres(model, path[0][None])[0][0, model.n - 1]
        blocked = replace(frame, environment_m=np.vstack((frame.environment_m, wrist)))
        self.assertIsNone(_cabinet_return(plan, path, blocked, model.rate, 2000))
        q = frame.q_rad
        for tick in range(480, 700):
            target = frame.targets_m[0] + ([.01, 0., 0.] if tick >= 490 else np.zeros(3))
            previous = q
            q = attempt.step(tick, target, frame.environment_m, previous)
            if tick >= 490:
                np.testing.assert_array_equal(q, previous)
            if attempt.finished:
                break
        self.assertEqual((tick, attempt._plan.retry), (610, 0))

    def test_cabinet_shortcut_does_not_change_other_hand_candidates(self) -> None:
        attempt = self._candidate("T7_in_cabinet")
        q = self.q
        for tick in range(480):
            q = attempt.step(tick, self.cloud, self.cloud, q)
        expected = _reverse(attempt._path, attempt._step_rad)
        for tick, row in enumerate(expected, 480):
            q = attempt.step(tick, self.cloud, self.cloud, q)
            np.testing.assert_array_equal(q, row)

    def test_empty_bilateral_return_keeps_both_hands_above_the_carrier(self) -> None:
        attempt = self._carrier()
        carrier = self.cloud * (1., 5., 1.) + (.125, 0., .083)
        rows = [np.zeros(4)]
        for tick in range(1321):
            points = carrier if tick < 980 else carrier + (0., 0., .14)
            q = attempt.step(tick, points, self.cloud, rows[-1])
            if attempt.finished:
                break
            rows.append(q)
        self.assertTrue(attempt.finished)
        self.assertEqual(len(self.starts), 2)
        trace = np.array(rows)
        returning = trace[480:tick - 480 + 1]
        np.testing.assert_allclose(returning[0], [.35, .6, .35, .6])
        np.testing.assert_allclose(returning[-1], np.zeros(4))
        self.assertTrue(np.all(np.diff(returning, axis=0) <= 1e-9))
        tip_z_m = .24 - .2 * np.sin(returning[:, ::2])
        self.assertGreater(tip_z_m.min() - .01, carrier[:, 2].max() + .025)
        self.assertTrue(np.all(np.max(abs(np.diff(trace, axis=0)), axis=0) * 120.
                               <= np.tile([.6, 1.2], 2) + 1e-9))

    def test_mounted_support_contact_keeps_descendant_and_opposite_arm_clearance_checks(self) -> None:
        arm, finger = self.body.kinematic_joints
        zero = (0., 0., 0.)
        fixed = KinematicJointSpec("flange", "pedestal", "adapter", "fixed", zero, zero)
        edges = (replace(fixed, name="anchor", parent="adapter", child="shoulder"),
                 fixed, replace(arm, parent="shoulder", child="palm"),
                 replace(finger, parent="palm", child="tip", origin_xyz_m=(.2, 0., 0.)),
                 replace(fixed, name="bracket", parent="palm", child="guard", origin_xyz_m=(.1, 0., 0.)))
        spheres = (("pedestal", zero, .01), ("shoulder", (.03, 0., 0.), .01),
                   ("guard", zero, .01), ("tip", zero, .01))
        bodies = tuple(replace(self.body, side=side, kinematic_joints=edges, link_collision_spheres=spheres,
                               base_pose_world=Pose7D((0., y, .25), (1., 0., 0., 0.)))
                       for side, y in (("right", -.2), ("left", .2)))
        mount = self.cloud * .01 + (0., -.2, .25)
        scene = np.vstack((mount, mount + (.03, 0., 0.)))
        frame = CloudFrame(480, (self.cloud,), scene, np.zeros(4))
        path = np.linspace(frame.q_rad, [.4, .1, .4, .1], 90)
        self.assertTrue(_clear_return(bodies, path, frame))
        obstruction = mount + (.1, 0., 0.)
        blocked = replace(frame, environment_m=np.vstack((scene, obstruction)))
        self.assertFalse(_clear_return(bodies, path, blocked))
        self.assertFalse(_clear_return(bodies, np.zeros_like(path), blocked))
        self.assertFalse(_clear_return(bodies, path, replace(frame, targets_m=(mount,))))
        other = replace(bodies[1], link_collision_spheres=(("pedestal", (.2, -.4, 0.), .01),))
        self.assertFalse(_clear_return((bodies[0], other), path, frame))

    def test_bilateral_return_stops_when_carrier_obstacle_or_other_hand_blocks_it(self) -> None:
        for reason in ("carrier", "obstacle", "opposite", "measured"):
            with self.subTest(reason=reason):
                self.starts.clear()
                attempt = self._carrier(.01 if reason == "opposite" else .07)
                carrier = self.cloud * (1., 5., 1.) + (.125, 0., .083)
                if reason == "carrier":
                    carrier = self.cloud * (1., 5., 1.) + (.19, 0., .17)
                obstacle = self.cloud
                if reason == "obstacle":
                    obstacle = self.cloud * .1 + (.198, -.07, .21)
                if reason == "measured":
                    obstacle = self.cloud * .1 + (.17, -.07, .13)
                q = np.zeros(4)
                for tick in range(481):
                    if reason == "measured" and tick == 480:
                        q = q + (.11, 0., 0., 0.)
                    q = attempt.step(tick, carrier, obstacle, q)
                self.assertTrue(attempt.finished)
                self.assertEqual(len(self.starts), 1)
                np.testing.assert_allclose(q, [.35, .6, .35, .6])

    def test_bilateral_return_still_protects_a_partial_lift_and_a_late_jam(self) -> None:
        for cause in ("partial", "jam", "motion"):
            with self.subTest(cause=cause):
                self.starts.clear()
                attempt = self._carrier()
                carrier = self.cloud * (1., 5., 1.) + (.125, 0., .083)
                q = np.zeros(4)
                for tick in range(720):
                    measured = q.copy()
                    if cause == "jam" and tick >= 490:
                        measured[0] = .35
                    points = carrier
                    if cause == "partial" and tick >= 350:
                        points = carrier + (0., 0., .035)
                    if cause == "motion" and tick >= 490:
                        points = carrier + (.01, 0., 0.)
                    previous = q
                    q = attempt.step(tick, points, self.cloud, measured)
                    if cause == "partial" and tick >= 480 or cause == "motion" and tick >= 490:
                        np.testing.assert_array_equal(q, previous)
                    if attempt.finished:
                        break
                self.assertTrue(attempt.finished)
                self.assertEqual(len(self.starts), 1)
                self.assertGreater(q[0], .29)

    def test_custom_controller_observes_every_global_tick_including_terminal(self) -> None:
        calls = []

        def echo(frame: CloudFrame) -> np.ndarray:
            calls.append(frame.tick)
            return frame.q_rad

        attempt = CloudAttempt("T3", (self.body,), echo, max_ticks=3600)
        with self.assertRaises(AttributeError):
            attempt.finished = True
        for tick in range(3601):
            self.assertFalse(attempt.finished)
            attempt.step(tick, self.cloud, self.cloud, self.q)
        self.assertTrue(attempt.finished)
        self.assertEqual(calls, list(range(3601)))
        with self.assertRaises(ValueError):
            attempt.step(3601, self.cloud, self.cloud, self.q)

    def test_only_the_versioned_task_budgets_are_accepted(self) -> None:
        for task in ("T1", "T3", "T5", "T6", "T7_in_box", "T7_in_cabinet"):
            for budget in (False, 480., 479, 481, 480, 1320, 3600):
                bodies = self.dual if task == "T6" else (self.body,)
                full = {"T1": 480, "T6": 1320}.get(task, 3600)
                if type(budget) is int and budget in (480, full):
                    CloudAttempt(task, bodies, lambda f: f.q_rad, max_ticks=budget)
                else:
                    with self.subTest(task=task, budget=budget), self.assertRaises(ValueError):
                        CloudAttempt(task, bodies, lambda f: f.q_rad, max_ticks=budget)

    def test_default_factory_keeps_original_commands_and_terminal_observation(self) -> None:
        with patch.dict(_CANDIDATES, {("T3", "xhand"): self._build}):
            attempt = make_cloud_candidate("T3", "xhand", (self.body,))
        for tick in range(481):
            reference = attempt.step(tick, self.cloud, self.cloud, self.q)
            if tick == 0:
                np.testing.assert_array_equal(reference, [.3, 0.])
        self.assertTrue(attempt.finished)
        np.testing.assert_array_equal(reference, [-.9, -.9])
        self.assertEqual(self.plans, [list(range(481))])

    def test_stable_lift_of_both_targets_finishes_at_first_hold(self) -> None:
        attempt = self._candidate("T5")
        q = self.q
        for tick in range(481):
            p = self.up if tick >= 360 else self.cloud
            q = attempt.step(tick, (p[::-1], p + (.1, 0., 0.)), self.cloud, q)
            self.assertEqual(attempt.finished, tick == 480)
        np.testing.assert_allclose(q, [.55, .6])
        with self.assertRaises(ValueError):
            attempt.step(481, (p, p), self.cloud, q)

    def test_late_lift_needs_a_full_second_of_stable_observations(self) -> None:
        attempt = self._candidate()
        q = self.q
        for tick in range(571):
            q = attempt.step(tick, self.up if tick >= 450 else self.cloud, self.cloud, q)
            self.assertEqual(attempt.finished, tick == 570)
        self.assertEqual(self.plans, [list(range(481))])

    def test_single_loaded_mask_keeps_grasp_closed_until_a_drop_settles(self) -> None:
        attempt = self._candidate("T5")
        q = self.q
        for tick in range(901):
            p = self.up if 340 <= tick < 505 else self.cloud
            q = attempt.step(tick, (self.cloud, p), self.cloud, q)
            if 480 <= tick < 515:
                np.testing.assert_allclose(q, [.55, .6])
                self.assertFalse(attempt.finished)
        self.assertEqual(len(self.starts), 2)

    def test_bimanual_retry_retraces_motion_and_uses_current_frame_within_eleven_seconds(self) -> None:
        attempt = self._candidate("T6")
        q = np.zeros(4)
        rows = [q]
        fresh = self.cloud + (.03, .01, 0.)
        for tick in range(1321):
            measured = q + .001 if tick > 480 else q
            p = self.cloud if tick < 480 else fresh
            if len(self.starts) == 2 and len(self.plans[-1]) >= 340:
                p = fresh + (0., 0., .14)
            q = attempt.step(tick, p, self.cloud + tick * .0001, measured)
            if attempt.finished:
                break
            rows.append(q)
        self.assertTrue(attempt.finished)
        self.assertEqual(self.plans, [list(range(481))] * 2)
        start = tick - 480
        self.assertGreater(start, 480)
        np.testing.assert_allclose(self.starts[1].targets_m[0], fresh)
        np.testing.assert_allclose(self.starts[1].environment_m, self.cloud + start * .0001)
        np.testing.assert_allclose(self.starts[1].q_rad, np.full(4, .001))
        trace = np.array(rows)
        self.assertTrue(np.all(np.max(abs(np.diff(trace, axis=0)), axis=0) * 120.
                               <= np.tile([.6, 1.2], 2) + 1e-9))
        np.testing.assert_allclose(trace[480:start, 0], trace[480:start, 2])
        releasing = trace[480:start][(trace[480:start, 1] > .05) & (trace[480:start, 1] < .55)]
        self.assertGreater(len(releasing), 20)
        np.testing.assert_allclose(releasing[:, 0], .3)
        np.testing.assert_allclose(trace[-121:], np.tile([.55, .6], (121, 2)))

    def test_motion_of_a_target_during_recovery_stops_the_retreat(self) -> None:
        attempt = self._candidate()
        q = self.q
        for tick in range(650):
            before = q
            q = attempt.step(tick, self.up if tick >= 490 else self.cloud, self.cloud, q)
            if tick >= 490:
                np.testing.assert_array_equal(q, before)
            if attempt.finished:
                break
        self.assertEqual(tick, 610)
        self.assertEqual(len(self.starts), 1)

    def test_blocked_joint_aborts_retreat_with_a_full_stationary_hold(self) -> None:
        attempt = self._candidate()
        q = self.q
        for tick in range(700):
            before = q
            measured = self.q if tick >= 485 else q
            q = attempt.step(tick, self.cloud, self.cloud, measured)
            if tick >= 485:
                np.testing.assert_array_equal(q, before)
            if attempt.finished:
                break
        self.assertTrue(attempt.finished)
        self.assertGreaterEqual(tick, 605)
        self.assertEqual(len(self.starts), 1)

    def test_repeated_misses_start_only_full_plans_with_time_for_the_last_hold(self) -> None:
        attempt = self._candidate()
        rows = [self.q]
        for tick in range(3601):
            q = attempt.step(tick, self.cloud, self.cloud, rows[-1])
            if attempt.finished:
                break
            rows.append(q)
        self.assertTrue(attempt.finished)
        self.assertGreater(len(self.starts), 2)
        self.assertEqual(self.plans, [list(range(481))] * len(self.starts))
        np.testing.assert_allclose(rows[-121:], np.tile([.55, .6], (121, 1)))

    def test_infeasible_stationary_plan_retries_only_after_a_scene_change(self) -> None:
        for change in ("reordered", "target", "obstacle"):
            starts = []

            def build(bodies):
                def plan(frame: CloudFrame) -> np.ndarray:
                    if frame.tick == 0:
                        starts.append(frame)
                    if len(starts) == 1:
                        return self.q
                    return np.array([.25, .5])

                return plan

            with self.subTest(change=change), patch.dict(_CANDIDATES, {("T3", "xhand"): build}):
                attempt = make_cloud_candidate("T3", "xhand", (self.body,), max_ticks=3600)
                q = self.q
                for tick in range(1001):
                    points = np.roll(self.cloud, tick, axis=0)
                    shifted = points + (.04, 0., 0.) if tick >= 240 else points
                    target = shifted if change == "target" else points
                    obstacle = shifted if change == "obstacle" else points
                    if len(starts) > 1 and tick >= 800:
                        target = target + (0., 0., .13)
                    q = attempt.step(tick, target, obstacle, q)
                    if attempt.finished:
                        break
                self.assertTrue(attempt.finished)
                if change == "reordered":
                    self.assertEqual((tick, len(starts)), (480, 1))
                else:
                    self.assertEqual(len(starts), 2)
                    np.testing.assert_allclose(q, [.25, .5])

    def test_late_recovery_remains_possible_after_multiple_grounded_misses(self) -> None:
        attempt = self._candidate()
        q = self.q
        for tick in range(3601):
            target = self.up if tick >= 2900 else self.cloud
            q = attempt.step(tick, target, self.cloud, q)
            if attempt.finished:
                break
        self.assertTrue(attempt.finished)
        self.assertGreaterEqual(tick, 3020)
        self.assertGreaterEqual(len(self.starts), 4)
        self.assertEqual(self.plans[-1], list(range(481)))

    def test_jammed_arm_limits_further_pull_and_allows_recovery_if_freed(self) -> None:
        for jam_ends in (510, 3601):
            with self.subTest(jam_ends=jam_ends):
                self.starts.clear()
                attempt = self._candidate()
                q = self.q
                for tick in range(1300):
                    measured = q.copy()
                    if 490 <= tick < jam_ends:
                        measured[0] = .5
                    target = self.up if len(self.starts) > 1 and tick >= 1000 else self.cloud
                    q = attempt.step(tick, target, self.cloud, measured)
                    if 490 <= tick < jam_ends:
                        self.assertGreater(q[0], .44)
                    if attempt.finished:
                        break
                self.assertTrue(attempt.finished)
                self.assertEqual(len(self.starts), 2 if jam_ends == 510 else 1)

    def test_retreat_arrests_outward_motion_near_a_joint_limit(self) -> None:
        def build(bodies):
            return lambda frame: np.array([.98, .2])

        with patch.dict(_CANDIDATES, {("T3", "xhand"): build}):
            attempt = make_cloud_candidate("T3", "xhand", (self.body,), max_ticks=3600)
        q = self.q
        measured = q
        for tick in range(680):
            previous = q
            q = attempt.step(tick, self.cloud, self.cloud, measured)
            if attempt.finished:
                break
            if tick < 480:
                measured = q
            elif q[0] < previous[0]:
                measured = measured + (.004, 0.)
        self.assertTrue(attempt.finished)
        self.assertLess(measured[0], 1.)
        self.assertGreaterEqual(tick, 600)

    def test_shared_planner_rebuilds_feedback_and_geometry_from_live_observations(self) -> None:
        starts = []

        def plan(task, bodies, frame):
            starts.append(frame)
            path = np.linspace(frame.q_rad, np.full(13, .2), 61)[1:]
            return [SimpleNamespace(action_id="0:reach", targets_rad=path)]

        with patch("skills.cloud_grasp._plan", plan), patch("skills.cloud_grasp.XHand") as feedback:
            feedback.return_value.adjust.side_effect = lambda frame, row, phase: row
            attempt = make_cloud_attempt("T3", "xhand", (_body(12),), max_ticks=3600)
            q = np.zeros(13)
            for tick in range(1201):
                p = self.up if tick >= 850 else self.cloud
                q = attempt.step(tick, p, self.cloud + tick * .0001, q)
                if attempt.finished:
                    break
        self.assertTrue(attempt.finished)
        self.assertEqual(feedback.call_count, 2)
        self.assertEqual([f.tick for f in starts], [0, 0])
        self.assertGreater(starts[1].environment_m[0, 0] - starts[0].environment_m[0, 0], .048)

    def test_invalid_post_grasp_frame_permanently_closes_the_stream(self) -> None:
        attempt = self._candidate()
        q = self.q
        for tick in range(481):
            q = attempt.step(tick, self.cloud, self.cloud, q)
        for cloud in (self.cloud[:31], self.cloud):
            with self.assertRaises(ValueError):
                attempt.step(481, cloud, self.cloud, q)

    def test_retry_hook_precedes_only_fresh_local_plans_and_resets_each_episode(self) -> None:
        events = []
        build = self._build

        class Candidate:
            def __init__(self, bodies):
                self.control = build(bodies)
                events.append([])

            def begin_retry(self, index: int) -> None:
                events[-1].append(("retry", index))

            def __call__(self, frame: CloudFrame) -> np.ndarray:
                events[-1].append(("step", frame.tick))
                return self.control(frame)

        for task in ("T3", "T6"):
            events.clear()
            bodies = self.dual if task == "T6" else (self.body,)
            budget = 1320 if task == "T6" else 3600
            with patch.dict(_CANDIDATES, {(task, "xhand"): Candidate}):
                attempt = make_cloud_candidate(task, "xhand", bodies, max_ticks=budget)
            rows = [np.zeros(2 * len(bodies))]
            for tick in range(budget + 1):
                count = len(events)
                q = attempt.step(tick, self.cloud, self.cloud, rows[-1])
                if len(events) != count:
                    np.testing.assert_array_equal(rows[-12:], np.zeros((12, len(q))))
                    self.assertEqual(events[-1], [("retry", count), ("step", 0)])
                if attempt.finished:
                    break
                rows.append(q)
            self.assertTrue(attempt.finished)
            self.assertGreaterEqual(len(events), 2 if task == "T6" else 3)
            for index, plan_events in enumerate(events):
                prefix = [("retry", index)] if index else []
                self.assertEqual(plan_events, prefix + [("step", i) for i in range(481)])

    def test_optional_hook_preserves_first_attempt_and_aborted_retreat(self) -> None:
        def build(bodies):
            controller = self._build(bodies)
            controller.begin_retry = lambda index: self.fail("unexpected retry during abort")
            return controller

        with patch.dict(_CANDIDATES, {("T3", "xhand"): build}):
            hooked = make_cloud_candidate("T3", "xhand", (self.body,), max_ticks=3600)
        plain = self._candidate()
        q = self.q
        for tick in range(650):
            target = self.up if tick >= 490 else self.cloud
            expected = plain.step(tick, target, self.cloud, q)
            q = hooked.step(tick, target, self.cloud, q)
            np.testing.assert_array_equal(q, expected)
            self.assertEqual(hooked.finished, plain.finished)
            if hooked.finished:
                break
        self.assertEqual(tick, 610)
        self.assertEqual(self.plans, [list(range(481))] * 2)

    def test_bad_retry_hook_poisons_episode_before_the_replanned_action(self) -> None:
        def fail(index: int) -> None:
            raise RuntimeError("could not prepare retry")

        for hook, error in ((None, TypeError), (lambda: None, TypeError), (lambda i: False, TypeError),
                            (fail, RuntimeError)):
            def build(bodies):
                controller = self._build(bodies)
                controller.begin_retry = hook
                return controller

            with self.subTest(hook=hook), patch.dict(_CANDIDATES, {("T3", "xhand"): build}):
                self.plans.clear()
                attempt = make_cloud_candidate("T3", "xhand", (self.body,), max_ticks=3600)
                q = self.q
                with self.assertRaises(error):
                    for tick in range(900):
                        q = attempt.step(tick, self.cloud, self.cloud, q)
                self.assertEqual(self.plans, [list(range(481)), []])
                for invalid in (tick, tick + 1):
                    with self.assertRaises(ValueError):
                        attempt.step(invalid, self.cloud, self.cloud, q)

import unittest
from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from skills import CloudAttempt, make_cloud_candidate
from skills.opc_t7_in_cabinet_xhand import (
    Candidate, _LoadProbe, _limit_pressure, _limits, _pad_gap, _schedule, _section, _shelf, _side_sites,
    _capture_sites, _capture_step, _low_grasp, _pinch_reachable, _support_step, _synchronize,
)


def _body() -> EmbodimentPublicSpec:
    edges = []
    tips = []
    spheres = []
    x, y, z = (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)
    zero = (0., 0., 0.)

    def add(parent, child, origin, axis, limits=(-3., 3.), rpy=zero):
        edges.append(KinematicJointSpec(child, parent, child, "revolute" if axis else "fixed",
                                        origin, rpy, axis or z, limits if axis else None))

    add("base", "a", (0., 0., .24), z)
    add("a", "b", zero, y)
    add("b", "c", (.27, 0., 0.), x)
    add("c", "d", zero, y)
    add("d", "e", (.25, 0., 0.), x)
    add("e", "f", zero, y)
    add("f", "wrist", zero, z)
    add("wrist", "palm", (.052, 0., 0.), None, rpy=(0., np.pi / 2., 0.))
    spheres.extend([("e", zero, .037), ("palm", (0., 0., .028), .032)])
    for i in range(5):
        thumb = i == 0
        name = "finger" + str(i)
        first = (.038, -.023, .035) if thumb else (0., .02 * i - .05, .072)
        parent = "palm"
        if i < 2:
            add(parent, name, first, z if thumb else x, (0., 1.57) if thumb else (-.3, .3))
            parent, first = name, zero
        bend = (0., -1., 0.) if thumb else y
        add(parent, name + "base", first, bend, (0., 1.5))
        add(name + "base", name + "mid", (0., 0., .045), bend, (0., 1.5))
        add(name + "mid", name + "tip", (0., 0., .037), None)
        tips.append(name + "tip")
        spheres.append((name + "mid", (0., 0., .012), .009))
    active = [edge for edge in edges if edge.joint_type != "fixed"]
    return EmbodimentPublicSpec("synthetic", "right", Pose7D(zero, (1., 0., 0., 0.)),
                                tuple(e.name for e in active), tuple(e.limits_rad for e in active),
                                "palm", tuple(tips), 7, 12, tuple(edges), tuple(spheres))


def _scene() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    lo, hi = [.36, -.22, .06], [.70, .22, .34]
    planes = []
    for axis, value in [(0, hi[0]), (1, lo[1]), (1, hi[1]), (2, lo[2]), (2, hi[2])]:
        face = rng.uniform(lo, hi, (1024, 3))
        face[:, axis] = value
        planes.append(face)
    target = rng.uniform([.489, -.025, .06], [.551, .025, .131], (1024, 3))
    return target, np.vstack(planes)


def _deep_scene(seed: int = 73, noise_m: float = .0002) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lo, hi = [.45, -.19, .0165], [.79, .19, .23]
    clouds = []
    for axis, value, n in [(0, hi[0], 250), (1, lo[1], 640), (1, hi[1], 780),
                           (2, lo[2], 800), (2, hi[2], 740)]:
        face = rng.uniform(lo, hi, (n, 3))
        face[:, axis] = value + rng.normal(0., noise_m, size=n)
        clouds.append(face)
    desk = rng.uniform([.1, -.43, 0.], [.9, .43, 0.], (12000, 3))
    clutter = rng.uniform([.478, .082, .0165], [.536, .146, .094], (1450, 3))
    clutter[:840, 2] = .094
    target = rng.uniform([.617, -.0625, .0165], [.661, .0485, .0635], (1024, 3))
    return target, rng.permutation(np.vstack([*clouds, desk, clutter]))


class TestCabinetXHand(unittest.TestCase):
    def test_low_grasp_uses_shelf_orientation_and_survives_translation(self) -> None:
        wide = np.array([[x, y, z] for x in (-.035, .035) for y in (-.055, .055) for z in (0., .025)])
        self.assertEqual(_low_grasp(wide), (False, .009, 2))
        self.assertEqual(_low_grasp(wide * [.8, 1., 1.]), (False, .008, 1))
        self.assertEqual(_low_grasp(wide[::-1] + [.5, .07, .02]), _low_grasp(wide))
        self.assertEqual(_low_grasp(wide[:, [1, 0, 2]]), (True, .012, 0))
        self.assertEqual(_low_grasp(wide[:, [1, 0, 2]] * [1., 1., 1.5]), (False, .008, 0))

    def test_short_axis_pinch_requires_opening_room_and_a_low_profile(self) -> None:
        points = np.array([[x, y, z] for x in (-.02, .02) for y in (-.05, .05) for z in (0., .04)])
        self.assertTrue(_pinch_reachable(points))
        self.assertTrue(_pinch_reachable(points[::-1] + [.57, -.1, .02]))
        self.assertFalse(_pinch_reachable(points * [1.8, 1., 1.]))
        self.assertFalse(_pinch_reachable(points * [1., 1., 3.]))
        self.assertFalse(_pinch_reachable(points[:, [1, 0, 2]]))

    def test_narrow_crown_allows_a_vertical_grasp_over_the_wider_base(self) -> None:
        rng = np.random.default_rng(93)
        base = rng.uniform([-.04, -.03, 0.], [.04, .03, .015], (1024, 3))
        top = rng.uniform([-.02, -.012, .015], [.02, .012, .038], (1024, 3))
        self.assertTrue(_pinch_reachable(np.vstack((base, top))))
        self.assertFalse(_pinch_reachable(np.vstack((base, top * [1., 2.5, 1.]))))

    def test_capture_follows_vertical_band_below_taper_and_ignores_missing_samples(self) -> None:
        axes = np.array([[.6, .8, 0.], [-.6, -.8, 0.]])
        center = np.array([.56, .01, .020])
        levels = np.linspace(0., .028, 180)
        radius = .022 - .9 * np.maximum(0., levels - .015)
        points = center + radius[:, None, None] * axes + levels[:, None, None] * [0., 0., 1.]
        cloud = points.reshape(-1, 3)
        pads = center + .031 * axes + [0., 0., .022]
        sites = _capture_sites(cloud, pads, axes, .020)
        np.testing.assert_allclose(_capture_sites(cloud[::-1], pads, axes, .020), sites)
        self.assertTrue(((sites[:, 2] >= .028) & (sites[:, 2] < .037)).all())
        self.assertTrue((((sites - pads) * axes).sum(1) < 0.).all())
        missing = cloud + [.10, -.10, 0.]
        np.testing.assert_allclose(_capture_sites(missing, pads, axes, .020), pads)

    def test_capture_subtracts_pending_digit_motion(self) -> None:
        jac = np.zeros((2, 3, 2))
        jac[0, 1, 0] = -.080
        jac[1, 1, 1] = .080
        pads = np.array([[.51, .029, .04], [.51, -.029, .04]])
        goal = pads + [[0., -.004, 0.], [0., .004, 0.]]
        step = _capture_step(pads, jac, goal, np.array([.05, 0.]))
        self.assertAlmostEqual(step[0], 0., places=7)
        self.assertGreater(step[1], .045)
        self.assertLessEqual(step[1], .05)

    def test_narrow_grip_resynchronizes_an_early_thumb_without_changing_the_arm(self) -> None:
        body = _body()
        tips = tuple((link, (0., 0., 0.), .004) for link in body.fingertip_links)
        body = replace(body, link_collision_spheres=body.link_collision_spheres + tips)
        home = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        target, panels = _scene()
        target[:, 1] *= .023 / .05
        target[:, 2] = .06 + (target[:, 2] - .06) * .015 / .071
        shelf = _shelf(panels, *_limits(target))
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        attempt.step(0, target, panels, home)
        self.assertIsNone(controller.hold_reason)
        robot = controller.robot
        close = controller.close_tick
        path = controller.rows.copy()
        path[close - 65:close, 7:10] = path[close - 55:close + 10, 7:10]

        def mismatch(rows: np.ndarray) -> int:
            pinch = rows[close - 65:close + 1]
            p, r, _ = robot.fk(pinch[:, :7])[robot.palm]
            hand = robot.hand.frames(pinch[:, 7:], r, p)
            pads = robot.hand.centers(hand)[0][:, robot.pads[controller.pair]]
            gap = np.linalg.norm(pads[:, :, None] - target, axis=-1).min(2)
            hit = gap <= .008
            self.assertTrue(hit.any(0).all())
            return int(np.ptp(hit.argmax(0)))

        self.assertGreaterEqual(mismatch(path), 8)
        _synchronize(robot, shelf, target[::-1], path, close, controller.pair)
        self.assertLessEqual(mismatch(path), 2)
        self.assertTrue((np.abs(np.diff(path, axis=0)) * 120. <= robot.rates + 1e-6).all())
        np.testing.assert_equal(path[:, :7], controller.rows[:, :7])
        np.testing.assert_equal(path[close + 12:], controller.rows[close + 12:])

    def test_support_takes_up_only_unloaded_pad_slack_before_pressure_relief(self) -> None:
        axes = np.array([[.6, .8, 0.], [-.6, -.8, 0.]])
        jac = np.zeros((2, 3, 4))
        jac[0, :, 0] = -.080 * axes[0]
        jac[1, :, 1] = -.080 * axes[1]
        jac[1, 2, 2] = .065
        lag = np.array([.09, .04, -.04, .08])
        gap_m = np.array([0., .001])
        change = _support_step(jac, axes, lag, gap_m)
        np.testing.assert_allclose(change[[0, 2, 3]], 0., atol=1e-9)
        travel_m = (lag[1] + change[1]) * .080
        self.assertGreater(travel_m, .006)
        self.assertLessEqual(travel_m, .0065)
        relieved = _limit_pressure(jac, axes, lag + change, gap_m)
        self.assertLess(relieved[0], lag[0])
        self.assertAlmostEqual(relieved[1], lag[1] + change[1])

    def test_support_requires_two_observed_sides_and_handles_locked_joints(self) -> None:
        axes = np.array([[0., -1., 0.], [0., 1., 0.]])
        jac = np.zeros((2, 3, 2))
        lag = np.zeros(2)
        np.testing.assert_equal(_support_step(jac, axes, lag, lag), lag)
        jac[0, 1, 0], jac[1, 1, 1] = .082, -.082
        for gap_m in ([.030, .001], [.002, .012], [-.011, .003], [-.006, -.006]):
            np.testing.assert_equal(_support_step(jac, axes, lag, np.array(gap_m)), lag)

    def test_shallow_lift_ramps_up_with_time_left_to_probe_and_hold(self) -> None:
        body = _body()
        target, panels = _scene()
        target[:, 2] = .06 + (target[:, 2] - .06) * .04 / .071
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        steps = []
        for tick in range(361):
            phase = controller.phase
            previous = q
            q = attempt.step(tick, target, panels, q)
            self.assertTrue((abs(q - previous) * 120. <= controller.robot.rates + 1e-6).all())
            if controller.close_tick <= phase < controller.close_tick + 8 and controller.phase > phase:
                steps.append(controller.phase - phase)
                self.assertGreaterEqual(controller.slack - (tick - controller.phase), 6. - 1e-6)
        self.assertGreater(len(steps), 8)
        self.assertLess(steps[0], .8)
        self.assertLessEqual(abs(controller.support_bias).max(), .075)
        np.testing.assert_allclose(q[:7], controller.rows[-1, :7], atol=1e-8)

    def test_pending_closure_relief_preserves_tangential_motion_and_free_digit(self) -> None:
        axes = np.array([[.6, .8, 0.], [-.6, -.8, 0.]])
        tangent = np.array([-.8, .6, 0.])
        jac = np.zeros((2, 3, 3))
        jac[0, :, 0] = -.085 * axes[0]
        jac[1, :, 1] = -.085 * axes[1]
        jac[0, :, 2] = .050 * tangent
        pending = np.array([.19, .19, -.09])
        result = _limit_pressure(jac, axes, pending, np.array([-.001, .014]))
        self.assertGreater(.085 * result[0], .005)
        self.assertLess(.085 * result[0], .009)
        np.testing.assert_allclose(result[1:], pending[1:])
        np.testing.assert_allclose(_limit_pressure(jac, axes, -pending, np.zeros(2)), -pending)

    def test_standard_grip_settles_under_tracking_delay_before_transfer(self) -> None:
        knots = np.zeros((9, 19))
        knots[:, 1] = [0., -.37, -.55, -.67, -.67, -.55, -.44, -.20, -.10]
        knots[4:, 8] = .72
        rows, close = _schedule(knots, np.full(19, 2.))
        measured = np.zeros(19)
        for row in rows[:close + 1]:
            measured[:7] += .15 * (row[:7] - measured[:7])
            measured[7:] += .23 * (row[7:] - measured[7:])
        self.assertLess(abs(measured[8] - .72), .012)
        self.assertLess(abs(measured[1] + .67), .001)
        self.assertGreater(rows[close + 20, 1], measured[1] + .015)
        np.testing.assert_allclose(rows[360:], np.tile(knots[-1], (121, 1)))

    def test_pad_gap_follows_local_rotated_faces_and_excludes_a_high_lip(self) -> None:
        axis = np.array([.6, -.8, 0.])
        tangent = np.array([.8, .6, 0.])
        axes = np.stack([axis, -axis])
        center = np.array([.51, -.04, .082])
        faces = center + .022 * axes
        points = np.vstack((faces, faces + .018 * axes + [0., 0., .011],
                            faces + .013 * axes + .010 * tangent))
        pads = faces + np.array([.012, .005])[:, None] * axes
        for cloud in (points, points[::-1]):
            np.testing.assert_allclose(_pad_gap(cloud, pads, axes), [.004, -.003], atol=1e-8)
            self.assertTrue((_pad_gap(cloud, pads + [0., 0., .021], axes) > 0.).all())

    def test_low_box_has_clear_approach_and_nearly_simultaneous_pads_below_the_rim(self) -> None:
        body = _body()
        tips = tuple((link, (0., 0., 0.), .004) for link in body.fingertip_links)
        body = replace(body, link_collision_spheres=body.link_collision_spheres + tips)
        home = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        target, panels = _scene()
        target[:, 2] = .06 + (target[:, 2] - .06) * .026 / .071
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        attempt.step(0, target, panels, home)
        self.assertIsNone(controller.hold_reason)
        robot = controller.robot
        close = controller.close_tick
        rows = controller.rows[close - 35:close + 1]
        p, r, _ = robot.fk(rows[:, :7])[robot.palm]
        hand = robot.hand.frames(rows[:, 7:], r, p)
        pads = robot.hand.centers(hand)[0][:, robot.pads[controller.pair]]
        separation = np.linalg.norm(pads[:, :, None] - target, axis=-1).min(axis=2)
        self.assertTrue((separation[0] > .010).all())
        touching = separation <= .008
        self.assertTrue(touching.any(axis=0).all())
        onset = touching.argmax(axis=0)
        self.assertLessEqual(np.ptp(onset), 4)
        height_m = pads[onset, np.arange(2), 2] - .06
        self.assertTrue(((height_m > .006) & (height_m < .018)).all())

    def test_shelf_rejects_dense_distractor_faces_and_finds_lane(self) -> None:
        rng = np.random.default_rng(13)
        target, panels = _scene()
        box = rng.uniform([.401, -.032, .06], [.447, .026, .112], (2048, 3))
        box[:1250, 2] = .112
        cloud = np.vstack((panels, box))
        cloud += rng.normal(0., .0008, cloud.shape)
        shelf = _shelf(rng.permutation(cloud), *_limits(target))
        np.testing.assert_allclose(shelf.lo, [.36, -.22, .06], atol=.005)
        np.testing.assert_allclose(shelf.hi, [.70, .22, .34], atol=.005)
        self.assertEqual(len(shelf.obstacles), 1)
        height, offset = shelf.lane(*_limits(target))
        self.assertTrue(height > .055 or abs(offset) > .055)

    def test_shuffled_replay_pulls_fully_clear_and_holds_for_121_ticks(self) -> None:
        body = _body()
        target, panels = _scene()
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        alternate = Candidate((body,))
        other = CloudAttempt("T7_in_cabinet", (body,), alternate)
        rows = []
        for tick in range(481):
            row = attempt.step(tick, target, panels, q)
            reverse = other.step(tick, target[::-1], panels[::-1], q)
            np.testing.assert_allclose(row, reverse, atol=1e-8)
            rows.append(row)
            q = row
        rows = np.array(rows)
        np.testing.assert_allclose(rows[360:, :7], np.tile(rows[360, :7], (121, 1)))
        rates = abs(np.diff(rows, axis=0)).max(0) * 120.
        self.assertTrue((rates <= controller.robot.rates + 1e-6).all())
        self.assertLess(controller.close_tick, 320)
        p, r, _ = controller.robot.fk(rows[[controller.close_tick, -1], :7])["palm"]
        carried = (target - p[0]) @ r[0] @ r[1].T + p[1]
        self.assertLess(carried[:, 0].max(), .36)
        self.assertGreater(carried[:, 2].min() - target[:, 2].min(), .05)

    def test_drop_in_palm_coordinates_increases_closing_stroke(self) -> None:
        body = _body()
        target, panels = _scene()
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        local = None
        for tick in range(451):
            if tick and tick >= controller.close_tick:
                p, r, _ = controller.robot.fk(q[None, :7])["palm"]
                if local is None:
                    local = (target - p[0]) @ r[0]
                target = p[0] + local @ r[0].T
                if tick >= 400:
                    target[:, 2] -= .014
            q = attempt.step(tick, target, panels, q)
            if tick == 399:
                steady = q
        np.testing.assert_allclose(q[:7], steady[:7])
        self.assertGreater((q[7:] - steady[7:]) @ controller.stroke, .01)

    def test_missing_ceiling_keeps_measured_start(self) -> None:
        body = _body()
        target, panels = _scene()
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        attempt = CloudAttempt("T7_in_cabinet", (body,), Candidate((body,)))
        floor = panels[np.isclose(panels[:, 2], .06)]
        low, high = np.array(body.joint_limits_rad).T
        np.testing.assert_equal(attempt.step(0, target, floor, q), np.clip(q, low + 2e-4, high - 2e-4))

    def test_sparse_roof_and_sides_survive_denser_desk_and_clutter(self) -> None:
        for seed in (2, 10, 21):
            for sigma_m in (0., .0004, .0014):
                with self.subTest(seed=seed, sigma_m=sigma_m):
                    target, panels = _deep_scene(seed, sigma_m)
                    shelf = _shelf(panels, *_limits(target))
                    np.testing.assert_allclose(shelf.lo, [.45, -.19, .0165], atol=.009)
                    np.testing.assert_allclose(shelf.hi, [.79, .19, .23], atol=.008)
                    self.assertEqual(len(shelf.obstacles), 1)

    def test_deep_wide_object_can_exit_under_reduced_joint_speeds(self) -> None:
        body = _body()
        edges = tuple(replace(j, velocity_limit_rad_s=.55 * (3.14 if j.name in body.joint_names[:7] else 5.))
                      for j in body.kinematic_joints)
        body = replace(body, kinematic_joints=edges)
        target, panels = _deep_scene()
        home = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        q = home
        rows = []
        for tick in range(481):
            q = attempt.step(tick, target, panels, q)
            rows.append(q)
        self.assertIsNone(controller.hold_reason)
        rows = np.array(rows)
        speeds = abs(np.diff(np.vstack((home, rows)), axis=0)).max(0) * 120.
        self.assertTrue((speeds <= controller.robot.rates + 1e-6).all())
        p, r, _ = controller.robot.fk(rows[[controller.close_tick, 360], :7])["palm"]
        carried = (target - p[0]) @ r[0] @ r[1].T + p[1]
        self.assertLess(carried[:, 0].max(), .45)
        self.assertGreater(carried[:, 2].min() - target[:, 2].min(), .05)
        np.testing.assert_allclose(rows[360:, :7], np.tile(rows[360, :7], (121, 1)))

    def test_blocked_arm_unloads_and_resumes_with_bounded_references(self) -> None:
        body = _body()
        target, panels = _scene()
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        previous = q.copy()
        progress = []
        for tick in range(160):
            row = attempt.step(tick, target, panels, q)
            self.assertTrue((abs(row - previous) * 120. <= controller.robot.rates + 1e-6).all())
            self.assertLessEqual(abs(row[:7] - q[:7]).max(), .145001)
            self.assertLessEqual(abs(row[7:] - q[7:]).max(), .205001)
            previous = row
            progress.append(controller.phase)
            if tick >= 55:
                q = row
        self.assertLess(np.min(np.diff(progress[:55])), 0.)
        self.assertGreater(progress[-1], progress[55] + 70)

    def test_lateral_target_shift_recenters_calibrated_opposing_tips_before_lift(self) -> None:
        body = _body()
        spheres = tuple((tip, (0., 0., 0.), .004) for tip in body.fingertip_links)
        body = replace(body, link_collision_spheres=body.link_collision_spheres + spheres)
        target, panels = _scene()
        home = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]

        def pinch(offset_m: float) -> tuple[np.ndarray, np.ndarray]:
            controller = Candidate((body,))
            attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
            q = home
            for tick in range(320):
                points = target + [0., offset_m if tick > 100 else 0., 0.]
                q = attempt.step(tick, points[::-1], panels, q)
                if controller.phase >= controller.close_tick:
                    break
            self.assertIsNone(controller.hold_reason)
            self.assertLess(tick, 300)
            robot = controller.robot
            p, r, _ = robot.fk(q[None, :7])[robot.palm]
            frames = robot.hand.frames(q[None, 7:], r, p)
            tips = robot.hand.centers(frames)[0][0, robot.contacts[controller.pair]]
            return p[0], tips

        base, tips = pinch(0.)
        moved, shifted = pinch(.008)
        self.assertAlmostEqual(moved[1] - base[1], .008, delta=.002)
        self.assertGreater(shifted[:, 1].mean() - tips[:, 1].mean(), .004)
        self.assertLess(shifted[:, 1].min(), .008)
        self.assertGreater(shifted[:, 1].max(), .008)

    def test_open_hand_waits_for_wrist_overshoot_and_reserves_lift_budget(self) -> None:
        body = _body()
        target, panels = _scene()
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        q = attempt.step(0, target, panels, q)
        opened = controller.open_tick
        for tick in range(1, opened + 1):
            q = attempt.step(tick, target, panels, q)
        self.assertEqual(controller.phase, opened)
        shifted = q.copy()
        shifted[0] += .065
        for tick in (opened + 1, opened + 2):
            row = attempt.step(tick, target[::-1], panels, shifted if tick == opened + 1 else q)
            np.testing.assert_allclose(row, q, atol=1e-8)
            self.assertEqual(controller.phase, opened)
        row = attempt.step(opened + 3, target, panels, q)
        self.assertEqual(controller.phase, opened + 1)
        self.assertGreaterEqual(controller.slack - controller.seat_ticks, 12)
        self.assertTrue((abs(row - q) * 120. <= controller.robot.rates + 1e-6).all())

    def test_persistent_wrist_error_cannot_consume_the_load_probe_window(self) -> None:
        body = _body()
        target, panels = _scene()
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        q = attempt.step(0, target, panels, q)
        opened = controller.open_tick
        for tick in range(1, opened + 1):
            q = attempt.step(tick, target, panels, q)
        controller.slack = 15
        shifted = q.copy()
        shifted[0] -= .065
        for tick in range(opened + 1, opened + 5):
            attempt.step(tick, target, panels, shifted)
        self.assertEqual(controller.phase, opened + 1)
        self.assertEqual(controller.seat_ticks, 3)

    def test_tracking_delay_while_advancing_does_not_trigger_repeated_retreat(self) -> None:
        body = _body()
        target, panels = _scene()
        candidate = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), candidate)
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        for tick in range(330):
            row = attempt.step(tick, target, panels, q)
            q += np.clip(.14 * (row - q), -.015, .015)
        self.assertEqual(candidate.retries, 0)
        self.assertGreater(candidate.phase, candidate.close_tick + 10)

    def test_partial_height_flat_clutter_does_not_replace_side_panel(self) -> None:
        rng = np.random.default_rng(57)
        target, panels = _scene()
        clutter = rng.uniform([.41, -.12, .06], [.60, -.12, .17], (2400, 3))
        shelf = _shelf(np.vstack((panels, clutter)), *_limits(target))
        self.assertAlmostEqual(shelf.lo[1], -.22, delta=.003)
        self.assertEqual(len(shelf.obstacles), 1)

    def test_thin_grasp_closes_before_the_arm_starts_lifting(self) -> None:
        knots = np.zeros((9, 19))
        knots[:, 1] = [0., -.25, -.46, -.52, -.52, -.44, -.33, -.17, -.05]
        knots[4:, 8] = .42
        rates = np.full(19, 2.)
        rows, close = _schedule(knots, rates, settle=True)
        self.assertAlmostEqual(rows[close, 1], knots[4, 1], delta=.0002)
        self.assertAlmostEqual(rows[close, 8], knots[4, 8], delta=.0002)
        self.assertGreater(rows[close + 15, 1], rows[close, 1] + .01)
        self.assertTrue((np.abs(np.diff(rows, axis=0)) * 120. <= rates + 1e-6).all())
        np.testing.assert_allclose(rows[360:], np.tile(knots[-1], (121, 1)))

    def test_tall_narrow_target_keeps_low_contact_band_in_clutter(self) -> None:
        target, panels = _deep_scene()
        points = (target - [.639, -.007, .0165]) * [.65, .3, 2.5] + [.639, -.007, .0165]
        low, high = _limits(points)
        shelf = _shelf(panels, low, high)
        center, _, _ = _section(points, shelf)
        self.assertLess(center[2], .5 * (low[2] + high[2]))
        self.assertGreater(center[2], low[2] + .25 * (high[2] - low[2]))

    def test_thin_target_contact_strip_follows_both_rotated_sides_below_overhang(self) -> None:
        rng = np.random.default_rng(59)
        axis = np.array([.6, .8, 0.])
        tangent = np.array([.8, -.6, 0.])
        center = np.array([.55, .07, .027])
        strip = rng.uniform(-.011, .011, (140, 1)) * tangent
        strip[:, 2] = rng.uniform(-.004, .004, len(strip))
        roof = rng.uniform(-.034, .034, (600, 1)) * axis + [0., 0., .009]
        corners = rng.uniform(-.043, .043, (350, 1)) * axis + .022 * tangent
        cloud = center + np.vstack((strip + .020 * axis, strip - .017 * axis, roof, corners))
        expected = center + np.array([.020, -.017])[:, None] * axis
        for points in (cloud, rng.permutation(cloud)):
            actual = _side_sites(points, center, axis, center[2])
            np.testing.assert_allclose(actual, expected, atol=.001)

    def test_rigid_carry_preserves_progress_and_failed_lift_has_bounded_retry(self) -> None:
        target, _ = _scene()
        pad = np.array([[.52, -.027, .078], [.52, .027, .078]])
        carried, sliding = _LoadProbe(), _LoadProbe()
        pauses = 0
        for tick in range(30):
            offset = np.array([0., 0., min(tick * .001, .009)])
            self.assertFalse(carried.observe(pad + offset, target[::-1] + offset, 16))
            pauses += sliding.observe(pad + offset, target[::-1], 7)
        self.assertEqual(pauses, 7)
        self.assertTrue(sliding.done)

    def test_single_height_outlier_does_not_delay_transfer(self) -> None:
        target, _ = _scene()
        pad = np.array([[.52, -.027, .078], [.52, .027, .078]])
        probe = _LoadProbe()
        for height in (0., .007, 0., .002, .003):
            self.assertFalse(probe.observe(pad + [0., 0., height], target, 12))

    def test_stationary_target_during_lift_engages_opposed_digit_correction(self) -> None:
        body = _body()
        target, panels = _scene()
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        controller = Candidate((body,))
        attempt = CloudAttempt("T7_in_cabinet", (body,), controller)
        pauses = 0
        for tick in range(361):
            previous = q
            q = attempt.step(tick, target, panels, q)
            if controller.securing:
                pauses += 1
                np.testing.assert_allclose(q[:7], previous[:7], atol=1e-8)
        self.assertGreater(pauses, 0)
        self.assertLessEqual(pauses, 12)
        self.assertGreater(np.linalg.norm(controller.correction), .01)
        np.testing.assert_allclose(q[:7], controller.rows[-1, :7], atol=1e-8)

    def test_calibrated_empty_pinch_reopens_and_realigns_without_pulling(self) -> None:
        body = _body()
        zero = (0., 0., 0.)
        body = replace(body, link_collision_spheres=body.link_collision_spheres +
                       (("wrist", zero, .025), ("f", zero, .025)))
        target, panels = _scene()
        attempt = make_cloud_candidate("T7_in_cabinet", "xhand", (body,), max_ticks=3600)
        q = np.r_[0., -.92, 0., 2.06, 0., -1.14, 0., np.zeros(12)]
        low, high = np.array(body.joint_limits_rad).T
        plans = []
        stages = []
        for tick in range(3600):
            previous = q
            q = attempt.step(tick, target, panels, q)
            motion = attempt._plan.extraction
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(np.all(abs(q - previous) <= motion.model.rate + 1e-12))
            self.assertTrue(np.all((q >= low) & (q <= high)))
            if not stages or stages[-1] != motion.stage:
                stages.append(motion.stage)
                if motion.stage == "close":
                    plans.append(motion.closed)
            if len(plans) == 3 and motion.stage == "lift":
                break
        self.assertNotIn("withdraw", stages)
        self.assertEqual(stages.count("entry"), 3)
        self.assertEqual(stages.count("lift"), 3)
        self.assertEqual(len(plans), 3)
        for i, plan in enumerate(plans):
            for other in plans[:i]:
                self.assertGreater(abs(plan - other).max(), .01)

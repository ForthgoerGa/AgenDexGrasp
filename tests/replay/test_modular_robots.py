from itertools import permutations, product
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dg_assets import load_urdf_collision_geometry
from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import euler_xyz_to_matrix, kinematic_tree_from_embodiment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from cap_sandbox_train import Case
from assembly import align_native_leap, compose
from embodiments import ARMS, CONNECTORS, HANDS, LEGACY_ARM, canonical_id, components, matrix
from verify_robots import (_RoundVisual, _collision_points, _curl_metrics, _geometry_bounds, _visual_points,
                           _weighted_sphere, _world_spheres, audit, check_geometry, fingertip_curl_m, gate_results)
from tabletop_spec import INSTALLATION
from stage_robots import normalize
from environment import arm_home_rad, installation
from isaac_rpc_bridge import parse_hand_endpoints


class ModularRobots(unittest.TestCase):
    def test_dual_home_rejects_arm_adapter_and_hand_overlap_or_plane_crossing(self):
        zero = (0., 0., 0.)
        links = ("arm_base", "mount_adapter", "hand_palm")
        bodies = tuple(SimpleNamespace(side=side, joint_names=(side + "_motor",),
                       link_collision_spheres=tuple((side + "_" + link, zero, .02) for link in links))
                       for side in ("right", "left"))
        rig = SimpleNamespace(embodiments=bodies, paths=(None, None), homes=((), ()))

        def coverage(root, path, body, home):
            frames = {}
            sign = -1 if body.side == "right" else 1
            for i, (name, _, _) in enumerate(body.link_collision_spheres):
                frames[name] = np.eye(4)
                frames[name][:3, 3] = (.1 * i, sign * spacing[i], .2)
            return {"audit": {"gates": [True] * 4, "plane_gap_m": plane_gap}}, _world_spheres(body, frames)

        spacing = [.12, .08, .06]
        plane_gap = .04
        with patch("verify_robots.installation", return_value=rig), patch("verify_robots.coverage", coverage):
            result = check_geometry(ROOT, "pair")
            for side in ("right", "left"):
                self.assertEqual(result[side]["audit"]["gates"], [True] * 5)
                self.assertAlmostEqual(result[side]["audit"]["dual_gap_m"], .08)
            for i, name in enumerate(links):
                with self.subTest(link=name):
                    spacing[i] = .015
                    with self.assertRaisesRegex(ValueError, "dual home collision"):
                        check_geometry(ROOT, "pair")
                    spacing[i] = .12
            plane_gap = -.001
            with self.assertRaisesRegex(ValueError, "dual home collision"):
                check_geometry(ROOT, "pair")

    def test_single_home_rejects_each_failed_gate_even_when_dual_passes(self):
        right, left = (SimpleNamespace(side=side, joint_names=(side,)) for side in ("right", "left"))
        dual = SimpleNamespace(embodiments=(right, left), paths=(None, None), homes=((1.,), (1.,)))
        single = SimpleNamespace(embodiments=(right,), paths=(None,), homes=((0.,),))

        def coverage(root, path, body, home):
            gates = [home == (1.,) or i != failed for i in range(1, 5)]
            y_m = -.1 if body.side == "right" else .1
            return {"audit": {"gates": gates, "plane_gap_m": .08}}, [(body.side, (0., y_m, .2), .02)]

        for failed in range(1, 5):
            with (
                self.subTest(gate=failed),
                patch("verify_robots.installation", side_effect=[dual, single]) as install,
                patch("verify_robots.coverage", coverage),
            ):
                with self.assertRaisesRegex(ValueError, rf"single home failed gates \[{failed}\]"):
                    check_geometry(ROOT, "ur5e")
                install.assert_called_with(ROOT, "ur5e", False)

    def test_native_left_hand_preserves_vendor_frame_while_arm_reflects(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        arm, mount, hand = components("ur5e__bent45__allegro_v4")
        (root / arm.urdf_relpath).write_text(
            '<robot><link name="tool0"><visual><origin xyz="0 1 0"/></visual></link></robot>'
        )
        (root / "hand_allegro_v4_left.urdf").write_text(
            '<robot><link name="base_link"><visual><origin xyz="0 2 0"/></visual></link></robot>'
        )
        model = ET.fromstring(compose(root, arm, mount, hand, "left"))
        self.assertEqual([float(x.get("xyz").split()[1]) for x in model.findall("link/visual/origin")
                          if x.get("xyz")], [-1., 0., 0., 2.])
        connector = model.find("joint[@name='left_connector']/origin")
        self.assertAlmostEqual(float(connector.get("rpy").split()[1]), -math.pi / 4)

    def test_geometric_limits_reject_each_violation_at_home(self):
        boundary = [.041, -.015, 0., 20., 20., 5., .02]
        curl = dict(connector="straight_0deg", palm_z=.10, curl_x_base_m=-.01, curl_z_m=.01,
                    initial_inward_m=.01, closed_inward_m=.01,
                    initial_thumb_opposition_m=.01, closed_thumb_opposition_m=.01)
        self.assertEqual(gate_results(*boundary, **curl), [True] * 4)
        for index, (value, gate) in enumerate(zip(
                (.04, -.01501, -.00001, 20.01, 20.01, 5.01, .01999), (0, 1, 1, 2, 2, 2, 3), strict=True)):
            with self.subTest(index=index):
                invalid = boundary.copy()
                invalid[index] = value
                self.assertEqual(gate_results(*invalid, **curl), [i != gate for i in range(4)])

    def test_gate_four_excludes_only_the_recessed_pedestal(self):
        frames = {link: np.eye(4) for link in ("base", "shoulder", "palm")}
        frames["base"][2, 3] = LEGACY_ARM.base_z_m
        frames["shoulder"][2, 3] = .023
        frames["palm"][2, 3] = .15
        shapes = [(link, np.zeros((1, 3))) for link in frames]

        def passes(recessed_base):
            min_z_m = _geometry_bounds(frames, shapes, {"palm"}, np.eye(4), recessed_base)[2]
            return gate_results(.1, 0., .01, 0., 0., 0., min_z_m, connector="bent_90deg",
                                palm_z=-1., curl_z_m=-.01, curl_x_base_m=0.,
                                initial_inward_m=.01, closed_inward_m=.01,
                                initial_thumb_opposition_m=.01, closed_thumb_opposition_m=.01)[3]

        self.assertTrue(passes("base"))
        self.assertFalse(passes(None))
        for link in ("shoulder", "palm"):
            with self.subTest(link=link):
                shapes.append((link, np.array([[0., 0., .019 - frames[link][2, 3]]])))
                self.assertFalse(passes("base"))
                shapes.pop()

    def test_visual_bounds_cover_cylinder_ends_and_sphere_radius(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "primitives.urdf"
        path.write_text(
            '<robot><link name="arm"><visual><geometry><cylinder radius=".03" length=".1"/></geometry></visual>'
            '<visual><geometry><sphere radius=".02"/></geometry></visual></link></robot>'
        )
        for (_, shape), extent in zip(_visual_points(path), ((.03, .03, .05), (.02, .02, .02)), strict=True):
            np.testing.assert_allclose(shape.half_extent_m(np.eye(3)), extent)

    def test_rotated_round_visual_bounds_use_world_axis_and_radius(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "round.urdf"
        path.write_text(
            '<robot><link name="tip"><visual><geometry><sphere radius=".02"/></geometry></visual>'
            f'<visual><origin rpy="{math.pi / 8} 0 0"/><geometry>'
            '<cylinder radius=".01" length=".08"/></geometry></visual></link></robot>'
        )
        sphere, cylinder = _visual_points(path)
        frame = np.eye(4)
        frame[2, 3] = .045
        frame[:3, :3] = euler_xyz_to_matrix(math.pi / 4, 0., 0.)

        def bounds(shape):
            return _geometry_bounds({"tip": frame}, [shape], {"tip"}, np.eye(4), None)

        self.assertAlmostEqual(bounds(sphere)[2], .025)
        frame[:3, :3] = euler_xyz_to_matrix(math.pi / 8, 0., 0.)
        back, _, z, _, low_y, high_y = bounds(cylinder)
        half_height = .05 / math.sqrt(2.)
        self.assertAlmostEqual(z, .045 - half_height)
        self.assertAlmostEqual(back, z)
        self.assertAlmostEqual(high_y - low_y, 2 * half_height)

    def test_gate_four_rejects_rotated_collision_only_sphere_below_clearance(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "collision.urdf"
        path.write_text(
            f'<robot><link name="arm"><collision><origin xyz="0 0 .04975" rpy="{math.pi / 16} 0 0"/>'
            '<geometry><sphere radius=".03"/></geometry></collision></link></robot>'
        )
        geometry = load_urdf_collision_geometry(path, allowed_root=path.parent)
        self.assertEqual(list(_visual_points(path)), [])
        shapes = _collision_points(path, geometry.pieces)
        min_z_m = _geometry_bounds({"arm": np.eye(4)}, shapes, set(), np.eye(4), None)[2]
        self.assertAlmostEqual(min_z_m, .01975)
        gates = gate_results(.1, 0., .01, 0., 0., 0., min_z_m, connector="bent_90deg",
                             palm_z=-1., curl_z_m=-.01, curl_x_base_m=0.,
                             initial_inward_m=.01, closed_inward_m=.01,
                             initial_thumb_opposition_m=.01, closed_thumb_opposition_m=.01)
        self.assertEqual(gates, [True, True, True, False])

    def test_collision_cylinder_bounds_combine_link_and_collision_rotations(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "cylinder.urdf"
        path.write_text(
            f'<robot><link name="arm"><collision><origin rpy="{math.pi / 4} 0 0"/>'
            '<geometry><cylinder radius=".03" length=".08"/></geometry></collision></link></robot>'
        )
        geometry = load_urdf_collision_geometry(path, allowed_root=path.parent)
        frame = np.eye(4)
        frame[:3, :3] = euler_xyz_to_matrix(0., math.pi / 9, 0.)
        frame[2, 3] = .08
        shapes = _collision_points(path, geometry.pieces)
        min_z_m = _geometry_bounds({"arm": frame}, shapes, set(), np.eye(4), None)[2]
        cosine = math.cos(math.pi / 4) * math.cos(math.pi / 9)
        self.assertAlmostEqual(min_z_m, .08 - .04 * cosine - .03 * math.sqrt(1. - cosine**2))

    def test_gate_three_rejects_upward_palm_or_wrong_curl_independently(self):
        for connector, limit in (("straight_0deg", .10), ("sharpa_wrist", .10), ("yaw_45deg", .10),
                                 ("bent_45deg", -.50), ("bent_90deg", -.85), ("eaas_quick_change", -.85)):
            with self.subTest(connector=connector):
                def passes(palm_z, motion_m):
                    return gate_results(.1, 0., .01, 0., 0., 0., .3, connector=connector, palm_z=palm_z,
                                        initial_inward_m=.01, closed_inward_m=.01,
                                        initial_thumb_opposition_m=.01, closed_thumb_opposition_m=.01,
                                        curl_x_base_m=motion_m if limit > 0 else -.01,
                                        curl_z_m=motion_m if limit < 0 else -.01)[2]

                self.assertTrue(passes(limit - .001, -.01))
                self.assertEqual(passes(limit, -.01), limit > 0)
                self.assertFalse(passes(limit + .001, -.01))
                self.assertFalse(passes(limit - .001, 0.))
                self.assertFalse(passes(limit - .001, .01))

    def test_home_axes_and_fingertip_displacement_with_opposite_motor_signs(self):
        zero = (0., 0., 0.)
        s = math.sqrt(.5)
        for connector, fingers, palm in (
            ("straight_0deg", (0, 0, -1), (-1, 0, 0)),
            ("sharpa_wrist", (0, 0, -1), (-1, 0, 0)),
            ("yaw_45deg", (0, 0, -1), (-s, s, 0)),
            ("bent_45deg", (s, 0, -s), (-s, 0, -s)),
            ("bent_90deg", (1, 0, 0), (0, 0, -1)),
            ("eaas_quick_change", (1, 0, 0), (0, 0, -1)),
        ):
            with self.subTest(connector=connector):
                mount = CONNECTORS[connector]
                joints = [KinematicJointSpec("mount", "flange", "palm", "fixed",
                                             mount.origin_xyz_m, mount.origin_rpy_rad)]
                limits = ((0., 1.), (-1., 0.))
                for i, sign in enumerate((1, -1)):
                    joints.extend((
                        KinematicJointSpec(f"motor{i}", "palm", f"digit{i}", "revolute",
                                           (0., sign * .02, 0.), zero, (0., sign, 0.), limits[i]),
                        KinematicJointSpec(f"end{i}", f"digit{i}", f"tip{i}", "fixed", (0., 0., .1), zero),
                    ))
                body = EmbodimentPublicSpec(connector, "right", Pose7D(zero, (0., 1., 0., 0.)),
                                             ("motor0", "motor1"), limits, "palm", ("tip0", "tip1"),
                                             0, 2, tuple(joints))
                tree = kinematic_tree_from_embodiment(body)
                home = (0., 0.)
                frames = tree.link_transforms(home, body.base_pose_world)
                np.testing.assert_allclose(frames["palm"][:3, 2], fingers, atol=1e-12)
                np.testing.assert_allclose(frames["palm"][:3, 0], palm, atol=1e-12)
                initial, closed, _ = fingertip_curl_m(body, tree, home, frames, [])
                curl_m = initial[1]
                self.assertAlmostEqual(float(curl_m @ palm), .1 * math.sin(.3))
                self.assertAlmostEqual(float(closed[1] @ palm), .1 * math.sin(.55))
                self.assertLess(curl_m[2 if fingers[0] else 0], 0.)

    def _rotating_digits(self, inverted: str | None):
        zero = (0., 0., 0.)
        tips = ("thumb", "index", "middle", "ring")
        limits = ((0., 1.),) * len(tips)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "digits.urdf"
        path.write_text("<robot>" + "".join(
            f'<link name="{tip}"><visual><geometry><mesh filename="tip.stl" scale=".001 .001 .001"/>'
            '</geometry></visual></link>' for tip in tips) + "</robot>")
        with patch("verify_robots._vertices", return_value=np.array([[0., 0., 5.], [0., 0., 40.]])):
            visuals = list(_visual_points(path))
        joints = []
        for tip in tips:
            sign = -1. if tip == inverted else 1.
            origin = (0., .06, 0.) if tip == "thumb" else zero
            axis = (sign, 0., 0.) if tip == "thumb" else (0., sign, 0.)
            joints.append(KinematicJointSpec(tip, "palm", tip, "revolute", origin, zero, axis, limits[0]))
        s = math.sqrt(.5)
        body = EmbodimentPublicSpec("digits", "right", Pose7D(zero, (s, 0., s, 0.)), tips, limits,
                                     "palm", tips, 0, len(tips), tuple(joints))
        tree = kinematic_tree_from_embodiment(body)
        home = (0.,) * len(tips)
        frames = tree.link_transforms(home, body.base_pose_world)
        return fingertip_curl_m(body, tree, home, frames, visuals)

    def _passes_gate_three(self, initial, closed, thumb_to_fingers_m):
        wrist = np.eye(4)
        wrist[:3, :3] = euler_xyz_to_matrix(0., math.pi / 2, 0.)
        metrics = _curl_metrics(initial, closed, thumb_to_fingers_m, wrist, np.eye(3))
        return gate_results(.1, 0., .01, 0., 0., 0., .3, connector="bent_90deg", **metrics)[2]

    def test_gate_three_tracks_offset_mesh_on_each_rotating_distal_link(self):
        for inverted in (None, "ring"):
            initial, closed, target = self._rotating_digits(inverted)
            self.assertAlmostEqual(initial[1, 2], -.04 * math.sin(.3))
            self.assertAlmostEqual(closed[1, 2], -.04 * math.sin(.55))
            self.assertLess(initial[1:, 2].mean(), 0.)
            self.assertEqual(self._passes_gate_three(initial, closed, target), not inverted)
            if not inverted:
                closed[-1, 2] *= -1
                self.assertFalse(self._passes_gate_three(initial, closed, target))

    def test_gate_three_rejects_inverted_thumb_despite_inward_finger_curl(self):
        initial, closed, target = self._rotating_digits(None)
        away_initial, away_closed, away_target = self._rotating_digits("thumb")
        np.testing.assert_allclose(target, (0., -.06, 0.), atol=1e-12)
        np.testing.assert_allclose(away_target, target)
        for inward, away, angle in ((initial, away_initial, .3), (closed, away_closed, .55)):
            np.testing.assert_allclose(inward[1:], away[1:])
            self.assertAlmostEqual(inward[0, 1], -.04 * math.sin(angle))
            self.assertAlmostEqual(away[0, 1], .04 * math.sin(angle))
        self.assertTrue(self._passes_gate_three(initial, closed, target))
        self.assertFalse(self._passes_gate_three(away_initial, away_closed, target))
        self.assertFalse(self._passes_gate_three(away_initial, closed, target))
        self.assertFalse(self._passes_gate_three(initial, away_closed, target))

    def _thumb_with_fixed_pad(self, sign: float, *, sibling: bool = False):
        zero = (0., 0., 0.)
        limits = ((0., .4), (0., 1.), (0., 1.))
        home = (0., 0., 0.)
        s = math.sqrt(.5)
        pad_xyz = (0., 0., .018)
        pad_rpy = (math.pi / 2, 0., 0.)
        joints = (
            KinematicJointSpec("base", "palm", "proximal", "revolute", (0., .06, 0.), zero,
                               (1., 0., 0.), limits[0]),
            KinematicJointSpec("THJ1", "proximal", "distal", "revolute", (0., 0., .03), zero,
                               (sign, 0., 0.), limits[1]),
            KinematicJointSpec("pad", "distal", "pad", "fixed", pad_xyz, pad_rpy),
            KinematicJointSpec("tip", "distal", "tip", "fixed", pad_xyz, pad_rpy) if sibling else
            KinematicJointSpec("tip", "pad", "tip", "fixed", zero, zero),
            KinematicJointSpec("index", "palm", "index", "revolute", zero, zero, (0., 1., 0.), limits[2]),
        )
        body = EmbodimentPublicSpec("digits", "right", Pose7D(zero, (s, 0., s, 0.)),
                                     ("base", "THJ1", "index"), limits, "palm", ("tip", "index"),
                                     0, 3, joints)
        tree = kinematic_tree_from_embodiment(body)
        frames = tree.link_transforms(home, body.base_pose_world)
        return body, tree, home, frames

    def test_gate_three_rejects_inverted_thumb_with_visual_on_fixed_sibling(self):
        rig = self._thumb_with_fixed_pad(-1., sibling=True)
        index = ("index", np.array([[0., 0., .07]]))
        points = np.array([[0., .022, 0.]])
        self.assertTrue(self._passes_gate_three(*fingertip_curl_m(*rig, [index])))
        direct = fingertip_curl_m(*rig, [index, ("tip", points)])
        sibling = fingertip_curl_m(*rig, [index, ("pad", points)])
        self.assertFalse(self._passes_gate_three(*direct))
        for actual, expected in zip(sibling, direct, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
        self.assertFalse(self._passes_gate_three(*sibling))

    def test_gate_three_uses_unique_farthest_face_centroid_across_fixed_frames(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "box.urdf"
        box = '<geometry><box size=".03 .03 .02"/></geometry>'
        path.write_text(
            f'<robot><link name="distal"><visual><origin xyz="0 0 .03"/>{box}</visual></link>'
            f'<link name="pad"><visual><origin xyz="0 .012 0" rpy="{-math.pi / 2} 0 0"/>{box}</visual></link></robot>'
        )
        distal, pad = _visual_points(path)
        corners = distal[1][distal[1][:, 2] > .03]
        pad_corners = pad[1][pad[1][:, 1] > .012]
        index = ("index", np.array([[0., 0., .07]]))
        for sign in (1., -1.):
            rig = self._thumb_with_fixed_pad(sign)
            reference = fingertip_curl_m(*rig, [index, ("distal", np.array([[0., 0., .04]]))])
            for visuals in ([distal], [pad], [("distal", corners[[3, 2, 1, 0, 3, 3]])],
                            [("distal", corners[:2]), ("pad", pad_corners[1:])]):
                with self.subTest(sign=sign, links=[link for link, _ in visuals]):
                    actual = fingertip_curl_m(*rig, [index, *visuals])
                    for a, b in zip(actual, reference, strict=True):
                        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                    self.assertEqual(self._passes_gate_three(*actual), sign > 0.)

    def test_fingertip_curl_applies_radius_tolerance_to_global_maximum(self):
        rig = self._thumb_with_fixed_pad(-1.)
        index = ("index", np.array([[0., 0., .07]]))
        points = np.array([[0., 0., .04], [0., .04 - .6e-9, 0.], [.04 - 1.2e-9, 0., 0.]])
        expected = fingertip_curl_m(*rig, [index, ("distal", points[:2].mean(axis=0, keepdims=True))])
        for groups in ([points], [points[:1], points[1:]], [points[1:], points[:1]]):
            actual = fingertip_curl_m(*rig, [index, *(("distal", group) for group in groups)])
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)

    def test_fingertip_curl_is_stable_for_overlapping_corners_and_boundary_spheres(self):
        rig = self._thumb_with_fixed_pad(-1.)
        body, tree, home, _ = rig
        index = ("index", np.array([[0., 0., .07]]))
        yaw = math.radians(12.757)
        rot = euler_xyz_to_matrix(0., 0., yaw)
        pad_joint = next(j for j in body.kinematic_joints if j.name == "pad")
        rel_rot = euler_xyz_to_matrix(*pad_joint.origin_rpy_rad).T
        rel_pos = -(rel_rot @ np.asarray(pad_joint.origin_xyz_m, dtype=float))
        big = np.array(list(product((-.015, .015), (-.015, .015), (-.01, .01)))) @ rot.T + np.array([0., 0., .0085])
        pad_big = big @ rel_rot.T + rel_pos
        for corner_span in ((0., .015), (0., -.015)):
            corner = np.array(list(product(corner_span, corner_span, (-.01, .01)))) @ rot.T + np.array([0., 0., .0085])
            pad_corner = corner @ rel_rot.T + rel_pos
            distal_box = fingertip_curl_m(*rig, [index, ("distal", big), ("distal", corner)])
            for variant in ([("pad", pad_big), ("pad", pad_corner)], [("distal", big), ("pad", pad_corner)]):
                actual = fingertip_curl_m(*rig, [index, *variant])
                for a, b in zip(actual, distal_box, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertFalse(self._passes_gate_three(*actual))
            self.assertFalse(self._passes_gate_three(*distal_box))
        for pair in (np.array([[1e-9, 0., .025], [0., .025, 0.]]), np.array([[0., -1e-9, .025], [0., .025, 0.]])):
            for base_xyz in ((0., 0., 0.), (.02, 0., 0.)):
                pose = Pose7D(base_xyz, body.base_pose_world.quat_wxyz)
                shifted_body = EmbodimentPublicSpec(
                    body.embodiment_id, body.side, pose, body.joint_names, body.joint_limits_rad,
                    body.palm_link, body.fingertip_links, body.arm_dof, body.hand_dof, body.kinematic_joints)
                shifted_rig = (shifted_body, tree, home, tree.link_transforms(home, pose))
                distal_pair = fingertip_curl_m(*shifted_rig, [index, ("distal", pair), ("distal", np.array([[0., 0., .025]]))])
                pad_pair = fingertip_curl_m(*shifted_rig, [index, ("distal", pair), ("pad", np.array([[0., .007, 0.]]))])
                for a, b in zip(distal_pair, pad_pair, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0.)
                self.assertEqual(self._passes_gate_three(*distal_pair), self._passes_gate_three(*pad_pair))
        c1, c2 = np.array([0., 0., .022]), np.array([0., 0., -.021999999])
        p1, p2 = rel_rot @ c1 + rel_pos, rel_rot @ c2 + rel_pos
        distal_sp = fingertip_curl_m(*rig, [index, ("distal", _RoundVisual(c1, .005)), ("distal", _RoundVisual(c2, .005))])
        for variant in ([("pad", _RoundVisual(p1, .005)), ("pad", _RoundVisual(p2, .005))],
                        [("distal", _RoundVisual(c1, .005)), ("pad", _RoundVisual(p2, .005))]):
            actual = fingertip_curl_m(*rig, [index, *variant])
            for a, b in zip(actual, distal_sp, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=0.)
            self.assertEqual(self._passes_gate_three(*actual), self._passes_gate_three(*distal_sp))
        for band in (np.array([[0., 0., .037], [0., .037000001, 0.]]),
                     np.array([[0., 0., .037], [0., .037000001, 0.], [.91e-9, 0., .037]])):
            overlap = np.array([[0., 0., .037]])
            pad_overlap = overlap @ rel_rot.T + rel_pos
            distal_band = fingertip_curl_m(*rig, [index, ("distal", band), ("distal", overlap)])
            for variant in ([("distal", band), ("pad", pad_overlap)],
                            [("distal", band), ("distal", overlap + np.array([[1e-20, 0., 0.]]))]):
                actual = fingertip_curl_m(*rig, [index, *variant])
                for a, b in zip(actual, distal_band, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertEqual(self._passes_gate_three(*actual), self._passes_gate_three(*distal_band))
        tight = np.array([[.02, 0., .0182071], [.0200009103, 0., .0182061]])
        mid_ref = fingertip_curl_m(*rig, [index, ("distal", tight.mean(axis=0, keepdims=True))])
        for variant in (tight, tight[[1, 0, 1]]):
            actual = fingertip_curl_m(*rig, [index, ("distal", variant)])
            for a, b in zip(actual, mid_ref, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
            self.assertFalse(self._passes_gate_three(*actual))
        h = 2.6162950903902258e-8
        sym_a = fingertip_curl_m(*rig, [index, ("distal", np.array([[h, 0., .037], [0., .037, 0.], [-h, 0., .037]]))])
        sym_b = fingertip_curl_m(*rig, [index, ("distal", np.array([[h + 1e-20, 0., .037], [0., .037, 0.], [-h - 1e-20, 0., .037]]))])
        for a, b in zip(sym_a, sym_b, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
        for h in (5e-10, 2e-10):
            for angle in (0., math.pi / 4):
                with self.subTest(narrow_half_width=h, rot_z=angle):
                    rz = euler_xyz_to_matrix(0., 0., angle)
                    narrow = np.array([[-.04, 0., .01820651942], [.04, h, .01820651942], [.04, -h, .01820651942]]) @ rz.T
                    nar_ref = fingertip_curl_m(*rig, [index, ("distal", np.array([[0., 0., .01820651942]]))])
                    for perm in permutations(range(3)):
                        nar_p = fingertip_curl_m(*rig, [index, ("distal", narrow[list(perm)])])
                        for a, b in zip(nar_p, nar_ref, strict=True):
                            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                        self.assertEqual(self._passes_gate_three(*nar_p), self._passes_gate_three(*nar_ref))
        r1 = euler_xyz_to_matrix(0., 0., 1.)
        for label, cloud in (
            ("narrow_tet_rot", np.array([[-.04, 5e-8, .02], [-.04, -5e-8, .02], [.04, 5e-8, .02 + 1e-9], [.04, -5e-8, .02 - 1e-9]]) @ r1.T),
            ("twisted_tet", np.array([[-.04, 1e-8, .02], [-.04, -1e-8, .02], [.04, 1e-8, .02 + 5e-10], [.04, -1e-8, .02 - 5e-10]])),
            ("twisted_face_rot", np.array([[-.04, .01, 0.], [-.04, -.01, 0.], [.04, .01, 5e-10], [.04, -.01, -5e-10]]) @ r1.T),
        ):
            with self.subTest(case=label):
                ref = fingertip_curl_m(*rig, [index, ("distal", cloud)])
                for perm in permutations(range(4)):
                    cur = fingertip_curl_m(*rig, [index, ("distal", cloud[list(perm)])])
                    for a, b in zip(cur, ref, strict=True):
                        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
        for d in (1e-12, 5.906116482e-10, 5e-5):
            near_c = np.array([0., 0., d])
            pad_c = rel_rot @ near_c + rel_pos
            with self.subTest(round_kind="sphere", distance=d):
                sp_a = fingertip_curl_m(*rig, [index, ("distal", _RoundVisual(near_c, .02))])
                sp_b = fingertip_curl_m(*rig, [index, ("pad", _RoundVisual(pad_c, .02))])
                for a, b in zip(sp_a, sp_b, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertEqual(self._passes_gate_three(*sp_a), self._passes_gate_three(*sp_b))
            with self.subTest(round_kind="cylinder", distance=d):
                ax = np.array([1., 0., 0.])
                cy_a = fingertip_curl_m(*rig, [index, ("distal", _RoundVisual(near_c, .02, ax, .01))])
                cy_b = fingertip_curl_m(*rig, [index, ("pad", _RoundVisual(pad_c, .02, rel_rot @ ax, .01))])
                for a, b in zip(cy_a, cy_b, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertEqual(self._passes_gate_three(*cy_a), self._passes_gate_three(*cy_b))
        with self.subTest(case="overlapping_round_permutations"):
            z0 = .00910325971
            cyls = [("distal", _RoundVisual(np.array([x, y, z0]), .02, np.array([0., 0., 1.]), z0))
                    for x, y in ((-5.5e-5, 0.), (5.5e-5, 5e-11), (5.5e-5, -5e-11))]
            ref_ov = fingertip_curl_m(*rig, [index, *cyls])
            for perm in permutations(range(3)):
                cur_ov = fingertip_curl_m(*rig, [index, *(cyls[i] for i in perm)])
                for a, b in zip(cur_ov, ref_ov, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertEqual(self._passes_gate_three(*cur_ov), self._passes_gate_three(*ref_ov))
            for sp_r in (.02, .08, .2):
                sps = [("distal", _RoundVisual(np.array([1e-10 * math.cos(a), 1e-10 * math.sin(a), 0.]), sp_r))
                       for a in (0., 2. * math.pi / 3., 4. * math.pi / 3.)]
                ref_sym = fingertip_curl_m(*rig, [index, ("distal", np.zeros((1, 3)))])
                for perm in permutations(range(3)):
                    cur_sym = fingertip_curl_m(*rig, [index, *(sps[i] for i in perm)])
                    for a, b in zip(cur_sym, ref_sym, strict=True):
                        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
            near_eq_pts = np.array([[1e-10 * math.cos(a), 1e-10 * math.sin(a), 0.]
                                    for a in (0., 2. * math.pi / 3., 4. * math.pi / 3.)])
            near_eq_r = np.array([.02, .02 + 1e-11, .02 - 1e-11])
            near_eq_c = _weighted_sphere(near_eq_pts, np.ones(3), near_eq_r)
            self.assertIsNotNone(near_eq_c)
            near_eq_vals = np.linalg.norm(near_eq_pts - near_eq_c, axis=1) + near_eq_r
            self.assertLess(float(near_eq_vals.max() - near_eq_vals.min()), 1e-14)
            tri3 = np.array([[-.04, 0., .02], [.04, 1e-8, .02], [.04, -1e-8, .02]])
            rmax = float(np.linalg.norm(tri3[1]))
            ax_cy = ("distal", _RoundVisual(np.array([0., 0., math.sqrt(rmax**2 - .005**2) / 2.]),
                                            .005, np.array([0., 0., 1.]), math.sqrt(rmax**2 - .005**2) / 2.))
            mix_ref = fingertip_curl_m(*rig, [index, ("distal", tri3), ax_cy])
            for perm in permutations(range(3)):
                mix_p = fingertip_curl_m(*rig, [index, ax_cy, ("distal", tri3[list(perm)])])
                for a, b in zip(mix_p, mix_ref, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
        with self.subTest(case="duplicate_and_negligible_weight_invariance"):
            z_tw = .01820651925
            tw = np.array([[-.04, .01, z_tw], [-.04, -.01, z_tw],
                           [.04, .01, z_tw + 5e-10], [.04, -.01, z_tw - 5e-10]]) @ euler_xyz_to_matrix(0., 0., .92).T
            tw_ref = fingertip_curl_m(*rig, [index, ("distal", tw)])
            tw_dup = fingertip_curl_m(*rig, [index, ("distal", tw[[0, 1, 2, 3, 1]])])
            tw_sp = fingertip_curl_m(*rig, [index, ("distal", tw),
                                            ("distal", _RoundVisual(np.zeros(3), .045071912021064184))])
            for variant in (tw_dup, tw_sp):
                for a, b in zip(variant, tw_ref, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                self.assertEqual(self._passes_gate_three(*variant), self._passes_gate_three(*tw_ref))
            for w_eps in (1e-7, 1e-8, 1e-12):
                d_w = 1.5 * w_eps * .02
                self.assertIsNone(_weighted_sphere(np.array([[-d_w, 0., 0.], [d_w, 0., 0.], [0., d_w, 0.]]),
                                                   np.array([1., 1., w_eps]), np.array([0., 0., .02])))
            for w_eps in (1e-8, 1e-10, 1e-12):
                d_g = 2.5e-2 * w_eps
                gen_pts = np.array([[-d_g, 0., 0.], [d_g, 0., 0.], [0., .01, 0.]])
                gen_w = np.array([1., 1., w_eps])
                gen_r = np.array([0., 0., .02])
                gen_c = _weighted_sphere(gen_pts, gen_w, gen_r)
                self.assertIsNotNone(gen_c)
                gen_vals = gen_w * (np.linalg.norm(gen_pts - gen_c, axis=1) + gen_r)
                self.assertLess(float((gen_vals.max() - gen_vals.min()) / gen_vals.max()), 1e-12)
            z_co = .01820651953
            for r_co in (.025, .025027):
                x_co = math.sqrt(r_co**2 - z_co**2)
                co_pts = np.array([[x_co, -7e-11, z_co], [x_co, 7e-11, z_co]])
                co_out = fingertip_curl_m(*rig, [index, ("distal", co_pts),
                                                 ("distal", _RoundVisual(np.zeros(3), r_co - 1.2e-9))])
                self.assertFalse(self._passes_gate_three(*co_out))
            z_tan = .018206519418
            for r_tan in (.025024, .025027):
                x_tan = math.sqrt(r_tan**2 - z_tan**2)
                tan_pts = np.array([[x_tan, -1.6582e-10, z_tan], [x_tan, 1.6582e-10, z_tan]])
                tan_out = fingertip_curl_m(*rig, [index, ("distal", tan_pts),
                                                  ("distal", _RoundVisual(np.zeros(3), r_tan - 1.2e-9))])
                self.assertTrue(self._passes_gate_three(*tan_out))
        with self.subTest(case="contained_internally_tangent_round"):
            outer_sp = ("distal", _RoundVisual(np.zeros(3), .04))
            inner_sp = ("distal", _RoundVisual(np.array([0., 0., .02]), .02))
            ref_sp = fingertip_curl_m(*rig, [index, outer_sp])
            union_sp = fingertip_curl_m(*rig, [index, outer_sp, inner_sp])
            for a, b in zip(union_sp, ref_sp, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
            self.assertEqual(self._passes_gate_three(*union_sp), self._passes_gate_three(*ref_sp))
            outer_cy = ("distal", _RoundVisual(np.zeros(3), .03, np.array([0., 0., 1.]), .04))
            rim_pt = ("distal", np.array([[.03, 0., .04]]))
            ref_cy = fingertip_curl_m(*rig, [index, outer_cy])
            union_cy = fingertip_curl_m(*rig, [index, outer_cy, rim_pt])
            for a, b in zip(union_cy, ref_cy, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
        angles = np.linspace(0., 2. * math.pi, 20000, endpoint=False)
        ring = np.column_stack((.01 * np.cos(angles), .01 * np.sin(angles), np.full(len(angles), .03)))
        ring_out = fingertip_curl_m(*rig, [index, ("distal", ring)])
        center_out = fingertip_curl_m(*rig, [index, ("distal", np.array([[0., 0., .03]]))])
        for a, b in zip(ring_out, center_out, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)

    def test_audit_uses_physical_fingertips_for_orientation_and_reach(self):
        zero = (0., 0., 0.)
        limits = ((-1., 1.), (0., 1.), (0., 1.))
        results = []
        for shift in (0., .03):
            joints = (
                KinematicJointSpec("right_arm_j1", "right_arm_base", "right_canonical_flange", "revolute", (0., 0., .3), zero, (0., 0., 1.), limits[0]),
                KinematicJointSpec("right_conn", "right_canonical_flange", "right_canonical_wrist", "fixed", zero, (0., 0., math.pi)),
                KinematicJointSpec("right_wrist", "right_canonical_wrist", "right_hand_palm", "fixed", zero, zero),
                KinematicJointSpec("right_hand_thumb", "right_hand_palm", "right_hand_thumb", "revolute", (0., -.03, .05), zero, (0., 1., 0.), limits[1]),
                KinematicJointSpec("right_hand_index", "right_hand_palm", "right_hand_index", "revolute", (0., .02, .05), zero, (0., 1., 0.), limits[2]),
                KinematicJointSpec("right_hand_tip_j", "right_hand_index", "right_hand_tip", "fixed", (0., shift, .05), zero),
            )
            body = EmbodimentPublicSpec("mod", "right", Pose7D(zero, (1., 0., 0., 0.)),
                                        ("right_arm_j1", "right_hand_thumb", "right_hand_index"), limits,
                                        "right_hand_palm", ("right_hand_thumb", "right_hand_tip"),
                                        1, 2, joints,
                                        (("right_arm_base", zero, .01), ("right_hand_palm", zero, .01)))
            tree = kinematic_tree_from_embodiment(body)
            home = (0., 0., 0.)
            frames = tree.link_transforms(home, body.base_pose_world)
            visuals = [
                ("right_hand_thumb", np.array([[0., 0., .04]])),
                ("right_hand_tip", np.array([[0., -shift, 0.]])),
            ]
            curl = fingertip_curl_m(body, tree, home, frames, visuals)
            spheres = _world_spheres(body, frames)
            results.append(audit(Path("xarm7__straight_0deg__xhand.urdf"), body, frames, visuals, spheres, curl))
        for metric in ("finger_deg", "palm_deg", "tip_m", "gates"):
            if metric == "gates":
                self.assertEqual(results[0][metric], results[1][metric])
            else:
                self.assertAlmostEqual(results[0][metric], results[1][metric], places=12)

    def test_fingertip_curl_compares_symmetric_round_surfaces_at_their_true_radius(self):
        rig = self._thumb_with_fixed_pad(-1.)
        index = ("index", np.array([[0., 0., .07]]))
        shorter = ("tip", np.array([[0., .031, 0.]]))
        axis = np.array([0., 0., 1.])
        for shape, centroid in (
            (_RoundVisual(np.zeros(3), .05), np.zeros(3)),
            (_RoundVisual(np.zeros(3), .03, axis, .04), np.zeros(3)),
            (_RoundVisual(.01 * axis, .03, axis, .03), .04 * axis),
            (_RoundVisual(np.array([.01, 0., 0.]), .02, axis, .04), np.array([.03, 0., 0.])),
        ):
            with self.subTest(shape=shape):
                expected = fingertip_curl_m(*rig, [index, ("distal", centroid[None, :])])
                actual = fingertip_curl_m(*rig, [index, shorter, ("distal", shape)])
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)

    def test_gate_three_rejects_inverted_distal_thumb_when_fixed_tip_still_moves_inward(self):
        index = ("index", np.array([[0., 0., .07]]))
        distal = ("distal", np.array([[0., 0., -.01], [0., 0., .04]]))
        for sign in (1., -1.):
            with self.subTest(distal_sign=sign):
                body, tree, home, frames = self._thumb_with_fixed_pad(sign)
                marker = fingertip_curl_m(body, tree, home, frames, [index])
                self.assertTrue(self._passes_gate_three(*marker))
                initial, closed, target = fingertip_curl_m(body, tree, home, frames, [index, distal])
                np.testing.assert_allclose(target, (0., -.06, 0.), atol=1e-12)
                proximal_rad = .55 * body.joint_limits_rad[0][1]
                for displacement, angle in ((initial, .3), (closed, .55)):
                    expected_m = -.03 * math.sin(proximal_rad) - .04 * math.sin(proximal_rad + sign * angle)
                    self.assertAlmostEqual(displacement[0, 1], expected_m)
                self.assertEqual(self._passes_gate_three(initial, closed, target), sign > 0.)

    def test_gate_three_is_invariant_to_rotated_fixed_pad_visual_attachment(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pad.urdf"
        index = ("index", np.array([[0., 0., .07]]))
        marker = ("tip", np.zeros((1, 3)))
        for geometry in ('<box size=".002 .002 .05"/>', '<mesh filename="pad.stl"/>',
                         '<sphere radius=".025"/>', '<cylinder radius=".001" length=".05"/>'):
            path.write_text(
                '<robot><link name="distal"><visual><origin xyz=".001 .001 .015"/>'
                f'<geometry>{geometry}</geometry></visual></link>'
                f'<link name="pad"><visual><origin xyz=".001 -.003 -.001" rpy="{-math.pi / 2} 0 0"/>'
                f'<geometry>{geometry}</geometry></visual></link></robot>'
            )
            with patch("verify_robots._vertices", return_value=np.array([[0., 0., -.025], [0., 0., .025]])):
                distal, pad = _visual_points(path)
            for sign in (1., -1.):
                with self.subTest(geometry=geometry, distal_sign=sign):
                    rig = self._thumb_with_fixed_pad(sign)
                    reference = fingertip_curl_m(*rig, [index, distal])
                    self.assertEqual(self._passes_gate_three(*reference), sign > 0.)
                    for visuals in ([index, pad], [index, marker, pad], [index, marker, distal]):
                        actual = fingertip_curl_m(*rig, visuals)
                        for a, b in zip(actual, reference, strict=True):
                            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0.)
                        self.assertEqual(self._passes_gate_three(*actual), sign > 0.)

    def test_fingertip_curl_rejects_fixed_cycle_even_with_tip_visual(self):
        zero = (0., 0., 0.)
        joints = (KinematicJointSpec("pad", "tip", "pad", "fixed", zero, zero),
                  KinematicJointSpec("tip", "pad", "tip", "fixed", zero, zero))
        body = SimpleNamespace(kinematic_joints=joints, fingertip_links=("tip",))
        with self.assertRaisesRegex(ValueError, "fixed joint cycle"):
            fingertip_curl_m(body, None, (), {}, [("tip", np.zeros((1, 3)))])

    def test_gate_three_accepts_inward_retraction_above_home_on_bent_45(self):
        wrist = np.eye(4)
        s = math.sqrt(.5)
        wrist[:3, 0] = (-s, 0., -s)
        wrist[:3, 2] = (s, 0., -s)
        initial = np.array([[0., -.01, 0.], [-.02, 0., -.01]])
        closed = np.array([[0., -.03, 0.], [-.1, 0., .02]])
        target = np.array([0., -.06, 0.])
        self.assertTrue(gate_results(.1, 0., .01, 0., 0., 0., .3, connector="bent_45deg",
                                     **_curl_metrics(initial, closed, target, wrist, np.eye(3)))[2])

    def test_box_shoulder_clearance_only_covers_calibrated_l30_assemblies(self):
        from cap_sandbox_train import _box_shoulder_rad
        for deep, expected in ((False, 10), (True, 14)):
            changed = {rig for rig in matrix() if _box_shoulder_rad(rig + "_right", deep)}
            self.assertEqual(len(changed), expected)
            self.assertTrue(all(rig.endswith("__linkerhand_l30") for rig in changed))
            self.assertFalse(any(rig.startswith(("kuka__", "xarm7__")) for rig in changed))
        self.assertEqual(_box_shoulder_rad("ur5e__bent_45deg__linkerhand_l30_right", False), 0.)
        self.assertEqual(_box_shoulder_rad("xhand", True), 0.)

    def test_clutter_home_clears_z1_l30_without_mutating_the_cached_installation(self):
        from cap_sandbox_train import _rig_fields

        key = "z1__sharpa_wrist__linkerhand_l30"
        home = ARMS["z1"].home_rad
        limits = ((-math.pi, math.pi),) * len(home)
        body = SimpleNamespace(embodiment_id=key + "_right", joint_limits_rad=limits)
        rig = SimpleNamespace(embodiments=(body,), homes=(home,), digests=("digest",))
        adjusted, = _rig_fields(rig, {}, task="T3")["initial_robot_q"]
        self.assertAlmostEqual(adjusted[1], home[1] - .5)
        self.assertEqual(adjusted[:1] + adjusted[2:], home[:1] + home[2:])
        self.assertEqual(rig.homes, (home,))
        for task in ("T5", "T6", "T7"):
            self.assertEqual(_rig_fields(rig, {}, task=task)["initial_robot_q"], (home,))
        for other in ("z1__straight_0deg__linkerhand_l30", "z1__sharpa_wrist__wuji", "panda__sharpa_wrist__linkerhand_l30"):
            body.embodiment_id = other + "_right"
            self.assertEqual(_rig_fields(rig, {}, task="T3")["initial_robot_q"], (home,))
        body.embodiment_id = key + "_right"
        body.joint_limits_rad = (limits[0], (home[1] - .1, home[1]), *limits[2:])
        with self.assertRaisesRegex(ValueError, "shoulder outside joint limits"):
            _rig_fields(rig, {}, task="T3")

    def test_ur10e_clutter_clearance_is_limited_to_the_straight_l30_single_arm(self):
        from cap_sandbox_train import _rig_fields

        home = ARMS["ur10e"].home_rad
        limits = ((-math.pi, math.pi),) * len(home)
        body = SimpleNamespace(embodiment_id="ur10e__straight_0deg__linkerhand_l30_right", joint_limits_rad=limits)
        rig = SimpleNamespace(embodiments=(body,), homes=(home,), digests=("digest",))
        adjusted, = _rig_fields(rig, {}, task="T3")["initial_robot_q"]
        self.assertAlmostEqual(adjusted[1], home[1] - .35)
        self.assertEqual(adjusted[:1] + adjusted[2:], home[:1] + home[2:])
        self.assertEqual(rig.homes, (home,))
        for task in ("T1", "T5", "T6", "T7"):
            self.assertEqual(_rig_fields(rig, {}, task=task)["initial_robot_q"], (home,))
        paired = SimpleNamespace(embodiments=(body, body), homes=(home, home), digests=("a", "b"))
        self.assertEqual(_rig_fields(paired, {}, task="T3")["initial_robot_q"], paired.homes)
        for other in ("ur10e__bent_45deg__linkerhand_l30", "ur10e__straight_0deg__wuji",
                      "ur5e__straight_0deg__linkerhand_l30"):
            body.embodiment_id = other + "_right"
            self.assertEqual(_rig_fields(rig, {}, task="T3")["initial_robot_q"], (home,))
        body.embodiment_id = "ur10e__straight_0deg__linkerhand_l30_right"
        body.joint_limits_rad = (limits[0], (home[1] - .1, home[1]), *limits[2:])
        with self.assertRaisesRegex(ValueError, "shoulder outside joint limits"):
            _rig_fields(rig, {}, task="T3")

    def test_single_arm_clearance_adjustment_preserves_all_dual_homes(self):
        changed = set()
        for key in matrix():
            arm, connector, hand = components(key)
            original = arm.home_rad
            dual = arm.dual_home_rad if arm.dual_home_rad is not None else original
            self.assertEqual(arm_home_rad(key, arm, True), dual)
            home = arm_home_rad(key, arm, False)
            if home != original:
                changed.add(key)
                self.assertEqual((arm.arm_id, hand.hand_id), ("kuka", "linkerhand_l30"))
                self.assertEqual(home[:1] + home[2:], original[:1] + original[2:])
                self.assertAlmostEqual(original[1] - home[1], 0.5)
        self.assertEqual(changed, {
            f"kuka__{adapter}__linkerhand_l30" for adapter in ("straight_0deg", "sharpa_wrist", "yaw_45deg")
        })
        for key in ("xhand", "shadow"):
            self.assertEqual(arm_home_rad(key, LEGACY_ARM, False), INSTALLATION["arm_home_rad"])

    def test_modular_homes_are_independent_of_frozen_installations(self):
        self.assertEqual(LEGACY_ARM.home_rad, INSTALLATION["arm_home_rad"])
        self.assertEqual(LEGACY_ARM.base_z_m, INSTALLATION["base_z_m"])
        self.assertEqual(LEGACY_ARM.dual_yaw_deg, INSTALLATION["dual_yaw_deg"])
        for key in ("shadow", "xhand"):
            self.assertEqual(HANDS[key].finger_home_rad, INSTALLATION["finger_home_rad"][key])
        self.assertEqual(len(set(matrix())), 504)
        for arm in ARMS.values():
            self.assertGreaterEqual(arm.base_z_m, .02)
        self.assertEqual(CONNECTORS["straight_0deg"].origin_rpy_rad, (0., 0., math.pi))

    def test_leap_vendor_long_axis_and_flexion_align_on_both_sides(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        arm, mount, hand = components("xarm7__yaw45__leap")
        (root / arm.urdf_relpath).write_text('<robot><link name="link7"/></robot>')
        (root / hand.urdf_relpath).write_text('<robot><link name="palm_lower"/></robot>')
        for side, sign in (("right", 1), ("left", -1)):
            model = ET.fromstring(compose(root, arm, mount, hand, side))
            wrist = model.find(f"joint[@name='{side}_wrist']")
            self.assertEqual(wrist.find("child").get("link"), side + "_hand_palm_lower")
            self.assertEqual(wrist.find("parent").get("link"), side + "_canonical_wrist")
            origin = wrist.find("origin")
            pitch = float(origin.get("rpy").split()[1])
            self.assertAlmostEqual(-math.sin(pitch), 1.)
            offset = float(origin.get("xyz").split()[2])
            self.assertAlmostEqual(offset + .1 * math.sin(pitch), 0.)
            yaw = model.find(f"joint[@name='{side}_connector']/origin")
            self.assertAlmostEqual(float(yaw.get("rpy").split()[2]), -sign * 3 * math.pi / 4)

    def test_native_leap_requires_a_complete_mount(self):
        for missing in ("joint", "parent", "child", "origin"):
            with self.subTest(missing=missing):
                model = ET.fromstring('<robot><joint name="joint_eef"><parent link="link7"/>'
                                      '<child link="palm_lower"/><origin/></joint></robot>')
                parent = model if missing == "joint" else model.find("joint")
                parent.remove(parent.find(missing))
                with self.assertRaisesRegex(ValueError, "native LEAP"):
                    align_native_leap(model)

    def test_inspire_rejects_cyclic_mimics(self):
        model = ET.fromstring('<robot><joint name="a"><mimic joint="b"/></joint>'
                              '<joint name="b"><mimic joint="a"/></joint></robot>')
        with self.assertRaisesRegex(ValueError, "cyclic Inspire mimic"):
            normalize(model, "hand_inspire_rh56")

    def test_inspire_distal_tracks_motor_through_both_affine_mimics(self):
        model = ET.fromstring(
            '<robot><joint name="middle"><mimic joint="motor" multiplier="1.5" offset="-0.1"/></joint>'
            '<joint name="distal"><mimic joint="middle" multiplier="0.5" offset="0.02"/></joint></robot>'
        )
        normalize(model, "hand_inspire_rh56")
        follower = model.find("joint[@name='distal']/mimic")
        self.assertEqual(follower.get("joint"), "motor")
        for angle in (-0.4, 0., 0.1):
            self.assertAlmostEqual(float(follower.get("multiplier")) * angle + float(follower.get("offset")),
                                   0.5 * (1.5 * angle - 0.1) + 0.02)

    def test_endpoints_and_training_share_an_unambiguous_id(self):
        case = Case("T6", "leap", "isaac", 1, 3, False)
        endpoint = "localhost:1234"
        route = parse_hand_endpoints(["xarm7__straight__leap=" + endpoint])
        self.assertEqual(route[case.hand], endpoint)
        with self.assertRaises(ValueError):
            parse_hand_endpoints(["leap=" + endpoint, case.hand + "=" + endpoint])
        for name in ("../leap", "unknown__straight__leap", "panda__straight__xhand__left"):
            with self.assertRaises(ValueError):
                canonical_id(name)

    def test_six_axis_mirrored_assembly_respects_negative_mimic_and_offset(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("environment._workbench", return_value={}))
        self.addCleanup(installation.cache_clear)
        arm = ET.Element("robot")
        ET.SubElement(arm, "link", name="base")
        hand = ET.Element("robot")
        ET.SubElement(hand, "link", name="base")

        def revolute(model, name, parent, child):
            link = ET.SubElement(model, "link", name=child)
            geometry = ET.SubElement(ET.SubElement(link, "collision"), "geometry")
            ET.SubElement(geometry, "box", size=".02 .02 .02")
            joint = ET.SubElement(model, "joint", name=name, type="revolute")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "origin", xyz="0 0.05 0")
            ET.SubElement(joint, "axis", xyz="0 0 1")
            ET.SubElement(joint, "limit", lower="-2", upper="2", velocity="1")
            return joint

        for i in range(6):
            revolute(arm, f"axis{i}", f"link{i}" if i else "base", f"link{i+1}")
        revolute(hand, "axis0", "base", "thumb")
        for name in ("thumb", "index", "middle", "ring", "pinky"):
            revolute(hand, name, "thumb" if name == "thumb" else "base", name + "_tip")
        follower = revolute(hand, "extra", "index_tip", "distal")
        ET.SubElement(follower, "mimic", joint="index", multiplier="-2", offset="1")
        ET.ElementTree(arm).write(root / "arm_xarm6.urdf")
        ET.ElementTree(hand).write(root / "hand_ability.urdf")
        key = "xarm6__yaw45__ability"
        rig = installation(root, key, True)
        right, left = rig.embodiments
        self.assertFalse(set(right.joint_names) & set(left.joint_names))
        self.assertEqual(left.joint_limits_rad[left.joint_names.index("left_hand_index")], (-.5, 1.5))
        self.assertTrue(left.link_collision_spheres)
        joints = {j.name: j for j in left.kinematic_joints}
        self.assertEqual(joints["left_hand_extra"].mimic_joint, "left_hand_index")
        self.assertEqual(joints["left_hand_index"].velocity_limit_rad_s, .5)
        self.assertEqual(joints["left_hand_index"].axis, (0., 0., -1.))
        self.assertEqual(joints["left_hand_index"].origin_xyz_m, (0., -.05, 0.))
        (root / "hand_ability.urdf").unlink()
        installation.cache_clear()
        self.assertEqual(installation(root, key, True).digests, rig.digests)

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from dg_contracts import BoundaryViolationError, InvalidContractError, Pose7D
from dg_sim._physx_rig import PhysxRig


class WorkbenchRobotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", {"AG_ROBOTS_ROOT": str(self.root)}))
        self.xhand = self.root / "xarm7_xhand_right.urdf"
        self.shadow = self.root / "xarm7_shadow_right.urdf"
        for path, mass, size in ((self.xhand, 1.2, .03), (self.shadow, 2.3, .04)):
            path.write_text(
                f'<robot><link name="base"><inertial><mass value="{mass}"/></inertial></link>'
                f'<link name="palm"><collision><geometry><box size="{size} .1 .1"/></geometry>'
                '</collision></link><link name="tip"/>'
                '<joint name="joint1" type="revolute"><parent link="base"/><child link="palm"/></joint>'
                '<joint name="right_digit" type="revolute"><parent link="palm"/><child link="tip"/></joint>'
                '</robot>'
            )

    def _rig(self, *paths: Path) -> PhysxRig:
        arms = tuple(SimpleNamespace(
            side=side, embodiment_id="xarm7_xhand_right", arm_dof=1, palm_link="palm",
            base_pose_world=Pose7D((0., 0., 0.), (1., 0., 0., 0.)),
            joint_names=("joint1", "right_digit"), joint_limits_rad=((-1., 1.),)*2,
        ) for side in ("right", "left")[:len(paths)])
        scene = SimpleNamespace(
            workbench_meshes={}, target_indices=(), embodiments=arms, robot_paths=paths,
            embodiment_urdf_sha256s=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths),
            hz=120., initial_robot_q=((0., 0.),)*len(paths), objects=(), task_metadata={},
        )
        runtime = MagicMock()
        runtime.Articulation = None
        rig = PhysxRig(runtime, scene)
        self.enterContext(patch.object(rig, "_build_table"))
        self.enterContext(patch.object(rig, "_snapshot"))
        self.enterContext(patch("dg_sim._physx_rig._robot_path", side_effect=AssertionError("discovery")))
        return rig

    def test_explicit_models_supply_both_geometry_and_masses(self):
        rig = self._rig(self.shadow, self.xhand)
        with patch.object(rig, "_body") as body:
            rig.cold_reset()
        calls = {call.args[0]: call.args for call in body.call_args_list}
        for slot, mass, width in (("right/robot0", 2.3, .04), ("left/robot1", 1.2, .03)):
            self.assertEqual(calls[f"/World/{slot}/link0_base"][3], mass)
            vertices = calls[f"/World/{slot}/link1_palm"][2][0]
            self.assertAlmostEqual(vertices[:, 0].max() - vertices[:, 0].min(), width)

    def test_workbench_uses_mass_scaled_with_collision_inertia_over_catalog_mass(self):
        rig = self._rig(self.xhand)
        rig.rt.RigidPrim = None
        rig.scene.objects = (dict(
            spawn_pose=(.4, 0., .017, 1., 0., 0., 0.), bbox_extents_m=(.03, .03, .03),
            mass_kg=.25, hidden_props=dict(mass_kg=.02), diagonal_inertia_kg_m2=(3e-6,) * 3,
        ),)
        with patch.object(rig, "_body", wraps=rig._body) as body:
            rig.cold_reset()
        self.assertEqual(body.call_args.args[0], "/World/Object0")
        self.assertEqual(body.call_args.args[3], .02)
        rig.physics.MassAPI.Apply.return_value.CreateMassAttr.assert_called_with(.02)

    def test_duplicate_right_model_uses_independent_slots_and_left_aliases(self):
        rig = self._rig(self.shadow, self.shadow)
        rig.scene.embodiments[1].joint_names = ("left_joint1", "left_digit")
        rig.cold_reset()
        right, left = rig.robots
        self.assertEqual(right.names, left.names)
        self.assertNotEqual(right.paths["palm"], left.paths["palm"])
        self.assertIsNot(right.joints["right_digit"], left.joints["right_digit"])

    def test_single_arm_robot_path_is_still_checked(self):
        rig = self._rig(self.xhand)
        del rig.scene.robot_paths
        rig.scene.robot_path = self.xhand
        rig.cold_reset()
        self.assertEqual(len(rig.robots), 1)
        rig.scene.robot_path = self.shadow
        with self.assertRaisesRegex(InvalidContractError, "SHA-256"):
            rig.cold_reset()

    def test_second_arm_mismatch_stops_before_world_or_geometry_load(self):
        rig = self._rig(self.xhand, self.shadow)
        self.shadow.write_text("<robot/>")
        with patch("dg_sim._physx_rig.load_urdf_collision_geometry") as load:
            with self.assertRaisesRegex(InvalidContractError, "left.*SHA-256"):
                rig.cold_reset()
            load.assert_not_called()
        rig.rt.World.clear_instance.assert_not_called()

    def test_each_arm_requires_a_path_and_digest(self):
        rig = self._rig(self.shadow, self.shadow)
        for field in ("robot_paths", "embodiment_urdf_sha256s"):
            with patch.object(rig.scene, field, getattr(rig.scene, field)[:1]):
                with self.assertRaises(InvalidContractError):
                    rig.cold_reset()
        rig.rt.World.clear_instance.assert_not_called()

    def test_rejects_symlink_missing_nested_and_parent_paths(self):
        rig = self._rig(self.xhand)
        link = self.root / "alias.urdf"
        link.symlink_to(self.xhand)
        nested = self.root / "nested"
        nested.mkdir()
        copy = nested / self.xhand.name
        copy.write_bytes(self.xhand.read_bytes())
        for path in (link, copy, self.root / "missing.urdf", nested / ".." / self.xhand.name):
            with self.subTest(path=path):
                rig.scene.robot_paths = (path,)
                with self.assertRaises(BoundaryViolationError):
                    rig.cold_reset()
        rig.rt.World.clear_instance.assert_not_called()

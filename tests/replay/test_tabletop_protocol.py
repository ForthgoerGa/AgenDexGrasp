import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
_CHECK = Path("experiments/tabletop/tabletop_spec.py")
_PROFILE = Path("protocols/environments/tabletop_v1.toml")
_LOCK = _PROFILE.with_suffix(".lock.json")


class TabletopProtocolReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lock = json.loads((_ROOT / _LOCK).read_text(encoding="utf-8"))
        for relative in (_CHECK, _PROFILE, _LOCK, *self.lock["protocols_sha256"]):
            dest = self.root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_ROOT / relative, dest)

    def check_profile(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-B", str(self.root / _CHECK)],
            capture_output=True, text=True, timeout=15,
        )

    def test_reference_manifest_covers_all_tasks_and_both_right_hands_without_private_data(self) -> None:
        result = self.check_profile()
        self.assertEqual(result.returncode, 0, result.stderr)
        spec = tomllib.loads((self.root / _PROFILE).read_text())
        self.assertEqual(spec["environment_id"], "tabletop_v1")
        self.assertEqual(spec["split"], "train")
        self.assertEqual(set(spec["tracks"]), {"G0", "G1", "PC0"})
        self.assertEqual(set(spec["samples"]), {"T1", "T3", "T5", "T6"})
        self.assertEqual(spec["installation"]["left_hand"], "same")
        self.assertEqual(set(spec["installation"]["finger_home_rad"]), {"xhand", "shadow"})
        expected = {
            f"tabletop_{hand}_{key}"
            for hand in ("xhand", "shadow") for samples in spec["samples"].values() for key in samples
        }
        self.assertEqual(len(expected), 26)
        self.assertEqual(set(self.lock["scenes"]), expected)
        for row in self.lock["scenes"].values():
            for field in ("scene_sha256", "contract_sha256"):
                self.assertRegex(row[field], r"^[0-9a-f]{64}$")

    def test_dual_shadow_mounts_and_v1_reference_validation(self) -> None:
        roots = [_ROOT / "experiments/tabletop", _ROOT / "packages/dg_contracts/src",
                 _ROOT / "trusted/dg_assets/src", _ROOT / "trusted/dg_records/src"]
        self.enterContext(patch.object(sys, "path", [*map(str, roots), *sys.path]))
        import environment
        import identity
        from dg_contracts import ExecutionBudget, ExecutionMode, ObservationTrack, TaskId
        from prepare import prepare_left

        robots = self.root / "robots"
        robots.mkdir()
        self.enterContext(patch.dict(os.environ, AG_ROBOTS_ROOT=str(robots)))
        self.enterContext(patch.object(environment, "_workbench", return_value={}))
        self.addCleanup(environment.installation.cache_clear)
        for hand, fingers in environment.FINGERS.items():
            robot = ET.Element("robot", name=f"xarm7_{hand}_right")
            parent = "link_base"
            ET.SubElement(robot, "link", name=parent)
            links = [*(f"link{i}" for i in range(1, 8)), environment.PALMS[hand], *environment.TIPS[hand]]
            joints = [*(f"joint{i}" for i in range(1, 8)), *(f"FFJ{i}" for i in range(len(fingers)))]
            for i, name in enumerate(joints):
                child = links[i] if i < len(links) else f"ff{i}"
                ET.SubElement(robot, "link", name=child)
                joint = ET.SubElement(robot, "joint", name=name, type="revolute")
                ET.SubElement(joint, "parent", link=parent)
                ET.SubElement(joint, "child", link=child)
                parent = child
            ET.ElementTree(robot).write(robots / f"xarm7_{hand}_right.urdf")
        prepare_left(robots)
        rig = environment.installation(robots, "shadow", True)
        xhand = environment.installation(robots, "xhand", True)
        self.assertEqual(xhand.embodiments[1].palm_link, "left_hand_link")
        right, left = rig.embodiments
        self.assertEqual(left.embodiment_id, "xarm7_shadow_left")
        self.assertEqual(left.palm_link, "left_palm")
        self.assertEqual(left.fingertip_links, ("left_thtip", "left_fftip", "left_mftip", "left_rftip", "left_lftip"))
        self.assertEqual(left.joint_names, tuple("left_" + n for n in right.joint_names))
        self.assertEqual(rig.homes, (environment.ARM + environment.FINGERS["shadow"],) * 2)
        self.assertEqual(left.hand_dof, 22)

        metadata = dict(tabletop_sample="carrier", settle_steps=240)
        scene = environment.TabletopScene(
            episode_id="tabletop_shadow_carrier", task_id=TaskId.T6, track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY, split_name="train", split_digest="train", seed_commitment="seed",
            hz=120., hold_s=1., max_steps=540, table_height_m=0., installation=rig,
            embodiments=rig.embodiments, embodiment_urdf_sha256s=rig.digests, initial_robot_q=rig.homes,
            objects=({},), target_indices=(0,), forbidden_indices=(), protected_indices=(),
            budget=ExecutionBudget(540, 45, 30., 16384), sample_root=robots.parent / "samples",
            task_metadata=dict(metadata, environment_id=identity.ENVIRONMENT_ID,
                               environment_sha256=identity.ENVIRONMENT_SHA256),
        )
        mixed = replace(rig, embodiments=(right, xhand.embodiments[1]), paths=(rig.paths[0], xhand.paths[1]),
                        digests=(rig.digests[0], xhand.digests[1]), homes=(rig.homes[0], xhand.homes[1]))
        old = replace(scene, installation=mixed, embodiments=mixed.embodiments, initial_robot_q=mixed.homes,
                      embodiment_urdf_sha256s=mixed.digests, task_metadata=scene.task_metadata.copy())
        old.task_metadata["scene_sha256"] = old.fingerprint()
        contract = dict(embodiments=[asdict(e) for e in old.embodiments], budget=asdict(old.budget),
                        instruction=old.instruction, metadata=metadata)
        record = dict(scene_sha256=old.fingerprint(), contract_sha256=identity.digest(contract))
        self.enterContext(patch.object(identity, "LOCK", {"scenes": {scene.episode_id: record}}))
        scene.task_metadata["scene_sha256"] = scene.fingerprint()
        self.assertNotEqual(scene.fingerprint(), old.fingerprint())
        scene.validate_environment()
        with self.assertRaises(ValueError):
            old.validate_environment()
        with self.assertRaises(ValueError):
            replace(scene, instruction="changed").validate_environment()
        changed = replace(scene, objects=({"mass": 2},), task_metadata=scene.task_metadata.copy())
        changed.task_metadata["scene_sha256"] = changed.fingerprint()
        with self.assertRaises(ValueError):
            changed.validate_environment()
        rig.paths[1].write_bytes(xhand.paths[1].read_bytes())
        with self.assertRaises(ValueError):
            prepare_left(robots)
        with self.assertRaises(ValueError):
            scene.validate_environment()

    def test_configuration_or_reference_digest_changes_fail_closed(self) -> None:
        for file, original, replacement in (
            (_PROFILE, 'left_hand = "same"', 'left_hand = "xhand"'),
            (_PROFILE, "base_z_m = -0.10", "base_z_m = -0.20"),
            (_PROFILE, "vertical_fov_deg = 78.0", "vertical_fov_deg = 77.0"),
            (_LOCK, self.lock["scenes"]["tabletop_shadow_multi6"]["scene_sha256"], "1" * 64),
        ):
            with self.subTest(field=original):
                path = self.root / file
                text = path.read_text()
                self.assertIn(original, text)
                path.write_text(text.replace(original, replacement))
                result = self.check_profile()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("profile or lock changed", result.stderr)
                path.write_text(text)

    def test_split_identity_task_rules_and_observation_semantics_are_pinned(self) -> None:
        for file in self.lock["protocols_sha256"]:
            with self.subTest(file=file):
                path = self.root / file
                original = path.read_text()
                if path.suffix == ".json":
                    path.write_text(json.dumps(dict(json.loads(original), split_name="other")))
                else:
                    path.write_text(original + '\nchanged = true\n')
                result = self.check_profile()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("dependency changed", result.stderr)
                path.write_text(original)

    def test_urdf_link_collision_spheres_enclose_mesh_vertices(self) -> None:
        import numpy as np

        mesh_dir = self.root / "tmp_mesh_check"
        mesh_dir.mkdir(exist_ok=True)
        obj = mesh_dir / "bar.obj"
        obj.write_text(
            "v 0 0 0\nv 0.14 0 0\nv 0.14 0.04 0\nv 0 0.04 0\n"
            "v 0 0 0.04\nv 0.14 0 0.04\nv 0.14 0.04 0.04\nv 0 0.04 0.04\n"
            "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n"
            "f 1 2 6\nf 1 6 5\nf 3 4 8\nf 3 8 7\n",
            encoding="utf-8",
        )
        urdf = mesh_dir / "bar.urdf"
        urdf.write_text(
            '<robot name="bar"><link name="base"><collision><geometry>'
            '<mesh filename="bar.obj"/></geometry></collision></link></robot>',
            encoding="utf-8",
        )
        with patch.object(sys, "path", [str(_ROOT / "experiments/tabletop"), *sys.path]):
            import environment

            spheres = environment._urdf_link_collision_spheres(urdf, mesh_dir, ET.parse(urdf).getroot())
        self.assertGreaterEqual(len(spheres), 2)
        verts = np.array([(x, y, z) for x in (0.0, 0.14) for y in (0.0, 0.04) for z in (0.0, 0.04)])
        for v in verts:
            self.assertTrue(any(np.linalg.norm(v - np.array(c)) <= r for _, c, r in spheres))

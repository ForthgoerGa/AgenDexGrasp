import hashlib
import itertools
import json
import math
import os
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from task_objects.cabinet_front_half import target_depth
from task_objects import cabinet_front_half_clutter as profile
import isaac_rpc_bridge as bridge


@dataclass(frozen=True)
class Scene:
    objects: tuple[dict, ...]
    task_metadata: dict
    track: object = bridge.ObservationTrack.G1
    budget: object = field(default_factory=lambda: SimpleNamespace(max_wall_s=30.0, max_steps=3600, max_actions=600))
    max_steps: int = 3600


def _object(role: str) -> dict:
    vertices = list(itertools.product((-.02, .02), (-.02, .02), (-.035, .035)))
    return {
        "role": role,
        "bbox_extents_m": (.04, .06, .09),
        "vertices_local_m": vertices,
        "spawn_pose": (.0, .0, .055, 1.0, 0.0, 0.0, 0.0),
    }


def _scene(target_x: float = .65, variant: str = "cabinet_clutter") -> Scene:
    objects = [_object("target")]
    objects[0]["spawn_pose"] = (target_x, 0.0, .055, 1.0, 0.0, 0.0, 0.0)
    for role, x, y in (("forbidden", .53, -.165), ("protected", .70, .165), ("distractor", .53, .165), ("distractor", .70, -.165)):
        obj = _object(role)
        obj["spawn_pose"] = (x, y, .055, 1.0, 0.0, 0.0, 0.0)
        objects.append(obj)
    return Scene(tuple(objects), {
        "cabinet_variant": variant,
        "extraction_box_aabb_m": ((.46, -.24, .02), (.80, .24, .28)),
    })


def _initial(scene: Scene) -> SimpleNamespace:
    poses = [SimpleNamespace(xyz_m=obj["spawn_pose"][:3], quat_wxyz=obj["spawn_pose"][3:]) for obj in scene.objects]
    return SimpleNamespace(object_poses=poses)


class FrontHalfClutterTests(unittest.TestCase):
    def test_prepare_scene_moves_only_target_before_settle(self):
        scene = _scene(.70)
        moved = profile.prepare_scene(scene)
        self.assertEqual(moved.task_metadata["cabinet_profile"], profile.VERSION)
        self.assertAlmostEqual(target_depth(moved, _initial(moved))[0], .625)
        self.assertEqual([obj["spawn_pose"][1] for obj in moved.objects], [obj["spawn_pose"][1] for obj in scene.objects])
        self.assertEqual([obj["spawn_pose"][0] for obj in moved.objects[1:]], [obj["spawn_pose"][0] for obj in scene.objects[1:]])

    def test_settled_boundary_is_inclusive_and_rotation_is_measured(self):
        scene = _scene(.61)
        self.assertTrue(profile.general_scene(scene, _initial(scene)))
        scene.objects[0]["vertices_local_m"] = list(itertools.product((-.02, .02), (-.04, .04), (-.035, .035)))
        scene.objects[0]["spawn_pose"] = (.61, 0.0, .055, math.sqrt(.5), 0.0, 0.0, math.sqrt(.5))
        self.assertFalse(profile.general_scene(scene, _initial(scene)))
        scene.objects[0]["spawn_pose"] = (.62, 0.0, .055, 1.0, 0.0, 0.0, 0.0)
        self.assertFalse(profile.general_scene(scene, _initial(scene)))

    def test_adjacent_float_and_front_overhang(self):
        scene = _scene(math.nextafter(.61, 1.0))
        self.assertFalse(profile.general_scene(scene, _initial(scene)))
        scene = _scene(.47)
        self.assertFalse(profile.general_scene(scene, _initial(scene)))
        scene.task_metadata["extraction_box_aabb_m"] = ((.58, -.24, .02), (.65, .24, .28))
        with self.assertRaises(ValueError):
            profile.prepare_scene(scene)

    def test_reject_ambiguous_target_and_incomplete_reset(self):
        scene = _scene(.61)
        poses = _initial(scene)
        poses.object_poses.pop()
        with self.assertRaises(ValueError):
            profile.general_scene(scene, poses)
        scene.objects[1]["role"] = "target"
        with self.assertRaises(ValueError):
            profile.prepare_scene(scene)

    def test_c60_and_variant_guards_remain_active(self):
        scene = _scene(.61)
        self.assertTrue(profile.general_scene(scene, _initial(scene)))
        scene.objects[1]["spawn_pose"] = (.53, -.10, .055, 1.0, 0.0, 0.0, 0.0)
        self.assertFalse(profile.general_scene(scene, _initial(scene)))
        self.assertFalse(profile.general_scene(_scene(.61, "cabinet_standard"), _initial(_scene(.61, "cabinet_standard"))))
        with self.assertRaises(ValueError):
            profile.prepare_scene(_scene(.61, "cabinet_standard"))

    def test_invalid_depth_and_manifest_pin(self):
        scene = _scene(.61)
        scene.task_metadata["extraction_box_aabb_m"] = ((.8, -.24, .02), (.46, .24, .28))
        with self.assertRaises(ValueError):
            profile.prepare_scene(scene)
        manifest = json.loads((ROOT / "experiments/task_objects/cabinet-front-half-clutter-v2/manifest.json").read_bytes())
        parent = ROOT / "experiments/task_objects/cabinet-front-half-v1/manifest.json"
        self.assertEqual(manifest["version"], profile.VERSION)
        self.assertEqual(manifest["parent_sha256"], hashlib.sha256(parent.read_bytes()).hexdigest())
        self.assertEqual(manifest["gate_sha256"], hashlib.sha256(Path(profile.__file__).read_bytes()).hexdigest())

    def test_bridge_moves_before_cold_reset_and_rejects_sealed(self):
        scene = _scene(.70)
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host.episode_timeout_s = 0.0
        host.sim = Mock()
        host.sim.cold_reset.side_effect = _initial
        host.projector = Mock()
        host.projector.bind_episode.side_effect = RuntimeError("projection reached")
        case = SimpleNamespace(hand="xarm6__straight_0deg__ability", seed=0)
        with patch.dict(os.environ, AG_CABINET_PROFILE=profile.VERSION):
            with self.assertRaisesRegex(RuntimeError, "projection reached"):
                host._activate_episode(owner_id="fixture", case=case, scene=scene, submission_id="fixture",
                                       cache_key=None, include_trace=False, interactive=True, lease_s=None, sealed=False)
            moved = host.sim.cold_reset.call_args.args[0]
            self.assertEqual(moved.task_metadata["cabinet_profile"], profile.VERSION)
            self.assertAlmostEqual(target_depth(moved, _initial(moved))[0], .625)
            host.sim.cold_reset.reset_mock()
            with self.assertRaisesRegex(ValueError, "TRAIN-only"):
                host._activate_episode(owner_id="fixture", case=case, scene=scene, submission_id="fixture",
                                       cache_key=None, include_trace=False, interactive=True, lease_s=None, sealed=True)
            for other, hand in ((_scene(.61, "cabinet_standard"), case.hand), (scene, "xhand"),
                                (Scene(scene.objects, scene.task_metadata, bridge.ObservationTrack.PC0), case.hand)):
                with self.assertRaisesRegex(ValueError, "Modular G1"):
                    host._activate_episode(owner_id="fixture", case=SimpleNamespace(hand=hand), scene=other,
                                           submission_id="fixture", cache_key=None, include_trace=False,
                                           interactive=True, lease_s=None, sealed=False)
            host.sim.cold_reset.assert_not_called()


if __name__ == "__main__":
    unittest.main()

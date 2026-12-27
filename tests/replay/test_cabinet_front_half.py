"""Replay synthetic Cabinet resets without reading any object split."""

import hashlib
import itertools
import json
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

EXP = Path(__file__).resolve().parents[2] / "experiments"
sys.path.insert(0, str(EXP))
import isaac_rpc_bridge as bridge
from task_objects import cabinet_clearance, cabinet_front_half


def reset(x_m, clutter=False):
    vertices = list(itertools.product((-.02, .02), (-.02, .02), (-.035, .035)))
    target = dict(role="target", vertices_local_m=vertices, bbox_extents_m=(.04, .04, .07))
    objects = [target]
    poses = [SimpleNamespace(xyz_m=(x_m, 0., .055), quat_wxyz=(1., 0., 0., 0.))]
    if clutter:
        for x, y in ((.52, .14), (.57, -.14), (.73, .0)):
            objects.insert(0, dict(target, role="distractor"))
            poses.insert(0, SimpleNamespace(xyz_m=(x, y, .055), quat_wxyz=(1., 0., 0., 0.)))
    meta = dict(extraction_box_aabb_m=((.46, -.24, .02), (.8, .24, .28)),
                cabinet_variant="cabinet_clutter" if clutter else "cabinet_standard")
    return (SimpleNamespace(objects=objects, task_metadata=meta, track=bridge.ObservationTrack.G1),
            SimpleNamespace(object_poses=poses))


class FrontHalfTests(unittest.TestCase):
    def test_midpoint_is_inclusive_in_both_variants(self):
        for clutter in (False, True):
            for x, expected in ((.61, True), (math.nextafter(.61, 1.), False), (.57, True)):
                with self.subTest(x=x, clutter=clutter):
                    scene, initial = reset(x, clutter)
                    self.assertTrue(cabinet_clearance.general_scene(scene, initial))
                    self.assertEqual(cabinet_front_half.general_scene(scene, initial), expected)

    def test_rotation_and_offset_can_put_a_vertex_beyond_midpoint(self):
        scene, initial = reset(.60)
        scene.objects[0]["vertices_local_m"] = list(itertools.product((-.02, .02), (-.04, 0.), (-.035, .035)))
        self.assertTrue(cabinet_front_half.general_scene(scene, initial))
        u = math.sqrt(.5)
        initial.object_poses[0].quat_wxyz = (u, 0., 0., u)
        self.assertAlmostEqual(cabinet_front_half.target_depth(scene, initial)[0], .64)
        self.assertFalse(cabinet_front_half.general_scene(scene, initial))

    def test_clearance_and_object_checks_still_apply(self):
        scene, initial = reset(.57, True)
        initial.object_poses[1].xyz_m = (.52, -.10, .055)
        self.assertFalse(cabinet_front_half.general_scene(scene, initial))
        initial.object_poses[1].xyz_m = (.52, -.14, .055)
        scene.objects[-1]["bbox_extents_m"] = (.04, .053, .12)
        self.assertFalse(cabinet_front_half.general_scene(scene, initial))

    def test_invalid_depth_and_missing_poses_fail_measurement(self):
        for back in (.46, .45, math.nan, math.inf):
            scene, initial = reset(.58)
            scene.task_metadata["extraction_box_aabb_m"] = ((.46, -.24, .02), (back, .24, .28))
            with self.assertRaises(ValueError):
                cabinet_front_half.general_scene(scene, initial)
        scene, initial = reset(.58)
        initial.object_poses.clear()
        with self.assertRaises(ValueError):
            cabinet_front_half.general_scene(scene, initial)

    def test_manifest_pins_parent_and_both_gates(self):
        directory = EXP / "task_objects"
        manifest = directory / cabinet_front_half.VERSION / "manifest.json"
        parent = directory / cabinet_clearance.VERSION / "manifest.json"
        meta = json.loads(manifest.read_bytes())
        self.assertEqual(meta["version"], cabinet_front_half.VERSION)
        self.assertEqual(meta["parent_sha256"], hashlib.sha256(parent.read_bytes()).hexdigest())
        for entry, gate in ((meta, cabinet_front_half), (json.loads(parent.read_bytes()), cabinet_clearance)):
            self.assertEqual(entry["gate_sha256"], hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest())

    def test_bridge_rejects_deep_reset_before_projection_only_when_enabled(self):
        scene, initial = reset(.65, True)
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host.episode_timeout_s = 0.
        host.sim = Mock()
        host.sim.cold_reset.return_value = initial
        host.projector = Mock()
        host.projector.bind_episode.side_effect = RuntimeError("projection reached")
        case = SimpleNamespace(hand="xarm6__straight_0deg__ability", seed=0)

        def activate():
            host._activate_episode(owner_id="fixture", case=case, scene=scene, submission_id="fixture",
                                   cache_key=None, include_trace=False, interactive=False, lease_s=None, sealed=False)

        with patch.dict(os.environ, AG_CABINET_PROFILE=cabinet_front_half.VERSION):
            with self.assertRaisesRegex(bridge.InvalidContractError, "outside Cabinet General"):
                activate()
            host.projector.bind_episode.assert_not_called()
            scene.track = bridge.ObservationTrack.ORACLE_CLOUD
            with self.assertRaisesRegex(ValueError, "Modular G1"):
                activate()
            scene.track = bridge.ObservationTrack.G1
            initial.object_poses[-1].xyz_m = (.59, 0., .055)
            with self.assertRaisesRegex(RuntimeError, "projection reached"):
                activate()
            initial.object_poses[-1].xyz_m = (.65, 0., .055)
            os.environ.pop("AG_CABINET_PROFILE")
            with self.assertRaisesRegex(RuntimeError, "projection reached"):
                activate()
            os.environ["AG_CABINET_PROFILE"] = "unknown"
            with self.assertRaisesRegex(ValueError, "Unknown Cabinet profile"):
                activate()


if __name__ == "__main__":
    unittest.main()

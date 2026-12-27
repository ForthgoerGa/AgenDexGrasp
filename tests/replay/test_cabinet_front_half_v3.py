import hashlib
import itertools
import json
import os
import sys
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

import isaac_rpc_bridge as bridge
from task_objects import cabinet_front_half_v3 as profile
from task_objects import cabinet_front_half_clutter as clutter
from task_objects.cabinet_front_half import target_depth


@dataclass(frozen=True)
class Scene:
    objects: tuple[dict, ...]
    task_metadata: dict
    split_name: str
    task_id: object = bridge.TaskId.T7
    track: object = bridge.ObservationTrack.G1


def fixture(multi=False, split="train"):
    def obj(x, y, role):
        return dict(role=role, bbox_extents_m=(.04, .04, .07),
                    vertices_local_m=list(itertools.product((-.02, .02), (-.02, .02), (-.035, .035))),
                    spawn_pose=(x, y, .055, 1., 0., 0., 0.))

    objects = [obj(.69 if multi else .57, 0., "target")]
    if multi:
        objects.extend([obj(.53, -.17, "forbidden"), obj(.55, .17, "protected"),
                        obj(.74, -.17, "distractor"), obj(.74, .17, "distractor")])
    return Scene(tuple(objects), dict(cabinet_variant="cabinet_clutter" if multi else "cabinet_standard",
                                     extraction_box_aabb_m=((.46, -.24, .02), (.80, .24, .28))), split)


def reset(scene):
    return SimpleNamespace(object_poses=[SimpleNamespace(xyz_m=o["spawn_pose"][:3], quat_wxyz=o["spawn_pose"][3:])
                                         for o in scene.objects])


class ModularCabinetFrontTests(unittest.TestCase):
    def test_manifest_pins_both_placement_and_predecessor_chain(self):
        directory = Path(profile.__file__).parent
        manifest = json.loads((directory / profile.VERSION / "manifest.json").read_bytes())
        self.assertEqual(manifest["version"], profile.VERSION)
        self.assertEqual(manifest["gate_sha256"], hashlib.sha256(Path(profile.__file__).read_bytes()).hexdigest())
        parent = directory / clutter.VERSION / "manifest.json"
        self.assertEqual(manifest["parent_sha256"], hashlib.sha256(parent.read_bytes()).hexdigest())

    def test_standard_spawn_is_unchanged_and_certified_after_reset(self):
        scene = fixture()
        prepared = profile.prepare_scene(scene)
        self.assertEqual(scene.objects, prepared.objects)
        self.assertNotIn("cabinet_profile", scene.task_metadata)
        self.assertEqual(prepared.task_metadata["cabinet_profile"], profile.VERSION)
        self.assertFalse(profile.general_scene(scene, reset(scene)))
        for x, expected in ((.61, True), (.6100001, False)):
            initial = reset(prepared)
            initial.object_poses[0].xyz_m = (x, 0., .055)
            self.assertEqual(profile.general_scene(prepared, initial), expected)

    def test_clutter_uses_the_pilot_translation_and_both_shelf_bounds(self):
        scene = fixture(True)
        moved = profile.prepare_scene(scene)
        self.assertEqual(moved.objects, clutter.prepare_scene(scene).objects)
        self.assertEqual(moved.objects[1:], scene.objects[1:])
        self.assertEqual(moved.objects[0]["spawn_pose"][1:], scene.objects[0]["spawn_pose"][1:])
        self.assertAlmostEqual(target_depth(moved, reset(moved))[0], .625)
        self.assertTrue(profile.general_scene(moved, reset(moved)))
        for x in (.479, .611):
            initial = reset(moved)
            initial.object_poses[0].xyz_m = (x, 0., .055)
            self.assertFalse(profile.general_scene(moved, initial))

    def test_strict_clearance_and_target_dimensions_apply_to_both_variants(self):
        for multi in (False, True):
            scene = profile.prepare_scene(fixture(multi))
            state = reset(scene)
            state.object_poses[0].xyz_m = (.57, .1600001, .055)
            self.assertFalse(profile.general_scene(scene, state))
            for bad in ((.01, .04, .07), (.03, .06, .09)):
                scene.objects[0]["bbox_extents_m"] = bad
                self.assertFalse(profile.general_scene(scene, reset(scene)))

    def test_wrong_variant_and_second_placement_are_rejected(self):
        for scene in (replace(fixture(True), objects=fixture().objects),
                      replace(fixture(), task_metadata={"cabinet_variant": "other"}),
                      profile.prepare_scene(fixture(True))):
            with self.assertRaises(ValueError):
                profile.prepare_scene(scene)

    def demo(self, scene, *, sealed, hand="xarm6__straight_0deg__ability", reset_fn=reset):
        self.host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        self.host.episode_timeout_s = 0.0
        self.host.sim = Mock()
        self.host.sim.cold_reset.side_effect = reset_fn
        self.host.projector = Mock()
        self.host.projector.bind_episode.side_effect = RuntimeError("projection reached")
        case = SimpleNamespace(hand=hand, seed=1, partition="sealed-test" if sealed else "train")
        with patch.dict(os.environ, AG_CABINET_PROFILE=profile.VERSION):
            self.host._activate_episode(owner_id="fixture", case=case, scene=scene, submission_id="fixture",
                                        cache_key=None, include_trace=False, interactive=False, lease_s=None, sealed=sealed)

    def test_synthetic_survey_and_bridge_agree_on_prepared_geometry(self):
        for sealed, multi in itertools.product((False, True), repeat=2):
            scene = fixture(multi, "sealed-test" if sealed else "train")
            with self.assertRaisesRegex(RuntimeError, "projection reached"):
                self.demo(scene, sealed=sealed)
            prepared = profile.prepare_scene(scene)
            self.host.sim.cold_reset.assert_called_once_with(prepared)
            self.assertEqual(self.host.projector.bind_episode.call_args.args[0], prepared)

    def test_bridge_rejects_wrong_rig_track_task_and_partition_before_reset(self):
        scene = fixture()
        for args, hand in ((scene, "xhand"), (replace(scene, track=bridge.ObservationTrack.PC0), "xarm6__straight_0deg__ability"),
                           (replace(scene, task_id=bridge.TaskId.T5), "xarm6__straight_0deg__ability"),
                           (replace(scene, split_name="sealed-test"), "xarm6__straight_0deg__ability")):
            with self.assertRaisesRegex(ValueError, "Modular G1"):
                self.demo(args, sealed=False, hand=hand)
            self.host.sim.cold_reset.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Modular G1"):
            self.demo(scene, sealed=True)
        self.host.sim.cold_reset.assert_not_called()

    def test_settling_failure_never_reaches_policy_projection(self):
        def moved(scene):
            state = reset(scene)
            state.object_poses[0].xyz_m = (.62, 0., .055)
            return state

        for multi in (False, True):
            with self.assertRaisesRegex(bridge.InvalidContractError, "outside"):
                self.demo(fixture(multi), sealed=False, reset_fn=moved)
            self.host.projector.bind_episode.assert_not_called()

    def test_single_asset_route_rejects_v3_cabinet_without_touching_the_registry(self):
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host.allow_sealed_test_eval = True
        host._submission_id = "fixture"
        host.engine = "cpu"
        req = dict(op="frozen_eval_asset", split="sealed-test", engine="cpu", task="T7",
                   submission_id="fixture", asset_id="synthetic", seed=1)
        with patch.dict(os.environ, AG_CABINET_PROFILE=profile.VERSION):
            with self.assertRaisesRegex(bridge.BoundaryViolationError, "start_episode"):
                host._frozen_eval_asset(req)

    def test_server_recipe_distinguishes_v3_at_the_same_revision(self):
        with patch.dict(os.environ, AG_CABINET_PROFILE="cabinet-clearance60-v2", DG_SOURCE_REV="fixture"):
            previous = bridge.compute_server_compatibility_info()
        with patch.dict(os.environ, AG_CABINET_PROFILE=profile.VERSION, DG_SOURCE_REV="fixture"):
            active = bridge.compute_server_compatibility_info()
        self.assertNotEqual(previous.pop("scene_recipe_digest"), active.pop("scene_recipe_digest"))
        self.assertEqual(previous, active)

    def test_cache_separates_profile_from_older_conditions(self):
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host.allow_sealed_test_eval = True
        req = dict(request_id="same", op="start_episode", case=dict(task="T7", seed=1))
        with patch.dict(os.environ, AG_CABINET_PROFILE="cabinet-clearance60-v2"):
            previous = host._cache_key(req)
        with patch.dict(os.environ, AG_CABINET_PROFILE=profile.VERSION):
            self.assertNotEqual(host._cache_key(req), previous)


if __name__ == "__main__":
    unittest.main()

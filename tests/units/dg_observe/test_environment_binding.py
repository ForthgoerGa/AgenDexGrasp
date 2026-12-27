import unittest
from dataclasses import replace
from unittest.mock import patch

from dg_contracts import BoundaryViolationError, InvalidContractError, ObservationTrack
from dg_observe import TrackProjector
from dg_records import CompiledSceneSpec
from test_observe import _make_scene, _make_snapshot


class _VersionedScene(CompiledSceneSpec):
    environment_id = "tabletop_v1"

    def validate_environment(self) -> None:
        if self.task_metadata.get("environment_id") != self.environment_id:
            raise ValueError("environment mismatch")


class EnvironmentBindingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.projector = TrackProjector()
        self.legacy = _make_scene(ObservationTrack.G1, split_name="train")
        self.labelled = replace(self.legacy, task_metadata={"environment_id": "tabletop_v1"})
        self.scene = _VersionedScene(**vars(self.labelled))

    def test_validation_runs_once_per_binding_and_leaves_public_output_unchanged(self) -> None:
        expected = self.projector.bind_episode(self.legacy, seed=17)
        with patch.object(_VersionedScene, "validate_environment", autospec=True) as validate:
            self.assertEqual(self.projector.bind_episode(self.scene, seed=17), expected)
            for tick in (0, 1):
                self.projector.project(self.scene, _make_snapshot(tick), tick, self.scene.budget)
            validate.assert_called_once_with(self.scene)
            self.projector.bind_episode(self.scene, seed=17)
            self.assertEqual(validate.call_count, 2)

    def test_label_requires_a_validator_and_class_marker_survives_removed_metadata(self) -> None:
        with self.assertRaises(InvalidContractError):
            self.projector.bind_episode(self.labelled, seed=17)
        for metadata in ({}, {"environment_id": "other"}):
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, "environment mismatch"):
                self.projector.bind_episode(replace(self.scene, task_metadata=metadata), seed=17)
        with self.assertRaises(BoundaryViolationError):
            self.projector.project(self.scene, _make_snapshot(), 0, self.scene.budget)

    def test_same_episode_and_track_cannot_bypass_versioned_scene_binding(self) -> None:
        self.projector.bind_episode(self.scene, seed=17)
        for other in (replace(self.scene), self.legacy, self.labelled):
            with self.subTest(scene_type=type(other)), self.assertRaises(BoundaryViolationError):
                self.projector.project(other, _make_snapshot(), 0, other.budget)
        self.projector.bind_episode(self.legacy, seed=17)
        self.projector.project(replace(self.legacy), _make_snapshot(), 0, self.legacy.budget)
        with self.assertRaises(BoundaryViolationError):
            self.projector.project(self.scene, _make_snapshot(), 0, self.scene.budget)

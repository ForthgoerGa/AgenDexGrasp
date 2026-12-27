import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, call, patch

from dg_contracts import InvalidContractError
from dg_records import CompiledSceneSpec
from dg_sim import IsaacPhysxBackend


class _TabletopScene(SimpleNamespace):
    environment_id = "tabletop_v1"


class EnvironmentResetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = IsaacPhysxBackend()
        self.close = self.enterContext(patch.object(self.backend, "close"))
        self.load = self.enterContext(
            patch.object(self.backend, "_import_isaac_runtime", side_effect=RuntimeError("runtime boundary"))
        )
        self.fields = dict(embodiments=(object(),), objects=({},), hz=120.0)

    def test_removed_metadata_cannot_bypass_class_validation(self) -> None:
        validate = Mock(side_effect=ValueError("missing environment_id"))
        scene = _TabletopScene(**self.fields, task_metadata={}, validate_environment=validate)
        with self.assertRaisesRegex(ValueError, "missing environment_id"):
            self.backend.cold_reset(cast(CompiledSceneSpec, scene))
        validate.assert_called_once_with()
        self.close.assert_not_called()
        self.load.assert_not_called()

    def test_metadata_label_requires_callable_validator(self) -> None:
        for extra in ({}, {"validate_environment": False}):
            with self.subTest(extra=extra):
                scene = SimpleNamespace(**self.fields, task_metadata={"environment_id": "tabletop_v1"}, **extra)
                with self.assertRaisesRegex(InvalidContractError, "validate_environment"):
                    self.backend.cold_reset(cast(CompiledSceneSpec, scene))
        self.close.assert_not_called()
        self.load.assert_not_called()

    def test_valid_scene_reaches_runtime_after_validation_and_close(self) -> None:
        calls = Mock()
        calls.validate.return_value = None
        calls.attach_mock(self.close, "close")
        calls.attach_mock(self.load, "load")
        scene = _TabletopScene(
            **self.fields,
            task_metadata={"environment_id": "tabletop_v1"},
            validate_environment=calls.validate,
        )
        with self.assertRaisesRegex(RuntimeError, "runtime boundary"):
            self.backend.cold_reset(cast(CompiledSceneSpec, scene))
        self.assertEqual(calls.mock_calls, [call.validate(), call.close(), call.load()])

    def test_unversioned_scene_requires_no_validator(self) -> None:
        scene = SimpleNamespace(**self.fields, task_metadata={})
        with self.assertRaisesRegex(RuntimeError, "runtime boundary"):
            self.backend.cold_reset(cast(CompiledSceneSpec, scene))
        self.close.assert_called_once_with()
        self.load.assert_called_once_with()

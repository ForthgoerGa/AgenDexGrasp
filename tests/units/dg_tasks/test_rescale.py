import math
import unittest
from copy import deepcopy
from typing import Any

from dg_assets import compute_cap_train_fold
from dg_contracts import BoundaryViolationError, InvalidContractError
from dg_tasks import rescale_tabletop_object


def _object() -> dict[str, Any]:
    left = ((-0.02, 0.01, 0.03), (0.0, -0.01, 0.0))
    right = ((0.02, 0.01, -0.03), (0.0, 0.0, 0.01))
    return {
        "asset_id": "sample",
        "group_id": "group",
        "base_model_id": "base",
        "parent_id": "parent",
        "split_name": "train",
        "vertices_local_m": left + right,
        "mesh_pieces": (left, right),
        "bbox_extents_m": (0.04, 0.02, 0.06),
        "diagonal_inertia_kg_m2": (0.0001, 0.0002, 0.00015),
        "hidden_props": {"mass_kg": 0.25, "fixed": False, "friction": 0.6},
        "spawn_pose": (0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0),
    }


class RescaleTabletopObjectTest(unittest.TestCase):
    def test_uniform_geometry_mass_inertia_and_train_lineage(self) -> None:
        obj = _object()
        original = deepcopy(obj)
        scaled = rescale_tabletop_object(obj, 2.0)
        self.assertEqual(obj, original)
        self.assertIsNot(scaled["hidden_props"], obj["hidden_props"])
        self.assertEqual(scaled["tabletop_scale"], 2.0)
        self.assertEqual(scaled["hidden_props"], {"mass_kg": 2.0, "fixed": False, "friction": 0.6})
        self.assertEqual(scaled["diagonal_inertia_kg_m2"], (0.0032, 0.0064, 0.0048))
        self.assertEqual(scaled["bbox_extents_m"], (0.08, 0.04, 0.12))
        left = ((-0.04, 0.02, 0.06), (0.0, -0.02, 0.0))
        right = ((0.04, 0.02, -0.06), (0.0, 0.0, 0.02))
        self.assertEqual(scaled["mesh_pieces"], (left, right))
        self.assertEqual(scaled["vertices_local_m"], left + right)
        for key in ("asset_id", "group_id", "base_model_id", "parent_id", "split_name", "spawn_pose"):
            self.assertEqual(scaled[key], obj[key])
        self.assertEqual(compute_cap_train_fold(scaled["group_id"]), compute_cap_train_fold(obj["group_id"]))

    def test_successive_factors_compose_without_a_spawn_pose_or_parent(self) -> None:
        obj = _object()
        obj["parent_id"] = ""
        del obj["spawn_pose"]
        small = rescale_tabletop_object(obj, 0.5)
        self.assertEqual(rescale_tabletop_object(small, 0.5), rescale_tabletop_object(obj, 0.25))
        self.assertEqual(rescale_tabletop_object(small, 2.0), {**obj, "tabletop_scale": 1.0})

    def test_reject_nontrain_missing_identity_or_simulator_scale(self) -> None:
        obj = _object()
        for split in ("val", "sealed-test", "tier0", "", None):
            with self.subTest(split=split), self.assertRaises(BoundaryViolationError):
                rescale_tabletop_object({**obj, "split_name": split}, 1.0)
        for key in ("asset_id", "group_id", "base_model_id", "parent_id"):
            with self.subTest(key=key), self.assertRaises(InvalidContractError):
                rescale_tabletop_object({k: v for k, v in obj.items() if k != key}, 1.0)
        with self.assertRaises(InvalidContractError):
            rescale_tabletop_object({**obj, "scale": 1.0}, 1.0)
        with self.assertRaises(InvalidContractError):
            rescale_tabletop_object({**obj, "hidden_props": {**obj["hidden_props"], "scale": 1.0}}, 1.0)

    def test_reject_nonphysical_inputs_and_numeric_overflow(self) -> None:
        obj = _object()
        for factor in (False, 0.0, -1.0, math.inf, math.nan, 1e100, 1e-100):
            with self.subTest(factor=factor), self.assertRaises(InvalidContractError):
                rescale_tabletop_object(obj, factor)
        for key, value in (
            ("asset_id", " "),
            ("tabletop_scale", math.nan),
            ("vertices_local_m", ()),
            ("vertices_local_m", ((0.0, 0.0),)),
            ("mesh_pieces", ()),
            ("mesh_pieces", ((),)),
            ("mesh_pieces", (((0.0, 0.0, math.inf),),)),
            ("bbox_extents_m", (1, -1, 1)),
            ("diagonal_inertia_kg_m2", (0, 1, 1)),
            ("com_offset_m", (0.0, math.nan, 0.0)),
            ("hidden_props", {"fixed": False, "mass_kg": -1.0}),
            ("hidden_props", {"fixed": True, "mass_kg": 1.0}),
            ("hidden_props", {"fixed": False}),
            ("hidden_props", {"fixed": False, "mass_kg": 1.0, "com_x_m": math.inf}),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(InvalidContractError):
                rescale_tabletop_object({**obj, key: value}, 1.0)

    def test_scales_com_offset_and_hidden_com_axes_linearly(self) -> None:
        obj = _object()
        obj["com_offset_m"] = (0.01, -0.02, 0.005)
        obj["hidden_props"] = {**obj["hidden_props"], "com_x_m": 0.01, "com_y_m": -0.02, "com_z_m": 0.005}
        scaled = rescale_tabletop_object(obj, 1.5)
        self.assertEqual(scaled["com_offset_m"], (0.015, -0.03, 0.0075))
        self.assertAlmostEqual(scaled["hidden_props"]["com_x_m"], 0.015)
        self.assertAlmostEqual(scaled["hidden_props"]["com_y_m"], -0.03)
        self.assertAlmostEqual(scaled["hidden_props"]["com_z_m"], 0.0075)

    def test_allow_sealed_eval_preserves_sealed_split_and_keeps_default_strict(self) -> None:
        sealed = {**_object(), "split_name": "sealed-test"}
        with self.assertRaisesRegex(BoundaryViolationError, "tabletop rescaling requires a train object"):
            rescale_tabletop_object(sealed, 2.0)
        scaled = rescale_tabletop_object(sealed, 2.0, allow_sealed_eval=True)
        self.assertEqual(scaled["split_name"], "sealed-test")
        self.assertEqual(scaled["bbox_extents_m"], (0.08, 0.04, 0.12))
        self.assertEqual(scaled["hidden_props"]["mass_kg"], 2.0)
        self.assertEqual(scaled["diagonal_inertia_kg_m2"], (0.0032, 0.0064, 0.0048))
        for key in ("asset_id", "group_id", "base_model_id", "parent_id"):
            self.assertEqual(scaled[key], sealed[key])
        train_scaled = rescale_tabletop_object(_object(), 2.0, allow_sealed_eval=True)
        self.assertEqual(train_scaled["split_name"], "train")
        for split in ("val", "tier0", "", None):
            with self.subTest(split=split), self.assertRaises(BoundaryViolationError):
                rescale_tabletop_object({**_object(), "split_name": split}, 1.0, allow_sealed_eval=True)
        bad_flag: Any = 1
        with self.assertRaises(InvalidContractError):
            rescale_tabletop_object(sealed, 1.0, allow_sealed_eval=bad_flag)

import tomllib
import unittest
from pathlib import Path

from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, InvalidContractError, ObservationTrack, TaskId
from dg_tasks import (
    IN_BOX_VARIANTS, IN_CABINET_VARIANTS, TabletopTaskRules, TaskCompiler,
    in_box_task_rules, in_cabinet_task_rules, tabletop_task_rules,
)


class TabletopTaskRulesTest(unittest.TestCase):
    safety = tomllib.loads((Path(__file__).resolve().parents[3] / "protocols/safety/motion_safety_v1.toml").read_text())

    def test_compiler_horizons_and_motion_limits(self) -> None:
        compiler = TaskCompiler(AssetRegistry().load_tier0_catalog())
        for task in TaskId:
            with self.subTest(task=task):
                scene = compiler.compile_episode(task, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
                key = "T7_tabletop" if task == TaskId.T7 else task.name
                self.assertIs(scene.task_metadata["smooth_drive"], True)
                self.assertEqual(scene.task_metadata["max_robot_force_n"], 100.)
                self.assertEqual(scene.hz, self.safety["control_hz"])
                self.assertEqual(scene.max_steps, self.safety["max_steps"][key])
                limits = self.safety["dual_or_confined" if task == TaskId.T6 else "standard"]
                for name, value in (limits | self.safety["common"]).items():
                    self.assertEqual(scene.task_metadata[name], value)

    def test_confined_protocol_limits_and_horizons(self) -> None:
        for key, variants, factory in (("T7_cabinet", IN_CABINET_VARIANTS, in_cabinet_task_rules),
                                       ("T7_box", IN_BOX_VARIANTS, in_box_task_rules)):
            for variant in variants:
                rules = factory(variant)
                self.assertEqual(rules.max_steps, self.safety["max_steps"][key])
                self.assertIs(rules.metadata["smooth_drive"], True)
                for name, value in (self.safety["common"] | self.safety["dual_or_confined"]).items():
                    self.assertEqual(rules.metadata[name], value)

    def test_legacy_profile_requires_boolean(self) -> None:
        for invalid in (0, 1, "false", None):
            with self.assertRaises(InvalidContractError):
                tabletop_task_rules(TaskId.T6, legacy_v1=invalid)

    def test_locked_tabletop_rules_keep_original_metadata(self) -> None:
        for task, count, steps in ((TaskId.T5, 2, 600), (TaskId.T6, 1, 720)):
            rules = tabletop_task_rules(task, cardinality=count, legacy_v1=True)
            self.assertNotIn("smooth_drive", rules.metadata)
            self.assertEqual(rules.max_steps, steps)
            self.assertFalse(rules.metadata.keys() & (self.safety["common"] | self.safety["standard"]).keys())

    def assert_compiler_matches(self, task_id: TaskId, seed: int, rules: TabletopTaskRules) -> None:
        compiler = TaskCompiler(AssetRegistry().load_tier0_catalog())
        scene = compiler.compile_episode(task_id, "tier0", seed, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
        self.assertEqual(scene.max_steps, rules.max_steps)
        self.assertEqual(scene.budget.max_steps, rules.max_steps)
        self.assertEqual(scene.hold_s, rules.hold_s)
        self.assertEqual(scene.instruction, rules.instruction)
        self.assertEqual(scene.task_metadata, rules.metadata)
        self.assertEqual(scene.target_indices, rules.target_indices)
        self.assertEqual(scene.protected_indices, rules.protected_indices)
        self.assertEqual(scene.forbidden_indices, ())
        roles = ["target"] * len(rules.target_indices) + ["protected"] * len(rules.protected_indices)
        self.assertEqual([obj["role"] for obj in scene.objects], roles)

    def test_t5_all_target_counts_with_one_protected_neighbor(self) -> None:
        for seed, count in enumerate(range(2, 7)):
            with self.subTest(count=count):
                rules = tabletop_task_rules(TaskId.T5, cardinality=count)
                self.assertEqual(rules.max_steps, 3600)
                self.assertEqual(rules.hold_s, 1.0)
                self.assertEqual(rules.target_indices, tuple(range(count)))
                self.assertEqual(rules.protected_indices, (count,))
                self.assertEqual(
                    rules.instruction,
                    f"Grasp and lift all {count} target objects simultaneously with one hand.",
                )
                self.assertEqual(rules.metadata, {
                    "smooth_drive": True,
                    **self.safety["common"], **self.safety["standard"],
                    "bimanual": False,
                    "top_blocked": False,
                    "min_lift_m": 0.10,
                    "min_clearance_m": 0.10,
                    "fault_injection": {},
                    "variant": "multi_object_grasping",
                    "cardinality": count,
                    "min_targets_lifted": count,
                    "require_all_targets_held": True,
                    "separate_direct_vs_mediated_support": True,
                })
                if seed < 3:
                    self.assert_compiler_matches(TaskId.T5, seed, rules)
        for seed, mapped in ((3, 2), (4, 3)):
            self.assert_compiler_matches(TaskId.T5, seed, tabletop_task_rules(TaskId.T5, cardinality=mapped))

    def test_t6_handled_and_handle_free_carriers(self) -> None:
        for seed, handled, variant in ((0, True, "6A_handled_carriers"), (1, False, "6B_handle_free_bodies")):
            with self.subTest(variant=variant):
                rules = tabletop_task_rules(TaskId.T6, handled=handled)
                self.assertEqual(rules.max_steps, 1320)
                self.assertEqual(rules.hold_s, 1.0)
                self.assertEqual(rules.target_indices, (0,))
                self.assertEqual(rules.protected_indices, ())
                self.assertEqual(rules.instruction, "Use both hands symmetrically to grasp and lift the carrier level.")
                self.assertEqual(rules.metadata, {
                    "smooth_drive": True,
                    **self.safety["common"], **self.safety["dual_or_confined"],
                    "bimanual": True,
                    "top_blocked": False,
                    "min_lift_m": 0.10,
                    "min_clearance_m": 0.10,
                    "fault_injection": {},
                    "variant": variant,
                    "subtask": variant,
                    "max_tilt_deg": 10.0,
                    "require_bilateral_contact": True,
                    "load_share_ratio_bounds": [0.25, 0.75],
                })
                self.assert_compiler_matches(TaskId.T6, seed, rules)

    def test_metadata_is_fresh_for_each_call(self) -> None:
        first = tabletop_task_rules(TaskId.T6)
        second = tabletop_task_rules(TaskId.T6, handled=False)
        self.assertEqual(first, second)
        first.metadata["fault_injection"]["test"] = True
        first.metadata["load_share_ratio_bounds"].clear()
        self.assertEqual(second.metadata["fault_injection"], {})
        self.assertEqual(second.metadata["load_share_ratio_bounds"], [0.25, 0.75])
        self.assertEqual(tabletop_task_rules(TaskId.T6), second)

    def test_invalid_task_cardinality_or_carrier_type_is_rejected(self) -> None:
        with self.assertRaises(InvalidContractError):
            tabletop_task_rules(TaskId.T1)
        with self.assertRaises(InvalidContractError):
            tabletop_task_rules(TaskId.T5, cardinality=2, handled=True)
        with self.assertRaises(InvalidContractError):
            tabletop_task_rules(TaskId.T6, handled=1)
        for task, count in ((TaskId.T5, 1), (TaskId.T5, 7), (TaskId.T5, 2.0), (TaskId.T6, 2), (TaskId.T6, True)):
            with self.subTest(task=task, count=count), self.assertRaises(InvalidContractError):
                tabletop_task_rules(task, cardinality=count)

from dataclasses import dataclass
from typing import Any

from dg_contracts import InvalidContractError, TaskId


@dataclass(frozen=True)
class TabletopTaskRules:
    max_steps: int
    hold_s: float
    instruction: str
    metadata: dict[str, Any]
    target_indices: tuple[int, ...]
    protected_indices: tuple[int, ...]


def _default_task_metadata(
    bimanual: bool, *, confined: bool = False, legacy_v1: bool = False,
) -> dict[str, Any]:
    if not isinstance(legacy_v1, bool):
        raise InvalidContractError("legacy_v1 must be a boolean")
    metadata = {
        "bimanual": bimanual,
        "top_blocked": False,
        "min_lift_m": 0.10,
        "min_clearance_m": 0.10,
        "fault_injection": {},
    }
    if legacy_v1:
        return metadata
    return {
        **metadata,
        "smooth_drive": True,
        "max_cmd_arm_vel_rad_s": 1.0 if bimanual or confined else 1.2,
        "max_meas_arm_vel_rad_s": 1.25 if bimanual or confined else 1.5,
        "max_meas_arm_vel_peak_rad_s": 1.85,
        "max_cmd_hand_vel_rad_s": 2.5,
        "max_meas_hand_vel_rad_s": 3.2,
        "max_meas_hand_vel_peak_rad_s": 4.0,
        "max_cmd_arm_accel_rad_s2": 6.0,
        "max_meas_arm_accel_rad_s2": 20.0,
        "max_meas_arm_accel_peak_rad_s2": 45.0,
        "max_cmd_hand_accel_rad_s2": 15.0,
        "max_cmd_arm_jerk_rad_s3": 45.0,
        "max_rms_cmd_arm_jerk_rad_s3": 15.0,
        "max_cmd_hand_jerk_rad_s3": 120.0,
        "max_robot_force_n": 100.0,
        "max_arm_contact_n": 2.0,
        "max_arm_contact_peak_n": 5.0,
        "max_table_contact_n": 20.0,
        "max_table_contact_peak_n": 35.0,
        "max_hand_impact_n": 35.0,
        "max_hand_impact_impulse_ns": 1.2,
        "max_hand_impact_peak_n": 80.0,
        "max_hand_crush_n": 60.0,
    }


def tabletop_task_rules(
    task_id: TaskId,
    *,
    cardinality: int = 1,
    handled: bool = False,
    legacy_v1: bool = False,
) -> TabletopTaskRules:
    if task_id not in (TaskId.T5, TaskId.T6):
        raise InvalidContractError("tabletop task rules require T5 or T6")
    if isinstance(cardinality, bool) or not isinstance(cardinality, int):
        raise InvalidContractError("cardinality must be an integer")
    if not isinstance(handled, bool):
        raise InvalidContractError("handled must be a boolean")

    if task_id == TaskId.T5:
        if not 2 <= cardinality <= 6:
            raise InvalidContractError("T5 requires 2 to 6 targets")
        if handled:
            raise InvalidContractError("handled carriers are only supported for T6")
        return TabletopTaskRules(
            max_steps=600 if legacy_v1 else 3600,
            hold_s=1.0,
            instruction=f"Grasp and lift all {cardinality} target objects simultaneously with one hand.",
            metadata={
                **_default_task_metadata(bimanual=False, legacy_v1=legacy_v1),
                "variant": "multi_object_grasping",
                "cardinality": cardinality,
                "min_targets_lifted": cardinality,
                "require_all_targets_held": True,
                "separate_direct_vs_mediated_support": True,
            },
            target_indices=tuple(range(cardinality)),
            protected_indices=(cardinality,),
        )

    if cardinality != 1:
        raise InvalidContractError("T6 requires exactly one target")
    subtask = "6A_handled_carriers" if handled else "6B_handle_free_bodies"
    return TabletopTaskRules(
        max_steps=720 if legacy_v1 else 1320,
        hold_s=1.0,
        instruction="Use both hands symmetrically to grasp and lift the carrier level.",
        metadata={
            **_default_task_metadata(bimanual=True, legacy_v1=legacy_v1),
            "variant": subtask,
            "subtask": subtask,
            "max_tilt_deg": 10.0,
            "require_bilateral_contact": True,
            "load_share_ratio_bounds": [0.25, 0.75],
        },
        target_indices=(0,),
        protected_indices=(),
    )

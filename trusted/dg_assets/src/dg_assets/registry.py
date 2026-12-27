import csv
import functools
import hashlib
import json
import math
import os
from collections.abc import Iterable, Iterator, Mapping
from operator import itemgetter
from pathlib import Path
from typing import Any

from dg_contracts import BoundaryViolationError, InvalidContractError, Pose7D

from .models import (
    AssetEntry,
    EmbodimentEntry,
    ExposureRecord,
    LicenseTier,
    ReadinessStage,
    parse_license_tier,
    parse_readiness_stage,
)

ALLOWED_SPLITS = frozenset({"train", "dev", "val", "sealed-test", "tier0"})
DISJOINT_SPLITS = frozenset({"train", "dev", "sealed-test", "tier0"})

RIGHT_BASE_POSE = Pose7D((0.0, -0.58, 0.0), (1.0, 0.0, 0.0, 0.0))
LEFT_BASE_POSE = Pose7D((0.0, 0.58, 0.0), (1.0, 0.0, 0.0, 0.0))

XARM7_ARM_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-2.0 * math.pi, 2.0 * math.pi),
    (-2.059, 2.0944),
    (-2.0 * math.pi, 2.0 * math.pi),
    (-0.19198, 3.927),
    (-2.0 * math.pi, 2.0 * math.pi),
    (-1.69297, math.pi),
    (-2.0 * math.pi, 2.0 * math.pi),
)

XHAND_FINGER_SUFFIXES: tuple[str, ...] = (
    "hand_thumb_bend_joint",
    "hand_thumb_rota_joint1",
    "hand_thumb_rota_joint2",
    "hand_index_bend_joint",
    "hand_index_joint1",
    "hand_index_joint2",
    "hand_mid_joint1",
    "hand_mid_joint2",
    "hand_ring_joint1",
    "hand_ring_joint2",
    "hand_pinky_joint1",
    "hand_pinky_joint2",
)

XHAND_FINGER_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (0.0, 1.8326),
    (-0.7, 1.5708),
    (0.0, 1.5708),
    (-0.1745, 0.1745),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
    (0.0, 1.9199),
)

XHAND_FINGERTIP_SUFFIXES: tuple[str, ...] = (
    "hand_thumb_tip",
    "hand_index_tip",
    "hand_mid_tip",
    "hand_ring_tip",
    "hand_pinky_tip",
)

_BLOCKED_EMBODIMENT_IDS = frozenset({"patro_095", "patro_xhand_095_right"})


def build_xarm7_xhand_joint_layout(
    side: str,
) -> tuple[tuple[str, ...], tuple[tuple[float, float], ...]]:
    if side not in {"left", "right"}:
        raise InvalidContractError(f"xarm7_xhand side must be 'left' or 'right', got {side}")
    arm_names = tuple(f"{side}_joint{i}" for i in range(1, 8))
    hand_names = tuple(f"{side}_{suffix}" for suffix in XHAND_FINGER_SUFFIXES)
    return (*arm_names, *hand_names), (*XARM7_ARM_LIMITS_RAD, *XHAND_FINGER_LIMITS_RAD)


def _tray_vertices(
    base_x: float = 0.24,
    base_y: float = 0.34,
    base_z: float = 0.040,
) -> tuple[tuple[float, float, float], ...]:
    hx, hy, hz = base_x * 0.5, base_y * 0.5, base_z * 0.5
    deck = (
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, 0.0),
        (hx, -hy, 0.0),
        (hx, hy, 0.0),
        (-hx, hy, 0.0),
    )
    rail_y_in = hy - 0.032
    rail_y_out = hy + 0.015
    rail_z_lo = 0.015
    rail_z_hi = hz + 0.035
    rails = []
    for sign in (-1.0, 1.0):
        for rx in (-hx * 0.85, hx * 0.85):
            for ry in (sign * rail_y_in, sign * rail_y_out):
                for rz in (rail_z_lo, rail_z_hi):
                    rails.append((rx, ry, rz))
    return (*deck, *rails)


def compute_cap_train_fold(group_id: str, num_folds: int = 5) -> int:
    if not group_id or num_folds <= 0:
        raise InvalidContractError("group_id must be non-empty and num_folds positive")
    digest = hashlib.sha256(f"cap-v3:{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % num_folds


def _deterministic_sha256(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _cylinder_vertices(radius: float, height: float, sides: int = 8) -> tuple[tuple[float, float, float], ...]:
    hz = height * 0.5
    pts: list[tuple[float, float, float]] = []
    for k in range(sides):
        theta = 2.0 * math.pi * k / sides
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        pts.append((x, y, -hz))
        pts.append((x, y, hz))
    return tuple(pts)


def _mug_vertices(radius: float, height: float) -> tuple[tuple[float, float, float], ...]:
    base = list(_cylinder_vertices(radius, height, sides=8))
    hx = radius + 0.025
    base.extend(
        [
            (hx, -0.008, -0.025),
            (hx, 0.008, -0.025),
            (hx, -0.008, 0.025),
            (hx, 0.008, 0.025),
        ]
    )
    return tuple(base)


def build_tier0_objects() -> tuple[AssetEntry, ...]:
    return (
        AssetEntry(
            asset_id="cube",
            name="cube",
            family_id="primitive_box",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="cube",
            group_id="grp_tier0_cube",
            bbox_extents_m=(0.055, 0.055, 0.055),
            mass_kg=0.18,
            friction=0.65,
            sha256=_deterministic_sha256("tier0:cube:v1"),
        ),
        AssetEntry(
            asset_id="cylinder",
            name="cylinder",
            family_id="primitive_cylinder",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="cylinder",
            group_id="grp_tier0_cylinder",
            bbox_extents_m=(0.055, 0.055, 0.110),
            vertices_local_m=_cylinder_vertices(0.0275, 0.110, sides=8),
            mass_kg=0.22,
            friction=0.55,
            sha256=_deterministic_sha256("tier0:cylinder:v1"),
        ),
        AssetEntry(
            asset_id="tray",
            name="tray",
            family_id="carrier_tray",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="tray",
            group_id="grp_tier0_tray",
            bbox_extents_m=(0.24, 0.34, 0.040),
            vertices_local_m=_tray_vertices(),
            mass_kg=0.55,
            friction=0.60,
            sha256=_deterministic_sha256("tier0:tray:v1"),
        ),
        AssetEntry(
            asset_id="mug",
            name="mug",
            family_id="vessel_mug",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="mug",
            group_id="grp_tier0_mug",
            bbox_extents_m=(0.105, 0.080, 0.095),
            vertices_local_m=_mug_vertices(0.040, 0.095),
            mass_kg=0.28,
            friction=0.52,
            com_offset_m=(0.008, 0.0, -0.005),
            sha256=_deterministic_sha256("tier0:mug:v1"),
        ),
        AssetEntry(
            asset_id="blocker_plate",
            name="blocker_plate",
            family_id="blocker_plate",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="blocker_plate",
            group_id="grp_tier0_blocker_plate",
            bbox_extents_m=(0.22, 0.22, 0.016),
            mass_kg=1.20,
            friction=0.45,
            sha256=_deterministic_sha256("tier0:blocker_plate:v1"),
        ),
        AssetEntry(
            asset_id="tiny_nut",
            name="tiny_nut",
            family_id="fastener_nut",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="tiny_nut",
            group_id="grp_tier0_tiny_nut",
            bbox_extents_m=(0.022, 0.022, 0.014),
            vertices_local_m=_cylinder_vertices(0.011, 0.014, sides=6),
            mass_kg=0.03,
            friction=0.50,
            sha256=_deterministic_sha256("tier0:tiny_nut:v1"),
        ),
        AssetEntry(
            asset_id="box_large",
            name="box_large",
            family_id="primitive_box_large",
            split_name="tier0",
            license_tier=LicenseTier.TIER0_OPEN,
            readiness=ReadinessStage.TASK_SIGNED,
            base_model_id="box_large",
            group_id="grp_tier0_box_large",
            bbox_extents_m=(0.24, 0.28, 0.14),
            mass_kg=0.65,
            friction=0.85,
            sha256=_deterministic_sha256("tier0:box_large:v1"),
        ),
    )


def _build_signed_xarm_xhand(side: str) -> EmbodimentEntry:
    joint_names, joint_limits = build_xarm7_xhand_joint_layout(side)
    base_pose = RIGHT_BASE_POSE if side == "right" else LEFT_BASE_POSE
    collision_aliases = (
        *(f"{side}_link{i}" for i in range(1, 8)),
        f"{side}_hand_palm_link",
        *(f"{side}_{tip}" for tip in XHAND_FINGERTIP_SUFFIXES),
    )
    return EmbodimentEntry(
        embodiment_id=f"xarm7_xhand_2camfe_{side}",
        side=side,
        base_pose_world=base_pose,
        joint_names=joint_names,
        joint_limits_rad=joint_limits,
        palm_link=f"{side}_hand_palm_link",
        fingertip_links=tuple(f"{side}_{tip}" for tip in XHAND_FINGERTIP_SUFFIXES),
        arm_dof=7,
        hand_dof=12,
        active_dof=19,
        link_count=26,
        urdf_sha256=_deterministic_sha256(f"urdf:xarm7_xhand_2camfe_{side}:v1"),
        collision_aliases=collision_aliases,
        ik_calibrated=True,
        is_floating=False,
        readiness=ReadinessStage.TASK_SIGNED,
        license_tier=LicenseTier.TIER0_OPEN,
    )


def _build_shadow_staging(embodiment_id: str, hand_dof: int, link_count: int) -> EmbodimentEntry:
    arm_names = tuple(f"right_joint{i}" for i in range(1, 8))
    hand_names = tuple(f"right_shadow_joint{i}" for i in range(1, hand_dof + 1))
    hand_limits = tuple((0.0, 1.5708) for _ in range(hand_dof))
    return EmbodimentEntry(
        embodiment_id=embodiment_id,
        side="right",
        base_pose_world=RIGHT_BASE_POSE,
        joint_names=(*arm_names, *hand_names),
        joint_limits_rad=(*XARM7_ARM_LIMITS_RAD, *hand_limits),
        palm_link="right_shadow_palm_link",
        fingertip_links=("right_shadow_th_tip", "right_shadow_ff_tip", "right_shadow_mf_tip", "right_shadow_rf_tip", "right_shadow_lf_tip"),
        arm_dof=7,
        hand_dof=hand_dof,
        active_dof=7 + hand_dof,
        link_count=link_count,
        urdf_sha256=_deterministic_sha256(f"urdf:{embodiment_id}:links_{link_count}:v1"),
        collision_aliases=(f"{embodiment_id}_palm", f"{embodiment_id}_fingers"),
        ik_calibrated=False,
        is_floating=False,
        readiness=ReadinessStage.LOAD_VERIFIED,
        license_tier=LicenseTier.TIER0_OPEN,
    )


def _default_joint_spec(
    side: str,
    arm_dof: int,
    hand_dof: int,
) -> tuple[tuple[str, ...], tuple[tuple[float, float], ...]]:
    if arm_dof == 7 and hand_dof == 12 and side in {"left", "right"}:
        return build_xarm7_xhand_joint_layout(side)
    arm_names = tuple(f"{side}_joint{i}" for i in range(1, arm_dof + 1))
    arm_limits = (
        XARM7_ARM_LIMITS_RAD
        if arm_dof == 7
        else tuple((-3.14159, 3.14159) for _ in range(arm_dof))
    )
    hand_names = tuple(f"{side}_hand_joint{i}" for i in range(1, hand_dof + 1))
    hand_limits = tuple((0.0, 1.5708) for _ in range(hand_dof))
    return ((*arm_names, *hand_names), (*arm_limits, *hand_limits))


def _build_staging_embodiment(
    embodiment_id: str,
    side: str,
    arm_dof: int,
    hand_dof: int,
    link_count: int,
    palm_link: str,
    fingertip_links: tuple[str, ...],
    *,
    readiness: ReadinessStage = ReadinessStage.DESCRIPTION_ONLY,
    is_floating: bool = False,
) -> EmbodimentEntry:
    joint_names, joint_limits = _default_joint_spec(side, arm_dof, hand_dof)
    base_pose = (
        Pose7D((0.0, 0.0, 0.35), (1.0, 0.0, 0.0, 0.0))
        if is_floating
        else (LEFT_BASE_POSE if side == "left" else RIGHT_BASE_POSE)
    )
    return EmbodimentEntry(
        embodiment_id=embodiment_id,
        side=side,
        base_pose_world=base_pose,
        joint_names=joint_names,
        joint_limits_rad=joint_limits,
        palm_link=palm_link,
        fingertip_links=fingertip_links,
        arm_dof=arm_dof,
        hand_dof=hand_dof,
        active_dof=arm_dof + hand_dof,
        link_count=link_count,
        urdf_sha256=_deterministic_sha256(f"urdf:{embodiment_id}:links_{link_count}:v1"),
        collision_aliases=(f"{embodiment_id}_palm", f"{embodiment_id}_fingers"),
        ik_calibrated=False,
        is_floating=is_floating,
        readiness=readiness,
        license_tier=LicenseTier.TIER0_OPEN,
    )


def build_tier0_embodiments() -> tuple[EmbodimentEntry, ...]:
    allegro_joints = tuple(f"allegro_joint_{i}" for i in range(16))
    allegro_limits = tuple((0.0, 1.5708) for _ in range(16))
    return (
        _build_signed_xarm_xhand("right"),
        _build_signed_xarm_xhand("left"),
        _build_staging_embodiment(
            "xarm7_xhand_3camfe_left",
            "left",
            7,
            12,
            37,
            "left_hand_palm_link",
            tuple(f"left_{tip}" for tip in XHAND_FINGERTIP_SUFFIXES),
        ),
        _build_staging_embodiment(
            "xarm7_leap_right",
            "right",
            7,
            16,
            29,
            "right_leap_palm",
            ("right_leap_thumb_tip", "right_leap_index_tip", "right_leap_middle_tip", "right_leap_ring_tip"),
        ),
        _build_staging_embodiment(
            "xarm7_wuji_left",
            "left",
            7,
            20,
            34,
            "left_wuji_palm",
            ("left_wuji_thumb_tip", "left_wuji_index_tip", "left_wuji_middle_tip", "left_wuji_ring_tip", "left_wuji_pinky_tip"),
        ),
        _build_shadow_staging("xarm7_shadow_right_40l", hand_dof=24, link_count=40),
        _build_shadow_staging("xarm7_shadow_right_36l", hand_dof=20, link_count=36),
        _build_staging_embodiment(
            "patro_xhand_095_right",
            "right",
            7,
            12,
            26,
            "right_hand_palm_link",
            tuple(f"right_{tip}" for tip in XHAND_FINGERTIP_SUFFIXES),
        ),
        EmbodimentEntry(
            embodiment_id="allegro_floating",
            side="right",
            base_pose_world=Pose7D((0.0, 0.0, 0.35), (1.0, 0.0, 0.0, 0.0)),
            joint_names=allegro_joints,
            joint_limits_rad=allegro_limits,
            palm_link="allegro_palm_link",
            fingertip_links=("allegro_thumb_tip", "allegro_index_tip", "allegro_middle_tip", "allegro_ring_tip"),
            arm_dof=0,
            hand_dof=16,
            active_dof=16,
            link_count=21,
            urdf_sha256=_deterministic_sha256("urdf:allegro_floating:v1"),
            collision_aliases=("allegro_palm",),
            ik_calibrated=False,
            is_floating=True,
            readiness=ReadinessStage.LOAD_VERIFIED,
            license_tier=LicenseTier.TIER0_OPEN,
        ),
    )


def _asset_from_dict(data: Mapping[str, Any]) -> AssetEntry:
    verts = data.get("vertices_local_m")
    parsed_verts = (
        tuple((float(p[0]), float(p[1]), float(p[2])) for p in verts)
        if verts is not None
        else ()
    )
    ext = data.get("bbox_extents_m", (0.05, 0.05, 0.05))
    com = data.get("com_offset_m", (0.0, 0.0, 0.0))
    exposures = tuple(
        ExposureRecord(
            asset_id=str(e["asset_id"]),
            split_name=str(e["split_name"]),
            license_tier=parse_license_tier(e.get("license_tier", LicenseTier.TIER0_OPEN)),
            readiness=parse_readiness_stage(e.get("readiness", ReadinessStage.TASK_SIGNED)),
            campaign_id=str(e.get("campaign_id", "")),
            source=str(e.get("source", "")),
            train_eligible=bool(e.get("train_eligible", False)),
            digest=str(e.get("digest", "")),
        )
        for e in data.get("exposure_records", ())
    )
    return AssetEntry(
        asset_id=str(data["asset_id"]),
        name=str(data.get("name", data["asset_id"])),
        family_id=str(data.get("family_id", "generic")),
        split_name=str(data.get("split_name", "")),
        license_tier=parse_license_tier(data.get("license_tier", LicenseTier.TIER0_OPEN)),
        readiness=parse_readiness_stage(data.get("readiness", ReadinessStage.TASK_SIGNED)),
        base_model_id=str(data.get("base_model_id", "")),
        parent_id=str(data.get("parent_id", "")),
        group_id=str(data.get("group_id", "")),
        scale=float(data.get("scale", 1.0)),
        bbox_extents_m=(float(ext[0]), float(ext[1]), float(ext[2])),
        vertices_local_m=parsed_verts,
        mass_kg=float(data.get("mass_kg", 0.25)),
        friction=float(data.get("friction", 0.6)),
        com_offset_m=(float(com[0]), float(com[1]), float(com[2])),
        sha256=str(data.get("sha256", "")),
        is_rescaled=bool(data.get("is_rescaled", False)),
        exposure_records=exposures,
        metadata=dict(data.get("metadata", {})),
    )


def _embodiment_from_dict(data: Mapping[str, Any]) -> EmbodimentEntry:
    bp = data["base_pose_world"]
    base_pose = (
        Pose7D(
            xyz_m=(float(bp["xyz_m"][0]), float(bp["xyz_m"][1]), float(bp["xyz_m"][2])),
            quat_wxyz=(
                float(bp["quat_wxyz"][0]),
                float(bp["quat_wxyz"][1]),
                float(bp["quat_wxyz"][2]),
                float(bp["quat_wxyz"][3]),
            ),
        )
        if isinstance(bp, Mapping)
        else Pose7D.from_sequence(bp)
    )
    side = str(data["side"])
    arm_dof = int(data["arm_dof"])
    hand_dof = int(data["hand_dof"])
    default_names, default_limits = _default_joint_spec(side, arm_dof, hand_dof)
    joint_names = (
        tuple(str(j) for j in data["joint_names"])
        if "joint_names" in data
        else default_names
    )
    joint_limits_rad = (
        tuple((float(p[0]), float(p[1])) for p in data["joint_limits_rad"])
        if "joint_limits_rad" in data
        else default_limits
    )
    active_dof = int(data.get("active_dof", arm_dof + hand_dof))
    return EmbodimentEntry(
        embodiment_id=str(data["embodiment_id"]),
        side=side,
        base_pose_world=base_pose,
        joint_names=joint_names,
        joint_limits_rad=joint_limits_rad,
        palm_link=str(data.get("palm_link", f"{side}_hand_palm_link")),
        fingertip_links=tuple(str(f) for f in data.get("fingertip_links", ())),
        arm_dof=arm_dof,
        hand_dof=hand_dof,
        active_dof=active_dof,
        link_count=int(data.get("link_count", 0)),
        urdf_sha256=str(data.get("urdf_sha256", "")),
        collision_aliases=tuple(str(c) for c in data.get("collision_aliases", ())),
        ik_calibrated=bool(data.get("ik_calibrated", False)),
        is_floating=bool(data.get("is_floating", False)),
        readiness=parse_readiness_stage(data.get("readiness", ReadinessStage.DESCRIPTION_ONLY)),
        license_tier=parse_license_tier(data.get("license_tier", LicenseTier.TIER0_OPEN)),
        home_q=tuple(float(v) for v in data.get("home_q", ())),
        metadata=dict(data.get("metadata", {})),
    )


def _resolve_lineage(entry: AssetEntry, known_assets: Mapping[str, AssetEntry]) -> AssetEntry:
    has_distinct_base = bool(entry.base_model_id and entry.base_model_id != entry.asset_id)
    is_rescaled = entry.is_rescaled or abs(entry.scale - 1.0) > 1e-9
    if is_rescaled and not has_distinct_base and not entry.parent_id:
        raise BoundaryViolationError(
            f"rescaled variant {entry.asset_id} must reference an existing base_model_id or parent_id"
        )
    resolved_split = entry.split_name
    resolved_group = entry.group_id
    if has_distinct_base:
        if entry.base_model_id not in known_assets:
            raise BoundaryViolationError(
                f"asset {entry.asset_id} references unknown base_model_id {entry.base_model_id}"
            )
        base_entry = known_assets[entry.base_model_id]
        if not resolved_split:
            resolved_split = base_entry.split_name
        elif resolved_split != base_entry.split_name:
            raise BoundaryViolationError(
                f"rescaled variant {entry.asset_id} split {resolved_split} conflicts with base_model_id split {base_entry.split_name}"
            )
        if resolved_group in {"", entry.base_model_id, entry.parent_id, entry.asset_id}:
            resolved_group = base_entry.group_id
        elif resolved_group != base_entry.group_id:
            raise BoundaryViolationError(
                f"rescaled variant {entry.asset_id} group_id {resolved_group} conflicts with base group_id {base_entry.group_id}"
            )
    if entry.parent_id:
        if entry.parent_id == entry.asset_id or entry.parent_id not in known_assets:
            raise BoundaryViolationError(
                f"asset {entry.asset_id} references unknown parent_id {entry.parent_id}"
            )
        parent_entry = known_assets[entry.parent_id]
        if not resolved_split:
            resolved_split = parent_entry.split_name
        elif resolved_split != parent_entry.split_name:
            raise BoundaryViolationError(
                f"asset {entry.asset_id} split {resolved_split} conflicts with parent_id split {parent_entry.split_name}"
            )
        if resolved_group in {"", entry.parent_id, entry.asset_id}:
            resolved_group = parent_entry.group_id
        elif resolved_group != parent_entry.group_id:
            raise BoundaryViolationError(
                f"asset {entry.asset_id} group {resolved_group} conflicts with parent_id group {parent_entry.group_id}"
            )
    if not resolved_split:
        resolved_split = "tier0"
    if resolved_split not in ALLOWED_SPLITS:
        raise InvalidContractError(f"unsupported split_name: {resolved_split}")
    if resolved_split == entry.split_name and resolved_group == entry.group_id:
        return entry
    return AssetEntry(
        asset_id=entry.asset_id,
        name=entry.name,
        family_id=entry.family_id,
        split_name=resolved_split,
        license_tier=entry.license_tier,
        readiness=entry.readiness,
        base_model_id=entry.base_model_id,
        parent_id=entry.parent_id,
        group_id=resolved_group,
        scale=entry.scale,
        bbox_extents_m=entry.bbox_extents_m,
        vertices_local_m=entry.vertices_local_m,
        mass_kg=entry.mass_kg,
        friction=entry.friction,
        com_offset_m=entry.com_offset_m,
        sha256=entry.sha256,
        is_rescaled=entry.is_rescaled,
        exposure_records=entry.exposure_records,
        metadata=entry.metadata,
    )


class PartitionView:
    def __init__(
        self,
        split_name: str,
        assets: Iterable[AssetEntry] = (),
        *,
        known_assets: Mapping[str, AssetEntry] | None = None,
        val_groups: Iterable[str] | None = None,
    ) -> None:
        if split_name not in ALLOWED_SPLITS:
            raise InvalidContractError(f"unknown split_name: {split_name}")
        self.split_name = split_name
        self._val_groups = frozenset(val_groups) if val_groups is not None else None
        self._known: dict[str, AssetEntry] = dict(known_assets or {})
        self._group_splits: dict[str, set[str]] = {}
        self._train_groups: set[str] = set()
        self._non_train_groups: set[str] = set()
        for existing in self._known.values():
            self._group_splits.setdefault(existing.group_id, set()).add(existing.split_name)
            if existing.split_name == "train":
                self._train_groups.add(existing.group_id)
            elif existing.split_name in {"dev", "sealed-test", "tier0"}:
                self._non_train_groups.add(existing.group_id)
        self._entries: dict[str, AssetEntry] = {}
        if self.split_name == "val" and self._val_groups is not None:
            if not self._val_groups or not self._val_groups.issubset(self._train_groups):
                raise BoundaryViolationError(
                    f"validation groups {sorted(self._val_groups)} are not strictly inside train groups"
                )
            if self._val_groups & self._non_train_groups:
                raise BoundaryViolationError("validation fold overlaps non-train splits")
        for item in assets:
            self.add(item)

    def add(self, entry: AssetEntry) -> AssetEntry:
        resolved = _resolve_lineage(entry, self._known)
        existing = self._known.get(resolved.asset_id)
        if existing is not None and existing.split_name != resolved.split_name:
            raise BoundaryViolationError(
                f"asset_id {resolved.asset_id} cannot belong to both {existing.split_name} and {resolved.split_name}"
            )
        for prev_split in self._group_splits.get(resolved.group_id, ()):
            if prev_split != resolved.split_name and {prev_split, resolved.split_name} != {"train", "val"}:
                raise BoundaryViolationError(
                    f"cross-split group_id mixing on {resolved.group_id}: {prev_split} vs {resolved.split_name}"
                )
        if self.split_name == "val":
            if resolved.split_name not in {"val", "train"}:
                raise BoundaryViolationError(
                    f"cross-split asset {resolved.asset_id} ({resolved.split_name}) rejected by PartitionView(val)"
                )
            if resolved.group_id in self._non_train_groups:
                raise BoundaryViolationError(
                    f"validation group_id {resolved.group_id} overlaps non-train split"
                )
            if resolved.group_id not in self._train_groups:
                raise BoundaryViolationError(
                    f"validation asset {resolved.asset_id} group_id {resolved.group_id} is not strictly inside train"
                )
            if self._val_groups is not None and resolved.group_id not in self._val_groups:
                raise BoundaryViolationError(
                    f"asset {resolved.asset_id} group_id {resolved.group_id} is outside declared val fold"
                )
        else:
            if resolved.split_name != self.split_name:
                raise BoundaryViolationError(
                    f"cross-split asset {resolved.asset_id} ({resolved.split_name}) rejected by PartitionView({self.split_name})"
                )
            if self.split_name == "train" and self._val_groups and resolved.group_id in self._val_groups:
                raise BoundaryViolationError(
                    f"asset {resolved.asset_id} belongs to held-out val fold {resolved.group_id}"
                )
        self._known[resolved.asset_id] = resolved
        self._group_splits.setdefault(resolved.group_id, set()).add(resolved.split_name)
        if resolved.split_name == "train":
            self._train_groups.add(resolved.group_id)
        elif resolved.split_name in {"dev", "sealed-test", "tier0"}:
            self._non_train_groups.add(resolved.group_id)
        self._entries[resolved.asset_id] = resolved
        return resolved

    @property
    def assets(self) -> tuple[AssetEntry, ...]:
        return tuple(self._entries.values())

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(self._entries.keys())

    @property
    def split_digest(self) -> str:
        payload = {
            "split_name": self.split_name,
            "assets": [
                (
                    a.asset_id,
                    a.metadata.get("source_base_model_id", a.base_model_id),
                    a.metadata.get("source_parent_id", a.parent_id),
                    a.group_id,
                    a.sha256,
                )
                for a in sorted(self._entries.values(), key=lambda x: x.asset_id)
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def get(self, asset_id: str) -> AssetEntry:
        if asset_id not in self._entries:
            raise InvalidContractError(f"asset {asset_id} not in split {self.split_name}")
        return self._entries[asset_id]

    def list_assets(self) -> tuple[AssetEntry, ...]:
        return self.assets

    def filter_by_family(self, family_id: str) -> tuple[AssetEntry, ...]:
        return tuple(a for a in self._entries.values() if a.family_id == family_id)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[AssetEntry]:
        return iter(self._entries.values())

    def __contains__(self, asset_id: object) -> bool:
        return asset_id in self._entries


class _HybridMethod:
    def __init__(self, func: Any) -> None:
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, instance: Any, owner: Any) -> Any:
        target = instance if instance is not None else owner()
        return functools.partial(self.func, target)


def _read_split_ids(path: Path) -> list[str]:
    if not path.is_file() or path.is_symlink():
        raise InvalidContractError(f"missing or symlinked split file: {path}")
    ids: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    if not ids:
        raise InvalidContractError(f"empty split file: {path}")
    if len(set(ids)) != len(ids):
        raise BoundaryViolationError(f"duplicate asset_id entries in {path}")
    return ids


def _verify_sha256sums(root: Path, *, train_only: bool = False) -> dict[str, str]:
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file() or sums_path.is_symlink():
        raise InvalidContractError(f"missing or symlinked SHA256SUMS in {root}")
    root_resolved = root.resolve()
    required = {"objects.csv", "train.txt", "manifest.json"}
    if not train_only:
        required.add("test.txt")
    checksums: dict[str, str] = {}
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise InvalidContractError(f"malformed SHA256SUMS line: {raw}")
        expected_hex, rel_raw = parts[0].lower(), parts[1].strip()
        if rel_raw.startswith("*"):
            rel_raw = rel_raw[1:]
        if train_only and Path(rel_raw).as_posix() not in required:
            if Path(rel_raw).as_posix() != "README.md":
                continue
            readme = root / "README.md"
            if readme.is_symlink():
                raise InvalidContractError("symlinked README.md")
            if not readme.exists():
                continue
        if len(expected_hex) != 64 or any(c not in "0123456789abcdef" for c in expected_hex):
            raise InvalidContractError(f"invalid sha256 digest in SHA256SUMS: {expected_hex}")
        rel_path = Path(rel_raw)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise BoundaryViolationError(f"unsafe path in SHA256SUMS: {rel_raw}")
        probe = root
        for part in rel_path.parts:
            probe = probe / part
            if probe.is_symlink():
                raise InvalidContractError(f"symlinked target in SHA256SUMS: {rel_raw}")
        target = (root / rel_path).resolve()
        if target != root_resolved and root_resolved not in target.parents:
            raise BoundaryViolationError(f"path escapes root in SHA256SUMS: {rel_raw}")
        if not target.is_file() or target.is_symlink():
            raise InvalidContractError(f"missing or symlinked target in SHA256SUMS: {rel_raw}")
        with target.open("rb") as fh:
            actual_hex = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual_hex != expected_hex:
            raise BoundaryViolationError(
                f"SHA256 mismatch for {rel_raw}: expected {expected_hex}, got {actual_hex}"
            )
        norm_rel = rel_path.as_posix()
        checksums[norm_rel] = actual_hex
    missing = required - set(checksums)
    if missing:
        raise BoundaryViolationError(f"SHA256SUMS missing required entries: {sorted(missing)}")
    return checksums


class AssetRegistry:
    def __init__(self) -> None:
        self._assets: dict[str, AssetEntry] = {}
        self._group_splits: dict[str, set[str]] = {}
        self._embodiments: dict[str, EmbodimentEntry] = {}
        self._admitted_embodiments: dict[str, EmbodimentEntry] = {}
        self._exposures: list[ExposureRecord] = []

    def register_asset(self, entry: AssetEntry) -> AssetEntry:
        resolved = _resolve_lineage(entry, self._assets)
        existing = self._assets.get(resolved.asset_id)
        if existing is not None and existing.split_name != resolved.split_name:
            raise BoundaryViolationError(
                f"asset_id {resolved.asset_id} cannot belong to both {existing.split_name} and {resolved.split_name}"
            )
        seen_splits = self._group_splits.get(resolved.group_id, set())
        for prev_split in seen_splits:
            if prev_split != resolved.split_name and {prev_split, resolved.split_name} != {"train", "val"}:
                raise BoundaryViolationError(
                    f"cross-split group_id mixing on {resolved.group_id}: {prev_split} vs {resolved.split_name}"
                )
        self._assets[resolved.asset_id] = resolved
        self._group_splits.setdefault(resolved.group_id, set()).add(resolved.split_name)
        if existing is not None and existing.group_id != resolved.group_id:
            if not any(
                a.group_id == existing.group_id and a.split_name == existing.split_name
                for a in self._assets.values()
            ):
                splits = self._group_splits.get(existing.group_id)
                if splits is not None:
                    splits.discard(existing.split_name)
                    if not splits:
                        del self._group_splits[existing.group_id]
        for rec in resolved.exposure_records:
            self._exposures.append(rec)
        return resolved

    def get_asset(self, asset_id: str) -> AssetEntry:
        if asset_id not in self._assets:
            raise InvalidContractError(f"unknown asset_id: {asset_id}")
        return self._assets[asset_id]

    def list_assets(self, split_name: str | None = None) -> tuple[AssetEntry, ...]:
        if split_name is None:
            return tuple(self._assets.values())
        return tuple(a for a in self._assets.values() if a.split_name == split_name)

    def register_embodiment(self, entry: EmbodimentEntry) -> EmbodimentEntry:
        if "shadow" in entry.embodiment_id.lower():
            if "40" in entry.embodiment_id and entry.link_count not in {0, 40}:
                raise BoundaryViolationError("shadow 40-link embodiment must declare link_count=40")
            if "36" in entry.embodiment_id and entry.link_count not in {0, 36}:
                raise BoundaryViolationError("shadow 36-link embodiment must declare link_count=36")
            for other in self._embodiments.values():
                if other.embodiment_id == entry.embodiment_id or "shadow" not in other.embodiment_id.lower():
                    continue
                if other.link_count and entry.link_count and other.link_count != entry.link_count:
                    if other.urdf_sha256 and entry.urdf_sha256 == other.urdf_sha256:
                        raise BoundaryViolationError(
                            "shadow 40-link and 36-link variants cannot alias identical urdf_sha256"
                        )
        self._embodiments[entry.embodiment_id] = entry
        return entry

    def get_embodiment(self, embodiment_id: str) -> EmbodimentEntry:
        if embodiment_id not in self._embodiments:
            raise InvalidContractError(f"unknown embodiment_id: {embodiment_id}")
        return self._embodiments[embodiment_id]

    def list_embodiments(self, admitted_only: bool = False) -> tuple[EmbodimentEntry, ...]:
        pool = self._admitted_embodiments if admitted_only else self._embodiments
        return tuple(pool.values())

    def is_embodiment_admitted(self, embodiment_id: str) -> bool:
        return embodiment_id in self._admitted_embodiments

    def admit_embodiment(self, entry: EmbodimentEntry) -> EmbodimentEntry:
        low_id = entry.embodiment_id.lower()
        if low_id in _BLOCKED_EMBODIMENT_IDS or low_id.startswith("patro_"):
            raise BoundaryViolationError(f"embodiment {entry.embodiment_id} is explicitly blocked")
        if entry.is_floating or entry.arm_dof <= 0 or "floating" in low_id:
            raise BoundaryViolationError(f"floating hand embodiment {entry.embodiment_id} is blocked")
        if entry.readiness != ReadinessStage.TASK_SIGNED:
            raise BoundaryViolationError(
                f"embodiment {entry.embodiment_id} requires readiness TASK_SIGNED, got {entry.readiness.value}"
            )
        if not entry.urdf_sha256:
            raise BoundaryViolationError(f"embodiment {entry.embodiment_id} missing urdf_sha256")
        if not entry.collision_aliases:
            raise BoundaryViolationError(f"embodiment {entry.embodiment_id} requires non-empty collision_aliases")
        if entry.active_dof != entry.arm_dof + entry.hand_dof or entry.active_dof != len(entry.joint_names):
            raise BoundaryViolationError(
                f"embodiment {entry.embodiment_id} active_dof ({entry.active_dof}) must equal arm_dof + hand_dof ({entry.arm_dof + entry.hand_dof})"
            )
        if not entry.ik_calibrated:
            raise BoundaryViolationError(f"embodiment {entry.embodiment_id} is not ik_calibrated")
        if "shadow" in low_id:
            if entry.link_count not in {36, 40}:
                raise BoundaryViolationError(
                    f"shadow embodiment {entry.embodiment_id} must declare distinct 36 or 40 link_count"
                )
            if "40" in low_id and entry.link_count != 40:
                raise BoundaryViolationError(f"shadow 40l variant link_count mismatch: {entry.link_count}")
            if "36" in low_id and entry.link_count != 36:
                raise BoundaryViolationError(f"shadow 36l variant link_count mismatch: {entry.link_count}")
            for other in (*self._embodiments.values(), *self._admitted_embodiments.values()):
                if other.embodiment_id == entry.embodiment_id or "shadow" not in other.embodiment_id.lower():
                    continue
                if other.link_count == entry.link_count and other.side == entry.side:
                    raise BoundaryViolationError(
                        f"shadow {entry.link_count}-link embodiment already registered under {other.embodiment_id}"
                    )
                if other.urdf_sha256 == entry.urdf_sha256:
                    raise BoundaryViolationError(
                        f"shadow variant {entry.embodiment_id} shares urdf_sha256 with {other.embodiment_id}"
                    )
        self.register_embodiment(entry)
        self._admitted_embodiments[entry.embodiment_id] = entry
        return entry

    @_HybridMethod
    def load_tier0_catalog(self, path: str | Path | None = None) -> "AssetRegistry":
        for obj in build_tier0_objects():
            self.register_asset(obj)
        for emb in build_tier0_embodiments():
            self.register_embodiment(emb)
            if (
                emb.readiness == ReadinessStage.TASK_SIGNED
                and emb.ik_calibrated
                and not emb.is_floating
                and emb.embodiment_id not in _BLOCKED_EMBODIMENT_IDS
            ):
                self.admit_embodiment(emb)
        if path is not None:
            catalog_path = Path(path)
            if not catalog_path.is_file():
                raise InvalidContractError(f"missing tier0 catalog JSON: {catalog_path}")
            payload = json.loads(catalog_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise InvalidContractError("tier0 catalog JSON must be an object")
            for raw_obj in payload.get("objects", ()):
                entry = _asset_from_dict(raw_obj)
                if "vertices_local_m" not in raw_obj and entry.asset_id in self._assets:
                    existing = self._assets[entry.asset_id]
                    if existing.vertices_local_m and existing.bbox_extents_m == entry.bbox_extents_m:
                        entry = AssetEntry(**{**entry.__dict__, "vertices_local_m": existing.vertices_local_m})
                self.register_asset(entry)
            for raw_emb in payload.get("embodiments", ()):
                emb = _embodiment_from_dict(raw_emb)
                self.register_embodiment(emb)
                if (
                    emb.readiness == ReadinessStage.TASK_SIGNED
                    and emb.ik_calibrated
                    and not emb.is_floating
                    and emb.embodiment_id not in _BLOCKED_EMBODIMENT_IDS
                ):
                    self.admit_embodiment(emb)
            for raw_exp in payload.get("exposures", ()):
                self.record_exposure(
                    ExposureRecord(
                        asset_id=str(raw_exp["asset_id"]),
                        split_name=str(raw_exp["split_name"]),
                        license_tier=parse_license_tier(raw_exp.get("license_tier", LicenseTier.TIER0_OPEN)),
                        readiness=parse_readiness_stage(raw_exp.get("readiness", ReadinessStage.TASK_SIGNED)),
                        campaign_id=str(raw_exp.get("campaign_id", "")),
                        source=str(raw_exp.get("source", "")),
                        train_eligible=bool(raw_exp.get("train_eligible", False)),
                        digest=str(raw_exp.get("digest", "")),
                    )
                )
        return self

    @_HybridMethod
    def load_xhand_v1_train_catalog(
        self, root_dir: str | Path | None = None, *, verify_checksums: bool = True
    ) -> "AssetRegistry":
        directory = root_dir or os.environ.get("AG_XHAND_V1_ROOT")
        if not directory or any(e.split_name == "sealed-test" for e in self._assets.values()):
            raise InvalidContractError("train catalog needs a root and a registry free of sealed entries")
        root = Path(directory)
        if root.is_symlink() or not root.is_dir():
            raise InvalidContractError("missing or symlinked train catalog root")
        for name in ("manifest.json", "objects.csv", "train.txt"):
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise InvalidContractError(f"missing or symlinked {name}")
        sums = _verify_sha256sums(root, train_only=True) if verify_checksums else {}
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if "xhand_v1" not in (manifest.get("version"), manifest.get("dataset")):
            raise InvalidContractError("unexpected catalog version")
        train_ids = _read_split_ids(root / "train.txt")
        train_set = set(train_ids)
        if int(manifest.get("train_count", len(train_ids))) != len(train_ids):
            raise BoundaryViolationError("manifest train_count mismatch")
        spec = manifest.get("splits", {}).get("train", train_ids)
        if isinstance(spec, dict):
            if int(spec.get("assets", -1)) != len(train_ids) or not spec.get("sha256"):
                raise BoundaryViolationError("manifest train split mismatch")
            if verify_checksums and spec["sha256"] != sums["train.txt"]:
                raise BoundaryViolationError("manifest train sha256 mismatch")
        elif not isinstance(spec, list) or len(spec) != len(train_ids) or set(spec) != train_set:
            raise BoundaryViolationError("manifest train IDs mismatch")
        if verify_checksums and manifest.get("objects_csv_sha256", sums["objects.csv"]) != sums["objects.csv"]:
            raise BoundaryViolationError("manifest objects.csv sha256 mismatch")
        urdf_root = (
            os.environ.get("AG_XHAND_V1_URDF_ROOT")
            or manifest.get("urdf_root")
            or next(
                (
                    str(val)
                    for key, val in sorted(manifest.items())
                    if key.startswith("urdf_root_") and isinstance(val, str) and val
                ),
                "",
            )
        )
        entries: dict[str, AssetEntry] = {}
        seen: set[str] = set()
        lineage: dict[str, bool] = {}
        groups: dict[str, bool] = {}
        populated = mismatch = False
        with (root / "objects.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            columns = {key: i for i, key in enumerate(header)}
            if "asset_id" not in columns or len(header) != len(columns):
                raise InvalidContractError("invalid objects.csv header")
            fields = ("asset_id", "split", "split_name", "base_model_id", "parent_id", "group_id", "name", "family_id",
                      "scale", "extent_x_m", "extent_y_m", "extent_z_m", "mass_kg", "friction", "sha256",
                      "source_sha256", "urdf_relpath", "source_dataset")
            select = itemgetter(*(columns.get(key, -1) for key in fields))
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise InvalidContractError("malformed objects.csv row")
                row.append("")
                (aid, split, split_name, base, parent, group, name, family, raw_scale, x, y, z, mass, friction,
                 digest, source_digest, relpath, dataset) = select(row)
                aid = aid.strip()
                if not aid or aid in seen:
                    raise BoundaryViolationError("blank or duplicate asset_id")
                seen.add(aid)
                train = aid in train_set
                split_a = split.strip()
                split_b = split_name.strip()
                if split_a and split_b and split_a != split_b:
                    raise BoundaryViolationError(
                        f"objects.csv conflicting split ({split_a}) and split_name ({split_b}) for {aid}"
                    )
                split = split_a or split_b
                populated |= bool(split)
                mismatch |= train != (split in ("", "train", "val"))
                base = base.strip() or aid
                parent = parent.strip()
                group = group.strip() or base
                for key in (aid, base, parent):
                    if key and lineage.setdefault(key, train) != train:
                        raise BoundaryViolationError("cross-split asset_id, base_model_id or parent_id")
                if groups.setdefault(group, train) != train:
                    raise BoundaryViolationError("cross-split group_id")
                if not train:
                    continue
                if aid in self._assets or (group in self._group_splits and self._group_splits[group] - {"train", "val"}):
                    raise BoundaryViolationError("catalog conflicts with existing registry")
                base_ref = base if base in train_set else aid
                parent_ref = parent if parent in train_set and parent != aid else ""
                raw_scale = raw_scale or "1.0"
                entries[aid] = AssetEntry(
                    asset_id=aid, name=name or aid, family_id=family or group,
                    split_name="train", license_tier=LicenseTier.PRIVATE_PRIOR,
                    base_model_id=base_ref, parent_id=parent_ref, group_id=group,
                    scale=float(raw_scale) if base_ref != aid or parent_ref else 1.0,
                    bbox_extents_m=(float(x or 0.06),
                                    float(y or 0.06),
                                    float(z or 0.06)),
                    mass_kg=float(mass or 0.25), friction=float(friction or 0.6),
                    sha256=digest or source_digest or "",
                    metadata={"urdf_relpath": relpath,
                              "source_dataset": dataset, "urdf_root": urdf_root,
                              "source_base_model_id": base, "source_parent_id": parent, "source_scale": raw_scale},
                )
        if (populated and mismatch) or len(entries) != len(train_set):
            raise BoundaryViolationError("objects.csv train membership mismatch")
        self._assets.update(entries)
        for group, train in groups.items():
            if train:
                self._group_splits.setdefault(group, set()).add("train")
        return self

    @_HybridMethod
    def load_xhand_v1_catalog(
        self,
        root_dir: str | Path | None = None,
        *,
        verify_checksums: bool = True,
    ) -> "AssetRegistry":
        resolved_root = Path(root_dir) if root_dir is not None else Path(os.environ.get("AG_XHAND_V1_ROOT", ""))
        if not str(resolved_root) or resolved_root.is_symlink() or not resolved_root.is_dir():
            raise InvalidContractError("missing xhand_v1 directory or AG_XHAND_V1_ROOT")
        for emb in build_tier0_embodiments():
            self.register_embodiment(emb)
            if (
                emb.readiness == ReadinessStage.TASK_SIGNED
                and emb.ik_calibrated
                and not emb.is_floating
                and emb.embodiment_id not in _BLOCKED_EMBODIMENT_IDS
            ):
                self.admit_embodiment(emb)
        if verify_checksums:
            self.verify_xhand_v1_directory(resolved_root)
        objects_path = resolved_root / "objects.csv"
        if not objects_path.is_file() or objects_path.is_symlink():
            raise InvalidContractError(f"missing objects.csv in {resolved_root}")
        train_ids = set(_read_split_ids(resolved_root / "train.txt"))
        test_ids = set(_read_split_ids(resolved_root / "test.txt"))
        if train_ids & test_ids:
            raise BoundaryViolationError("cross-split overlap in xhand_v1 splits")
        with objects_path.open("r", encoding="utf-8", newline="") as fh:
            rows = [
                {k: (v or "").strip() for k, v in raw.items() if k is not None}
                for raw in csv.DictReader(fh)
            ]
        seen_csv_ids: set[str] = set()
        for row in rows:
            aid = row.get("asset_id", "")
            if not aid:
                raise InvalidContractError("objects.csv contains blank asset_id")
            if aid in seen_csv_ids:
                raise BoundaryViolationError(f"objects.csv contains duplicate asset_id {aid}")
            seen_csv_ids.add(aid)
        all_row_ids = seen_csv_ids
        lineage_splits: dict[str, set[str]] = {}
        ordered_rows: list[dict[str, str]] = []
        pending = list(rows)
        registered_csv_ids: set[str] = set()
        while pending:
            next_pending: list[dict[str, str]] = []
            progressed = False
            for row in pending:
                aid = row["asset_id"]
                base_id = row.get("base_model_id") or aid
                parent_id = row.get("parent_id", "")
                parent_ready = not parent_id or parent_id == aid or parent_id not in all_row_ids or parent_id in registered_csv_ids
                base_ready = base_id == aid or base_id not in all_row_ids or base_id in registered_csv_ids
                if parent_ready and base_ready:
                    ordered_rows.append(row)
                    registered_csv_ids.add(aid)
                    progressed = True
                else:
                    next_pending.append(row)
            if not progressed:
                ordered_rows.extend(next_pending)
                break
            pending = next_pending
        unlisted = all_row_ids - (train_ids | test_ids)
        if unlisted:
            raise BoundaryViolationError(
                f"objects.csv contains unlisted asset_ids: {sorted(unlisted)}"
            )
        for row in ordered_rows:
            aid = row["asset_id"]
            if aid in train_ids:
                split_name = "train"
            elif aid in test_ids:
                split_name = "sealed-test"
            else:
                raise BoundaryViolationError(
                    f"objects.csv row {aid} missing from split index"
                )
            declared_a = (row.get("split") or "").strip()
            declared_b = (row.get("split_name") or "").strip()
            if declared_a and declared_b and declared_a != declared_b:
                raise BoundaryViolationError(
                    f"objects.csv conflicting split ({declared_a}) and split_name ({declared_b}) for {aid}"
                )
            declared = declared_a or declared_b
            if declared:
                expected_set = {"train", "val"} if split_name == "train" else {"test", "sealed-test"}
                if declared not in expected_set:
                    raise BoundaryViolationError(
                        f"objects.csv split {declared} conflicts with {split_name} for {aid}"
                    )
            base_id = row.get("base_model_id") or aid
            parent_id = row.get("parent_id", "")
            group_id = row.get("group_id") or base_id or aid
            for label, key in (("asset_id", aid), ("base_model_id", base_id), ("parent_id", parent_id)):
                if not key:
                    continue
                seen = lineage_splits.setdefault(key, set())
                seen.add(split_name)
                if len(seen) > 1 and seen != {"train", "val"}:
                    raise BoundaryViolationError(
                        f"{label} {key} in objects.csv leaks across splits {sorted(seen)}"
                    )
            resolved_base = base_id if base_id in self._assets else aid
            resolved_parent = parent_id if parent_id in self._assets else ""
            raw_scale = float(row.get("scale") or 1.0)
            resolved_scale = raw_scale if (resolved_base != aid or bool(resolved_parent)) else 1.0
            ext = (
                float(row.get("extent_x_m") or 0.06),
                float(row.get("extent_y_m") or 0.06),
                float(row.get("extent_z_m") or 0.06),
            )
            entry = AssetEntry(
                asset_id=aid,
                name=row.get("name") or aid,
                family_id=row.get("family_id") or group_id or "xhand_v1",
                split_name=split_name,
                license_tier=LicenseTier.PRIVATE_PRIOR,
                readiness=ReadinessStage.TASK_SIGNED,
                base_model_id=resolved_base,
                parent_id=resolved_parent,
                group_id=group_id,
                scale=resolved_scale,
                bbox_extents_m=ext,
                mass_kg=float(row.get("mass_kg") or 0.25),
                friction=float(row.get("friction") or 0.60),
                sha256=row.get("sha256") or row.get("source_sha256") or "",
                metadata={
                    "urdf_relpath": row.get("urdf_relpath", ""),
                    "source_base_model_id": base_id,
                    "source_parent_id": parent_id,
                    "source_scale": str(raw_scale),
                },
            )
            self.register_asset(entry)
        return self

    def partition_view(
        self,
        split_name: str,
        val_groups: Iterable[str] | None = None,
    ) -> PartitionView:
        if split_name not in ALLOWED_SPLITS:
            raise InvalidContractError(f"unknown split_name: {split_name}")
        val_group_set = frozenset(val_groups) if val_groups is not None else None
        if split_name == "val":
            if val_group_set is not None:
                selected = [
                    a
                    for a in self._assets.values()
                    if a.split_name in {"train", "val"} and a.group_id in val_group_set
                ]
            else:
                selected = [a for a in self._assets.values() if a.split_name == "val"]
        else:
            selected = [a for a in self._assets.values() if a.split_name == split_name]
            if split_name == "train" and val_group_set:
                selected = [a for a in selected if a.group_id not in val_group_set]
        return PartitionView(
            split_name,
            selected,
            known_assets=self._assets,
            val_groups=val_group_set,
        )

    def record_exposure(self, record: ExposureRecord) -> None:
        self._exposures.append(record)

    def list_exposures(self, asset_id: str | None = None) -> tuple[ExposureRecord, ...]:
        if asset_id is None:
            return tuple(self._exposures)
        return tuple(e for e in self._exposures if e.asset_id == asset_id)

    @staticmethod
    def verify_xhand_v1_directory(root_dir: str | Path) -> dict[str, Any]:
        root = Path(root_dir)
        if not root.is_dir() or root.is_symlink():
            raise InvalidContractError(f"invalid xhand_v1 directory: {root}")
        checksums = _verify_sha256sums(root)

        manifest_path = root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise InvalidContractError(f"missing manifest.json in {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not manifest:
            raise InvalidContractError("manifest.json must be a non-empty JSON object")

        train_ids = _read_split_ids(root / "train.txt")
        test_ids = _read_split_ids(root / "test.txt")
        train_set = set(train_ids)
        test_set = set(test_ids)
        direct_overlap = train_set & test_set
        if direct_overlap:
            raise BoundaryViolationError(
                f"cross-split asset_id overlap between train.txt and test.txt: {sorted(direct_overlap)}"
            )

        objects_path = root / "objects.csv"
        if not objects_path.is_file() or objects_path.is_symlink():
            raise InvalidContractError(f"missing objects.csv in {root}")
        rows_by_id: dict[str, dict[str, str]] = {}
        with objects_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "asset_id" not in reader.fieldnames:
                raise InvalidContractError("objects.csv must include asset_id column")
            for row in reader:
                aid = (row.get("asset_id") or "").strip()
                if not aid:
                    raise InvalidContractError("objects.csv contains blank asset_id")
                if aid in rows_by_id:
                    raise BoundaryViolationError(f"duplicate asset_id in objects.csv: {aid}")
                rows_by_id[aid] = {k: (v or "").strip() for k, v in row.items() if k is not None}

        missing_train = train_set - set(rows_by_id)
        missing_test = test_set - set(rows_by_id)
        if missing_train or missing_test:
            raise InvalidContractError(
                f"split files reference missing objects.csv asset_ids: train={sorted(missing_train)} test={sorted(missing_test)}"
            )
        unlisted = set(rows_by_id) - (train_set | test_set)
        if unlisted:
            raise BoundaryViolationError(
                f"objects.csv contains unlisted asset_ids absent from train.txt/test.txt: {sorted(unlisted)}"
            )

        if "train_count" in manifest and int(manifest["train_count"]) != len(train_ids):
            raise BoundaryViolationError("manifest.json train_count mismatch")
        if "test_count" in manifest and int(manifest["test_count"]) != len(test_ids):
            raise BoundaryViolationError("manifest.json test_count mismatch")
        if isinstance(manifest.get("splits"), dict):
            splits_doc = manifest["splits"]
            for split_key, id_list, id_set in (
                ("train", train_ids, train_set),
                ("test", test_ids, test_set),
            ):
                if split_key not in splits_doc:
                    continue
                spec_val = splits_doc[split_key]
                if isinstance(spec_val, dict):
                    if "assets" not in spec_val and "sha256" not in spec_val:
                        raise BoundaryViolationError(
                            f"manifest.json splits.{split_key} missing assets/sha256"
                        )
                    if "assets" in spec_val and int(spec_val["assets"]) != len(id_list):
                        raise BoundaryViolationError(
                            f"manifest.json splits.{split_key}.assets mismatch against {split_key}.txt"
                        )
                    txt_name = f"{split_key}.txt"
                    if "sha256" in spec_val and txt_name in checksums and str(spec_val["sha256"]).lower() != checksums[txt_name].lower():
                        raise BoundaryViolationError(
                            f"manifest.json splits.{split_key}.sha256 mismatch against {txt_name}"
                        )
                elif set(spec_val) != id_set:
                    raise BoundaryViolationError(
                        f"manifest.json splits.{split_key} mismatch against {split_key}.txt"
                    )

        for split_label, split_ids in (("train", train_set), ("test", test_set)):
            for aid in split_ids:
                declared = rows_by_id[aid].get("split") or rows_by_id[aid].get("split_name") or ""
                if declared:
                    expected_set = {"train", "val"} if split_label == "train" else {"test", "sealed-test"}
                    if declared not in expected_set:
                        raise BoundaryViolationError(
                            f"objects.csv split {declared} conflicts with {split_label}.txt for {aid}"
                        )

        def collect_field(ids: set[str], col: str) -> set[str]:
            if col == "group_id":
                return {
                    rows_by_id[aid].get("group_id") or rows_by_id[aid].get("base_model_id") or aid
                    for aid in ids
                }
            return {rows_by_id[aid][col] for aid in ids if rows_by_id[aid].get(col)}

        for col in ("asset_id", "base_model_id", "parent_id", "group_id"):
            overlap = collect_field(train_set, col) & collect_field(test_set, col)
            if overlap:
                raise BoundaryViolationError(
                    f"cross-split {col} intersection detected: {sorted(overlap)}"
                )

        train_lineage = (
            train_set
            | collect_field(train_set, "base_model_id")
            | collect_field(train_set, "parent_id")
        )
        test_lineage = (
            test_set
            | collect_field(test_set, "base_model_id")
            | collect_field(test_set, "parent_id")
        )
        lineage_overlap = train_lineage & test_lineage
        if lineage_overlap:
            raise BoundaryViolationError(
                f"cross-split lineage intersection detected: {sorted(lineage_overlap)}"
            )

        return {
            "verified": True,
            "root_dir": str(root),
            "total_objects": len(rows_by_id),
            "train_count": len(train_ids),
            "test_count": len(test_ids),
            "sha256_checked": len(checksums),
            "train_digest": hashlib.sha256("\n".join(sorted(train_ids)).encode("utf-8")).hexdigest(),
            "test_digest": hashlib.sha256("\n".join(sorted(test_ids)).encode("utf-8")).hexdigest(),
        }

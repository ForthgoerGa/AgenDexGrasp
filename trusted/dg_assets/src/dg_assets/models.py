import math
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any

from dg_contracts import EmbodimentPublicSpec, InvalidContractError, Pose7D


class LicenseTier(str, Enum):
    TIER0_OPEN = "tier0_open"
    TIER1_FETCH_HASH = "tier1_fetch_hash"
    TIER2_RESTRICTED = "tier2_restricted"
    PRIVATE_PRIOR = "private_prior"


class ReadinessStage(str, Enum):
    DESCRIPTION_ONLY = "description_only"
    DEPS_COMPLETE = "deps_complete"
    LOAD_VERIFIED = "load_verified"
    TASK_SIGNED = "task_signed"


_LICENSE_ALIASES: dict[str, LicenseTier] = {
    "tier0": LicenseTier.TIER0_OPEN,
    "tier0_open": LicenseTier.TIER0_OPEN,
    "tier1": LicenseTier.TIER1_FETCH_HASH,
    "tier1_fetch_hash": LicenseTier.TIER1_FETCH_HASH,
    "tier2": LicenseTier.TIER2_RESTRICTED,
    "tier2_restricted": LicenseTier.TIER2_RESTRICTED,
    "private": LicenseTier.PRIVATE_PRIOR,
    "private_prior": LicenseTier.PRIVATE_PRIOR,
}


def parse_license_tier(value: LicenseTier | str) -> LicenseTier:
    if isinstance(value, LicenseTier):
        return value
    key = str(value).strip().lower()
    if key in _LICENSE_ALIASES:
        return _LICENSE_ALIASES[key]
    raise InvalidContractError(f"unknown license tier: {value}")


def parse_readiness_stage(value: ReadinessStage | str) -> ReadinessStage:
    if isinstance(value, ReadinessStage):
        return value
    try:
        return ReadinessStage(str(value).strip().lower())
    except ValueError as exc:
        raise InvalidContractError(f"unknown readiness stage: {value}") from exc


def _require_positive_finite(value: float, label: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise InvalidContractError(f"{label} must be positive and finite, got {value}")
    return val


@lru_cache(maxsize=256)
def _validated_extents(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (_require_positive_finite(x, "bbox_extents_m"), _require_positive_finite(y, "bbox_extents_m"),
            _require_positive_finite(z, "bbox_extents_m"))


@lru_cache(maxsize=256)
def _box_vertices(extents: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    hx, hy, hz = extents[0] * 0.5, extents[1] * 0.5, extents[2] * 0.5
    return (
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )


@dataclass(frozen=True)
class ExposureRecord:
    asset_id: str
    split_name: str
    license_tier: LicenseTier = LicenseTier.TIER0_OPEN
    readiness: ReadinessStage = ReadinessStage.TASK_SIGNED
    campaign_id: str = ""
    source: str = ""
    train_eligible: bool = False
    digest: str = ""

    def __post_init__(self) -> None:
        if not self.asset_id or not self.split_name:
            raise InvalidContractError("ExposureRecord asset_id and split_name must be non-empty")
        object.__setattr__(self, "license_tier", parse_license_tier(self.license_tier))
        object.__setattr__(self, "readiness", parse_readiness_stage(self.readiness))


_ZERO_OFFSET = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class AssetEntry:
    asset_id: str
    name: str = ""
    family_id: str = "generic"
    split_name: str = ""
    license_tier: LicenseTier = LicenseTier.TIER0_OPEN
    readiness: ReadinessStage = ReadinessStage.TASK_SIGNED
    base_model_id: str = ""
    parent_id: str = ""
    group_id: str = ""
    scale: float = 1.0
    bbox_extents_m: tuple[float, float, float] = (0.05, 0.05, 0.05)
    vertices_local_m: tuple[tuple[float, float, float], ...] = ()
    mass_kg: float = 0.25
    friction: float = 0.6
    com_offset_m: tuple[float, float, float] = _ZERO_OFFSET
    sha256: str = ""
    is_rescaled: bool = False
    exposure_records: tuple[ExposureRecord, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.asset_id:
            raise InvalidContractError("asset_id must be non-empty")
        if not self.name:
            object.__setattr__(self, "name", self.asset_id)
        if not self.family_id:
            raise InvalidContractError("family_id must be non-empty")
        object.__setattr__(self, "license_tier", parse_license_tier(self.license_tier))
        object.__setattr__(self, "readiness", parse_readiness_stage(self.readiness))
        object.__setattr__(self, "scale", _require_positive_finite(self.scale, "scale"))
        object.__setattr__(self, "mass_kg", _require_positive_finite(self.mass_kg, "mass_kg"))
        object.__setattr__(self, "friction", _require_positive_finite(self.friction, "friction"))
        if len(self.bbox_extents_m) != 3:
            raise InvalidContractError("bbox_extents_m must have 3 elements")
        ext = _validated_extents(*self.bbox_extents_m)
        object.__setattr__(self, "bbox_extents_m", ext)
        if len(self.com_offset_m) != 3:
            raise InvalidContractError("com_offset_m must have 3 elements")
        if self.com_offset_m is not _ZERO_OFFSET:
            com = tuple(float(v) for v in self.com_offset_m)
            if not all(map(math.isfinite, com)):
                raise InvalidContractError("com_offset_m must be finite")
            object.__setattr__(self, "com_offset_m", com)
        if not self.vertices_local_m:
            object.__setattr__(self, "vertices_local_m", _box_vertices(ext))
        else:
            verts = []
            for pt in self.vertices_local_m:
                if len(pt) != 3:
                    raise InvalidContractError("vertices_local_m entries must be 3D")
                coords = (float(pt[0]), float(pt[1]), float(pt[2]))
                if not all(math.isfinite(c) for c in coords):
                    raise InvalidContractError("vertices_local_m must be finite")
                verts.append(coords)
            object.__setattr__(self, "vertices_local_m", tuple(verts))
        if not self.group_id:
            fallback_group = self.base_model_id or self.parent_id or self.asset_id
            object.__setattr__(self, "group_id", fallback_group)
        if not self.split_name and not (self.base_model_id and self.base_model_id != self.asset_id) and not self.parent_id:
            object.__setattr__(self, "split_name", "tier0")


@dataclass(frozen=True)
class EmbodimentEntry:
    embodiment_id: str
    side: str
    base_pose_world: Pose7D
    joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    palm_link: str
    fingertip_links: tuple[str, ...]
    arm_dof: int
    hand_dof: int
    active_dof: int
    link_count: int = 0
    urdf_sha256: str = ""
    collision_aliases: tuple[str, ...] = ()
    ik_calibrated: bool = False
    is_floating: bool = False
    readiness: ReadinessStage = ReadinessStage.DESCRIPTION_ONLY
    license_tier: LicenseTier = LicenseTier.TIER0_OPEN
    home_q: tuple[float, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.embodiment_id or not self.palm_link:
            raise InvalidContractError("embodiment_id and palm_link must be non-empty")
        if self.side not in {"left", "right", "single"}:
            raise InvalidContractError(f"invalid side: {self.side}")
        if len(self.joint_names) == 0 or len(self.joint_names) != len(self.joint_limits_rad):
            raise InvalidContractError("joint_names and joint_limits_rad must be non-empty and aligned")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise InvalidContractError("joint_names must be unique")
        norm_limits: list[tuple[float, float]] = []
        for lo, hi in self.joint_limits_rad:
            lo_f, hi_f = float(lo), float(hi)
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f > hi_f:
                raise InvalidContractError(f"invalid joint limit pair {(lo, hi)}")
            norm_limits.append((lo_f, hi_f))
        object.__setattr__(self, "joint_limits_rad", tuple(norm_limits))
        object.__setattr__(self, "readiness", parse_readiness_stage(self.readiness))
        object.__setattr__(self, "license_tier", parse_license_tier(self.license_tier))
        if not self.home_q:
            defaults = tuple(
                min(max(0.0, lo), hi) for lo, hi in norm_limits
            )
            object.__setattr__(self, "home_q", defaults)
        else:
            if len(self.home_q) != len(self.joint_names):
                raise InvalidContractError("home_q length must match joint_names")
            hq = tuple(float(v) for v in self.home_q)
            if not all(math.isfinite(v) for v in hq):
                raise InvalidContractError("home_q must be finite")
            object.__setattr__(self, "home_q", hq)

    def to_public_spec(self) -> EmbodimentPublicSpec:
        return EmbodimentPublicSpec(
            embodiment_id=self.embodiment_id,
            side=self.side,
            base_pose_world=self.base_pose_world,
            joint_names=self.joint_names,
            joint_limits_rad=self.joint_limits_rad,
            palm_link=self.palm_link,
            fingertip_links=self.fingertip_links,
            arm_dof=self.arm_dof,
            hand_dof=self.hand_dof,
        )


@dataclass(frozen=True)
class UrdfCollisionPiece:
    link_name: str
    kind: str
    vertices_link_m: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, int, int], ...]
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    vertices_local_m: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class UrdfCollisionGeometry:
    urdf_path: str
    root_link: str
    pieces: tuple[UrdfCollisionPiece, ...]
    vertices_local_m: tuple[tuple[float, float, float], ...]
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    bbox_extents_m: tuple[float, float, float]
    sha256: str

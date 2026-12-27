from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, overload

from dg_contracts import EmbodimentPublicSpec, Pose7D

ALLOWED_SPLITS: frozenset[str]
DISJOINT_SPLITS: frozenset[str]
RIGHT_BASE_POSE: Pose7D
LEFT_BASE_POSE: Pose7D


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
    com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sha256: str = ""
    is_rescaled: bool = False
    exposure_records: tuple[ExposureRecord, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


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

    def to_public_spec(self) -> EmbodimentPublicSpec: ...


def build_xarm7_xhand_joint_layout(
    side: str,
) -> tuple[tuple[str, ...], tuple[tuple[float, float], ...]]: ...
def compute_cap_train_fold(group_id: str, num_folds: int = 5) -> int: ...
def build_tier0_objects() -> tuple[AssetEntry, ...]: ...
def build_tier0_embodiments() -> tuple[EmbodimentEntry, ...]: ...


class PartitionView:
    split_name: str

    def __init__(
        self,
        split_name: str,
        assets: Iterable[AssetEntry] = (),
        *,
        known_assets: Mapping[str, AssetEntry] | None = None,
        val_groups: Iterable[str] | None = None,
    ) -> None: ...
    def add(self, entry: AssetEntry) -> AssetEntry: ...
    @property
    def assets(self) -> tuple[AssetEntry, ...]: ...
    @property
    def asset_ids(self) -> tuple[str, ...]: ...
    @property
    def split_digest(self) -> str: ...
    def get(self, asset_id: str) -> AssetEntry: ...
    def list_assets(self) -> tuple[AssetEntry, ...]: ...
    def filter_by_family(self, family_id: str) -> tuple[AssetEntry, ...]: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[AssetEntry]: ...
    def __contains__(self, asset_id: object) -> bool: ...


class AssetRegistry:
    def register_asset(self, entry: AssetEntry) -> AssetEntry: ...
    def get_asset(self, asset_id: str) -> AssetEntry: ...
    def list_assets(self, split_name: str | None = None) -> tuple[AssetEntry, ...]: ...
    def register_embodiment(self, entry: EmbodimentEntry) -> EmbodimentEntry: ...
    def get_embodiment(self, embodiment_id: str) -> EmbodimentEntry: ...
    def list_embodiments(self, admitted_only: bool = False) -> tuple[EmbodimentEntry, ...]: ...
    def is_embodiment_admitted(self, embodiment_id: str) -> bool: ...
    def admit_embodiment(self, entry: EmbodimentEntry) -> EmbodimentEntry: ...
    @overload
    def load_tier0_catalog(self, path: str | Path | None = None) -> "AssetRegistry": ...
    @overload
    @classmethod
    def load_tier0_catalog(cls, path: str | Path | None = None) -> "AssetRegistry": ...
    @overload
    def load_xhand_v1_catalog(
        self,
        root_dir: str | Path | None = None,
        *,
        verify_checksums: bool = True,
    ) -> "AssetRegistry": ...
    @overload
    @classmethod
    def load_xhand_v1_catalog(
        cls,
        root_dir: str | Path | None = None,
        *,
        verify_checksums: bool = True,
    ) -> "AssetRegistry": ...
    @overload
    def load_xhand_v1_train_catalog(
        self,
        root_dir: str | Path | None = None,
        *,
        verify_checksums: bool = True,
    ) -> "AssetRegistry": ...
    @overload
    @classmethod
    def load_xhand_v1_train_catalog(
        cls,
        root_dir: str | Path | None = None,
        *,
        verify_checksums: bool = True,
    ) -> "AssetRegistry": ...
    def partition_view(
        self,
        split_name: str,
        val_groups: Iterable[str] | None = None,
    ) -> PartitionView: ...
    def record_exposure(self, record: ExposureRecord) -> None: ...
    def list_exposures(self, asset_id: str | None = None) -> tuple[ExposureRecord, ...]: ...
    @staticmethod
    def verify_xhand_v1_directory(root_dir: str | Path) -> dict[str, Any]: ...


def load_pinned_train_catalog(spec_path: str | Path) -> AssetRegistry: ...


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


def load_urdf_collision_geometry(
    urdf_path: str | Path, *, allowed_root: str | Path | None = None, max_vertices_per_piece: int = 256
) -> UrdfCollisionGeometry: ...
def rescale_collision_geometry_to_span_m(
    geometry: UrdfCollisionGeometry, target_span_m: float = 0.265, axis: int = 1
) -> UrdfCollisionGeometry: ...
def mirror_shadow_urdf(xml: bytes) -> bytes: ...
def mirror_xhand_urdf(xml: bytes) -> bytes: ...
def probe_robot_embodiment_urdf(
    urdf_path: str | Path, *, allowed_root: str | Path | None = None
) -> dict[str, Any]: ...

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_records import CompiledSceneSpec


@dataclass(frozen=True)
class TabletopTaskRules:
    max_steps: int
    hold_s: float
    instruction: str
    metadata: dict[str, Any]
    target_indices: tuple[int, ...]
    protected_indices: tuple[int, ...]


@dataclass(frozen=True)
class BoxGeometrySpec:
    interior_m: tuple[float, float, float]
    object_count: tuple[int, int]
    wall_adjacent: bool
    center_xy_m: tuple[float, float] = ...
    thickness_m: float = ...

    @property
    def rim_z_m(self) -> float: ...
    @property
    def min_extract_z_m(self) -> float: ...
    @property
    def bounds_xy_m(self) -> list[list[float]]: ...
    def drop_objects(
        self, pool: Sequence[dict[str, Any]], rng: random.Random,
        *, forced_target_asset_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]: ...


IN_BOX_VARIANTS: Mapping[str, BoxGeometrySpec]


def build_box_fixtures(variant: str | BoxGeometrySpec) -> list[dict[str, Any]]: ...
def in_box_task_rules(variant: str = "box_standard") -> TabletopTaskRules: ...


@dataclass(frozen=True)
class CabinetGeometrySpec:
    x_front_m: float = 0.48
    depth_m: float = 0.36
    width_m: float = 0.44
    clear_height_m: float = 0.25
    panel_thickness_m: float = 0.020

    @property
    def z_floor_m(self) -> float: ...
    @property
    def interior_aabb_m(self) -> list[list[float]]: ...


IN_CABINET_VARIANTS: Mapping[str, CabinetGeometrySpec]


def build_cabinet_fixtures(variant: str | CabinetGeometrySpec = "cabinet_standard") -> list[dict[str, Any]]: ...
def in_cabinet_task_rules(variant: str = "cabinet_standard") -> TabletopTaskRules: ...


def tabletop_task_rules(
    task_id: TaskId,
    *,
    cardinality: int = 1,
    handled: bool = False,
    legacy_v1: bool = False,
) -> TabletopTaskRules: ...


def compute_seed_commitment(
    task_id: TaskId,
    split_name: str,
    split_digest: str,
    seed: int,
    *,
    forced_target_asset_id: str | None = None,
) -> str: ...


def rescale_tabletop_object(
    obj: dict[str, Any],
    factor: float,
    *,
    allow_sealed_eval: bool = False,
) -> dict[str, Any]: ...


class TaskCompiler:
    asset_registry: AssetRegistry

    def __init__(self, asset_registry: AssetRegistry) -> None: ...
    def compile_episode(
        self,
        task_id: TaskId,
        split_name: str,
        seed: int,
        track: ObservationTrack,
        mode: ExecutionMode,
        *,
        val_groups: Iterable[str] | None = None,
        forced_target_asset_id: str | None = None,
        clutter_tier: str | None = None,
    ) -> CompiledSceneSpec: ...


def default_task_metadata(
    bimanual: bool, *, confined: bool = False, legacy_v1: bool = False,
) -> dict[str, Any]: ...

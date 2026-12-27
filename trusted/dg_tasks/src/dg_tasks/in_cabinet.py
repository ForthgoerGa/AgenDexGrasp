from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from dg_contracts import InvalidContractError

from .tabletop import TabletopTaskRules, _default_task_metadata


@dataclass(frozen=True)
class CabinetGeometrySpec:
    x_front_m: float = 0.46
    depth_m: float = 0.34
    width_m: float = 0.48
    clear_height_m: float = 0.28
    panel_thickness_m: float = 0.020

    @property
    def z_floor_m(self) -> float:
        return self.panel_thickness_m

    @property
    def interior_aabb_m(self) -> list[list[float]]:
        return [
            [self.x_front_m, round(-self.width_m / 2, 6), self.z_floor_m],
            [round(self.x_front_m + self.depth_m, 6), round(self.width_m / 2, 6), round(self.z_floor_m + self.clear_height_m, 6)],
        ]


IN_CABINET_VARIANTS: Mapping[str, CabinetGeometrySpec] = MappingProxyType({
    "cabinet_standard": CabinetGeometrySpec(),
    "cabinet_clutter": CabinetGeometrySpec(clear_height_m=0.26),
})


def _spec(variant: str) -> CabinetGeometrySpec:
    if variant not in IN_CABINET_VARIANTS:
        raise InvalidContractError(f"unknown cabinet variant {variant!r}")
    return IN_CABINET_VARIANTS[variant]


def build_cabinet_fixtures(variant: str | CabinetGeometrySpec = "cabinet_standard") -> list[dict[str, Any]]:
    spec = _spec(variant) if isinstance(variant, str) else variant
    (front, left, floor), (back, right, ceiling) = spec.interior_aabb_m
    t = spec.panel_thickness_m
    x = (front + back + t) / 2
    z = (floor + ceiling) / 2
    span = spec.width_m + 2 * t

    def panel(name: str, center: list[float], size: list[float]) -> dict[str, Any]:
        return {"name": name, "center_m": center, "size_m": size, "role": "cabinet"}

    return [
        panel("floor", [x, 0.0, t / 2], [spec.depth_m + t, span, t]),
        panel("roof", [x, 0.0, ceiling + t / 2], [spec.depth_m + t, span, t]),
        panel("left", [x, left - t / 2, z], [spec.depth_m + t, t, spec.clear_height_m]),
        panel("right", [x, right + t / 2, z], [spec.depth_m + t, t, spec.clear_height_m]),
        panel("back", [back + t / 2, 0.0, z], [t, spec.width_m, spec.clear_height_m]),
    ]


def in_cabinet_task_rules(variant: str = "cabinet_standard") -> TabletopTaskRules:
    spec = _spec(variant)
    return TabletopTaskRules(
        max_steps=3600,
        hold_s=1.0,
        instruction="Extract the target through the open front of the shelf and hold it clear for one second.",
        metadata={
            **_default_task_metadata(False, confined=True),
            "variant": "multi_scene_constraints",
            "cabinet_variant": variant,
            "scene_type": "shelf",
            "top_blocked": True,
            "confined_fixtures": build_cabinet_fixtures(spec),
            "require_clear_extraction_zone": True,
            "extraction_box_aabb_m": spec.interior_aabb_m,
            "min_clearance_m": 0.08,
            "min_lift_m": 0.05,
            "max_penetration_m": 0.002,
            "max_fixture_contact_n": 10.0,
        },
        target_indices=(0,),
        protected_indices=(2,) if variant == "cabinet_clutter" else (),
    )

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from dg_contracts import InvalidContractError

from .tabletop import TabletopTaskRules, _default_task_metadata


@dataclass(frozen=True)
class BoxGeometrySpec:
    interior_m: tuple[float, float, float]
    object_count: tuple[int, int]
    wall_adjacent: bool
    center_xy_m: tuple[float, float] = (0.48, 0.0)
    thickness_m: float = 0.015

    @property
    def rim_z_m(self) -> float:
        return round(self.thickness_m + self.interior_m[2], 6)

    @property
    def min_extract_z_m(self) -> float:
        return round(self.rim_z_m + 0.02, 6)

    @property
    def bounds_xy_m(self) -> list[list[float]]:
        x, y = self.center_xy_m
        sx, sy, _ = self.interior_m
        return [[round(x + sign * sx / 2, 6), round(y + sign * sy / 2, 6)] for sign in (-1, 1)]

    def drop_objects(
        self, pool: Sequence[dict[str, Any]], rng: random.Random,
        *, forced_target_asset_id: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        from .compiler import _random_quat_wxyz, _rotated_local_bounds

        if not pool:
            raise InvalidContractError("no bin-sized objects in partition")
        forced_target = None
        if forced_target_asset_id is not None:
            forced_target = next((obj for obj in pool if obj.get("asset_id") == forced_target_asset_id), None)
            if forced_target is None:
                raise InvalidContractError("forced target is absent from the box pool")
        (x0, y0), (x1, y1) = self.bounds_xy_m
        objects = []
        placed = []
        for i in range(rng.randint(*self.object_count)):
            role = "target" if i == 0 else "distractor"
            for attempt in range(256):
                if attempt % 8 == 0:
                    asset = forced_target if i == 0 and forced_target is not None else rng.choice(pool)
                    obj = dict(asset, name=f"{role}_{i}", role=role)
                    if i == 0 or attempt >= 64:
                        yaw = rng.uniform(-math.pi, math.pi)
                        quat = (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
                    else:
                        quat = _random_quat_wxyz(rng)
                    obj["spawn_pose"] = (0., 0., 0., *quat)
                    lx, ux, ly, uy, lz, uz = _rotated_local_bounds(obj)
                    if self.wall_adjacent:
                        margin = 0.003
                    elif i == 0:
                        margin = 0.038 if attempt < 128 else (0.026 if attempt < 200 else 0.006)
                    else:
                        margin = 0.012 if attempt < 192 else 0.004
                    xs = (x0 - lx + margin, x1 - ux - margin)
                    ys = (y0 - ly + margin, y1 - uy - margin)
                if xs[0] > xs[1] or ys[0] > ys[1]:
                    continue
                if i == 0 and self.wall_adjacent:
                    x, y = rng.choice(xs), rng.choice(ys)
                else:
                    x, y = rng.uniform(*xs), rng.uniform(*ys)
                target_pad = 0.004 if self.wall_adjacent else (0.018 if attempt < 160 else 0.006)
                overlaps = [
                    j for j, (a, b, c, d, _, _) in enumerate(placed)
                    if x + lx < b + (target_pad if j == 0 else 0.004)
                    and x + ux > a - (target_pad if j == 0 else 0.004)
                    and y + ly < d + (target_pad if j == 0 else 0.004)
                    and y + uy > c - (target_pad if j == 0 else 0.004)
                ]
                if 0 in overlaps or (overlaps and attempt < 16):
                    continue
                support = max((placed[j][5] for j in overlaps), default=self.thickness_m)
                settled_top = support + uz - lz
                if settled_top <= self.rim_z_m:
                    break
            else:
                raise InvalidContractError("cannot fit drop within bin")
            if self.wall_adjacent:
                spawn_top = max((placed[j][4] for j in overlaps), default=self.rim_z_m)
                z = spawn_top + rng.uniform(0.025, 0.065) - lz
            elif i == 0:
                # INVARIANT: Low-energy target floor placement prevents high-drop bounce into rigid walls while preserving dynamic settling.
                z = self.thickness_m + 0.006 - lz
            else:
                spawn_top = max((placed[j][4] for j in overlaps), default=self.thickness_m + 0.012)
                z = spawn_top + rng.uniform(0.015, 0.035) - lz
            placed.append((x + lx, x + ux, y + ly, y + uy, z + uz, settled_top))
            obj["spawn_pose"] = (x, y, z, *quat)
            obj["hidden_props"] = {**obj["hidden_props"], "drop_order": i}
            objects.append(obj)
        return tuple(objects)


IN_BOX_VARIANTS: Mapping[str, BoxGeometrySpec] = MappingProxyType({
    "box_standard": BoxGeometrySpec((0.36, 0.30, 0.16), (3, 5), False),
    "box_deep": BoxGeometrySpec((0.34, 0.28, 0.20), (5, 7), False),
})


def _spec(variant: str) -> BoxGeometrySpec:
    if variant not in IN_BOX_VARIANTS:
        raise InvalidContractError(f"unknown in-box variant {variant!r}")
    return IN_BOX_VARIANTS[variant]


def build_box_fixtures(variant: str | BoxGeometrySpec) -> list[dict[str, Any]]:
    spec = _spec(variant) if isinstance(variant, str) else variant
    x, y = spec.center_xy_m
    sx, sy, h = spec.interior_m
    t = spec.thickness_m
    z = t + h / 2
    dx, dy = (sx + t) / 2, (sy + t) / 2
    panels = (
        ("bottom", [x, y, t / 2], [sx + 2*t, sy + 2*t, t]),
        ("x_min", [x - dx, y, z], [t, sy + 2*t, h]),
        ("x_max", [x + dx, y, z], [t, sy + 2*t, h]),
        ("y_min", [x, y - dy, z], [sx, t, h]),
        ("y_max", [x, y + dy, z], [sx, t, h]),
    )
    return [dict(name=name, center_m=center, size_m=size, role="box") for name, center, size in panels]


def in_box_task_rules(variant: str = "box_standard") -> TabletopTaskRules:
    spec = _spec(variant)
    return TabletopTaskRules(
        max_steps=3600,
        hold_s=1.0,
        instruction="Extract the target through the open top and hold it at least 2 cm above the rim for one second.",
        metadata={
            **_default_task_metadata(False, confined=True),
            "variant": variant,
            "scene_type": "deep_box",
            "confined_fixtures": build_box_fixtures(spec),
            "box_bounds_xy_m": spec.bounds_xy_m,
            "box_floor_z_m": spec.thickness_m,
            "wall_adjacent_drop": spec.wall_adjacent,
            "box_rim_z_m": spec.rim_z_m,
            "clutter_generation": "random_drop",
            "drop_zone_xy_m": spec.bounds_xy_m,
            "drop_settle_steps": 240,
            "post_wall_settle_steps": 60,
            "require_clear_extraction_zone": True,
            "min_extract_z_m": spec.min_extract_z_m,
            "min_lift_m": spec.interior_m[2],
            "min_clearance_m": spec.interior_m[2],
            "max_penetration_m": 0.002,
            "max_fixture_contact_n": 20.0,
        },
        target_indices=(0,),
        protected_indices=(),
    )

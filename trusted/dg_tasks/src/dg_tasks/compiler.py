import hashlib
import math
import random
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from dg_assets import AssetEntry, AssetRegistry, EmbodimentEntry, PartitionView
from dg_contracts import (
    BoundaryViolationError,
    ExecutionBudget,
    ExecutionMode,
    InvalidContractError,
    ObservationTrack,
    Pose7D,
    TaskId,
)
from dg_records import CompiledSceneSpec

from .in_box import IN_BOX_VARIANTS, in_box_task_rules
from .in_cabinet import IN_CABINET_VARIANTS, in_cabinet_task_rules
from .tabletop import TabletopTaskRules, _default_task_metadata, tabletop_task_rules


def compute_seed_commitment(
    task_id: TaskId,
    split_name: str,
    split_digest: str,
    seed: int,
    *,
    forced_target_asset_id: str | None = None,
) -> str:
    payload = f"dg-seed-v1:{task_id.value}:{split_name}:{split_digest}:{seed}"
    if forced_target_asset_id is not None:
        payload += f":forced_target:{forced_target_asset_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _budget_for_mode(mode: ExecutionMode, max_steps: int) -> ExecutionBudget:
    max_actions = max(10, max_steps // 6)
    wall_s = 30.0 if max_steps <= 1320 else max(30.0, round(max_steps / 15.0, 1))
    if mode == ExecutionMode.SKILL_CALLING:
        return ExecutionBudget(max_steps=max_steps, max_actions=max_actions, max_wall_s=wall_s, max_tokens=4096, max_tool_calls=32)
    if mode == ExecutionMode.SINGLE_TURN_CODING:
        return ExecutionBudget(max_steps=max_steps, max_actions=max_actions, max_wall_s=wall_s, max_tokens=16384, max_tool_calls=0)
    if mode == ExecutionMode.MULTI_TURN_CODING:
        return ExecutionBudget(max_steps=max_steps, max_actions=max_actions, max_wall_s=max(45.0, wall_s), max_tokens=32768, max_tool_calls=16)
    return ExecutionBudget(max_steps=max_steps, max_actions=max_actions, max_wall_s=wall_s, max_tokens=0, max_tool_calls=0)


def _pick_asset(
    partition: PartitionView,
    rng: random.Random,
    preferred_names: tuple[str, ...],
) -> AssetEntry:
    by_key: dict[str, AssetEntry] = {}
    for entry in partition.assets:
        by_key.setdefault(entry.asset_id, entry)
        by_key.setdefault(entry.name, entry)
    for key in preferred_names:
        if key in by_key:
            return by_key[key]
    pool = sorted(partition.assets, key=lambda a: a.asset_id)
    return pool[rng.randrange(len(pool))]


def _random_quat_wxyz(rng: random.Random) -> tuple[float, float, float, float]:
    u1 = rng.random()
    u2 = rng.random() * math.tau
    u3 = rng.random() * math.tau
    r1 = math.sqrt(max(0.0, 1.0 - u1))
    r2 = math.sqrt(max(0.0, u1))
    return (r2 * math.cos(u3), r1 * math.sin(u2), r1 * math.cos(u2), r2 * math.sin(u3))


def _quat_rotate_point(
    quat: tuple[float, float, float, float],
    point: tuple[float, float, float],
) -> tuple[float, float, float]:
    w, x, y, z = quat
    px, py, pz = point
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return (
        r00 * px + r01 * py + r02 * pz,
        r10 * px + r11 * py + r12 * pz,
        r20 * px + r21 * py + r22 * pz,
    )


def _rotated_local_bounds(obj: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    quat = tuple(float(v) for v in obj["spawn_pose"][3:7])
    verts = obj.get("vertices_local_m")
    if verts:
        pts = [(float(v[0]), float(v[1]), float(v[2])) for v in verts]
    else:
        sx, sy, sz = (float(v) * 0.5 for v in obj["bbox_extents_m"])
        pts = [
            (dx_s, dy_s, dz_s)
            for dx_s in (-sx, sx)
            for dy_s in (-sy, sy)
            for dz_s in (-sz, sz)
        ]
    rotated = [_quat_rotate_point(quat, pt) for pt in pts]
    xs = [p[0] for p in rotated]
    ys = [p[1] for p in rotated]
    zs = [p[2] for p in rotated]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _clamp_in_zone(val: float, half: float, lo: float, hi: float) -> float:
    if lo + half <= hi - half:
        return min(max(val, lo + half), hi - half)
    return 0.5 * (lo + hi)


def _spread_drop(objects: list[dict[str, Any]], table_h: float,
                 zone: tuple[tuple[float, float], tuple[float, float]]) -> float:
    (x0, y0), (x1, y1) = zone
    occupied: list[tuple[float, float, float, float, float]] = []
    for obj in objects:
        x, y, _, *quat = obj["spawn_pose"]
        lx, ux, ly, uy, lz, uz = _rotated_local_bounds(obj)
        xmin, xmax = x0 - lx + .008, x1 - ux - .008
        ymin, ymax = y0 - ly + .008, y1 - uy - .008
        if xmin > xmax or ymin > ymax:
            raise InvalidContractError("object exceeds drop zone")
        candidates = [(min(xmax, max(xmin, x)), min(ymax, max(ymin, y)))]
        candidates.extend((xmin + i * (xmax - xmin) / 24, ymin + j * (ymax - ymin) / 30)
                          for i in range(25) for j in range(31))

        def score(xy: tuple[float, float]) -> tuple[float, float]:
            cx, cy = xy
            top = max((z for a, b, c, d, z in occupied
                       if cx + lx < b + .008 and cx + ux > a - .008
                       and cy + ly < d + .008 and cy + uy > c - .008), default=table_h)
            return top, (cx - x) ** 2 + (cy - y) ** 2

        cx, cy = min(candidates, key=score)
        z = score((cx, cy))[0] + .025 - lz
        obj["spawn_pose"] = (cx, cy, z, *quat)
        occupied.append((cx + lx, cx + ux, cy + ly, cy + uy, z + uz))
    return max(box[4] for box in occupied)


def _simulate_drop_settle(
    objects: list[dict[str, Any]],
    table_h: float,
    drop_zone: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    order = sorted(
        range(len(objects)),
        key=lambda i: (int(objects[i].get("hidden_props", {}).get("drop_order", i)), objects[i]["spawn_pose"][2], i),
    )
    settled_boxes: list[tuple[float, float, float, float, float]] = []
    settled_objs = [dict(obj) for obj in objects]
    ring = [(0.0, 0.0)]
    for radius in (0.04, 0.08, 0.12):
        for k in range(8):
            ang = k * (math.tau / 8.0)
            ring.append((radius * math.cos(ang), radius * math.sin(ang)))
    for idx in order:
        obj = settled_objs[idx]
        pose = obj["spawn_pose"]
        x0_orig, y0_orig = float(pose[0]), float(pose[1])
        lx0, lx1, ly0, ly1, lz0, lz1 = _rotated_local_bounds(obj)
        hx = max(abs(lx0), abs(lx1), 0.005)
        hy = max(abs(ly0), abs(ly1), 0.005)
        best = None
        for ox_off, oy_off in ring:
            cx = x0_orig + ox_off
            cy = y0_orig + oy_off
            if drop_zone is not None:
                if cx - hx < drop_zone[0][0] or cx + hx > drop_zone[1][0]:
                    continue
                if cy - hy < drop_zone[0][1] or cy + hy > drop_zone[1][1]:
                    continue
            bx0, bx1 = cx - hx, cx + hx
            by0, by1 = cy - hy, cy + hy
            support_z = table_h
            for sx0, sx1, sy0, sy1, sz1 in settled_boxes:
                if bx0 < sx1 and bx1 > sx0 and by0 < sy1 and by1 > sy0 and sz1 > support_z:
                    support_z = sz1
            score = (support_z, ox_off * ox_off + oy_off * oy_off)
            if best is None or score < best[0]:
                best = (score, cx, cy, support_z)
            if support_z <= table_h + 1e-6:
                break
        if best is None:
            cx = _clamp_in_zone(x0_orig, hx, drop_zone[0][0], drop_zone[1][0]) if drop_zone is not None else x0_orig
            cy = _clamp_in_zone(y0_orig, hy, drop_zone[0][1], drop_zone[1][1]) if drop_zone is not None else y0_orig
            support_z = table_h
            for sx0, sx1, sy0, sy1, sz1 in settled_boxes:
                if cx - hx < sx1 and cx + hx > sx0 and cy - hy < sy1 and cy + hy > sy0 and sz1 > support_z:
                    support_z = sz1
            best = ((support_z, 0.0), cx, cy, support_z)
        _, x, y, support_z = best
        half_z = max(-lz0, 0.005)
        top_z = max(lz1, 0.005)
        cz = support_z + half_z + 0.0005
        settled_objs[idx] = {**obj, "spawn_pose": (float(x), float(y), float(cz), *pose[3:7])}
        settled_boxes.append((x - hx, x + hx, y - hy, y + hy, cz + top_z))
    return settled_objs


def _compute_overhead_visibility(
    objects: list[dict[str, Any]],
    resolution_m: float = 0.002,
) -> list[tuple[int, float]]:
    if not objects:
        return []
    bounds: list[tuple[float, float, float, float, float]] = []
    for obj in objects:
        x, y, z = (float(v) for v in obj["spawn_pose"][:3])
        lx0, lx1, ly0, ly1, _, lz1 = _rotated_local_bounds(obj)
        bounds.append((x + lx0, x + lx1, y + ly0, y + ly1, z + lz1))
    x0 = min(b[0] for b in bounds)
    x1 = max(b[1] for b in bounds)
    y0 = min(b[2] for b in bounds)
    y1 = max(b[3] for b in bounds)
    nx = max(1, int(math.ceil((x1 - x0) / resolution_m)))
    ny = max(1, int(math.ceil((y1 - y0) / resolution_m)))
    total_px = [0] * len(objects)
    vis_px = [0] * len(objects)
    for ix in range(nx):
        gx = x0 + (ix + 0.5) * resolution_m
        for iy in range(ny):
            gy = y0 + (iy + 0.5) * resolution_m
            top_idx = -1
            top_z = -math.inf
            for idx, (bx0, bx1, by0, by1, bz1) in enumerate(bounds):
                if bx0 <= gx <= bx1 and by0 <= gy <= by1:
                    total_px[idx] += 1
                    if bz1 > top_z:
                        top_z = bz1
                        top_idx = idx
            if top_idx >= 0:
                vis_px[top_idx] += 1
    out: list[tuple[int, float]] = []
    for total, vis in zip(total_px, vis_px, strict=True):
        denom = max(1, total)
        out.append((vis, float(vis) / float(denom)))
    return out


def _make_object_dict(
    asset: AssetEntry,
    instance_name: str,
    role: str,
    xyz: tuple[float, float, float],
    yaw_rad: float = 0.0,
    *,
    fixed: bool = False,
    quat_wxyz: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    if quat_wxyz is None:
        quat = (float(math.cos(yaw_rad * 0.5)), 0.0, 0.0, float(math.sin(yaw_rad * 0.5)))
    else:
        norm = math.sqrt(sum(c * c for c in quat_wxyz))
        quat = tuple(float(c / norm) for c in quat_wxyz) if norm > 0.0 else (1.0, 0.0, 0.0, 0.0)
    return {
        "name": instance_name,
        "asset_id": asset.asset_id,
        "family_id": asset.family_id,
        "group_id": asset.group_id,
        "split_name": asset.split_name,
        "role": role,
        "spawn_pose": (float(xyz[0]), float(xyz[1]), float(xyz[2]), *quat),
        "bbox_extents_m": asset.bbox_extents_m,
        "vertices_local_m": asset.vertices_local_m,
        "hidden_props": {
            "mass_kg": float(asset.mass_kg),
            "friction": float(asset.friction),
            "com_x_m": float(asset.com_offset_m[0]),
            "com_y_m": float(asset.com_offset_m[1]),
            "com_z_m": float(asset.com_offset_m[2]),
            "license_tier": asset.license_tier.value,
            "fixed": bool(fixed),
        },
    }


def _place_on_z(obj: dict[str, Any], surface_z_m: float) -> dict[str, Any]:
    # INVARIANT: Place lowest rotated local vertex on surface_z_m regardless of URDF local origin offset.
    _, _, _, _, z0, _ = _rotated_local_bounds(obj)
    x, y, _, *quat = obj["spawn_pose"]
    obj["spawn_pose"] = (float(x), float(y), float(surface_z_m - z0), *quat)
    return obj


def _select_embodiments(
    registry: AssetRegistry,
    bimanual: bool,
) -> tuple[EmbodimentEntry, ...]:
    admitted = registry.list_embodiments(admitted_only=True)
    by_side: dict[str, EmbodimentEntry] = {}
    for emb in admitted:
        if emb.side not in by_side:
            by_side[emb.side] = emb
    if bimanual:
        if "right" not in by_side or "left" not in by_side:
            raise BoundaryViolationError("bimanual task requires admitted right and left embodiments")
        return (by_side["right"], by_side["left"])
    if "right" in by_side:
        return (by_side["right"],)
    if "single" in by_side:
        return (by_side["single"],)
    if "left" in by_side:
        return (by_side["left"],)
    raise BoundaryViolationError("no admitted embodiment available in registry")


def _enforce_same_split(
    objects: tuple[dict[str, Any], ...],
    partition: PartitionView,
    target_indices: tuple[int, ...],
    forbidden_indices: tuple[int, ...],
    protected_indices: tuple[int, ...],
) -> None:
    allowed_splits = {"train", "val"} if partition.split_name == "val" else {partition.split_name}
    for idx, obj in enumerate(objects):
        aid = obj["asset_id"]
        if aid not in partition:
            raise BoundaryViolationError(f"object {idx} ({aid}) is outside partition {partition.split_name}")
        if obj["split_name"] not in allowed_splits:
            raise BoundaryViolationError(
                f"object {idx} ({aid}) split {obj['split_name']} violates split {partition.split_name}"
            )
    if not target_indices:
        raise InvalidContractError("compiled scene must have at least one target_index")
    n_obj = len(objects)
    seen: set[int] = set()
    for group_name, idxs in (
        ("target", target_indices),
        ("forbidden", forbidden_indices),
        ("protected", protected_indices),
    ):
        for idx in idxs:
            if idx < 0 or idx >= n_obj:
                raise InvalidContractError(f"{group_name} index {idx} out of bounds for {n_obj} objects")
            if idx in seen:
                raise InvalidContractError(f"overlapping role index {idx}")
            seen.add(idx)


def _cabinet_objects(
    partition: PartitionView, rng: random.Random, variant: str, forced_target: AssetEntry | None,
) -> list[dict[str, Any]]:
    spec = IN_CABINET_VARIANTS[variant]
    clutter = variant == "cabinet_clutter"
    if clutter:
        # INVARIANT: Keep central extraction corridor >= 220 mm wide between front flankers so anthropomorphic hands fit without unsolvable barricade occlusion.
        slots = [(0.65, 0.0), (0.53, -0.165), (0.70, 0.165), (0.53, 0.165), (0.70, -0.165)]
        slots = slots[:rng.randint(4, 5)]
    else:
        slots = [(rng.uniform(0.55, 0.68), rng.uniform(-0.10, 0.10))]
    pool = sorted(
        (asset for asset in partition.assets
         if max(asset.bbox_extents_m[:2]) <= 0.11 and asset.bbox_extents_m[2] <= spec.clear_height_m - 0.09),
        key=lambda asset: asset.asset_id,
    )
    if forced_target is not None and forced_target not in pool:
        raise InvalidContractError("forced target does not fit the cabinet")
    if not pool:
        raise InvalidContractError("no assets fit the cabinet")
    objects = []
    for i, (x, y) in enumerate(slots):
        role = ("target", "forbidden", "protected")[i] if i < 3 else "distractor"
        asset = forced_target if i == 0 and forced_target is not None else rng.choice(pool)
        obj = _make_object_dict(asset, f"{role}_{i}", role, (x, y, 0.0), rng.uniform(-0.15, 0.15))
        x0, x1, y0, y1, z0, z1 = _rotated_local_bounds(obj)
        if max(x1 - x0, y1 - y0) >= 0.14 or z1 - z0 >= spec.clear_height_m:
            raise InvalidContractError("asset vertices exceed cabinet slot")
        obj["spawn_pose"] = (x - (x0 + x1) / 2, y - (y0 + y1) / 2, spec.z_floor_m - z0, *obj["spawn_pose"][3:])
        objects.append(obj)
    return objects


class TaskCompiler:
    def __init__(self, asset_registry: AssetRegistry) -> None:
        self.asset_registry = asset_registry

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
    ) -> CompiledSceneSpec:
        try:
            task_enum = TaskId(task_id)
            track_enum = ObservationTrack(track)
            mode_enum = ExecutionMode(mode)
        except ValueError as exc:
            raise InvalidContractError(f"invalid task/track/mode enum: {exc}") from exc
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise InvalidContractError(f"seed must be a non-negative integer, got {seed!r}")

        if clutter_tier is not None and (task_enum != TaskId.T3 or clutter_tier not in ("sparse", "dense", "ultra")):
            raise InvalidContractError(f"clutter_tier requires T3 and sparse/dense/ultra, got {clutter_tier!r}")

        partition = self.asset_registry.partition_view(split_name, val_groups=val_groups)
        if len(partition) == 0:
            raise InvalidContractError(f"partition {split_name} has zero assets")

        forced_target = None
        if forced_target_asset_id is not None:
            if forced_target_asset_id not in partition:
                raise InvalidContractError("forced target asset is outside the partition")
            forced_target = partition.get(forced_target_asset_id)

        split_digest = partition.split_digest
        seed_commitment = compute_seed_commitment(
            task_enum, split_name, split_digest, seed, forced_target_asset_id=forced_target_asset_id,
        )
        rng = random.Random(int(seed_commitment[:16], 16))
        table_h = 0.0
        hz = 120.0

        bimanual = task_enum == TaskId.T6
        selected_embs = _select_embodiments(self.asset_registry, bimanual=bimanual)

        objects: list[dict[str, Any]] = []
        target_indices: tuple[int, ...] = (0,)
        forbidden_indices: tuple[int, ...] = ()
        protected_indices: tuple[int, ...] = ()
        hold_s = 1.0
        max_steps = 3600 if task_enum == TaskId.T3 else (960 if task_enum in (TaskId.T2, TaskId.T4) else 1080)
        instruction = ""
        meta = _default_task_metadata(bimanual)
        rules: TabletopTaskRules | None = None

        if bimanual:
            dx = 0.35 + rng.uniform(-0.04, 0.04)
            dy = rng.uniform(-0.04, 0.04)
        else:
            side_sign = -1.0 if selected_embs[0].side == "right" else 1.0
            dx = 0.30 + rng.uniform(-0.03, 0.03)
            dy = 0.20 * side_sign + rng.uniform(-0.04, 0.04)
        yaw = rng.uniform(-0.35, 0.35)

        if task_enum == TaskId.T1:
            target_asset = forced_target or _pick_asset(partition, rng, ("cube", "cylinder", "mug"))
            target_obj = _place_on_z(_make_object_dict(target_asset, "target_0", "target", (dx, dy, table_h), yaw), table_h)
            objects.append(target_obj)
            if seed % 2 == 1:
                blocker = _pick_asset(partition, rng, ("blocker_plate", "tray", "cube"))
                _, _, _, _, _, tz1 = _rotated_local_bounds(target_obj)
                blocker_floor_z = float(target_obj["spawn_pose"][2]) + tz1 + 0.12
                objects.append(
                    _place_on_z(
                        _make_object_dict(blocker, "blocker_1", "protected", (dx, dy, table_h), 0.0, fixed=True),
                        blocker_floor_z,
                    )
                )
                protected_indices = (1,)
                instruction = "Grasp the target object from the side beneath the overhead blocker plate and lift it."
                meta.update({"variant": "top_blocked_side_grasp", "top_blocked": True, "grasp_direction": "side"})
            else:
                instruction = "Grasp and lift the target object above the tabletop."
                meta.update({"variant": "single_object", "grasp_direction": "any"})
        elif task_enum == TaskId.T2:
            target_asset = forced_target or _pick_asset(partition, rng, ("mug", "cylinder", "cube"))
            prot_asset = _pick_asset(partition, rng, ("tiny_nut", "cube"))
            objects.append(_place_on_z(_make_object_dict(target_asset, "target_0", "target", (dx, dy, table_h), yaw), table_h))
            objects.append(_place_on_z(_make_object_dict(prot_asset, "protected_1", "protected", (dx + 0.14, dy + 0.09, table_h), 0.0), table_h))
            protected_indices = (1,)
            instruction = "Perform a functional grasp on the target aperture or handle while keeping the neighbor undisturbed."
            meta.update(
                {
                    "variant": "functional_grasping",
                    "require_functional_zone_unobstructed": True,
                    "max_tilt_deg": 15.0,
                }
            )
        elif task_enum == TaskId.T3:
            tier = clutter_tier if clutter_tier is not None else ("dense" if seed % 2 == 0 else "ultra")
            if tier == "sparse":
                n_items = rng.randint(4, 8)
            elif tier == "dense":
                n_items = rng.randint(9, 15)
            else:
                n_items = rng.randint(16, 25)
            drop_x0 = max(0.15, dx - 0.14)
            drop_x1 = min(0.76, dx + 0.28)
            drop_y0 = max(-0.38, dy - 0.16)
            drop_y1 = min(0.38, dy + 0.26)
            raw_specs: list[dict[str, Any]] = []
            pool_names = (
                ("cube", "cylinder"),
                ("cylinder", "tiny_nut", "cube"),
                ("cube", "tiny_nut", "cylinder"),
            )
            for idx in range(n_items):
                if forced_target is not None and idx == 0:
                    asset = forced_target
                else:
                    asset = _pick_asset(partition, rng, pool_names[idx % len(pool_names)])
                quat = _random_quat_wxyz(rng)
                probe = _make_object_dict(asset, f"clutter_{idx}", "distractor", (0.0, 0.0, 0.0), quat_wxyz=quat)
                lx0, lx1, ly0, ly1, _, _ = _rotated_local_bounds(probe)
                hx = max(abs(lx0), abs(lx1), 0.005)
                hy = max(abs(ly0), abs(ly1), 0.005)
                mx = hx + 0.015
                my = hy + 0.015
                if idx == n_items - 1:
                    ox = _clamp_in_zone(dx + rng.uniform(-0.03, 0.03), mx, drop_x0, drop_x1)
                    oy = _clamp_in_zone(dy + rng.uniform(-0.03, 0.03), my, drop_y0, drop_y1)
                else:
                    ox = rng.uniform(drop_x0 + mx, drop_x1 - mx) if drop_x0 + mx < drop_x1 - mx else 0.5 * (drop_x0 + drop_x1)
                    oy = rng.uniform(drop_y0 + my, drop_y1 - my) if drop_y0 + my < drop_y1 - my else 0.5 * (drop_y0 + drop_y1)
                probe["spawn_pose"] = (ox, oy, table_h, *probe["spawn_pose"][3:])
                raw_specs.append(probe)
            zone = ((.20, -.38), (.80, .38))
            drop_order = raw_specs if forced_target is None else raw_specs[1:] + raw_specs[:1]
            for order, obj in enumerate(drop_order):
                obj["hidden_props"]["drop_order"] = order
            max_spawn_top_z = _spread_drop(drop_order, table_h, zone)
            settled_preview = _simulate_drop_settle(raw_specs, table_h, zone)
            vis_stats = _compute_overhead_visibility(settled_preview, resolution_m=0.002)
            eligible = [
                i for i, (v_px, v_frac) in enumerate(vis_stats)
                if v_px >= 16 and v_frac >= 0.10
            ]
            if forced_target is not None:
                if 0 not in eligible:
                    raise InvalidContractError("forced target is occluded")
                eligible = [0]
            elif not eligible:
                eligible = list(range(len(raw_specs)))
            target_pick = max(
                eligible,
                key=lambda i: (
                    vis_stats[i][1] >= 0.90,
                    -((settled_preview[i]["spawn_pose"][0] - dx) ** 2 + (settled_preview[i]["spawn_pose"][1] - dy) ** 2),
                    vis_stats[i][1],
                    settled_preview[i]["spawn_pose"][2],
                ),
            )
            dists = sorted(
                [i for i in range(len(raw_specs)) if i != target_pick],
                key=lambda i: (
                    (settled_preview[i]["spawn_pose"][0] - settled_preview[target_pick]["spawn_pose"][0]) ** 2
                    + (settled_preview[i]["spawn_pose"][1] - settled_preview[target_pick]["spawn_pose"][1]) ** 2
                ),
                reverse=True,
            )
            forb_pick = dists[0]
            prot_pick = dists[1]
            ordered_indices = [target_pick, forb_pick, prot_pick] + [
                i for i in range(len(raw_specs)) if i not in {target_pick, forb_pick, prot_pick}
            ]
            for new_idx, old_idx in enumerate(ordered_indices):
                role = "target" if new_idx == 0 else ("forbidden" if new_idx == 1 else ("protected" if new_idx == 2 else "distractor"))
                item = dict(raw_specs[old_idx])
                item["role"] = role
                item["name"] = f"{role}_{new_idx}"
                objects.append(item)
            target_indices = (0,)
            forbidden_indices = (1,)
            protected_indices = (2,)
            t_vis_px, t_vis_frac = vis_stats[target_pick]
            instruction = "Grasp and lift the target object out of tabletop clutter while avoiding forbidden and protected items."
            meta.update(
                {
                    "variant": "dense_clutter_grasping",
                    "clutter_generation": "random_drop",
                    "drop_zone_xy_m": zone,
                    "drop_wall_height_m": round(max(0.65, max_spawn_top_z - table_h + 0.18), 3),
                    "drop_settle_steps": 240,
                    "post_wall_settle_steps": 60,
                    "tier": tier,
                    "object_count": len(objects),
                    "visible_pixels": int(t_vis_px),
                    "visible_fraction": float(t_vis_frac),
                }
            )
        elif task_enum == TaskId.T4:
            target_asset = forced_target or _pick_asset(partition, rng, ("tiny_nut", "cube"))
            forb_asset = _pick_asset(partition, rng, ("mug", "cylinder"))
            prot_asset = _pick_asset(partition, rng, ("cylinder", "cube"))
            dist_asset = _pick_asset(partition, rng, ("cube", "mug"))
            specs = (
                (target_asset, "target", (dx, dy)),
                (forb_asset, "forbidden", (dx - 0.12, dy - 0.08)),
                (prot_asset, "protected", (dx + 0.13, dy - 0.07)),
                (dist_asset, "distractor", (dx + 0.02, dy + 0.15)),
            )
            for idx, (asset, role, (ox, oy)) in enumerate(specs):
                objects.append(_place_on_z(_make_object_dict(asset, f"{role}_{idx}", role, (ox, oy, table_h), 0.0), table_h))
            forbidden_indices = (1,)
            protected_indices = (2,)
            instruction = "Perform a precision grasp of the small target without touching forbidden or protected objects."
            meta.update({"variant": "tiny_object_grasping", "min_lift_m": 0.08, "min_clearance_m": 0.06})
        elif task_enum == TaskId.T5:
            cardinality = (2, 3, 4, 2, 3)[seed % 5]
            rules = tabletop_task_rules(task_enum, cardinality=cardinality)
            cluster_assets = [
                _pick_asset(partition, rng, ("tiny_nut", "cube"))
                if cardinality >= 3
                else _pick_asset(partition, rng, ("cube", "tiny_nut", "cylinder"))
                for _ in range(cardinality)
            ]
            if forced_target is not None:
                cluster_assets[0] = forced_target
            max_ex = max(a.bbox_extents_m[0] for a in cluster_assets)
            max_ey = max(a.bbox_extents_m[1] for a in cluster_assets)
            step_x = max_ex + 0.002
            step_y = max_ey + 0.002
            coords: list[tuple[float, float]] = []
            if cardinality == 3:
                coords = [
                    (dx - 0.5 * step_x, dy - 0.5 * step_y),
                    (dx - 0.5 * step_x, dy + 0.5 * step_y),
                    (dx + 0.5 * step_x, dy),
                ]
            else:
                cols = 1 if cardinality == 2 else 2
                rows = int(math.ceil(cardinality / cols))
                for k in range(cardinality):
                    c_idx = k // rows
                    r_idx = k % rows
                    lx = (c_idx - (cols - 1) * 0.5) * step_x
                    ly = (r_idx - (rows - 1) * 0.5) * step_y
                    coords.append((dx + lx, dy + ly))
            for idx, (asset, (ox, oy)) in enumerate(zip(cluster_assets, coords, strict=True)):
                objects.append(_place_on_z(_make_object_dict(asset, f"target_{idx}", "target", (ox, oy, table_h), 0.0), table_h))
            prot = _pick_asset(partition, rng, ("mug", "cylinder", "cube"))
            objects.append(
                _place_on_z(
                    _make_object_dict(
                        prot,
                        f"protected_{cardinality}",
                        "protected",
                        (dx + 0.17, dy, table_h),
                        0.0,
                    ),
                    table_h,
                )
            )
        elif task_enum == TaskId.T6:
            handled = seed % 2 == 0
            rules = tabletop_task_rules(task_enum, handled=handled)
            carrier_names = ("tray", "cube") if handled else ("box_large", "cube")
            carrier = forced_target or _pick_asset(partition, rng, carrier_names)
            objects.append(
                _place_on_z(
                    _make_object_dict(carrier, "target_0", "target", (0.32 + (dx - 0.35) * 0.4, dy * 0.4, table_h), 0.0),
                    table_h,
                )
            )
        elif task_enum == TaskId.T7:
            scene_type = ("tabletop", "shelf", "deep_box")[seed % 3]
            if scene_type == "shelf":
                variant = ("cabinet_standard", "cabinet_clutter")[(seed // 3) % 2]
                rules = in_cabinet_task_rules(variant)
                objects = _cabinet_objects(partition, rng, variant, forced_target)
                rules.metadata["object_count"] = len(objects)
                forbidden_indices = (1,) if variant == "cabinet_clutter" else ()
                base = Pose7D((0.0, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0))
                selected_embs = (replace(selected_embs[0], base_pose_world=base),)
            elif scene_type == "deep_box":
                variant = "box_standard" if seed % 2 == 0 else "box_deep"
                rules = in_box_task_rules(variant)
                pool = [
                    _make_object_dict(asset, asset.name, "distractor", (0.0, 0.0, 0.0))
                    for asset in sorted(partition.assets, key=lambda a: a.asset_id)
                    if math.hypot(*asset.bbox_extents_m) <= 0.14
                ]
                box = IN_BOX_VARIANTS[variant]
                objects.extend(box.drop_objects(pool, rng, forced_target_asset_id=forced_target_asset_id))
                rules.metadata["object_count"] = len(objects)
            else:
                target_asset = forced_target or _pick_asset(partition, rng, ("cube", "mug", "cylinder"))
                objects.append(_place_on_z(_make_object_dict(target_asset, "target_0", "target", (dx, dy, table_h), yaw * 0.5), table_h))
                prot = _pick_asset(partition, rng, ("tiny_nut", "cube"))
                objects.append(_place_on_z(_make_object_dict(prot, "protected_1", "protected", (dx + 0.16, dy + 0.10, table_h), 0.0), table_h))
                protected_indices = (1,)
                instruction = f"Grasp and extract the target object inside the {scene_type} constraint geometry."
                meta.update(
                    {
                        "variant": "multi_scene_constraints",
                        "scene_type": scene_type,
                        "top_blocked": False,
                        "require_clear_extraction_zone": True,
                    }
                )
        elif task_enum == TaskId.T8:
            target_asset = forced_target or _pick_asset(partition, rng, ("mug", "cube", "cylinder"))
            prot = _pick_asset(partition, rng, ("tiny_nut", "cylinder", "cube"))
            objects.append(_place_on_z(_make_object_dict(target_asset, "target_0", "target", (dx, dy, table_h), yaw), table_h))
            objects.append(_place_on_z(_make_object_dict(prot, "protected_1", "protected", (dx + 0.16, dy - 0.09, table_h), 0.0), table_h))
            protected_indices = (1,)
            instruction = "Execute a cross-embodiment transfer grasp from the paired initial state."
            meta.update(
                {
                    "variant": "cross_embodiment_transfer",
                    "baseline_embodiment": "xarm7_xhand_2camfe_right",
                    "require_paired_initial_state": True,
                    "forbid_seen_hand_as_zero_shot": True,
                }
            )
        elif task_enum == TaskId.T9:
            dyn_mode = ("constant_conveyor", "accelerating_slide", "rolling_drop")[seed % 3]
            target_asset = forced_target or _pick_asset(partition, rng, ("cylinder", "cube", "mug"))
            prot = _pick_asset(partition, rng, ("tiny_nut", "cube"))
            objects.append(_place_on_z(_make_object_dict(target_asset, "target_0", "target", (dx, dy, table_h), yaw * 0.5), table_h))
            objects.append(_place_on_z(_make_object_dict(prot, "protected_1", "protected", (dx + 0.18, dy + 0.12, table_h), 0.0), table_h))
            protected_indices = (1,)
            instruction = f"Track and causally grasp the moving target under {dyn_mode} dynamics."
            meta.update(
                {
                    "variant": "dynamic_scene_grasping",
                    "dynamic_mode": dyn_mode,
                    "require_causal_clock": True,
                    "forbid_future_trajectory_access": True,
                    "catch_window_s": [0.4, 3.2],
                }
            )

        if rules is not None:
            max_steps = rules.max_steps
            hold_s = rules.hold_s
            instruction = rules.instruction
            meta = rules.metadata
            target_indices = rules.target_indices
            protected_indices = rules.protected_indices

        if forced_target is not None and objects[target_indices[0]]["asset_id"] != forced_target.asset_id:
            raise InvalidContractError("could not place forced target")
        obj_tuple = tuple(objects)
        _enforce_same_split(obj_tuple, partition, target_indices, forbidden_indices, protected_indices)

        episode_id = f"ep_{task_enum.value.lower()}_{split_name}_{track_enum.value.lower()}_{mode_enum.value.lower()}_{seed_commitment[:12]}"
        return CompiledSceneSpec(
            episode_id=episode_id,
            task_id=task_enum,
            track=track_enum,
            mode=mode_enum,
            split_name=split_name,
            split_digest=split_digest,
            seed_commitment=seed_commitment,
            hz=hz,
            hold_s=hold_s,
            max_steps=max_steps,
            table_height_m=table_h,
            embodiments=tuple(e.to_public_spec() for e in selected_embs),
            embodiment_urdf_sha256s=tuple(e.urdf_sha256 for e in selected_embs),
            initial_robot_q=tuple(e.home_q for e in selected_embs),
            objects=obj_tuple,
            target_indices=target_indices,
            forbidden_indices=forbidden_indices,
            protected_indices=protected_indices,
            budget=_budget_for_mode(mode_enum, max_steps),
            instruction=instruction,
            task_metadata=meta,
        )

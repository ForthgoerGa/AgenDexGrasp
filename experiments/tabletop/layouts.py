"""Tabletop object layouts in SI units. No cameras or simulator imports."""

import itertools
import math
from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from dg_tasks import rescale_tabletop_object
from tabletop_spec import SPEC

_SPAWN_Z_M = SPEC["work_surface_z_m"] + 0.002

MULTI = {f"multi{n}": n for n in range(2, 7)}
DUAL = {"carrier": True, "handle_free": False}
_CORNERS = np.asarray(list(itertools.product((-0.5, 0.5), repeat=3)))


def _points(vertices):
    return tuple(tuple(map(float, row)) for row in vertices)


def _rotation(obj):
    return Rotation.from_quat(np.roll(obj["spawn_pose"][3:], -1))


def _bounds(obj):
    v = _rotation(obj).apply(obj["vertices_local_m"])
    return v.min(axis=0), v.max(axis=0)


def _place(obj, x, y, index, role):
    lo, hi = _bounds(obj)
    center = (lo + hi) / 2
    pose = (float(x - center[0]), float(y - center[1]), float(_SPAWN_Z_M - lo[2]))
    return dict(obj, name=f"{role}_{index}", role=role, spawn_pose=pose + obj["spawn_pose"][3:])


def cluster(targets: Sequence[dict], protected: dict) -> tuple[dict, ...]:
    """Fit two to six targets within a compact array with 2 mm initial gaps."""
    n = len(targets)
    if not 2 <= n <= 6:
        raise ValueError("expected two to six targets")
    span = {2: 0.048, 3: 0.034, 4: 0.042, 5: 0.032, 6: 0.032}[n]
    rows = n if n <= 3 else math.ceil(n / 2)
    cols = math.ceil(n / rows)
    out = []
    for i, obj in enumerate(targets):
        lo, hi = _bounds(obj)
        scaled = rescale_tabletop_object(obj, float(span / max((hi - lo)[:2])))
        col, row = divmod(i, rows)
        count = min(rows, n - col * rows)
        x = 0.435 + (col - (cols - 1) / 2) * (span + 0.002)
        y = -0.045 + (row - (count - 1) / 2) * (span + 0.002)
        out.append(_place(scaled, x, y, i, "target"))
    out.append(_place(protected, 0.655, 0.035, n, "protected"))
    return tuple(out)


def carrier(source: dict, handled: bool) -> tuple[dict, ...]:
    """Use a common bowl body. Rotate its principal Y axis into the task's vertical Z."""
    width = 0.225 if handled else 0.275
    obj = rescale_tabletop_object(source, float(width / max(source["bbox_extents_m"])))
    rotation = Rotation.from_euler("x", 90, degrees=True)
    pieces = [_points(rotation.apply(piece)) for piece in obj["mesh_pieces"]]
    inertia = np.asarray(obj["diagonal_inertia_kg_m2"])[[0, 2, 1]]
    mass = obj["hidden_props"]["mass_kg"]
    grips = []
    if handled:
        # INVARIANT: Paired grips are symmetric about the center of mass, leaving the inertia diagonal.
        radius = width / 2
        for side in (-1, 1):
            for x in (-0.036, 0.036):
                grips.append(((x, side * (radius + 0.009), 0.0), (0.014, 0.072, 0.016)))
            grips.append(((0.0, side * (radius + 0.045), 0.0), (0.086, 0.017, 0.016)))
        for origin, dims in grips:
            p, size = np.array(origin), np.array(dims)
            pieces.append(_points(_CORNERS * size + p))
            kg = float(np.prod(size) * 850.0)
            mass += kg
            inertia += kg * (((size @ size) - size**2) / 12 + (p @ p) - p**2)
    vertices = tuple(itertools.chain.from_iterable(pieces))
    obj.update(
        spawn_pose=(0.425, 0.0, _SPAWN_Z_M - min(v[2] for v in vertices), 1., 0., 0., 0.),
        mesh_pieces=tuple(pieces), vertices_local_m=vertices,
        bbox_extents_m=tuple(map(float, np.ptp(vertices, axis=0))),
        diagonal_inertia_kg_m2=tuple(map(float, inertia)),
        hidden_props={**obj["hidden_props"], "mass_kg": mass},
        visual_rx_deg=90., grip_boxes=tuple(grips),
    )
    return (obj,)


def random_drop_clutter(
    assets: Sequence[dict],
    *,
    seed: int,
    drop_zone_xy_m: tuple[tuple[float, float], tuple[float, float]] = ((0.26, -0.24), (0.76, 0.24)),
    drop_base_z_m: float = 0.24,
) -> tuple[dict, ...]:
    """Generate ClutterDexGrasp-style non-overlapping 3D drop poses for tabletop clutter."""
    if len(assets) < 3:
        raise ValueError("clutter drop requires at least three objects")
    derived_seed = (int(seed) * 2654435761 + 1013904223) & 0xFFFFFFFF
    rng = np.random.default_rng(derived_seed)
    (x0, y0), (x1, y1) = drop_zone_xy_m
    base_z = float(SPEC["work_surface_z_m"]) + drop_base_z_m
    n = len(assets)
    drop_perm = rng.permutation(n).tolist()
    raw: list[dict] = []
    placed_boxes: list[tuple[float, float, float, float, float]] = []
    for drop_idx, asset_idx in enumerate(drop_perm):
        src = assets[asset_idx]
        obj = dict(src)
        obj["hidden_props"] = {**src["hidden_props"], "drop_order": drop_idx}
        rot = Rotation.random(random_state=rng)
        quat_wxyz = tuple(float(v) for v in np.roll(rot.as_quat(), 1))
        verts = src.get("vertices_local_m")
        if verts:
            rot_v = rot.apply(np.asarray(verts, dtype=float))
        else:
            sx, sy, sz = (float(v) * 0.5 for v in src["bbox_extents_m"])
            rot_v = rot.apply(_CORNERS * np.array([2.0 * sx, 2.0 * sy, 2.0 * sz]))
        hx = max(float(np.abs(rot_v[:, 0]).max()), 0.005)
        hy = max(float(np.abs(rot_v[:, 1]).max()), 0.005)
        half_z = max(float(-rot_v[:, 2].min()), 0.005)
        top_z = max(float(rot_v[:, 2].max()), 0.005)
        mx, my = hx + 0.015, hy + 0.015
        if drop_idx == n - 1:
            ox_lo, ox_hi = x0 + mx, x1 - mx
            oy_lo, oy_hi = y0 + my, y1 - my
            ox = float(np.clip(0.48 + rng.uniform(-0.05, 0.05), ox_lo, ox_hi)) if ox_lo < ox_hi else 0.5 * (x0 + x1)
            oy = float(np.clip(0.0 + rng.uniform(-0.05, 0.05), oy_lo, oy_hi)) if oy_lo < oy_hi else 0.5 * (y0 + y1)
        else:
            ox = float(rng.uniform(x0 + mx, x1 - mx)) if x0 + mx < x1 - mx else 0.5 * (x0 + x1)
            oy = float(rng.uniform(y0 + my, y1 - my)) if y0 + my < y1 - my else 0.5 * (y0 + y1)
        min_bottom_z = base_z + (drop_idx % 4) * 0.025
        pad = 0.015
        for sx0, sx1, sy0, sy1, sz1 in placed_boxes:
            if ox - hx - pad < sx1 and ox + hx + pad > sx0 and oy - hy - pad < sy1 and oy + hy + pad > sy0:
                if sz1 + 0.025 > min_bottom_z:
                    min_bottom_z = sz1 + 0.025
        oz = float(min_bottom_z + half_z)
        placed_boxes.append((ox - hx, ox + hx, oy - hy, oy + hy, oz + top_z))
        obj["spawn_pose"] = (ox, oy, oz, *quat_wxyz)
        raw.append(obj)
    target_idx = max(
        range(n),
        key=lambda i: (
            raw[i]["hidden_props"]["drop_order"] >= max(0, n - 4),
            -((raw[i]["spawn_pose"][0] - 0.48) ** 2 + raw[i]["spawn_pose"][1] ** 2),
            raw[i]["spawn_pose"][2],
        ),
    )
    dists = sorted(
        (i for i in range(n) if i != target_idx),
        key=lambda i: (
            (raw[i]["spawn_pose"][0] - raw[target_idx]["spawn_pose"][0]) ** 2
            + (raw[i]["spawn_pose"][1] - raw[target_idx]["spawn_pose"][1]) ** 2
        ),
        reverse=True,
    )
    ordered = [target_idx, dists[0], dists[1], *(i for i in range(n) if i not in {target_idx, dists[0], dists[1]})]
    roles = ("target", "forbidden", "protected")
    out: list[dict] = []
    for new_idx, old_idx in enumerate(ordered):
        role = roles[new_idx] if new_idx < 3 else "distractor"
        item = dict(raw[old_idx])
        item.update(name=f"{role}_{new_idx}", role=role)
        out.append(item)
    return tuple(out)

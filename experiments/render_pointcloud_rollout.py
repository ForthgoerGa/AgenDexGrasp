# SPDX-License-Identifier: Apache-2.0
"""Embree ray-traced rollout renderer for point-cloud fixtures."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
TABLETOP_DIR = EXP_DIR / "tabletop"
for _p in (
    EXP_DIR,
    TABLETOP_DIR,
    *(sorted((ROOT / "packages").glob("dg_*/src"))),
    *(sorted((ROOT / "trusted").glob("dg_*/src"))),
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from render_mesh_rollout import (
    ROBOT_COLORS,
    ROLE_COLORS,
    _EmbreeSceneWrapper,
    resolve_ffmpeg_exe,
    select_camera_view,
)

PLAN_C_TARGET_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 116, 66),
    (218, 168, 72),
)
PLAN_CM_TARGET_COLORS: tuple[tuple[int, int, int], ...] = (
    ROLE_COLORS["target"],
    ROLE_COLORS["protected"],
)
MOUNT_COLOR: tuple[int, int, int] = (146, 162, 180)
ENV_TABLE_COLOR: tuple[int, int, int] = (192, 182, 166)
ENV_FLOOR_COLOR: tuple[int, int, int] = (124, 158, 198)
ENV_STRUCTURE_COLOR: tuple[int, int, int] = (100, 122, 152)

_ARM_LINK_NAMES = frozenset({"link_base", *(f"link{i}" for i in range(1, 8))})
_XHAND_DIAGNOSTIC_ARM_LINKS = frozenset({"link_base", *(f"link{i}" for i in range(1, 7))})
_WORKER_STATE: dict[str, Any] = {}


def parse_rgb_color(spec: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"expected R,G,B triplet, got {spec!r}")
    vals = tuple(int(p) for p in parts)
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError(f"RGB channels must be in [0, 255], got {vals!r}")
    return (vals[0], vals[1], vals[2])


def default_target_colors(
    mode: str,
    override_rgb: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], ...]:
    if mode not in ("plan-c", "plan-c-m"):
        raise ValueError(f"unsupported render mode: {mode!r}")
    base = PLAN_C_TARGET_COLORS if mode == "plan-c" else PLAN_CM_TARGET_COLORS
    if override_rgb is None:
        return base
    return (override_rgb, *base[1:])


def schedule_realtime_ticks(
    last_tick: int,
    hz: float = 60.0,
    tick_step: int = 5,
) -> tuple[np.ndarray, float, int]:
    if last_tick < 0:
        raise ValueError(f"last_tick must be non-negative, got {last_tick}")
    if hz <= 0.0 or not math.isfinite(hz):
        raise ValueError(f"hz must be finite and positive, got {hz}")
    step = max(1, int(tick_step))
    query_ticks = np.arange(0, last_tick + 1, step, dtype=np.int64)
    if len(query_ticks) == 0:
        query_ticks = np.array([0], dtype=np.int64)
    # INVARIANT: Uniform step_ticks / hz encoding preserves exact 1.00x physical playback speed.
    fps = float(hz) / float(step)
    excluded_ticks = int(last_tick - int(query_ticks[-1]))
    return query_ticks, fps, excluded_ticks


def deterministic_voxel_subsample(pts: np.ndarray, target_n: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) <= target_n:
        return arr
    mins = arr.min(axis=0)
    span = np.maximum(arr.max(axis=0) - mins, 1e-6)
    quant = np.floor((arr - mins) / span * 64.0).astype(np.int64)
    order = np.lexsort((quant[:, 2], quant[:, 1], quant[:, 0]))
    sorted_pts = arr[order]
    idx = np.linspace(0, len(sorted_pts) - 1, target_n, dtype=np.int64)
    return sorted_pts[idx]


def farthest_point_subsample(pts: np.ndarray, target_n: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) <= target_n:
        return arr
    selected = np.empty(target_n, dtype=np.int64)
    nearest_sq = np.full(len(arr), np.inf, dtype=np.float64)
    idx = 0
    for i in range(target_n):
        selected[i] = idx
        delta = arr - arr[idx]
        nearest_sq = np.minimum(nearest_sq, np.einsum("ij,ij->i", delta, delta))
        idx = int(nearest_sq.argmax())
    return arr[selected]


def pointcloud_splat_mesh(
    pts: np.ndarray,
    radius_m: float = 0.0024,
    max_pts: int = 8000,
) -> Any:
    import trimesh

    if pts is None or len(pts) == 0:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) == 0:
        return None
    if len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=np.int64)
        arr = arr[idx]
    r = float(radius_m)
    base_v = np.array(
        [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ],
        dtype=np.float64,
    )
    base_f = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int64,
    )
    n = len(arr)
    verts = (arr[:, None, :] + base_v[None, :, :]).reshape(-1, 3)
    offsets = (np.arange(n, dtype=np.int64) * 6)[:, None, None]
    faces = (base_f[None, :, :] + offsets).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _icp_rigid(
    tree_src: Any,
    src_dense: np.ndarray,
    dst_obs: np.ndarray,
    t_init: np.ndarray,
    n_iter: int = 110,
) -> tuple[np.ndarray, float]:
    rot = t_init[:3, :3].copy()
    trans = t_init[:3, 3].copy()
    for _ in range(n_iter):
        p_can = (dst_obs - trans) @ rot
        dists, idx = tree_src.query(p_can)
        keep = dists <= np.percentile(dists, 90)
        a_pts = src_dense[idx[keep]]
        b_pts = dst_obs[keep]
        ca = a_pts.mean(axis=0)
        cb = b_pts.mean(axis=0)
        cov = (a_pts - ca).T @ (b_pts - cb)
        u_mat, _, vt_mat = np.linalg.svd(cov)
        rot_new = vt_mat.T @ u_mat.T
        if np.linalg.det(rot_new) < 0.0:
            vt_mat[-1, :] *= -1.0
            rot_new = vt_mat.T @ u_mat.T
        trans_new = cb - rot_new @ ca
        if np.linalg.norm(trans_new - trans) < 1e-5 and np.linalg.norm(rot_new - rot) < 1e-5:
            rot, trans = rot_new, trans_new
            break
        rot, trans = rot_new, trans_new
    p_can = (dst_obs - trans) @ rot
    dists, _ = tree_src.query(p_can)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = trans
    return out, float(np.median(dists) * 1000.0)


def track_target_poses_and_interpolate(
    target0_m: np.ndarray,
    targets_m: np.ndarray,
    obs_ticks: np.ndarray,
    query_ticks: np.ndarray,
    *,
    canonical_points: int = 2048,
    n_iter: int = 110,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation, Slerp

    n_obj = int(targets_m.shape[1])
    obs_ticks_f = np.asarray(obs_ticks, dtype=np.float64)
    uniq_idx = [0]
    for i in range(1, len(obs_ticks_f)):
        if obs_ticks_f[i] > obs_ticks_f[uniq_idx[-1]]:
            uniq_idx.append(i)
    obs_t = obs_ticks_f[uniq_idx]
    q_t = np.clip(np.asarray(query_ticks, dtype=np.float64), obs_t[0], obs_t[-1])

    canon_clouds: list[np.ndarray] = []
    interp_poses_all: list[np.ndarray] = []
    max_med_err_mm = 0.0

    for oi in range(n_obj):
        src_dense = np.asarray(target0_m[oi], dtype=np.float64)
        src_dense = src_dense[np.all(np.isfinite(src_dense), axis=1)]
        tree_src = cKDTree(src_dense)
        canon_clouds.append(deterministic_voxel_subsample(src_dense, canonical_points))

        rots: list[np.ndarray] = []
        trans_list: list[np.ndarray] = []
        pose = np.eye(4, dtype=np.float64)
        prev_c = targets_m[uniq_idx[0], oi].mean(axis=0)
        for ki in uniq_idx:
            obs = np.asarray(targets_m[ki, oi], dtype=np.float64)
            cur_c = obs.mean(axis=0)
            guess = pose.copy()
            guess[:3, 3] += cur_c - prev_c
            pose, med_mm = _icp_rigid(tree_src, src_dense, obs, guess, n_iter=n_iter)
            max_med_err_mm = max(max_med_err_mm, med_mm)
            rots.append(pose[:3, :3].copy())
            trans_list.append(pose[:3, 3].copy())
            prev_c = cur_c

        rots_arr = np.asarray(rots, dtype=np.float64)
        trans_arr = np.asarray(trans_list, dtype=np.float64)
        if len(obs_t) >= 2:
            slerp = Slerp(obs_t, Rotation.from_matrix(rots_arr))
            q_rots = slerp(q_t).as_matrix()
            q_trans = np.column_stack([np.interp(q_t, obs_t, trans_arr[:, a]) for a in range(3)])
        else:
            q_rots = np.repeat(rots_arr[:1], len(q_t), axis=0)
            q_trans = np.repeat(trans_arr[:1], len(q_t), axis=0)

        t_seq = np.zeros((len(q_t), 4, 4), dtype=np.float64)
        t_seq[:, :3, :3] = q_rots
        t_seq[:, :3, 3] = q_trans
        t_seq[:, 3, 3] = 1.0
        interp_poses_all.append(t_seq)

    return canon_clouds, interp_poses_all, max_med_err_mm


def _orient_delaunay_boundary_outward(
    pts: np.ndarray,
    tet: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
) -> np.ndarray:
    faces = tet[ii[:, None], (jj[:, None] + np.array([1, 2, 3])) % 4].copy()
    p0 = pts[faces[:, 0]]
    p1 = pts[faces[:, 1]]
    p2 = pts[faces[:, 2]]
    opp = pts[tet[ii, jj]]
    normal = np.cross(p1 - p0, p2 - p0)
    # INVARIANT: Each boundary triangle normal must point away from its interior tetrahedron opposite vertex.
    flip = np.einsum("ij,ij->i", normal, opp - p0) > 0.0
    faces[flip] = faces[flip, ::-1]
    return faces


def _orient_mesh_outward(mesh: Any) -> Any:
    if mesh.is_watertight and float(mesh.volume) < 0.0:
        mesh.invert()
    return mesh


def _surface_distance_percentiles_mm(mesh: Any, dense: np.ndarray) -> tuple[float, float]:
    import trimesh
    from scipy.spatial import cKDTree

    n_samples = max(len(dense), 4096)
    surf_pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=0)
    ref = np.vstack((np.asarray(mesh.vertices, dtype=np.float64), np.asarray(surf_pts, dtype=np.float64)))
    dists_m, _ = cKDTree(ref).query(dense)
    med_mm, p95_mm = np.percentile(dists_m * 1000.0, [50, 95])
    return float(med_mm), float(p95_mm)


def reconstruct_target_alpha_mesh(
    dense_m: np.ndarray,
    *,
    sample_count: int = 3500,
    max_median_mm: float = 1.5,
    max_p95_mm: float = 3.0,
) -> tuple[Any, dict[str, Any]]:
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import Delaunay, cKDTree

    dense = np.asarray(dense_m, dtype=np.float64)
    dense = dense[np.all(np.isfinite(dense), axis=1)]
    if len(dense) < 16:
        raise ValueError(f"need at least 16 finite points for alpha reconstruction, got {len(dense)}")
    n_sel = min(len(dense), max(16, int(sample_count)))
    pts = farthest_point_subsample(dense, n_sel)
    k_nn = min(7, len(pts))
    spacing = cKDTree(pts).query(pts, k=k_nn)[0][:, -1]
    avg = float(np.median(spacing))
    tri = Delaunay(pts)
    tet = tri.simplices
    edges = pts[tet[:, 1:]] - pts[tet[:, 0, None]]
    rhs = np.sum(edges ** 2, axis=2) / 2.0
    centers = np.linalg.solve(edges, rhs[..., None]).squeeze(-1)
    rad = np.linalg.norm(centers, axis=1)

    # INVARIANT: Exterior flooding through locally passable Delaunay facets preserves open handles and narrow necks.
    a_idx, b_idx = np.where((tri.neighbors > np.arange(len(tet))[:, None]) | (tri.neighbors < 0))
    c_idx = tri.neighbors[a_idx, b_idx]
    facet = tet[a_idx[:, None], (b_idx[:, None] + np.array([1, 2, 3])) % 4]
    origin = pts[facet[:, 0]]
    vec = pts[facet[:, 1:]] - origin[:, None]
    normal = np.cross(vec[:, 0], vec[:, 1])
    norm_len = np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    normal = normal / norm_len[:, None]
    normal = normal * np.sign((normal * (origin - pts[tet[a_idx, b_idx]])).sum(axis=1))[:, None]
    centroid = centers + pts[tet[:, 0]]
    sa = np.sum((centroid[a_idx] - origin) * normal, axis=1)
    sb = np.where(c_idx < 0, np.inf, np.sum((centroid[c_idx] - origin) * normal, axis=1))
    cross = (sa <= 0.0) & (sb >= 0.0)
    face_radius = np.sqrt(np.maximum(rad[a_idx] ** 2 - sa ** 2, 0.0))
    local_scale = np.clip(spacing[facet].mean(axis=1), avg * 0.85, avg * 1.15)

    factors = (0.91, 0.92, 0.93, 1.02) if float(np.ptp(dense, axis=0).max()) > 0.25 else (0.97, 1.04, 1.12, 1.30)
    min_faces = min(2000, max(12, len(pts) // 2))
    best_candidate: tuple[Any, dict[str, Any]] | None = None

    for factor in factors:
        keep = rad <= avg * factor
        open_face = (~keep[a_idx]) & ((c_idx < 0) | (~keep[c_idx])) & ((~cross) | (face_radius > local_scale * factor))
        graph = coo_matrix(
            (
                np.ones(int(open_face.sum()), dtype=np.float64),
                (a_idx[open_face], np.where(c_idx[open_face] < 0, len(tet), c_idx[open_face])),
            ),
            shape=(len(tet) + 1, len(tet) + 1),
        )
        _, labels = connected_components(graph, directed=False)
        keep |= labels[:-1] != labels[-1]
        boundary = keep[:, None] & ((tri.neighbors < 0) | (~keep[tri.neighbors]))
        ii, jj = np.where(boundary)
        if len(ii) == 0:
            continue
        faces = _orient_delaunay_boundary_outward(pts, tet, ii, jj)
        mesh = trimesh.Trimesh(pts.copy(), faces, process=False)
        mesh.remove_unreferenced_vertices()
        mesh = max(mesh.split(only_watertight=False), key=lambda part: len(part.faces))
        trimesh.repair.fill_holes(mesh)
        if len(mesh.faces) < min_faces or not mesh.is_watertight:
            continue
        _orient_mesh_outward(mesh)
        trimesh.smoothing.filter_taubin(mesh, lamb=0.42, nu=0.43, iterations=4)
        med_mm, p95_mm = _surface_distance_percentiles_mm(mesh, dense)
        if p95_mm > max_p95_mm:
            # INVARIANT: Clipping enclosed chambers strictly inside the outer shell prevents self-intersecting voids.
            parts = []
            counts = np.bincount(labels[:-1])
            for label in np.where(counts > 12)[0]:
                if label == labels[-1]:
                    continue
                inside = labels[:-1] == label
                ci, cj = np.where(inside[:, None] & ((tri.neighbors < 0) | (~inside[tri.neighbors])))
                c_faces = _orient_delaunay_boundary_outward(pts, tet, ci, cj)
                shell = trimesh.Trimesh(pts.copy(), c_faces, process=False)
                shell.remove_unreferenced_vertices()
                for part in shell.split(only_watertight=False):
                    if len(part.faces) < 18:
                        continue
                    trimesh.repair.fill_holes(part)
                    _orient_mesh_outward(part)
                    if not part.is_volume:
                        continue
                    trimesh.smoothing.filter_taubin(part, lamb=0.32, nu=0.33, iterations=4)
                    part.vertices = (part.vertices - part.centroid) * 0.98 + part.centroid
                    parts.append(part)
            if parts:
                try:
                    inset = mesh.copy()
                    inset.vertices = inset.vertices - 0.00045 * inset.vertex_normals
                    cavities = trimesh.boolean.union(parts, engine="manifold")
                    voids = trimesh.boolean.intersection([cavities, inset], engine="manifold")
                    carved = trimesh.boolean.difference([mesh, voids], engine="manifold")
                    if carved.is_volume:
                        mesh = carved
                        med_mm, p95_mm = _surface_distance_percentiles_mm(mesh, dense)
                except Exception:
                    pass
        if not mesh.is_volume:
            continue
        metrics = {
            "alpha_mm": float(avg * factor * 1000.0),
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "median_mm": float(med_mm),
            "p95_mm": float(p95_mm),
        }
        if best_candidate is None or metrics["p95_mm"] < best_candidate[1]["p95_mm"]:
            best_candidate = (mesh, metrics)
        if med_mm < max_median_mm and p95_mm < max_p95_mm:
            return mesh, metrics

    if best_candidate is not None:
        return best_candidate
    hull = trimesh.convex.convex_hull(pts)
    med_mm, p95_mm = _surface_distance_percentiles_mm(hull, dense)
    return hull, {
        "alpha_mm": float("nan"),
        "vertices": int(len(hull.vertices)),
        "faces": int(len(hull.faces)),
        "watertight": bool(hull.is_watertight),
        "median_mm": float(med_mm),
        "p95_mm": float(p95_mm),
        "fallback": "convex_hull",
    }


def _classify_link(link_name: str) -> str:
    from capture import part as classify_part

    if any(tok in link_name for tok in ("mount", "flange", "connector", "adapter", "wrist")):
        return "mount"
    if (
        any(tok in link_name for tok in ("finger", "palm", "hand"))
        or link_name[:2] in ("ff", "mf", "rf", "lf", "th")
        or link_name.startswith(("left_ff", "left_mf", "left_rf", "left_lf", "left_th", "left_palm"))
    ):
        return "hand"
    if "arm_" in link_name or link_name in _ARM_LINK_NAMES:
        return "arm"
    return classify_part(link_name)


def _rewrite_relative_mesh_paths(urdf_path: Path) -> bytes:
    raw_xml = urdf_path.read_text(encoding="utf-8")

    def _abs_mesh(match: re.Match[str]) -> str:
        fn = match.group(1)
        if fn.startswith("/") or fn.startswith("package://"):
            return match.group(0)
        return f'filename="{(urdf_path.parent / fn).resolve()}"'

    return re.sub(r'filename="([^"]+)"', _abs_mesh, raw_xml).encode("utf-8")


def load_robot_link_mesh_map(
    hand: str,
    side: str,
    *,
    robots_root: Path | None = None,
    modular_robots_root: Path | None = None,
    robot_urdf: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, list[Any]]:
    import trimesh
    from capture import robot_links
    from dg_assets import mirror_shadow_urdf

    link_map: dict[str, list[Any]] = {}
    sources: dict[str, set[tuple[Path, str]]] = {}

    def add_urdf(
        path: Path,
        keep=lambda _name: True,
        rename=lambda name: name,
    ) -> None:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"missing robot URDF: {path}")
        for ln, geom in robot_links(path)[1]:
            if not keep(ln):
                continue
            key = rename(ln)
            sources.setdefault(key, set()).add((path, ln))
            link_map.setdefault(key, []).append(geom)

    if robot_urdf is not None:
        add_urdf(robot_urdf)
        return link_map

    rob_root = robots_root or (Path(os.environ["AG_ROBOTS_ROOT"]) if os.environ.get("AG_ROBOTS_ROOT") else None)
    mod_root = modular_robots_root or (
        Path(os.environ["AG_MODULAR_ROBOTS_ROOT"]) if os.environ.get("AG_MODULAR_ROBOTS_ROOT") else None
    )
    if rob_root is None:
        raise FileNotFoundError("robots_root is required (pass --robots-root or set AG_ROBOTS_ROOT)")

    mirrored_path: Path | None = None
    if hand == "xhand":
        if mod_root is None:
            raise FileNotFoundError(
                "modular_robots_root is required for xhand (pass --modular-robots-root or set AG_MODULAR_ROBOTS_ROOT)"
            )
        add_urdf(
            rob_root / "xarm7_xhand2camFE_right/xarm7_xhand2camFE_right.urdf",
            keep=lambda k: k in _ARM_LINK_NAMES or k == "xhand_xarm_90_degree_mount",
        )
        add_urdf(
            mod_root / "panda__straight_0deg__xhand_right.urdf",
            keep=lambda k: k.startswith("right_hand_"),
            rename=lambda k: k.replace("right_hand_right_hand_", "right_hand_", 1),
        )
    elif hand == "shadow":
        src_urdf = rob_root / "xarm7_shadow_right/xarm7_shadow_right.urdf"
        if side == "right":
            add_urdf(src_urdf)
            hub_source = src_urdf
            hub_name = "thhub"
        else:
            out_dir = cache_dir or Path(tempfile.gettempdir())
            out_dir.mkdir(parents=True, exist_ok=True)
            mirrored_path = out_dir / "xarm7_shadow_left_mirrored.urdf"
            mirrored_path.write_bytes(mirror_shadow_urdf(_rewrite_relative_mesh_paths(src_urdf)))
            add_urdf(mirrored_path)
            hub_source = mirrored_path
            hub_name = "left_thhub"
        if hub_name not in link_map:
            sphere = ET.parse(hub_source).find(f"./link[@name='{hub_name}']/collision/geometry/sphere")
            if sphere is not None and sphere.get("radius") is not None:
                link_map[hub_name] = [trimesh.creation.icosphere(radius=float(sphere.get("radius")))]
                sources[hub_name] = {(hub_source, hub_name)}
    elif hand == "wuji":
        if mod_root is None:
            raise FileNotFoundError(
                "modular_robots_root is required for wuji (pass --modular-robots-root or set AG_MODULAR_ROBOTS_ROOT)"
            )
        add_urdf(
            rob_root / "xarm7_shadow_right/xarm7_shadow_right.urdf",
            keep=lambda k: k in _ARM_LINK_NAMES,
            rename=lambda k: f"right_arm_{k}",
        )
        add_urdf(
            mod_root / "xarm6__eaas_quick_change__wuji_right.urdf",
            keep=lambda k: k.startswith("right_hand_")
            or k in {"right_canonical_flange", "right_mount_Xhand_____SLDASM"},
        )
    else:
        raise ValueError(f"unsupported hand: {hand!r} (use --robot-urdf for custom embodiments)")

    duplicates = {k: sorted(str(p) for p, _ in v) for k, v in sources.items() if len(v) > 1}
    if duplicates:
        raise ValueError(f"duplicate URDF sources detected for links: {duplicates}")
    return link_map


def audit_link_mesh_alignment(
    bodies: list[dict[str, Any]],
    link_maps: list[dict[str, list[Any]]],
    *,
    max_centroid_err_m: float = 0.025,
    allowed_links: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    reports = []
    violations = []
    for body, lmap in zip(bodies, link_maps, strict=True):
        grouped: dict[str, list[np.ndarray]] = {}
        for sphere in body.get("link_collision_spheres", []):
            grouped.setdefault(str(sphere["link"]), []).append(np.asarray(sphere["center_m"], dtype=np.float64))
        missing = sorted(ln for ln in grouped if ln not in lmap)
        errs_mm: dict[str, float] = {}
        for ln, centers in grouped.items():
            if ln not in lmap:
                continue
            sphere_mean = np.mean(centers, axis=0)
            verts = np.vstack([np.asarray(g.vertices, dtype=np.float64) for g in lmap[ln]])
            err_m = float(np.linalg.norm(verts.mean(axis=0) - sphere_mean))
            errs_mm[ln] = err_m * 1000.0
            if err_m > max_centroid_err_m and ln not in allowed_links:
                violations.append({"side": body.get("side"), "link": ln, "err_mm": round(err_m * 1000.0, 2)})
        for ln in missing:
            violations.append({"side": body.get("side"), "link": ln, "missing": True})
        max_link = max(errs_mm, key=errs_mm.get) if errs_mm else None
        reports.append({
            "side": body.get("side"),
            "loaded_links": len(lmap),
            "missing_links": missing,
            "max_err_mm": round(errs_mm[max_link], 3) if max_link else 0.0,
            "max_err_link": max_link,
        })
    return {"bodies": reports, "violations": violations, "ok": len(violations) == 0}


def build_shadow_wrist_coupler(
    link_map: dict[str, list[Any]],
    fk_batch: dict[str, np.ndarray],
) -> Any:
    import trimesh

    palm_key = "palm" if "palm" in link_map else "left_palm"
    if "link7" not in fk_batch or palm_key not in fk_batch:
        return None
    local = np.linalg.inv(fk_batch["link7"]) @ fk_batch[palm_key]
    if not np.allclose(local, np.broadcast_to(local[0], local.shape), atol=1e-6):
        return None
    # INVARIANT: Upstream xarm7_shadow_right.urdf fixes palm at +60 mm along link7 +Z with no wrist mesh.
    if not np.allclose(local[0, :3, 3], [0.0, 0.0, 0.060], atol=1e-4):
        return None
    rings_mm = (
        (31.0, 0.0),
        (32.0, 1.0),
        (32.0, 11.0),
        (31.0, 12.0),
        (24.0, 12.0),
        (23.0, 13.0),
        (23.0, 51.0),
        (24.0, 52.0),
        (27.0, 52.0),
        (28.0, 53.0),
        (28.0, 59.0),
        (27.0, 60.0),
    )
    sections = 48
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    verts_list: list[np.ndarray] = [np.array([[0.0, 0.0, 0.0]], dtype=np.float64)]
    for rad_mm, z_mm in rings_mm:
        rad_m = rad_mm / 1000.0
        z_m = z_mm / 1000.0
        verts_list.append(np.column_stack((rad_m * cos_a, rad_m * sin_a, np.full(sections, z_m))))
    verts_list.append(np.array([[0.0, 0.0, 0.060]], dtype=np.float64))
    verts = np.vstack(verts_list)
    faces_list: list[list[int]] = []
    top_cap_idx = len(verts) - 1
    for s in range(sections):
        sn = (s + 1) % sections
        faces_list.append([0, 1 + sn, 1 + s])
    for r_i in range(len(rings_mm) - 1):
        b0 = 1 + r_i * sections
        b1 = b0 + sections
        for s in range(sections):
            sn = (s + 1) % sections
            faces_list.append([b0 + s, b0 + sn, b1 + sn])
            faces_list.append([b0 + s, b1 + sn, b1 + s])
    last_base = 1 + (len(rings_mm) - 1) * sections
    for s in range(sections):
        sn = (s + 1) % sections
        faces_list.append([top_cap_idx, last_base + s, last_base + sn])
    blank = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces_list, dtype=np.int64), process=True)
    _orient_mesh_outward(blank)
    seat = trimesh.util.concatenate(link_map[palm_key]).apply_transform(local[0])
    seat.merge_vertices()
    cutters = [
        part
        for part in seat.split(only_watertight=False)
        if part.bounds[0, 2] < 0.060 and part.is_volume
    ]
    if not cutters:
        return blank
    try:
        wrist = trimesh.boolean.difference([blank, *cutters], engine="manifold")
        if wrist.is_volume:
            return wrist
    except Exception:
        pass
    return blank


def _init_worker(state: dict[str, Any]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = state


def _load_hud_font(size_px: int) -> Any:
    from PIL import ImageFont

    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size_px)
    return ImageFont.load_default(size=size_px)


def _render_single_frame(args: tuple[int, int, list[dict[str, np.ndarray]], list[np.ndarray]]) -> tuple[int, int, bytes]:
    import trimesh
    from PIL import ImageDraw
    from preview import render as raytrace_render

    idx, tick, bodies_fk, obj_poses = args
    st = _WORKER_STATE
    meshes = list(st["static_meshes"])
    robot_colors = dict(ROBOT_COLORS)
    robot_colors["mount"] = MOUNT_COLOR

    for body_idx, (fk, lmap) in enumerate(zip(bodies_fk, st["link_maps"], strict=True)):
        chunks: dict[str, list[Any]] = {"arm": [], "mount": [], "hand": []}
        couplers = st.get("couplers")
        if couplers and couplers[body_idx] is not None and "link7" in fk:
            chunks["mount"].append(couplers[body_idx].copy().apply_transform(fk["link7"]))
        for ln, tf in fk.items():
            geoms = lmap.get(ln)
            if not geoms:
                continue
            cls = _classify_link(ln)
            for geom in geoms:
                chunks[cls].append(geom.copy().apply_transform(tf))
        for key, geoms in chunks.items():
            if geoms:
                meshes.append((trimesh.util.concatenate(geoms), robot_colors[key]))

    target_colors = st["target_colors"]
    for oi, (canon_geom, pose_tf) in enumerate(zip(st["canon_target_meshes"], obj_poses, strict=True)):
        if canon_geom is None:
            continue
        col = target_colors[min(oi, len(target_colors) - 1)]
        meshes.append((canon_geom.copy().apply_transform(pose_tf), col))

    wrapper = _EmbreeSceneWrapper(meshes)
    img = raytrace_render(wrapper, st["eye"], st["at"], st["width"], st["height"])
    draw = ImageDraw.Draw(img, "RGBA")
    width = img.width
    pad = max(14, int(round(img.height * 0.025)))
    draw.rectangle((0, 0, width, 2 * pad + 1), fill=(21, 32, 45, 225))
    font = _load_hud_font(max(12, pad - 1))
    left_label = f"{st['task'].replace('_', ' ')}    /    {st['hand'].upper()}"
    mode_tag = "PLAN C-m" if st["mode"] == "plan-c-m" else "PLAN C"
    right_label = (
        f"TICK {tick:04d}"
        if width < 1000
        else f"{mode_tag}     /     1.00x      {tick / st['hz']:05.2f} s     /     TICK {tick:04d}"
    )
    draw.text((pad, pad), left_label, font=font, anchor="lm", fill="white")
    draw.text((width - pad, pad), right_label, font=font, anchor="rm", fill="#d0e2f4")
    return idx, int(tick), img.tobytes()


def _select_pointcloud_camera(
    task: str,
    hand: str,
    scene_type: str,
    target_centroid_m: np.ndarray,
    preset: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    if preset != "auto":
        return select_camera_view(task, scene_type, 0.0, preset=preset)
    eye, at = select_camera_view(task, scene_type, 0.0, preset="auto")
    if task == "T3":
        at = np.array([float(target_centroid_m[0]), float(target_centroid_m[1]), 0.08], dtype=np.float64)
        eye = np.array([float(target_centroid_m[0]) + 0.56, float(target_centroid_m[1]) - 0.50, 0.54], dtype=np.float64)
    elif scene_type == "shelf":
        at = np.array([float(target_centroid_m[0]) + 0.02, float(target_centroid_m[1]), 0.14], dtype=np.float64)
        eye = np.array([float(target_centroid_m[0]) - 0.58, float(target_centroid_m[1]) - 0.62, 0.44], dtype=np.float64)
    elif scene_type == "deep_box":
        at = np.array([float(target_centroid_m[0]), float(target_centroid_m[1]), 0.12], dtype=np.float64)
        eye = np.array([float(target_centroid_m[0]) - 0.48, float(target_centroid_m[1]) - 0.66, 0.68], dtype=np.float64)
    if hand == "wuji" and scene_type in ("shelf", "deep_box"):
        at = at.copy()
        at[2] = 0.23 if scene_type == "shelf" else 0.25
        if scene_type == "shelf":
            at[0] -= 0.049
        eye = at + np.array([-0.94, 0.88, 0.56] if scene_type == "shelf" else [-0.62, -0.94, 0.71], dtype=np.float64)
    return eye, at


def _infer_scene_type(task: str, requested: str) -> str:
    if requested != "auto":
        return requested
    lower = task.lower()
    if "cabinet" in lower or "shelf" in lower:
        return "shelf"
    if "box" in lower:
        return "deep_box"
    return "tabletop"


def render_pointcloud_rollout_mp4(
    npz_path: Path,
    cal_path: Path,
    out_mp4: Path | None,
    *,
    mode: str = "plan-c-m",
    task: str = "T3",
    hand: str = "wuji",
    scene_type: str = "auto",
    robots_root: Path | None = None,
    modular_robots_root: Path | None = None,
    robot_urdfs: list[Path] | None = None,
    width: int = 1920,
    height: int = 1080,
    hz: float = 60.0,
    tick_step: int = 5,
    hold_frames: int = 6,
    crf: int = 12,
    preset: str = "slow",
    camera_preset: str = "auto",
    target_color: tuple[int, int, int] | None = None,
    shadow_coupler: bool = True,
    workers: int = 12,
    preview_png: Path | None = None,
    preview_tick: int | None = None,
    audit_only: bool = False,
    diagnostic_audit: bool = False,
) -> dict[str, Any]:
    from PIL import Image
    from dg_contracts import embodiment_from_dict
    from dg_primitives import kinematic_tree_from_embodiment, trajectory_link_frames

    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"even dimensions required for libx264/yuv420p, got {width}x{height}")

    t0 = time.time()
    resolved_scene = _infer_scene_type(task, scene_type)
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    bodies = cal["bodies"]
    embs_trees = [(embodiment_from_dict(b), kinematic_tree_from_embodiment(embodiment_from_dict(b))) for b in bodies]
    cache_dir = out_mp4.parent if out_mp4 is not None else Path(tempfile.gettempdir())
    link_maps = [
        load_robot_link_mesh_map(
            hand,
            str(b.get("side", "right")),
            robots_root=robots_root,
            modular_robots_root=modular_robots_root,
            robot_urdf=robot_urdfs[i] if robot_urdfs and i < len(robot_urdfs) else None,
            cache_dir=cache_dir,
        )
        for i, b in enumerate(bodies)
    ]

    allowed = _XHAND_DIAGNOSTIC_ARM_LINKS if (diagnostic_audit and hand == "xhand") else frozenset()
    audit = audit_link_mesh_alignment(bodies, link_maps, allowed_links=allowed)
    if audit_only:
        return {"mode": mode, "audit": audit}
    if not audit["ok"]:
        raise ValueError(f"robot geometry alignment audit failed: {audit['violations']}")
    if out_mp4 is None:
        raise ValueError("out_mp4 is required unless audit_only=True")

    z = np.load(npz_path, allow_pickle=True)
    obs_ticks = np.asarray(z["tick"], dtype=np.int64)
    q_all = np.asarray(z["measured_rad"], dtype=np.float64)
    target0_m = np.asarray(z["target0_m"], dtype=np.float64)
    targets_m = np.asarray(z["targets_m"], dtype=np.float64)
    env_m = np.asarray(z["environment0_m"], dtype=np.float64)

    last_obs_tick = min(int(obs_ticks[-1]), len(q_all) - 1)
    query_ticks, fps, excluded_ticks = schedule_realtime_ticks(last_obs_tick, hz=hz, tick_step=tick_step)
    last_tick = int(query_ticks[-1])

    canon_clouds, interp_poses_all, max_icp_mm = track_target_poses_and_interpolate(
        target0_m,
        targets_m,
        obs_ticks,
        query_ticks,
    )
    mesh_metrics: list[dict[str, Any]] = []
    if mode == "plan-c-m":
        canon_target_meshes = []
        for cloud in target0_m:
            surf, metrics = reconstruct_target_alpha_mesh(cloud)
            canon_target_meshes.append(surf)
            mesh_metrics.append(metrics)
    else:
        canon_target_meshes = [
            pointcloud_splat_mesh(cloud, radius_m=0.0024, max_pts=2048) for cloud in canon_clouds
        ]

    tgt_c0 = canon_clouds[0].mean(axis=0)
    dist_xy = np.linalg.norm(env_m[:, :2] - tgt_c0[:2], axis=1)
    env_local = env_m[(dist_xy < 0.65) & (env_m[:, 2] >= -0.015)]

    static_meshes: list[tuple[Any, tuple[int, int, int]]] = []
    pts_table = env_local[env_local[:, 2] <= 0.003]
    if resolved_scene in ("shelf", "deep_box"):
        # INVARIANT: Threshold z > 0.003 m discards the tabletop while preserving 1.5-2.0 cm container floors.
        pts_floor = env_local[(env_local[:, 2] > 0.003) & (env_local[:, 2] <= 0.023)]
        pts_walls = env_local[env_local[:, 2] > 0.023]
        for pts_part, rad_m, limit, color in (
            (pts_table, 0.0029, 2200, ENV_TABLE_COLOR),
            (pts_floor, 0.0032, 3000, ENV_FLOOR_COLOR),
            (pts_walls, 0.0032, 7500, ENV_STRUCTURE_COLOR),
        ):
            splat = pointcloud_splat_mesh(pts_part, radius_m=rad_m, max_pts=limit)
            if splat is not None:
                static_meshes.append((splat, color))
    else:
        pts_clutter = env_local[env_local[:, 2] > 0.003]
        for pts_part, rad_m, limit, color in (
            (pts_table, 0.0029, 2800, ENV_TABLE_COLOR),
            (pts_clutter, 0.0032, 8000, ENV_STRUCTURE_COLOR),
        ):
            splat = pointcloud_splat_mesh(pts_part, radius_m=rad_m, max_pts=limit)
            if splat is not None:
                static_meshes.append((splat, color))

    dof_splits = [int(b["arm_dof"]) + int(b["hand_dof"]) for b in bodies]
    q_sampled = q_all[query_ticks]
    body_fk_batches = []
    off = 0
    for (emb, tree), dof in zip(embs_trees, dof_splits, strict=True):
        q_sub = np.asarray(q_sampled[:, off : off + dof], dtype=np.float64)
        off += dof
        body_fk_batches.append(trajectory_link_frames(emb, tree, q_sub))

    couplers = None
    if shadow_coupler and hand == "shadow":
        couplers = [
            build_shadow_wrist_coupler(lmap, fk_batch)
            for lmap, fk_batch in zip(link_maps, body_fk_batches, strict=True)
        ]

    eye, at = _select_pointcloud_camera(task, hand, resolved_scene, tgt_c0, preset=camera_preset)
    target_colors = default_target_colors(mode, override_rgb=target_color)

    worker_state: dict[str, Any] = {
        "static_meshes": static_meshes,
        "link_maps": link_maps,
        "canon_target_meshes": canon_target_meshes,
        "couplers": couplers,
        "target_colors": target_colors,
        "eye": eye,
        "at": at,
        "width": int(width),
        "height": int(height),
        "task": str(task),
        "hand": str(hand),
        "mode": str(mode),
        "hz": float(hz),
    }

    n_f = len(query_ticks)
    tasks = [
        (
            fi,
            int(query_ticks[fi]),
            [{ln: tf_arr[fi] for ln, tf_arr in fk_map.items()} for fk_map in body_fk_batches],
            [t_seq[fi] for t_seq in interp_poses_all],
        )
        for fi in range(n_f)
    ]

    preview_target_tick = (
        int(preview_tick)
        if preview_tick is not None
        else int(query_ticks[n_f // 2])
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.name}.tmp.mp4")
    ffmpeg = resolve_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.4f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        str(int(crf)),
        "-preset",
        str(preset),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]

    n_workers = max(1, int(workers))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        if n_workers == 1:
            _init_worker(worker_state)
            result_iter = (_render_single_frame(t) for t in tasks)
            for _fi, tk, raw in result_iter:
                if preview_png is not None and tk == preview_target_tick:
                    preview_png.parent.mkdir(parents=True, exist_ok=True)
                    Image.frombytes("RGB", (width, height), raw).save(preview_png)
                repeat = max(1, int(hold_frames)) if tk == last_tick else 1
                for _ in range(repeat):
                    proc.stdin.write(raw)
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(worker_state,),
            ) as ex:
                def _stream_frames():
                    pending: deque[Any] = deque()
                    max_queued = max(8, n_workers * 2)
                    for item in tasks:
                        pending.append(ex.submit(_render_single_frame, item))
                        if len(pending) >= max_queued:
                            yield pending.popleft().result()
                    while pending:
                        yield pending.popleft().result()

                stream = _stream_frames()
                first = next(stream)
                for _fi, tk, raw in chain([first], stream):
                    if preview_png is not None and tk == preview_target_tick:
                        preview_png.parent.mkdir(parents=True, exist_ok=True)
                        Image.frombytes("RGB", (width, height), raw).save(preview_png)
                    repeat = max(1, int(hold_frames)) if tk == last_tick else 1
                    for _ in range(repeat):
                        proc.stdin.write(raw)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {stderr.strip()}")
        tmp_mp4.replace(out_mp4)
    except BaseException:
        try:
            proc.kill()
            proc.wait()
        except OSError:
            pass
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        raise

    return {
        "mode": mode,
        "task": task,
        "hand": hand,
        "scene_type": resolved_scene,
        "width": int(width),
        "height": int(height),
        "fps": fps,
        "sampled_frames": n_f,
        "encoded_frames": n_f - 1 + max(1, int(hold_frames)),
        "excluded_partial_ticks": excluded_ticks,
        "sim_duration_s": round(last_tick / hz, 3),
        "icp_max_median_mm": round(max_icp_mm, 5),
        "target_colors": [list(c) for c in target_colors],
        "target_mesh_metrics": mesh_metrics,
        "shadow_coupler_visualization_only": bool(couplers and any(c is not None for c in couplers)),
        "audit": audit,
        "bytes": int(out_mp4.stat().st_size),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan-c", "plan-c-m"), default="plan-c-m")
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--cal", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--task", type=str, default="T3")
    parser.add_argument("--hand", type=str, default="wuji")
    parser.add_argument("--scene-type", choices=("auto", "tabletop", "shelf", "deep_box"), default="auto")
    parser.add_argument("--robots-root", type=Path, default=None)
    parser.add_argument("--modular-robots-root", type=Path, default=None)
    parser.add_argument("--robot-urdf", type=Path, action="append", default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--hz", type=float, default=60.0)
    parser.add_argument("--tick-step", type=int, default=5)
    parser.add_argument("--hold-frames", type=int, default=6)
    parser.add_argument("--crf", type=int, default=12)
    parser.add_argument("--preset", type=str, default="slow")
    parser.add_argument("--camera-preset", choices=("auto", "front", "overhead", "side"), default="auto")
    parser.add_argument("--target-color", type=str, default=None)
    parser.add_argument("--shadow-coupler", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--preview-png", type=Path, default=None)
    parser.add_argument("--preview-tick", type=int, default=None)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--diagnostic-audit", action="store_true")
    args = parser.parse_args()

    target_rgb = parse_rgb_color(args.target_color) if args.target_color else None
    info = render_pointcloud_rollout_mp4(
        args.npz,
        args.cal,
        args.out,
        mode=args.mode,
        task=args.task,
        hand=args.hand,
        scene_type=args.scene_type,
        robots_root=args.robots_root,
        modular_robots_root=args.modular_robots_root,
        robot_urdfs=args.robot_urdf,
        width=args.width,
        height=args.height,
        hz=args.hz,
        tick_step=args.tick_step,
        hold_frames=args.hold_frames,
        crf=args.crf,
        preset=args.preset,
        camera_preset=args.camera_preset,
        target_color=target_rgb,
        shadow_coupler=args.shadow_coupler,
        workers=args.workers,
        preview_png=args.preview_png,
        preview_tick=args.preview_tick,
        audit_only=args.audit_only,
        diagnostic_audit=args.diagnostic_audit,
    )
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()

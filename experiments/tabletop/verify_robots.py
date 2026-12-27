"""Offline CPU checks for staged robots, using only synthetic task inputs."""

import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, combinations, product
from pathlib import Path

import numpy as np

from dg_assets import load_urdf_collision_geometry, probe_robot_embodiment_urdf
from dg_primitives import euler_xyz_to_matrix, forward_kinematics, kinematic_tree_from_embodiment
from embodiments import PREASSEMBLED, matrix
from environment import MIRRORS, installation
from skills import default_hand_closure
from tabletop_spec import SPEC

_RADIUS_TOL_M = 1e-9
_ROUND_LO_M = 1e-5
_ROUND_HI_M = 1e-4


def _equal_circumcenter(pts: np.ndarray, delta: np.ndarray,
                        q_mat: np.ndarray, r_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # INVARIANT: Solving in the origin-centered Q-subspace avoids p0 cancellation of sub-ULP shifts.
    p0 = pts[0]
    if len(pts) == 4:
        p_perp = np.zeros(3)
    else:
        normal = np.cross(q_mat[:, 0], q_mat[:, 1])
        p_perp = float(np.dot(pts.mean(axis=0), normal)) * normal
    z = np.linalg.solve(r_mat.T, .5 * np.einsum("ij,ij->i", delta, pts[1:] + p0))
    center = p_perp + q_mat @ z
    for _ in range(2):
        res = np.einsum("ij,ij->i", delta, pts[1:] + p0 - 2. * center)
        z = z + np.linalg.solve(r_mat.T, .5 * res)
        center = p_perp + q_mat @ z
    return center, z - q_mat.T @ p0


def _weighted_sphere(pts: np.ndarray, w: np.ndarray, ball_r: np.ndarray | None = None) -> np.ndarray | None:
    k = len(pts)
    has_r = ball_r is not None and bool(np.any(ball_r > 0.))
    if k == 1:
        return pts[0].copy()
    canon = sorted(range(k), key=lambda a: (float(pts[a, 0]), float(pts[a, 1]), float(pts[a, 2]),
                                            float(w[a]), 0. if not has_r else float(ball_r[a])))
    pts, w = pts[canon], w[canon]
    r_arr = None if not has_r else ball_r[canon]
    if k == 2:
        w0, w1 = float(w[0]), float(w[1])
        delta = pts[1] - pts[0]
        if not has_r:
            return pts[0] + (w1 / (w0 + w1)) * delta
        dist = float(np.linalg.norm(delta))
        if dist == 0.:
            return pts[0].copy()
        lam = (w1 * (dist + float(r_arr[1])) - w0 * float(r_arr[0])) / ((w0 + w1) * dist)
        if lam < -1e-9 or lam > 1. + 1e-9:
            return None
        return pts[0] + float(np.clip(lam, 0., 1.)) * delta
    _, i0, i1 = min((float(np.sum((pts[a] - pts[b]) ** 2)), a, b)
                    for a in range(k) for b in range(a + 1, k))
    order = [i0, i1] + [idx for idx in range(k) if idx not in (i0, i1)]
    pts, w = pts[order], w[order]
    p0 = pts[0]
    delta = pts[1:] - p0
    q_mat, r_mat = np.linalg.qr(delta.T)
    diag = np.abs(np.diag(r_mat))
    if not len(diag) or float(diag.min()) <= 1e-14 * float(diag.max()):
        return None
    r = None if not has_r else r_arr[order]
    same_wr = float(w.max() - w.min()) == 0. and (not has_r or float(r.max() - r.min()) == 0.)
    if same_wr:
        center, y = _equal_circumcenter(pts, delta, q_mat, r_mat)
        bary = np.linalg.solve(r_mat, y)
        if np.all(bary >= -1e-9) and float(bary.sum()) <= 1. + 1e-9:
            return center
        return None
    if not has_r:
        w_min = float(w.min())
        inv_scaled = (w_min / w) ** 2
        y0 = np.linalg.solve(r_mat.T, .5 * np.einsum("ij,ij->i", delta, delta))
        y1 = np.linalg.solve(r_mat.T, .5 * (inv_scaled[0] - inv_scaled[1:]))
        a_coef, b_coef, c_coef = float(y1 @ y1), float(2. * (y0 @ y1) - inv_scaled[0]), float(y0 @ y0)
        if abs(a_coef) <= 1e-30:
            roots = [-c_coef / b_coef] if abs(b_coef) > 1e-30 else []
        else:
            disc = b_coef * b_coef - 4. * a_coef * c_coef
            if disc < -1e-14 * max(1., b_coef * b_coef):
                return None
            s = float(np.sqrt(max(0., disc)))
            qv = -.5 * (b_coef + (s if b_coef >= 0. else -s))
            roots = [rt for rt in (qv / a_coef, c_coef / qv if abs(qv) > 1e-30 else -1.) if rt >= -1e-24]
        for t_scaled in sorted(roots):
            y = y0 + max(0., t_scaled) * y1
            bary = np.linalg.solve(r_mat, y)
            if np.all(bary >= -1e-9) and float(bary.sum()) <= 1. + 1e-9:
                return p0 + q_mat @ y
        return None
    w_min = float(w.min())
    inv_scaled = w_min / w
    # INVARIANT: Shifting t = t_min + u avoids r[0]^2 cancellation when spheres are nearly equal-radius.
    t_min = float((r / inv_scaled).max())
    a = np.maximum(0., t_min * inv_scaled - r)
    y0 = np.linalg.solve(r_mat.T, .5 * (np.einsum("ij,ij->i", delta, delta) + (a[0] - a[1:]) * (a[0] + a[1:])))
    y1 = np.linalg.solve(r_mat.T, a[0] * inv_scaled[0] - a[1:] * inv_scaled[1:])
    y2 = np.linalg.solve(r_mat.T, .5 * (inv_scaled[0] - inv_scaled[1:]) * (inv_scaled[0] + inv_scaled[1:]))
    poly = [
        float(y2 @ y2),
        float(2. * (y1 @ y2)),
        float(2. * (y0 @ y2) + (y1 @ y1) - inv_scaled[0] * inv_scaled[0]),
        float(2. * (y0 @ y1) - 2. * a[0] * inv_scaled[0]),
        float((y0 @ y0) - a[0] * a[0]),
    ]
    raw_roots = np.roots(poly) if any(abs(c) > 1e-30 for c in poly[:-1]) else ()
    delta_all = pts - p0
    seeds: list[tuple[np.ndarray, float]] = []
    for rt in sorted(raw_roots, key=lambda v: float(v.real)):
        if rt.imag < 0. or abs(rt.imag) > 1e-2 * max(1., abs(rt.real)) or rt.real < -1e-4 * max(1., t_min):
            continue
        re, im = float(rt.real), float(rt.imag)
        for u_s in ((re,) if im == 0. else (re - im, re, re + im)):
            u_s = max(0., u_s)
            seeds.append((y0 + u_s * y1 + (u_s * u_s) * y2, u_s))

    def _refine(y_init: np.ndarray, u_init: float) -> tuple[np.ndarray, float, np.ndarray]:
        y_cur, u_cur = y_init, u_init
        for _ in range(32):
            diffs = (q_mat @ y_cur) - delta_all
            dists = np.linalg.norm(diffs, axis=1)
            if float(dists.min()) <= 1e-30:
                break
            target = a + u_cur * inv_scaled
            fvec = dists - target
            if bool(np.all(np.abs(fvec) <= 1e-15 * np.maximum(1e-30, target))):
                break
            jac = np.column_stack(((diffs @ q_mat) / dists[:, None], -inv_scaled))
            try:
                step = np.linalg.solve(jac, -fvec)
            except np.linalg.LinAlgError:
                break
            if u_cur + float(step[-1]) < -1e-4 * max(1., t_min):
                break
            y_cur = y_cur + step[:-1]
            u_cur = max(0., u_cur + float(step[-1]))
        vals = w * (np.linalg.norm((q_mat @ y_cur) - delta_all, axis=1) + r)
        rel = float((vals.max() - vals.min()) / max(1e-30, float(vals.max())))
        return y_cur, rel, np.linalg.solve(r_mat, y_cur)

    for y_s, u_s in seeds:
        y, rel, bary = _refine(y_s, u_s)
        if not (rel <= 1e-8):
            continue
        if np.all(bary >= -1e-9) and float(bary.sum()) <= 1. + 1e-9:
            return p0 + q_mat @ y
        b_full = np.array([1. - float(bary.sum()), *bary])
        b_ref = np.maximum(np.abs(b_full), 1e-12)
        b_ref /= b_ref.sum()
        y_r = r_mat @ b_ref[1:]
        u_r = max(0., float(((np.linalg.norm((q_mat @ y_r) - delta_all, axis=1) - a) / inv_scaled).mean()))
        y2r, rel2, bary2 = _refine(y_r, u_r)
        if rel2 <= 1e-8 and np.all(bary2 >= -1e-9) and float(bary2.sum()) <= 1. + 1e-9:
            return p0 + q_mat @ y2r
    return None


def _point_excess(pts: np.ndarray, w: np.ndarray, w2: np.ndarray, center: np.ndarray,
                  p_ref: np.ndarray, w_ref: float) -> np.ndarray:
    r_ref_sq = float(np.dot(p_ref - center, p_ref - center))
    return w2 * np.einsum("ij,ij->i", pts - p_ref, pts + p_ref - 2. * center) + (w - w_ref) * (w + w_ref) * r_ref_sq


def _ball_excess(pts: np.ndarray, w: np.ndarray, br: np.ndarray, center: np.ndarray,
                 p_ref: np.ndarray, w_ref: float, r_ref: float) -> np.ndarray:
    d_all = np.linalg.norm(pts - center, axis=1)
    d_ref = float(np.linalg.norm(p_ref - center))
    denom = d_all + d_ref
    safe = np.where(denom > 0., denom, 1.)
    d_diff = np.where(denom > 0., np.einsum("ij,ij->i", pts - p_ref, pts + p_ref - 2. * center) / safe, 0.)
    return w * (d_diff + (br - r_ref)) + (w - w_ref) * (d_ref + r_ref)


def _pick_canonical(scores: np.ndarray, pts: np.ndarray, w: np.ndarray, br: np.ndarray) -> int:
    top = np.flatnonzero(scores == float(scores.max()))
    if len(top) == 1:
        return int(top[0])
    return int(min(top, key=lambda i: (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]),
                                       float(w[i]), float(br[i]))))


def _extrema_centroid(points: np.ndarray, radii: np.ndarray,
                      ball_radii: np.ndarray | None = None) -> np.ndarray:
    max_r = float(radii.max())
    near = radii >= max_r - 1.2 * _RADIUS_TOL_M
    # INVARIANT: The unique minimax weighted enclosing ball center is continuous and multiplicity-invariant.
    radial_w = np.clip((1.2 * _RADIUS_TOL_M - (max_r - radii[near])) / (.4 * _RADIUS_TOL_M), 0., 1.)
    active = radial_w > 0.
    raw_pts, w = points[near][active], radial_w[active]
    br = np.zeros(len(raw_pts)) if ball_radii is None else ball_radii[near][active]
    if len(raw_pts) == 1:
        return raw_pts[0]
    has_r = bool(np.any(br > 0.))
    top_w = w == float(w.max())
    origin = .5 * (raw_pts[top_w].min(axis=0) + raw_pts[top_w].max(axis=0))
    pts = raw_pts - origin
    w2 = w * w
    supp = [_pick_canonical(np.where(top_w, br, -np.inf), pts, w, br)]
    center = pts[supp[0]].copy()

    def _supp_sig(indices: list[int]) -> tuple:
        return tuple(sorted((float(pts[m, 0]), float(pts[m, 1]), float(pts[m, 2]),
                             float(w[m]), float(br[m])) for m in indices))

    seen: set[tuple] = {_supp_sig(supp)}
    for _ in range(128):
        if not has_r:
            excess = np.minimum.reduce([_point_excess(pts, w, w2, center, pts[m], float(w[m])) for m in supp])
        else:
            excess = np.minimum.reduce([_ball_excess(pts, w, br, center, pts[m], float(w[m]), float(br[m]))
                                        for m in supp])
        for m in supp:
            excess[(pts == pts[m]).all(axis=1) & (w == w[m]) & (br == br[m])] = -np.inf
        max_exc = float(excess.max())
        if not np.isfinite(max_exc) or max_exc <= 1e-30:
            break
        j = _pick_canonical(excess, pts, w, br)
        supp.append(j)
        ps, ws, w2s, rs = pts[supp], w[supp], w2[supp], br[supp]
        sub_r = bool(np.any(rs > 0.))
        min_size = 1 if sub_r else 2
        best_c, best_key, best_sub = None, None, None
        for size in range(min_size, min(4, len(supp)) + 1):
            for comb in combinations(range(len(supp)), size):
                idx = list(comb)
                cand = _weighted_sphere(ps[idx], ws[idx], rs[idx] if sub_r else None)
                if cand is None:
                    continue
                other = [m for m in range(len(ps)) if m not in idx]
                if not other:
                    infeas = 0.
                elif not sub_r:
                    sub_exc = np.minimum.reduce([_point_excess(ps[other], ws[other], w2s[other], cand,
                                                               ps[m], float(ws[m])) for m in idx])
                    infeas = max(0., float(sub_exc.max()))
                else:
                    sub_exc = np.minimum.reduce([_ball_excess(ps[other], ws[other], rs[other], cand,
                                                              ps[m], float(ws[m]), float(rs[m])) for m in idx])
                    infeas = max(0., float(sub_exc.max()))
                if not sub_r:
                    sd = ps - cand
                    svals = w2s * np.einsum("ij,ij->i", sd, sd)
                else:
                    svals = ws * (np.linalg.norm(ps - cand, axis=1) + rs)
                sub_ids = [supp[m] for m in idx]
                cand_key = (infeas > 1e-30, infeas, float(svals.max()), float(svals.mean()), _supp_sig(sub_ids))
                if best_key is None or cand_key < best_key:
                    best_c, best_key, best_sub = cand, cand_key, sub_ids
        if best_c is None:
            break
        key = _supp_sig(best_sub)
        if key in seen:
            break
        seen.add(key)
        center, supp = best_c, best_sub
    return origin + center


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if not denom or not np.isfinite(denom):
        raise ValueError("invalid direction")
    return float(np.degrees(np.arccos(np.clip(a @ b / denom, -1., 1.))))


def gate_results(tip_m: float, back_m: float, gap_m: float, finger_deg: float,
                 palm_deg: float, connector_deg: float, min_z_m: float, *,
                 connector: str, palm_z: float, curl_z_m: float, curl_x_base_m: float,
                 initial_inward_m: float, closed_inward_m: float,
                 initial_thumb_opposition_m: float, closed_thumb_opposition_m: float) -> list[bool]:
    if connector in ("bent_90deg", "eaas_quick_change"):
        curl_ok = palm_z < -.85 and curl_z_m < 0.
    elif connector == "bent_45deg":
        curl_ok = palm_z < -.50 and curl_z_m < 0.
    else:
        curl_ok = palm_z <= .10 and curl_x_base_m < 0.
    curl_ok = curl_ok and initial_inward_m > 0. and closed_inward_m > 0.
    curl_ok = curl_ok and initial_thumb_opposition_m > 0. and closed_thumb_opposition_m > 0.
    return [bool(tip_m > .04), bool(back_m >= -.015 and gap_m >= 0.),
            bool(finger_deg <= 20 and palm_deg <= 20 and connector_deg <= 5 and curl_ok),
            bool(min_z_m >= SPEC["work_surface_z_m"] + .02)]


@lru_cache(maxsize=512)
def _vertices(path: Path) -> np.ndarray:
    import trimesh

    return np.asarray(trimesh.load_scene(path, process=False).to_mesh().vertices)


def _round_blend(offset: np.ndarray, radius_m: float) -> tuple[np.ndarray, float, float]:
    # INVARIANT: A smooth ball-to-point blend keeps round extrema low-Lipschitz and containment-preserving.
    distance = float(np.linalg.norm(offset))
    if distance <= _ROUND_LO_M:
        return offset, radius_m, distance
    if distance >= _ROUND_HI_M:
        return offset + (radius_m / distance) * offset, 0., distance
    alpha = (distance - _ROUND_LO_M) / (_ROUND_HI_M - _ROUND_LO_M)
    return offset + (alpha * radius_m / distance) * offset, (1. - alpha) * radius_m, distance


@dataclass(frozen=True)
class _RoundVisual:
    center_m: np.ndarray
    radius_m: float
    axis: np.ndarray | None = None
    half_length_m: float = 0.

    def half_extent_m(self, directions: np.ndarray) -> np.ndarray:
        if self.axis is None:
            return np.full(directions.shape[:-1], self.radius_m)
        cosine = directions @ self.axis
        return self.half_length_m * np.abs(cosine) + self.radius_m * np.sqrt(np.maximum(0., 1. - cosine**2))

    def farthest_m(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.axis is None:
            point, ball_r, distance = _round_blend(self.center_m, self.radius_m)
            return point[None, :], np.array([distance + self.radius_m]), np.array([ball_r])
        axis = self.axis / np.linalg.norm(self.axis)
        axial = float(self.center_m @ axis)
        radial = self.center_m - axial * axis
        rim, ball_r, distance = _round_blend(radial, self.radius_m)
        ends = np.array([axial - self.half_length_m, axial + self.half_length_m])
        return rim + ends[:, None] * axis, np.hypot(ends, distance + self.radius_m), np.array([ball_r, ball_r])


def _link_shapes(path: Path, tag: str):
    for link in ET.parse(path).findall("link"):
        name = link.attrib["name"]
        for shape in link.findall(tag):
            geometry = shape.find("geometry")
            if geometry is None:
                raise ValueError(f"missing {tag} geometry for {name}")
            if tag == "collision" and (geometry.find("mesh") is not None or geometry.find("box") is not None):
                continue
            origin = shape.find("origin")
            xyz = np.zeros(3)
            rotation = np.eye(3)
            if origin is not None:
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rotation = euler_xyz_to_matrix(np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
            if (sphere := geometry.find("sphere")) is not None:
                yield name, _RoundVisual(xyz, float(sphere.attrib["radius"]))
                continue
            if (cylinder := geometry.find("cylinder")) is not None:
                yield name, _RoundVisual(xyz, float(cylinder.attrib["radius"]), rotation[:, 2],
                                         .5 * float(cylinder.attrib["length"]))
                continue
            if (mesh := geometry.find("mesh")) is not None:
                file = (path.parent / mesh.attrib["filename"]).resolve()
                if not file.is_relative_to(path.parent.resolve()):
                    raise ValueError("visual mesh outside staged root")
                points = _vertices(file) * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            elif (box := geometry.find("box")) is not None:
                points = np.array(list(product((-.5, .5), repeat=3))) * np.fromstring(box.attrib["size"], sep=" ")
            else:
                raise ValueError(f"unsupported {tag} geometry")
            yield name, points @ rotation.T + xyz


def _visual_points(path: Path):
    return _link_shapes(path, "visual")


def _collision_points(path: Path, pieces):
    yield from _link_shapes(path, "collision")
    for piece in pieces:
        if piece.kind in ("mesh", "box"):
            yield piece.link_name, np.asarray(piece.vertices_link_m)


def _world_spheres(body, frames: dict) -> list[tuple[str, np.ndarray, float]]:
    return [(name, frames[name][:3, :3] @ center + frames[name][:3, 3], radius)
            for name, center, radius in body.link_collision_spheres]


def _sphere_gap(body, spheres, arm: set[str], hand: set[str]) -> float:
    adjacent = {(j.parent, j.child) for j in body.kinematic_joints}
    distal = [(name, center, radius) for name, center, radius in spheres if name in hand]
    centers = np.array([center for _, center, _ in distal])
    radii = np.array([radius for _, _, radius in distal])
    gaps = []
    for name, center, radius in spheres:
        if name in arm:
            gap = np.linalg.norm(centers - center, axis=1) - radii - radius
            gaps.extend(g for g, (child, _, _) in zip(gap, distal, strict=True) if (name, child) not in adjacent)
    return float(min(gaps))


def _palm_normal(body, frames: dict, joints: dict, direction: np.ndarray) -> np.ndarray:
    axes = []
    for tip in body.fingertip_links[1:]:
        joint = joints[tip]
        while joint.joint_type == "fixed":
            joint = joints[joint.parent]
        sign = -1 if joint.limits_rad and sum(joint.limits_rad) < 0 else 1
        axes.append(sign * (frames[joint.child][:3, :3] @ joint.axis))
    return np.cross(np.mean(axes, axis=0), direction)


def _fingertip_offsets(body, visuals) -> list[tuple[str, np.ndarray]]:
    fixed_joints = [j for j in body.kinematic_joints if j.joint_type == "fixed"]
    fixed_parents = {j.child: j.parent for j in fixed_joints}
    fixed_children: dict[str, list] = {}
    for joint in fixed_joints:
        fixed_children.setdefault(joint.parent, []).append(joint)
    by_link: dict[str, list[_RoundVisual | np.ndarray]] = {}
    for name, shape in visuals:
        if isinstance(shape, _RoundVisual) or len(shape):
            by_link.setdefault(name, []).append(shape)

    def distal_point(tip: str) -> tuple[str, np.ndarray]:
        anchor = tip
        visited = set()
        while anchor in fixed_parents:
            if anchor in visited:
                raise ValueError(f"fixed joint cycle at {anchor}")
            visited.add(anchor)
            anchor = fixed_parents[anchor]
        # INVARIANT: Composing local fixed joints keeps distal offsets invariant to world base poses.
        candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        pending = [(anchor, np.eye(3), np.zeros(3))]
        visited.clear()
        while pending:
            link, rotation, translation = pending.pop()
            if link in visited:
                raise ValueError(f"fixed joint cycle at {link}")
            visited.add(link)
            for joint in fixed_children.get(link, ()):
                child_rot = rotation @ euler_xyz_to_matrix(joint.origin_rpy_rad)
                child_pos = rotation @ np.asarray(joint.origin_xyz_m, dtype=float) + translation
                pending.append((joint.child, child_rot, child_pos))
            for shape in by_link.get(link, ()):
                if isinstance(shape, _RoundVisual):
                    axis = None if shape.axis is None else rotation @ shape.axis
                    visual = _RoundVisual(rotation @ shape.center_m + translation, shape.radius_m,
                                          axis, shape.half_length_m)
                    candidates.append(visual.farthest_m())
                else:
                    points = shape @ rotation.T + translation
                    radii = np.linalg.norm(points, axis=1)
                    keep = radii >= radii.max() - 2. * _RADIUS_TOL_M
                    kept = points[keep]
                    candidates.append((kept, radii[keep], np.zeros(len(kept))))
        if not candidates:
            return tip, np.zeros(3)
        points = np.concatenate([p for p, _, _ in candidates])
        radii = np.concatenate([r for _, r, _ in candidates])
        ball_radii = np.concatenate([b for _, _, b in candidates])
        return anchor, _extrema_centroid(points, radii, ball_radii)

    return [distal_point(tip) for tip in body.fingertip_links]


def _world_tips(frames: dict, offsets: list[tuple[str, np.ndarray]]) -> np.ndarray:
    return np.array([frames[n][:3, :3] @ p + frames[n][:3, 3] for n, p in offsets])


def fingertip_curl_m(body, tree, home, frames: dict, visuals) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = _fingertip_offsets(body, visuals)
    hand = slice(body.arm_dof, None)
    closed = default_hand_closure(body)
    start = _world_tips(frames, offsets)

    def displacement(target):
        positions = dict(zip(body.joint_names, (*home[:body.arm_dof], *target), strict=True))
        moved = tree.link_transforms([positions[n] for n in tree.active_joint_names], body.base_pose_world)
        return _world_tips(moved, offsets) - start

    initial = np.asarray(home[hand]) + np.clip(closed - home[hand], -.3, .3)
    return displacement(initial), displacement(closed), start[1:].mean(axis=0) - start[0]


def _geometry_bounds(frames: dict, shapes, hand: set[str], wrist: np.ndarray,
                     recessed_base: str | None) -> tuple[float, float, float, float, float, float]:
    back_m = hand_z_m = min_z_m = surface_z_m = float("inf")
    min_y_m, max_y_m = float("inf"), -float("inf")
    lo, hi = SPEC["work_surface_xy_m"]
    for name, points in shapes:
        frame = frames[name]
        if isinstance(points, _RoundVisual):
            center = frame[:3, :3] @ points.center_m + frame[:3, 3]
            extent = points.half_extent_m(frame[:3, :3])
            lower, upper = center - extent, center + extent
            if np.all(lower[:2] <= hi) and np.all(upper[:2] >= lo):
                surface_z_m = min(surface_z_m, float(lower[2]))
            if name in hand:
                axis = wrist[:3, 2]
                back = (center - wrist[:3, 3]) @ axis - points.half_extent_m(axis @ frame[:3, :3])
                back_m = min(back_m, float(back))
        else:
            world = points @ frame[:3, :3].T + frame[:3, 3]
            lower, upper = world.min(axis=0), world.max(axis=0)
            over = np.all((lo <= world[:, :2]) & (world[:, :2] <= hi), axis=1)
            if over.any():
                surface_z_m = min(surface_z_m, float(world[over, 2].min()))
            if name in hand:
                back_m = min(back_m, float(((world - wrist[:3, 3]) @ wrist[:3, 2]).min()))
        min_y_m = min(min_y_m, float(lower[1]))
        max_y_m = max(max_y_m, float(upper[1]))
        if name != recessed_base:
            min_z_m = min(min_z_m, float(lower[2]))
        if name in hand:
            hand_z_m = min(hand_z_m, float(lower[2]))
    return back_m, hand_z_m, min_z_m, surface_z_m, min_y_m, max_y_m


def _curl_metrics(initial: np.ndarray, closed: np.ndarray, thumb_to_fingers_m: np.ndarray,
                  wrist: np.ndarray, base_rot: np.ndarray) -> dict:
    # INVARIANT: Holding the home fingertip centroid fixed isolates thumb opposition from finger flexion.
    home_gap_m = np.linalg.norm(thumb_to_fingers_m)
    initial_thumb_m = home_gap_m - np.linalg.norm(thumb_to_fingers_m - initial[0])
    closed_thumb_m = home_gap_m - np.linalg.norm(thumb_to_fingers_m - closed[0])
    initial, closed = initial[1:], closed[1:]
    inward = wrist[:3, 0]
    distal = wrist[:3, 2]
    # INVARIANT: Flexion shortens reach along the finger axis, leaving transverse motion toward the palm.
    transverse = initial - np.outer(initial @ distal, distal)
    lengths = np.linalg.norm(transverse, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("no transverse fingertip motion")
    return dict(palm_z=float(np.max(transverse[:, 2] / lengths)),
                curl_z_m=float(initial[:, 2].max()), curl_x_base_m=float((initial @ base_rot[:, 0]).max()),
                initial_inward_m=float((initial @ inward).min()), closed_inward_m=float((closed @ inward).min()),
                initial_thumb_opposition_m=float(initial_thumb_m), closed_thumb_opposition_m=float(closed_thumb_m))


def audit(path: Path, body, frames: dict, shapes, spheres, curl, tips: np.ndarray | None = None) -> dict:
    if tips is None:
        shapes = list(shapes)
        tips = _world_tips(frames, _fingertip_offsets(body, shapes))

    side = body.side
    joints = {j.child: j for j in body.kinematic_joints}
    base = (set(frames) - set(joints)).pop()
    base_rot = frames[base][:3, :3]
    sign = 1 if side == "right" else -1
    recessed_base = None
    modular = "__" in path.stem
    if modular:
        flange = side + "_canonical_flange"
        connector = path.stem.split("__")[1]
        wrist = frames[side + "_canonical_wrist"]
        arm = {n for n in frames if n.startswith(side + "_arm_")}
        hand = {n for n in frames if n.startswith(side + "_hand_")}
        pitches = {"straight_0deg": 0, "sharpa_wrist": 0, "bent_45deg": 45,
                   "bent_90deg": 90, "eaas_quick_change": 90, "yaw_45deg": 0}
        yaw = sign * 45 if connector == "yaw_45deg" else 0
        expected = euler_xyz_to_matrix((0., np.radians(pitches[connector]), np.radians(yaw)))
        expected = expected @ np.diag([-1., -1., 1.])
        actual = frames[flange][:3, :3].T @ wrist[:3, :3]
    else:
        connector = "bent_90deg"
        children = {j.name: j.child for j in body.kinematic_joints}
        arm_links = [children[name] for name in body.joint_names[:body.arm_dof]]
        flange = arm_links[-1]
        arm = {base, *arm_links}
        hand = {body.palm_link}
        while children := {j.child for j in joints.values() if j.parent in hand} - hand:
            hand.update(children)
        family = path.stem.split("_")[1]
        if family in MIRRORS and frames[base][2, 3] < SPEC["work_surface_z_m"]:
            recessed_base = base
        offset = {"xhand": (.0475, -.0014 * sign, .07), "shadow": (-.01952, 0., .06),
                  "leap": (-.0424, -.01033 * sign, .10798)}[family]
        expected = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
        wrist = frames[flange].copy()
        wrist[:3, 3] += wrist[:3, :3] @ offset
        wrist[:3, :3] = wrist[:3, :3] @ expected
        palm_frame = frames[body.palm_link][:3, :3]
        outward = palm_frame[:, 0 if family == "leap" else 2]
        lateral = np.cross(outward, wrist[:3, 0])
        norm = np.linalg.norm(lateral)
        if not np.isfinite(norm) or norm <= 1e-9:
            raise ValueError("degenerate lateral wrist axis")
        lateral /= norm
        actual = frames[flange][:3, :3].T @ np.column_stack((np.cross(lateral, outward), lateral, outward))
    direction = tips[1:].mean(axis=0) - wrist[:3, 3]
    palm = _palm_normal(body, frames, joints, direction)
    reference = base_rot @ np.diag([1., -1., -1.]) @ expected
    finger_deg = angle_deg(direction, reference[:, 2])
    palm_deg = angle_deg(palm, reference[:, 0])
    rel_rot = expected.T @ actual
    rot_vec = np.array([rel_rot[2, 1] - rel_rot[1, 2], rel_rot[0, 2] - rel_rot[2, 0], rel_rot[1, 0] - rel_rot[0, 1]])
    connector_deg = float(np.degrees(np.arctan2(np.linalg.norm(rot_vec), np.trace(rel_rot) - 1.)))
    tip_m = float((tips.mean(axis=0) - wrist[:3, 3]) @ wrist[:3, 2])
    gap_m = _sphere_gap(body, spheres, arm, hand)
    back_m, hand_z_m, min_z_m, surface_z_m, min_y_m, max_y_m = _geometry_bounds(
        frames, shapes, hand, wrist, recessed_base)
    metrics = dict(tip_m=tip_m, back_m=back_m, gap_m=gap_m, finger_deg=finger_deg,
                   palm_deg=palm_deg, connector_deg=connector_deg, min_z_m=min_z_m,
                   **_curl_metrics(*curl, wrist, base_rot))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("incomplete geometry")
    return dict(**metrics, gates=gate_results(**metrics, connector=connector), hand_z_m=hand_z_m,
                plane_gap_m=-max_y_m if side == "right" else min_y_m,
                surface_z_m=surface_z_m if np.isfinite(surface_z_m) else None)


def coverage(root: Path, path: Path, body, home) -> tuple[dict, list]:
    desc = probe_robot_embodiment_urdf(path, allowed_root=root)
    geometry = load_urdf_collision_geometry(path, allowed_root=root, max_vertices_per_piece=2**63 - 1)
    if not geometry.pieces or desc["joint_names"] != body.joint_names:
        raise ValueError("missing collision pieces or inconsistent joint order")
    tree = kinematic_tree_from_embodiment(body)
    frames = tree.link_transforms([home[body.joint_names.index(n)] for n in tree.active_joint_names],
                                  body.base_pose_world)
    pos, rot = forward_kinematics(tree.arm_hand_chain(), home[:body.arm_dof], body.base_pose_world)
    np.testing.assert_allclose(pos, frames[body.palm_link][:3, 3], atol=1e-7)
    np.testing.assert_allclose(rot, frames[body.palm_link][:3, :3], atol=1e-7)
    count = 0
    for piece in geometry.pieces:
        points = np.asarray(piece.vertices_link_m)
        count += len(points)
        for name, center, radius in body.link_collision_spheres:
            if name == piece.link_name:
                delta = points - center
                points = points[np.einsum("ij,ij->i", delta, delta) > radius**2]
                if not len(points):
                    break
        if len(points):
            raise ValueError(f"{piece.link_name} has {len(points)} uncovered vertices")
    points = _collision_points(path, geometry.pieces)
    visuals = list(_visual_points(path))
    curl = fingertip_curl_m(body, tree, home, frames, visuals)
    home_tips = _world_tips(frames, _fingertip_offsets(body, visuals))
    spheres = _world_spheres(body, frames)
    return dict(audit=audit(path, body, frames, chain(visuals, points), spheres, curl, home_tips), vertices=count,
                pieces=len(geometry.pieces), spheres=len(body.link_collision_spheres),
                sha256=desc["sha256"], mimics=sum(j.mimic_joint is not None for j in body.kinematic_joints)), spheres


def check_geometry(root: Path, key: str) -> dict:
    rig = installation(root, key, True)
    right, left = rig.embodiments
    if set(right.joint_names) & set(left.joint_names):
        raise ValueError("overlapping active joints")
    results = {}
    spheres = {}
    for path, body, home in zip(rig.paths, rig.embodiments, rig.homes, strict=True):
        results[body.side], world = coverage(root, path, body, home)
        spheres[body.side] = np.array([(*center, radius) for _, center, radius in world])
    r, l = spheres["right"], spheres["left"]
    distances = np.linalg.norm(r[:, None, :3] - l[None, :, :3], axis=2)
    dual_gap_m = float((distances - r[:, None, 3] - l[None, :, 3]).min())
    for result in results.values():
        audit = result["audit"]
        audit["dual_gap_m"] = dual_gap_m
        audit["gates"].append(bool(dual_gap_m > 0. and audit["plane_gap_m"] > 0.))
    if not all(result["audit"]["gates"][-1] for result in results.values()):
        raise ValueError(f"{key} dual home collision: {dual_gap_m=}, "
                         f"plane gaps {results['right']['audit']['plane_gap_m']}, {results['left']['audit']['plane_gap_m']}")
    single = installation(root, key, False)
    for path, body, home in zip(single.paths, single.embodiments, single.homes, strict=True):
        result, _ = coverage(root, path, body, home)
        failed = [i for i, passed in enumerate(result["audit"]["gates"], 1) if not passed]
        if failed:
            raise ValueError(f"{key} single home failed gates {failed}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="*")
    args = parser.parse_args()
    root = Path(os.environ["AG_ROBOTS_ROOT"])
    manifest = json.loads((root / "manifest.json").read_text())
    for rel, expected in manifest["sha256"].items():
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed asset {rel}")
    failures = []
    for key in args.keys or (*matrix(), *PREASSEMBLED, "xhand", "shadow"):
        result = check_geometry(root, key)
        print(json.dumps(dict(key=key, result=result)), flush=True)
        if not all(all(r["audit"]["gates"]) for r in result.values()):
            failures.append(key)
        installation.cache_clear()
    if failures:
        raise SystemExit(f"failed geometric gates: {failures}")


if __name__ == "__main__":
    main()

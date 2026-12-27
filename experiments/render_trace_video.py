"""Render compact Isaac RPC rollout trace JSON files into 3D schematic MP4 inspection videos."""

import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
for _src in (str(EXP_DIR), *(str(ROOT / "packages" / _pkg / "src") for _pkg in ("dg_contracts", "dg_primitives"))):
    if _src not in sys.path:
        sys.path.insert(0, _src)

from dg_contracts import Pose7D
from dg_primitives import default_xarm7_xhand_chain, forward_kinematics, quat_wxyz_to_matrix

WIDTH, HEIGHT = 640, 480
BOX_CORNERS = np.array(
    [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ],
    dtype=np.float32,
)
BOX_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (2, 3, 7, 6),
    (1, 2, 6, 5),
    (0, 3, 7, 4),
)
ROLE_COLORS = {
    "target": (46, 178, 126),
    "forbidden": (214, 72, 64),
    "protected": (235, 168, 52),
    "distractor": (126, 152, 178),
    "object": (126, 152, 178),
}


def decode_array(spec: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(spec["f32_b64"].encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).reshape(tuple(spec["shape"]))


def safe_rot(quat: np.ndarray) -> np.ndarray | None:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) < 1e-8:
        return None
    return quat_wxyz_to_matrix(q).astype(np.float32)


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = target - eye
    fwd_norm = float(np.linalg.norm(fwd))
    fwd = fwd / max(fwd_norm, 1e-6)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / right_norm
    cam_up = np.cross(right, fwd)
    return right, cam_up, fwd


def project(pts: np.ndarray, eye: np.ndarray, basis: tuple[np.ndarray, np.ndarray, np.ndarray], w: int, h: int, fov: float = 52.0):
    right, cam_up, fwd = basis
    rel = pts - eye[None, :]
    x = rel @ right
    y = rel @ cam_up
    z = rel @ fwd
    f = 0.5 * h / math.tan(math.radians(fov * 0.5))
    z_safe = np.maximum(z, 0.05)
    u = w * 0.5 + f * (x / z_safe)
    v = h * 0.5 - f * (y / z_safe)
    return u, v, z


def shade(rgb: tuple[int, int, int], normal: np.ndarray) -> tuple[int, int, int]:
    light = np.array([0.45, -0.35, 0.82], dtype=np.float32)
    light /= np.linalg.norm(light)
    gain = 0.52 + 0.48 * max(0.0, float(abs(np.dot(normal, light))))
    return tuple(min(255, max(0, int(c * gain))) for c in rgb)


def add_box_polys(polys: list, center: np.ndarray, rot: np.ndarray, extents: np.ndarray, color: tuple[int, int, int], alpha: float = 1.0):
    if not (np.all(np.isfinite(center)) and np.all(np.isfinite(rot)) and np.all(np.isfinite(extents))):
        return
    world = (BOX_CORNERS * extents[None, :]) @ rot.T + center[None, :]
    for face in BOX_FACES:
        pts = world[list(face)]
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        norm = float(np.linalg.norm(n))
        if math.isfinite(norm) and norm > 1e-8:
            n = n / norm
        polys.append((pts, shade(color, n), alpha))


def arm_palm_poses(trace: dict[str, Any], q_tick: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    for idx, emb in enumerate(trace.get("embodiments", [])):
        if idx >= len(q_tick):
            break
        arm_dof = int(emb.get("arm_dof", 7))
        if arm_dof < 7:
            continue
        side = "left" if emb.get("side") == "left" else "right"
        chain = default_xarm7_xhand_chain(side)
        q_arm = np.asarray(q_tick[idx, :chain.arm_dof], dtype=np.float64)
        if not np.all(np.isfinite(q_arm)):
            continue
        base_pose = Pose7D.from_sequence(emb["base_pose"])
        palm_pos, palm_rot = forward_kinematics(chain, q_arm, base_pose=base_pose)
        if np.all(np.isfinite(palm_pos)) and np.all(np.isfinite(palm_rot)):
            out.append((idx, palm_pos.astype(np.float32), palm_rot.astype(np.float32)))
    return out


def render_frame(
    trace: dict[str, Any],
    q_arr: np.ndarray,
    obj_poses: np.ndarray,
    tick: int,
    font: Any,
    small_font: Any,
) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (24, 30, 38))
    draw = ImageDraw.Draw(img, "RGBA")
    table_z = float(trace.get("table_height_m", 0.0))
    task = trace["task"]
    scene_type = trace.get("scene_type", "tabletop")
    if scene_type == "shelf":
        eye = np.array([-0.08, -0.78, table_z + 0.52], dtype=np.float32)
        target = np.array([0.58, 0.0, table_z + 0.14], dtype=np.float32)
    elif scene_type == "deep_box":
        eye = np.array([-0.05, -0.68, table_z + 0.68], dtype=np.float32)
        target = np.array([0.50, 0.0, table_z + 0.12], dtype=np.float32)
    elif task == "T6":
        eye = np.array([1.15, -0.58, table_z + 0.68], dtype=np.float32)
        target = np.array([0.36, 0.0, table_z + 0.14], dtype=np.float32)
    else:
        eye = np.array([1.05, -0.52, table_z + 0.60], dtype=np.float32)
        target = np.array([0.42, 0.0, table_z + 0.12], dtype=np.float32)
    basis = look_at(eye, target)

    polys: list[tuple[np.ndarray, tuple[int, int, int], float]] = []
    add_box_polys(
        polys,
        np.array([0.45, 0.0, table_z - 0.015], dtype=np.float32),
        np.eye(3, dtype=np.float32),
        np.array([1.10, 1.10, 0.03], dtype=np.float32),
        (56, 66, 78),
    )
    for panel in trace.get("confined_fixtures", []):
        add_box_polys(
            polys,
            np.asarray(panel["center_m"], dtype=np.float32),
            np.eye(3, dtype=np.float32),
            np.asarray(panel["size_m"], dtype=np.float32),
            (118, 140, 168),
            alpha=0.55,
        )
    for meta, pose in zip(trace["objects_meta"], obj_poses[tick]):
        center = np.asarray(pose[:3], dtype=np.float32)
        rot = safe_rot(pose[3:7])
        if rot is None or not np.all(np.isfinite(center)):
            continue
        ext = np.asarray(meta["bbox_extents_m"], dtype=np.float32)
        color = ROLE_COLORS.get(meta["role"], (140, 160, 180))
        add_box_polys(polys, center, rot, ext, color)

    palms = arm_palm_poses(trace, q_arr[tick]) if tick < len(q_arr) else []
    for _, palm_pos, palm_rot in palms:
        add_box_polys(polys, palm_pos, palm_rot, np.array([0.07, 0.07, 0.03], dtype=np.float32), (226, 232, 240))

    rendered = []
    for pts, color, alpha in polys:
        if not np.all(np.isfinite(pts)):
            continue
        u, v, z = project(pts, eye, basis, WIDTH, HEIGHT)
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and np.all(np.isfinite(z))) or np.any(z <= 0.05):
            continue
        depth = float(np.mean(z))
        coords = [(float(ui), float(vi)) for ui, vi in zip(u, v)]
        rendered.append((depth, coords, color, alpha))
    rendered.sort(key=lambda item: item[0], reverse=True)
    for _, coords, color, alpha in rendered:
        fill = (*color, int(255 * alpha))
        draw.polygon(coords, fill=fill, outline=(20, 26, 34, 180))

    embs = trace.get("embodiments", [])
    for idx, palm_pos, _ in palms:
        if idx < len(embs):
            base = np.asarray(embs[idx]["base_pose"][:3], dtype=np.float32)
            pts = np.stack([base, palm_pos], axis=0)
            if np.all(np.isfinite(pts)):
                u, v, z = project(pts, eye, basis, WIDTH, HEIGHT)
                if np.all(np.isfinite(z)) and np.all(z > 0.05):
                    draw.line([(float(u[0]), float(v[0])), (float(u[1]), float(v[1]))],
                              fill=(208, 218, 228, 230), width=4)

    hz = float(trace.get("hz", 120.0))
    metrics = trace.get("metrics", {})
    tag = "VAL" if trace.get("validation") else "DEV"
    header = f"{task} ({trace.get('variant') or scene_type}) | {trace['hand']} | {trace['engine'].upper()} | {tag} seed={trace['seed']} | t={tick / hz:.2f}s"
    draw.rounded_rectangle((10, 10, WIDTH - 10, 42), radius=6, fill=(15, 22, 30, 215))
    draw.text((20, 17), header, font=font, fill=(238, 246, 250))

    status_ok = bool(metrics.get("success", False))
    failures = ",".join(metrics.get("failures", [])[:3]) or "none"
    lift = metrics.get("min_lift_m", 0.0)
    footer = f"steps={metrics.get('steps', 0)}  term={metrics.get('termination', '')}  lift={lift:.3f}m  fail={failures}"
    draw.rounded_rectangle((10, HEIGHT - 42, WIDTH - 10, HEIGHT - 10), radius=6, fill=(15, 22, 30, 215))
    draw.text((20, HEIGHT - 34), footer, font=small_font, fill=(214, 228, 236))
    badge_color = (22, 138, 98, 235) if status_ok else (186, 62, 52, 235)
    badge_text = "PASS" if status_ok else "FAIL"
    draw.rounded_rectangle((WIDTH - 86, HEIGHT - 38, WIDTH - 16, HEIGHT - 14), radius=4, fill=badge_color)
    draw.text((WIDTH - 70, HEIGHT - 34), badge_text, font=small_font, fill=(255, 255, 255))
    return img


def render_trace_to_mp4(trace_path: Path, out_mp4: Path, stride: int = 6) -> None:
    import imageio_ffmpeg

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    obj_poses = decode_array(trace["object_poses"])
    q_arr = decode_array(trace["q"])
    n_frames = obj_poses.shape[0]
    from render_mesh_rollout import schedule_ticks

    schedule = schedule_ticks(n_frames, stride)
    font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=13)
    fps = max(5.0, float(trace.get("hz", 120.0)) / max(1, stride))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (WIDTH, HEIGHT),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        output_params=["-crf", "20", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for tick, repeat in schedule:
            frame = render_frame(trace, q_arr, obj_poses, tick, font, small_font)
            raw = frame.tobytes()
            for _ in range(repeat):
                writer.send(raw)
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()
    render_trace_to_mp4(args.trace, args.out, stride=args.stride)


if __name__ == "__main__":
    main()

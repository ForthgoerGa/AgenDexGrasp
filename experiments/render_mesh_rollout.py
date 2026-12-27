"""Full-mesh Embree ray-traced rollout renderer for signed TrustedEpisodeRecord bundles."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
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

from dg_contracts import Pose7D
from dg_records import TrustedEpisodeRecord

ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "target": (46, 178, 126),
    "forbidden": (214, 72, 64),
    "protected": (235, 168, 52),
    "distractor": (126, 152, 178),
    "object": (126, 152, 178),
}
FIXTURE_COLOR = (132, 152, 174)
ROBOT_COLORS = {
    "arm": (230, 235, 240),
    "mount": (140, 154, 168),
    "hand": (54, 68, 86),
}


def schedule_ticks(n_frames: int, stride: int) -> list[tuple[int, int]]:
    if n_frames <= 0:
        raise ValueError("episode record has zero frames")
    step = max(1, int(stride))
    ticks = list(range(0, n_frames - 1, step)) + [n_frames - 1]
    last = len(ticks) - 1
    return [
        (tick, 1 + (8 if idx == 0 else 0) + (20 if idx == last else 0))
        for idx, tick in enumerate(ticks)
    ]


def resolve_ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("ffmpeg executable not found on PATH and imageio_ffmpeg unavailable") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def select_camera_view(
    task: str,
    scene_type: str,
    table_height_m: float,
    preset: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    if preset == "front":
        at = np.array([0.52, 0.0, table_height_m + 0.14], dtype=np.float64)
        eye = np.array([0.02, -0.78, table_height_m + 0.48], dtype=np.float64)
        return eye, at
    if preset == "overhead":
        at = np.array([0.45, 0.0, table_height_m + 0.08], dtype=np.float64)
        eye = np.array([0.42, -0.28, table_height_m + 0.96], dtype=np.float64)
        return eye, at
    if preset == "side":
        at = np.array([0.46, 0.0, table_height_m + 0.14], dtype=np.float64)
        eye = np.array([0.46, -0.92, table_height_m + 0.44], dtype=np.float64)
        return eye, at
    if scene_type == "shelf":
        at = np.array([0.60, 0.0, table_height_m + 0.14], dtype=np.float64)
        eye = np.array([-0.06, -0.78, table_height_m + 0.50], dtype=np.float64)
        return eye, at
    if scene_type == "deep_box":
        at = np.array([0.42, 0.0, table_height_m + 0.14], dtype=np.float64)
        eye = np.array([-0.18, -0.82, table_height_m + 0.78], dtype=np.float64)
        return eye, at
    if task == "T6":
        at = np.array([0.38, 0.0, table_height_m + 0.14], dtype=np.float64)
        eye = np.array([1.22, -0.52, table_height_m + 0.68], dtype=np.float64)
        return eye, at
    if task == "T3":
        at = np.array([0.44, 0.0, table_height_m + 0.10], dtype=np.float64)
        eye = np.array([1.36, -0.68, table_height_m + 0.72], dtype=np.float64)
        return eye, at
    at = np.array([0.42, -0.02, table_height_m + 0.14], dtype=np.float64)
    eye = np.array([1.14, -0.46, table_height_m + 0.62], dtype=np.float64)
    return eye, at


def overlay_hud(
    image: Any,
    meta: dict[str, Any],
    tick: int,
    hz: float,
    font: Any,
    small_font: Any,
) -> Any:
    from PIL import ImageDraw

    width, height = image.size
    out = image.convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")
    task = str(meta.get("task", ""))
    variant = str(meta.get("variant") or meta.get("scene_type") or "tabletop")
    hand = str(meta.get("hand", ""))
    engine = str(meta.get("engine", "isaac")).upper()
    tag = "VAL" if meta.get("validation") else "DEV"
    seed = meta.get("seed", 0)
    header = f"{task} ({variant}) | {hand} | {engine} | {tag} seed={seed} | t={tick / max(hz, 1.0):.2f}s"
    draw.rounded_rectangle((10, 10, width - 10, 42), radius=6, fill=(15, 22, 30, 205))
    draw.text((20, 17), header, font=font, fill=(238, 246, 250, 255))

    metrics = meta.get("metrics", {})
    status_ok = bool(metrics.get("success", False))
    failures = ",".join(metrics.get("failures", [])[:3]) or "none"
    lift = float(metrics.get("min_lift_m", 0.0))
    footer = f"steps={metrics.get('steps', 0)}  term={metrics.get('termination', '')}  lift={lift:.3f}m  fail={failures}"
    draw.rounded_rectangle((10, height - 42, width - 10, height - 10), radius=6, fill=(15, 22, 30, 205))
    draw.text((20, height - 34), footer, font=small_font, fill=(214, 228, 236, 255))
    badge_color = (22, 138, 98, 235) if status_ok else (186, 62, 52, 235)
    badge_text = "PASS" if status_ok else "FAIL"
    draw.rounded_rectangle((width - 86, height - 38, width - 16, height - 14), radius=4, fill=badge_color)
    draw.text((width - 70, height - 34), badge_text, font=small_font, fill=(255, 255, 255, 255))
    return out.convert("RGB")


def _encode_frames_ffmpeg(
    frames_iter,
    out_mp4: Path,
    width: int,
    height: int,
    fps: float,
) -> None:
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"even dimensions required for libx264/yuv420p, got {width}x{height}")
    ffmpeg = resolve_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.name}.tmp.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.4f}",
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for raw, repeat in frames_iter:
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


def _load_urdf_object_mesh(
    urdf_path_str: str,
    bbox_extents_m: list[float],
    *,
    scale: float = 1.0,
    mesh_pieces: Any = (),
    vertices_local_m: Any = None,
    recorded_vertices: Any = None,
) -> tuple[Any, bool]:
    import trimesh
    from dg_sim import rig_geometry as rig

    if urdf_path_str:
        from capture import mesh as load_urdf_element_mesh

        path = Path(urdf_path_str)
        if not path.is_symlink() and path.is_file():
            tree = ET.parse(path)
            joints = {j.get("name"): rig.parse_joint(j) for j in tree.findall("joint")}
            links = [el.get("name") for el in tree.findall("link") if el.get("name")]
            root_link = next(iter({j.parent for j in joints.values()} - {j.child for j in joints.values()}),
                             links[0] if links else "")
            fk = rig.link_frames(root_link, np.eye(4), joints, {}) if root_link else {}
            for tag in ("visual", "collision"):
                parts = []
                for link_el in tree.findall("link"):
                    link_tf = fk.get(link_el.get("name", ""), np.eye(4))
                    for elem in link_el.findall(tag):
                        sphere = elem.find("geometry/sphere")
                        try:
                            if sphere is not None:
                                from capture import matrix as urdf_origin_matrix

                                raw_r = sphere.get("radius")
                                if raw_r is None:
                                    raise ValueError("missing sphere radius")
                                radius = float(raw_r)
                                if not math.isfinite(radius) or radius <= 0.0:
                                    raise ValueError(f"invalid sphere radius: {raw_r!r}")
                                g = trimesh.creation.icosphere(radius=radius)
                                parts.append(g.apply_transform(link_tf @ urdf_origin_matrix(elem.find("origin"))))
                            else:
                                parts.append(load_urdf_element_mesh(path.parent, elem, link_tf))
                        except (OSError, ValueError, AttributeError) as exc:
                            print(f"mesh load fallback ({tag}) for {path.name}: {exc}", file=sys.stderr)
                            parts = []
                            break
                    if not parts and link_el.findall(tag):
                        break
                if parts:
                    combined = trimesh.util.concatenate(parts)
                    if len(combined.faces) > 0:
                        if scale != 1.0:
                            combined.apply_scale(float(scale))
                        return combined, False
    # INVARIANT: Compiled local vertices already include scale and orientation, and separate hulls preserve grip openings.
    for pieces in (mesh_pieces, (vertices_local_m,), (recorded_vertices,)):
        hulls = []
        for piece in pieces or ():
            points = np.asarray(piece, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 4
                    or not np.isfinite(points).all() or np.linalg.matrix_rank(points - points[0]) < 3):
                continue
            hulls.append(trimesh.convex.convex_hull(points))
        if hulls:
            return trimesh.util.concatenate(hulls), bool(urdf_path_str)
    box = trimesh.creation.box(extents=[max(0.005, float(v)) for v in bbox_extents_m])
    return box, True


@lru_cache(maxsize=16)
def _cached_robot_links(urdf_path_str: str):
    from capture import robot_links

    path = Path(urdf_path_str)
    if path.is_symlink() or not path.is_file():
        return None
    return robot_links(path)


class _EmbreeSceneWrapper:
    def __init__(self, meshes_and_colors: list[tuple[Any, tuple[int, int, int]]]):
        from embreex.mesh_construction import TriangleMesh
        from embreex.rtcore_scene import EmbreeScene

        self.scene = EmbreeScene()
        self.buffers: list[tuple[np.ndarray, np.ndarray]] = []
        self.geometry: list[Any] = []
        self.palette: list[tuple[int, int, int]] = []
        for mesh_obj, color in meshes_and_colors:
            if mesh_obj is None or len(mesh_obj.faces) == 0:
                continue
            v = np.ascontiguousarray(mesh_obj.vertices, dtype=np.float32)
            f = np.ascontiguousarray(mesh_obj.faces, dtype=np.int32)
            self.buffers.append((v, f))
            self.geometry.append(TriangleMesh(self.scene, v, f))
            self.palette.append(color)


def _robot_meshes_at_tick(emb_meta: dict[str, Any], q_row: np.ndarray) -> list[tuple[Any, tuple[int, int, int]]]:
    import trimesh
    from capture import part as classify_part
    from dg_sim import rig_geometry as rig

    urdf_path = str(emb_meta.get("urdf_path") or "")
    loaded = _cached_robot_links(urdf_path) if urdf_path else None
    if loaded is None:
        return []
    joints, parts = loaded
    joint_names = tuple(emb_meta["joint_names"])
    side = str(emb_meta.get("side", "right"))
    q_slice = np.asarray(q_row[:len(joint_names)], dtype=np.float64)
    if not np.all(np.isfinite(q_slice)):
        return []
    raw_angles: dict[str, float] = {}
    for name, val in zip(joint_names, q_slice, strict=True):
        resolved = rig.workbench_joint_name(name, side, joints) or rig.resolve_joint_name(name, side, joints)
        if resolved is None:
            print(f"unresolved robot joint {name!r} for side={side!r}", file=sys.stderr)
            continue
        sign = -1.0 if (side == "left" and resolved.startswith("right_")) else 1.0
        limits = joints[resolved].limits
        angle = float(val) * sign
        if limits is not None:
            angle = float(np.clip(angle, limits[0], limits[1]))
        raw_angles[resolved] = angle
    angles = rig.joint_targets(joints, raw_angles)
    root_link = next(iter({j.parent for j in joints.values()} - {j.child for j in joints.values()}), "link_base")
    base_pose = Pose7D.from_sequence(emb_meta["base_pose"])
    fk = rig.link_frames(root_link, rig.pose_to_matrix(base_pose), joints, angles)
    chunks: dict[str, list[Any]] = {"arm": [], "mount": [], "hand": []}
    for link_name, geom in parts:
        if link_name in fk:
            chunks[classify_part(link_name)].append(geom.copy().apply_transform(fk[link_name]))
    out: list[tuple[Any, tuple[int, int, int]]] = []
    for key, geoms in chunks.items():
        if geoms:
            out.append((trimesh.util.concatenate(geoms), ROBOT_COLORS[key]))
    return out


def render_bundle_mesh_mp4(
    bundle_dir: Path,
    meta_path: Path,
    out_mp4: Path,
    *,
    stride: int = 6,
    width: int = 640,
    height: int = 480,
    camera_preset: str = "auto",
) -> dict[str, Any]:
    import trimesh
    from PIL import ImageFont
    from dg_sim import rig_geometry as rig
    from preview import render as raytrace_render
    from workbench import BASE_Z, FINISH, MAX_DROP_MM, bench

    record = TrustedEpisodeRecord.load_bundle(bundle_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_frames = int(record.object_poses.shape[0])
    schedule = schedule_ticks(n_frames, stride)
    table_z = float(meta.get("table_height_m", record.table_height_m))
    task = str(meta.get("task", record.task_id.value))
    scene_type = str(meta.get("scene_type", record.task_metadata.get("scene_type", "tabletop")))
    eye, at = select_camera_view(task, scene_type, table_z, preset=camera_preset)

    static_meshes: list[tuple[Any, tuple[int, int, int]]] = []
    if -MAX_DROP_MM / 1000.0 <= table_z <= 0.0:
        wb = bench(BASE_Z if abs(table_z) < 1e-6 else table_z)
        for k, g in wb.items():
            if k in FINISH:
                static_meshes.append((g, FINISH[k][0]))
    if not static_meshes:
        slab = trimesh.creation.box(extents=[1.20, 1.20, 0.03]).apply_translation([0.45, 0.0, table_z - 0.015])
        static_meshes.append((slab, (212, 206, 194)))
    for panel in meta.get("confined_fixtures", []):
        box = trimesh.creation.box(extents=[float(v) for v in panel["size_m"]]).apply_translation(
            [float(v) for v in panel["center_m"]]
        )
        static_meshes.append((box, FIXTURE_COLOR))

    object_templates = []
    fallback_objects = 0
    vertices = record.object_vertices_local
    for index, obj in enumerate(meta.get("objects", [])):
        tmpl, fell_back = _load_urdf_object_mesh(
            str(obj.get("urdf_path") or ""),
            obj.get("bbox_extents_m", [0.05, 0.05, 0.05]),
            scale=float(obj.get("tabletop_scale", 1.0)),
            mesh_pieces=obj.get("mesh_pieces"),
            vertices_local_m=obj.get("vertices_local_m"),
            recorded_vertices=vertices[index] if vertices is not None and index < len(vertices) else None,
        )
        fallback_objects += int(fell_back)
        object_templates.append((tmpl, ROLE_COLORS.get(str(obj.get("role", "object")), (126, 152, 178))))

    emb_metas = meta.get("embodiments", [])
    hz = float(meta.get("hz", record.hz))
    fps = max(5.0, hz / max(1, stride))
    font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=13)

    def frame_generator():
        for tick, repeat in schedule:
            meshes = list(static_meshes)
            if tick < len(record.q):
                for r_idx, emb_meta in enumerate(emb_metas):
                    if r_idx < record.q.shape[1]:
                        meshes.extend(_robot_meshes_at_tick(emb_meta, record.q[tick, r_idx]))
            for o_idx, (tmpl, color) in enumerate(object_templates):
                if o_idx >= record.object_poses.shape[1]:
                    break
                pose_arr = np.asarray(record.object_poses[tick, o_idx], dtype=np.float64)
                if pose_arr.shape != (7,) or not np.all(np.isfinite(pose_arr)):
                    continue
                q_norm = float(np.linalg.norm(pose_arr[3:7]))
                if not math.isfinite(q_norm) or q_norm < 1e-8:
                    continue
                pose_arr = pose_arr.copy()
                pose_arr[3:7] /= q_norm
                pose = Pose7D.from_sequence(pose_arr.tolist())
                meshes.append((tmpl.copy().apply_transform(rig.pose_to_matrix(pose)), color))
            wrapper = _EmbreeSceneWrapper(meshes)
            img = raytrace_render(wrapper, eye, at, width, height)
            img = overlay_hud(img, meta, tick, hz, font, small_font)
            yield img.tobytes(), repeat

    _encode_frames_ffmpeg(frame_generator(), out_mp4, width, height, fps)
    return {
        "sampled_ticks": len(schedule),
        "encoded_frames": sum(r for _, r in schedule),
        "fallback_objects": fallback_objects,
        "width": width,
        "height": height,
        "fps": fps,
        "bytes": out_mp4.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera-preset", choices=("auto", "front", "overhead", "side"), default="auto")
    args = parser.parse_args()
    info = render_bundle_mesh_mp4(
        args.bundle,
        args.meta,
        args.out,
        stride=args.stride,
        width=args.width,
        height=args.height,
        camera_preset=args.camera_preset,
    )
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()

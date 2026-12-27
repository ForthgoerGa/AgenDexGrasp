"""Offline Isaac Sim 6.0 native RTX camera renderer for publication demos."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
for _p in (
    EXP_DIR,
    EXP_DIR / "tabletop",
    *(sorted((ROOT / "packages").glob("dg_*/src"))),
    *(sorted((ROOT / "trusted").glob("dg_*/src"))),
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dg_records import TrustedEpisodeRecord
from dg_sim import launch_headless_app, open_rtx_stage
from render_mesh_rollout import (
    FIXTURE_COLOR,
    ROLE_COLORS,
    _encode_frames_ffmpeg,
    _load_urdf_object_mesh,
    _robot_meshes_at_tick,
    overlay_hud,
    schedule_ticks,
    select_camera_view,
)


def camera_look_at_quat_wxyz(eye: np.ndarray, at: np.ndarray) -> tuple[float, float, float, float]:
    from dg_primitives import matrix_to_quat_wxyz

    forward = np.asarray(at, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("camera eye and target coincide")
    forward /= norm
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_norm
    cam_up = np.cross(right, forward)
    rot = np.column_stack((right, cam_up, -forward))
    quat = matrix_to_quat_wxyz(rot)
    return tuple(float(v) for v in quat)


def _define_usd_mesh(stage: Any, path: str, mesh_obj: Any, rgb: tuple[int, int, int], *, Gf: Any, UsdGeom: Any) -> Any:
    prim = UsdGeom.Mesh.Define(stage, path)
    verts = np.asarray(mesh_obj.vertices, dtype=np.float32)
    faces = np.asarray(mesh_obj.faces, dtype=np.int32)
    prim.CreatePointsAttr([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in verts])
    prim.CreateFaceVertexCountsAttr([3] * len(faces))
    prim.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    prim.CreateSubdivisionSchemeAttr("none")
    prim.CreateDisplayColorAttr([Gf.Vec3f(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)])
    return prim


def _launch_rtx_app(width: int, height: int) -> Any:
    return launch_headless_app(rtx_size=(width, height))


def render_bundle_rtx_mp4(
    bundle_dir: Path,
    meta_path: Path,
    out_mp4: Path,
    *,
    stride: int = 2,
    width: int = 1280,
    height: int = 720,
    camera_preset: str = "auto",
    warmup_updates: int = 8,
    include_hud: bool = True,
) -> dict[str, Any]:
    record = TrustedEpisodeRecord.load_bundle(bundle_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schedule = schedule_ticks(int(record.object_poses.shape[0]), stride)
    table_z = float(meta.get("table_height_m", record.table_height_m))
    task = str(meta.get("task", record.task_id.value))
    scene_type = str(meta.get("scene_type", record.task_metadata.get("scene_type", "tabletop")))
    eye, at = select_camera_view(task, scene_type, table_z, preset=camera_preset)
    quat_wxyz = camera_look_at_quat_wxyz(eye, at)
    hz = float(meta.get("hz", record.hz))
    fps = max(10.0, hz / max(1, stride))

    from workbench import BASE_Z, FINISH, MAX_DROP_MM, bench

    bench_meshes: list[tuple[str, Any, tuple[int, int, int]]] = []
    if -MAX_DROP_MM / 1000.0 <= table_z <= 0.0:
        wb = bench(BASE_Z if abs(table_z) < 1e-6 else table_z)
        for name, geom in wb.items():
            if name in FINISH:
                bench_meshes.append((name, geom, FINISH[name][0]))

    object_templates = []
    fallback_objects = 0
    for obj in meta.get("objects", []):
        tmpl, fell_back = _load_urdf_object_mesh(
            str(obj.get("urdf_path") or ""),
            obj.get("bbox_extents_m", [0.05, 0.05, 0.05]),
            scale=float(obj.get("tabletop_scale", 1.0)),
        )
        fallback_objects += int(fell_back)
        object_templates.append((tmpl, ROLE_COLORS.get(str(obj.get("role", "object")), (126, 152, 178))))
    emb_metas = meta.get("embodiments", [])

    app = _launch_rtx_app(width, height)
    rgb_ann = None
    render_product = None
    failed = True
    try:
        runtime = open_rtx_stage()
        stage, rep = runtime.stage, runtime.replicator
        Gf, UsdGeom, UsdLux = runtime.Gf, runtime.UsdGeom, runtime.UsdLux

        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(1200.0)
        key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
        key.CreateIntensityAttr(2400.0)
        key.AddRotateXYZOp().Set(Gf.Vec3f(-48.0, 22.0, -30.0))

        if bench_meshes:
            for name, geom, rgb in bench_meshes:
                _define_usd_mesh(stage, f"/World/Bench_{name}", geom, rgb, Gf=Gf, UsdGeom=UsdGeom)
        else:
            table = UsdGeom.Cube.Define(stage, "/World/Table")
            table.CreateSizeAttr(1.0)
            table.AddTranslateOp().Set(Gf.Vec3d(0.45, 0.0, table_z - 0.015))
            table.AddScaleOp().Set(Gf.Vec3f(1.2, 1.2, 0.03))
            table.CreateDisplayColorAttr([Gf.Vec3f(0.82, 0.80, 0.76)])

        for idx, panel in enumerate(meta.get("confined_fixtures", [])):
            cube = UsdGeom.Cube.Define(stage, f"/World/Fixture_{idx}")
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, panel["center_m"])))
            cube.AddScaleOp().Set(Gf.Vec3f(*map(float, panel["size_m"])))
            cube.CreateDisplayColorAttr([Gf.Vec3f(FIXTURE_COLOR[0] / 255.0, FIXTURE_COLOR[1] / 255.0, FIXTURE_COLOR[2] / 255.0)])

        obj_entries = []
        for idx, (tmpl, color) in enumerate(object_templates):
            prim = _define_usd_mesh(stage, f"/World/Object_{idx}", tmpl, color, Gf=Gf, UsdGeom=UsdGeom)
            obj_entries.append((UsdGeom.Imageable(prim.GetPrim()), prim.AddTranslateOp(), prim.AddOrientOp()))

        robot_prims: list[str] = []
        cam_prim = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
        cam_prim.CreateFocalLengthAttr(24.0)
        cam_prim.CreateHorizontalApertureAttr(20.955)
        cam_prim.CreateVerticalApertureAttr(20.955 * float(height) / float(width))
        cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        cam_prim.AddTranslateOp().Set(Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2])))
        cam_prim.AddOrientOp().Set(Gf.Quatf(float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))
        render_product = rep.create.render_product("/World/DemoCamera", (width, height))
        rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_ann.attach([render_product])
        for _ in range(max(1, warmup_updates)):
            app.update()
        runtime.timeline.get_timeline_interface().play()

        from PIL import Image, ImageFont

        font = ImageFont.load_default(size=18)
        small_font = ImageFont.load_default(size=15)

        def frame_generator():
            for frame_idx, (tick, repeat) in enumerate(schedule):
                for path in robot_prims:
                    stage.RemovePrim(path)
                robot_prims.clear()
                if tick < len(record.q):
                    for r_idx, emb_meta in enumerate(emb_metas):
                        if r_idx >= record.q.shape[1]:
                            break
                        for p_idx, (rmesh, rcolor) in enumerate(_robot_meshes_at_tick(emb_meta, record.q[tick, r_idx])):
                            rpath = f"/World/Robot_{r_idx}_{p_idx}"
                            _define_usd_mesh(stage, rpath, rmesh, rcolor, Gf=Gf, UsdGeom=UsdGeom)
                            robot_prims.append(rpath)
                for o_idx, (imgable, t_op, r_op) in enumerate(obj_entries):
                    if o_idx >= record.object_poses.shape[1]:
                        imgable.MakeInvisible()
                        continue
                    pose = np.asarray(record.object_poses[tick, o_idx], dtype=np.float64)
                    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
                        imgable.MakeInvisible()
                        continue
                    q_norm = float(np.linalg.norm(pose[3:7]))
                    if not math.isfinite(q_norm) or q_norm < 1e-8:
                        imgable.MakeInvisible()
                        continue
                    imgable.MakeVisible()
                    q = pose[3:7] / q_norm
                    t_op.Set(Gf.Vec3d(float(pose[0]), float(pose[1]), float(pose[2])))
                    r_op.Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
                rep.orchestrator.step(rt_subframes=8 if frame_idx == 0 else 4, delta_time=1.0 / 60.0)
                rgba = np.asarray(rgb_ann.get_data())
                if rgba.ndim != 3 or rgba.shape[0] != height or rgba.shape[1] != width or rgba.shape[2] < 3:
                    raise RuntimeError(f"Isaac Sim RTX camera returned invalid frame shape {rgba.shape}")
                rgb = np.asarray(rgba[:, :, :3], dtype=np.uint8)
                img = Image.fromarray(rgb, mode="RGB")
                if include_hud:
                    img = overlay_hud(img, meta, tick, hz, font, small_font)
                yield img.tobytes(), repeat

        _encode_frames_ffmpeg(frame_generator(), out_mp4, width, height, fps)
        failed = False
        return {
            "sampled_ticks": len(schedule),
            "encoded_frames": sum(r for _, r in schedule),
            "fallback_objects": fallback_objects,
            "width": width,
            "height": height,
            "fps": fps,
            "bytes": out_mp4.stat().st_size,
        }
    finally:
        if rgb_ann is not None and render_product is not None:
            try:
                rgb_ann.detach([render_product])
            except Exception:
                pass
        if render_product is not None:
            try:
                render_product.destroy()
            except Exception:
                pass
        if failed:
            try:
                app.close(exit_code=1)
            except TypeError:
                app.close()
        else:
            app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-preset", choices=("auto", "front", "overhead", "side"), default="auto")
    parser.add_argument("--no-hud", action="store_true")
    args = parser.parse_args()
    info = render_bundle_rtx_mp4(
        args.bundle,
        args.meta,
        args.out,
        stride=args.stride,
        width=args.width,
        height=args.height,
        camera_preset=args.camera_preset,
        include_hud=not args.no_hud,
    )
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()

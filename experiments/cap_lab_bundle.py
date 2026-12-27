import base64
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import replace
from itertools import islice, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from dg_contracts import ObservationTrack, TaskId, embodiment_from_dict
from dg_primitives import kinematic_tree_from_embodiment, quat_wxyz_to_matrix, trajectory_link_frames
from dg_judge import EpisodeJudge, judge
from dg_observe import TrackProjector
from dg_records import TrustedEpisodeRecord
from dg_sim import DeterministicCpuSimBackend, rig_geometry
from dg_tasks import IN_BOX_VARIANTS, in_box_task_rules, in_cabinet_task_rules, tabletop_task_rules, default_task_metadata


def _array(data):
    if isinstance(data, dict) and "f64_b64" in data:
        raw = base64.b64decode(data["f64_b64"], validate=True)
        return np.frombuffer(raw, dtype="<f8").reshape(data["shape"])
    if isinstance(data, dict) and "f32_b64" in data:
        raw = base64.b64decode(data["f32_b64"], validate=True)
        return np.frombuffer(raw, dtype="<f4").reshape(data["shape"])
    return np.asarray(data)


def _json(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def summarize_plan_funnel(policy_debug_rows: list[dict]) -> dict:
    phases, rejected = {}, []
    for row in policy_debug_rows:
        if row.get("event") not in ("candidate", "debug_candidate") or type(row.get("accepted")) is not bool:
            continue
        phase = row.get("phase")
        if not isinstance(phase, str):
            continue
        counts = phases.setdefault(phase, dict(generated=0, accepted=0, rejected_by_reason=Counter()))
        counts["generated"] += 1
        if row["accepted"]:
            counts["accepted"] += 1
            continue
        reason = row.get("reason") or "unspecified"
        counts["rejected_by_reason"][str(reason)] += 1
        margins = row.get("margins")
        if isinstance(margins, dict):
            negative = [v for v in margins.values() if isinstance(v, (int, float)) and math.isfinite(v) and v < 0]
            if negative:
                rejected.append(dict(phase=phase, candidate=row.get("candidate"), reason=reason,
                                     margins=margins, signed_margin=min(negative)))
    rejected.sort(key=lambda row: -row["signed_margin"])
    return dict(phases=phases, closest_rejected=rejected[:5])


_CENTER_ALIASES = ("tip_to_target_m", "tip_dist_m", "min_tip_to_target_m")
_DISTANCE_DEFINITIONS = {
    "tip_to_target_center_m": "Minimum fingertip link origin to target center distance in meters.",
    "tip_to_surface_gap_m": "Minimum fingertip link origin to oriented target box in meters, zero on or inside.",
    **{key: "alias of tip_to_target_center_m" for key in _CENTER_ALIASES},
}


def embodiment_morphology_summary(embodiment) -> dict:
    """Use zero joints clipped to limits for home and world axes for orientation.

    The palm normal is local +Z. Opposition runs from the most isolated home
    tip toward the others. Aperture samples home and both hand limit poses.
    """
    emb = embodiment_from_dict(embodiment) if isinstance(embodiment, dict) else embodiment
    tree = kinematic_tree_from_embodiment(emb)
    low, high = np.asarray(emb.joint_limits_rad).T
    home = np.zeros_like(low).clip(low, high)
    rows = np.stack([home, low, high])
    rows[:, :emb.arm_dof] = home[:emb.arm_dof]
    frames = trajectory_link_frames(emb, tree, rows)
    palm = frames[emb.palm_link][0]
    axis = np.zeros(3)
    aperture = 0.
    if len(emb.fingertip_links) > 1:
        tips = np.stack([frames[name][:, :3, 3] for name in emb.fingertip_links], axis=1)
        distances = np.linalg.norm(tips[:, :, None] - tips[:, None, :], axis=-1)
        aperture = float(distances.max())
        np.fill_diagonal(distances[0], np.inf)
        thumb = distances[0].min(axis=1).argmax()
        axis = tips[0].mean(axis=0) - tips[0, thumb]
        length = np.linalg.norm(axis)
        if length:
            axis /= length
    return dict(palm_link=emb.palm_link, palm_pos_home_m=palm[:3, 3].tolist(),
                palm_normal_home=palm[:3, 2].tolist(), arm_dof=emb.arm_dof, hand_dof=emb.hand_dof,
                fingertip_links=list(emb.fingertip_links), thumb_opposition_axis=axis.tolist(),
                max_aperture_m=aperture, sphere_count=len(emb.link_collision_spheres))


def _surface_gap(tips, poses, indices, objects):
    nearest = np.full(len(tips), np.inf)
    for index in indices:
        if index >= len(objects) or poses.shape[2] != 7:
            return None
        extent = np.asarray(objects[index].get("bbox_extents_m"), dtype=float)
        pose = poses[:, index].astype(float)
        if (extent.shape != (3,) or not np.isfinite(extent).all() or (extent <= 0).any()
                or not np.isfinite(pose).all() or (np.linalg.norm(pose[:, 3:], axis=1) == 0).any()):
            return None
        rotations = np.stack([quat_wxyz_to_matrix(quat) for quat in pose[:, 3:]])
        local = (tips - pose[:, None, :3]) @ rotations
        gaps = np.linalg.norm((np.abs(local) - extent / 2).clip(min=0), axis=2)
        nearest = np.minimum(nearest, gaps.min(axis=1))
    return nearest


def _trace_kinematics(trace, arrays):
    """First robot palm in world coordinates and nearest tip across all robots and targets."""
    rigs = trace.get("public_rigs") or trace.get("embodiments")
    q, poses = arrays.get("q"), arrays.get("object_poses")
    if not rigs or q is None or q.ndim not in (2, 3) or not len(q):
        return
    targets = None
    if poses is not None and poses.ndim == 3 and len(poses) == len(q) and poses.shape[2] >= 3:
        objects = trace.get("objects_meta", [])
        indices = trace.get("target_indices", [i for i, obj in enumerate(objects) if obj.get("role") == "target"])
        if not objects and "target_indices" not in trace:
            indices = range(poses.shape[1]) if trace.get("task") == "T5" else [0]
        if len(indices) and min(indices) >= 0 and max(indices) < poses.shape[1]:
            targets = poses[:, indices, :3]
    fingertips = []
    offset = 0
    for i, rig in enumerate(rigs):
        if isinstance(rig, dict) and not rig.get("kinematic_joints"):
            return
        emb = embodiment_from_dict(rig) if isinstance(rig, dict) else rig
        width = len(emb.joint_names)
        if not emb.kinematic_joints or (q.ndim == 3 and i >= q.shape[1]):
            return
        rows = q[:, i, :width] if q.ndim == 3 else q[:, offset:offset + width]
        if rows.shape[1] != width or not np.isfinite(rows).all():
            return
        offset += width
        frames = trajectory_link_frames(emb, kinematic_tree_from_embodiment(emb), rows.astype(float))
        if i == 0:
            arrays["palm_pos_m"] = frames[emb.palm_link][:, :3, 3]
        fingertips.extend(frames[tip][:, :3, 3] for tip in emb.fingertip_links)
    if targets is None or not fingertips:
        return
    tips = np.stack(fingertips, axis=1)
    nearest = np.linalg.norm(tips[:, :, None] - targets[:, None], axis=-1).min(axis=(1, 2))
    if np.isfinite(nearest).all():
        arrays["tip_to_target_center_m"] = arrays["tip_to_target_m"] = arrays["tip_dist_m"] = nearest
    gap = _surface_gap(tips, poses, indices, objects)
    if gap is not None:
        arrays["tip_to_surface_gap_m"] = gap


def write_dev_bundle(bundle_dir: Path, *, run_id: str, meta: dict, metrics: dict, diagnostics: dict,
                     verdict_explain: dict, trace: dict | None = None, policy_debug: list[dict] | None = None,
                     artifacts: dict[str, str] | None = None) -> dict:
    trace = trace or {}
    if meta.get("validation") or trace.get("validation"):
        raise ValueError("development episodes only")
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("metrics", metrics), ("diagnostics", diagnostics), ("verdict_explain", verdict_explain)):
        (bundle_dir / f"{name}.json").write_text(_json(data), encoding="utf-8")
    rows = []
    with (bundle_dir / "policy_debug.jsonl").open("wb") as stream:
        source = policy_debug if policy_debug is not None else trace.get("policy_debug")
        for row in (source or [])[:512]:
            line = (_json(row) + "\n").encode()
            stream.write(line)
            rows.append(row)
    arrays = {}
    if trace.get("link_names") is not None:
        names = np.asarray(trace["link_names"])
        if names.ndim == 1 and names.dtype.kind in "US" and names.size:
            arrays["link_names"] = names.astype(str)
    for key, value in trace.items():
        if value is not None and (key in ("q", "q_cmd", "object_poses", "forces", "link_forces", "contact_targets")
                                  or key.endswith("_n") or "force" in key):
            array = _array(value)
            if array.ndim and array.dtype.kind in "fiub":
                arrays[key] = array
    _trace_kinematics(trace, arrays)
    np.savez_compressed(bundle_dir / "trajectory.npz", **arrays)
    checks = verdict_explain.get("checks", [])
    margins = sorted((r for r in checks if r.get("signed_margin") is not None),
                     key=lambda r: (bool(r.get("advisory")), r.get("passed") is not False, abs(r["signed_margin"])))
    summary = dict(run_id=run_id, bundle_dir=os.path.relpath(bundle_dir), success=metrics.get("success"),
                   steps=metrics.get("steps"), failures=metrics.get("failures", []),
                   failure_stage=diagnostics.get("failure_stage"), top_margins=[], plan_funnel_summary={},
                   distance_definitions=_DISTANCE_DEFINITIONS.copy(), artifacts={},
                   provenance={k: meta[k] for k in ("task", "hand", "engine", "seed", "validation")
                               if k in meta})
    if len(json.dumps(summary)) > 1800:
        summary.update(provenance={}, failures=summary["failures"][:3])
        if len(json.dumps(summary)) > 1800:
            raise ValueError("oversized bundle identifiers")
    for name, entries in (
        ("top_margins", [(None, {k: row.get(k) for k in ("check", "signed_margin", "units", "tick")}
                         | ({"advisory": True} if row.get("advisory") else {}))
                         for row in margins[:4]]),
        ("plan_funnel_summary", summarize_plan_funnel(rows)["phases"].items()),
        ("artifacts", (artifacts or {}).items()),
    ):
        for key, value in entries:
            dest = summary[name]
            updated = dest + [value] if isinstance(dest, list) else {**dest, key: value}
            if len(json.dumps({**summary, name: updated})) <= 1800:
                summary[name] = updated
    return summary


def _active_contacts(names, vectors):
    magnitudes = np.linalg.norm(vectors, axis=1)
    active = np.flatnonzero(np.isfinite(magnitudes) & (magnitudes > .05))
    return [dict(link=str(names[i]), force_xyz_n=vectors[i].tolist(), force_n=float(magnitudes[i]))
            for i in active[np.argsort(-magnitudes[active], kind="stable")]]


def read_trace_slice(bundle_dir: Path, *, fields: list[str] | None = None, ticks: list[int] | None = None,
                     tick_range: list[int] | None = None, stride: int = 1, max_rows: int = 128,
                     phase: str | None = None) -> dict:
    if type(stride) is not int or stride < 1 or type(max_rows) is not int or max_rows < 1:
        raise ValueError("positive stride and max_rows required")
    if phase is not None and not isinstance(phase, str):
        raise ValueError("phase must be a string")
    if ticks is not None and tick_range is not None:
        raise ValueError("choose ticks or tick_range")
    if tick_range is not None and (len(tick_range) != 2 or tick_range[0] > tick_range[1]):
        raise ValueError("expected [start, stop)")
    if any(type(t) is not int or t < 0 for t in (ticks or tick_range or [])):
        raise ValueError("invalid tick")
    limit = min(128, max_rows)
    root = Path(bundle_dir)
    result = dict(distance_definitions=_DISTANCE_DEFINITIONS.copy())
    requested = list(dict.fromkeys(fields or ["q", "object_poses"]))

    if "distance_definitions" in requested:
        requested.remove("distance_definitions")

    def select(n, count=limit):
        if ticks is not None:
            return list(islice((t for t in ticks if t < n), 0, count * stride, stride))
        start, stop = tick_range or (0, n)
        return list(range(start, min(n, stop), stride)[:count])

    for name in ("metrics", "diagnostics", "verdict_explain", "policy_debug"):
        if name not in requested:
            continue
        requested.remove(name)
        if name == "policy_debug":
            with (root / "policy_debug.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in islice(stream, 512)]
            if phase is not None:
                rows = [row for row in rows if isinstance(row, dict) and row.get("phase") == phase]
            result[name] = [rows[i] for i in select(len(rows), min(512, max(max_rows, 128)))]
        else:
            data = json.loads((root / f"{name}.json").read_text())
            result[name] = {k: v[:limit] if isinstance(v, list) else v for k, v in data.items()}
    if requested:
        with np.load(root / "trajectory.npz", allow_pickle=False) as archive:
            contacts = "active_link_contacts"
            contact_count = 0
            if "link_names" in requested and "link_names" in archive.files:
                result["link_names"] = archive["link_names"].astype(str).tolist()
                requested.remove("link_names")
            if contacts in requested and {"link_names", "link_forces_n"} <= set(archive.files):
                names = archive["link_names"].astype(str)
                forces = archive["link_forces_n"]
                if names.ndim == 1 and forces.ndim == 3 and forces.shape[1:] == (len(names), 3):
                    requested.remove(contacts)
                    contact_count = len(forces)
            center = "tip_to_target_center_m"
            source = center if center in archive.files else "tip_to_target_m"
            keys = {k: source if k == center or k in _CENTER_ALIASES else k for k in requested}
            missing = [key for key, source in keys.items() if source not in archive.files]
            arrays = {key: archive[source] for key, source in keys.items() if key not in missing}
            indices = select(max([contact_count, *(len(a) for a in arrays.values())]))
            result["rows"] = [dict(tick=t, **{k: a[t].tolist() for k, a in arrays.items() if t < len(a)})
                              for t in indices]
            if contact_count:
                for row in result["rows"]:
                    if row["tick"] < contact_count:
                        row[contacts] = _active_contacts(names, forces[row["tick"]])
            result["ticks"] = indices
            result["unavailable"] = missing
    return result


def _pc0_sensor(scene, snapshot, seed):
    import capture
    import trimesh

    meta = scene.task_metadata
    if meta.get("scene_type") == "deep_box":
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [*IN_BOX_VARIANTS[meta["variant"]].center_xy_m, scene.table_height_m + .7]
        cameras, selected = [capture.Camera(0, pose)], 0
    elif meta.get("scene_type") == "shelf":
        from in_cabinet import sample_cameras

        cameras, selected = sample_cameras(seed)
    else:
        cameras, selected = capture.sample_cameras(seed)
    world = capture.EmbreeScene()
    buffers, geometry, targets, visible = [], [], [], []

    def add(mesh, target=False, keep=True):
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
        buffers.append((vertices, faces))
        geometry.append(capture.TriangleMesh(world, vertices, faces))
        targets.append(target)
        visible.append(keep)

    low, high = np.asarray(capture.SURFACE)
    center = [*((low + high) / 2), scene.table_height_m - .01]
    add(trimesh.creation.box([*(high - low), .02]).apply_translation(center))
    for panel in meta.get("confined_fixtures", ()):
        add(trimesh.creation.box(panel["size_m"]).apply_translation(panel["center_m"]))
    for i, (obj, pose) in enumerate(zip(scene.objects, snapshot.object_poses, strict=True)):
        mesh = trimesh.convex.convex_hull(np.asarray(obj["vertices_local_m"]))
        add(mesh.apply_transform(rig_geometry.pose_to_matrix(pose)), i in scene.target_indices)
    if getattr(scene, "robot_paths", None):
        for i, q in enumerate(snapshot.q_robots):
            for mesh in capture.robot_meshes(scene, q, i)[0].values():
                add(mesh, keep=False)
    depth = SimpleNamespace(scene=world, target_geometry=np.array(targets), keep_geometry=np.array(visible),
                            palette=[(128, 128, 128)] * len(geometry))
    for offset in range(len(cameras)):
        camera = cameras[(selected + offset) % len(cameras)]
        frame = capture.DepthScene.capture(depth, camera)
        if len(frame.target_xyz) or meta.get("scene_type") != "deep_box":
            break
    sensor = frame.sensor()
    if meta.get("scene_type") == "deep_box":
        return replace(sensor, camera_id="dev_overhead")
    return sensor


def camera_scene(case) -> dict:
    from cap_sandbox_train import CODING, TRACK, TrainCompiler
    from dg_contracts import to_json_dict

    if case.validation:
        raise ValueError("development episodes only")
    scene = TrainCompiler(case).compile_episode(TaskId(case.task), case.partition, case.seed, TRACK, CODING)
    projector = TrackProjector()
    spec = projector.bind_episode(scene, case.seed)
    frame = projector.project(scene, DeterministicCpuSimBackend().cold_reset(scene), 0, scene.budget)
    return dict(scene_type=scene.task_metadata.get("scene_type"), hz=spec.control_hz,
                table_height_m=spec.table_height_m, extraction_aabb_m=spec.extraction_aabb_m,
                extraction_min_z_m=spec.extraction_min_z_m, initial_q=scene.initial_robot_q,
                fixtures=[to_json_dict(f) for f in spec.fixtures],
                embodiments=[to_json_dict(e) for e in spec.embodiments],
                objects=[to_json_dict(o) for o in frame.objects])


def _settled_geometry(spec, frame) -> dict:
    masses = {handle: mass for sensor in frame.sensors if sensor.camera_id == "g1_physics"
              for handle, mass in sensor.mass_kg.items()}

    def geometry(obj, *, fixture=False):
        item = dict(handle_id=obj.handle_id, role=obj.role, pose_world=obj.pose_world.to_tuple(),
                    bbox_extents_m=obj.bbox_extents_m, vertex_count=len(obj.vertices_local_m or ()))
        if not fixture:
            points = np.asarray(obj.vertices_local_m, dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
                raise ValueError("missing G1 geometry")
            bounds = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
            item.update(vertices_local_m=points.tolist(), bounds_local_m=bounds,
                        bbox_extents_m=np.ptp(points, axis=0).tolist(), mass_kg=masses.get(obj.handle_id))
        return item

    return dict(pose_stage="settled_g1_reset", pose_stage_note="Initial G1 observation after router reset.",
                table_height_m=spec.table_height_m, extraction_aabb_m=spec.extraction_aabb_m,
                extraction_min_z_m=spec.extraction_min_z_m, fixtures=[geometry(f, fixture=True) for f in spec.fixtures],
                objects=[geometry(o) for o in frame.objects])


def _hydrate_from_runs(case, runs: dict | None) -> dict | None:
    if not runs or case.validation or case.partition != "train":
        return None
    try:
        from isaac_rpc_bridge import compute_server_compatibility_info

        expected_recipe = str(compute_server_compatibility_info().get("scene_recipe_digest") or "")
    except Exception:
        expected_recipe = ""
    live_rev = os.environ.get("DG_SOURCE_REV", "").strip()
    for entry in reversed(list(runs.values())):
        if not isinstance(entry, tuple) or len(entry) < 6:
            continue
        trace_path, run_case = entry[4], entry[5]
        if not trace_path or run_case != case:
            continue
        try:
            trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
            if trace.get("validation") is not False or trace.get("task") != case.task or trace.get("seed") != case.seed:
                continue
            trace_recipe = str(trace.get("scene_recipe_digest") or "")
            if expected_recipe and trace_recipe and trace_recipe != expected_recipe:
                continue
            if live_rev and expected_recipe and not trace_recipe:
                continue
            if trace.get("hand") != case.hand or trace.get("engine") != case.engine:
                continue
            objects_meta = trace.get("objects_meta")
            raw_poses = trace.get("object_poses")
            if not isinstance(objects_meta, list) or not objects_meta or raw_poses is None:
                continue
            poses = _array(raw_poses)
            if poses.ndim != 3 or len(poses) < 1 or poses.shape[1] < len(objects_meta) or poses.shape[2] != 7:
                continue
            hydrated = []
            for idx, meta in enumerate(objects_meta):
                if not isinstance(meta, dict):
                    raise ValueError("invalid object metadata")
                points = np.asarray(meta.get("vertices_local_m") or (), dtype=float)
                pose = poses[0, idx].astype(float)
                if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                        or not np.isfinite(points).all() or not np.isfinite(pose).all()):
                    raise ValueError("incomplete object vertices")
                bounds = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
                hydrated.append(dict(
                    handle_id=meta.get("handle_id", f"object_{idx}"),
                    role=meta.get("role", "target" if idx in (trace.get("target_indices") or [0]) else "distractor"),
                    pose_world=pose.tolist(),
                    bbox_extents_m=np.ptp(points, axis=0).tolist(),
                    vertex_count=len(points),
                    vertices_local_m=points.tolist(),
                    bounds_local_m=bounds,
                    mass_kg=meta.get("mass_kg"),
                ))
            return dict(
                pose_stage="hydrated_from_dev_replay_trace",
                pose_stage_note="Initial G1 settled geometry hydrated from prior train dev replay trace.",
                objects=hydrated,
            )
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def _settled_pc0(case, preview: dict, out_dir: Path | None) -> dict | None:
    if case.validation or preview.get("pose_stage") not in ("settled_g1_reset", "hydrated_from_dev_replay_trace"):
        return None
    objects = preview.get("objects") or ()
    if not objects or not all(isinstance(o, dict) and o.get("vertices_local_m") and o.get("pose_world") for o in objects):
        return None
    try:
        from dg_contracts import Pose7D

        target_indices = tuple(i for i, obj in enumerate(objects) if obj.get("role") == "target") or (0,)
        fixtures = []
        for fix in preview.get("fixtures") or ():
            ext = fix.get("bbox_extents_m")
            pw = fix.get("pose_world")
            if ext and pw and len(ext) == 3 and len(pw) >= 3:
                fixtures.append(dict(size_m=list(ext), center_m=list(pw[:3])))
        meta = dict(scene_type=preview.get("scene_type", "tabletop"), confined_fixtures=fixtures)
        if meta["scene_type"] == "deep_box":
            min_z = preview.get("extraction_min_z_m")
            variant = next((k for k, v in IN_BOX_VARIANTS.items()
                            if min_z is not None and math.isclose(v.min_extract_z_m, min_z)), "box_standard")
            meta["variant"] = variant
        scene_proxy = SimpleNamespace(
            task_metadata=meta,
            table_height_m=float(preview.get("table_height_m", 0.0)),
            objects=[dict(vertices_local_m=obj["vertices_local_m"]) for obj in objects],
            target_indices=target_indices,
            robot_paths=(),
        )
        poses = tuple(Pose7D.from_sequence(obj["pose_world"]) for obj in objects)
        snap_proxy = SimpleNamespace(object_poses=poses, q_robots=())
        sensor = _pc0_sensor(scene_proxy, snap_proxy, case.seed)
        target = np.frombuffer(sensor.target_xyz_f32le, dtype="<f4").reshape(-1, 3)
        env = np.frombuffer(sensor.environment_xyz_f32le, dtype="<f4").reshape(-1, 3)
        path = None
        if out_dir is not None:
            path = Path(out_dir) / "pc0_points.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, target_xyz=target, environment_xyz=env)
        return dict(camera_id=sensor.camera_id, shape=sensor.shape, target_points_n=len(target),
                    env_points_n=len(env), target_extents_m=np.ptp(target, axis=0).tolist() if len(target) else None,
                    npz_path=str(path) if path else None, geometry="settled_g1_convex_hulls")
    except Exception:
        return None


def router_scene_preview(case, preview: dict, router, directory: Path, tenant: str, *, runs: dict | None = None,
                         include_pc0: bool = False) -> dict:
    """Read only the public G1 reset, using a lease independent of open interactive sessions."""
    if (case.validation or case.partition != "train" or case.track != "G1"
            or preview.get("pose_stage") not in ("control_host_catalog_bbox_preview", "catalog_box_preview", "pre_settle_cpu_reset")):
        return preview
    from cap_sandbox_train import wiring

    cache = directory / "settled_g1.json"
    identity = wiring.scene_identity(case)
    upgraded = None
    try:
        cached = json.loads(cache.read_text())
        if cached["case"] == identity:
            upgraded = dict(preview, **cached["geometry"])
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if upgraded is None and (hydrated := _hydrate_from_runs(case, runs)):
        upgraded = dict(preview, **hydrated)
    if upgraded is None and router is not None and case.engine == "isaac":
        spec, frame = wiring.read_training_reset(router, case, tenant, observe=True)
        geometry = _settled_geometry(spec, frame)
        body = _json(dict(case=identity, geometry=geometry))
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                staged = Path(temp) / cache.name
                staged.write_text(body)
                staged.replace(cache)
        except OSError:
            pass
        upgraded = dict(preview, **json.loads(body)["geometry"])
    if upgraded is None:
        return preview
    if include_pc0 and (pc0 := _settled_pc0(case, upgraded, directory)):
        upgraded["pc0"] = pc0
    return upgraded


def inspect_dev_scene(case, *, include_pc0: bool = True, out_dir: Path | None = None) -> dict:
    if case.validation:
        raise ValueError("development episodes only")
    from cap_sandbox_train import CODING, TRACK, TrainCompiler, _installation, _rig_fields, wiring
    from dg_contracts import InvalidContractError, Pose7D
    from dg_records import SimStateSnapshot

    try:
        scene = TrainCompiler(case).compile_episode(TaskId(case.task), case.partition, case.seed, TRACK, CODING)
    except FileNotFoundError:
        if case.fixture or case.partition != "train":
            raise
        scene = wiring.catalog_preview(case, CODING)
        if os.environ.get("AG_ROBOTS_ROOT"):
            scene = replace(scene, **_rig_fields(_installation(case), scene.task_metadata, task=case.task))
        pose_stage = "control_host_catalog_bbox_preview"
        note = ("Object URDFs reside on GPU workers; bbox preview shown. Use dev_env_open + dev_env_observe "
                "or dev_replay for exact GPU mesh vertices and settled poses.")
    else:
        pose_stage = "pre_settle_cpu_reset"
        note = ("CPU reset poses precede Isaac Sim drop settling; use dev_env_observe or dev_replay tick 0 "
                "for settled poses.")
    try:
        snapshot = DeterministicCpuSimBackend().cold_reset(scene)
    except InvalidContractError:
        if pose_stage != "control_host_catalog_bbox_preview":
            raise
        zeros = tuple((0.0,) * len(q) for q in scene.initial_robot_q)
        snapshot = SimStateSnapshot(
            tick=0,
            sim_time_s=0.0,
            q_robots=tuple(tuple(float(v) for v in q) for q in scene.initial_robot_q),
            qd_robots=zeros,
            tau_robots=zeros,
            object_poses=tuple(Pose7D.from_sequence(obj["spawn_pose"]) for obj in scene.objects),
            link_forces_n=(),
            link_names=(),
        )
    projector = TrackProjector()
    spec = projector.bind_episode(scene, case.seed)
    frame = projector.project(scene, snapshot, 0, scene.budget)

    def geometry(obj):
        return dict(handle_id=obj.handle_id, role=obj.role, bbox_extents_m=obj.bbox_extents_m,
                    pose_world=obj.pose_world.to_tuple(), vertex_count=len(obj.vertices_local_m or ()))

    result = dict(task=case.task, hand=case.hand, seed=case.seed,
                  scene_type=scene.task_metadata.get("scene_type", "tabletop"),
                  pose_stage=pose_stage, pose_stage_note=note,
                  table_height_m=spec.table_height_m, fixtures=[geometry(f) for f in spec.fixtures],
                  extraction_aabb_m=spec.extraction_aabb_m, extraction_min_z_m=spec.extraction_min_z_m,
                  embodiments=[dict(side=e.side, arm_dof=e.arm_dof, hand_dof=e.hand_dof, home_q=q,
                                     palm_link=e.palm_link, fingertip_count=len(e.fingertip_links))
                               for e, q in zip(spec.embodiments, scene.initial_robot_q, strict=True)],
                  objects=[geometry(o) for o in frame.objects])
    if pose_stage == "control_host_catalog_bbox_preview" and not os.environ.get("AG_ROBOTS_ROOT"):
        from dg_contracts import to_json_dict

        result["public_rigs"] = [to_json_dict(e) for e in spec.embodiments]
    if include_pc0:
        pc_scene = replace(scene, track=ObservationTrack.PC0)
        projector.bind_episode(pc_scene, case.seed)
        try:
            camera = _pc0_sensor(pc_scene, snapshot, case.seed)
        except ModuleNotFoundError:
            result["pc0"] = dict(available=False, reason=(
                "embreex unavailable on control host; use G1 vertices_local_m via dev_env_observe or dev_replay"))
            return result
        reset = replace(snapshot, sensor_frames=(camera,))
        sensor, = projector.project(pc_scene, reset, 0, scene.budget).sensors
        target = np.frombuffer(sensor.target_xyz_f32le, dtype="<f4").reshape(-1, 3)
        env = np.frombuffer(sensor.environment_xyz_f32le, dtype="<f4").reshape(-1, 3)
        path = None
        if out_dir is not None:
            path = Path(out_dir) / "pc0_points.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, target_xyz=target, environment_xyz=env)
        result["pc0"] = dict(camera_id=sensor.camera_id, shape=sensor.shape, target_points_n=len(target),
                             env_points_n=len(env), target_extents_m=np.ptp(target, axis=0).tolist() if len(target) else None,
                             npz_path=str(path) if path else None, geometry="cpu_reset_convex_hulls")
    return result


def run_scene_inspector(dev, case, hand, include_pc0: bool = True) -> dict:
    import secrets
    from cap_sandbox_train import _installation, to_json_dict

    directory = dev.output / "scenes" / case.hand / str(case.seed)
    with dev._state_lock:
        runs_snapshot = dict(dev.runs)
    with dev._env_lock:
        data = inspect_dev_scene(case, include_pc0=include_pc0, out_dir=directory)
        data = router_scene_preview(case, data, dev.router, directory, f"{case.task}:{dev.output.name}",
                                    runs=runs_snapshot, include_pc0=include_pc0)
        hands = dev.train_hands if hand is None else (case.hand,)
        by_hand = {}
        for name in hands:
            current = replace(case, hand=name)
            if os.environ.get("AG_ROBOTS_ROOT"):
                installed = _installation(current)
                rigs = [to_json_dict(e) for e in installed.embodiments]
                homes = installed.homes
                if data.get("scene_type") in ("deep_box", "shelf"):
                    info = data if name == case.hand else inspect_dev_scene(current, include_pc0=False)
                    homes = [e["home_q"] for e in info["embodiments"]]
            elif "public_rigs" in data:
                rigs = data["public_rigs"]
                homes = [e["home_q"] for e in data["embodiments"]]
            else:
                scene = camera_scene(current)
                rigs, homes = scene["embodiments"], scene["initial_q"]
            summaries = [dict(side=rig["side"], arm_dof=rig["arm_dof"], hand_dof=rig["hand_dof"],
                              home_q=home, palm_link=rig["palm_link"], fingertip_links=rig["fingertip_links"],
                              fingertip_count=len(rig["fingertip_links"]),
                              sphere_count=len(rig.get("link_collision_spheres", ())),
                              kinematic_joints_count=len(rig.get("kinematic_joints", ())))
                         for home, rig in zip(homes, rigs, strict=True)]
            by_hand[name] = dict(public_rigs=rigs, embodiments=summaries)
        data.update(by_hand[case.hand])
        if len(hands) > 1:
            data["by_hand"] = by_hand
        if include_pc0 and isinstance(data.get("pc0"), dict) and data["pc0"].get("npz_path"):
            pc = directory / "pc0_points.npz"
            path = dev._publish(pc, "debug_visuals", secrets.token_hex(8) + ".npz")
            data["pc0"]["npz_path"] = data["pc0_path"] = path
        return data


def _rules(task, context):
    if task in ("T5", "T6"):
        return tabletop_task_rules(TaskId(task), cardinality=2 if task == "T5" else 1).metadata
    if task == "T7":
        variant = context.get("variant")
        minimum = context.get("min_extract_z_m", context.get("extraction_min_z_m"))
        if variant not in IN_BOX_VARIANTS and minimum is not None:
            variant = next((k for k, v in IN_BOX_VARIANTS.items() if math.isclose(v.min_extract_z_m, minimum)), None)
        if variant in IN_BOX_VARIANTS:
            return in_box_task_rules(variant).metadata
        if context.get("scene_type") in ("shelf", "in_cabinet"):
            return in_cabinet_task_rules(context.get("cabinet_variant", "cabinet_standard")).metadata
    meta = default_task_metadata(False)
    if task == "T4":
        meta.update(min_lift_m=.08, min_clearance_m=.06)
    return meta


def _safety_curves(data, hz, scene, record):
    curves = {}

    def maximum(key, values, offset=0):
        if values.size:
            curves[key] = (float(values.max()), offset + int(values.argmax() // np.prod(values.shape[1:])))

    def filtered(key, values, ticks, reduce):
        if len(values) >= ticks:
            windows = np.lib.stride_tricks.sliding_window_view(values, ticks, axis=0)
            maximum(key, reduce(windows, axis=-1), ticks - 1)
        elif values.size:
            curves[key] = (0., None)

    for name, channel in (("arm_contact", "arm_contact_n"), ("table_contact", "robot_table_contact_n"),
                          ("hand_impact", "hand_net_force_n"), ("hand_crush", "hand_scalar_force_n")):
        values = _array(data.get(channel))
        if not values.ndim or not values.size:
            continue
        maximum(f"max_{name}_peak_n", values)
        if name in ("hand_impact", "arm_contact"):
            medians = judge._median_curve(values, judge._ROBOT_FORCE_MEDIAN_TICKS)
            peak = float(medians.max())
            if peak > curves.get("max_robot_force_n", (-1., None))[0]:
                maximum("max_robot_force_n", medians, len(values) - len(medians))
        if name == "arm_contact":
            filtered("max_arm_contact_n", values, judge._CONSECUTIVE_TICKS, np.min)
        else:
            filtered(f"max_{name}_n", values, judge._MEDIAN_TICKS, np.median)
        if name == "hand_impact":
            filtered("max_hand_impact_impulse_ns", values, min(len(values), judge._IMPULSE_TICKS),
                     lambda a, axis: a.sum(axis=axis) / hz)
    q = _array(getattr(record, "q", data.get("q")))
    embodiments = getattr(scene, "embodiments", data.get("embodiments", []))
    dofs = data.get("robot_arm_dofs")
    if dofs is None:
        dofs = [e["arm_dof"] if isinstance(e, dict) else e.arm_dof for e in embodiments]
    if q.ndim not in (2, 3) or not q.size or not len(dofs):
        return curves
    names = getattr(record, "robot_joint_names", ())
    widths = [len(row) for row in names] or [q.shape[-1]] * len(dofs)
    if q.ndim == 3:
        q = np.concatenate([q[:, i, :w] for i, w in enumerate(widths)], axis=1)
    mask = np.concatenate([np.arange(w) < n for w, n in zip(widths, dofs)])
    if len(mask) != q.shape[1]:
        return curves
    speed = np.diff(q.astype(float), axis=0, prepend=q[:1]) * hz
    for part, cols in (("arm", mask), ("hand", ~mask)):
        maximum(f"max_meas_{part}_vel_peak_rad_s", abs(speed[:, cols]))
        filtered(f"max_meas_{part}_vel_rad_s", abs(speed[:, cols]), judge._CONSECUTIVE_TICKS, np.min)
    accel = np.diff(speed[:, mask], axis=0) * hz
    maximum("max_meas_arm_accel_peak_rad_s2", abs(accel), 1)
    if len(accel) >= judge._ACCELERATION_TICKS:
        windows = np.lib.stride_tricks.sliding_window_view(accel, judge._ACCELERATION_TICKS, axis=0)
        sustained = np.maximum(windows.min(axis=-1), -windows.max(axis=-1)).clip(min=0)
        maximum("max_meas_arm_accel_rad_s2", sustained, judge._ACCELERATION_TICKS)
    cmd = _array(data.get("q_cmd"))
    if cmd.ndim < 2 and getattr(record, "actions_applied", ()):
        from cap_diagnostics import _commands

        cmd = _commands(record, q.astype(float), hz)[1]
    if cmd.ndim >= 2 and cmd.size and cmd.size // len(cmd) == len(mask):
        cmd = cmd.reshape(len(cmd), -1).astype(float)
        if len(cmd) == len(q):
            cmd = cmd[1:]
        cmd = np.concatenate((q[:1], cmd[np.isfinite(cmd).all(axis=1)]))
        for unit in ("vel_rad_s", "accel_rad_s2", "jerk_rad_s3"):
            cmd = np.diff(cmd, axis=0, prepend=cmd[:1]) * hz
            for part, cols in (("arm", mask), ("hand", ~mask)):
                maximum(f"max_cmd_{part}_{unit}", abs(cmd[:, cols]))
        if len(cmd) > 1 and mask.any():
            curves["max_rms_cmd_arm_jerk_rad_s3"] = (float(np.sqrt((cmd[1:, mask]**2).mean(axis=0)).max()), None)
    return curves


def _support(data, n, window):
    direct = _array(data.get("t5_body_hand_contact_n"))
    if direct.ndim != 2 or len(direct) < window or direct.shape[1] < n:
        return None
    supported = direct[-window:, :n].astype(float)
    if n > 2 and "t5_pair_contact_n" in data:
        pairs = _array(data["t5_pair_contact_n"])
        if pairs.ndim != 3 or len(pairs) < window or min(pairs.shape[1:]) < n:
            return None
        pairs = pairs[-window:, :n, :n]
        edges = np.maximum(pairs, pairs.transpose(0, 2, 1))
        for _ in range(n - 1):
            via = np.minimum(supported[:, :, None], edges).max(axis=1)
            supported = np.maximum(supported, via)
    return supported if np.isfinite(supported).all() else None


def _contact_floor_tick(values: np.ndarray) -> int:
    # INVARIANT: 90% coverage allows the lowest tenth of samples to drop out, but every five ticks need a contact.
    allowed = len(values) // 10
    floor = np.partition(values, allowed)[allowed]
    if len(values) >= 5:
        windows = np.lib.stride_tricks.sliding_window_view(values, 5)
        floor = min(floor, windows.max(axis=1).min())
    return int(np.argmax(values == floor))


def _contact_curves(record, data, n):
    names = [name.lower() for name in getattr(record, "link_names", data.get("link_names", ()))]
    forces = _array(getattr(record, "link_forces_n", data.get("link_forces_n")))
    curves = {}
    if not names or forces.shape != (n, len(names), 3):
        return curves
    fixtures = [i for i, name in enumerate(names) if name.startswith("/world/fixture/")]
    target_support = [i for i, name in enumerate(names) if name == "/world/targetsupport/fixture"]
    tables = [i for i, name in enumerate(names) if name == "table" or name.endswith("/table") or "/table/" in name]
    supports = tables + (target_support or fixtures)
    tokens = ("hand", "palm", "thumb", "index", "mid", "ring", "pinky", "finger", "tip",
              "proximal", "distal", "knuckle", "metacarpal", "thbase", "thhub")
    other = [i for i in range(len(names)) if i not in supports and i not in fixtures]
    hands = [i for i in other if any(token in names[i] for token in tokens)] or other
    magnitudes = np.linalg.norm(forces, axis=2)
    if supports:
        curves["external_support"] = magnitudes[:, supports].sum(axis=1)
    if fixtures:
        curves["fixture"] = magnitudes[:, fixtures].sum(axis=1)
    if hands:
        curves["contact"] = magnitudes[:, hands].max(axis=1)
    for side in ("left", "right"):
        links = [i for i in hands if names[i].startswith(side) or f"/{side}/" in names[i] or f"{side}_" in names[i]]
        if links:
            curves[side + "_contact"] = magnitudes[:, links].max(axis=1)
            curves[side + "_support"] = forces[:, links, 2].sum(axis=1)
    return curves


def explain_verdict(*, task: str, metrics: dict, diagnostics: dict | None = None,
                    trace: dict | None = None, scene: Any = None, record: Any = None) -> dict:
    trace = trace or {}
    diagnostics = diagnostics or {}
    if trace.get("validation") or any(getattr(item, "split_name", None) == "sealed-test" for item in (record, scene)):
        raise ValueError("development episodes only")
    if isinstance(record, TrustedEpisodeRecord):
        verdict = EpisodeJudge().evaluate(record)
        metrics = {"success": verdict.success, **metrics, **verdict.metrics, "failures": list(metrics.get("failures", verdict.failed_checks))}
    failures = metrics.get("failures", [])
    metadata = {**trace.get("task_metadata", {}), **getattr(scene, "task_metadata", {}),
                **getattr(record, "task_metadata", {})}
    context = {**trace, **metadata}
    data = {**_rules(task, {**diagnostics, **context}), **context}
    safety = metadata if judge._safety_limits(metadata) else data
    infer_limits = record is None and task in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")
    if not infer_limits and "max_robot_force_n" not in context:
        safety = {k: v for k, v in safety.items() if k != "max_robot_force_n"}
    poses = _array(getattr(record, "object_poses", trace.get("object_poses")))
    has_poses = poses.ndim == 3 and poses.shape[2] >= 3 and len(poses) > 0
    objects = trace.get("objects_meta", diagnostics.get("initial_objects", []))
    targets = list(getattr(record, "target_indices", getattr(scene, "target_indices",
                   trace.get("target_indices", [i for i, o in enumerate(objects) if o.get("role") == "target"]))))
    if not targets and has_poses and not objects:
        targets = list(range(poses.shape[1])) if task == "T5" else [0]
    hz = float(getattr(record, "hz", getattr(scene, "hz", trace.get("hz", 120))))
    hold_s = getattr(record, "hold_s", getattr(scene, "hold_s", trace.get("hold_s", 1.)))
    window = int(metrics.get("hold_frames", metrics.get("required_frames", math.ceil(hz * hold_s) + 1)))
    n = len(poses) if has_poses else metrics["steps"] + 1 if "steps" in metrics else None
    if n is None and getattr(record, "q", None) is not None:
        n = len(record.q)
    start = n - window if n is not None and n >= window else None
    hold = [start, n - 1] if start is not None else None
    full = [0, n - 1] if n else None
    checks = []
    advisory = {"clearance", "tilt", "load_share", "left_no_support", "right_no_support", "penetration",
                "shelf_collision", "wall_jamming", "protected_disturbed", "forbidden_displacement",
                "arm_collision", "table_collision", "hard_impact", "jerky_motion",
                "excessive_acceleration", "excessive_velocity"}

    def add(check, quantity, actual, units, low=None, high=None, *, tick=None, span=hold,
            source="judge_computed", strict=False, tolerance=0.):
        if actual is None or not math.isfinite(actual):
            actual, margin, passed, source = None, None, None, "unavailable"
        else:
            actual = float(actual)
            margin = min(actual - low if low is not None else math.inf,
                         high - actual if high is not None else math.inf)
            passed = bool(margin > tolerance if strict else margin >= -tolerance)
        checks.append(dict(check=check, passed=passed, quantity=quantity, actual=actual,
                           advisory=check in advisory and check not in failures,
                           required_min=low, required_max=high, signed_margin=margin,
                           units=units, window_ticks=span, worst_tick=tick, tick=tick, source=source))

    add("empty_hold", "available_frames", n, "ticks", window, span=full)
    lift = metadata.get("min_lift_m", metadata.get("lift_m", metadata.get("lift_threshold_m", data["min_lift_m"])))
    rise = None
    crossing = worst = None
    minimum = metrics.get("min_lift_m")
    if has_poses and targets:
        rise = poses[:, targets, 2] - poses[0, targets, 2]
        curve = rise.min(axis=1)
        hits = np.flatnonzero(curve > lift)
        crossing = int(hits[0]) if hits.size else None
        if hold:
            worst = start + int(curve[start:].argmin())
            if minimum is None:
                minimum = curve[worst]
    lost = "lost_lift" in failures or (crossing is not None and minimum is not None and minimum <= lift)
    add("lost_lift" if lost else "no_lift", "min_lift_m", minimum, "m", lift, strict=True, tick=worst,
        source="judge_computed" if "min_lift_m" in metrics else "measured")
    if task == "T5":
        count = len(targets) or len(diagnostics.get("per_target", []))
        support = _support(data, count, window) if count else None
        for i in range(count):
            for label, values, lower, units in (
                ("lift", rise[start:, i] if rise is not None and hold else None, lift, "m"),
                ("support", support[:, i] if support is not None else None, .01, "N"),
            ):
                index = None
                if values is not None:
                    index = int(values.argmin()) if label == "lift" else _contact_floor_tick(values)
                tick = start + index if index is not None and hold else None
                add(f"target_{i}_{label}", f"target_{i}_{label}", values[index] if index is not None else None,
                    units, lower, strict=True, tick=tick, source="measured" if label == "lift" else "judge_computed")
        if support is not None and count > 2 and "t5_pair_contact_n" in data:
            weakest = support.min(axis=1)
            index = _contact_floor_tick(weakest)
            add("support_chain", "support_chain_n", weakest[index], "N", .01, strict=True,
                tick=start + index if hold else None)
    lowest = metrics.get("lowest_target_z_m")
    table = getattr(record, "table_height_m", getattr(scene, "table_height_m", trace.get("table_height_m")))
    clearance = metrics.get("min_clearance_m")
    if lowest is None and clearance is not None and table is not None:
        lowest = clearance + table
    vertices = getattr(record, "object_vertices_local", None)
    low_tick = None
    zone = context.get("extraction_box_aabb_m", context.get("extraction_aabb_m",
                       diagnostics.get("extraction_aabb_m", data.get("extraction_box_aabb_m"))))
    estimated = False
    if vertices is None and has_poses and targets:
        geometry = getattr(scene, "objects", objects)
        if len(geometry) == poses.shape[1]:
            if all(o.get("vertices_local_m") is not None for o in geometry):
                vertices = [np.asarray(o["vertices_local_m"]) for o in geometry]
            elif all(o.get("bbox_extents_m") is not None for o in geometry):
                vertices = [np.array(list(product((-.5, .5), repeat=3))) * o["bbox_extents_m"] for o in geometry]
                estimated = True
    source = "geometric_estimate" if estimated else "judge_computed"
    if (vertices is not None and has_poses and targets and hold and poses.shape[2] == 7
            and np.all(np.linalg.norm(poses[start:, targets, 3:], axis=2) > 0)):
        heights = np.stack([poses[start:, i, 2] + (judge._world_z(poses[start:, i, 3:]) @
                            np.asarray(vertices[i]).T).min(axis=1) for i in targets])
        low_tick = start + int(heights.min(axis=0).argmin())
        if lowest is None:
            lowest = heights.min()
        if zone is not None:
            hit = next((t for t in range(start, n) if any(judge._intersects_interior(
                poses[t:t+1, i], vertices[i], np.asarray(zone)) for i in targets)), None)
            add("not_extracted", "intersects_interior", int(hit is not None), "bool", high=0, tick=hit, source=source)
    if clearance is None and lowest is not None and table is not None:
        clearance = lowest - table
    add("clearance", "min_clearance_m", clearance, "m", data["min_clearance_m"], tick=low_tick,
        strict=True, source="judge_computed" if "min_clearance_m" in metrics else source)
    extract = context.get("min_extract_z_m", context.get("extraction_min_z_m",
                          diagnostics.get("extraction_min_z_m", metrics.get("extraction_min_z_m", data.get("min_extract_z_m")))))
    if extract is not None:
        add("not_extracted", "lowest_target_z_m", lowest, "m", extract, tick=low_tick, tolerance=1e-12,
            source="judge_computed" if "lowest_target_z_m" in metrics or "min_clearance_m" in metrics else source)
    if "max_tilt_deg" in data:
        tilt = metrics.get("max_tilt_deg")
        tick = None
        if (has_poses and targets and hold and poses.shape[2] == 7
                and np.all(np.linalg.norm(poses[start:, targets, 3:], axis=2) > 0)):
            vertical = np.stack([judge._world_z(poses[start:, i, 3:])[:, 2] for i in targets])
            tick = start + int(vertical.min(axis=0).argmin())
            if tilt is None:
                tilt = math.degrees(math.acos(float(np.clip(vertical.min(), -1, 1))))
        add("tilt", "max_tilt_deg", tilt, "deg", high=data["max_tilt_deg"], tick=tick,
            strict=True, tolerance=1e-10)
    contacts = _contact_curves(record, data, n)

    def contact_check(label, name, threshold, upper=False):
        values = contacts.get(name)
        tick = value = None
        if values is not None and hold:
            curve = values[start:]
            if upper and len(curve) >= 3:
                curve = judge._median_curve(curve, 3)
            if upper:
                index = int(curve.argmax())
            elif name.endswith("contact"):
                index = _contact_floor_tick(curve)
            else:
                index = int(curve.argmin())
            tick = n - len(curve) + index
            value = curve[index]
        add(label, name + "_n", value, "N", None if upper else threshold, threshold if upper else None,
            tick=tick, source="measured", strict=not upper)

    contact_check("lost_contact" if "lost_contact" in failures else "no_contact", "contact", .01)
    contact_check("external_support", "external_support", .05, upper=True)
    if task == "T6":
        for side in ("left", "right"):
            contact_check(side + "_no_contact", side + "_contact", .01)
            contact_check(side + "_no_support", side + "_support", 0.)
        bounds = data["load_share_ratio_bounds"]
        shares = [metrics.get("min_left_share"), metrics.get("max_left_share")]
        tick = None
        forces = _array(data.get("hand_upward_force_n", getattr(record, "hand_upward_force_n", None)))
        from_links = "left_support" in contacts and "right_support" in contacts
        if from_links:
            forces = np.column_stack((contacts["left_support"], contacts["right_support"]))
        if hold and forces.shape == (n, 2) and (forces[start:].sum(axis=1) > 0).any():
            embs = getattr(scene, "embodiments", trace.get("embodiments", []))
            sides = [e["side"] if isinstance(e, dict) else e.side for e in embs]
            left = sides.index("left") if not from_links and "left" in sides else 0
            total = forces[start:].sum(axis=1)
            positive = np.flatnonzero(total > 0)
            share = forces[start + positive, left] / total[positive]
            tick = start + int(positive[np.minimum(share - bounds[0], bounds[1] - share).argmin()])
            if shares == [None, None]:
                shares = [share.min(), share.max()]
        value = min((s for s in shares if s is not None), key=lambda s: min(s-bounds[0], bounds[1]-s), default=None)
        add("load_share", "left_share", value, "ratio", *bounds, tick=tick)
    penetration_tick = next((source["max_penetration_tick"]
                             for source in (diagnostics, metrics, trace, trace.get("metadata"), metadata)
                             if source and source.get("max_penetration_tick") is not None), None)
    add("penetration", "max_penetration_m", metrics.get("max_penetration_m", getattr(record, "max_penetration_m", None)),
        "m", high=data.get("max_penetration_m", .002), span=full, tick=penetration_tick)
    add("reset_drift", "reset_drift_m", metrics.get("reset_drift_m"), "m",
        high=data.get("max_reset_drift_m", .03), span=[0, 0])
    if "max_fixture_contact_n" in data:
        label = "shelf_collision" if data.get("scene_type") in ("shelf", "in_cabinet") else "wall_jamming"
        fixture = contacts.get("fixture")
        peak = metrics.get("peak_fixture_contact_n", fixture.max() if fixture is not None else None)
        add(label, "peak_fixture_contact_n", peak, "N", high=data["max_fixture_contact_n"], span=full,
            tick=int(fixture.argmax()) if fixture is not None else None)
    if has_poses and targets:
        xyz = poses[:, :, :3]
        delta = xyz - xyz[:1]
        others = set(range(xyz.shape[1])).difference(targets)
        forbidden = ()
        for role, label in (("forbidden", "forbidden_displacement"), ("protected", "protected_disturbed")):
            key = role + "_indices"
            indices = getattr(record, key, getattr(scene, key, trace.get(key,
                              [i for i, o in enumerate(objects) if o.get("role") == role])))
            if role == "forbidden":
                forbidden = indices
            if len(indices):
                distance = np.linalg.norm(delta[:, indices], axis=2).max(axis=1)
                key = f"max_{role}_displacement_m"
                add(label, key, distance.max(), "m", high=data.get(key, .01), span=full, tick=int(distance.argmax()))
        restricted = others if task in ("T1", "T3") else others.intersection(forbidden)
        if restricted and hold:
            extra = delta[start:, sorted(restricted), 2]
            held = extra[:, extra.min(axis=0).argmax()]
            add("extra_pick", "other_lift_m", held.min(), "m", high=lift, tick=start + int(held.argmin()))
    curves = _safety_curves(data, hz, scene, record)
    for key, limit in judge._safety_limits(safety).items():
        metric = key.replace("max_rms_", "rms_").replace("_vel_peak_", "_vel_")
        if key == "max_robot_force_n":
            label, unit, metric = "excessive_robot_force", "N", "sustained_robot_force_n"
        elif key in judge._IMPACT_LIMITS:
            label = ("arm_collision" if "arm_" in key else "table_collision" if "table_" in key else "hard_impact")
            unit = "N s" if key.endswith("_ns") else "N"
            metric = key.replace("max_", "peak_").replace("_peak_n", "_n") if "_peak_" in key or unit == "N s" else None
        else:
            label = "jerky_motion" if "jerk" in key else "excessive_acceleration" if "accel" in key else "excessive_velocity"
            unit = "rad/s" + key.split("_rad_s")[1]
            if key.startswith("max_meas_") and "_vel_rad_s" in key:
                metric = None
        value, tick = curves.get(key, (None, None))
        add(label, key, metrics.get(metric, value), unit, high=limit, tick=tick, span=full, tolerance=judge._TOLERANCE)
    for failure in failures:
        if not any(c["check"] == failure and c["passed"] is False for c in checks):
            unavailable = next((r for r in checks if r["check"] == failure and r["passed"] is None), None)
            if unavailable is None or failure in ("excessive_velocity", "excessive_acceleration", "jerky_motion", "hard_impact"):
                add(failure, failure, None, "", span=None)
                unavailable = checks[-1]
            unavailable["passed"] = False
    return dict(task=task, success=metrics.get("success"), failures=failures, hold_frames=window,
                hold_window_ticks=hold, lift_crossing_tick=crossing, checks=checks)

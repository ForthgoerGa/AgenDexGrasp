"""CPU inspection of development traces. Tip gaps use fingertip positions and oriented object boxes."""

import base64
import io
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy.spatial import ConvexHull, QhullError
except ImportError:
    ConvexHull = None

if __package__:
    from . import render_trace_video as video
else:
    import render_trace_video as video

from dg_contracts import embodiment_from_dict
from dg_primitives import kinematic_tree_from_embodiment, xhand_collision_spheres


_EVENTS = ("first_failure", "closest_approach", "first_contact", "peak_lift", "safety_hotspot", "violation")
_DIRECTIONS = {"front": (-1, 0, 0), "side": (0, -1, 0), "overhead": (0, 0, 1)}
_STAGES = {
    "approach", "reach", "pregrasp", "contact", "grasp", "closure", "close", "lift", "hold",
    "transport", "release", "drop", "safety", "collision", "timeout", "no_contact", "no_lift",
    "safety_violation", "zero_action_planner_reject", "policy_error", "extract", "success",
    "insufficient_lift", "lost_grasp", "forbidden_contact", "protected_contact", "fixture_contact",
}
_RED, _GREEN, _NEUTRAL = (253, 81, 74), (58, 222, 147), (74, 98, 121)
_INK, _WHITE, _CYAN = (13, 23, 35), (237, 244, 252), (91, 216, 255)


def _events(data: dict, n_frames: int) -> dict[str, list[int]]:
    result = {name: [] for name in _EVENTS}
    for source in (data, data.get("keyframes"), data.get("events")):
        if not isinstance(source, dict):
            continue
        for name in _EVENTS:
            for key in (name + "_tick", name + "_ticks", name, name + "s"):
                value = source.get(key)
                for item in value if isinstance(value, (list, tuple)) else (value,):
                    tick = item.get("tick") if isinstance(item, dict) else item
                    if type(tick) is int and 0 <= tick < n_frames:
                        result[name].append(tick)
    return result


def select_diagnostic_ticks(n_frames: int, *, diagnostics: dict | None = None, count: int = 8) -> list[int]:
    """Reserve endpoints and replace the nearest free sample for each event."""
    if n_frames <= 0 or count <= 0:
        return []
    samples = np.linspace(0, n_frames - 1, min(count, n_frames)).round().astype(int).tolist()
    free = set(samples[1:-1])
    chosen = {samples[0], samples[-1]}
    for ticks in _events(diagnostics or {}, n_frames).values():
        for tick in ticks:
            if free and tick not in chosen:
                free.remove(min(free, key=lambda t: (abs(t - tick), t)))
                chosen.add(tick)
    return sorted(chosen | free)


@dataclass
class _Hand:
    palm: np.ndarray
    rotation: np.ndarray
    fingers: np.ndarray
    radii: np.ndarray
    gaps: np.ndarray
    side: str
    links: dict[str, np.ndarray]


@dataclass
class _Frame:
    tick: int
    target: np.ndarray
    extents: np.ndarray
    lift_mm: float
    hands: list[_Hand]
    peak_n: float | None = None

    @property
    def force_caption(self):
        return "" if self.peak_n is None else f"    peak link {self.peak_n:.1f} N"

    @property
    def tip_m(self) -> float:
        return min((float(h.gaps.min()) for h in self.hands if h.gaps.size), default=math.inf)


def _rig_hand(emb, tree, joints, target, rotation, extent):
    order = [emb.joint_names.index(name) for name in tree.active_joint_names]
    frames = tree.link_transforms(joints[order], emb.base_pose_world)
    palm = frames[emb.palm_link]
    parents = {joint.child: joint.parent for joint in emb.kinematic_joints}
    paths = []
    for tip in emb.fingertip_links:
        points = []
        link = tip
        while link != emb.palm_link and link in parents:
            points.append(frames[link][:3, 3])
            link = parents[link]
        if points:
            paths.append(points[::-1])
    width = max(map(len, paths), default=0)
    fingers = np.array([path + [path[-1]] * (width - len(path)) for path in paths])
    gaps = np.empty(0)
    if paths and rotation is not None:
        delta = np.abs((fingers[:, -1] - target) @ rotation) - extent / 2
        gaps = np.linalg.norm(delta.clip(min=0), axis=1)
    return _Hand(palm[:3, 3], palm[:3, :3], fingers, np.zeros(len(paths)), gaps, emb.side,
                 {name.lower(): transform[:3, 3] for name, transform in frames.items()})


def _frame(trace: dict, q: np.ndarray, poses: np.ndarray, index: int, tick: int, rigs=()) -> _Frame:
    pose = poses[tick, index]
    target = pose[:3]
    if not np.isfinite(target).all():
        target = poses[0, index, :3]
        if not np.isfinite(target).all():
            target = np.array([.45, 0., trace.get("table_height_m", 0.)])
    extent = np.asarray(trace["objects_meta"][index]["bbox_extents_m"])
    rotation = video.safe_rot(pose[3:])
    lift_mm = 1000 * float(pose[2] - poses[0, index, 2])
    hands = []
    if rigs and tick < len(q):
        hands = [_rig_hand(emb, tree, q[tick, i], target, rotation, extent) for i, (emb, tree) in enumerate(rigs)]
        return _Frame(tick, target, extent, lift_mm, hands)
    palms = video.arm_palm_poses(trace, q[tick]) if tick < len(q) else []
    for i, palm, rot in palms:
        start = trace["embodiments"][i].get("arm_dof", 7)
        angles = q[tick, i, start:start + 12]
        fingers, radii, gaps = np.empty((0, 6, 3)), np.empty(0), np.empty(0)
        if q.shape[-1] - start == 12 and angles.size == 12 and np.isfinite(angles).all():
            centers, sizes = xhand_collision_spheres(angles)
            fingers = centers[3:].reshape(5, 6, 3) @ rot.T + palm
            radii = sizes[3:].reshape(5, 6)[:, -1]
            if rotation is not None and np.isfinite(pose[:3]).all():
                delta = np.abs((fingers[:, -1] - target) @ rotation) - extent / 2
                gaps = np.linalg.norm(delta.clip(min=0), axis=1)
        hands.append(_Hand(palm, rot, fingers, radii, gaps, trace["embodiments"][i].get("side", "right"), {}))
    return _Frame(tick, target, extent, lift_mm, hands)


def _camera(trace: dict, frames: list[_Frame], view: str, zoom: bool) -> tuple[np.ndarray, np.ndarray, float]:
    direction = _DIRECTIONS.get(view)
    if direction is None:
        confined = trace.get("scene_type") in ("shelf", "deep_box", "cabinet")
        direction = (-0.66 if confined else 0.63, -0.62, 0.50)
    points = []
    for frame in frames:
        points.extend([frame.target - frame.extents / 2, frame.target + frame.extents / 2])
        hands = frame.hands
        if zoom and hands:
            hands = [min(hands, key=lambda h: np.linalg.norm(h.palm - frame.target))]
        for hand in hands:
            points.extend([hand.palm - .04, hand.palm + .04, *hand.fingers.reshape(-1, 3)])
    lower, upper = np.min(points, axis=0), np.max(points, axis=0)
    center = (lower + upper) / 2
    span = max(.18 if zoom else .48, np.linalg.norm(upper - lower) * 1.10)
    eye = center + direction / np.linalg.norm(direction) * max(2., span * 2)
    return eye, center, span


def _box_faces(polys, center, rotation, extent, color, opacity=1.):
    if not (np.isfinite(center).all() and np.isfinite(extent).all()):
        return
    corners = (video.BOX_CORNERS * extent) @ rotation.T + center
    for i, face in enumerate(video.BOX_FACES):
        normal = rotation[:, (2, 1, 0)[i // 2]]
        polys.append((corners[list(face)], video.shade(color, normal), opacity))


def _hull(vertices, cache):
    if ConvexHull is None or vertices is None:
        return None
    try:
        points = _array(vertices)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            return None
        key = points.dtype.str, points.tobytes()
        if key not in cache:
            hull = ConvexHull(points)
            cache[key] = points, hull.simplices, hull.equations
    except (KeyError, TypeError, ValueError, QhullError):
        return None
    return cache[key]


def _mesh_faces(faces, coords, depths, colors, width, height):
    """Rasterize subpixel hull triangles together, retaining their painter depths."""
    if len(coords) > 384:
        x, y = coords[:, :, 0], coords[:, :, 1]
        left = np.ceil(x.min(axis=1) - .5).clip(0, width).astype(int)
        top = np.ceil(y.min(axis=1) - .5).clip(0, height).astype(int)
        widths = np.ceil(x.max(axis=1) - .5).clip(0, width).astype(int) - left
        heights = np.ceil(y.max(axis=1) - .5).clip(0, height).astype(int) - top
        counts = widths * heights
        if counts.sum() < 10 * len(coords):
            index = np.repeat(np.arange(len(coords)), counts)
            offset = np.arange(len(index)) - (np.cumsum(counts) - counts)[index]
            u = left[index] + offset % widths[index]
            v = top[index] + offset // widths[index]
            a, b, c = coords[index].transpose(1, 2, 0)

            def side(p, q):
                return (q[0]-p[0]) * (v+.5-p[1]) - (q[1]-p[1]) * (u+.5-p[0])

            ab, bc, ca = side(a, b), side(b, c), side(c, a)
            inside = ((ab >= 0) & (bc >= 0) & (ca >= 0)) | ((ab <= 0) & (bc <= 0) & (ca <= 0))
            hit = index[inside]
            faces.extend((z, (i, j), tuple(rgb), None) for z, i, j, rgb in zip(
                depths[hit].tolist(), u[inside].tolist(), v[inside].tolist(), colors[hit].tolist()))
            return
    faces.extend((z, xy, tuple(rgb), None) for z, xy, rgb in zip(
        depths.tolist(), coords.reshape(-1, 6).tolist(), colors.tolist()))


def _link_position(hands, name):
    name = name.lower()
    leaf = name.rsplit("/", 1)[-1]
    side = next((s for s in ("left", "right") if s in name), None)
    for hand in hands:
        if side and len(hands) > 1 and hand.side != side:
            continue
        for key in (name, leaf, leaf.removeprefix(hand.side + "_")):
            if key in hand.links:
                return hand.links[key]
        if "palm" in leaf or leaf in ("hand", "wrist", "left_hand", "right_hand"):
            return hand.palm
        if not hand.links:
            for finger, labels in zip(hand.fingers, (("thumb",), ("index",), ("middle", "mid"),
                                                     ("ring",), ("pinky", "little"))):
                if any(label in leaf for label in labels):
                    return finger[1 if "proximal" in leaf else -1]
    return None


def _draw_contacts(draw, trace, frame, project):
    forces = trace.get("link_forces_n")
    names = trace.get("link_names")
    if forces is None or forces.ndim != 3 or names is None or frame.tick >= len(forces):
        return
    vectors = forces[frame.tick]
    if vectors.shape != (len(names), 3):
        return
    for name, vector in zip(names, vectors):
        magnitude = float(np.linalg.norm(vector))
        if not math.isfinite(magnitude):
            continue
        frame.peak_n = max(frame.peak_n or 0., magnitude)
        if magnitude < 1:
            continue
        origin = _link_position(frame.hands, name)
        if origin is None:
            continue
        points, depth = project(np.stack([origin, origin + vector * (.03 / magnitude)]))
        if depth.min() <= .05:
            continue
        color = (255, 95, 42) if magnitude > 50 else (255, 221, 81)
        (x, y), (u, v) = points
        draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline=_INK)
        length = math.hypot(u-x, v-y)
        if length < 1:
            continue
        dx, dy = (u-x)/length, (v-y)/length
        scale = min(48., 14. + 6 * math.log(magnitude))
        a, b = x + dx * scale, y + dy * scale
        draw.line([(x, y), (a, b)], fill=color, width=3)
        draw.polygon([(a, b), (a-8*dx-5*dy, b-8*dy+5*dx), (a-8*dx+5*dy, b-8*dy-5*dx)], fill=color)


def _scene(trace: dict, poses: np.ndarray, frame: _Frame, size: tuple[int, int],
           camera: tuple[np.ndarray, np.ndarray, float], *, fov_deg: float | None = None) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (25, 37, 52))
    draw = ImageDraw.Draw(img, "RGBA")
    eye, center, span = camera
    basis = video.look_at(eye, center)
    distance = np.linalg.norm(eye - center)
    scale = max(1, min(w - 16, h - 76)) / span
    fov = fov_deg or math.degrees(2 * math.atan(h / (2 * scale * distance)))

    if fov_deg is not None:
        scale = h / (2 * distance * math.tan(math.radians(fov / 2)))

    def project(points: np.ndarray) -> tuple[list[tuple[float, float]], np.ndarray]:
        x, y, z = video.project(points, eye, basis, w, h, fov)
        return list(zip(x.tolist(), y.tolist())), z

    table_z = trace.get("table_height_m", 0.)
    polys = []
    _box_faces(polys, np.array([.45, 0, table_z - .015]), np.eye(3),
               np.array([1.1, 1.1, .03]), (57, 74, 91))
    table_faces = len(polys)
    for panel in trace.get("confined_fixtures", []):
        _box_faces(polys, np.asarray(panel["center_m"]), panel["rotation"],
                   np.asarray(panel["size_m"]), (155, 187, 215), .22)
    faces = []
    for meta, pose in zip(trace["objects_meta"], poses[frame.tick]):
        rot = video.safe_rot(pose[3:])
        if rot is None or not np.isfinite(pose[:3]).all():
            continue
        color = video.ROLE_COLORS.get(meta["role"], video.ROLE_COLORS["object"])
        if meta["hull"] is None:
            _box_faces(polys, pose[:3], rot, np.asarray(meta["bbox_extents_m"]), color)
            continue
        points, triangles, planes = meta["hull"]
        world = points @ rot.T + pose[:3]
        x, y, depth = video.project(world, eye, basis, w, h, fov)
        visible = planes[:, :3] @ ((eye - pose[:3]) @ rot) + planes[:, 3] > 0
        triangles = triangles[visible]
        normals = planes[visible, :3] @ rot.T
        light = .52 + .48 * np.abs(normals @ [.45, -.35, .82])
        colors = (light[:, None] * color).astype(int)
        depths = depth[triangles]
        near = depths.min(axis=1) <= .05
        for tri, rgb in zip(triangles[near], colors[near]):
            polys.append((world[tri], tuple(rgb), 1.))
        coords = np.column_stack((x, y))[triangles[~near]]
        _mesh_faces(faces, coords, depths[~near].mean(axis=1), colors[~near], w, h)
    for hand in frame.hands:
        _box_faces(polys, hand.palm, hand.rotation, np.array([.07, .07, .03]), _WHITE)
    for i, (points, color, opacity) in enumerate(polys):
        coords, depth = project(points)
        if depth.min() <= .05:
            if fov_deg is None or depth.max() <= .05:
                continue
            clipped = []
            for j, d in enumerate(depth):
                prev = depth[j-1]
                if (d > .05) != (prev > .05):
                    clipped.append(points[j-1] + (.05 - prev) / (d - prev) * (points[j] - points[j-1]))
                if d > .05:
                    clipped.append(points[j])
            coords, depth = project(np.asarray(clipped))
        edge = (158, 189, 216, 130) if opacity < 1 else (*_INK, 200)
        faces.append((math.inf if i < table_faces else depth.mean(), coords, (*color, int(255 * opacity)), edge))
    pixels = img.load()
    faces.sort(key=itemgetter(0), reverse=True)
    for _, coords, color, edge in faces:
        if len(coords) == 2:
            pixels[coords] = color
        else:
            draw.polygon(coords, fill=color, outline=edge)

    for hand in frame.hands:
        for i, finger in enumerate(hand.fingers):
            coords, depth = project(np.vstack((hand.palm, finger)))
            if fov_deg is not None and depth[-1] <= .05:
                continue
            radius = max(3., hand.radii[i] * scale * distance / depth[-1])
            for width, color in ((5, _INK), (3, _WHITE)):
                draw.line(coords, fill=color, width=width)
            x, y = coords[-1]
            color = (255, 217, 86) if hand.gaps.size and hand.gaps[i] <= 0 else _CYAN
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(*color, 85), outline=color, width=2)
            draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
        axes, depths = project(np.vstack((hand.palm, hand.palm + hand.rotation.T * .032)))
        if fov_deg is not None and depths.min() <= .05:
            continue
        for endpoint, color in zip(axes[1:], (_RED, _GREEN, (65, 139, 255))):
            draw.line([axes[0], endpoint], fill=color, width=3)
    _draw_contacts(draw, trace, frame, project)
    if fov_deg is not None:
        return img
    bar_mm = 20 if span < .42 else 100
    draw.line([(14, h-40), (14 + scale * bar_mm / 1000, h-40)], fill=_WHITE, width=2)
    draw.text((14, h-57), f"{bar_mm} mm", font=ImageFont.load_default(size=12), fill=_WHITE)
    return img


def _hud(img: Image.Image, frame: _Frame, view: str, data: dict, events: dict,
         last_tick: int, hz: float) -> None:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    tick = frame.tick
    failures = data.get("failures") or []
    stage = data.get("failure_stage") or (failures[0] if isinstance(failures, list) and failures else "")
    label = stage if isinstance(stage, str) and stage in _STAGES else ""
    violation = any(tick in events[k] for k in ("first_failure", "violation", "safety_hotspot"))
    violation |= tick == last_tick and bool(failures) and not events["first_failure"]
    success = tick == last_tick and data.get("success")
    border = _RED if violation else _GREEN if success or frame.lift_mm > 0.5 else _NEUTRAL
    status = "VIOLATION" if violation else "SUCCESS" if success else ""
    if events["first_failure"] and tick < min(events["first_failure"]):
        label, failures = "", []
    if tick in events["first_contact"]:
        status += " CONTACT"
    if tick in events["closest_approach"]:
        status += " NEAREST"
    if tick in events["peak_lift"]:
        status += " PEAK"
    tip = f"{1000 * frame.tip_m:.1f}" if math.isfinite(frame.tip_m) else "--"
    failure = label or str(len(failures) if isinstance(failures, list) else int(bool(failures)))
    header = f"{view.upper()}    tick {tick}   /   {tick / hz:.3f} s    {status}{frame.force_caption}"
    footer = f"lift_mm  {frame.lift_mm:+.1f}      surf_gap {tip}mm      {'stage' if label else 'failures'}  {failure}"
    for y, text in ((0, header), (h-30, footer)):
        draw.rectangle((0, y, w, y+30), fill=_INK)
        font = ImageFont.load_default(size=15)
        if font.getlength(text) > w-24:
            font = ImageFont.load_default(size=max(8, int(15 * (w-24) / font.getlength(text))))
        draw.text((12, y+15), text, font=font, fill=_WHITE, anchor="lm")
    draw.rectangle((0, 0, w-1, h-1), outline=border, width=3)


def _rigs(trace):
    rigs = [(emb, kinematic_tree_from_embodiment(emb))
            for emb in map(embodiment_from_dict, trace.get("public_rigs", [])) if emb.kinematic_joints]
    return rigs if len(rigs) == len(trace.get("embodiments", [])) else []


def _render(trace: dict, out_path: Path | None, view: str, ticks: list[int] | None, count: int,
            diagnostics: dict | None, panel_size: tuple[int, int], closeup: bool) -> dict:
    if trace.get("validation") is True:
        raise ValueError("visual debug is restricted to development episodes")
    if view not in ("auto", "closeup", "multiview", *_DIRECTIONS):
        raise ValueError("unknown camera view")
    trace, q, poses = _inputs(trace, "run", None)
    n = len(poses)
    if not n or not trace["objects_meta"]:
        raise ValueError("trace needs frames and an object")
    index = next((i for i, obj in enumerate(trace["objects_meta"]) if obj["role"] == "target"), 0)
    data = {**trace.get("metrics", {}), **(diagnostics or {})}
    data.setdefault("closest_approach_tick", data.get("min_tip_tick"))
    events = _events(data, n)
    rigs = _rigs(trace)
    if ticks is not None and (not ticks or any(type(t) is not int or not 0 <= t < n for t in ticks)):
        raise ValueError("expected nonempty in-range ticks")

    def frame_at(tick: int) -> _Frame:
        return _frame(trace, q, poses, index, tick, rigs)

    if view == "multiview":
        candidates = ticks or events["first_failure"] or events["closest_approach"] or events["first_contact"]
        if candidates:
            frame = frame_at(candidates[0])
        else:
            frame = min(map(frame_at, range(n)), key=lambda f: f.tip_m)
        frames = [frame] * 4
        views = ["auto", "front", "side", "overhead"] if closeup else ["front", "side", "overhead", "closeup"]
        cols = 2
    else:
        selected = sorted(set(ticks)) if ticks else select_diagnostic_ticks(n, diagnostics=data, count=count)
        if not selected:
            raise ValueError("count must be positive")
        frames = list(map(frame_at, selected))
        views = [view] * len(frames)
        cols = min(4, len(frames))
    w, h = panel_size
    sheet = Image.new("RGB", (cols*w, math.ceil(len(frames)/cols)*h), _INK)
    cameras = {v: _camera(trace, frames, v, closeup or v == "closeup") for v in set(views)}
    for i, (frame, preset) in enumerate(zip(frames, views)):
        img = _scene(trace, poses, frame, panel_size, cameras[preset])
        _hud(img, frame, preset, data, events, n - 1, float(trace.get("hz", 120)))
        sheet.paste(img, (i % cols * w, i // cols * h))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    jpeg = buf.getvalue()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".png":
            sheet.save(out_path, format="PNG")
        else:
            out_path.write_bytes(jpeg)
    return {
        "image_b64": base64.b64encode(jpeg).decode("ascii"), "mime_type": "image/jpeg",
        "width": sheet.width, "height": sheet.height, "ticks": [f.tick for f in frames],
        "view": view, "views": views,
    }


def render_dev_storyboard(trace: dict, *, out_path: Path | None = None, view: str = "auto",
                          ticks: list[int] | None = None, count: int = 8, diagnostics: dict | None = None,
                          panel_size: tuple[int, int] = (480, 320)) -> dict:
    return _render(trace, out_path, view, ticks, count, diagnostics, panel_size, False)


def render_dev_closeup_multiview(trace: dict, *, tick: int | None = None, out_path: Path | None = None,
                                 diagnostics: dict | None = None) -> dict:
    ticks = None if tick is None else [tick]
    return _render(trace, out_path, "multiview", ticks, 4, diagnostics, (480, 320), True)


def mcp_image_content_block(rendered: dict) -> dict:
    return {"type": "image", "data": rendered["image_b64"], "mimeType": rendered["mime_type"]}


def _pose(value):
    if isinstance(value, dict):
        return [*value["xyz_m"], *value["quat_wxyz"]]
    return value


def _array(value):
    if isinstance(value, dict) and "f64_b64" in value:
        return np.frombuffer(base64.b64decode(value["f64_b64"]), dtype="<f8").reshape(value["shape"])
    return video.decode_array(value) if isinstance(value, dict) else np.asarray(value, dtype=float)


def _object_pose(obj):
    for key in ("pose_world", "pose", "initial_pose"):
        if key in obj:
            return _pose(obj[key])
    return [*obj["center_m"], 1, 0, 0, 0]


def _inputs(source, target, q_traj):
    objects = source.get("objects_meta") or source.get("initial_objects") or source.get("objects", [])
    if not objects:
        raise ValueError("expected scene objects")
    if "object_poses" in source:
        poses = _array(source["object_poses"])
        if poses.ndim == 2:
            poses = poses[None]
    else:
        poses = _array([[_object_pose(o) for o in objects]])
    if poses.ndim != 3 or poses.shape[1:] != (len(objects), 7) or not len(poses):
        raise ValueError("expected object poses of shape (ticks, objects, 7)")
    vertices = source.get("object_vertices_local")
    if isinstance(vertices, dict):
        vertices = _array(vertices)
    meta, hulls = [], {}
    for i, obj in enumerate(objects):
        hull = _hull(obj.get("vertices_local_m"), hulls)
        if hull is None and vertices is not None and i < len(vertices):
            hull = _hull(vertices[i], hulls)
        extent = obj.get("bbox_extents_m", obj.get("size_m"))
        if extent is None and hull is not None:
            extent = np.ptp(hull[0], axis=0)
        meta.append(dict(role=obj.get("role", "object"), bbox_extents_m=extent, hull=hull))
    fixtures = []
    for panel in (source.get("confined_fixtures") or source.get("fixtures")
                  or (source.get("task_metadata") or {}).get("confined_fixtures", [])):
        pose = _object_pose(panel)
        rotation = video.safe_rot(pose[3:])
        fixtures.append(dict(center_m=pose[:3], size_m=panel.get("size_m", panel.get("bbox_extents_m")),
                             rotation=np.eye(3) if rotation is None else rotation))
    embs = source.get("embodiments") or source.get("public_rigs", [])
    scene = dict(source, objects_meta=meta, confined_fixtures=fixtures,
                 embodiments=[dict(e, base_pose=_pose(e.get("base_pose", e.get("base_pose_world")))) for e in embs])
    if source.get("link_forces_n") is not None:
        forces = _array(source["link_forces_n"])
        scene["link_forces_n"] = forces[None] if forces.ndim == 2 else forces
    if embs and all(e.get("kinematic_joints") for e in embs):
        scene.setdefault("public_rigs", embs)
    if target == "run":
        q = _array(source.get("q", []))
        return scene, q[:, None] if q.ndim == 2 else q, poses
    initial = source.get("q", source.get("initial_q", source.get("q0")))
    widths = [len(e["joint_names"]) for e in scene.get("public_rigs", [])]
    if target == "trajectory":
        q = _array(q_traj)
        if q.ndim != 2 or not q.size or not np.isfinite(q).all() or not embs:
            raise ValueError("expected finite nonempty (T, dof) q_traj and embodiments")
        if len(set(widths)) > 1 and q.shape[1] == sum(widths):
            rows = np.split(q, np.cumsum(widths)[:-1], axis=1)
            q = np.stack([np.pad(row, ((0, 0), (0, max(widths)-row.shape[1]))) for row in rows], axis=1)
        else:
            q = q.reshape(len(q), len(embs), -1)
            if q.shape[-1] < max(widths or [e.get("arm_dof", 7) for e in embs]):
                raise ValueError("q_traj is missing joints")
    elif initial is None:
        q = np.empty((0, len(embs), 0))
    else:
        q = _array(initial)
        q = q[:1] if q.ndim == 3 else q.reshape(1, max(len(embs), 1), -1)
    return scene, q, np.broadcast_to(poses[:1], (max(1, len(q)), *poses.shape[1:]))


def _camera_vector(camera: dict, key: str, default):
    alias = key + "_xyz_m"
    if key in camera and alias in camera and not np.array_equal(camera[key], camera[alias]):
        raise ValueError(f"conflicting camera values for {key} and {alias}")
    return camera.get(key, camera.get(alias, default))


def _view(scene, poses, frame, focus, camera, preset, samples=()):
    center = poses[frame.tick, focus, :3].mean(axis=0, dtype=float)
    extents = np.array([scene["objects_meta"][i]["bbox_extents_m"] for i in focus])
    span = max(.16, 2.6 * np.linalg.norm(abs(poses[frame.tick, focus, :3] - center) + extents / 2, axis=1).max())
    if preset == "closeup_fixture" and scene["confined_fixtures"]:
        panels = scene["confined_fixtures"]
        centers = np.array([f["center_m"] for f in panels])
        half = np.array([f["size_m"] for f in panels]) / 2
        low, high = (centers - half).min(axis=0), (centers + half).max(axis=0)
        center, span = (low + high) / 2, max(.16, np.linalg.norm(high - low) * 1.2)
    elif preset != "closeup_target":
        span = max(.48, span)
        for sample in samples:
            for hand in sample.hands:
                span = max(span, 2.4 * np.linalg.norm(hand.palm - center) + .16)
            span = max(span, 2.6 * np.linalg.norm(abs(poses[sample.tick, focus, :3] - center) + extents/2, axis=1).max())
    center = np.asarray(_camera_vector(camera, "look_at", center), dtype=float)
    direction = _DIRECTIONS.get(preset, (-.66 if scene.get("scene_type") in ("shelf", "deep_box", "cabinet")
                                         else .63, -.62, .5))
    distance = span * max(1, camera["height"] / camera["width"]) / (2 * math.tan(math.radians(22.5)))
    eye = center + np.asarray(direction) * (distance / np.linalg.norm(direction))
    if preset == "wrist" and frame.hands:
        hand = min(frame.hands, key=lambda h: np.linalg.norm(h.palm - center))
        eye = hand.palm + hand.rotation @ np.array([-.08, 0, .08])
    explicit_eye = _camera_vector(camera, "eye", None)
    if explicit_eye is not None:
        eye = np.asarray(explicit_eye, dtype=float)
    if (eye.shape != (3,) or center.shape != (3,) or not np.isfinite([eye, center]).all()
            or np.linalg.norm(eye - center) < 1e-6):
        raise ValueError("expected distinct finite eye and look_at vectors")
    return eye, center, span


def _dashes(draw, a, b, color):
    dx, dy = b[0] - a[0], b[1] - a[1]
    count = min(256, max(1, round(math.hypot(dx, dy) / 9)))
    for j in range(count):
        x, y = a[0] + j * dx / count, a[1] + j * dy / count
        draw.line((x, y, x + .6 * dx / count, y + .6 * dy / count), fill=color, width=2)


def _closest_gap(scene, poses, frame, focus):
    best = math.inf
    pair = None
    for idx in focus:
        pose = poses[frame.tick, idx]
        rot = video.safe_rot(pose[3:])
        if rot is None:
            continue
        half = np.asarray(scene["objects_meta"][idx]["bbox_extents_m"]) / 2
        for hand in frame.hands:
            if not len(hand.fingers):
                continue
            tips = hand.fingers[:, -1]
            local = (tips - pose[:3]) @ rot
            delta = abs(local) - half
            gaps = np.linalg.norm(delta.clip(min=0), axis=1)
            i = gaps.argmin()
            if gaps[i] < best:
                best = gaps[i]
                pair = (tips[i], pose[:3] + rot @ local[i].clip(-half, half))
    return best, pair


def _force(data, tick):
    frames = data.get("keyframes")
    if isinstance(frames, list):
        data = next((row for row in frames if row.get("tick") == tick), data)

    def value(key):
        v = data.get(key)
        if isinstance(v, dict):
            v = sum(v.values())
        if isinstance(v, (list, tuple, np.ndarray)):
            v = np.sum(v[tick]) if tick < len(v) else 0.
        return float(v or 0.)

    up = value("hand_upward_force_n") or value("support_force_n")
    impact = value("impact_force_n") or value("fixture_contact_n") or max(0., -up)
    if not up and not impact:
        impact = value("hand_net_force_n")
    return up, impact


def _near_links(links, center, reach):
    delta = np.diff(links, axis=0)
    offset = center - links[:-1]
    limits = np.stack((offset - reach, offset + reach)) / np.where(delta, delta, 1e-12)
    near = limits.min(axis=0).max(axis=1).clip(min=0)
    far = limits.max(axis=0).min(axis=1).clip(max=1)
    return np.flatnonzero(near < far)


def _overlays(img, scene, poses, frame, focus, view, fov, overlays, data):
    draw = ImageDraw.Draw(img)
    eye, center, _ = view
    basis = video.look_at(eye, center)

    def project(points):
        x, y, z = video.project(np.asarray(points), eye, basis, *img.size, fov)
        return [(u, v) if d > .05 else None for u, v, d in zip(x.tolist(), y.tolist(), z)]

    def wire(low, high, color, plane=False):
        corners = project((low + high) / 2 + video.BOX_CORNERS * (high - low))
        for i in range(4 if plane else 8):
            for j in ((i + 1) % 4 + i // 4 * 4, i + 4):
                if j < (4 if plane else 8) and corners[i] and corners[j]:
                    _dashes(draw, corners[i], corners[j], color)

    if "extraction_aabb" in overlays:
        zone = scene.get("extraction_aabb_m")
        if zone is None:
            zone = data.get("extraction_aabb_m")
        height = scene.get("extraction_min_z_m")
        if height is None:
            height = data.get("extraction_min_z_m")
        if zone is not None:
            low, high = np.array(zone, dtype=float)
            wire(low, high, _GREEN)
        else:
            low, high = frame.target - .15, frame.target + .15
        if height is not None:
            low[2] = high[2] = height
            wire(low, high, _GREEN, True)
    if "fixture_clearance" in overlays:
        for panel in scene["confined_fixtures"]:
            c, half = np.asarray(panel["center_m"]), np.asarray(panel["size_m"]) / 2
            hit = False
            for hand in frame.hands:
                if (abs(hand.palm - c) < half + abs(hand.rotation) @ [.035, .035, .015] + .005).all():
                    hit = True
                    x = project([hand.palm])[0]
                    if x:
                        draw.ellipse((x[0]-7, x[1]-7, x[0]+7, x[1]+7), outline=_RED, width=3)
                for finger, radius in zip(hand.fingers, hand.radii):
                    links = np.vstack([hand.palm, finger])
                    for i in _near_links(links, c, half + .005 + radius):
                        hit = True
                        ends = project(links[i:i+2])
                        if all(ends):
                            draw.line(ends, fill=_RED, width=4)
            if hit:
                wire(c - half, c + half, _RED)
    if "gap" in overlays:
        gap, pair = _closest_gap(scene, poses, frame, focus)
        if pair is not None:
            a, b = project(pair)
            if a and b:
                _dashes(draw, a, b, _CYAN)
                x = max(70, min(img.width-70, a[0] + (-82 if a[0] > img.width/3 else 82)))
                y = max(30, min(img.height-18, a[1] - 22))
                _dashes(draw, (x, y), a, _CYAN)
                draw.text((x, y-3), f"surf_gap {gap*1000:.1f}mm", anchor="mb", fill=_CYAN, font=ImageFont.load_default(size=14),
                          stroke_width=2, stroke_fill=_INK)
    if "force" in overlays:
        pos = project([frame.target])[0]
        if pos:
            x, y = pos
            for force, sign, color in zip(_force(data, frame.tick), (-1, 1), (_GREEN, _RED)):
                if force > 0:
                    end = y + 32 * sign
                    draw.line((x, y, x, end), fill=color, width=3)
                    draw.polygon([(x, end), (x-6, end-9*sign), (x+6, end-9*sign)], fill=color)
                    draw.text((x+7, end), f"{force:.1f} N", fill=color, stroke_width=1, stroke_fill=_INK)


def ffmpeg_executable(*, required: bool = False) -> str | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = shutil.which(imageio_ffmpeg.get_ffmpeg_exe())
        except (ImportError, RuntimeError, OSError):
            exe = None
    if required and not exe:
        raise RuntimeError("video=True requires ffmpeg with libx264 or imageio-ffmpeg on the controller")
    return exe


def _mp4(path, images, size, fps):
    exe = ffmpeg_executable(required=True)
    w, h = size
    args = [exe, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", str(fps), "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for img in images:
            proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg failed to encode preview")


def _mesh_renderer(scene, q, poses):
    bundle = scene.get("bundle_dir") or scene.get("bundle_path")
    if not bundle or not Path(bundle).is_dir():
        return None
    bundle = Path(bundle)
    meta_path = scene.get("render_meta_path") or scene.get("meta_path") or bundle.with_name(bundle.name + ".render_meta.json")
    if not Path(meta_path).is_file():
        return None
    import render_mesh_rollout as mesh
    import trimesh

    meta = json.loads(Path(meta_path).read_text())
    if meta.get("validation") is True or len(meta["objects"]) != poses.shape[1]:
        return None
    templates = [mesh._load_urdf_object_mesh(o.get("urdf_path", ""), o["bbox_extents_m"],
                                            scale=o.get("tabletop_scale", 1.))[0] for o in meta["objects"]]
    slab = trimesh.creation.box(extents=[1.1, 1.1, .03])
    static = [(slab.apply_translation([.45, 0, scene.get("table_height_m", 0.) - .015]), (100, 122, 140))]
    for panel in scene["confined_fixtures"]:
        box = trimesh.creation.box(extents=panel["size_m"]).apply_translation(panel["center_m"])
        static.append((box, mesh.FIXTURE_COLOR))

    def render(tick, view, size, fov):
        meshes = list(static)
        for emb, row in zip(meta["embodiments"], q[tick] if tick < len(q) else []):
            meshes.extend(mesh._robot_meshes_at_tick(emb, row))
        for obj, template, pose in zip(meta["objects"], templates, poses[tick]):
            transform = np.eye(4)
            transform[:3, :3] = video.safe_rot(pose[3:])
            transform[:3, 3] = pose[:3]
            meshes.append((template.copy().apply_transform(transform), mesh.ROLE_COLORS.get(obj["role"], _WHITE)))
        wrapper = mesh._EmbreeSceneWrapper(meshes)
        eye, center, _ = view
        right, up, forward = video.look_at(eye, center)
        w, h = size
        y, x = np.indices((h, w), dtype=np.float32)
        focal = .5 * h / math.tan(math.radians(.5 * fov))
        rays = forward + ((x[..., None] + .5 - w/2) * right + (h/2 - y[..., None] - .5) * up) / focal
        rays = rays.reshape(-1, 3).astype("f")
        hits = wrapper.scene.run(np.broadcast_to(eye, rays.shape).astype("f"), rays, query="INTERSECT", output=1)
        mask = hits["geomID"] >= 0
        normals = hits["Ng"][mask]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        light = .55 + .45 * abs(normals @ [.4, -.4, .82])
        rgb = np.full((w*h, 3), (25, 37, 52), dtype=np.uint8)
        rgb[mask] = np.array(wrapper.palette)[hits["geomID"][mask]] * light[:, None]
        return Image.fromarray(rgb.reshape(h, w, 3))

    return render


def render_custom_camera(target: str, *, trace: dict | None = None, scene_spec: dict | None = None,
                         q_traj: Any = None, camera: dict | None = None, ticks: list[int] | None = None,
                         overlays: list[str] | tuple[str, ...] = (), video: bool = False, out_dir: Path | None = None,
                         mode: str = "fast_cpu", diagnostics: dict | None = None) -> dict:
    """Render development frames with per-panel dimensions and object indices into objects_meta.

    Scene specs accept initial_objects with pose_world, fixtures, embodiments and optional initial_q.
    Trajectory rows concatenate robot joint positions in embodiment order. Objects stay at tick zero.
    Videos require out_dir and sample up to 60 frames unless ticks are supplied explicitly.
    Mesh mode reads bundle_dir and its sibling render metadata or an explicit render_meta_path.
    """
    if any(s is not None and s.get("validation") is True for s in (trace, scene_spec)):
        raise ValueError("visual debug is restricted to development episodes")
    if target not in ("env", "run", "trajectory") or (target == "run" and not trace):
        raise ValueError("expected env, run with trace, or trajectory")
    if mode not in ("fast_cpu", "embree_mesh") or set(overlays) - {"gap", "force", "extraction_aabb", "fixture_clearance"}:
        raise ValueError("unknown render mode or overlay")
    if video and out_dir is None:
        raise ValueError("video requires out_dir")
    camera = dict(camera or {})
    preset = camera.get("preset", "auto")
    if preset not in ("auto", *_DIRECTIONS, "wrist", "closeup_target", "closeup_fixture", "multiview"):
        raise ValueError("unknown camera preset")
    w = max(160, min(1280, int(camera.get("width", 480))))
    h = max(120, min(960, int(camera.get("height", 320))))
    fov = float(camera.get("fov_deg", 45.))
    if not 0 < fov < 180:
        raise ValueError("expected 0 < fov_deg < 180")
    scene, q, poses = _inputs(trace or scene_spec or {}, target, q_traj)
    n = len(poses)
    if ticks is not None and (not ticks or any(type(t) is not int or not 0 <= t < n for t in ticks)):
        raise ValueError("expected nonempty in-range ticks")
    targets = scene.get("target_indices") or [
        i for i, obj in enumerate(scene["objects_meta"]) if obj["role"] == "target"] or [0]
    index = camera.get("focus_target", "all")
    if index != "all" and (type(index) is not int or not 0 <= index < poses.shape[1]):
        raise ValueError("expected object index or all")
    focus = targets if index == "all" else [index]
    camera.update(width=w, height=h, preset=preset, fov_deg=fov, focus_target=index)
    data = {**(scene.get("metrics", {}) if target == "run" else {}), **(diagnostics or {})}
    if "force" in overlays:
        for key in ("hand_upward_force_n", "hand_net_force_n", "fixture_contact_n"):
            if key in scene:
                data[key] = _array(scene[key])
    selected = ticks or select_diagnostic_ticks(n, diagnostics=data)
    multi = preset == "multiview"
    if multi:
        events = _events(data, n)
        selected = [(ticks or events["first_failure"] or events["closest_approach"] or selected)[0]]
    elif len(selected) > 8:
        selected = [selected[i] for i in select_diagnostic_ticks(len(selected))]
    rigs = _rigs(scene)
    if target == "trajectory" and not rigs and any(e.get("arm_dof", 7) < 7 for e in scene["embodiments"]):
        raise ValueError("kinematic joints required for custom rigs")

    @lru_cache(maxsize=16)
    def frame(tick):
        return _frame(scene, q, poses, focus[0], tick, rigs)

    views = ["auto", "front", "side", "overhead"] if multi else [preset]
    frames = list(map(frame, selected))
    cameras = [_view(scene, poses, frames[0], focus, camera if i == 0 else dict(camera, eye=None, eye_xyz_m=None), v, frames)
               for i, v in enumerate(views)]
    used = dict(preset=preset, width=w, height=h, fov_deg=fov, focus_target=index,
                eye=cameras[0][0].tolist(), look_at=cameras[0][1].tolist())
    backend = None
    unavailable = (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError)
    if mode == "embree_mesh":
        try:
            backend = _mesh_renderer(scene, q, poses)
        except unavailable:
            backend = None

    def panel(tick, i):
        nonlocal backend
        current = frame(tick)
        view = cameras[i]
        if preset == "wrist" and tick != selected[0]:
            view = _view(scene, poses, current, focus, camera, preset)
        if backend:
            try:
                img = backend(tick, view, (w, h), fov)
            except unavailable:
                backend = None
        if not backend:
            img = _scene(scene, poses, current, (w, h), view, fov_deg=fov)
        if overlays:
            _overlays(img, scene, poses, current, focus, view, fov, overlays, data)
        draw = ImageDraw.Draw(img)
        draw.text((6, 5), f"{views[i].upper()}   tick {tick}{current.force_caption}",
                  fill=_WHITE, stroke_width=1, stroke_fill=_INK)
        return img

    def sheet(samples):
        cols = 2 if multi else min(4, len(samples))
        if len(samples) == 1 and not multi:
            return panel(samples[0], 0)
        result = Image.new("RGB", (cols*w, (2 if multi else math.ceil(len(samples)/cols))*h), _INK)
        for i, tick in enumerate(samples * len(views)):
            result.paste(panel(tick, i if multi else 0), (i % cols * w, i // cols * h))
        return result

    preview = sheet(selected)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    jpeg = buf.getvalue()
    image_path = video_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / "render.jpg"
        image_path.write_bytes(jpeg)
        if video:
            video_path = out_dir / "render.mp4"
            hz = float(scene.get("hz", scene.get("control_hz", 120)))
            samples = ticks or select_diagnostic_ticks(n, count=min(60, max(8, round(n*24/hz))))
            fps = min(24., max(1., len(samples)*hz/n))
            _mp4(video_path, (sheet([t]) for t in samples), preview.size if multi else (w, h), fps)
    return dict(image_b64=base64.b64encode(jpeg).decode("ascii"), mime_type="image/jpeg",
                width=preview.width, height=preview.height, ticks=selected * len(views), target=target,
                camera_used=used, actual_mode="embree_mesh" if backend else "fast_cpu",
                image_path=str(image_path) if image_path else None, video_path=str(video_path) if video_path else None)

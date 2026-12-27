import hashlib
import itertools
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dg_assets import load_urdf_collision_geometry, probe_robot_embodiment_urdf, rescale_collision_geometry_to_span_m
from dg_contracts import BoundaryViolationError, InvalidContractError, Pose7D, TaskId
from dg_records import CompiledSceneSpec, SimStateSnapshot

from .cpu_backend import (
    XARM7_JOINT_AXES,
    XARM7_JOINT_ORIGINS,
    _axis_rot,
    _confined_fixtures,
    _mat_to_pose,
    _pose_to_mat,
    _rot_to_quat,
)

_TABLE = "/World/Table"
_CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
_XHAND_URDF_ALIASES = {
    "hand_thumb_bend_joint": "hand_thumb_joint1",
    "hand_thumb_rota_joint1": "hand_thumb_joint2",
    "hand_thumb_rota_joint2": "hand_thumb_joint3",
    "hand_index_bend_joint": "hand_index_spread_joint",
    "hand_mid_joint1": "hand_middle_joint1",
    "hand_mid_joint2": "hand_middle_joint2",
}


def _resolve_joint_name(name: str, side: str, available: Any) -> str | None:
    stripped = name.removeprefix(side + "_")
    alias = _XHAND_URDF_ALIASES.get(stripped, "")
    candidates = [name, stripped]
    if alias:
        candidates.extend((f"{side}_{alias}", alias))
    for candidate in candidates:
        if candidate not in available:
            continue
        if isinstance(available, dict) and getattr(available[candidate], "limits", None) is None:
            continue
        return candidate
    return None


@dataclass
class _Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    frame: np.ndarray
    limits: tuple[float, float] | None
    effort: float | None = None
    mimic: tuple[str, float, float] | None = None
    drive: Any = None
    fixed: bool = False


def _joint(node: ET.Element) -> _Joint:
    origin = np.eye(4)
    pose = node.find("origin")
    if pose is not None:
        origin[:3, 3] = np.fromstring(pose.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(pose.get("rpy", "0 0 0"), sep=" ")
        for axis, angle in zip("XYZ", rpy, strict=True):
            origin[:3, :3] = _axis_rot(axis, angle) @ origin[:3, :3]
    frame = np.eye(3)
    limits = None
    effort = None
    if node.get("type") in ("revolute", "continuous"):
        axis_node = node.find("axis")
        axis = np.fromstring(axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0", sep=" ")
        axis /= np.linalg.norm(axis)
        x = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
        x /= np.linalg.norm(x)
        frame = np.column_stack((x, np.cross(axis, x), axis))
        limit = node.find("limit")
        attrs = limit.attrib if limit is not None else {}
        limits = (float(attrs.get("lower", -math.tau)), float(attrs.get("upper", math.tau)))
        if "effort" in attrs:
            effort_val = float(attrs["effort"])
            if math.isfinite(effort_val) and effort_val > 0.0:
                effort = effort_val
    mimic = node.find("mimic")
    return _Joint(node.attrib["name"], node.find("parent").attrib["link"], node.find("child").attrib["link"],
                  origin, frame, limits, effort, None if mimic is None else
                  (mimic.attrib["joint"], float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))),
                  fixed=node.get("type") == "fixed")


def _link_groups(root: str, palm: str, joints: dict[str, _Joint]) -> tuple[set[str], set[str], set[str]]:
    children: dict[str, list[_Joint]] = {}
    for joint in joints.values():
        children.setdefault(joint.parent, []).append(joint)

    def subtree(start: str, *, fixed_only: bool) -> set[str]:
        pending = [start]
        found = set()
        while pending:
            link = pending.pop()
            if link not in found:
                found.add(link)
                pending.extend(j.child for j in children.get(link, ()) if not fixed_only or j.fixed)
        return found

    links = {root, *(j.child for j in joints.values())}
    base = subtree(root, fixed_only=True)
    hand = subtree(palm, fixed_only=False) & links
    return base, hand, links - base - hand


def _targets(joints: dict[str, _Joint], values: dict[str, float]) -> dict[str, float]:
    resolved = dict(values)
    visiting = set()

    def angle(name: str) -> float:
        if name in visiting:
            raise InvalidContractError("cyclic mimic joint")
        joint = joints.get(name)
        if joint is None:
            raise InvalidContractError(f"unknown mimic source joint: {name}")
        if joint.mimic:
            visiting.add(name)
            source, multiplier, offset = joint.mimic
            target = angle(source) * multiplier + offset
            if joint.limits is not None:
                target = float(np.clip(target, joint.limits[0], joint.limits[1]))
            resolved[name] = target
            visiting.remove(name)
        return resolved.get(name, 0.0)

    return {name: angle(name) for name, joint in joints.items() if joint.limits}


def _frames(root: str, base: np.ndarray, joints: dict[str, _Joint], angles: dict[str, float]) -> dict[str, np.ndarray]:
    edges: dict[str, list[_Joint]] = {}
    for joint in joints.values():
        edges.setdefault(joint.parent, []).append(joint)
    frames = {root: base}
    queue = [root]
    for parent in queue:
        for joint in edges.get(parent, ()):
            pose = frames[parent] @ joint.origin
            if joint.limits:
                rotation = joint.frame @ _axis_rot("Z", angles.get(joint.name, 0.0)) @ joint.frame.T
                pose[:3, :3] = pose[:3, :3] @ rotation
            frames[joint.child] = pose
            queue.append(joint.child)
    return frames


def _urdf_active_joints(path: Path) -> set[str]:
    try:
        model = ET.parse(path)
    except ET.ParseError:
        return set()
    return {
        node.attrib["name"]
        for node in model.findall("joint")
        if node.get("type") in ("revolute", "continuous") and "name" in node.attrib
    }


def _robot_path(emb: Any) -> tuple[Path | None, str | None]:
    root = os.environ.get("AG_ROBOTS_ROOT")
    explicit = getattr(emb, "metadata", {}).get("urdf_path")
    if explicit:
        exp_path = Path(explicit)
        if root:
            root_path = Path(root)
            candidate = exp_path if exp_path.is_absolute() else root_path / exp_path
            if candidate.is_symlink():
                raise BoundaryViolationError("symlinked robot urdf_path")
            root_real = root_path.resolve()
            cand_real = candidate.resolve()
            if not cand_real.is_relative_to(root_real):
                raise BoundaryViolationError("robot urdf_path escapes AG_ROBOTS_ROOT")
            if candidate.is_file():
                return candidate, root
        elif exp_path.is_symlink():
            raise BoundaryViolationError("symlinked robot urdf_path")
        elif exp_path.is_file():
            return exp_path, str(exp_path.parent)
    if root:
        name = emb.embodiment_id
        if name.startswith("xarm7_") and re.fullmatch(r"[A-Za-z0-9_]+", name):
            exact = Path(root) / name / (name + ".urdf")
            if exact.is_file():
                return exact, root
        emb_id = name.lower()
        family = next((name for name in ("xhand", "leap", "wuji", "shadow", "allegro", "barrett")
                       if name in emb_id), None)
        if family:
            candidates = [path for path in Path(root).rglob("*.urdf")
                          if family in str(path.relative_to(root)).lower() and emb.side in path.name.lower()]
            preferred = f"xarm7_{family}_{emb.side}_hand.urdf"
            variants = ("2camfe", "3camfe", "080", "090", "095", "110", "120", "40", "36")
            wanted = tuple(tok for tok in variants if tok in emb_id)
            emb_joints = getattr(emb, "joint_names", ())
            need_arm = getattr(emb, "arm_dof", 0) > 0

            def rank(path: Path) -> tuple[bool, int, bool, int, int, bool, int, str]:
                rel_lower = str(path.relative_to(root)).lower()
                is_link = path.is_symlink()
                missing_joints = 0
                if emb_joints and not is_link:
                    have = _urdf_active_joints(path)
                    missing_joints = sum(
                        1 for n in emb_joints if _resolve_joint_name(n, emb.side, have) is None
                    )
                missing_arm = need_arm and ("xarm" not in rel_lower)
                missing = sum(1 for tok in wanted if tok not in rel_lower)
                extra = sum(1 for tok in variants if tok in rel_lower and tok not in wanted)
                return (is_link, missing_joints, missing_arm, missing, extra, path.name != preferred, len(path.parts), rel_lower)

            if candidates:
                chosen = min(candidates, key=rank)
                if "finger_length_" in emb_id and emb_id.split("finger_length_")[-1][:3] not in chosen.name:
                    raise InvalidContractError("requested finger length variant unavailable")
                return chosen, root
    return None, root


_RobotSource = tuple[Path | None, str | None]


def _workbench_sources(scene: Any) -> tuple[_RobotSource, ...]:
    root = os.environ.get("AG_ROBOTS_ROOT")
    if not root or Path(root).is_symlink() or not Path(root).is_dir():
        raise BoundaryViolationError("workbench requires a robot directory at AG_ROBOTS_ROOT")
    base = Path(root).resolve(strict=True)
    sides = tuple(emb.side for emb in scene.embodiments)
    paths = getattr(scene, "robot_paths", None)
    if paths is None and len(sides) == 1:
        paths = (getattr(scene, "robot_path", None),)
    digests = scene.embodiment_urdf_sha256s
    if (sides not in (("right",), ("left",), ("right", "left"))
            or not paths or len(paths) != len(sides) or len(digests) != len(sides)):
        raise InvalidContractError("workbench requires one URDF path and digest per arm")
    sources = []
    for side, path, digest in zip(sides, paths, digests, strict=True):
        if not path:
            raise InvalidContractError(f"missing {side} workbench URDF path")
        candidate = base / Path(path)
        if (candidate.parent != base or candidate.suffix != ".urdf"
                or candidate.is_symlink() or not candidate.is_file()):
            raise BoundaryViolationError(f"expected {side} URDF directly under AG_ROBOTS_ROOT")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise InvalidContractError(f"{side} workbench URDF SHA-256 mismatch")
        sources.append((candidate, str(base)))
    return tuple(sources)


def _workbench_joint_name(name: str, side: str, joints: dict[str, _Joint]) -> str | None:
    if name in joints:
        return name if joints[name].limits is not None else None
    if side == "left" and name.startswith("left_"):
        bare = name.removeprefix("left_")
        aliases = [n for n in (bare, "right_" + bare) if n in joints and joints[n].limits is not None]
        if len(aliases) == 1:
            return aliases[0]
    return None


_SCREENED_HANDS = {
    ("kuka", "bent_45deg"): frozenset({
        "ability", "allegro_v4", "inspire_rh56", "leap", "linkerhand_l30",
        "schunk_svh", "shadow", "sharpa_wave", "unitree_dex3_1", "wuji",
        "xhand", "xhand_pro",
    }),
    ("kuka", "bent_90deg"): frozenset({
        "ability", "allegro_v4", "inspire_rh56", "leap", "linkerhand_l30",
        "schunk_svh", "shadow", "sharpa_wave", "unitree_dex3_1", "wuji",
        "xhand", "xhand_pro",
    }),
    ("kuka", "eaas_quick_change"): frozenset({
        "ability", "allegro_v4", "inspire_rh56", "leap", "linkerhand_l30",
        "schunk_svh", "shadow", "sharpa_wave", "unitree_dex3_1", "wuji",
        "xhand", "xhand_pro",
    }),
    ("kuka", "sharpa_wrist"): frozenset({
        "ability", "inspire_rh56", "leap", "linkerhand_l30", "schunk_svh",
        "shadow", "sharpa_wave", "unitree_dex3_1", "wuji", "xhand",
        "xhand_pro",
    }),
    ("kuka", "straight_0deg"): frozenset({
        "ability", "allegro_v4", "inspire_rh56", "leap", "linkerhand_l30",
        "schunk_svh", "shadow", "sharpa_wave", "unitree_dex3_1", "wuji",
        "xhand", "xhand_pro",
    }),
    ("kuka", "yaw_45deg"): frozenset({
        "inspire_rh56", "linkerhand_l30", "schunk_svh", "sharpa_wave", "unitree_dex3_1",
        "wuji", "xhand",
    }),
    ("panda", "bent_45deg"): frozenset({
        "shadow",
    }),
    ("panda", "bent_90deg"): frozenset({
        "shadow",
    }),
    ("panda", "eaas_quick_change"): frozenset({
        "shadow",
    }),
    ("xarm7", "bent_45deg"): frozenset({
        "inspire_rh56", "linkerhand_l30", "schunk_svh", "sharpa_wave", "wuji",
        "xhand", "xhand_pro",
    }),
    ("xarm7", "bent_90deg"): frozenset({
        "ability", "leap", "schunk_svh", "wuji", "xhand",
    }),
    ("xarm7", "eaas_quick_change"): frozenset({
        "schunk_svh", "shadow", "unitree_dex3_1", "wuji", "xhand_pro",
    }),
    ("xarm7", "sharpa_wrist"): frozenset({
        "sharpa_wave", "unitree_dex3_1", "wuji", "xhand", "xhand_pro",
    }),
    ("xarm7", "straight_0deg"): frozenset({
        "ability", "sharpa_wave", "wuji", "xhand", "xhand_pro",
    }),
    ("xarm7", "yaw_45deg"): frozenset({
        "allegro_v4",
    }),
    ("z1", "bent_90deg"): frozenset({
        "shadow",
    }),
    ("z1", "eaas_quick_change"): frozenset({
        "shadow",
    }),
}


def _screened_rig(emb: Any, source_path: Path | None) -> tuple[str, str] | None:
    name = getattr(emb, "embodiment_id", None)
    if not name and source_path is not None:
        name = source_path.stem
    if not isinstance(name, str):
        return None
    parts = name.strip().lower().split("__")
    if len(parts) != 3:
        return None
    arm, adapter, hand = parts
    arm = re.sub(r"^(?:left|right)_", "", arm)
    hand = re.sub(r"_(?:left|right)$", "", hand)
    if hand in _SCREENED_HANDS.get((arm, adapter), ()):
        return arm, hand
    return None


def _drive_profile(
    finger: bool, smooth: bool, screened: tuple[str, str] | None,
) -> tuple[float, float, float, float | None]:
    if finger:
        if screened and screened[1] == "shadow":
            return 5.0, 0.65, 3.0, 0.0025
        return 5.0, (0.15 if smooth else 0.12), 3.0, 0.00035
    if screened:
        cap_rad_s = 2.0 if smooth else 3.14
        if screened[0] == "xarm7":
            return 45000.0, 1500.0, cap_rad_s, 0.25
        if screened[0] == "kuka":
            return 20000.0, 1000.0, cap_rad_s, 0.25
        return 8000.0, 450.0, cap_rad_s, 0.08
    if smooth:
        return 2000.0, 95.0, 2.0, 0.01
    return 5000.0, 140.0, 3.14, None


def _synthetic(emb: Any) -> tuple[str, dict[str, _Joint], dict[str, list[np.ndarray]]]:
    root = "base"
    joints = {}
    shapes = {root: [_CORNERS * 0.04]}
    fingers = len(emb.fingertip_links)
    parent = root
    for i, (name, limits) in enumerate(zip(emb.joint_names, emb.joint_limits_rad, strict=True)):
        origin = np.eye(4)
        frame = np.eye(3)
        if i < emb.arm_dof:
            origin[:3, 3] = XARM7_JOINT_ORIGINS[i % 7]
            if XARM7_JOINT_AXES[i % 7] == "Y":
                frame = _axis_rot("X", -math.pi / 2)
            child = emb.palm_link if i == emb.arm_dof - 1 else f"arm{i}"
            size = 0.04
        else:
            digit = (i - emb.arm_dof) * fingers // emb.hand_dof
            if i == emb.arm_dof or digit != (i - emb.arm_dof - 1) * fingers // emb.hand_dof:
                parent = emb.palm_link if emb.arm_dof else root
                origin[0, 3] = (digit - (fingers - 1) / 2) * 0.018
            origin[2, 3] = 0.025
            last = digit != (i + 1 - emb.arm_dof) * fingers // emb.hand_dof
            child = emb.fingertip_links[digit] if last else f"finger{i}"
            frame = _axis_rot("X", -math.pi / 2)
            size = 0.015
        joints[name] = _Joint(name, parent, child, origin, frame, limits)
        shapes[child] = [_CORNERS * size]
        parent = child
    return root, joints, shapes


def _robot(
    emb: Any, source: _RobotSource | None = None,
) -> tuple[str, dict[str, _Joint], dict[str, list[np.ndarray]]]:
    path, allowed = _robot_path(emb) if source is None else source
    if path is None:
        return _synthetic(emb)
    geometry = load_urdf_collision_geometry(path, allowed_root=allowed)
    model = ET.parse(geometry.urdf_path)
    joints = {node.attrib["name"]: _joint(node) for node in model.findall("joint")}
    shapes: dict[str, list[np.ndarray]] = {}
    for piece in geometry.pieces:
        shapes.setdefault(piece.link_name, []).append(np.asarray(piece.vertices_link_m))
    return geometry.root_link, joints, shapes


def _robot_masses(emb: Any, source: _RobotSource | None = None) -> dict[str, float]:
    path, allowed = _robot_path(emb) if source is None else source
    if path is None or ".." in path.parts:
        return {}
    if allowed is not None:
        base = Path(allowed).absolute()
        if any(p.is_symlink() for p in (*base.parents, base)):
            return {}
        raw_path = path if path.is_absolute() else (base / path)
        if ".." in raw_path.parts or not raw_path.is_relative_to(base):
            return {}
        cur = base
        for part in raw_path.relative_to(base).parts:
            cur = cur / part
            if cur.is_symlink():
                return {}
        try:
            base_real = base.resolve(strict=True)
            path_real = raw_path.resolve(strict=True)
        except OSError:
            return {}
        if not path_real.is_relative_to(base_real):
            return {}
    else:
        if any(p.is_symlink() for p in (*path.parents, path)):
            return {}
        try:
            path_real = path.resolve(strict=True)
        except OSError:
            return {}
    model = ET.parse(path_real)
    masses: dict[str, float] = {}
    for link in model.findall("link"):
        name = link.attrib["name"]
        mass_node = link.find("inertial/mass")
        if mass_node is not None and "value" in mass_node.attrib:
            val = float(mass_node.attrib["value"])
            if math.isfinite(val) and val > 0.0:
                masses[name] = val
                continue
        if "mount" in name or "bracket" in name:
            masses[name] = 0.15
    return masses


def _part(part: Any) -> np.ndarray:
    if not isinstance(part, dict):
        vertices = getattr(part, "vertices_local_m", None)
        if vertices is None or not len(vertices):
            vertices = getattr(part, "vertices_link_m", part)
        return np.asarray(vertices, dtype=float)
    vertices = next((v for v in (part.get("vertices_local_m"), part.get("vertices_link_m"), part.get("vertices"))
                     if v is not None and len(v) > 0), None)
    if vertices is not None:
        points = np.asarray(vertices, dtype=float)
    elif part.get("shape") == "cylinder":
        r, length = part["size"]
        points = np.array([(r * math.cos(a), r * math.sin(a), z)
                           for a in np.arange(32) * math.tau / 32 for z in (-length / 2, length / 2)])
    else:
        points = _CORNERS * part.get("bbox_extents_m", part.get("size", part.get("size_m")))
    if "pose" in part:
        transform = _pose_to_mat(part["pose"])
        return points @ transform[:3, :3].T + transform[:3, 3]
    return points + np.asarray(part.get("center_m", (0, 0, 0)))


def _hull_faces(points: np.ndarray) -> np.ndarray:
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise InvalidContractError("invalid collider points")
    extent = float(np.ptp(points, axis=0).max())
    if extent <= 0:
        raise InvalidContractError("empty collider")
    vertices = (points - points[0]) / extent
    b = int(np.linalg.norm(vertices, axis=1).argmax())
    normals = np.cross(vertices[b], vertices)
    c = int(np.linalg.norm(normals, axis=1).argmax())
    if np.linalg.norm(normals[c]) < 1e-12:
        raise InvalidContractError("collinear collider")
    heights = vertices @ normals[c]
    d = int(abs(heights).argmax())
    if abs(heights[d]) < 1e-12:
        return np.array([[0, i - 1, i] for i in range(2, len(points))])
    initial = (0, b, c, d)
    center = vertices[list(initial)].mean(axis=0)
    faces = []
    for i, j, k in itertools.combinations(initial, 3):
        normal = np.cross(vertices[j] - vertices[i], vertices[k] - vertices[i])
        faces.append((i, k, j) if normal @ (center - vertices[i]) > 0 else (i, j, k))
    for index, point in enumerate(vertices):
        if index in initial:
            continue
        a, u, v = vertices[np.asarray(faces).T]
        face_normals = np.cross(u - a, v - a)
        normal_lens = np.linalg.norm(face_normals, axis=1)
        safe_lens = np.where(normal_lens > 1e-12, normal_lens, 1.0)
        visible = (np.einsum("ij,ij->i", face_normals, point - a) / safe_lens) > 1e-6
        if not visible.any() or visible.all():
            continue
        horizon = set()
        retained = []
        for face, remove in zip(faces, visible, strict=True):
            if not remove:
                retained.append(face)
                continue
            for edge in itertools.pairwise((*face, face[0])):
                if edge[::-1] in horizon:
                    horizon.remove(edge[::-1])
                else:
                    horizon.add(edge)
        if not horizon:
            continue
        faces = retained + [(i, j, index) for i, j in sorted(horizon)]
    return np.asarray(faces)


def _object_shapes(obj: dict[str, Any]) -> list[np.ndarray]:
    scale = np.asarray(obj.get("scale", 1.0), dtype=float)
    if obj.get("urdf_path"):
        geometry = load_urdf_collision_geometry(obj["urdf_path"], allowed_root=obj.get("urdf_root"))
        span = 1.0
        if "rescale_span_m" in obj:
            original_span = geometry.bbox_extents_m[1]
            geometry = rescale_collision_geometry_to_span_m(geometry, obj["rescale_span_m"])
            span = geometry.bbox_extents_m[1] / original_span
        model = ET.parse(geometry.urdf_path)
        joints = {node.attrib["name"]: _joint(node) for node in model.findall("joint")}
        frames = _frames(geometry.root_link, np.eye(4), joints, {})
        shapes = []
        for piece in geometry.pieces:
            frame = frames[piece.link_name]
            shapes.append((np.asarray(piece.vertices_link_m) @ frame[:3, :3].T + frame[:3, 3] * span) * scale)
        return shapes
    parts = obj.get("mesh_pieces") or obj.get("parts") or (obj,)
    return [_part(part) * scale for part in parts]


@dataclass
class _Robot:
    joints: dict[str, _Joint]
    names: tuple[str, ...]
    paths: dict[str, str]
    previous: tuple[float, ...]
    signs: tuple[float, ...] = ()
    usd_to_joint: dict[str, str] | None = None
    art_view: Any = None
    dof_joints: tuple[str, ...] = ()
    joint_to_dof: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if not self.signs:
            self.signs = (1.0,) * len(self.names)

    def bind_articulation(self) -> None:
        if self.art_view is None:
            return
        mapping = self.usd_to_joint or {}
        resolved: list[str] = []
        for raw_name in self.art_view.dof_names:
            text = str(raw_name)
            short = text.rsplit("/", 1)[-1]
            joint_name = mapping.get(text) or mapping.get(short)
            if joint_name is None:
                if text in self.joints:
                    joint_name = text
                elif short in self.joints:
                    joint_name = short
            if joint_name is None or joint_name not in self.joints:
                raise InvalidContractError(f"unmapped articulation dof {text!r}")
            resolved.append(joint_name)
        self.dof_joints = tuple(resolved)
        self.joint_to_dof = {name: idx for idx, name in enumerate(self.dof_joints)}

    def invalidate_view(self) -> None:
        self.art_view = None
        self.joint_to_dof = None

    def _apply_drives(self, targets: dict[str, float]) -> None:
        for name, angle in targets.items():
            self.joints[name].drive.Set(math.degrees(angle))

    def set_joint_state(self, row: tuple[float, ...]) -> None:
        raw = {
            name: float(np.clip(angle * sign, *self.joints[name].limits))
            for name, angle, sign in zip(self.names, row, self.signs, strict=True)
        }
        targets = _targets(self.joints, raw)
        if self.art_view is not None and self.dof_joints:
            vec = np.asarray([[targets[name] for name in self.dof_joints]], dtype=np.float32)
            try:
                self.art_view.set_joint_positions(vec)
                self.art_view.set_joint_velocities(np.zeros_like(vec))
            except AttributeError:
                pass
        self.command(row)
        self.previous = tuple(float(v) for v in row)

    def command(self, row: tuple[float, ...]) -> None:
        raw = {
            name: float(np.clip(angle * sign, *self.joints[name].limits))
            for name, angle, sign in zip(self.names, row, self.signs, strict=True)
        }
        targets = _targets(self.joints, raw)
        if self.art_view is not None and self.dof_joints:
            vec = np.ascontiguousarray(
                [[targets[name] for name in self.dof_joints]],
                dtype=np.float32,
            )
            try:
                self.art_view.set_joint_position_targets(vec)
                return
            except AttributeError:
                self.invalidate_view()
        self._apply_drives(targets)

    def read_view_positions(self) -> np.ndarray | None:
        if self.art_view is None or self.joint_to_dof is None:
            return None
        try:
            raw_pos = self.art_view.get_joint_positions()
            if raw_pos is None:
                raise AttributeError("invalid articulation view")
            pos = np.asarray(raw_pos, dtype=float).reshape(-1)
            if pos.size < len(self.dof_joints) or not np.all(np.isfinite(pos)):
                raise AttributeError("invalid articulation positions")
            return pos
        except AttributeError:
            self.invalidate_view()
            return None

    def read(
        self,
        transforms: dict[str, np.ndarray],
        hz: float,
        *,
        reset_velocity: bool = False,
        measured_pos: np.ndarray | None = None,
    ) -> tuple[tuple, tuple]:
        pos = measured_pos if measured_pos is not None else self.read_view_positions()
        if pos is not None and self.joint_to_dof is not None:
            q_list: list[float] = []
            qd_list: list[float] = []
            for name, previous, sign in zip(self.names, self.previous, self.signs, strict=True):
                idx = self.joint_to_dof[name]
                val = float(pos[idx]) * sign
                q_list.append(val)
                qd_list.append(0.0 if reset_velocity else (val - previous) * hz)
            self.previous = tuple(q_list)
            return self.previous, tuple(qd_list)
        q, qd = [], []
        for name, previous, sign in zip(self.names, self.previous, self.signs, strict=True):
            joint = self.joints[name]
            parent = transforms[self.paths[joint.parent]] @ joint.origin
            child = transforms[self.paths[joint.child]]
            rotation = joint.frame.T @ parent[:3, :3].T @ child[:3, :3] @ joint.frame
            prev_urdf = previous * sign
            delta = math.remainder(math.atan2(rotation[1, 0], rotation[0, 0]) - prev_urdf, math.tau)
            q.append((prev_urdf + delta) * sign)
            qd.append(0.0 if reset_velocity else delta * sign * hz)
        self.previous = tuple(q)
        return self.previous, tuple(qd)


class PhysxRig:
    def __init__(self, runtime: Any, scene: CompiledSceneSpec) -> None:
        self.rt = runtime
        self.scene = scene
        self.workbench = getattr(scene, "workbench_meshes", None)
        self.physics = runtime.physics
        self.schema = runtime.schema
        self.geom = runtime.geom
        self.gf = runtime.gf
        self.robots: list[_Robot] = []
        self.links: dict[int, str] = {}
        self.hand: set[int] = set()
        self.base_links: set[int] = set()
        self.arm_links: set[int] = set()
        self.table_links: set[int] = set()
        self.robot_index: dict[int, int] = {}
        self.arm_contact_n: list[float] = []
        self.robot_table_contact_n: list[float] = []
        self.hand_net_force_n: list[list[float]] = []
        self.hand_scalar_force_n: list[list[float]] = []
        self.objects: dict[int, int] = {}
        self.object_views: list[Any] = []
        self.pose_ticks: list[int] = []
        self.pose_history: list[list[list[float]]] = []
        self.pose_stride = getattr(scene, "task_metadata", {}).get("pose_stride", 0)
        if type(self.pose_stride) is not int or self.pose_stride < 0:
            raise InvalidContractError("pose_stride must be a nonnegative integer")
        self.target = {index: i for i, index in enumerate(scene.target_indices)}
        self.vertices: list[np.ndarray] = []
        self.pairs: set[tuple[int, int]] = set()
        self.max_penetration_m = 0.0
        self.max_penetration_tick: int | None = None
        self.hand_history: list[list] = []
        self.pair_history: list[list] = []
        self.subscription: Any = None
        self.world: Any = None
        self.stage: Any = None
        self.material: Any = None
        self.pad_material: Any = None
        self.settled_spawn_poses: np.ndarray | None = None
        self.drop_trajectory: list[list[list[float]]] = []
        self.roots: list[str] = []
        self.state: SimStateSnapshot

    def close(self) -> None:
        try:
            if self.subscription is not None:
                if hasattr(self.subscription, "unsubscribe"):
                    self.subscription.unsubscribe()
                self.subscription = None
            if self.world is not None:
                scene_reg = getattr(self.world, "scene", None)
                if scene_reg is not None and hasattr(scene_reg, "clear"):
                    scene_reg.clear()
                self.world.stop()
        finally:
            if self.stage is not None:
                for path in self.roots:
                    self.stage.RemovePrim(path)
            self.world = None
            self.stage = None
            self.material = None
            self.pad_material = None

    def _id(self, path: str) -> int:
        sdf = getattr(self.rt, "sdf", None)
        target = sdf.Path(path) if sdf is not None and hasattr(sdf, "Path") else path
        return int(self.rt.tools.sdfPathToInt(target))

    def _report(self, prim: Any) -> None:
        self.schema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)

    def _collider(self, prim: Any, material: Any = None) -> None:
        self.physics.CollisionAPI.Apply(prim)
        col = self.schema.PhysxCollisionAPI.Apply(prim)
        col.CreateContactOffsetAttr(0.001)
        col.CreateRestOffsetAttr(0.0)
        bound = self.material if material is None else material
        if bound is None:
            return
        self.rt.shade.MaterialBindingAPI.Apply(prim).Bind(
            bound,
            self.rt.shade.Tokens.strongerThanDescendants,
            "physics",
        )

    def _body(self, path: str, transform: np.ndarray, shapes: list[np.ndarray],
              mass: float, material: Any = None, *, fixed: bool = False) -> Any:
        body = self.geom.Xform.Define(self.stage, path)
        body.AddTransformOp().Set(self.gf.Matrix4d(transform.T.tolist()))
        prim = body.GetPrim()
        rigid = self.physics.RigidBodyAPI.Apply(prim)
        if fixed:
            rigid.CreateKinematicEnabledAttr(True)
        else:
            self.physics.MassAPI.Apply(prim).CreateMassAttr(mass)
            solver = self.schema.PhysxRigidBodyAPI.Apply(prim)
            solver.CreateSolverPositionIterationCountAttr(16)
            solver.CreateSolverVelocityIterationCountAttr(4)
            solver.CreateSleepThresholdAttr(0.0)
        self._report(prim)
        for i, points in enumerate(shapes):
            mesh = self.geom.Mesh.Define(self.stage, f"{path}/shape{i}")
            mesh.CreatePointsAttr([self.gf.Vec3f(*map(float, point)) for point in points.tolist()])
            faces = _hull_faces(points)
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr([int(v) for v in faces.ravel().tolist()])
            mesh.CreateSubdivisionSchemeAttr("none")
            self._collider(mesh.GetPrim(), material=material)
            self.physics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        return prim

    def _quat(self, rotation: np.ndarray) -> Any:
        w, x, y, z = map(float, _rot_to_quat(rotation))
        return self.gf.Quatf(w, self.gf.Vec3f(x, y, z))

    def _joint_prim(
        self,
        path: str,
        joint: _Joint,
        paths: dict[str, str],
        finger: bool,
        screened: tuple[str, str] | None = None,
    ) -> None:
        if joint.limits:
            api = self.physics.RevoluteJoint.Define(self.stage, path)
            api.CreateAxisAttr("Z")
            api.CreateLowerLimitAttr(float(math.degrees(joint.limits[0])))
            api.CreateUpperLimitAttr(float(math.degrees(joint.limits[1])))
            drive = self.physics.DriveAPI.Apply(api.GetPrim(), "angular")
            metadata = self.scene.task_metadata
            smooth = metadata.get("smooth_drive", False)
            if not isinstance(smooth, bool):
                raise InvalidContractError("smooth_drive must be a boolean")
            if metadata.get("environment_id") == "tabletop_v1":
                smooth = False
            stiffness, damping, cap_rad_s, armature = _drive_profile(finger, smooth, screened)
            drive.CreateTypeAttr("force" if finger else "acceleration")
            drive.CreateStiffnessAttr(math.radians(stiffness))
            drive.CreateDampingAttr(math.radians(damping))
            if finger:
                max_force = min(0.85, joint.effort) if joint.effort else 0.85
                drive.CreateMaxForceAttr(float(max_force))
            elif joint.effort:
                drive.CreateMaxForceAttr(float(joint.effort))
            ph = self.schema.PhysxJointAPI.Apply(api.GetPrim())
            ph.CreateMaxJointVelocityAttr(math.degrees(cap_rad_s))
            if armature is not None:
                ph.CreateArmatureAttr(armature)
            joint.drive = drive.CreateTargetPositionAttr()
        else:
            api = self.physics.FixedJoint.Define(self.stage, path)
        api.CreateBody0Rel().SetTargets([paths[joint.parent]])
        api.CreateBody1Rel().SetTargets([paths[joint.child]])
        api.CreateLocalPos0Attr(self.gf.Vec3f(*map(float, joint.origin[:3, 3])))
        api.CreateLocalRot0Attr(self._quat(joint.origin[:3, :3] @ joint.frame))
        api.CreateLocalRot1Attr(self._quat(joint.frame))

    def _filter(self, a: str, b: str) -> None:
        prim = self.stage.GetPrimAtPath(a)
        self.physics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(b)

    def _filter_robot_pairs(
        self, joints: dict[str, _Joint], paths: dict[str, str], arm_links: set[str], palm_link: str
    ) -> None:
        filtered: set[tuple[str, str]] = set()

        def mark(a: str, b: str) -> None:
            if a == b:
                return
            pair = (a, b) if a < b else (b, a)
            if pair not in filtered:
                filtered.add(pair)
                self._filter(paths[pair[0]], paths[pair[1]])

        parent_of = {j.child: j.parent for j in joints.values()}
        children_of: dict[str, list[str]] = {}
        for j in joints.values():
            children_of.setdefault(j.parent, []).append(j.child)
            mark(j.parent, j.child)
            gp = parent_of.get(j.parent)
            if gp:
                mark(gp, j.child)

        palm = palm_link if palm_link in paths else ""
        digit_roots = [ch for ch in children_of.get(palm, ()) if ch not in arm_links] if palm else []
        if not digit_roots:
            digit_roots = [
                link_name for link_name, p_name in parent_of.items()
                if link_name not in arm_links and p_name in arm_links
            ]
        digit_nodes: dict[int, list[tuple[str, int]]] = {}
        for digit_id, link_name in enumerate(digit_roots):
            queue = [(link_name, 1)]
            while queue:
                node, depth = queue.pop(0)
                digit_nodes.setdefault(digit_id, []).append((node, depth))
                for ch in children_of.get(node, ()):
                    if ch not in arm_links:
                        queue.append((ch, depth + 1))

        proximal_non_thumb: list[str] = []
        for entries in digit_nodes.values():
            for i, (a, _) in enumerate(entries):
                for b, _ in entries[i + 1 :]:
                    mark(a, b)
            for node, depth in entries:
                lower = node.lower()
                is_thumb = "thumb" in lower
                if palm:
                    if is_thumb:
                        if lower.endswith("thumb_link2") or (depth <= 1 and not lower.endswith(("link2", "link3", "link4"))):
                            mark(palm, node)
                    elif not lower.endswith(("link2", "link3", "link4")) or depth <= 1:
                        mark(palm, node)
                if not is_thumb and (depth <= 1 or "link1" in lower or "spread" in lower):
                    proximal_non_thumb.append(node)
        for i, a in enumerate(proximal_non_thumb):
            for b in proximal_non_thumb[i + 1 :]:
                mark(a, b)

    def _build_robot(self, index: int, emb: Any, initial: tuple[float, ...], source: _RobotSource) -> None:
        source_path, allowed_root = source
        if self.workbench is None and self.scene.task_metadata.get("require_urdf"):
            if source_path is None or source_path.is_symlink():
                raise InvalidContractError("missing physical robot model")
            model = probe_robot_embodiment_urdf(source_path, allowed_root=allowed_root)
            if model["sha256"] != self.scene.embodiment_urdf_sha256s[index]:
                raise InvalidContractError("robot model differs from compiled scene")
        root, joints, shapes = _robot(emb, source)
        masses = _robot_masses(emb, source)
        resolve = _workbench_joint_name if self.workbench is not None else _resolve_joint_name
        resolved = [resolve(name, emb.side, joints) for name in emb.joint_names]
        missing = [
            orig for orig, target in zip(emb.joint_names, resolved, strict=True)
            if target is None
        ]
        if missing:
            raise InvalidContractError(
                f"embodiment joint layout differs from robot URDF {source_path}: "
                f"missing={missing} available={sorted(joints)}"
            )
        names = tuple(target for target in resolved if target is not None)
        if self.workbench is not None and len(set(names)) != len(names):
            raise InvalidContractError("duplicate workbench joint mapping")
        signs = tuple(
            -1.0
            if (
                e_lo >= -1e-3
                and e_hi > 0.1
                and joints[u_name].limits is not None
                and joints[u_name].limits[1] <= 1e-3
                and joints[u_name].limits[0] < -0.1
            )
            else 1.0
            for u_name, (e_lo, e_hi) in zip(names, emb.joint_limits_rad, strict=True)
        )
        q = tuple(float(np.clip(v, *limit)) for v, limit in zip(initial, emb.joint_limits_rad, strict=True))
        angles = _targets(
            joints,
            {
                u_name: float(np.clip(v * sign, *joints[u_name].limits))
                for u_name, v, sign in zip(names, q, signs, strict=True)
            },
        )
        base = _pose_to_mat(emb.base_pose_world)
        frames = _frames(root, base, joints, angles)
        side_root = f"/World/{emb.side}"
        if side_root not in self.roots:
            self.roots.append(side_root)
            self.geom.Xform.Define(self.stage, side_root)
        prefix = f"{side_root}/robot{index}"
        self.geom.Xform.Define(self.stage, prefix)
        paths = {name: f"{prefix}/link{i}_{re.sub('[^A-Za-z0-9_]', '_', name)}"
                 for i, name in enumerate(frames)}
        arm = set(names[:emb.arm_dof])
        palm_candidates = (
            emb.palm_link,
            emb.palm_link.removeprefix(emb.side + "_"),
            f"{emb.side}_hand_link",
            "palm",
        )
        palm_key = next((cand for cand in palm_candidates if cand in paths), emb.palm_link)
        base_links, hand_links, arm_links = _link_groups(root, palm_key, joints)
        arm_children = {j.child for j in joints.values() if j.name in arm}
        for name, pose in frames.items():
            path = paths[name]
            is_hand = name in hand_links
            default_mass = 0.05 if is_hand and name not in arm_children else 1.0
            mass = masses.get(name, default_mass)
            mat = self.pad_material if is_hand else self.material
            prim = self._body(path, pose, shapes.get(name, []), mass, material=mat)
            if self.workbench is not None:
                self.schema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            actor = self._id(path)
            self.links[actor] = path
            self.robot_index[actor] = index
            if name in base_links:
                self.base_links.add(actor)
            if is_hand:
                self.hand.add(actor)
            elif name in arm_links:
                self.arm_links.add(actor)
        anchor = self.physics.FixedJoint.Define(self.stage, prefix + "/anchor")
        anchor.CreateBody1Rel().SetTargets([paths[root]])
        anchor.CreateLocalPos0Attr(self.gf.Vec3f(*map(float, base[:3, 3])))
        anchor.CreateLocalRot0Attr(self._quat(base[:3, :3]))
        self.physics.ArticulationRootAPI.Apply(anchor.GetPrim())
        articulation = self.schema.PhysxArticulationAPI.Apply(anchor.GetPrim())
        articulation.CreateEnabledSelfCollisionsAttr(self.workbench is None)
        articulation.CreateSleepThresholdAttr(0.0)
        articulation.CreateSolverPositionIterationCountAttr(16)
        articulation.CreateSolverVelocityIterationCountAttr(4)
        used_prim_names = {"anchor", *(p.rsplit("/", 1)[-1] for p in paths.values())}
        usd_to_joint: dict[str, str] = {}
        screened = _screened_rig(emb, source_path)
        if screened and self.workbench is not None:
            expected_id = f"{self.scene.task_metadata.get('right_hand')}_{emb.side}"
            if source_path is None or source_path.stem != expected_id or emb.embodiment_id != expected_id:
                raise InvalidContractError("screened workbench assembly identity mismatch")
        for i, joint in enumerate(joints.values()):
            clean = re.sub("[^A-Za-z0-9_]", "_", joint.name)
            if not clean or clean[0].isdigit() or clean in used_prim_names:
                clean = f"joint_{i}_{clean}"
            while clean in used_prim_names:
                clean = f"j_{i}_{clean}"
            used_prim_names.add(clean)
            usd_to_joint[clean] = joint.name
            finger = joint.name not in arm
            self._joint_prim(f"{prefix}/{clean}", joint, paths, finger, screened)
            if self.workbench is not None and joint.limits:
                prim = self.stage.GetPrimAtPath(f"{prefix}/{clean}")
                state = self.schema.JointStateAPI.Apply(prim, "angular")
                state.CreatePositionAttr(math.degrees(angles[joint.name]))
                state.CreateVelocityAttr(0.0)
        self._filter_robot_pairs(joints, paths, arm_links | (base_links - hand_links), palm_key)
        robot = _Robot(joints, names, paths, q, signs, usd_to_joint=usd_to_joint)
        robot.command(q)
        if getattr(self.rt, "Articulation", None) is not None:
            robot.art_view = self.world.scene.add(
                self.rt.Articulation(prim_paths_expr=prefix, name=f"robot_{index}", reset_xform_properties=False)
            )
        self.robots.append(robot)

    def _validate_drop_zone(self, drop_zone: Any) -> tuple[tuple[float, float], tuple[float, float]]:
        if not isinstance(drop_zone, (list, tuple)) or len(drop_zone) != 2:
            raise InvalidContractError("drop_zone_xy_m must be a 2-element sequence of (x, y) bounds")
        lo, hi = drop_zone[0], drop_zone[1]
        if (
            not isinstance(lo, (list, tuple)) or len(lo) != 2
            or not isinstance(hi, (list, tuple)) or len(hi) != 2
        ):
            raise InvalidContractError("drop_zone_xy_m corners must be 2-element sequences")
        vals = (lo[0], lo[1], hi[0], hi[1])
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
            raise InvalidContractError("drop_zone_xy_m coordinates must be finite numbers")
        x0, y0, x1, y1 = (float(v) for v in vals)
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x0 >= x1 or y0 >= y1:
            raise InvalidContractError("drop_zone_xy_m must satisfy finite x0 < x1 and y0 < y1")
        return ((x0, y0), (x1, y1))

    def _build_drop_walls(self, drop_zone: Any, wall_height_m: float) -> list[str]:
        (x0, y0), (x1, y1) = self._validate_drop_zone(drop_zone)
        if isinstance(wall_height_m, bool) or not isinstance(wall_height_m, (int, float)):
            raise InvalidContractError("drop_wall_height_m must be a positive finite number")
        wall_h = float(wall_height_m)
        if not math.isfinite(wall_h) or wall_h <= 0.0:
            raise InvalidContractError("drop_wall_height_m must be a positive finite number")
        thickness = 0.05
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        sx, sy = x1 - x0, y1 - y0
        base = float(self.scene.table_height_m)
        rim = float(self.scene.task_metadata.get("box_rim_z_m", base))
        wall_h -= rim - base
        if wall_h <= 0.0:
            return []
        cz = rim + wall_h * 0.5
        specs = (
            (x0 - thickness * 0.5, cy, cz, thickness, sy + 2.0 * thickness, wall_h),
            (x1 + thickness * 0.5, cy, cz, thickness, sy + 2.0 * thickness, wall_h),
            (cx, y0 - thickness * 0.5, cz, sx + 2.0 * thickness, thickness, wall_h),
            (cx, y1 + thickness * 0.5, cz, sx + 2.0 * thickness, thickness, wall_h),
        )
        wall_paths: list[str] = []
        for idx, (wx, wy, wz, dx_w, dy_w, dz_w) in enumerate(specs):
            path = f"/World/DropWall{idx}"
            wall = self.geom.Cube.Define(self.stage, path)
            wall.CreateSizeAttr(1.0)
            wall.AddTranslateOp().Set(self.gf.Vec3d(wx, wy, wz))
            wall.AddScaleOp().Set(self.gf.Vec3f(dx_w, dy_w, dz_w))
            self._collider(wall.GetPrim())
            wall_paths.append(path)
        return wall_paths

    def _read_object_poses(self) -> tuple[Pose7D, ...]:
        if len(self.object_views) == len(self.objects) and len(self.objects) > 0:
            try:
                pose_list: list[Pose7D] = []
                for view in self.object_views:
                    xyz_arr, quat_arr = view.get_world_poses()
                    if xyz_arr is None or quat_arr is None:
                        raise AttributeError("invalid rigid prim view")
                    xyz = np.asarray(xyz_arr, dtype=float).reshape(-1)
                    quat = np.asarray(quat_arr, dtype=float).reshape(-1)
                    if xyz.size < 3 or quat.size < 4 or not (np.all(np.isfinite(xyz[:3])) and np.all(np.isfinite(quat[:4]))):
                        raise AttributeError("nonfinite rigid prim view")
                    norm = float(np.linalg.norm(quat[:4]))
                    quat_u = quat[:4] / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                    pose_list.append(Pose7D((float(xyz[0]), float(xyz[1]), float(xyz[2])),
                                            (float(quat_u[0]), float(quat_u[1]), float(quat_u[2]), float(quat_u[3]))))
                return tuple(pose_list)
            except AttributeError:
                self.object_views.clear()
                self._restore_usd_sync()
        cache = self.geom.XformCache()
        return tuple(
            _mat_to_pose(np.asarray(
                cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f"/World/Object{i}")),
                dtype=float,
            ).T)
            for i in range(len(self.objects))
        )

    def _restore_usd_sync(self) -> None:
        ctx = getattr(self, "_phys_context", None)
        if ctx is not None and hasattr(ctx, "set_physx_update_transformations_settings"):
            ctx.set_physx_update_transformations_settings(update_to_usd=True, update_velocities_to_usd=True)

    def _build_fixtures(self, metadata: dict[str, Any]) -> None:
        for path, (center, size) in _confined_fixtures(metadata).items():
            if path.endswith("/bottom") and "box_floor_z_m" in metadata:
                # INVARIANT: Extend the collision slab downward without changing the support plane.
                center = center - np.array([0., 0., .025])
                size = size + np.array([0., 0., .05])
            panel = self.geom.Cube.Define(self.stage, path)
            panel.CreateSizeAttr(1.0)
            panel.AddTranslateOp().Set(self.gf.Vec3d(*map(float, center)))
            panel.AddScaleOp().Set(self.gf.Vec3f(*map(float, size)))
            prim = panel.GetPrim()
            self.physics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
            self._collider(prim)
            self._report(prim)
            self.links[self._id(path)] = path
            self.roots.append(path)

    def _build_table(self) -> None:
        if self.workbench is None:
            table = self.geom.Cube.Define(self.stage, _TABLE)
            table.CreateSizeAttr(1.0)
            table.AddTranslateOp().Set(self.gf.Vec3d(0.0, 0.0, -0.035))
            table.AddScaleOp().Set(self.gf.Vec3f(1.6, 1.6, 0.07))
            self._collider(table.GetPrim())
            self.links[self._id(_TABLE)] = _TABLE
            return
        self.geom.Xform.Define(self.stage, _TABLE)
        for name in ("Worktop", "Frame", "Feet"):
            geometry = self.workbench[name]
            path = f"{_TABLE}/{name}"
            mesh = self.geom.Mesh.Define(self.stage, path)
            mesh.CreatePointsAttr([self.gf.Vec3f(*map(float, point)) for point in geometry.vertices])
            mesh.CreateFaceVertexCountsAttr([3] * len(geometry.faces))
            mesh.CreateFaceVertexIndicesAttr(geometry.faces.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            self._collider(mesh.GetPrim())
            self.physics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
            self.links[self._id(path)] = path
        path = f"{_TABLE}/Floor"
        floor = self.geom.Cube.Define(self.stage, path)
        floor.CreateSizeAttr(1.0)
        settings = getattr(self.scene, "physics", {})
        floor.AddTranslateOp().Set(self.gf.Vec3d(*settings.get("floor_center_m", (0.33, 0.0, -0.55))))
        floor.AddScaleOp().Set(self.gf.Vec3f(*settings.get("floor_size_m", (60.0, 60.0, 0.04))))
        self._collider(floor.GetPrim())
        self.links[self._id(path)] = path

    def _clear_contacts(self) -> None:
        self.forces = {actor: np.zeros(3) for actor in self.links}
        self.hand_loads = {actor: np.zeros(3) for actor in self.hand}
        self.hand_scalar_n = np.zeros(len(self.scene.embodiments))
        self.arm_load_n = 0.0
        self.table_load_n = 0.0
        self.penetration_m = 0.0
        self.object_depth = np.zeros(len(self.objects))
        self.object_support = np.zeros(len(self.objects))
        self.fixture_load = np.zeros(len(self.objects))
        self.hand_targets: list[set[int]] = [set() for _ in self.scene.embodiments]
        self.hand_force = np.zeros(len(self.target))
        self.pair_force = np.zeros((len(self.target), len(self.target)))

    def _record_contact_loads(self) -> None:
        net_vec = np.zeros((len(self.hand_scalar_n), 3))
        for actor in sorted(self.hand):
            net_vec[self.robot_index[actor]] += self.hand_loads[actor]
        net_n = np.linalg.norm(net_vec, axis=1)
        self.arm_contact_n.append(round(self.arm_load_n, 6))
        self.robot_table_contact_n.append(round(self.table_load_n, 6))
        self.hand_net_force_n.append(net_n.round(6).tolist())
        self.hand_scalar_force_n.append(self.hand_scalar_n.round(6).tolist())

    def _contacts(self, headers: Any, data: Any) -> None:
        for header in headers:
            a, b = header.actor0, header.actor1
            if a not in self.objects and a not in self.forces and hasattr(header, "collider0"):
                a = header.collider0
            if b not in self.objects and b not in self.forces and hasattr(header, "collider1"):
                b = header.collider1
            mount_a = a in self.table_links or self.links.get(a, "").startswith("/World/Fixture/")
            mount_b = b in self.table_links or self.links.get(b, "").startswith("/World/Fixture/")
            if (a in self.base_links and mount_b) or (b in self.base_links and mount_a):
                continue
            arm_pair = (
                (a in self.arm_links and (b in self.objects or mount_b or b in self.robot_index))
                or (b in self.arm_links and (a in self.objects or mount_a or a in self.robot_index))
            )
            start = header.contact_data_offset
            for k in range(start, start + header.num_contact_data):
                contact = data[k]
                impulse = contact.impulse
                if hasattr(impulse, "x"):
                    impulse = (impulse.x, impulse.y, impulse.z)
                force = np.asarray(impulse, dtype=float) * self.scene.hz
                depth = -float(contact.separation)
                if a in self.robot_index or b in self.robot_index:
                    self.penetration_m = max(self.penetration_m, depth)
                magnitude = float(np.linalg.norm(force))
                left, right = self.objects.get(a), self.objects.get(b)
                if arm_pair:
                    self.arm_load_n += magnitude
                for link, other, mount, sign in ((a, b, mount_b, -1), (b, a, mount_a, 1)):
                    idx = self.objects.get(link)
                    if idx is not None:
                        self.object_depth[idx] = max(self.object_depth[idx], depth)
                        if other in self.hand and magnitude > 0.:
                            self.hand_targets[self.robot_index[other]].add(idx)
                        if other in self.table_links or self.links.get(other, "").startswith("/World/Fixture/"):
                            self.object_support[idx] += magnitude
                            if other not in self.table_links:
                                self.fixture_load[idx] += magnitude
                    cross_hand = other in self.hand and self.robot_index.get(other) != self.robot_index.get(link)
                    if link in self.hand and (other in self.objects or mount or cross_hand):
                        self.hand_loads[link] += sign * force
                        self.hand_scalar_n[self.robot_index[link]] += magnitude
                    if link in self.robot_index and other in self.table_links:
                        self.table_load_n += magnitude
                if a in self.links and b in self.links:
                    if self.links[b].startswith("/World/Fixture/"):
                        self.forces[b] += force
                    elif self.links[a].startswith("/World/Fixture/"):
                        self.forces[a] -= force
                if left in self.target and b in self.forces:
                    self.forces[b] += force
                elif right in self.target and a in self.forces:
                    self.forces[a] -= force
                if left is not None and right is not None:
                    self.pairs.add((min(left, right), max(left, right)))
                    if left in self.target and right in self.target:
                        i, j = self.target[left], self.target[right]
                        self.pair_force[i, j] += magnitude
                        self.pair_force[j, i] += magnitude
                elif left in self.target and b in self.hand:
                    self.hand_force[self.target[left]] += magnitude
                elif right in self.target and a in self.hand:
                    self.hand_force[self.target[right]] += magnitude

    def _read_robots(self, reset_velocity: bool) -> tuple:
        had_views = all(r.art_view is not None and r.joint_to_dof is not None for r in self.robots)
        measured_list = [robot.read_view_positions() for robot in self.robots]
        if had_views and any(pos is None for pos in measured_list):
            self._restore_usd_sync()
        use_robot_views = all(pos is not None for pos in measured_list)
        if use_robot_views:
            links: dict[str, np.ndarray] = {}
        else:
            cache = self.geom.XformCache()

            def transform(path: str) -> np.ndarray:
                return np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path)), dtype=float).T

            links = {
                path: transform(path)
                for path in self.links.values()
                if path != _TABLE and not path.startswith((_TABLE + "/", "/World/Fixture/"))
            }
        q, qd = zip(
            *(
                robot.read(links, self.scene.hz, reset_velocity=reset_velocity, measured_pos=pos)
                for robot, pos in zip(self.robots, measured_list, strict=True)
            ),
            strict=True,
        )
        return q, qd, measured_list, links

    def _restore_home(self) -> None:
        if not self.robots:
            return
        homes = self.scene.initial_robot_q
        for robot, home in zip(self.robots, homes, strict=True):
            robot.set_joint_state(home)
        stationary = 0
        for tick in range(1, 501):
            self._clear_contacts()
            self.world.step(render=False)
            positions, velocities, _, _ = self._read_robots(False)
            error = max(float(np.max(np.abs(np.subtract(q, home))))
                        for q, home in zip(positions, homes, strict=True))
            speed = max(float(np.max(np.abs(v))) for v in velocities)
            stationary = stationary + 1 if error < 1e-3 and speed < 1e-3 else 0
            if stationary >= 21:
                return
            if tick >= 480 and not stationary:
                break
        raise InvalidContractError(f"home convergence failed (error={error:g}, speed={speed:g})")

    def _validate_settled_drop(self, metadata: dict[str, Any]) -> None:
        floor = float(metadata.get("box_floor_z_m", self.scene.table_height_m))
        xmin, xmax, ymax, drop = metadata.get("table_bounds", (0.0, 1.0, 0.5, 0.02))
        box = metadata.get("box_bounds_xy_m")
        for i, (pose, vertices) in enumerate(zip(self._read_object_poses(), self.vertices, strict=True)):
            x, y, z = pose.xyz_m
            if vertices.size:
                rot = _pose_to_mat(pose)[:3, :3]
                world_xy = vertices @ rot[:2].T + np.array([x, y])
                vmin_xy, vmax_xy = world_xy.min(axis=0), world_xy.max(axis=0)
                bottom = z + float(np.min(vertices @ rot[2]))
            else:
                vmin_xy = vmax_xy = np.array([x, y])
                bottom = z
            center_xy = .5 * (vmin_xy + vmax_xy)
            if not (xmin <= center_xy[0] <= xmax and abs(center_xy[1]) <= ymax
                    and bottom >= self.scene.table_height_m - drop):
                raise InvalidContractError(f"invalid settled drop: object {i} spilled")
            if box is not None and not (
                box[0][0] <= center_xy[0] <= box[1][0] and box[0][1] <= center_xy[1] <= box[1][1]
                and box[0][0] - .002 <= vmin_xy[0] and vmax_xy[0] <= box[1][0] + .002
                and box[0][1] - .002 <= vmin_xy[1] and vmax_xy[1] <= box[1][1] + .002
            ):
                raise InvalidContractError(f"invalid settled drop: object {i} outside box")
            if bottom <= floor - 0.002:
                raise InvalidContractError(f"invalid settled drop: object {i} below floor by {floor-bottom:g} m")

    def cold_reset(self) -> SimStateSnapshot:
        sources = _workbench_sources(self.scene) if self.workbench is not None else None
        self.robots.clear()
        self.links.clear()
        self.hand.clear()
        self.robot_index.clear()
        self.arm_links.clear()
        self.table_links.clear()
        self.base_links.clear()
        self.arm_contact_n.clear()
        self.robot_table_contact_n.clear()
        self.hand_net_force_n.clear()
        self.hand_scalar_force_n.clear()
        self.objects.clear()
        self.object_views.clear()
        self.pose_ticks.clear()
        self.pose_history.clear()
        self.vertices.clear()
        self.pairs.clear()
        self.hand_history.clear()
        self.pair_history.clear()
        self.max_penetration_m = 0.0
        self.max_penetration_tick = None
        self.rt.World.clear_instance()
        usd_ctx = getattr(self.rt, "usd_ctx", None)
        if usd_ctx is not None and hasattr(usd_ctx, "get_context"):
            ctx = usd_ctx.get_context()
            if hasattr(ctx, "new_stage"):
                ctx.new_stage()
        dt = 1.0 / self.scene.hz
        self.world = self.rt.World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
        self.stage = self.world.stage
        settings = getattr(self.scene, "physics", {})
        phys_context = self.world.get_physics_context()
        phys_context.set_gravity(settings.get("gravity_z_m_s2", -9.81))
        if hasattr(self.schema, "PhysxSceneAPI") and hasattr(phys_context, "get_current_physics_scene_prim"):
            scene_prim = phys_context.get_current_physics_scene_prim()
            if scene_prim is not None:
                self.schema.PhysxSceneAPI.Apply(scene_prim).CreateEnableEnhancedDeterminismAttr(True)
        self.roots = [_TABLE, "/World/ContactMaterial", "/World/PadMaterial"]
        self.material = self.rt.shade.Material.Define(self.stage, self.roots[1])
        material = self.physics.MaterialAPI.Apply(self.material.GetPrim())
        material.CreateStaticFrictionAttr(settings.get("static_friction", 0.85))
        material.CreateDynamicFrictionAttr(settings.get("dynamic_friction", 0.75))
        material.CreateRestitutionAttr(settings.get("restitution", 0.0))
        self.pad_material = self.rt.shade.Material.Define(self.stage, self.roots[2])
        pad_api = self.physics.MaterialAPI.Apply(self.pad_material.GetPrim())
        pad_api.CreateStaticFrictionAttr(settings.get("pad_static_friction", 1.23))
        pad_api.CreateDynamicFrictionAttr(settings.get("pad_dynamic_friction", 1.15))
        pad_api.CreateRestitutionAttr(settings.get("restitution", 0.0))
        metadata = getattr(self.scene, "metadata", self.scene.task_metadata)
        self.settled_spawn_poses = None
        self.drop_trajectory = []
        random_drop = metadata.get("clutter_generation") == "random_drop"
        record_drop_trace = bool(metadata.get("record_drop_trace", False))
        self._build_table()
        self.table_links = {actor for actor, path in self.links.items() if path.startswith(_TABLE)}
        self._build_fixtures(metadata)
        for i, emb in enumerate(self.scene.embodiments):
            source = _robot_path(emb) if sources is None else sources[i]
            q_init = self.scene.initial_robot_q[i]
            if random_drop and len(q_init) > 0:
                q_park = list(q_init)
                q_park[0] = float(q_park[0] + math.pi) if q_park[0] <= 0.0 else float(q_park[0] - math.pi)
                q_init = tuple(q_park)
            self._build_robot(i, emb, q_init, source)
        spawn_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for i, obj in enumerate(self.scene.objects):
            path = f"/World/Object{i}"
            self.roots.append(path)
            shapes = _object_shapes(obj)
            hidden = obj.get("hidden_props", {})
            fixed = bool(hidden.get("fixed", False))
            # INVARIANT: Workbench inertia and COM are scaled with the compiled mass, which can differ from the catalog mass.
            mass = float(hidden["mass_kg"] if self.workbench is not None and "mass_kg" in hidden
                         else obj.get("mass_kg", hidden.get("mass_kg", 0.25)))
            pose = _pose_to_mat(obj["spawn_pose"])
            if random_drop and ("box_floor_z_m" not in metadata or metadata.get("wall_adjacent_drop")):
                points = np.concatenate(shapes) @ pose[:3, :3].T + pose[:3, 3]
                lo, hi = points.min(axis=0), points.max(axis=0)
                floor = float(metadata.get("box_floor_z_m", self.scene.table_height_m))
                support = max((b[2] for a, b in spawn_boxes
                               if (lo[:2] < b[:2] + .004).all() and (hi[:2] > a[:2] - .004).all()),
                              default=floor)
                shift = support + .025 - lo[2]
                pose[2, 3] += shift
                lo[2] += shift
                hi[2] += shift
                spawn_boxes.append((lo, hi))
            body = self._body(path, pose, shapes, mass, fixed=fixed)
            if not fixed and self.workbench is not None:
                props = self.physics.MassAPI.Apply(body)
                com = (
                    float(hidden.get("com_x_m", 0.0)),
                    float(hidden.get("com_y_m", 0.0)),
                    float(hidden.get("com_z_m", 0.0)),
                )
                props.CreateCenterOfMassAttr(self.gf.Vec3f(*com) if any(com) else self.gf.Vec3f(0.0))
                props.CreateDiagonalInertiaAttr(self.gf.Vec3f(*obj["diagonal_inertia_kg_m2"]))
                props.CreatePrincipalAxesAttr(self.gf.Quatf(1.0))
            elif not fixed and any(k in hidden for k in ("com_x_m", "com_y_m", "com_z_m")):
                props = self.physics.MassAPI.Apply(body)
                props.CreateCenterOfMassAttr(self.gf.Vec3f(
                    float(hidden.get("com_x_m", 0.0)),
                    float(hidden.get("com_y_m", 0.0)),
                    float(hidden.get("com_z_m", 0.0)),
                ))
            self.objects[self._id(path)] = i
            self.vertices.append(np.concatenate(shapes))
            if getattr(self.rt, "RigidPrim", None) is not None:
                self.object_views.append(
                    self.world.scene.add(
                        self.rt.RigidPrim(prim_paths_expr=path, name=f"object_{i}", reset_xform_properties=False)
                    )
                )
        drop_walls: list[str] = []
        drop_steps = 0
        post_steps = 0
        if random_drop:
            drop_zone = self._validate_drop_zone(metadata.get("drop_zone_xy_m", ((0.22, -0.26), (0.74, 0.26))))
            raw_wall_h = metadata.get("drop_wall_height_m", 0.55)
            if isinstance(raw_wall_h, bool) or not isinstance(raw_wall_h, (int, float)) or not math.isfinite(float(raw_wall_h)) or float(raw_wall_h) <= 0.0:
                raise InvalidContractError("drop_wall_height_m must be a positive finite number")
            raw_drop_steps = metadata.get("drop_settle_steps", 240)
            raw_post_steps = metadata.get("post_wall_settle_steps", 60)
            if type(raw_drop_steps) is not int or raw_drop_steps < 0:
                raise InvalidContractError("drop_settle_steps must be a non-negative integer")
            if type(raw_post_steps) is not int or raw_post_steps < 0:
                raise InvalidContractError("post_wall_settle_steps must be a non-negative integer")
            drop_steps = raw_drop_steps
            post_steps = raw_post_steps
            max_spawn_z = max((float(obj["spawn_pose"][2]) for obj in self.scene.objects), default=0.55)
            wall_h = max(
                float(raw_wall_h),
                max_spawn_z - float(self.scene.table_height_m) + 0.15,
            )
            drop_walls = self._build_drop_walls(drop_zone, wall_h)
            self.roots.extend(drop_walls)
        self._clear_contacts()
        interface = self.rt.physx.get_physx_simulation_interface()
        self.subscription = interface.subscribe_contact_report_events(self._contacts)
        self.world.reset()
        self._phys_context = phys_context
        self._restore_usd_sync()
        for robot in self.robots:
            robot.bind_articulation()
            robot.command(robot.previous)
        if random_drop:
            if record_drop_trace:
                self.drop_trajectory.append([list(p.to_tuple()) for p in self._read_object_poses()])
            for _ in range(drop_steps):
                self._clear_contacts()
                self.world.step(render=False)
                if record_drop_trace:
                    self.drop_trajectory.append([list(p.to_tuple()) for p in self._read_object_poses()])
            for wall_path in drop_walls:
                self.stage.RemovePrim(wall_path)
            self.roots = [p for p in self.roots if p not in drop_walls]
            for _ in range(post_steps):
                self._clear_contacts()
                self.world.step(render=False)
                if record_drop_trace:
                    self.drop_trajectory.append([list(p.to_tuple()) for p in self._read_object_poses()])
            self._restore_home()
            self._validate_settled_drop(metadata)
            self.settled_spawn_poses = np.asarray(
                [p.to_tuple() for p in self._read_object_poses()],
                dtype=np.float64,
            )
            self.max_penetration_m = 0.0
            self.max_penetration_tick = None
        else:
            settle_steps = int(metadata.get("settle_steps", 0))
            for _ in range(settle_steps):
                self._clear_contacts()
                self.world.step(render=False)
            if settle_steps > 0 and bool(metadata.get("settle_updates_spawn_poses", False)):
                settled = np.asarray(
                    [p.to_tuple() for p in self._read_object_poses()],
                    dtype=np.float64,
                )
                spawn_xyz = np.asarray(
                    [obj["spawn_pose"][:3] for obj in self.scene.objects],
                    dtype=np.float64,
                )
                max_shift = (
                    float(np.linalg.norm(settled[:, :3] - spawn_xyz, axis=1).max())
                    if len(settled) > 0 and len(settled) == len(spawn_xyz)
                    else 0.0
                )
                limit_shift = float(metadata.get("max_settle_shift_m", 0.15))
                if not math.isfinite(max_shift) or max_shift > limit_shift:
                    raise InvalidContractError(f"unstable settle shift {max_shift:.3f}m exceeds {limit_shift:.3f}m")
                self.settled_spawn_poses = settled
                self.max_penetration_m = 0.0
                self.max_penetration_tick = None
        for robot in self.robots:
            robot.read_view_positions()
        if self.object_views:
            self._read_object_poses()
        if all(r.art_view is not None for r in self.robots) and len(self.object_views) == len(self.objects):
            # INVARIANT: Disable USD transform sync only after post-drop views are confirmed valid.
            if hasattr(phys_context, "set_physx_update_transformations_settings"):
                phys_context.set_physx_update_transformations_settings(update_to_usd=False, update_velocities_to_usd=False)
        else:
            self._restore_usd_sync()
        self.pairs.clear()
        self._clear_contacts()
        return self._snapshot(0, reset_velocity=True)

    def _snapshot(self, tick: int, *, reset_velocity: bool = False) -> SimStateSnapshot:
        q, qd, measured_list, links = self._read_robots(reset_velocity)
        poses = self._read_object_poses()
        if self.pose_stride and tick % self.pose_stride == 0:
            frame = []
            for robot, emb, measured in zip(self.robots, self.scene.embodiments, measured_list, strict=True):
                if measured is not None:
                    angles = dict(zip(robot.dof_joints, measured, strict=True))
                    root = next(iter(robot.paths))
                    frames = _frames(root, _pose_to_mat(emb.base_pose_world), robot.joints, angles)
                    link_matrices = [frames[name] for name in robot.paths]
                else:
                    link_matrices = [links[path] for path in robot.paths.values()]
                frame.extend(list(_mat_to_pose(pose).to_tuple()) for pose in link_matrices)
            self.pose_ticks.append(tick)
            self.pose_history.append(frame)
        velocity = np.zeros((len(poses), 3))
        if tick:
            for i, (pose, previous) in enumerate(zip(poses, self.state.object_poses, strict=True)):
                velocity[i] = np.subtract(pose.xyz_m, previous.xyz_m) * self.scene.hz
                if i in self.target and (self.hand_force[self.target[i]] > 0. or np.linalg.norm(velocity[i]) > .01):
                    self.penetration_m = max(self.penetration_m, float(self.object_depth[i]))
        upward = np.zeros(len(self.robots))
        for actor in sorted(self.hand):
            upward[self.robot_index[actor]] += self.forces[actor][2]
        if self.penetration_m > self.max_penetration_m:
            self.max_penetration_m = self.penetration_m
            self.max_penetration_tick = int(tick)
        if self.scene.task_id == TaskId.T5:
            self.hand_history.append(self.hand_force.tolist())
            self.pair_history.append(self.pair_force.tolist())
        self._record_contact_loads()
        done = tick >= self.scene.max_steps
        link_names = tuple(self.links.values())
        link_forces = tuple(tuple(force.tolist()) for force in self.forces.values())
        if any(name.startswith("/World/Fixture/") for name in link_names):
            link_names += ("/World/TargetSupport/fixture",)
            link_forces += ((float(sum(self.fixture_load[i] for i in self.target)), 0.0, 0.0),)
        self.state = SimStateSnapshot(
            tick=tick, sim_time_s=tick / self.scene.hz, q_robots=q, qd_robots=qd,
            tau_robots=tuple(tuple(0.0 for _ in row) for row in q),
            hand_upward_force_n=tuple(upward.tolist()),
            hand_net_force_n=tuple(self.hand_net_force_n[-1]),
            hand_contact_targets=tuple(tuple(sorted(row)) for row in self.hand_targets),
            linear_velocity_m_s=tuple(tuple(row) for row in velocity.tolist()),
            external_support_n=tuple(self.object_support.tolist()),
            fixture_contact_n=tuple(self.fixture_load.tolist()),
            object_poses=poses, link_names=link_names, link_forces_n=link_forces,
            penetration_m=self.penetration_m, terminated=done, termination_reason="horizon_reached" if done else "",
        )
        return self.state

    def step(self, target_q: tuple[tuple[float, ...], ...]) -> SimStateSnapshot:
        had_views = all(r.art_view is not None for r in self.robots)
        for robot, row in zip(self.robots, target_q, strict=True):
            robot.command(row)
        if had_views and any(r.art_view is None for r in self.robots):
            self._restore_usd_sync()
        self._clear_contacts()
        self.world.step(render=False)
        return self._snapshot(self.state.tick + 1)

    def get_state(self) -> SimStateSnapshot:
        return self.state

    def export_record(self) -> dict[str, Any]:
        metadata = dict(self.scene.task_metadata)
        metadata.update(
            robot_arm_dofs=[emb.arm_dof for emb in self.scene.embodiments],
            arm_contact_n=self.arm_contact_n.copy(),
            robot_table_contact_n=self.robot_table_contact_n.copy(),
            hand_net_force_n=self.hand_net_force_n.copy(),
            hand_scalar_force_n=self.hand_scalar_force_n.copy(),
        )
        if self.pose_stride:
            metadata.update(link_pose_source="measured_joint_fk" if self.robots[0].art_view is not None else "usd",
                            link_pose_ticks=self.pose_ticks.copy(), link_poses_xyz_wxyz=self.pose_history.copy(),
                            robot_links=[list(robot.paths) for robot in self.robots])
        if self.scene.task_id == TaskId.T5:
            metadata.update(t5_body_hand_contact_n=self.hand_history.copy(),
                            t5_pair_contact_n=self.pair_history.copy())
        return dict(task_metadata=metadata, object_vertices_local=tuple(self.vertices),
                    object_pair_contacts=tuple(sorted(self.pairs)), max_penetration_m=self.max_penetration_m)

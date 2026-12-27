import hashlib
import itertools
import math
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from dg_contracts import BoundaryViolationError, InvalidContractError

from .models import UrdfCollisionGeometry, UrdfCollisionPiece


def _checked(path: Path, root: str | Path | None) -> Path:
    if root is not None:
        root_path = Path(root)
        if root_path.is_symlink():
            raise BoundaryViolationError(f"symlink in URDF root: {root_path}")
        boundary = root_path.resolve(strict=True)
        root_abs = root_path.absolute()
        path_abs = path.absolute()
        if path_abs.is_relative_to(root_abs):
            anchor = root_abs
        elif path_abs.is_relative_to(boundary):
            anchor = boundary
        else:
            raise BoundaryViolationError("path outside allowed root")
        cur = anchor
        depth = 0
        for part in path_abs.relative_to(anchor).parts:
            if part == ".":
                continue
            if part == "..":
                depth -= 1
                if depth < 0:
                    raise BoundaryViolationError("path escapes allowed root")
                cur = cur.parent
            else:
                depth += 1
                cur = cur / part
                if cur.is_symlink():
                    raise BoundaryViolationError(f"symlink in URDF path: {cur}")
        resolved = cur.resolve(strict=True)
        if resolved != boundary and boundary not in resolved.parents:
            raise BoundaryViolationError("path escapes allowed root")
        return resolved
    if ".." in path.parts:
        raise BoundaryViolationError("parent traversal in URDF path requires allowed_root")
    if path.is_symlink():
        raise BoundaryViolationError(f"symlink in URDF path: {path}")
    if path.parent.is_symlink():
        raise BoundaryViolationError(f"symlink in URDF parent: {path.parent}")
    return path.resolve(strict=True)


def _checked_mesh(directory: Path, mesh_rel: Path, root: str | Path | None) -> Path:
    if root is not None:
        return _checked(directory / mesh_rel, root)
    if mesh_rel.is_absolute():
        raise BoundaryViolationError("absolute mesh path requires allowed_root")
    if directory.is_symlink():
        raise BoundaryViolationError(f"symlink in URDF directory: {directory}")
    cur = directory
    depth = 0
    for part in mesh_rel.parts:
        if part == ".":
            continue
        if part == "..":
            depth -= 1
            if depth < -1:
                raise BoundaryViolationError("mesh path escapes URDF parent")
            cur = cur.parent
            if cur.is_symlink():
                raise BoundaryViolationError(f"symlink in mesh path: {cur}")
        else:
            depth += 1
            cur = cur / part
            if cur.is_symlink():
                raise BoundaryViolationError(f"symlink in mesh path: {cur}")
    return cur.resolve(strict=True)


def _model(path: Path) -> tuple[ET.Element, str, str]:
    data = path.read_bytes()
    model = ET.fromstring(data)
    links = {link.attrib["name"] for link in model.findall("link")}
    children = [node.attrib["link"] for node in model.findall("joint/child")]
    roots = links.difference(children)
    if len(roots) != 1 or len(children) != len(links) - 1:
        raise InvalidContractError("expected one rooted URDF link tree")
    return model, roots.pop(), hashlib.sha256(data).hexdigest()


def _vector(text: str) -> np.ndarray:
    values = np.array(text.split(), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise InvalidContractError("expected three finite coordinates")
    return values


def _origin(node: ET.Element) -> np.ndarray:
    result = np.eye(4)
    origin = node.find("origin")
    if origin is not None:
        result[:3, 3] = _vector(origin.get("xyz", "0 0 0"))
        roll, pitch, yaw = _vector(origin.get("rpy", "0 0 0"))
        for i, angle in enumerate((roll, pitch, yaw)):
            j, k = (i + 1) % 3, (i + 2) % 3
            rot = np.eye(3)
            rot[j, j] = rot[k, k] = math.cos(angle)
            rot[k, j], rot[j, k] = math.sin(angle), -math.sin(angle)
            result[:3, :3] = rot @ result[:3, :3]
    return result


def _frames(model: ET.Element, root: str) -> dict[str, np.ndarray]:
    edges: dict[str, list[tuple[str, np.ndarray]]] = {}
    for joint in model.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        edges.setdefault(parent, []).append((child, _origin(joint)))
    frames = {root: np.eye(4)}
    queue = [root]
    for parent in queue:
        for child, transform in edges.get(parent, ()):
            if child in frames:
                raise InvalidContractError("invalid URDF joint tree")
            frames[child] = frames[parent] @ transform
            queue.append(child)
    if len(frames) != len(model.findall("link")):
        raise InvalidContractError("disconnected URDF links")
    return frames


def _mesh(path: Path) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    raw = path.read_bytes()
    faces = []
    if path.suffix.lower() == ".obj":
        vertices = []
        for line in raw.decode().splitlines():
            fields = line.partition("#")[0].split()
            if fields[:1] == ["v"]:
                vertices.append([float(x) for x in fields[1:4]])
            elif fields[:1] == ["f"]:
                indices = [int(token.split("/")[0]) for token in fields[1:]]
                ids = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                if any(i < 0 or i >= len(vertices) for i in ids):
                    raise InvalidContractError("invalid OBJ face")
                faces.extend((ids[0], a, b) for a, b in itertools.pairwise(ids[1:]))
        return np.asarray(vertices), faces
    if path.suffix.lower() != ".stl":
        raise InvalidContractError("unsupported collision mesh")
    if len(raw) >= 84 and 84 + 50 * struct.unpack_from("<I", raw, 80)[0] == len(raw):
        triangles = np.frombuffer(raw, dtype="V12,(3,3)<f4,V2", offset=84)
        points = triangles["f1"].reshape(-1, 3)
    else:
        points = np.asarray([line.split()[1:4] for line in raw.splitlines()
                             if line.lower().split()[:1] == [b"vertex"]], dtype=float)
    if len(points) % 3:
        raise InvalidContractError("incomplete STL triangle")
    return points, [(i, i + 1, i + 2) for i in range(0, len(points), 3)]


def _shape(node: ET.Element, directory: Path, root: str | Path | None) -> tuple[np.ndarray, list]:
    if node.tag == "mesh":
        path = Path(node.attrib["filename"])
        points, faces = _mesh(_checked_mesh(directory, path, root))
        return points * _vector(node.get("scale", "1 1 1")), faces
    if node.tag == "box":
        corners = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
        return corners * _vector(node.attrib["size"]), []
    if node.tag not in ("cylinder", "sphere"):
        raise InvalidContractError(f"unsupported URDF geometry {node.tag}")
    radius = float(node.attrib["radius"])
    angles = np.arange(24) * math.tau / 24
    if node.tag == "cylinder":
        half = float(node.attrib["length"]) / 2
        rings = [(radius, -half), (radius, half)]
    else:
        rings = [(radius * math.cos(a), radius * math.sin(a))
                 for a in np.linspace(-math.pi / 2, math.pi / 2, 9)]
    return np.array([(r * math.cos(a), r * math.sin(a), z) for r, z in rings for a in angles]), []


def _sample(points: np.ndarray, faces: list, limit: int) -> tuple[tuple, tuple]:
    if len(points) <= limit:
        return tuple(map(tuple, points.tolist())), tuple(faces)
    indices = dict.fromkeys([*points.argmin(axis=0), *points.argmax(axis=0),
                             *np.linspace(0, len(points) - 1, limit, dtype=int)])
    selected = list(indices)[:limit]
    remap = {old: i for i, old in enumerate(selected)}
    triangles = tuple(tuple(remap[i] for i in face) for face in faces if all(i in remap for i in face))
    return tuple(map(tuple, points[selected].tolist())), triangles


def load_urdf_collision_geometry(
    urdf_path: str | Path, *, allowed_root: str | Path | None = None, max_vertices_per_piece: int = 256
) -> UrdfCollisionGeometry:
    if type(max_vertices_per_piece) is not int or max_vertices_per_piece < 1:
        raise InvalidContractError("positive vertex limit required")
    raw_path = Path(urdf_path)
    path = _checked(raw_path, allowed_root)
    mesh_dir = raw_path.parent
    model, root, digest = _model(path)
    frames = _frames(model, root)
    pieces = []
    local = []
    for link in model.findall("link"):
        name = link.attrib["name"]
        frame = frames[name]
        for collision in link.findall("collision"):
            node = collision.find("geometry/*")
            if node is None:
                raise InvalidContractError("missing collision shape")
            points, faces = _shape(node, mesh_dir, allowed_root)
            if not len(points) or not np.isfinite(points).all():
                raise InvalidContractError("invalid collision vertices")
            origin = _origin(collision)
            points = points @ origin[:3, :3].T + origin[:3, 3]
            vertices, triangles = _sample(points, faces, max_vertices_per_piece)
            root_vertices = np.asarray(vertices) @ frame[:3, :3].T + frame[:3, 3]
            pieces.append(UrdfCollisionPiece(name, node.tag, vertices, triangles,
                                              tuple(points.min(0)), tuple(points.max(0)),
                                              vertices_local_m=tuple(map(tuple, root_vertices.tolist()))))
            local.append(points @ frame[:3, :3].T + frame[:3, 3])
    if not pieces:
        raise InvalidContractError("no collision shapes")
    combined = np.concatenate(local)
    lo, hi = combined.min(0), combined.max(0)
    sampled, _ = _sample(combined, [], max_vertices_per_piece)
    return UrdfCollisionGeometry(str(path), root, tuple(pieces), sampled,
                                 tuple(lo), tuple(hi), tuple(hi - lo), digest)


def rescale_collision_geometry_to_span_m(
    geometry: UrdfCollisionGeometry, target_span_m: float = 0.265, axis: int = 1
) -> UrdfCollisionGeometry:
    if type(axis) is not int or axis not in (0, 1, 2):
        raise InvalidContractError("invalid span axis")
    span = geometry.bbox_extents_m[axis]
    if not all(math.isfinite(x) and x > 0 for x in (span, target_span_m)):
        raise InvalidContractError("positive finite spans required")
    scale = target_span_m / span

    def scaled(point: tuple[float, float, float]) -> tuple[float, float, float]:
        return point[0] * scale, point[1] * scale, point[2] * scale

    pieces = tuple(replace(p, vertices_link_m=tuple(map(scaled, p.vertices_link_m)),
                           vertices_local_m=tuple(map(scaled, p.vertices_local_m)),
                           bbox_min_m=scaled(p.bbox_min_m), bbox_max_m=scaled(p.bbox_max_m))
                   for p in geometry.pieces)
    return replace(geometry, pieces=pieces, vertices_local_m=tuple(map(scaled, geometry.vertices_local_m)),
                   bbox_min_m=scaled(geometry.bbox_min_m), bbox_max_m=scaled(geometry.bbox_max_m),
                   bbox_extents_m=scaled(geometry.bbox_extents_m))


def probe_robot_embodiment_urdf(
    urdf_path: str | Path, *, allowed_root: str | Path | None = None
) -> dict[str, Any]:
    path = _checked(Path(urdf_path), allowed_root)
    model, root, digest = _model(path)
    arm, hand = [], []
    limits = {}
    for joint in model.findall("joint"):
        name = joint.attrib["name"]
        if joint.get("type") == "fixed" or joint.find("mimic") is not None or name.startswith("virtual_"):
            continue
        limit = joint.find("limit")
        attrs = {} if limit is None else limit.attrib
        limits[name] = (float(attrs.get("lower", -math.pi)), float(attrs.get("upper", math.pi)))
        is_arm = re.fullmatch(r"(?:(?:right|left|xarm7?|arm)_)*joint_?[1-7]", name, re.I)
        (arm if is_arm else hand).append(name)
    names = tuple(arm + hand)
    return dict(urdf_path=str(path), sha256=digest, root_link=root, link_count=len(model.findall("link")),
                arm_joint_names=tuple(arm), hand_joint_names=tuple(hand), joint_names=names,
                joint_limits_rad=tuple(limits[n] for n in names),
                collision_link_count=len(model.findall("link[collision]")))

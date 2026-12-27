"""Build one calibrated kinematic description from local, trusted URDFs."""

import json
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .pads import calibrate


@dataclass(frozen=True)
class Robot:
    names: tuple[str, ...]
    spec: dict
    limits: np.ndarray


def transform(value, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        or np.linalg.det(a[:3, :3]) < 0
    ):
        raise ValueError(f"{name} must be a proper rigid transform")
    return a


def vector(s: str) -> np.ndarray:
    v = np.array(s.split(), dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"Bad xyz vector {s!r}")
    return v


def origin(element: ET.Element) -> np.ndarray:
    p = element.find("origin")
    m = np.eye(4)
    if p is not None:
        m[:3, 3] = vector(p.get("xyz", "0 0 0"))
        m[:3, :3] = Rotation.from_euler(
            "xyz", vector(p.get("rpy", "0 0 0"))
        ).as_matrix()
    return m


def revolute(j: ET.Element) -> tuple[np.ndarray, list[float]]:
    if j.get("type") != "revolute" or j.find("mimic") is not None:
        raise ValueError(f"Expected an independent revolute joint: {j.get('name')}")
    axis = vector(j.find("axis").attrib["xyz"])
    limits = [float(j.find("limit").attrib[k]) for k in ("lower", "upper")]
    if (
        not np.isclose(np.linalg.norm(axis), 1)
        or not np.isfinite(limits).all()
        or limits[1] <= limits[0]
    ):
        raise ValueError(f"Invalid axis or limits: {j.get('name')}")
    return axis, limits


def hull(link: ET.Element, directory: Path, packages: dict) -> np.ndarray | None:
    parts = []
    for visual in link.findall("visual"):
        g = visual.find("geometry")[0]
        if g.tag == "box":
            mesh = trimesh.creation.box(vector(g.attrib["size"]))
        elif g.tag == "cylinder":
            mesh = trimesh.creation.cylinder(
                float(g.attrib["radius"]), float(g.attrib["length"])
            )
        elif g.tag == "sphere":
            mesh = trimesh.creation.icosphere(radius=float(g.attrib["radius"]))
        elif g.tag == "mesh":
            filename = g.attrib["filename"]
            if filename.startswith("package://"):
                package, subpath = filename[10:].split("/", 1)
                path = packages[package] / subpath
            else:
                path = directory / filename
            mesh = trimesh.load_mesh(path, process=False, skip_materials=True)
            mesh.apply_scale(vector(g.get("scale", "1 1 1")))
        else:
            raise ValueError(f"Unsupported geometry {g.tag}")
        parts.append(mesh.apply_transform(origin(visual)))
    if not parts:
        return None
    mesh = trimesh.util.concatenate(parts)
    if max(mesh.extents) < 0.006:
        return None
    shape = mesh.convex_hull
    if len(shape.faces) > 260:
        shape = shape.simplify_quadric_decimation(face_count=260).convex_hull
    return np.asarray(shape.vertices)


def hand_tree(path: Path, root: str, packages: dict):
    model = ET.parse(path)
    links = {l.attrib["name"]: l for l in model.findall("link")}
    if root not in links:
        raise ValueError("Unknown hand_root")
    nodes = [(-1, np.eye(4), None, None, hull(links[root], path.parent, packages))]
    indices = {root: 0}
    names, limits = [], []
    unused = list(model.findall("joint"))
    while True:
        before = len(unused)
        for j in unused.copy():
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            if parent not in indices:
                continue
            if child in indices:
                raise ValueError(f"Repeated link {child}")
            unused.remove(j)
            axis = index = None
            if j.get("type") != "fixed":
                index = len(names)
                axis, bounds = revolute(j)
                if not bounds[0] <= 0 <= bounds[1]:
                    raise ValueError("The hand must admit its URDF zero pose")
                limits.append(bounds)
                names.append(j.attrib["name"])
            indices[child] = len(nodes)
            nodes.append(
                (
                    indices[parent],
                    origin(j),
                    index,
                    axis,
                    hull(links[child], path.parent, packages),
                )
            )
        if len(unused) == before:
            break
    roots = {0}
    for i, (par, _, idx, _, _) in enumerate(nodes[1:], 1):
        if par in roots and idx is None:
            roots.add(i)
    if sum(par in roots and idx is not None for par, _, idx, _, _ in nodes) != 5:
        raise ValueError("Expected five independent digit chains under hand_root")
    return names, nodes, np.array(limits)


def load_robot(config: str | Path) -> Robot:
    """T_last_palm is the complete final arm link to URDF hand-root transform."""
    path = Path(config)
    c = json.loads(path.read_text())
    base = transform(c["T_world_base"], "T_world_base")
    tool = transform(c.get("T_last_palm", c.get("T_link7_palm")), "T_last_palm")
    model = ET.parse(path.parent / c["arm_urdf"])
    joints = {j.attrib["name"]: j for j in model.findall("joint")}
    names = list(c["arm_joints"])
    arm_dof = len(names)
    if arm_dof not in (6, 7):
        raise ValueError("Expected six or seven arm joint names")
    axes, offsets, limits = [], [], []
    link = c["arm_base"]
    for name in names:
        j = joints[name]
        if link != j.find("parent").attrib["link"]:
            raise ValueError(f"Broken arm chain at {name}")
        link = j.find("child").attrib["link"]
        axis, bounds = revolute(j)
        axes.append(axis)
        offsets.append(origin(j))
        limits.append(bounds)
    packages = {k: path.parent / v for k, v in c.get("packages", {}).items()}
    fingers, nodes, hl = hand_tree(
        path.parent / c["hand_urdf"], c["hand_root"], packages
    )
    names += fingers
    if len(names) != len(set(names)):
        raise ValueError("Duplicate joint names")
    params = json.loads(Path(__file__).with_name("a055.json").read_text())
    pads = calibrate(nodes, hl, params)
    if not np.isfinite(pads["scale"]) or any(not len(x) for x in pads["flex"]):
        raise ValueError("Invalid finger calibration")
    spec = {
        "base": base,
        "tool": tool,
        "axes": np.array(axes),
        "offsets": offsets,
        "limits": np.array(limits).T,
        "home": np.zeros(arm_dof),
        "cal": {"pads": pads},
    }
    return Robot(tuple(names), spec, np.vstack((limits, hl)).T)

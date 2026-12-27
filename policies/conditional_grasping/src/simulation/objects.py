"""Prepare a local single-link URDF for simulation, without reading any dataset split."""

import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh as tm
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from cloud_grasp.clouds import sample_object
from .rigs import geometry, origin


def prepare(path: Path, i: int):
    root = ET.parse(path)
    assert len(root.findall("link")) == 1
    inert = root.find("link/inertial")
    mass = float(inert.find("mass").get("value"))
    diag = [float(inert.find("inertia").get("i" + a + a)) for a in "xyz"]
    assert np.allclose(origin(inert), np.eye(4)) and min(diag) > 0 and mass > 0

    def meshes(tag):
        return [
            geometry(v.find("geometry")[0], path.parent).apply_transform(origin(v))
            for v in root.findall("link/" + tag)
        ]

    hulls = [m.convex_hull.vertices.view(np.ndarray) for m in meshes("collision")]
    pts = np.vstack(hulls)
    hull = ConvexHull(pts)
    tri = pts[hull.simplices]
    k = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    ).argmax()
    rot = R.align_vectors([[0.0, 0.0, -1.0]], hull.equations[k : k + 1, :3])[0]
    rng = np.random.default_rng(1068 + i)
    rot = R.from_euler("z", rng.uniform(-np.pi, np.pi)) * rot
    world = rot.apply(pts)
    xy = (
        rng.uniform([0.455, -0.105], [0.535, 0.065])
        - (world.max(0)[:2] + world.min(0)[:2]) / 2
    )
    visual = tm.util.concatenate(meshes("visual"))
    return dict(
        cloud=sample_object(visual, i),
        xyz=np.r_[xy, 0.002 - world[:, 2].min()],
        quat=np.roll(rot.as_quat(), 1),
        mass=mass,
        diag=diag,
        **{f"h{j}": v for j, v in enumerate(hulls)},
    )

"""Train-only full-surface projector for the 120 Hz oracle cloud experiment."""

from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh as tm

from cross_embodiment.cloud_grasp import clouds
from dg_assets import load_urdf_collision_geometry
from dg_contracts import BoundaryViolationError, ObservationTrack, SensorFrameView
from dg_observe import TrackProjector
from dg_sim import rig_geometry


def visual_surface(path: Path, root: Path, obj: dict) -> tm.Trimesh:
    root = root.resolve(strict=True)
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("visual outside object root")
    model = ET.parse(path).getroot()
    if len(model.findall("link")) != 1:
        raise ValueError("single rigid link required")
    parts = []
    for visual in model.findall("link/visual"):
        node = visual.find("geometry/*")
        if node is None:
            raise ValueError("missing visual geometry")
        if node.tag == "mesh":
            source = path.parent / node.attrib["filename"]
            if source.is_symlink() or not source.resolve(strict=True).is_relative_to(root):
                raise ValueError("visual mesh outside object root")
            mesh = tm.load_mesh(source, process=False, skip_materials=True)
            mesh.apply_scale(list(map(float, node.get("scale", "1 1 1").split())))
        elif node.tag == "box":
            mesh = tm.creation.box(list(map(float, node.attrib["size"].split())))
        elif node.tag == "cylinder":
            mesh = tm.creation.cylinder(float(node.attrib["radius"]), float(node.attrib["length"]))
        elif node.tag == "sphere":
            mesh = tm.creation.icosphere(radius=float(node.attrib["radius"]))
        else:
            raise ValueError("unsupported visual")
        origin = visual.find("origin")
        if origin is not None:
            transform = tm.transformations.euler_matrix(*map(float, origin.get("rpy", "0 0 0").split()))
            transform[:3, 3] = list(map(float, origin.get("xyz", "0 0 0").split()))
            mesh.apply_transform(transform)
        parts.append(mesh)
    if not parts:
        raise ValueError("missing visual surface")
    visual_mesh = tm.util.concatenate(parts)
    if obj.get("mesh_pieces"):
        geometry = load_urdf_collision_geometry(path, allowed_root=root)
        raw = np.vstack([piece.vertices_local_m for piece in geometry.pieces])
        pieces = obj["mesh_pieces"]
        if len(pieces) != len(geometry.pieces) + len(obj.get("grip_boxes", ())):
            raise ValueError("unknown derived geometry")
        compiled = np.vstack(pieces[:len(geometry.pieces)])
        if raw.shape != compiled.shape:
            raise ValueError("inconsistent derived geometry")
        design = np.column_stack((raw, np.ones(len(raw))))
        affine, _, rank, _ = np.linalg.lstsq(design, compiled, rcond=None)
        if rank != 4 or not np.allclose(design @ affine, compiled, atol=1e-7, rtol=0):
            raise ValueError("cannot map visual to derived task frame")
        visual_mesh.apply_transform(np.vstack((affine.T, [0., 0., 0., 1.])))
    else:
        visual_mesh.apply_scale(obj.get("tabletop_scale", 1.))
    handles = [tm.creation.box(size).apply_translation(center) for center, size in obj.get("grip_boxes", ())]
    return tm.util.concatenate([visual_mesh, *handles]) if handles else visual_mesh


class SurfaceProjector(TrackProjector):
    def __init__(self, surface, *, shuffle: bool = False):
        super().__init__()
        self.surface = surface
        self.shuffle = shuffle
        self.scene = None

    def bind_episode(self, scene, seed):
        self.scene = None
        if scene.track != ObservationTrack.ORACLE_CLOUD or scene.split_name not in ("train", "tier0"):
            raise BoundaryViolationError("training surface projector only")
        spec = super().bind_episode(scene, seed)
        self.local = tuple(clouds.sample_object(self.surface(obj), i)
                           for i, obj in enumerate(scene.objects))
        bench = getattr(scene, "workbench_meshes", None)
        if bench is None:
            table = tm.creation.box((1.6, 1.6, .07)).apply_translation((0., 0., scene.table_height_m - .035))
        else:
            table = bench["Worktop"]
        static = [table, *(tm.creation.box(panel["size_m"]).apply_translation(panel["center_m"])
                           for panel in scene.task_metadata.get("confined_fixtures", ()))]
        self.static = clouds.environment_pc(static).astype("<f4", copy=False)
        self.scene = scene
        return spec

    def project(self, scene, snapshot, obs_seq, remaining_budget):
        if scene is not self.scene or scene is None:
            raise BoundaryViolationError("unbound scene")
        worlds = []
        for cloud, pose in zip(self.local, snapshot.object_poses, strict=True):
            mat = np.asarray(rig_geometry.pose_to_matrix(pose), dtype="<f4")
            worlds.append(clouds.world_object(cloud, mat[:3, :3], mat[:3, 3]))
        other = [p for i, p in enumerate(worlds) if i not in scene.target_indices]
        env = np.vstack([self.static, *other]) if other else self.static
        if other or self.shuffle:
            env = np.random.default_rng(2026 + snapshot.tick).permutation(env)
        frames = []
        for j, index in enumerate(scene.target_indices):
            target = worlds[index]
            if self.shuffle:
                target = np.random.default_rng(100 + j + snapshot.tick).permutation(target)
            frames.append(SensorFrameView("surface", (1, len(target), 3), "pending", True,
                                          target_xyz_f32le=target.astype("<f4", copy=False).tobytes(),
                                          environment_xyz_f32le=env.tobytes() if j == 0 else b""))
        return super().project(scene, replace(snapshot, sensor_frames=tuple(frames)), obs_seq, remaining_budget)

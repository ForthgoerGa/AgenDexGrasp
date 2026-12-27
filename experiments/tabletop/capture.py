"""First-hit depth and single-camera point clouds for tabletop episodes."""

import hashlib
import json
import secrets
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import trimesh
from dg_contracts import BoundaryViolationError, ObservationTrack, Pose7D, SensorFrameView
from dg_observe import TrackProjector
from dg_records import SimStateSnapshot
from dg_sim import rig_geometry as rig
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.spatial.transform import Rotation

from scene import TabletopCompiler as TabletopCompiler, build_scene as build_scene, furniture
from identity import validate_preview_record
from tabletop_spec import PC0, SPEC, SURFACE
from workbench import FINISH


def matrix(el):
    T = np.eye(4)
    if el is not None:
        T[:3, 3] = vec(el, "xyz")
        T[:3, :3] = Rotation.from_euler("xyz", vec(el, "rpy")).as_matrix()
    return T


def vec(el, key):
    return np.fromstring(el.get(key, "0 0 0"), sep=" ")


def part(name):
    if "mount" in name:
        return "mount"
    return "arm" if name.startswith("link") else "hand"


hands = {"XHand": "xhand", "ShadowHand": "shadow"}
objects = {"Bottle": "bottle", "Mug": "mug", "Cellphone": "cellphone", "Bowl": "bowl"}
colors = {
    "bottle": (245, 146, 33),
    "mug": (228, 110, 55),
    "cellphone": (63, 133, 215),
    "bowl": (151, 104, 206),
}


def mesh(base, element, transform):
    m = element.find("geometry/mesh")
    c = element.find("geometry/cylinder")
    if m is not None:
        g = trimesh.load(base / m.get("filename"), force="mesh", skip_materials=True)
        if len(g.faces) > 500000:
            g = g.simplify_quadric_decimation(face_count=35000)
        if m.get("scale"):
            g.apply_scale(vec(m, "scale"))
    elif c is not None:
        g = trimesh.creation.cylinder(
            radius=float(c.get("radius")), height=float(c.get("length")), sections=64
        )
    else:
        g = trimesh.creation.box(vec(element.find("geometry/box"), "size"))
    return g.apply_transform(transform @ matrix(element.find("origin")))


WIDTH, HEIGHT = PC0["width_px"], PC0["height_px"]
FOV_Y = np.deg2rad(PC0["vertical_fov_deg"])
FOCAL = HEIGHT * 0.5 / np.tan(FOV_Y / 2)
K = np.array([[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1.0]])
MOUNT_ZONES = PC0["mount_xy_ranges_m"]
TILT_BANDS = PC0["tilt_deg_height_m"]
COUNT = len(MOUNT_ZONES)
NEAR, FAR = PC0["near_m"], PC0["far_m"]


@dataclass(frozen=True)
class Camera:
    index: int
    pose: np.ndarray

    @property
    def name(self):
        return f"C{self.index + 1:02}"

    @property
    def tilt_deg(self) -> float:
        return float(np.rad2deg(np.arcsin(-self.pose[2, 2])))


def sample_cameras(seed: int):
    rng = np.random.default_rng(seed)
    cams = []
    xs, ys = zip(*SURFACE)
    corners = np.array([[x, y, SPEC["work_surface_z_m"]] for x in xs for y in ys])
    yaw_range, roll_range = PC0["yaw_jitter_rad"], PC0["roll_jitter_rad"]
    margin = PC0["margin_px"]
    # INVARIANT: Each trio gets one shallow, one intermediate and one steep view.
    for i, (x_range, y_range) in enumerate(MOUNT_ZONES):
        if i % 3 == 0:
            order = rng.permutation(3)
        tilt_range, height_range = TILT_BANDS[order[i % 3]]
        for _ in range(512):
            center = np.array(
                [
                    rng.uniform(*x_range),
                    rng.uniform(*y_range),
                    rng.uniform(*height_range),
                ]
            )
            yaw = np.arctan2(-center[1], sum(xs) / 2 - center[0]) + rng.uniform(-yaw_range, yaw_range)
            tilt = np.deg2rad(rng.uniform(*tilt_range))
            forward = np.array(
                [np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), -np.sin(tilt)]
            )
            right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
            T = np.eye(4)
            T[:3, :3] = (
                np.column_stack((right, np.cross(forward, right), forward))
                @ Rotation.from_euler("z", rng.uniform(-roll_range, roll_range)).as_matrix()
            )
            T[:3, 3] = center
            uvw = (corners - center) @ T[:3, :3] @ K.T
            uv = uvw[:, :2] / uvw[:, 2:]
            if (
                (uvw[:, 2] > 0).all()
                and (uv > margin).all()
                and (uv < [WIDTH - margin - 1, HEIGHT - margin - 1]).all()
            ):
                break
        else:
            raise ValueError("No calibrated camera covering the full work surface")
        cams.append(Camera(i, T))
    return cams, int(rng.integers(COUNT))


@lru_cache
def robot_links(path):
    xml = ET.parse(path)
    joints = {j.get("name"): rig.parse_joint(j) for j in xml.findall("joint")}
    parts = [
        (link.get("name"), mesh(path.parent, v, np.eye(4)))
        for link in xml.findall("link")
        for v in link.findall("visual")
    ]
    return joints, parts


def robot_meshes(spec, q, index=0):
    emb = spec.embodiments[index]
    joints, parts = robot_links(spec.robot_paths[index])
    angles = rig.joint_targets(joints, dict(zip(emb.joint_names, q, strict=True)))
    fk = rig.link_frames("link_base", rig.pose_to_matrix(emb.base_pose_world), joints, angles)
    chunks = {"arm": [], "mount": [], "hand": []}
    for name, g in parts:
        chunks[part(name)].append(g.copy().apply_transform(fk[name]))
    return {k: trimesh.util.concatenate(gs) for k, gs in chunks.items()}, fk


@lru_cache
def target_mesh(folder):
    tree = ET.parse(folder / "object.urdf")
    return trimesh.util.concatenate(
        [mesh(folder, v, np.eye(4)) for v in tree.findall(".//visual")]
    )


def settled_snapshot(spec):
    current = spec.robot_path.parents[1] / "settle.json"
    if not current.is_file() or spec.episode_id not in (data := json.loads(current.read_text())):
        raise ValueError(f"Run settle.py to cache {spec.episode_id}")
    rec = data[spec.episode_id]
    validate_preview_record(spec, rec)
    if (rec["urdf_sha256s"] != list(spec.embodiment_urdf_sha256s)
            or rec["lineage"] != spec.task_metadata["object_lineage"]
            or rec["split"] != spec.split_digest):
        raise ValueError("stale reset cache")
    np.testing.assert_allclose(rec["bases"], [e.base_pose_world.to_tuple() for e in spec.embodiments])
    homes, qs = rec["homes"], rec["qs"]
    if np.shape(rec["final"]) != (len(spec.objects), 7) or not np.isfinite(rec["final"]).all():
        raise ValueError("invalid cached object poses")
    for home, expected, row in zip(homes, spec.initial_robot_q, qs, strict=True):
        np.testing.assert_allclose(home, expected, atol=1e-9, rtol=0)
        if len(row) != len(home) or not np.isfinite(row).all():
            raise ValueError("invalid cached robot state")
    np.testing.assert_allclose(
        rec["initial"], [o["spawn_pose"] for o in spec.objects], atol=1e-9, rtol=0
    )
    q = tuple(tuple(row) for row in qs)
    return SimStateSnapshot(
        0,
        0.0,
        q,
        tuple((0.0,) * len(row) for row in q),
        (),
        tuple(Pose7D.from_sequence(p) for p in rec["final"]),
        (),
        (),
    )


def surface_meshes(spec, snap):
    meshes = {}
    for k, g in spec.workbench_meshes.items():
        meshes["table/" + k] = (g, FINISH[k][0])
    for k in ("MountRing", "Fasteners"):
        g = furniture()[k]
        g = trimesh.util.concatenate([
            g.copy().apply_translation((*e.base_pose_world.xyz_m[:2], 0.))
            for e in spec.embodiments
        ])
        meshes["table/" + k] = (g, FINISH[k][0])
    fk = {}
    for index, (emb, q) in enumerate(zip(spec.embodiments, snap.q_robots, strict=True)):
        robot, transforms = robot_meshes(spec, q, index)
        prefix = "" if index == 0 else emb.side + "/"
        fk.update({prefix + key: m for key, m in transforms.items()})
        for k, c in (("arm", (230, 235, 240)), ("mount", (140, 154, 168)), ("hand", (54, 68, 86))):
            meshes["robot/" + prefix + k] = (robot[k], c)
    for i, (o, pose) in enumerate(zip(spec.objects, snap.object_poses, strict=True)):
        key = o["family_id"]
        g = target_mesh(spec.sample_root / key).copy()
        g.apply_scale(o.get("tabletop_scale", 1.0))
        if "visual_rx_deg" in o:
            g.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(o["visual_rx_deg"]), [1, 0, 0]))
        if o.get("grip_boxes"):
            g = trimesh.util.concatenate([g] + [
                trimesh.creation.box(extents=dims).apply_translation(origin)
                for origin, dims in o["grip_boxes"]
            ])
        meshes[f"objects/{i}"] = (g.apply_transform(rig.pose_to_matrix(pose)), colors[key])
    return meshes, fk


@lru_cache
def rays():
    v, u = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    d = np.stack((u, v, np.ones_like(u)), axis=-1).reshape(-1, 3) @ np.linalg.inv(K).T
    return np.asarray(d / np.linalg.norm(d, axis=1, keepdims=True), dtype=np.float32)


@dataclass
class Capture:
    camera: Camera
    xyz: np.ndarray
    depth: np.ndarray
    rgb: np.ndarray
    pixel_ids: np.ndarray
    is_target: np.ndarray

    @property
    def target_xyz(self):
        return self.xyz[self.is_target]

    @property
    def environment_xyz(self):
        return self.xyz[~self.is_target]

    def sensor(self):
        target = self.target_xyz.astype("<f4", copy=False).tobytes()
        environment = self.environment_xyz.astype("<f4", copy=False).tobytes()
        digest = hashlib.sha256(len(target).to_bytes(8, "little"))
        digest.update(target)
        digest.update(environment)
        return SensorFrameView(
            self.camera.name,
            (HEIGHT, WIDTH, 1),
            digest.hexdigest(),
            True,
            target_xyz_f32le=target,
            environment_xyz_f32le=environment,
        )


class DepthScene:
    def __init__(self, spec, snap):
        self.meshes, self.fk = surface_meshes(spec, snap)
        self.scene = EmbreeScene()
        self.buffers = []
        self.geometry = []
        self.palette = []
        target_names = {f"objects/{i}" for i in spec.target_indices}
        self.target_geometry = np.array([name in target_names for name in self.meshes])
        self.keep_geometry = np.array(
            [
                name == "table/Worktop" or name.startswith("objects/")
                for name in self.meshes
            ]
        )
        for g, c in self.meshes.values():
            v = np.ascontiguousarray(g.vertices, dtype=np.float32)
            f = np.ascontiguousarray(g.faces, dtype=np.int32)
            self.buffers.append((v, f))
            self.geometry.append(TriangleMesh(self.scene, v, f))
            self.palette.append(c)

    def capture(self, cam: Camera) -> Capture:
        R = cam.pose[:3, :3].astype("f")
        origin = cam.pose[:3, 3].astype("f")
        d = np.ascontiguousarray(rays() @ R.T)
        origins = np.broadcast_to(origin, d.shape).copy()
        hit = self.scene.run(origins, d, query="INTERSECT", output=1)
        z = hit["tfar"] * rays()[:, 2]
        idx = np.flatnonzero((hit["geomID"] >= 0) & (z >= NEAR) & (z <= FAR))
        # INVARIANT: Filter after first-hit visibility so the robot still occludes the scene.
        idx = idx[self.keep_geometry[hit["geomID"][idx]]]
        points = origin + d[idx] * hit["tfar"][idx, None]
        keep = points[:, 2] >= -2.0e-6
        idx = idx[keep]
        xyz = np.ascontiguousarray(points[keep])
        xyz[np.abs(xyz[:, 2]) < 2.0e-6, 2] = 0.0
        depth = np.zeros(WIDTH * HEIGHT, np.float32)
        depth[idx] = z[idx]
        rgb = np.full((WIDTH * HEIGHT, 3), [21, 32, 45], np.uint8)
        n = hit["Ng"][idx]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-15)
        light = 0.55 + 0.44 * np.abs(n @ np.array([-0.26, -0.42, 0.866]))
        rgb[idx] = (np.array(self.palette)[hit["geomID"][idx]] * light[:, None]).clip(
            0, 255
        )
        return Capture(
            cam,
            xyz,
            depth.reshape(HEIGHT, WIDTH),
            rgb.reshape(HEIGHT, WIDTH, 3),
            idx,
            self.target_geometry[hit["geomID"][idx]],
        )


class TabletopProjector(TrackProjector):
    def __init__(self, camera_seed=None):
        super().__init__()
        self.camera_seed = camera_seed
        self._active_scene = None

    def bind_episode(self, scene, seed):
        if scene.track != ObservationTrack.PC0:
            raise ValueError("Tabletop requires PC0")
        spec = super().bind_episode(scene, seed)
        self.draw_seed = (
            secrets.randbits(31) if self.camera_seed is None else self.camera_seed
        )
        self.cameras, self.selected = sample_cameras(self.draw_seed)
        self._active_scene = scene
        self.capture0 = None
        self.depth_scene = None
        return spec

    def project(self, scene, snapshot, obs_seq, remaining_budget):
        if scene is not self._active_scene:
            raise BoundaryViolationError("bind the current tabletop scene before capturing")
        if obs_seq == 0 and snapshot.tick == 0:
            if self.capture0 is None:
                self.depth_scene = DepthScene(scene, snapshot)
                self.capture0 = self.depth_scene.capture(self.cameras[self.selected])
            snapshot = replace(snapshot, sensor_frames=(self.capture0.sensor(),))
        return super().project(scene, snapshot, obs_seq, remaining_budget)


def make_projector(track: ObservationTrack, *, camera_seed: int | None = None) -> TrackProjector:
    if track == ObservationTrack.PC0:
        return TabletopProjector(camera_seed)
    if track in (ObservationTrack.G0, ObservationTrack.G1):
        return TrackProjector()
    raise ValueError("unsupported tabletop observation")

import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh
from dg_contracts import BoundaryViolationError, ExecutionBudget, ExecutionMode, ObservationTrack, TaskId
from dg_observe import TrackProjector
from dg_tasks import IN_CABINET_VARIANTS, compute_seed_commitment, in_cabinet_task_rules, rescale_tabletop_object

from environment import TabletopScene, installation
from layouts import _bounds, _place
from scene import TRACKS, _asset, manifest
from tabletop_spec import ENVIRONMENT_SHA256, SPEC, digest


class CabinetScene(TabletopScene):
    environment_id = "in_cabinet_v1"

    def fingerprint(self) -> str:
        return digest({
            "installation": super().fingerprint(),
            "metadata": {k: v for k, v in self.task_metadata.items() if k != "scene_sha256"},
        })

    def validate_environment(self) -> None:
        meta = self.task_metadata
        rules = in_cabinet_task_rules(meta["cabinet_variant"])
        if (self.task_id != TaskId.T7 or self.track not in TRACKS or self.split_name != SPEC["split"]
                or meta["environment_id"] != self.environment_id or meta["tabletop_sha256"] != ENVIRONMENT_SHA256
                or any(meta.get(key) != value for key, value in rules.metadata.items())
                or meta["scene_sha256"] != self.fingerprint()):
            raise ValueError("cabinet scene mismatch")


def build_in_cabinet_scene(
    hand: str = "xhand", variant: str = "cabinet_standard", track: ObservationTrack = ObservationTrack.PC0,
) -> CabinetScene:
    rules = in_cabinet_task_rules(variant)
    if track not in TRACKS:
        raise ValueError("unsupported cabinet observation")
    robots = Path(os.environ["AG_ROBOTS_ROOT"]).resolve()
    split = manifest(robots.parent)["train_sha256"]
    rig = installation(robots, hand, False)
    spec = IN_CABINET_VARIANTS[variant]
    slots = [("bottle", "target", 0.65, 0.0)]
    if variant == "cabinet_clutter":
        slots.extend([
            ("mug", "forbidden", 0.53, -0.165),
            ("bowl", "protected", 0.70, 0.165),
            ("cellphone", "distractor", 0.53, 0.165),
            ("bottle", "distractor", 0.70, -0.165),
        ])
    objects = []
    for i, (sample, role, x, y) in enumerate(slots):
        obj = _asset(robots, sample)
        lo, hi = _bounds(obj)
        sx, sy, sz = hi - lo
        factor = min(1.0, 0.13 / sx, 0.12 / sy, (spec.clear_height_m - 0.07) / sz)
        if factor < 1.0:
            obj = rescale_tabletop_object(obj, float(factor))
        placed = _place(obj, x, y, i, role)
        px, py, pz, *quat = placed["spawn_pose"]
        placed["spawn_pose"] = (px, py, pz + spec.z_floor_m, *quat)
        objects.append(placed)
    metadata = rules.metadata
    metadata.update(
        environment_id=CabinetScene.environment_id, tabletop_sha256=ENVIRONMENT_SHA256,
        object_count=len(objects), settle_steps=SPEC["settle_steps"], table_bounds=[0.12, 0.94, 0.50, 0.02],
        object_lineage=[{key: obj[key] for key in (
            "asset_id", "base_model_id", "parent_id", "group_id", "split_name", "train_fold"
        )} | {"scale": obj.get("tabletop_scale", 1.0)} for obj in objects],
    )
    seed = tuple(IN_CABINET_VARIANTS).index(variant)
    scene = CabinetScene(
        episode_id=f"in_cabinet_{hand}_{variant}", task_id=TaskId.T7, track=ObservationTrack(track),
        mode=ExecutionMode.SINGLE_TURN_CODING, split_name=SPEC["split"], split_digest=split,
        seed_commitment=compute_seed_commitment(TaskId.T7, SPEC["split"], split, seed),
        hz=SPEC["control_hz"], hold_s=rules.hold_s, max_steps=rules.max_steps,
        table_height_m=SPEC["work_surface_z_m"], embodiments=rig.embodiments, installation=rig,
        embodiment_urdf_sha256s=rig.digests, initial_robot_q=rig.homes,
        objects=tuple(deepcopy(objects)), target_indices=rules.target_indices, protected_indices=rules.protected_indices,
        forbidden_indices=(1,) if len(objects) > 1 else (),
        budget=ExecutionBudget(rules.max_steps, rules.max_steps // 6, max(30.0, round(rules.max_steps / 15.0, 1)), 16384),
        instruction=rules.instruction, task_metadata=metadata, sample_root=robots.parent / "samples",
    )
    metadata["scene_sha256"] = scene.fingerprint()
    scene.validate_environment()
    return scene


def sample_cameras(seed: int):
    from capture import COUNT, Camera

    rng = np.random.default_rng(seed)
    cameras = []
    for i in range(COUNT):
        tilt = np.deg2rad(rng.uniform(12.0, 35.0))
        yaw = np.deg2rad(rng.uniform(-24.0, 24.0))
        forward = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), -np.sin(tilt)])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        pose[:3, 3] = [0.66, 0.0, 0.08] - forward * rng.uniform(0.50, 0.60)
        cameras.append(Camera(i, pose))
    return cameras, int(rng.integers(COUNT))


def cabinet_depth_scene(scene: CabinetScene, snapshot):
    from capture import DepthScene, TriangleMesh

    depth = DepthScene(scene, snapshot)
    panels = scene.task_metadata["confined_fixtures"]
    for panel in panels:
        mesh = trimesh.creation.box(extents=panel["size_m"]).apply_translation(panel["center_m"])
        color = (167, 182, 198)
        depth.meshes["fixture/" + panel["name"]] = mesh, color
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
        depth.buffers.append((vertices, faces))
        depth.geometry.append(TriangleMesh(depth.scene, vertices, faces))
        depth.palette.append(color)
    depth.target_geometry = np.append(depth.target_geometry, np.zeros(len(panels), dtype=bool))
    depth.keep_geometry = np.append(depth.keep_geometry, np.ones(len(panels), dtype=bool))
    return depth


class CabinetProjector(TrackProjector):
    def __init__(self, camera_seed: int | None = None):
        super().__init__()
        self.camera_seed = camera_seed

    def bind_episode(self, scene, seed):
        spec = super().bind_episode(scene, seed)
        self.cameras, self.selected = sample_cameras(seed if self.camera_seed is None else self.camera_seed)
        self.capture0 = None
        return spec

    def project(self, scene, snapshot, obs_seq, remaining_budget):
        if scene is not self._bound_environment:
            raise BoundaryViolationError("bind the cabinet scene before capturing")
        if snapshot.tick == 0 and obs_seq == 0:
            if self.capture0 is None:
                depth = cabinet_depth_scene(scene, snapshot)
                self.capture0 = depth.capture(self.cameras[self.selected])
            snapshot = replace(snapshot, sensor_frames=(self.capture0.sensor(),))
        return super().project(scene, snapshot, obs_seq, remaining_budget)


def make_projector(track: ObservationTrack, *, camera_seed: int | None = None) -> TrackProjector:
    if track not in TRACKS:
        raise ValueError("unsupported cabinet observation")
    return CabinetProjector(camera_seed) if track == ObservationTrack.PC0 else TrackProjector()

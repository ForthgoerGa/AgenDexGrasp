import math
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh
from dg_contracts import ExecutionBudget, ExecutionMode, ObservationTrack, TaskId
from dg_observe import TrackProjector
from dg_tasks import IN_BOX_VARIANTS, compute_seed_commitment, in_box_task_rules, rescale_tabletop_object
from embreex.mesh_construction import TriangleMesh

from capture import COUNT, Camera, DepthScene
from environment import TabletopScene, installation
from scene import SINGLES, TRACKS, _asset, manifest
from tabletop_spec import ENVIRONMENT_SHA256, SPEC, digest


class InBoxScene(TabletopScene):
    environment_id = "in_box_v1"

    def fingerprint(self) -> str:
        meta = self.task_metadata
        fields = {key: meta[key] for key in in_box_task_rules(meta["variant"]).metadata}
        return digest((ENVIRONMENT_SHA256, super().fingerprint(), fields))

    def validate_environment(self) -> None:
        meta = self.task_metadata
        rules = in_box_task_rules(meta["variant"])
        robots = Path(os.environ["AG_ROBOTS_ROOT"]).resolve()
        if (self.task_id != TaskId.T7 or self.track not in TRACKS
                or self.split_name != SPEC["split"] or self.split_digest != manifest(robots.parent)["train_sha256"]
                or self.sample_root != robots.parent / "samples" or self.robot_path.parent != robots
                or meta["environment_id"] != self.environment_id or meta["environment_sha256"] != ENVIRONMENT_SHA256
                or any(meta.get(key) != value for key, value in rules.metadata.items())
                or meta["scene_sha256"] != self.fingerprint()):
            raise ValueError("in-box physical inputs or task contract changed")


def build_in_box_scene(
    hand: str, variant: str, seed: int = 0, track: ObservationTrack = ObservationTrack.PC0,
) -> InBoxScene:
    if type(seed) is not int or seed < 0 or track not in TRACKS:
        raise ValueError("invalid in-box seed or track")
    rules = in_box_task_rules(variant)
    robots = Path(os.environ["AG_ROBOTS_ROOT"]).resolve()
    split = manifest(robots.parent)["train_sha256"]
    rig = installation(robots, hand, False)
    pool = []
    for sample in SINGLES:
        asset = _asset(robots, sample)
        scale = min(1., 0.080 / math.hypot(*asset["bbox_extents_m"]))
        pool.append(rescale_tabletop_object(asset, scale))
    objects = IN_BOX_VARIANTS[variant].drop_objects(pool, random.Random(seed))
    metadata = rules.metadata
    metadata.update(
        environment_id=InBoxScene.environment_id, environment_sha256=ENVIRONMENT_SHA256,
        tabletop_sample=variant, object_count=len(objects), settle_steps=SPEC["settle_steps"],
        object_lineage=[{k: o[k] for k in (
            "asset_id", "base_model_id", "parent_id", "group_id", "split_name", "train_fold",
        )} | {"scale": o["tabletop_scale"]} for o in objects],
    )
    scene = InBoxScene(
        episode_id=f"in_box_{hand}_{variant}_{seed}", task_id=TaskId.T7, track=ObservationTrack(track),
        mode=ExecutionMode.SINGLE_TURN_CODING, split_name=SPEC["split"], split_digest=split,
        seed_commitment=compute_seed_commitment(TaskId.T7, SPEC["split"], split, seed),
        hz=SPEC["control_hz"], hold_s=rules.hold_s, max_steps=rules.max_steps,
        table_height_m=SPEC["work_surface_z_m"], embodiments=rig.embodiments, installation=rig,
        embodiment_urdf_sha256s=rig.digests, initial_robot_q=rig.homes,
        objects=objects, target_indices=rules.target_indices, protected_indices=(), forbidden_indices=(),
        budget=ExecutionBudget(rules.max_steps, rules.max_steps // 6, max(30., round(rules.max_steps / 15., 1)), 16384),
        instruction=rules.instruction, task_metadata=metadata, sample_root=robots.parent / "samples",
    )
    metadata["scene_sha256"] = scene.fingerprint()
    scene.validate_environment()
    return scene


def sample_in_box_cameras(seed: int, variant: str = "box_standard") -> tuple[list[Camera], int]:
    rng = np.random.default_rng(seed)
    spec = IN_BOX_VARIANTS[variant]
    aim = np.array([*spec.center_xy_m, spec.rim_z_m / 2])
    cameras = []
    for i in range(COUNT):
        yaw = 2 * np.pi * (i + rng.random()) / COUNT
        tilt = np.deg2rad(rng.uniform(50., 75.))
        z = rng.uniform(0.55, 0.75)
        forward = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), -np.sin(tilt)])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        pose[:3, 3] = aim - forward * ((z - aim[2]) / np.sin(tilt))
        cameras.append(Camera(i, pose))
    return cameras, int(rng.integers(COUNT))


class InBoxDepthScene(DepthScene):
    def __init__(self, spec: InBoxScene, snap):
        super().__init__(spec, snap)
        panels = spec.task_metadata["confined_fixtures"]
        for panel in panels:
            mesh = trimesh.creation.box(extents=panel["size_m"]).apply_translation(panel["center_m"])
            color = (67, 109, 152)
            self.meshes["fixture/" + panel["name"]] = mesh, color
            v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
            f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
            self.buffers.append((v, f))
            self.geometry.append(TriangleMesh(self.scene, v, f))
            self.palette.append(color)
        self.target_geometry = np.append(self.target_geometry, np.zeros(len(panels), dtype=bool))
        self.keep_geometry = np.append(self.keep_geometry, np.ones(len(panels), dtype=bool))


class InBoxProjector(TrackProjector):
    def bind_episode(self, scene: InBoxScene, seed: int):
        spec = super().bind_episode(scene, seed)
        self.cameras, self.selected = sample_in_box_cameras(seed, scene.task_metadata["variant"])
        self.capture0 = None
        return spec

    def project(self, scene, snapshot, obs_seq, remaining_budget):
        if scene.track == ObservationTrack.PC0 and obs_seq == 0 and snapshot.tick == 0:
            if self.capture0 is None:
                depth = InBoxDepthScene(scene, snapshot)
                for offset in range(len(self.cameras)):
                    index = (self.selected + offset) % len(self.cameras)
                    capture = depth.capture(self.cameras[index])
                    if len(capture.target_xyz):
                        self.capture0 = capture
                        self.selected = index
                        break
                else:
                    raise ValueError("target occluded in all bin views")
            snapshot = replace(snapshot, sensor_frames=(self.capture0.sensor(),))
        return super().project(scene, snapshot, obs_seq, remaining_budget)

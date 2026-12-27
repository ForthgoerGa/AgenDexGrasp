"""One tabletop installation per hand and mount layout, independent of task and track."""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from dg_assets import load_urdf_collision_geometry
from dg_contracts import (
    ExecutionBudget,
    ExecutionMode,
    ObservationTrack,
    TaskId,
)
from dg_tasks import compute_seed_commitment, tabletop_task_rules

from catalog import lineage, training, validate_assets, validate_manifest
from tabletop_spec import ENVIRONMENT_ID, ENVIRONMENT_SHA256, SAMPLES, SPEC
from layouts import MULTI, DUAL, carrier, cluster, random_drop_clutter

from environment import (ARM as ARM, FINGERS as FINGERS, PALMS as PALMS, TIPS as TIPS,
                         TabletopScene, furniture as furniture, installation)

SINGLES = SAMPLES["T1"]
CLUTTER = {"clutter12": (4, 3), "clutter20": (4, 5)}
TASKS = {k: TaskId(t) for t, keys in SAMPLES.items() for k in keys}
KEYS = tuple(TASKS)
TRACKS = tuple(ObservationTrack(t) for t in SPEC["tracks"])


@lru_cache
def manifest(root: Path) -> dict:
    data = json.loads((root / "manifest.json").read_text())
    validate_manifest(data)
    validate_assets(data["sha256"])
    for rel, expected in data["sha256"].items():
        path = root / rel
        if (
            not path.resolve().is_relative_to(root)
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Asset changed: {rel}")
    return data


@lru_cache
def _asset(robots: Path, sample: str) -> dict:
    info = manifest(robots.parent)["objects"][sample]["info"]
    entry = training()[0].get_asset(info["asset_id"])
    folder = robots.parent / "samples" / sample
    target = folder / "object.urdf"
    shape = load_urdf_collision_geometry(
        target, allowed_root=folder, max_vertices_per_piece=1_000_000
    )
    inert = ET.parse(target).find(".//inertial")
    assert float(inert.find("mass").get("value")) == info["mass_kg"]
    assert all(
        not any(np.fromstring(inert.find("origin").get(k), sep=" "))
        for k in ("xyz", "rpy")
    )
    inertia = inert.find("inertia")
    assert all(float(inertia.get(k)) == 0 for k in ("ixy", "ixz", "iyz"))
    props = {"mass_kg": info["mass_kg"], "fixed": False}
    obj = {
        "name": "target_0",
        "role": "target",
        **lineage(entry),
        "family_id": sample,
        "spawn_pose": tuple(info["pose_wxyz"]),
        "vertices_local_m": shape.vertices_local_m,
        "bbox_extents_m": shape.bbox_extents_m,
        "mesh_pieces": tuple(getattr(p, "vertices_local_m", None) or p.vertices_link_m for p in shape.pieces),
        "hidden_props": props,
        "diagonal_inertia_kg_m2": tuple(
            float(inertia.get(k)) for k in ("ixx", "iyy", "izz")
        ),
    }
    return obj


def placements(robots: Path, sample: str, *, clutter_mode: str = "locked", clutter_seed: int | None = None) -> tuple[dict, ...]:
    if sample in SINGLES:
        return (_asset(robots, sample).copy(),)
    if sample in MULTI:
        keys = ("bottle", "mug", "bowl", "bottle", "mug", "bowl")
        return cluster([_asset(robots, k) for k in keys[:MULTI[sample]]], _asset(robots, "cellphone"))
    if sample in DUAL:
        return carrier(_asset(robots, "bowl"), DUAL[sample])
    if clutter_mode not in ("locked", "random_drop"):
        raise ValueError(f"unsupported clutter_mode {clutter_mode!r}")
    nx, ny = CLUTTER[sample]
    seed = 435 + nx * ny if clutter_seed is None else clutter_seed
    rng = np.random.default_rng(seed)
    keys = ["bottle", *rng.permutation(list(SINGLES) * (nx * ny // 4)).tolist()[1:]]
    if clutter_mode == "random_drop":
        return random_drop_clutter([_asset(robots, key).copy() for key in keys], seed=seed)
    xy = [
        (x, y)
        for x in np.linspace(0.25, 0.79, nx)
        for y in np.linspace(-0.17 * (ny - 1) / 2, 0.17 * (ny - 1) / 2, ny)
    ]
    xy.sort(key=lambda pt: (pt[0] - 0.45) ** 2 + (pt[1] - 0.03) ** 2)
    roles = ("target", "forbidden", "protected")
    out = []
    for i, ((x, y), key) in enumerate(zip(xy, keys, strict=True)):
        obj = _asset(robots, key).copy()
        role = roles[i] if i < 3 else "distractor"
        a, b = rng.uniform(-0.008, 0.008, 2)
        obj.update(
            name=f"{role}_{i}",
            role=role,
            spawn_pose=(float(x + a), float(y + b), *obj["spawn_pose"][2:]),
        )
        out.append(obj)
    return tuple(out)


def task_for(sample: str) -> TaskId:
    if sample not in TASKS:
        raise ValueError(f"unknown tabletop sample {sample!r}")
    return TASKS[sample]


def build_scene(hand: str = "xhand", sample: str = "bottle", *,
                track: ObservationTrack = ObservationTrack.PC0,
                clutter_mode: str = "locked",
                clutter_seed: int | None = None) -> TabletopScene:
    if track not in TRACKS:
        raise ValueError("unsupported tabletop observation")
    robots = Path(os.environ["AG_ROBOTS_ROOT"]).resolve()
    data = manifest(robots.parent)
    task = task_for(sample)
    rig = installation(robots, hand, task == TaskId.T6)
    effective_clutter_mode = clutter_mode if task == TaskId.T3 else "locked"
    objects = placements(robots, sample, clutter_mode=effective_clutter_mode, clutter_seed=clutter_seed)
    if task in (TaskId.T5, TaskId.T6):
        rules = tabletop_task_rules(
            task, cardinality=MULTI.get(sample, 1), handled=DUAL.get(sample, False), legacy_v1=True,
        )
        steps, hold, instruction = rules.max_steps, rules.hold_s, rules.instruction
        targets, protected, forbidden = rules.target_indices, rules.protected_indices, ()
        metadata = rules.metadata
    else:
        clutter = task == TaskId.T3
        steps, hold = (540 if clutter else 480), 1.0
        targets, protected, forbidden = (0,), (2,) if clutter else (), (1,) if clutter else ()
        instruction = "Grasp and lift the target object above the tabletop."
        metadata = dict(variant="dense_clutter_grasping" if clutter else "single_object",
                        bimanual=False, top_blocked=False, min_lift_m=0.10, min_clearance_m=0.10)
        if clutter and effective_clutter_mode == "random_drop":
            max_top_z = max(
                float(obj["spawn_pose"][2]) + 0.5 * max(float(v) for v in obj["bbox_extents_m"])
                for obj in objects
            )
            metadata.update(
                clutter_generation="random_drop",
                drop_zone_xy_m=[[0.26, -0.24], [0.76, 0.24]],
                drop_wall_height_m=round(max(0.65, max_top_z - SPEC["work_surface_z_m"] + 0.18), 3),
                drop_settle_steps=SPEC["settle_steps"],
                post_wall_settle_steps=60,
            )
    if "smooth_drive" in metadata:
        raise ValueError("tabletop_v1 requires the original drive profile")
    metadata.update(object_count=len(objects), settle_steps=SPEC["settle_steps"], tabletop_sample=sample,
                    environment_id=ENVIRONMENT_ID, environment_sha256=ENVIRONMENT_SHA256,
                    object_lineage=[{key: obj[key] for key in (
                        "asset_id", "base_model_id", "parent_id", "group_id", "split_name", "train_fold"
                    )} | {"scale": obj.get("tabletop_scale", 1.0)} for obj in objects])
    split = data["train_sha256"]
    compiled = TabletopScene(
        episode_id=f"tabletop_{hand}_{sample}", task_id=task, track=track,
        mode=ExecutionMode.SINGLE_TURN_CODING, split_name=SPEC["split"], split_digest=split,
        seed_commitment=compute_seed_commitment(task, SPEC["split"], split, KEYS.index(sample)),
        hz=SPEC["control_hz"], hold_s=hold, max_steps=steps, table_height_m=SPEC["work_surface_z_m"],
        embodiments=rig.embodiments, installation=rig,
        embodiment_urdf_sha256s=rig.digests, initial_robot_q=rig.homes,
        objects=deepcopy(objects), target_indices=targets, protected_indices=protected, forbidden_indices=forbidden,
        budget=ExecutionBudget(steps, steps // 12, 30.0, 16384),
        instruction=instruction, task_metadata=metadata,
        sample_root=robots.parent / "samples",
    )
    metadata["scene_sha256"] = compiled.fingerprint()
    compiled.validate_environment()
    return compiled


def sample_for(task: TaskId, seed: int) -> str:
    candidates = [sample for sample in KEYS if task_for(sample) == task]
    if not candidates or type(seed) is not int or seed < 0:
        raise ValueError("invalid task or seed")
    return candidates[seed % len(candidates)]


class TabletopCompiler:
    def __init__(self, hand="xhand", sample="bottle", *, clutter_mode: str = "locked", clutter_seed: int | None = None):
        self.hand = hand
        self.sample = sample
        self.clutter_mode = clutter_mode
        self.clutter_seed = clutter_seed
        self.template = build_scene(hand, sample, clutter_mode=clutter_mode, clutter_seed=clutter_seed)

    def compile_episode(self, task_id, split_name, seed, track, mode):
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid tabletop episode seed")
        if task_id == TaskId.T3 and self.clutter_mode == "random_drop" and self.clutter_seed is None:
            s = build_scene(self.hand, self.sample, track=track, clutter_mode="random_drop", clutter_seed=seed)
        else:
            s = self.template
        if s.task_id != task_id or split_name != s.split_name:
            raise ValueError("incompatible tabletop request")
        if track not in TRACKS:
            raise ValueError("unsupported tabletop observation")
        result = replace(
            s, track=track, mode=mode, task_metadata=deepcopy(s.task_metadata),
            objects=deepcopy(s.objects), seed_commitment=compute_seed_commitment(task_id, s.split_name, s.split_digest, seed),
        )
        result.validate_environment()
        return result

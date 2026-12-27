"""Content identity for physical inputs, independent of policy and sensor selection."""

import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from dg_contracts import ExecutionBudget

from tabletop_spec import ENVIRONMENT_ID, ENVIRONMENT_SHA256, LOCK, SPEC, digest


def scene_fingerprint(scene) -> str:
    digest = hashlib.sha256()
    for key, mesh in sorted(scene.workbench_meshes.items()):
        digest.update(key.encode())
        digest.update(np.asarray(mesh.vertices, dtype="<f8").round(10).tobytes())
        digest.update(np.asarray(mesh.faces, dtype="<i8").tobytes())
    fields = dict(
        task=scene.task_id.value, split=scene.split_digest, hz=scene.hz, table=scene.table_height_m,
        settle=scene.task_metadata["settle_steps"], steps=scene.max_steps, hold=scene.hold_s,
        urdf=scene.embodiment_urdf_sha256s, bases=[e.base_pose_world.to_tuple() for e in scene.embodiments],
        homes=scene.initial_robot_q, targets=scene.target_indices, forbidden=scene.forbidden_indices,
        protected=scene.protected_indices, objects=scene.objects,
    )
    digest.update(json.dumps(fields, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())
    return digest.hexdigest()


def _shadow_reference(scene, robots: Path):
    """Check both live Shadow mounts, then reconstruct the original v1 lock inputs."""
    from environment import _robot, installation

    rig = installation(robots, "shadow", True)
    if (scene.embodiments != rig.embodiments or scene.initial_robot_q != rig.homes
            or scene.embodiment_urdf_sha256s != rig.digests
            or hashlib.sha256(rig.paths[1].read_bytes()).hexdigest() != rig.digests[1]):
        raise ValueError("tabletop_v1 requires two matching Shadow hands")
    left, _, sha256, home = _robot(robots, "xhand", "left", True)
    return replace(
        scene, embodiments=(rig.embodiments[0], left),
        embodiment_urdf_sha256s=(rig.digests[0], sha256),
        initial_robot_q=(rig.homes[0], home),
    )


def validate_scene(scene) -> None:
    meta = scene.task_metadata
    if (scene.environment_id != ENVIRONMENT_ID or meta.get("environment_id") != ENVIRONMENT_ID
            or meta.get("environment_sha256") != ENVIRONMENT_SHA256 or scene.physics != SPEC["physics"]
            or scene.split_name != SPEC["split"] or scene.track.value not in SPEC["tracks"]):
        raise ValueError("tabletop_v1 environment mismatch")

    robots = Path(os.environ["AG_ROBOTS_ROOT"]).resolve()
    if (scene.robot_paths != tuple(robots / f"{e.embodiment_id}.urdf" for e in scene.embodiments)
            or scene.sample_root != robots.parent / "samples"):
        raise ValueError("tabletop_v1 asset location mismatch")
    hand = scene.embodiments[0].embodiment_id.removeprefix("xarm7_").removesuffix("_right")
    key = f'tabletop_{hand}_{meta["tabletop_sample"]}'
    locked = LOCK["scenes"].get(key)
    if locked is None or meta.get("right_hand", hand) != hand:
        raise ValueError(f"tabletop_v1 physical inputs changed for {key}")
    if scene.task_id.value == "T3" and meta.get("clutter_generation") == "random_drop":
        if meta.get("scene_sha256") != scene_fingerprint(scene):
            raise ValueError(f"tabletop_v1 random-drop scene fingerprint mismatch for {key}")
        zone = meta.get("drop_zone_xy_m")
        surf = SPEC["work_surface_xy_m"]
        if (
            not isinstance(zone, (list, tuple)) or len(zone) != 2
            or not isinstance(zone[0], (list, tuple)) or len(zone[0]) != 2
            or not isinstance(zone[1], (list, tuple)) or len(zone[1]) != 2
        ):
            raise ValueError(f"tabletop_v1 drop_zone_xy_m malformed for {key}")
        zvals = (zone[0][0], zone[0][1], zone[1][0], zone[1][1])
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in zvals):
            raise ValueError(f"tabletop_v1 drop_zone_xy_m must be finite numbers for {key}")
        zx0, zy0, zx1, zy1 = (float(v) for v in zvals)
        if (
            zx0 < surf[0][0] or zx1 > surf[1][0]
            or zy0 < surf[0][1] or zy1 > surf[1][1]
            or zx0 >= zx1 or zy0 >= zy1
        ):
            raise ValueError(f"tabletop_v1 drop_zone_xy_m outside work surface for {key}")
        wall_h = meta.get("drop_wall_height_m")
        if isinstance(wall_h, bool) or not isinstance(wall_h, (int, float)) or not math.isfinite(float(wall_h)) or float(wall_h) <= 0.0:
            raise ValueError(f"tabletop_v1 invalid drop_wall_height_m for {key}")
        for step_key in ("drop_settle_steps", "post_wall_settle_steps"):
            step_val = meta.get(step_key)
            if type(step_val) is not int or step_val < 0:
                raise ValueError(f"tabletop_v1 invalid {step_key} for {key}")
        from catalog import lineage as _lineage, training as _training
        from environment import installation as _installation
        from scene import CLUTTER as _CLUTTER, manifest as _manifest

        rig = _installation(robots, hand, False)
        mdata = _manifest(robots.parent)
        registry, _ = _training()
        nx, ny = _CLUTTER[meta["tabletop_sample"]]
        expected_count = nx * ny
        if (
            scene.hz != SPEC["control_hz"]
            or scene.table_height_m != SPEC["work_surface_z_m"]
            or scene.hold_s != 1.0
            or scene.max_steps != 540
            or scene.split_digest != mdata["train_sha256"]
            or scene.embodiments != rig.embodiments
            or scene.embodiment_urdf_sha256s != rig.digests
            or scene.initial_robot_q != rig.homes
            or scene.budget != ExecutionBudget(540, 540 // 12, 30.0, 16384)
            or scene.instruction != "Grasp and lift the target object above the tabletop."
            or scene.target_indices != (0,)
            or scene.forbidden_indices != (1,)
            or scene.protected_indices != (2,)
            or len(scene.objects) != expected_count
            or meta.get("object_count") != expected_count
            or meta.get("settle_steps") != SPEC["settle_steps"]
            or meta.get("variant") != "dense_clutter_grasping"
            or meta.get("bimanual") is not False
            or meta.get("top_blocked") is not False
            or meta.get("min_lift_m") != 0.10
            or meta.get("min_clearance_m") != 0.10
            or "max_penetration_m" in meta
        ):
            raise ValueError(f"tabletop_v1 random-drop contract invariant mismatch for {key}")
        allowed_lineage = set()
        for entry in mdata["objects"].values():
            lin = _lineage(registry.get_asset(entry["info"]["asset_id"]))
            allowed_lineage.add((
                lin["asset_id"],
                lin["base_model_id"],
                lin["parent_id"],
                lin["group_id"],
                lin["split_name"],
                lin["train_fold"],
            ))
        lineage = meta.get("object_lineage")
        if not isinstance(lineage, list) or len(lineage) != expected_count:
            raise ValueError(f"tabletop_v1 random-drop object_lineage mismatch for {key}")
        for entry in lineage:
            tup = (
                entry.get("asset_id"),
                entry.get("base_model_id"),
                entry.get("parent_id"),
                entry.get("group_id"),
                entry.get("split_name"),
                entry.get("train_fold"),
            )
            if tup not in allowed_lineage or entry.get("split_name") != "train" or entry.get("scale") != 1.0:
                raise ValueError(f"tabletop_v1 random-drop object lineage not in pinned train split for {key}")
        return
    if meta.get("scene_sha256") != scene_fingerprint(scene):
        raise ValueError(f"tabletop_v1 scene fingerprint mismatch for {key}")
    if hand == "shadow" and scene.task_id.value == "T6":
        scene = _shadow_reference(scene, robots)
        reference_sha256 = scene_fingerprint(scene)
    else:
        reference_sha256 = meta["scene_sha256"]
    if reference_sha256 != locked["scene_sha256"]:
        raise ValueError(f"tabletop_v1 physical inputs changed for {key}")

    runtime = {"environment_id", "environment_sha256", "scene_sha256", "right_hand",
               "engine", "isaac_version", "pose_stride"}
    contract = dict(
        embodiments=[asdict(e) for e in scene.embodiments],
        budget=asdict(scene.budget), instruction=scene.instruction,
        metadata={k: v for k, v in meta.items() if k not in runtime},
    )
    if digest(contract) != locked["contract_sha256"]:
        raise ValueError(f"tabletop_v1 task or observation contract changed for {key}")


def validate_preview_record(scene, record: dict) -> None:
    """Allow historical, unlabelled v1 inputs only for offline inspection."""
    scene.validate_environment()
    if record.get("scene_sha256") != scene.task_metadata["scene_sha256"]:
        raise ValueError("stale reset cache or trace")
    if "environment_id" in record or "environment_sha256" in record:
        if (record.get("environment_id") != ENVIRONMENT_ID
                or record.get("environment_sha256") != ENVIRONMENT_SHA256):
            raise ValueError("tabletop_v1 preview version mismatch")

"""Place a training clutter target in the front half of a Cabinet before settling."""

from dataclasses import replace
from math import isfinite

from task_objects.cabinet_clearance import world_bounds
from task_objects.cabinet_front_half import general_scene as front_half_scene

VERSION = "cabinet-front-half-clutter-v2"
_MARGIN_M = 0.005


def prepare_scene(scene):
    """Set only the spawn X so the rearmost target vertex clears the midpoint by 5 mm."""
    if scene.task_metadata.get("cabinet_variant") != "cabinet_clutter":
        raise ValueError("Front-half clutter requires the Cabinet clutter variant")
    (front, _, _), (back, _, _) = scene.task_metadata["extraction_box_aabb_m"]
    if not (isfinite(front) and isfinite(back) and front < back):
        raise ValueError("Invalid Cabinet depth")
    (index,) = (i for i, obj in enumerate(scene.objects) if obj["role"] == "target")
    target = scene.objects[index]
    x_m, *rest = target["spawn_pose"]
    bounds = world_bounds(target["vertices_local_m"], target["spawn_pose"])
    offset_m = front / 2 + back / 2 - _MARGIN_M - bounds[1]
    if bounds[0] + offset_m < front:
        raise ValueError("Target does not fit the front half")
    objects = list(scene.objects)
    objects[index] = dict(target, spawn_pose=(x_m + offset_m, *rest))
    metadata = dict(scene.task_metadata, cabinet_profile=VERSION)
    return replace(scene, objects=tuple(objects), task_metadata=metadata)


def general_scene(scene, initial) -> bool:
    """Require a fully contained target after settling, including both shelf depth limits."""
    if scene.task_metadata.get("cabinet_variant") != "cabinet_clutter":
        return False
    if not front_half_scene(scene, initial):
        return False
    (target, pose), = ((obj, pose) for obj, pose in zip(scene.objects, initial.object_poses, strict=True)
                       if obj["role"] == "target")
    bounds = world_bounds(target["vertices_local_m"], (*pose.xyz_m, *pose.quat_wxyz))
    return bounds[0] >= scene.task_metadata["extraction_box_aabb_m"][0][0]

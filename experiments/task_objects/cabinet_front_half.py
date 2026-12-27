"""Optional front half of a Modular G1 Cabinet shelf after settling."""

from math import isfinite

from task_objects.cabinet_clearance import general_scene as clearance_scene
from task_objects.cabinet_clearance import world_bounds

VERSION = "cabinet-front-half-v1"


def target_depth(scene, initial) -> tuple[float, float]:
    """Return the rear target vertex and shelf midpoint in world X metres."""
    (front, _, _), (back, _, _) = scene.task_metadata["extraction_box_aabb_m"]
    if not (isfinite(front) and isfinite(back) and front < back):
        raise ValueError("Invalid Cabinet depth")
    (target, pose), = ((obj, pose) for obj, pose in zip(scene.objects, initial.object_poses, strict=True)
                       if obj["role"] == "target")
    bounds = world_bounds(target["vertices_local_m"], (*pose.xyz_m, *pose.quat_wxyz))
    return bounds[1], front / 2 + back / 2


def general_scene(scene, initial) -> bool:
    """Retain the full clearance rule and require the target to end at or before mid-depth."""
    rear_x_m, midpoint_x_m = target_depth(scene, initial)
    return clearance_scene(scene, initial) and rear_x_m <= midpoint_x_m

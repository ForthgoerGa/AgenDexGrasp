"""Prepare the Modular Cabinet front-half protocol and check its settled geometry."""

from dataclasses import replace

from task_objects import cabinet_front_half as standard
from task_objects import cabinet_front_half_clutter as clutter

VERSION = "cabinet-front-half-v3"


def prepare_scene(scene):
    """Tag the actual pre-reset scene so both survey and execution commit to it."""
    variant = scene.task_metadata["cabinet_variant"]
    if "cabinet_profile" in scene.task_metadata:
        raise ValueError("Cabinet profile already applied")
    if sum(obj["role"] == "target" for obj in scene.objects) != 1:
        raise ValueError("Expected a single Cabinet target")
    if variant == "cabinet_clutter" and len(scene.objects) in (4, 5):
        scene = clutter.prepare_scene(scene)
    elif variant != "cabinet_standard" or len(scene.objects) != 1:
        raise ValueError("Invalid Cabinet variant or object count")
    return replace(scene, task_metadata=dict(scene.task_metadata, cabinet_profile=VERSION))


def general_scene(scene, initial) -> bool:
    """Apply the original variant-specific test before handing control to a policy."""
    if scene.task_metadata.get("cabinet_profile") != VERSION:
        return False
    variant = scene.task_metadata.get("cabinet_variant")
    if variant == "cabinet_standard" and len(scene.objects) == 1:
        return standard.general_scene(scene, initial)
    if variant == "cabinet_clutter" and len(scene.objects) in (4, 5):
        return clutter.general_scene(scene, initial)
    return False

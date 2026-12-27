"""Classify a settled Cabinet scene before any controller action."""

from decimal import Decimal
from math import isfinite
from typing import Iterable, Sequence

VERSION = "cabinet-clearance60-v2"
MIN_GAP_M = 0.060
MIN_HEIGHT_M = 0.020
MAX_RATIO = Decimal("1.8")
Bounds = tuple[float, float, float, float, float, float]


def general_object(extents_m: Iterable[float]) -> bool:
    s, m, b = sorted(extents_m)
    if not all(isfinite(x) and x > 0 for x in (s, m, b)):
        raise ValueError("Invalid Cabinet collision extents")
    return (0.030 <= s <= 0.050 and b >= 0.050 and b < 2 * m
            and Decimal(str(m)) <= MAX_RATIO * Decimal(str(s)))


def world_bounds(vertices_local_m: Iterable[Sequence[float]], pose_world: Sequence[float]) -> Bounds:
    """Use settled XYZ and WXYZ with the mesh origin, including off-center shapes."""
    tx, ty, tz, w, x, y, z = map(float, pose_world)
    norm = w*w + x*x + y*y + z*z
    if not isfinite(norm) or abs(norm - 1.0) > 1e-3:
        raise ValueError("Invalid settled quaternion")
    rows = ((1-2*(y*y+z*z)/norm, 2*(x*y-w*z)/norm, 2*(x*z+w*y)/norm),
            (2*(x*y+w*z)/norm, 1-2*(x*x+z*z)/norm, 2*(y*z-w*x)/norm),
            (2*(x*z-w*y)/norm, 2*(y*z+w*x)/norm, 1-2*(x*x+y*y)/norm))
    lo, hi = [float("inf")] * 3, [float("-inf")] * 3
    for vx, vy, vz in vertices_local_m:
        for axis, (a, b, c) in enumerate(rows):
            value = a*vx + b*vy + c*vz
            if not isfinite(value):
                raise ValueError("Nonfinite collision vertex")
            lo[axis] = min(lo[axis], value)
            hi[axis] = max(hi[axis], value)
    result = (tx+lo[0], tx+hi[0], ty+lo[1], ty+hi[1], tz+lo[2], tz+hi[2])
    if not all(map(isfinite, result)) or any(result[i] >= result[i+1] for i in (0, 2, 4)):
        raise ValueError("Missing or degenerate Cabinet geometry")
    return result


def _gap(a: float, b: float) -> float:
    return float(Decimal(str(a)) - Decimal(str(b)))


def measure(objects: Sequence[dict], poses_world: Sequence[Sequence[float]],
            opening_x_m: float, left_y_m: float, right_y_m: float) -> tuple[float, float, float]:
    """Return target height, negative-Y gap and positive-Y gap along the exit to -X."""
    if not all(map(isfinite, (opening_x_m, left_y_m, right_y_m))) or left_y_m >= right_y_m:
        raise ValueError("Invalid Cabinet walls")
    if sum(obj["role"] == "target" for obj in objects) != 1:
        raise ValueError("Expected one Cabinet target")
    target = next(i for i, obj in enumerate(objects) if obj["role"] == "target")
    bounds = [world_bounds(obj["vertices_local_m"], pose)
              for obj, pose in zip(objects, poses_world, strict=True)]
    _, rear, low, high, bottom, top = bounds[target]
    if rear <= opening_x_m:
        raise ValueError("Target outside cabinet")
    left, right = _gap(low, left_y_m), _gap(right_y_m, high)
    for i, (front, back, ymin, ymax, _, _) in enumerate(bounds):
        if i == target or back < opening_x_m or front > rear:
            continue
        if ymax <= low:
            left = min(left, _gap(low, ymax))
        elif ymin >= high:
            right = min(right, _gap(ymin, high))
        else:
            return _gap(top, bottom), 0.0, 0.0
    return _gap(top, bottom), left, right


def accept(height_m: float, left_m: float, right_m: float) -> bool:
    if not all(map(isfinite, (height_m, left_m, right_m))) or height_m <= 0:
        raise ValueError("Invalid Cabinet measurement")
    return height_m >= MIN_HEIGHT_M and min(left_m, right_m) > MIN_GAP_M


def general_scene(scene, initial) -> bool:
    """Apply the Cabinet General profile to the settled, pre-control snapshot."""
    objects = scene.objects
    target, = (obj for obj in objects if obj["role"] == "target")
    (front, left, _), (_, right, _) = scene.task_metadata["extraction_box_aabb_m"]
    poses = [(*pose.xyz_m, *pose.quat_wxyz) for pose in initial.object_poses]
    dims = measure(objects, poses, front, left, right)
    return general_object(target["bbox_extents_m"]) and accept(*dims)

"""Cabinet only. Call after the v1 filter and settlement, before control."""
from math import isfinite

VERSION = "cabinet-h20-v1"
MIN_HEIGHT_M = 0.020

def settled_height_m(vertices_local_m, quat_wxyz):
    w, x, y, z = map(float, quat_wxyz)
    n = w*w + x*x + y*y + z*z
    if not isfinite(n) or abs(n - 1.0) > 1e-3:
        raise ValueError("missing or invalid settled orientation")
    row = (2*(x*z - w*y)/n, 2*(y*z + w*x)/n, 1 - 2*(x*x + y*y)/n)
    lo, hi = float("inf"), float("-inf")
    for vx, vy, vz in vertices_local_m:
        h = row[0]*vx + row[1]*vy + row[2]*vz
        if not isfinite(h):
            raise ValueError("nonfinite target geometry")
        lo, hi = min(lo, h), max(hi, h)
    if not isfinite(hi-lo) or hi <= lo:
        raise ValueError("missing or degenerate target geometry")
    return hi-lo

def accept(height_m):
    if not isfinite(height_m) or height_m <= 0:
        raise ValueError("settlement measurement required")
    return height_m >= MIN_HEIGHT_M

def cabinet(parent_rules, extents, vertices_local_m, settled_quat_wxyz):
    if parent_rules.VERSION != "task-general-v1":
        raise ValueError("expected task-general-v1")
    return parent_rules.cabinet(extents) and accept(
        settled_height_m(vertices_local_m, settled_quat_wxyz))

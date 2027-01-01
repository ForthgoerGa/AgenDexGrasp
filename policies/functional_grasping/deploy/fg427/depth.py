"""Convert aligned rectified depth and a single binary object mask to optical XYZ."""

import numpy as np
from .configuration import vector, check, number


def masked_xyz(depth, mask, intrinsics, *, metres_per_unit):
    """intrinsics = [fx, fy, cx, cy]. Depth is axial Z, not range along each ray."""
    z = np.asarray(depth)
    m = np.asarray(mask)
    check(
        z.ndim == 2
        and m.shape == z.shape
        and z.dtype.kind in "fiu"
        and m.dtype == np.dtype(bool),
        "expected aligned H x W depth and boolean target mask",
    )
    fx, fy, cx, cy = vector(intrinsics, (4,), "intrinsics")
    scale = number(metres_per_unit, "metres_per_unit")
    check(fx > 0 and fy > 0 and scale > 0, "camera intrinsics and depth scale")
    v, u = np.nonzero(m & np.isfinite(z) & (z > 0))
    check(len(v) >= 128, "insufficient valid object pixels")
    if len(v) > 262144:
        chosen = np.random.default_rng(2026).choice(len(v), 8192, replace=False)
        u, v = u[chosen], v[chosen]
    d = z[v, u].astype(float) * scale
    return np.column_stack(((u - cx) * d / fx, (v - cy) * d / fy, d)).astype("f")

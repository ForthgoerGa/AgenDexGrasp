"""World-frame command selection using the observed object centre and arm base."""

import numpy as np

from .direction import downward


def radial(base, points):
    v = points[:, :2].mean(0, dtype=float) - base[:2, 3]
    norm = np.linalg.norm(v)
    if norm < 1e-9 or not np.isfinite(norm):
        raise ValueError("Cannot infer a base-facing half-plane at the base centre")
    return v / norm


def require_near(direction, base, points):
    d = downward(direction)
    if d[:2] @ radial(base, points) < -1e-12:
        raise ValueError("Grasp must approach from the arm side of the object")
    return d


def pair(direction, base, points):
    """Reflect only the radial component. Preserve tilt and tangential velocity."""
    d = downward(direction)
    axis = radial(base, points)
    dot = d[:2] @ axis
    other = d.copy()
    other[:2] -= 2 * dot * axis
    return (d, other) if dot >= 0 else (other, d)

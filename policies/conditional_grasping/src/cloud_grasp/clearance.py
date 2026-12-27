"""Conservative preflight test for a tabletop whole-object opposed grasp."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .direction import downward


def opening_m(hand, thin):
    q = hand["poses"][thin][0].copy()
    spans = []
    for scale in (1.0, 0.5, 0.0):
        pose = q.copy()
        for finger in hand["flex"]:
            pose[finger] *= scale
        pads = hand["pad_fk"](pose)
        spans.append(np.linalg.norm(pads[1:] - pads[0], axis=1).max())
    return float(max(spans))


def clearance(points, floor, direction, opening):
    """Return skip reason and measurements before any controller or simulator feedback."""
    d = downward(direction)
    h = float(points[:, 2].max() - floor)
    radius = 0.007
    tilt = np.arccos(-d[2])
    if h < radius * np.sin(max(0.0, tilt - np.deg2rad(15))):
        return "below_pad", h, 0.0
    try:
        vertices = points[ConvexHull(points).vertices].astype(float)
    except QhullError:
        return None, h, 0.0
    diameter = np.linalg.norm(np.ptp(vertices, axis=0))
    u = np.cross(d, np.eye(3)[np.argmin(abs(d))])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    roll = np.arange(0, 180, 3)
    alpha = np.arange(-15, 16, 3)
    a, b = np.deg2rad(np.meshgrid(roll, alpha))
    axis = (np.cos(a)[..., None] * u + np.sin(a)[..., None] * v) * np.cos(b)[
        ..., None
    ] + np.sin(b)[..., None] * d
    # INVARIANT: The support width is diameter-Lipschitz in the jaw axis. A grid cell has half-diagonal at most sqrt(2) times 1.5 degrees.
    lower = np.ptp(
        vertices @ axis.reshape(-1, 3).T, axis=0
    ).min() - diameter * np.deg2rad(1.5 * np.sqrt(2))
    return ("too_wide" if lower > opening + 0.002 else None), h, float(max(0.0, lower))


def table_bound(hand, thin, direction):
    """Optimistic opposed-pad height over all rolls and allowed palm tilts."""
    d = downward(direction)
    tilt = np.arccos(-d[2])
    angles = np.linspace(
        max(0.0, tilt - np.deg2rad(15)), min(np.pi, tilt + np.deg2rad(15)), 11
    )
    roll = np.deg2rad(np.arange(0, 360, 5))
    a, b = np.meshgrid(angles, roll)
    up = np.stack(
        [-np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], -1
    ).reshape(-1, 3)
    palm = hand["palm"]
    first = hand["nodes"][0]
    if first[4] is None:
        return 0.0
    t = np.linalg.solve(palm, first[1])
    hull = first[4] @ t[:3, :3].T + t[:3, 3]
    bottom = (hull @ up.T).min(0)
    pads = hand["paths"][thin]
    z = pads @ up.T
    low = np.minimum(bottom, z.min(1) - 0.007)
    pair = np.maximum(z[:, 0], z[:, 1:].min(1))
    # INVARIANT: Contact can occur below a pad centre. Allow a pad radius and the angular discretization error.
    reach = np.linalg.norm(np.ptp(np.vstack([hull, pads.reshape(-1, 3)]), axis=0))
    return max(
        0.0, float((pair - low).min() - 0.007 - reach * np.deg2rad(np.hypot(2.5, 1.5)))
    )

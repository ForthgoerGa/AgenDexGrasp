"""Opposing patch proposals on local cross-sections."""

import numpy as np


def section(points, task, fraction):
    along = np.array(task["frame"])[:, 0]
    axis = along.copy()
    axis[2] = 0.0
    if np.linalg.norm(axis) < 0.40:
        return
    axis /= np.linalg.norm(axis)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(axis, up)
    frame = np.column_stack([right, axis, up])
    both = points @ along
    a, b = task["interval"]
    reach = task["length"] * (b - a)
    offset = a + fraction * (b - a)
    s = both.min() + offset * task["length"]
    mask = np.abs(both - s) < np.clip(0.17 * reach, 0.009, 0.018)
    if mask.sum() < 32:
        return
    patch = points[mask] @ frame
    low, high = np.quantile(patch, [0.02, 0.98], axis=0)
    y = np.median(patch[:, 1])
    at = 0.5 * (low + high)
    at[1] = y
    center = frame @ at
    width = high[0] - low[0]
    thick = high[2] - low[2]
    if min(width, thick) < 0.0025 or max(width, thick) > 0.13:
        return
    ztilt = np.clip(
        np.mean((patch[:, 1] - y) * (patch[:, 2] - at[2])) / (1.0e-6 + np.mean((patch[:, 1] - y) ** 2)),
        -0.8,
        0.8,
    )
    feat = np.array([width, thick, at[2], reach, ztilt])
    return center, frame, feat, offset


def proposals(points, task, hand):
    from . import roll358, roll363, roll365

    a = roll358 if hand == "XHand" else roll365
    b = roll365 if hand == "XHand" else roll363
    for i, (v, w) in enumerate(zip(a.proposals(points, task), b.proposals(points, task))):
        yield dict(v, style=a.__name__.rsplit(".", 1)[-1])
        yield dict(w, style=b.__name__.rsplit(".", 1)[-1])


def build(planner, points, task, angles, item):
    from . import roll358, roll363, roll365

    module = {"roll365": roll365, "roll363": roll363, "roll358": roll358}[item["style"]]
    return module.build(planner, points, task, angles, item)

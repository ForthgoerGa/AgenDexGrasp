"""Stage the open hand behind the grasp, then advance along the commanded ray."""

import copy

import numpy as np
from scipy.interpolate import PchipInterpolator

from .direction import downward
from .policy import smooth


def line_points(goal, direction, distance_mm):
    if not 0 < distance_mm <= 150:
        raise ValueError("Expected 0 < retreat <= 150 mm")
    d = downward(direction)
    progress = smooth(np.arange(45) / 44)
    return goal - (distance_mm / 1000) * (1 - progress[:, None]) * d


def staged(plan, distance_mm):
    """Preserve the existing grasp pose, subsequent feedback and lift."""
    if not plan.ok:
        return None
    arm = plan.arm
    q = plan.cmd[:, : plan.n]
    x, rot, *_ = arm.fk(q[plan.start])
    ray = line_points(x[0], plan.cfg["direction"], distance_mm)
    targets = np.vstack([ray[0] + [0.0, 0.0, 0.065], ray])
    frames = np.repeat(rot, len(targets), axis=0)
    seed = np.repeat(q[plan.start][None], len(targets), axis=0)
    joints = arm.ik(seed, targets, frames, 24)
    err, _ = arm.check(joints, targets, frames)
    if not np.isfinite(err).all() or err.max() > 0.0015:
        return None
    joints[-1] = q[plan.start]
    # INVARIANT: A repeated pre-grasp waypoint brings the commanded arm to rest before the line segment.
    first = PchipInterpolator(
        [90, 116, 139, 145], np.vstack([q[90], joints[0], joints[1], joints[1]])
    )(np.arange(90, 145))
    curve = np.vstack([first, joints[1:]])
    if abs(np.diff(np.vstack([q[89], curve, q[190]]), axis=0)).max() > 0.05:
        return None
    links = arm.fk(curve)[3]
    if (links[:, -2:, 2] < plan.floor + np.array([0.102, 0.060])).any():
        return None
    out = copy.copy(plan)
    out.cmd = plan.cmd.copy()
    out.cmd[90:190, : plan.n] = curve
    out.applied = plan.applied.copy()
    out.axial_mm = distance_mm
    return out

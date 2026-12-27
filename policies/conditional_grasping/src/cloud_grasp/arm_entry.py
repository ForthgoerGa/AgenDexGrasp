"""Arm-only changes to the selected grasp, using a fixed finger reference."""

import copy

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


def routes():
    # INVARIANT: Angles rotate the approach about the pad centre, returning to the grasp frame before lift.
    return [
        (48, 0, 0, 0, 0, 0, 0),
        (24, 28, 18, 0, 0, 0, 0),
        (24, -28, 18, 0, 0, 0, 0),
        (32, 0, 28, 12, 0, -6, 18),
        (10, 16, 14, -10, 5, -8, 12),
        (10, -16, 14, 8, -5, -7, 14),
        (60, 0, -12, 14, 0, -9, 20),
        (28, 0, 34, -6, 12, -6, 12),
        (28, 0, 34, -6, -12, -6, 12),
        (18, 0, 22, 16, 0, -5, 28),
        (0, 0, 0, 0, 12, -9, 14),
        (0, 0, 0, 0, -12, -9, 14),
    ]


def arm_paths(plan, settings):
    """Solve intermediate palm poses in one IK batch, preserving the lift orientation."""
    if not plan.ok or not settings:
        return
    arm = plan.arm
    q = plan.cmd[:, : plan.n]
    x, r, *_ = arm.fk(q[plan.grip])
    r = r[0]
    normal = r[:, 0]
    up = np.array([0.0, 0.0, 1.0])
    lateral = np.cross(normal, up)
    lateral /= np.linalg.norm(lateral)
    mid = plan.hand["poses"][plan.h < 0.05][2]
    back, side, pitch, depth, across, lower, feed = np.asarray(settings, dtype=float).T
    end = (
        x
        + (depth[:, None] * normal + across[:, None] * lateral + lower[:, None] * up)
        / 1000
    )
    frames = []
    positions = []
    ticks = [145, 169, 194, 215, 240, 265, 355]
    for height, retreat, roll, push in [
        (76, 1, 1, 1),
        (28, 0.52, 0.7, 1),
        (4, 0, 0.4, 1),
        (0, 0, 0.22, 0.6),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (162, 0, 0, 0),
    ]:
        rot = (
            Rotation.from_rotvec(
                np.deg2rad(pitch * roll)[:, None] * lateral
            ).as_matrix()
            @ r
        )
        offset = (
            height * up
            + retreat * (side[:, None] * lateral - back[:, None] * normal)
            - push * feed[:, None] * normal
        )
        positions.append(end + offset / 1000 + (r - rot) @ mid)
        frames.append(rot)
    targets = np.vstack(positions)
    rot = np.vstack(frames)
    seed = np.repeat(q[ticks], len(settings), axis=0)
    joints = arm.ik(seed, targets, rot, 18)
    err, links = arm.check(joints, targets, rot)
    ok = (
        (err < 0.002)
        & (links[:, -2, 2] > plan.floor + 0.102)
        & (links[:, -1, 2] > plan.floor + 0.060)
    )
    ok = ok.reshape(len(ticks), -1).all(0)
    paths = joints.reshape(len(ticks), len(settings), plan.n)
    for j in np.flatnonzero(ok):
        w = np.vstack([q[105], paths[:, j]])
        curve = PchipInterpolator([105, *ticks], w)(np.arange(105, 356))
        if abs(np.diff(curve, axis=0)).max() > 0.05:
            continue
        visited = arm.fk(curve[::3])[3]
        if (visited[:, -2:, 2] < plan.floor + np.array([0.102, 0.060])).any():
            continue
        candidate = copy.copy(plan)
        candidate.cmd = plan.cmd.copy()
        candidate.cmd[105:356, : plan.n] = curve
        candidate.cmd[356:, : plan.n] = curve[-1]
        candidate.applied = plan.applied.copy()
        candidate.original = candidate.cmd[[plan.grip, plan.high], : plan.n].copy()
        candidate.entry_reference = candidate.cmd[: plan.grip + 1, : plan.n].copy()
        candidate.arm_route = int(j)
        yield candidate

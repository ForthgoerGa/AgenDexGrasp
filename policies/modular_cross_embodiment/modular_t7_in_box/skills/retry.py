"""Re-seat the planned pad pair on the moved target, retaining its IK branch."""

import numpy as np
from dg_primitives import forward_kinematics
from .confined_grasp import _solve, _sweep, _vertices, rise, extraction, SOLVER_ERRORS
from ._motion import path


def reposition(m, obj, route, current, attempt):
    j = m.split
    close = route[2]
    pts = _vertices(obj)
    center = (pts.max(0) + pts.min(0)) * 0.5
    delta = center - m.target_center
    a, r = forward_kinematics(m.chain, close[0, :j])
    b, _ = forward_kinematics(m.chain, close[-1, :j])
    tips = m.pads(close[-1, j:], r)[0] + b
    opp = m.opponent
    score = np.linalg.norm(tips - tips[opp], axis=1)
    active = np.where(m.side < 0, score, np.inf).argmin()
    pair = tips[[active, opp]]
    # Work deeper after a slipping grasp. Bias along the material towards
    # its center while respecting the live translation of the object.
    correction = np.clip(m.target_center[:2] - pair[:, :2].mean(0), -0.012, 0.012)
    delta[:2] += (0.5 + 0.5 * attempt) * correction
    delta[2] = max(-0.006 * (attempt+1), m.floor + 0.004 - pair[:, 2].min())
    a += delta
    b += delta
    opened = 0.84 * close[0, j:] + 0.16 * close[-1, j:]
    start = np.r_[_solve(m, close[0, :j], a, r), opened]
    touch = route[-1]
    grip = np.clip(close[-1, j:] + (0.35 + 0.25 * attempt) * (close[-1, j:] - touch), *m.bounds)
    goal = np.r_[_solve(m, start[:j], b, r), grip]
    height = max(0.045, pts[:, 2].max() - pair[:, 2].mean() + 0.029)
    top = rise(m, start, a, r, np.array([0., 0., height]), 4)
    enter = path(m, [current, top[-1]], 0.42, transit=True)
    seat = path(m, top[::-1], 0.48)
    wrap = path(m, [start, goal], 0.55)
    inward = m.mid - center[:2]
    shift = np.r_[inward * min(0.15, 0.009 / max(0.001, np.linalg.norm(inward))), 0.016]
    peel = path(m, rise(m, goal, b, r, shift, 3), 0.36)
    m.anchor = center + shift
    dz = m.stop_z - center[2] - shift[2]
    up = extraction(m, peel[-1], b + shift, r, dz, m.remaining)
    return enter, seat, wrap, peel, up, touch


def withdrawal(m, measured, opened):
    """Open in place, then take the entire fingertip array above the rim."""
    j = m.split
    p, r = forward_kinematics(m.chain, measured[:j])
    released = np.r_[measured[:j], opened]
    release = path(m, [measured, released], 0.24)
    tips = p + m.pads(opened, r)[0]
    dz = max(0., m.rim + 0.022 + m.tip_allowance - tips[:, 2].min())
    if dz <= 0.001:
        return release
    try:
        vertical = rise(m, released, p, r, np.array([0., 0., dz]), 10)
        lift = path(m, vertical, max(0.4, dz / 0.24))
    except SOLVER_ERRORS:
        # Pitch around the extended pads when the arm cannot maintain a
        # constant wrist orientation throughout withdrawal.
        m.anchor = tips.mean(0)
        lift = extraction(m, released, p, r, dz, m.remaining - len(release) - 10)
        clearance = _sweep(m, lift, True)
        if m.debug:
            actual = forward_kinematics(m.chain, lift[-1, :j])[0]
            m.debug("withdraw", True, "pivot", dict(
                clearance_mm=float(1000 * clearance),
                remaining_steps=int(m.remaining - len(lift) - len(release) - 10),
                rise_mm=float(1000 * (actual[2] - p[2])),
            ))
    return np.vstack([release, lift, np.tile(lift[-1], (10, 1))])

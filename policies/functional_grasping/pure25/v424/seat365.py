"""Solve a tripod in an instructed local section, with independent joint limits."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .cross_section import pitch_matrix
from .seat361 import patches


def solve(h, spec, cal, width, level, k, variant):
    a, b = patches(h, spec, cal, k)
    c = patches(h, spec, cal, k + 1)[1]
    idx = np.array(a.joints + b.joints + c.joints)
    q0 = cal["shape"](cal["poses"][True][1], 1.1, 0.4)
    q0[cal["thumb"]] = {
        "XHand": [1.36, 0.68, 0.02],
        "Wuji": [1.56, 0.31, 0.15, -0.39],
        "Shadow": [0.72, 1.21, 0.08, -0.12, -0.21],
    }[h]
    seeds = [
        (6.0, 24.0, 10.0),
        (-14.0, 15.0, 16.0),
        (19.0, 34.0, 15.0),
        (-28.0, -5.0, 18.0),
        (18.0, 5.0, 25.0),
    ]
    lo, hi = cal["limits"]
    low = np.r_[lo[idx] + 0.004, np.deg2rad([-73.0, -78.0, -40.0])]
    high = np.r_[hi[idx] - 0.004, np.deg2rad([73.0, 78.0, 65.0])]
    seed = np.clip(np.r_[q0[idx], np.deg2rad(seeds[variant])], low, high)

    def posture(v):
        q = q0.copy()
        q[idx] = v[:-3]
        roll, yaw, pitch = v[-3:]
        R = Rotation.from_euler("zx", [yaw, roll]).as_matrix() @ pitch_matrix(pitch)
        return q, R

    level = max(level, dict(XHand=16, Wuji=12, Shadow=13)[h])
    target = np.array([-0.12, -0.21, -0.08, -0.16, -0.06])[variant]
    along = 1 if h == "XHand" else 2
    active = a.shell[:, along] >= {"XHand": 41.0, "Shadow": 27.5, "Wuji": 25.5}[h]
    gap = {"Shadow": 12.0, "Wuji": 10.0, "XHand": 12.0}[h]

    def cost(v):
        q, R = posture(v)
        t, n, _, s = a.pose(q, R)
        f, o, _, g = b.pose(q, R)
        u, z, _, m = c.pose(q, R)
        ctr = 0.5 * t + 0.25 * (f + u)
        vertical = ctr[2] - level
        axis = (R @ a.link(q)[:3, :3])[0, along]
        floor = np.maximum(0.0, vertical + 0.4 - np.array([s[:, 2].min(), g[:, 2].min(), m[:, 2].min()]))
        return np.r_[
            (f - t - [width, gap, 0.0]) * [1.32, 0.42, 0.88],
            (u - t - [width, -gap, 0.0]) * [1.32, 0.42, 0.88],
            (n - [1.0, 0.0, target]) * [15.0, 5.0, 12.0],
            (o + [1.0, 0.0, 0.0]) * [11.0, 4.0, 7.0],
            (z + [1.0, 0.0, 0.0]) * [11.0, 4.0, 7.0],
            (axis - target) * 28.0,
            max(0.0, s[active, 0].max() - t[0] + 0.55) * 2.1,
            floor * 1.4,
            max(0.0, vertical + 78.0) * 0.96,
            max(0.0, 1.6 + vertical - t[2] + level) * 0.64,
            max(0.0, gap * 1.65 - f[1] + u[1]) * 0.74,
            (v - seed) * 1.65,
        ]

    result = least_squares(cost, seed, bounds=(low, high), max_nfev=42, ftol=3.0e-5)
    q, R = posture(result.x)
    t, n, _, s = a.pose(q, R)
    f, o, _, g = b.pose(q, R)
    u, z, _, m = c.pose(q, R)
    center = 0.5 * t + 0.25 * (f + u)
    return dict(
        q=q,
        rot=R,
        center=center,
        normal=[n[0], -o[0], -z[0]],
        separation=(f + u) * 0.5 - t,
        spread=f - u,
        level=level,
        angles=np.rad2deg(result.x[-3:]),
        clear=min(s[:, 2].min(), g[:, 2].min(), m[:, 2].min()) - center[2] + level,
    )

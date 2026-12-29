"""Opposed pad poses in the horizontal plane, parameterized by contact separation."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Digit:
    def __init__(self, spec, palm, k):
        self.inv = np.linalg.inv(palm)
        self.path = []
        self.index = k
        self.spec = spec
        while k >= 0:
            parent, t, j, axis, _ = spec["nodes"][k]
            self.path.insert(0, (k, t, j, axis))
            k = parent

    def __call__(self, q, all_frames=False):
        T = self.inv.copy()
        frames = {}
        for k, t, j, axis in self.path:
            T = T @ t
            if j is not None:
                T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(axis * q[j]).as_matrix()
            if all_frames:
                frames[k] = T
        return frames if all_frames else T


def pitch_matrix(pitch):
    s, c = np.sin(pitch), np.cos(pitch)
    return np.array([[-s, 0.0, c], [0.0, 1.0, 0.0], [-c, 0.0, -s]])


def functional(hand, spec, cal):
    x = hand == "XHand"
    sh = hand == "Shadow"
    th = 26 if sh else 6 if x else 4
    mid = spec["tips"][1 if sh else 2] - (2 if x else 1)
    t = Digit(spec, cal["palm"], th)
    f = Digit(spec, cal["palm"], mid)
    pt = np.array([0.0, -8.0, 17.0] if sh else [0.0, 26.0, 8.0] if x else [6.0, 0.0, 16.0])
    pf = np.array([0.0, -7.0, 16.0] if sh else [10.0, 0.0, 22.0] if x else [6.0, 0.0, 15.0])
    nt = np.array([0.0, -1.0, 0.0] if sh else [0.0, 0.0, 1.0] if x else [1.0, 0.0, 0.0])
    nf = np.array([0.0, -1.0, 0.0] if sh else [1.0, 0.0, 0.0])
    # Approximate outer shell near the risk of rolling towards the endcap.
    ct = np.array([0.0, -3.0, 34.0] if sh else [0.0, 50.0, 4.0] if x else [3.0, 0.0, 31.0])
    cf = np.array([0.0, -4.0, 31.0] if sh else [6.0, 0.0, 42.0] if x else [4.0, 0.0, 28.0])

    def at(q, pitch):
        T, F = t(q), f(q)
        rot = pitch_matrix(pitch)
        a, b = rot @ T[:3, :3], rot @ F[:3, :3]
        y, z = rot @ T[:3, 3] * 1000, rot @ F[:3, 3] * 1000
        return y + a @ pt, z + b @ pf, a @ nt, b @ nf, y + a @ ct, z + b @ cf

    return at


def solve(hand, spec, cal, span, level, variant):
    x = hand == "XHand"
    sh = hand == "Shadow"
    at = functional(hand, spec, cal)
    lo, hi = cal["limits"]
    thumb = cal["thumb"]
    middle = cal["flex"][1]
    keys = np.r_[thumb, middle]
    q0 = cal["shape"](cal["poses"][True][1], 0.85, 1.0)
    q0[thumb] = (
        [0.74, 1.18, 0.17, 0.18, -0.12] if sh else [1.50, 1.1, 0.015] if x else [1.58, 0.30, 0.47, -0.3]
    )
    p0 = np.r_[q0[keys], np.deg2rad([19, 34, 7][variant])]
    low = np.r_[lo[keys] + 0.002, np.deg2rad(-12.0)]
    high = np.r_[hi[keys] - 0.002, np.deg2rad(50.0)]

    def pose(u):
        q = q0.copy()
        q[thumb] = u[: len(thumb)]
        for g in cal["flex"]:
            q[g] = u[len(thumb) : -1]
        return q

    def loss(u):
        q = pose(u)
        t, f, nt, nf, tc, fc = at(q, u[-1])
        delta = (f - t) - [span, 0.0, 0.0]
        # Centre the distal surfaces at the desired section, minimize pressure
        # from the endcaps and keep both distal shells above the bench.
        a = np.array([1.0, 0.0, 0.0])
        clearance = np.minimum(0.0, np.array([tc[2] - t[2], fc[2] - f[2]]) + level - 3.0)
        residual = np.r_[
            delta * [1.0, 0.32, 0.87],
            (nt - a) * [12.0, 5.0, 10.0],
            (nf + a) * [14.0, 6.0, 9.0],
            np.minimum(0.0, [t[0] - tc[0] - 3.0, fc[0] - f[0] - 2.0]),
            clearance * 1.4,
            (u - p0) * 2.0,
        ]
        return residual

    y = least_squares(loss, p0, bounds=(low, high), max_nfev=45)
    q = pose(y.x)
    p = y.x[-1]
    t, f, nt, nf, tc, fc = at(q, p)
    return q, p, t, f, nt, nf, tc, fc, y.cost

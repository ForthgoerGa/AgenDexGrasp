"""Fit pad surface tangents and clearance over the actual distal shells."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .cross_section import Digit, pitch_matrix


class Contact:
    def __init__(self, spec, cal, index, local, normal, cap):
        self.link = Digit(spec, cal["palm"], index)
        self.pad = np.asarray(local)
        self.normal = np.asarray(normal)
        self.cap = np.asarray(cap)
        self.joints = [i for _, _, i, _ in self.link.path if i is not None]
        pieces = []
        for k, (parent, m, j, axis, v) in enumerate(spec["nodes"]):
            if v is None:
                continue
            if k == index:
                pieces.append(v)
            elif parent == index and j is None:
                pieces.append(v @ m[:3, :3].T + m[:3, 3])
        shell = np.vstack(pieces) * 1000.0
        self.boundary = shell
        self.shell = shell

    def pose(self, q, orientation):
        transform = self.link(q)
        a = orientation @ transform[:3, :3]
        b = orientation @ transform[:3, 3] * 1000
        return b + a @ self.pad, a @ self.normal, b + a @ self.cap, self.boundary @ a.T + b


def patches(h, spec, cal, k):
    if h == "XHand":
        thumb = Contact(spec, cal, 6, [0.0, 34.0, 8.4], [0.0, 0.0, 1.0], [0.0, 46.0, 4.0])
        finger = Contact(
            spec, cal, spec["tips"][k + 1] - 2, [9.6, 0.0, 28.0], [1.0, 0.0, 0.0], [6.0, 0.0, 41.0]
        )
    elif h == "Shadow":
        thumb = Contact(spec, cal, 26, [0.0, -7.5, 21.0], [0.0, -1.0, 0.0], [0.0, -3.0, 32.0])
        finger = Contact(
            spec, cal, spec["tips"][k] - 1, [0.0, -7.0, 18.0], [0.0, -1.0, 0.0], [0.0, -4.0, 30.0]
        )
    elif h == "Wuji":
        thumb = Contact(spec, cal, 4, [6.4, 0.0, 18.0], [1.0, 0.0, 0.0], [3.0, 0.0, 30.0])
        finger = Contact(
            spec, cal, spec["tips"][k + 1] - 1, [6.0, 0.0, 17.0], [1.0, 0.0, 0.0], [3.0, 0.0, 28.0]
        )
    else:
        raise ValueError(h)
    return thumb, finger


def solve(h, spec, cal, width, level, k, variant):
    thumb, finger = patches(h, spec, cal, k)
    ids = np.array(thumb.joints + finger.joints)
    lo, hi = cal["limits"]
    q0 = cal["shape"](cal["poses"][True][1], 0.8, 1.0)
    q0[cal["thumb"]] = {
        "XHand": [1.52, 1.0, 0.07],
        "Shadow": [0.77, 1.06, 0.08, 0.22, 0.14],
        "Wuji": [1.46, 0.21, 0.55, -0.22],
    }[h]
    angles = [
        [0.0, 0.0, 14.0],
        [-32.0, 14.0, 10.0],
        [28.0, -8.0, 13.0],
        [-46.0, -10.0, 4.0],
        [52.0, 14.0, 25.0],
    ][variant]
    axial = 1 if h == "XHand" else 2
    leading = thumb.shell[:, axial] >= {"XHand": 41.0, "Wuji": 25.5, "Shadow": 27.5}[h]
    target = [-0.14, -0.21, -0.10, -0.22, -0.17][variant]
    lateral = [0.075, 0.14, 0.09, 0.035, 0.17][variant]
    fingercap = finger.shell[:, 2] >= {"XHand": 34.0, "Wuji": 22.0, "Shadow": 25.0}[h]
    level = max(level, {"XHand": 16.0, "Wuji": 11.0, "Shadow": 12.0}[h])
    seed = np.r_[q0[ids], np.deg2rad(angles)]
    lower = np.r_[lo[ids] + 0.004, np.deg2rad([-77.0, -70.0, -47.0])]
    upper = np.r_[hi[ids] - 0.004, np.deg2rad([77.0, 70.0, 62.0])]
    seed = np.clip(seed, lower, upper)

    def pose(v):
        q = q0.copy()
        q[ids] = v[:-3]
        roll, yaw, pitch = v[-3:]
        R = Rotation.from_euler("zx", [yaw, roll]).as_matrix() @ pitch_matrix(pitch)
        return q, R

    def loss(v):
        q, R = pose(v)
        t, n, c, s = thumb.pose(q, R)
        f, o, d, g = finger.pose(q, R)
        p = 0.5 * (t + f)
        floor = p[2] - level
        # Tangential slip and thumb cap penetration are costly even at
        # small pitch errors. Keep a gap for the uncompressed soft pads.
        clearance = np.minimum(0.0, np.array([s[:, 2].min(), g[:, 2].min()]) - floor - 0.3)
        tang = (R @ thumb.link(q)[:3, :3])[:, axial]
        forward = (R @ finger.link(q)[:3, :3])[:, 2]
        excess = np.maximum(0.0, [s[leading, 0].max() - t[0] + 0.55, f[0] - g[fingercap, 0].min() + 0.50])
        vertical = max(0.0, floor + 72.0)
        return np.r_[
            (f - t - [width, 0.0, 0.0]) * [1.6, 0.18, 1.16],
            (n - [1.0, 0.0, target]) * [14.0, 5.0, 12.0],
            (o + [1.0, 0.0, 0.08]) * [12.0, 4.0, 8.0],
            clearance * 1.2,
            excess * [2.2, 1.8],
            vertical * 0.95,
            26.0 * (tang[0] - target),
            20.0 * (forward[0] - lateral),
            max(0.0, tang[2] + 0.86) * 9.0,
            max(0.0, abs(f[1] - t[1]) - 14.0) * 0.58,
            (v - seed) * 1.6,
        ]

    sol = least_squares(loss, seed, bounds=(lower, upper), max_nfev=43, ftol=1.0e-5)
    q, R = pose(sol.x)
    t, n, c, s = thumb.pose(q, R)
    f, o, d, g = finger.pose(q, R)
    p = (t + f) * 0.5
    return dict(
        level=level,
        q=q,
        rot=R,
        center=p,
        height=-p[2] + level,
        thumb=t,
        finger=f,
        normal=[n[0], -o[0]],
        separation=f - t,
        clear=min(s[:, 2].min(), g[:, 2].min()) - p[2] + level,
        cap=[t[0] - c[0], d[0] - f[0]],
        angles=np.rad2deg(sol.x[-3:]),
        cost=sol.cost,
    )

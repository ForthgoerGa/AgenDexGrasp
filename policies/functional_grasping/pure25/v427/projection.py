"""Pure geometry on calibrated hand shells and point-cloud hulls, in mm."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


GRID = np.array([(x, y) for x in range(-3, 4) for y in range(-3, 4) if x * x + y * y <= 9], float)


def hull(points):
    return ConvexHull(1000.0 * np.asarray(points, float)).equations


def feasible(planes, r, x, p, lo, hi):
    """Check feasible vertical centers for an interior sphere on each vertical line."""
    n = planes[:, :3] @ r.T
    limit = -planes[:, 3] - 1.00001 - n @ (1000.0 * (p - x))
    rhs = limit[:, None] - n[:, :2] @ GRID.T
    low, high = np.full(len(GRID), float(lo)), np.full(len(GRID), float(hi))
    up, down = n[:, 2] > 1e-12, n[:, 2] < -1e-12
    if np.any(up):
        high = np.minimum(high, (rhs[up] / n[up, 2, None]).min(0))
    if np.any(down):
        low = np.maximum(low, (rhs[down] / n[down, 2, None]).max(0))
    flat = ~(up | down)
    return (low <= high) & (rhs[flat] >= 0).all(0)


class Geometry:
    """Prepared only from reconstructed XYZ and calibrated, rigid fingertip meshes."""

    def __init__(self, spec, asset):
        self.spec, self.asset = spec, asset
        self.links = {}
        self.objects = None

    def check(self, name, pose, x, r, point):
        if point[2] <= 0.002:
            return False
        if name not in self.links:
            node = int(name.rsplit("/d", 1)[1])
            self.links[name] = hull(np.asarray(self.spec["nodes"][node][-1], np.float32))
        link = np.array(pose[0], float)
        rot = Rotation.from_quat(pose[1]).as_matrix()
        ok = feasible(self.links[name], rot, link, point, max(1.00001 - point[2] * 1000.0, -5.0), -1.00001)
        if not np.any(ok):
            return False
        if self.objects is None:
            a = self.asset
            faces = np.split(a["f"], np.cumsum(a["parts"])[:-1])
            self.objects = [hull(a["v"][np.unique(idx)]) for idx in faces]
        return any((ok & feasible(piece, r, x, point, 1.00001, 5.0)).any() for piece in self.objects)


def score(geo, observations, j, t, good):
    eligible = np.zeros(len(good), bool)
    if not geo or not np.any(good):
        return 0
    for k in np.flatnonzero(good):
        obs = observations.get(t - 22 + k, ())
        eligible[k] = any(geo.check(*v[1:]) for v in obs if v[0] == j)
    return int(np.convolve(eligible, np.ones(4), "valid").max())

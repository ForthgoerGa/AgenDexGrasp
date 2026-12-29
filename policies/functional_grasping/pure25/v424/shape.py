"""Observation-only proxy, using support functions to locate concave seams.

Fit a few contiguous convex pieces, without imposing seams on straight handles.
A second cut is available for significant gaps across the cross section. Units
are metres. All decisions are independent of the mass and the instruction.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def profile(points, axis, spacing):
    w = points[:, axis]
    bins = int(np.clip(np.ptp(w) / spacing, 2, 56))
    grid = np.linspace(w.min(), w.max(), bins + 1)
    which = np.searchsorted(grid[1:-1], w)
    dims = np.array([x for x in (0, 1, 2) if x != axis])
    ang = np.arange(8) * np.pi / 4
    d = points[:, dims] @ np.array([np.cos(ang), np.sin(ang)])
    p = np.full((bins, 8), -np.inf)
    np.maximum.at(p, which, d)
    idx = np.flatnonzero(np.isfinite(p[:, 0]) & (np.bincount(which, minlength=bins) >= 6))
    if len(idx) < 4:
        return
    y = p[idx]
    # Largest void beneath a chord in the extremal projections. A cylinder,
    # taper or convex cap cannot create a large positive residual.
    best = None
    for k in range(1, len(idx) - 1):
        i = idx[k]
        left = (y[:k] - y[k]) / (i - idx[:k, None])
        right = (y[k + 1 :] - y[k]) / (idx[k + 1 :, None] - i)
        scales = (i - idx[:k, None]) * (idx[k + 1 :] - i) / (idx[k + 1 :] - idx[:k, None])
        gap = ((left[:, None] + right) * scales[:, :, None]).max(axis=(0, 1))
        # Suppress single-axis sampling noise.
        quality = np.partition(gap, -2)[-2]
        if best is not None and quality <= best[0]:
            continue
        # Keep long unbroken convex sections intact. Prefer a boundary
        # that follows a sudden increase in exposed width.
        g = int(np.argmax(gap))
        towards_right = y[k + 1, g] - y[k, g] > y[k - 1, g] - y[k, g]
        x = grid[i + int(towards_right)]
        best = (float(quality), axis, float(x))
    return best


def central_gap(points):
    # Detect a persistent empty gap, e.g. between two sides of a fork.
    order = np.sort(points[:, 1])
    n = len(order)
    trim = max(28, int(0.10 * n))
    if 2 * trim >= n:
        return
    diff = np.diff(order)
    k = int(np.argmax(diff[trim:-trim]) + trim)
    if diff[k] > 0.0035:
        return float(diff[k] * 3.0), 1, float((order[k + 1] + order[k]) * 0.5)


def pieces(points, limit=12, tol=0.0030):
    def scoring(group):
        if len(group) < 124:
            return None
        choices = [central_gap(group), profile(group, 0, 0.006)]
        if np.ptp(group[:, 1]) > 0.044:
            choices.append(profile(group, 1, 0.008))
        return max([x for x in choices if x is not None], default=None)

    groups = [(points, scoring(points))]
    while len(groups) < limit:
        eligible = [(score, k) for k, (g, score) in enumerate(groups) if score and score[0] >= tol]
        if not eligible:
            break
        (gain, axis, loc), i = max(eligible)
        points, _ = groups[i]
        a = points[points[:, axis] <= loc + 0.00045]
        b = points[points[:, axis] >= loc - 0.00045]
        if min(len(a), len(b)) < 36 or max(len(a), len(b)) >= len(points) - 16:
            groups[i] = (points, None)
            continue
        groups[i : i + 1] = [(m, scoring(m)) for m in (a, b)]
    return [g for g, _ in groups]


def reconstruct(points, frame, limit=12, tol=0.0030):
    if len(points) < 128 or not np.isfinite(points).all():
        raise ValueError("invalid point cloud")
    m = np.asarray(frame, dtype=float)
    # The grounding frame can be permuted or flipped. Use shape axes for
    # the proxy, then transform the instructed axis during evaluation.
    mat = np.linalg.eigh(np.cov(points.T))[1][:, ::-1]
    if m[:, 0] @ mat[:, 0] < 0:
        mat[:, 0] *= -1.0
    if mat[2, 2] < 0:
        mat[:, 2] *= -1.0
    mat[:, 1] = np.cross(mat[:, 2], mat[:, 0])
    p = points @ mat
    mid = (p.max(0) + p.min(0)) * 0.5
    p -= mid
    ext = np.ptp(p, 0)
    verts = []
    faces = []
    parts = []
    count = 0
    for x in pieces(p, limit, tol):
        try:
            hull = ConvexHull(x)
        except QhullError:
            continue
        if hull.volume < 2.0e-10:
            continue
        idx, ff = np.unique(hull.simplices.ravel(), return_inverse=True)
        verts.append(x[idx])
        faces.append(ff.reshape(-1, 3) + count)
        parts.append(len(ff) // 3)
        count += len(idx)
    if count == 0:
        raise ValueError("cloud has no solid hull")
    return dict(
        pos=mat @ mid,
        rot=mat,
        v=np.vstack(verts),
        f=np.vstack(faces),
        parts=parts,
        mass=0.15,
        inertia=(ext @ ext - ext**2) * 0.15 / 12,
        points=p.astype("f"),
    )


def apply_mass(asset, kg):
    old = float(asset["mass"])
    if not 0.100 <= kg <= 0.800 or not old > 0:
        raise ValueError("invalid mass")
    diag = np.asarray(asset["inertia"], dtype=float) * (kg / old)
    if diag.shape != (3,) or not np.isfinite(diag).all() or not (diag > 0).all():
        raise ValueError("invalid inertia")
    return dict(asset, mass=kg, inertia=diag)

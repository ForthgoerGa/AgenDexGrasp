"""Measure the two outer contact regions on the raw T6B collision pieces."""

from collections.abc import Sequence

import numpy as np
from scipy.spatial import ConvexHull

VERSION = "t6b-side20-v1"
GRID = 25
MIN_CELLS = 125


def side_counts(mesh_pieces: Sequence) -> tuple[int, int]:
    """Return occupied XZ cells in each outer tenth along the longest axis."""
    parts = [np.asarray(part, dtype=float) for part in mesh_pieces]
    if not parts or any(v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all() for v in parts):
        raise ValueError("Expected finite collision vertices in metres")
    vertices = np.vstack(parts)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    dims = np.ptp(vertices, axis=0)
    axes = np.argsort(dims)[[1, 2, 0]]
    width, length, height = dims[axes]
    if min(dims) <= 0:
        raise ValueError("Degenerate collision geometry")
    grid = np.linspace(-0.48, 0.48, GRID)
    x, z = np.meshgrid(grid, grid)
    points = np.array([x.ravel(), z.ravel()]).T * [width, height]
    occupied = np.zeros((2, GRID * GRID), dtype=bool)
    usable = False
    for part in parts:
        local = (part - center)[:, axes]
        if len(local) < 4 or np.linalg.matrix_rank(local - local[0]) < 3:
            continue
        usable = True
        planes = ConvexHull(local).equations
        y = planes[:, 1]
        rhs = -planes[:, 3, None] - planes[:, [0, 2]] @ points.T
        parallel = np.abs(y) < 1e-8
        valid = (rhs[parallel] >= -1e-9).all(axis=0)
        upper = (rhs[y >= 1e-8] / y[y >= 1e-8, None]).min(axis=0)
        lower = (rhs[y <= -1e-8] / y[y <= -1e-8, None]).max(axis=0)
        valid &= upper >= lower
        occupied[0] |= valid & (-lower >= 0.4 * length)
        occupied[1] |= valid & (upper >= 0.4 * length)
    if not usable:
        raise ValueError("No volumetric collision piece")
    return int(occupied[0].sum()), int(occupied[1].sum())


def general(mesh_pieces: Sequence) -> bool:
    return min(side_counts(mesh_pieces)) >= MIN_CELLS

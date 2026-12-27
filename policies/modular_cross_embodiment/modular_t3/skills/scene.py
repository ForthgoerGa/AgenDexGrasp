"""Transform anonymous G1 object observations independently of hand planning."""

from itertools import product

import numpy as np
from dg_primitives import transform_points


def vertices(obj):
    points = obj.vertices_local_m
    if not points:
        points = np.array(list(product((-0.5, 0.5), repeat=3))) * obj.bbox_extents_m
    return transform_points(points, obj.pose_world)


def section(points):
    """Find minimum-width horizontal calipers and a section below the top."""
    low, high = points[:, 2].min(), points[:, 2].max()
    h = high - low
    z = np.clip(0.55 * h, 0.007, max(0.007, h - 0.032)) if h > 0.04 else 0.008
    angles = np.arange(180) * np.pi / 180
    directions = np.array([np.cos(angles), np.sin(angles)])
    spans = np.ptp(points[:, :2] @ directions, axis=0)
    idx = spans.argmin()
    yaw = angles[idx]
    along = points[:, :2] @ directions[:, idx]
    bottom = points[:, 2] <= low + z
    top = points[:, 2] >= low + z
    width = spans[idx]
    # Interpolate the silhouette between adjacent height bands for tapered meshes.
    if h > 0.045 and bottom.any() and top.any():
        a, b = points[bottom, 2].max(), points[top, 2].min()
        lower = along[abs(points[:, 2] - a) < 0.009]
        upper = along[abs(points[:, 2] - b) < 0.009]
        w = np.interp(low + z, [a, b], [np.ptp(lower), np.ptp(upper)])
        if b - a > 0.015:
            width = np.clip(w, 0.72 * width, width)
    return yaw, width, h, z, spans


def upper_section(points, height, spans):
    """Find an exposed stem above a wide foot, including sparse mesh walls."""
    if height < 0.065:
        return None
    z = points[:, 2] - points[:, 2].min()
    upper = points[z >= 0.25 * height]
    if len(upper) < 4 or np.ptp(upper[:, 2]) < 0.32 * height:
        return None
    angles = np.deg2rad(np.arange(180))
    widths = np.ptp(upper[:, :2] @ np.array([np.cos(angles), np.sin(angles)]), axis=0)
    if widths.min() < 0.006 or widths.max() > 0.64 * spans.max():
        return None
    return upper, angles[widths.argmin()], widths


def occupied_section(points, yaw, width):
    """Score occupied bands along the major axis, rejecting gaps and thin ends."""
    if width < 1e-6 or len(points) < 3:
        return np.zeros(2), width
    xy = points[:, :2]
    major = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    across = np.array([np.cos(yaw), np.sin(yaw)])
    side = np.array([-across[1], across[0]])
    if abs(side @ major) < 0.83 or np.ptp(xy @ side) < 1.3 * width:
        return np.zeros(2), width
    longitudinal = xy @ major
    longitudinal -= 0.5 * (longitudinal.max() + longitudinal.min())
    length = np.ptp(longitudinal)
    band_size = np.clip(0.17 * length, 0.012, 0.032)
    height = max(1.0e-6, np.ptp(points[:, 2]))
    candidates = []
    for offset in np.linspace(-0.29 * length, 0.29 * length, 11):
        band = points[abs(longitudinal - offset) <= band_size]
        if len(band) < 3:
            continue
        x = band[:, :2] @ across
        # A local grasp needs material on both sides of the section.
        thickness = np.ptp(band[:, 2])
        breadth = np.ptp(x)
        if breadth < 0.32 * width or thickness < 0.30 * height:
            continue
        merit = (min(1.0, thickness / height) * min(1.0, breadth / width)) ** 0.5
        merit -= 0.32 * abs(offset) / length
        candidates.append((merit, offset, 0.5 * (x.min() + x.max()), breadth))
    if not candidates:
        return np.zeros(2), width
    merit, offset, cross_mid, breadth = max(candidates)
    # Broad, nearly uniform sections retain the central grip.
    if any(abs(o) < 1e-6 and m > merit - 0.09 for m, o, _, _ in candidates):
        return np.zeros(2), width
    x = xy @ across
    correction = cross_mid - 0.5 * (x.max() + x.min())
    along = (offset - correction * (major @ across)) / (major @ side)
    if breadth > 0.85 * width:
        along = np.clip(along, -0.010, 0.010)
    return side * along + across * correction, min(width, breadth + 0.003)

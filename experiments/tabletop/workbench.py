"""Continuous bent worktop, two metal loop supports and flush mounting details.
All three viewers consume the same mesh data. Offsets are in metres.
"""

import numpy as np
import trimesh

from tabletop_spec import INSTALLATION, SURFACE

BASE_Z = INSTALLATION["base_z_m"]
MAX_DROP_MM = 130

FINISH = {
    "Worktop": ((178, 164, 142), (0.323, 0.265, 0.185)),
    "Frame": ((44, 54, 62), (0.031, 0.041, 0.052)),
    "MountRing": ((99, 112, 119), (0.14, 0.165, 0.176)),
    "Fasteners": ((37, 45, 52), (0.028, 0.038, 0.047)),
    "Feet": ((25, 30, 34), (0.017, 0.021, 0.025)),
    "Zone": ((0, 130, 126), (0.012, 0.25, 0.224)),
}


def quad(f, a, b, c, d):
    f.extend(((a, b, c), (a, c, d)))


def closed(v, f):
    g = trimesh.Trimesh(np.array(v).reshape(-1, 3), np.array(f), process=False)
    if g.volume < 0:
        g.invert()
    assert g.is_volume and np.min(g.area_faces) > 1e-12
    return g


def top(z):
    verts = []
    faces = []
    t = np.linspace(0, 1, 31)
    ease = t * t * (3 - 2 * t)
    a = np.linspace(0, np.pi / 2, 15)
    R = 0.037
    r = 0.003
    thickness = 0.034

    def layer(inset, depth):
        rad = R - inset
        xl = -0.16 + R - rad * np.cos(a)
        xr = SURFACE[1][0] - R + rad * np.sin(a)
        y0 = SURFACE[1][1] - R
        x = np.r_[xl, 0.084 + (0.036 + 0.030 * depth / thickness) * t, xr]
        y = np.r_[
            y0 + rad * np.sin(a), np.full_like(t, SURFACE[1][1] - inset), y0 + rad * np.cos(a)
        ]
        heights = np.r_[np.full_like(xl, z), z * (1 - ease), np.zeros_like(xr)] - depth
        strip = np.column_stack((x, -y, heights))
        verts.append(np.vstack((strip, strip[::-1] * [1, -1, 1])))

    for h in np.linspace(0, np.pi / 2, 7):
        layer(r * (1 - np.sin(h)), r * (1 - np.cos(h)))
    for h in np.linspace(0, np.pi / 2, 7):
        layer(r * (1 - np.cos(h)), thickness - r + r * np.sin(h))
    N = len(verts[0])
    for j in range(len(verts) - 1):
        for i in range(N):
            b = j * N + i
            c = j * N + (i + 1) % N
            quad(faces, b, b + N, c + N, c)
    o = N * (len(verts) - 1)
    for i in range(N // 2 - 1):
        quad(faces, i, i + 1, N - i - 2, N - i - 1)
        quad(faces, o + i, o + N - i - 1, o + N - i - 2, o + i + 1)
    return closed(verts, faces)


def corners(rx, ry, r, n):
    loops = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, n)
        loops.extend(
            zip(
                sx * (rx - r) + r * np.cos(a),
                sy * (ry - r) + r * np.sin(a),
                np.cos(a),
                np.sin(a),
            )
        )
    return np.asarray(loops)


def rail(x, z):
    lo = -0.505
    hi = z - 0.034 - 0.016
    path = corners(0.42, (hi - lo) / 2, 0.048, 14)
    section = corners(0.022, 0.016, 0.004, 5)
    verts = []
    faces = []
    for y, h, ny, nz in path:
        for dx, dr, _, _ in section:
            verts.append((x + dx, y + ny * dr, h + (lo + hi) / 2 + nz * dr))
    k = len(section)
    for i in range(len(path)):
        for j in range(k):
            b = i * k + j
            c = i * k + (j + 1) % k
            quad(faces, b, c, (c + k) % len(verts), (b + k) % len(verts))
    return closed(verts, faces)


def zone_segments():
    for x, sx in [(0.32, 1), (0.54, -1)]:
        for y, sy in [(-0.18, 1), (0.18, -1)]:
            for dx, dy in [(sx * 0.035, 0), (0, sy * 0.035)]:
                yield ((x, y, 0.00035), (x + dx, y + dy, 0.00035))


def bench(z=BASE_Z):
    assert -MAX_DROP_MM / 1000 <= z <= 0
    join = trimesh.util.concatenate
    legs = [rail(-0.038, z), rail(0.829, 0)]
    pads = []
    for x in (-0.038, 0.829):
        for y in (-0.349, 0.349):
            pads.append(
                trimesh.creation.cylinder(
                    radius=0.023, height=0.009, sections=36
                ).apply_translation((x, y, -0.5255))
            )
    ring = trimesh.creation.annulus(
        r_min=0.063, r_max=0.082, height=0.00035, sections=96
    ).apply_translation((0, 0, z + 0.000175))
    screws = []
    for a in np.arange(6) * np.pi / 3 + np.pi / 6:
        screws.append(
            trimesh.creation.cylinder(
                radius=0.0039, height=0.0003, sections=6
            ).apply_translation((0.073 * np.cos(a), 0.073 * np.sin(a), z + 0.0005))
        )
    marks = []
    for p, q in zone_segments():
        marks.append(
            trimesh.creation.box(
                np.maximum(np.abs(np.subtract(p, q)), [0.0025, 0.0025, 0.00015])
            ).apply_translation(np.mean([p, q], axis=0))
        )
    return {
        "Worktop": top(z),
        "Frame": join(legs),
        "MountRing": ring,
        "Fasteners": join(screws),
        "Feet": join(pads),
        "Zone": join(marks),
    }

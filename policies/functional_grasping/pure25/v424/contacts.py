"""Measure distal contact and whole-object clearance on reconstructed targets."""

import numpy as np
import scene
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation


class ContactModel:
    def __init__(self, hand, spec):
        self.spec = spec
        self.shadow = hand == "Shadow"
        self.xhand = hand == "XHand"
        self.node = {"Shadow": 26, "XHand": 6, "Wuji": 4}[hand]
        self.frame = "/World/Robot/d" + str(self.node)
        self.pad = self.grid()

    def axes(self, v):
        S, X = self.shadow, self.xhand
        return v[..., [0, 2, 1]] * [1, 1, -1] if S else v if X else v[..., [1, 2, 0]]

    def grid(self):
        S, X, node, spec = self.shadow, self.xhand, self.node, self.spec
        axes = self.axes
        surfaces = []
        for i in [node, node + 1]:
            _, T, _, _, v = spec["nodes"][i]
            if v is None:
                continue
            if i != node:
                v = v @ T[:3, :3].T + T[:3, 3]
            eq = ConvexHull(axes(v) * 1000).equations
            x, y = (
                np.mgrid[-9:10:1, 6:28:1]
                if S
                else np.mgrid[-13:14:1, 12:41:1]
                if X
                else np.mgrid[-6:7:1, 5:26:1]
            )
            xy = np.stack([x.ravel(), y.ravel()], axis=1)
            top = eq[:, 2] > 1e-6
            e = eq[top]
            z = (-(xy @ e[:, :2].T + e[:, 3]) / e[:, 2]).min(1)
            pts = np.c_[xy, z]
            ok = (z > 2) & ((pts @ eq[:, :3].T + eq[:, 3]).max(1) < 0.01)
            surfaces.extend(pts[ok])
        pts = np.array(surfaces)
        pts = pts[np.argsort(-pts[:, 2])]
        pts = pts[np.unique(pts[:, :2], axis=0, return_index=True)[1]]
        return (pts[:, [0, 2, 1]] * [1, -1, 1] if S else pts if X else pts[:, [2, 0, 1]]) * 0.001

    def measure(self, stage, x, r, tree, fingers=False):
        S, X, node, spec = self.shadow, self.xhand, self.node, self.spec
        axes, frame, PAD = self.axes, self.frame, self.pad
        H, B = scene.sim.get_contact_report()
        hits = []
        other_N = pad_N = cap_N = 0.0
        for h in H:
            if not h.num_contact_data:
                continue
            a, b = scene.path(h.actor0), scene.path(h.actor1)
            if scene.target not in (a, b):
                continue
            other = b if a == scene.target else a
            digit = stage.tags.get(other, -1)
            if digit < 0:
                continue
            if digit > 0:
                if not fingers:
                    continue
                last = spec["tips"][digit - 1 if S else digit]
                distal = last - 1 if not X else last - 2
                base = "/World/Robot/d" + str(distal)
                distal_contact = other in (base, "/World/Robot/d" + str(distal + 1))
                for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    c = B[k]
                    n = np.array(list(c.normal))
                    f = abs(n @ np.array(list(c.impulse))) / scene.DT
                    if f < 0.01:
                        continue
                    other_N += f
                    if not distal_contact:
                        continue
                    pos, quat = scene.read(base)
                    A = Rotation.from_quat(quat).as_matrix()
                    v = (np.asarray(list(c.position)) - pos) @ A * 1000
                    depth = -v[1] if S else v[0]
                    normal = abs((n @ A)[1 if S else 0])
                    cap = 25 if S else 35 if X else 22
                    if v[2] >= cap:
                        cap_N += f
                    elif v[2] >= 4 and depth > 2 and normal >= 0.55:
                        pad_N += f
                continue
            org, quat = scene.read(frame)
            M = Rotation.from_quat(quat).as_matrix()
            for k in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = B[k]
                n = np.array(list(c.normal))
                force = abs(n @ np.array(list(c.impulse))) / scene.DT
                if force < 0.01:
                    continue
                p = (np.array(list(c.position)) - org) @ M
                u, v, w = axes(p) * 1000
                tip = v >= (28 if S else 42 if X else 26)
                pad = (
                    other in (frame, frame[:-1] + str(node + 1))
                    and (
                        6 <= v <= 27 and abs(u) <= 9.5
                        if S
                        else 12 <= v <= 40 and abs(u) <= 13.5
                        if X
                        else 5 <= v <= 25 and abs(u) <= 6.5
                    )
                    and w >= 2.5
                    and abs(axes(n @ M)[2]) >= 0.65
                )
                hits.append((force, pad, tip, p))
        total = sum(f for f, *_ in hits)
        good = sum(f for f, pad, *_ in hits if pad)
        tip = sum(f for f, _, end, _ in hits if end)
        area = 0
        if good >= 0.1:
            near = np.zeros(len(PAD), bool)
            for f, pad, end, p in hits:
                if pad and f >= 0.05:
                    near |= np.linalg.norm(PAD - p, axis=1) < 0.009
            query = (PAD[near] @ M.T + org - x) @ r
            area = int(np.sum(tree.query(query)[0] <= 0.002))
        return total, good, tip, area, other_N, pad_N, cap_N


MIN_LIFT = 0.10


def lift_trace(vertices, x0, r0, history):
    # For rigid triangles/convex parts, the minimum of a linear projection
    # is at a vertex. Include every part and every recorded hold frame.
    v = np.asarray(vertices, dtype=float)
    z = np.array([x[2] for x, r in history])
    axes = np.array([r[2] for x, r in history])
    bottom = np.full(len(z), np.inf)
    rise = bottom.copy()
    for start in range(0, len(v), 4096):
        chunk = v[start : start + 4096]
        height = axes @ chunk.T + z[:, None]
        bottom = np.minimum(bottom, height.min(axis=1))
        rise = np.minimum(rise, (height - (chunk @ r0[2] + x0[2])).min(axis=1))
    return np.column_stack([bottom, rise])


def whole(trace):
    return bool(trace.shape == (121, 2) and np.isfinite(trace).all() and trace.min() >= MIN_LIFT)


def force_stats(good):
    low, mid, upper = np.quantile(good, [0.1, 0.5, 0.9])
    return dict(
        pad_p10_N=round(float(low), 3),
        pad_median_N=round(float(mid), 3),
        pad_span_N=round(float(upper - low), 3),
        pad_peak_N=round(float(max(good)), 3),
    )


def quality(samples):
    _, _, all_thumb, pad, cap, area, other, pulp, tip = samples.T
    share = lambda n, d: float(n.sum() / max(1.0e-9, d.sum()))
    full = all_thumb + other
    caps = cap + tip
    both = pad + pulp
    return dict(
        pad=round(share(pad, all_thumb), 4),
        finger_pad=round(share(pulp, other), 4),
        finger_tip=round(share(tip, other), 4),
        thumb_tip=round(share(cap, all_thumb), 4),
        all_pad=round(share(both, full), 4),
        all_tip=round(share(caps, full), 4),
        tip_dominated=bool(share(caps, full) >= 0.95),
        area=float(np.quantile(area, 0.25)),
        duty=round(float(np.mean(pad >= 0.1)), 4),
        **force_stats(pad),
    )


def grade(values, clearance, positions, rotations, peak):
    if (
        values.shape != (121, 9)
        or clearance.shape != (121, 2)
        or len(positions) != 121
        or len(rotations) != 121
    ):
        raise ValueError("incomplete hold")
    if not all(np.isfinite(x).all() for x in (values, clearance, positions, rotations)):
        raise ValueError("bad observation")
    drift = float(np.linalg.norm(positions - positions[0], axis=1).max())
    turn = float(Rotation.from_matrix(rotations @ rotations[0].T).magnitude().max())
    checks = dict(
        whole=whole(clearance),
        hold=bool(values[:, 0].min() >= 0.1),
        intent=bool((values[:, 1] == 1.0).all()),
        stable=bool(drift < 0.015 and turn < 0.22),
    )
    return dict(
        ok=all(checks.values()),
        checks=checks,
        **quality(values),
        tip_N=round(float(peak), 4),
        bottom_mm=round(float(clearance[:, 0].min() * 1000), 3),
        min_rise_mm=round(float(clearance[:, 1].min() * 1000), 3),
        mm=round(float(values[:, 0].min() * 1000), 2),
        drift_mm=round(drift * 1000, 3),
        turn_deg=round(float(np.rad2deg(turn)), 3),
    )


class Score:
    """Read-only instrumentation. Nothing from this class drives the hand."""

    def __init__(self, stage, task, x0, r0):
        self.stage = stage
        self.tree = cKDTree(stage.points)
        self.x0 = x0
        self.r0 = r0
        self.axis = r0.T @ np.asarray(task["frame"])[:, 0]
        u = stage.points @ self.axis
        self.lo, self.hi = u.min() + np.ptp(u) * np.array(task["interval"])
        self.tip = 0.0
        self.reset_window()

    def reset_window(self):
        self.frames = []
        self.values = []

    def region(self, x, r):
        cs = scene.contacts(x, np.column_stack((r @ self.axis, r[:, 1:])), self.stage.tags)
        total = sum(f for _, _, f, _ in cs)
        inside = sum(f for d, a, f, _ in cs if d >= 0 and self.lo <= a <= self.hi)
        opp = sum(f for d, a, f, _ in cs if d > 0 and self.lo <= a <= self.hi)
        return (
            x[2] - self.x0[2] >= 0.1
            and inside > 0.1
            and inside >= 0.85 * total
            and opp > 0.1
            and not any(d == -2 or (f > 0.05 and not self.lo <= a <= self.hi) for d, a, f, _ in cs)
        )

    def add(self, x, r):
        metrics = self.stage.contact_model.measure(self.stage, x, r, self.tree, True)
        self.tip = max(self.tip, metrics[2])
        self.values.append([float(x[2] - self.x0[2]), float(self.region(x, r)), *metrics])
        self.frames.append((x, r))

    def finish(self):
        clearance = lift_trace(self.stage.vertices, self.x0, self.r0, self.frames)
        values = np.array(self.values)
        xyz, rot = map(np.asarray, zip(*self.frames))
        return grade(values, clearance, xyz, rot, self.tip), values, clearance


def merit(m):
    """Prefer stable, well supported grasps among physically successful previews."""
    if not m["ok"]:
        return -1.0e5
    return float(
        55.0 * m["all_pad"]
        + 17.0 * m["pad"]
        + 19.0 * m["finger_pad"]
        - 18.0 * m["all_tip"]
        - 42.0 * m["all_tip"] ** 4
        + 8.0 * min(1.0, m["area"] / 85.0)
        + 8.0 * min(1.0, m["pad_p10_N"] / 10.0)
        + 0.32 * min(70.0, min(m["min_rise_mm"], m["bottom_mm"]) - 100.0)
        - 2.0 * m["drift_mm"]
        - 2.1 * m["turn_deg"]
    )

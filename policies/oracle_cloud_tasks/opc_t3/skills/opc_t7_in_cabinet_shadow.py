"""Frontal cabinet extraction and Shadow hand control."""

from itertools import product

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec
from dg_primitives import (
    euler_xyz_to_matrix,
    hand_kinematic_frame,
    kinematic_tree_from_embodiment,
    pose7d_to_matrix,
)

from ._motion import palmar_grasp_basis
from .cloud_policy import CloudFrame


Box = tuple[np.ndarray, np.ndarray]


def _planes(xyz_m: np.ndarray, axis: int) -> list[tuple[float, np.ndarray]]:
    values = xyz_m[:, axis]
    bins, counts = np.unique(np.rint(values * 500), return_counts=True)
    faces = []
    for i in np.argsort(-counts)[:24]:
        if counts[i] < max(8, .16 * counts.max()):
            break
        points = xyz_m[np.abs(values - bins[i] / 500) <= .002]
        planar = np.delete(points, axis, axis=1)
        lower, upper = np.quantile(planar, [.01, .99], axis=0)
        span = upper - lower
        if min(span) < .115 or max(span) < .17:
            continue
        cells = np.clip(np.floor(8 * (planar - lower) / span), 0, 7).astype(int)
        occupancy = np.bincount(cells[:, 0] * 8 + cells[:, 1])
        if np.count_nonzero(occupancy >= max(1, len(points) / 260)) < 32:
            continue
        level = float(np.median(points[:, axis]))
        if all(abs(level - other) > .004 for other, _ in faces):
            faces.append((level, points))
    return sorted(faces, key=lambda face: face[0])


def _obstacles(xyz_m: np.ndarray, box: Box) -> list[Box]:
    lo, hi = box
    keep = ((xyz_m > lo + [.002, .007, .007]) & (xyz_m < hi - .007)).all(1)
    points = xyz_m[keep]
    if not len(points):
        return []
    cells, labels, counts = np.unique(
        np.floor(points[:, :2] / .012).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    active = {tuple(cell): i for i, cell in enumerate(cells)}
    obstacles = []
    while active:
        first, index = active.popitem()
        stack = [first]
        cluster = [index]
        while stack:
            x, y = stack.pop()
            for dx, dy in product(range(-1, 2), repeat=2):
                neighbor = (x + dx, y + dy)
                if neighbor in active:
                    stack.append(neighbor)
                    cluster.append(active.pop(neighbor))
        if counts[cluster].sum() >= 6:
            component = points[np.isin(labels.reshape(-1), cluster)]
            low, high = component.min(0), component.max(0)
            if high[2] > lo[2] + .007:
                low[2] = lo[2]
                obstacles.append((low, high))
    return sorted(obstacles, key=lambda pair: -np.prod(pair[1] - pair[0]))[:12]


def _scene(environment_m: np.ndarray, target_m: np.ndarray) -> tuple[Box, list[Box], list[Box], float]:
    xyz = np.asarray(environment_m, dtype=float)
    low, high = target_m.min(0), target_m.max(0)
    horizontal = _planes(xyz, 2)
    support_limit = min(low[2] + .030, np.quantile(target_m[:, 2], .32) + .003)
    shelves = [(z, pts) for z, pts in horizontal if z <= support_limit
               and np.all(pts[:, :2].min(0) <= low[:2]) and np.all(pts[:, :2].max(0) >= high[:2])]
    if len(shelves) > 1:
        shelves = [(z, pts) for z, pts in shelves if z <= low[2] + .008 or len(pts) >= .5 * len(shelves[-2][1])]
    roofs = [(z, pts) for z, pts in horizontal if z >= high[2] - .002]
    floor = shelves[-1][0] if shelves else float(low[2])
    roof = roofs[0][0] if roofs else floor + max(.265, high[2] - floor + .075)
    vertical = xyz[(xyz[:, 2] > floor + .008) & (xyz[:, 2] < roof - .008)]
    sides = _planes(vertical, 1)
    left = [(y, pts) for y, pts in sides if y < low[1] + .002]
    right = [(y, pts) for y, pts in sides if y > high[1] - .002]
    back = [(x, pts) for x, pts in _planes(vertical, 0) if x > high[0] - .002]
    faces = [group[0][1] for group in (roofs, left[-1:], right[:1]) if group]
    edge = np.vstack(faces) if faces else target_m
    lip = min(float(np.quantile(edge[:, 0], .001)), float(low[0] - .006))
    if not faces:
        lip = low[0] - .165
        floor = max(floor, float(low[2]))
        roof = max(roof, floor + .255)
    lo = np.array([lip, left[-1][0] if left else min(edge[:, 1].min(), low[1] - (.09 if faces else .16)), floor])
    hi = np.array([back[0][0] if back else max(edge[:, 0].max(), high[0] + (.04 if faces else .09)),
                   right[0][0] if right else max(edge[:, 1].max(), high[1] + (.09 if faces else .16)), roof])
    panels = []
    for axis, sign in ((0, 1), (1, 1), (1, -1), (2, -1), (2, 1)):
        a, b = lo.copy(), hi.copy()
        if sign > 0:
            a[axis], b[axis] = hi[axis], hi[axis] + .018
        else:
            a[axis], b[axis] = lo[axis] - .018, lo[axis]
        panels.append((a, b))
    table = max((z for z, pts in shelves if pts[:, 0].min() < lip - .05), default=floor - .018)
    return (lo, hi), panels, _obstacles(xyz, (lo, hi)), table


class _Joint:
    def __init__(self, spec: KinematicJointSpec) -> None:
        self.parent, self.child = spec.parent, spec.child
        self.kind, self.name = spec.joint_type, spec.name
        self.mimic_joint = spec.mimic_joint
        self.mimic_multiplier = spec.mimic_multiplier
        self.mimic_offset = spec.mimic_offset_rad
        self.axis = np.asarray(spec.axis, dtype=float)
        self.axis = self.axis / max(np.linalg.norm(self.axis), 1e-9)
        self.origin = np.eye(4)
        self.origin[:3, 3] = spec.origin_xyz_m
        self.origin[:3, :3] = euler_xyz_to_matrix(*spec.origin_rpy_rad)


def _ordered_joints(body: EmbodimentPublicSpec, root: str) -> list[_Joint]:
    children: dict[str, list[_Joint]] = {}
    for spec in body.kinematic_joints:
        children.setdefault(spec.parent, []).append(_Joint(spec))
    queue = [root]
    edges = []
    for link in queue:
        for joint in children.pop(link, []):
            edges.append(joint)
            queue.append(joint.child)
    return edges


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.moveaxis(v, -1, 0)
    zero = x * 0
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(v.shape + (3,))


class _Model:
    def __init__(self, body: EmbodimentPublicSpec, frame: CloudFrame) -> None:
        target_m = np.asarray(frame.targets_m[0], dtype=float)
        target_m = target_m[np.lexsort(target_m.T)]
        self.box, self.panels, self.clutter, self.table_m = _scene(frame.environment_m, target_m)
        self.low, self.high = target_m.min(0), target_m.max(0)
        self.level_closure = False
        self.pad_m = .008
        self.low_entry = False
        self.shallow = self.high[2] - self.low[2] < .038
        self.thin = self.shallow and self.high[2] - self.box[0][2] < .022
        self.points = target_m
        self.axes = _basis(target_m)
        self.high_lane = bool(self.clutter and self.exit_lane()[0] > .05)
        self.body = body
        self.tree = tree = kinematic_tree_from_embodiment(body)
        self.base = body.base_pose_world
        self.active = [body.joint_names.index(n) for n in tree.active_joint_names]
        self.n = n = body.arm_dof
        self.limits = limits = np.array(body.joint_limits_rad)
        if not limits[:n].size or not limits[n:].size or not np.isfinite(limits).all():
            raise ValueError("missing motion limits")
        self.home = np.clip(frame.q_rad, *limits.T)
        self.hl = limits[n:]
        self.rate = _rates(body)
        ordered = _ordered_joints(body, tree.root_link)
        self.horder = [body.joint_names.index(nm) - n for nm in tree.hand_joint_names]
        self.neutral = np.clip(np.zeros(body.hand_dof), *self.hl.T)
        lo, hi = self.hl.T
        self.flex = np.where(
            abs(lo + hi) < 0.15 * (hi - lo), 0.0, np.where(hi > -lo, hi, lo)
        )
        calibration = hand_kinematic_frame(
            tree,
            body.palm_link,
            body.fingertip_links,
            self.neutral[self.horder],
            (0.56 * self.flex)[self.horder],
        )
        self.basis = calibration["canonical_to_palm_rot"]
        tips = np.array(list(calibration["fingertip_open_palm_m"].values()))
        if not tips.size or not np.isfinite(tips).all():
            raise ValueError("no valid fingertips")
        self.opposing = np.argmin((tips @ self.basis.T)[:, 2])
        for i, tip in enumerate(body.fingertip_links):
            if "thumb" in tip.lower() or "thtip" in tip.lower():
                self.opposing = i
                break
        parents = {j.child: j.parent for j in body.kinematic_joints}
        owners = {}
        for i, tip in enumerate(body.fingertip_links):
            visited = set()
            while tip != body.palm_link:
                if tip in visited:
                    raise ValueError("invalid link cycle")
                visited.add(tip)
                owners.setdefault(tip, []).append(i)
                tip = parents[tip]
        links = {body.palm_link}
        self.edges = []
        self.paths = {body.palm_link: []}
        for edge in ordered:
            if edge.parent not in links:
                continue
            links.add(edge.child)
            index = None
            if edge.kind != "fixed":
                index = body.joint_names.index(edge.mimic_joint or edge.name) - n
            K = skew(edge.axis)
            self.edges.append((edge, index, K, K @ K))
            self.paths[edge.child] = self.paths[edge.parent] + (
                [] if index is None else [index]
            )
        for edge, *_ in self.edges:
            if edge.kind == "fixed" and edge.parent in owners:
                owners.setdefault(edge.child, owners[edge.parent])
        self.spheres = [
            item for item in body.link_collision_spheres if item[0] in links
        ]
        incoming = {e.child: e for e in ordered}
        self.pads = []
        self.backs = []
        for tip in body.fingertip_links:
            e = incoming[tip]
            direction = e.origin[:3, :3].T @ e.origin[:3, 3]
            direction /= max(1e-7, np.linalg.norm(direction))
            self.pads.append(len(self.spheres))
            self.spheres.append((tip, -0.008 * direction, 0.008))
            self.backs.append(len(self.spheres))
            self.spheres.append((tip, -0.024 * direction, 0.008))
        self.backs = np.array(self.backs)
        self.pads = np.array(self.pads)
        self.labels = np.array(
            [
                owners[link][0] if len(owners.get(link, [])) == 1 else -1
                for link, _, _ in self.spheres
            ]
        )
        self.groups = {}
        for i, (link, p, r) in enumerate(self.spheres):
            self.groups.setdefault(link, []).append(i)
        self.local = np.array([p for _, p, _ in self.spheres])
        self.r = np.array([r for _, _, r in self.spheres])

        self.arm = []
        link = body.palm_link
        visited = set()
        while link in incoming:
            if link in visited:
                raise ValueError("invalid link cycle")
            visited.add(link)
            e = incoming[link]
            K = skew(e.axis)
            idx = None if e.kind == "fixed" else body.joint_names.index(e.name)
            self.arm.insert(0, (e, idx, K, K @ K))
            link = e.parent
        self.root = pose7d_to_matrix(self.base)
        f = self.tree.link_transforms(self.home[self.active], self.base)
        wrist = next(e for e, i, _, _ in reversed(self.arm) if i is not None)
        to_hand = np.linalg.inv(f[body.palm_link])
        pivot = (to_hand @ f[wrist.child])[:3, 3]
        axis = (to_hand @ f[wrist.child])[:3, :3] @ wrist.axis
        wrist_points = [
            (to_hand @ f[l] @ np.r_[point, 1.0])[:3]
            for l, point, r in body.link_collision_spheres
            if l == wrist.parent
        ]
        if wrist_points:
            self.wrist = pivot + axis * np.median(
                (np.array(wrist_points) - pivot) @ axis
            )
        else:
            self.wrist = pivot
        self.arm_template = self.arm_collision_template()

    def hand(self, q: np.ndarray, rotation: np.ndarray, *, derivatives: bool = True) -> tuple[np.ndarray, np.ndarray]:
        k, m = q.shape
        frames = {self.body.palm_link: (np.zeros((k, 3)), rotation)}
        jac = {self.body.palm_link: np.zeros((k, 6, m))}
        for edge, index, K, KK in self.edges:
            p, R = frames[edge.parent]
            p = p + R @ edge.origin[:3, 3]
            R = R @ edge.origin[:3, :3]
            J = jac[edge.parent]
            if index is not None:
                J = J.copy()
                a = edge.mimic_multiplier if edge.mimic_joint is not None else 1.0
                angle = (a * q[:, index] + edge.mimic_offset)[:, None]
                axis = R @ edge.axis
                if edge.kind == "prismatic":
                    p += axis * angle
                    J[:, :3, index] += a * axis
                else:
                    J[:, :3, index] += a * np.cross(p, axis)
                    J[:, 3:, index] += a * axis
                    R = R @ (
                        np.eye(3)
                        + np.sin(angle)[:, :, None] * K
                        + (1 - np.cos(angle))[:, :, None] * KK
                    )
            frames[edge.child] = p, R
            jac[edge.child] = J
        points = np.empty((k, len(self.r), 3))
        D = np.empty(points.shape + (m if derivatives else 0,))
        for link, ids in self.groups.items():
            p, R = frames[link]
            s = self.local[ids] @ R.transpose(0, 2, 1) + p[:, None]
            points[:, ids] = s
            if derivatives:
                D[:, ids] = jac[link][:, None, :3] - skew(s) @ jac[link][:, None, 3:]
        return points, D

    def arm_fk(self, q: np.ndarray, frames: dict | None = None) -> tuple[np.ndarray, ...]:
        p = self.root[:3, 3]
        R = np.broadcast_to(self.root[:3, :3], (len(q), 3, 3))
        pivots = np.empty((len(q), self.n, 3))
        axes = np.empty_like(pivots)
        for edge, i, K, KK in self.arm:
            p = p + R @ edge.origin[:3, 3]
            R = R @ edge.origin[:3, :3]
            if i is not None:
                axes[:, i] = R @ edge.axis
                pivots[:, i] = p
                t = q[:, i, None, None]
                R = R @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * KK)
            if frames is not None:
                frames[edge.child] = p, R
        return p, R, pivots, axes

    def solve(self, initial: np.ndarray, goal: np.ndarray, rot: np.ndarray, local: np.ndarray,
              iters: int = 18, weight: float = .16) -> np.ndarray:
        if not initial.size:
            raise ValueError("empty IK input")
        q = initial.copy()
        for step in range(iters):
            p, R, pivots, axes = self.arm_fk(q)
            x = p + (R @ local[:, :, None])[:, :, 0]
            W = rot @ R.transpose(0, 2, 1)
            omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
            Jt = np.concatenate(
                (np.cross(axes, x[:, None] - pivots), weight * axes), axis=2
            )
            err = np.column_stack((goal - x, weight * omega))
            dq = np.linalg.solve(
                Jt @ Jt.transpose(0, 2, 1) + 0.00024 * np.eye(self.n),
                Jt @ err[:, :, None],
            )[:, :, 0]
            q = np.clip(
                q + dq / np.maximum(1.0, abs(dq).max(1, keepdims=True) / 0.28),
                *self.limits[: self.n].T,
            )
            if abs(dq).max() < 0.0001:
                break
        return q

    def elbow_seeds(self, home: np.ndarray) -> np.ndarray:
        _, _, pivots, axes = self.arm_fk(home[None])
        joints = pivots[0]
        length = np.cumsum(np.linalg.norm(np.diff(joints, axis=0), axis=1))
        mid = np.searchsorted(length, 0.5 * length[-1])
        jac = np.cross(axes[0], joints[mid] - joints)
        jac[mid:] = 0.0
        side = -np.sign(joints[mid, 1]) or 1.0
        offsets = np.array([[0, side, -0.2], [0, 0, -1.0]]) @ jac.T
        offsets *= 0.85 / np.maximum(0.02, abs(offsets).max(1, keepdims=True))
        return np.clip(home + offsets, *self.limits[: self.n].T)

    def path_entry_cost(self, arms: list[np.ndarray], local: np.ndarray) -> np.ndarray:
        pts, B = self.points, self.axes
        mid = ((pts @ B.T).min(0) + (pts @ B.T).max(0)) * 0.5
        extent = 0.5 * np.ptp(pts @ B.T, axis=0)
        k = len(local)
        proxy = np.where(self.labels < 0, self.r, np.minimum(self.r, 0.010))
        closest = np.full(k, 1.0)
        for a, b in zip(arms, arms[1:]):
            for q in np.linspace(a, b, 5)[1:]:
                p, R = self.arm_fk(q)[:2]
                points = (local @ R.transpose(0, 2, 1) + p[:, None]) @ B.T - mid
                out = abs(points) - extent
                gap = (
                    np.linalg.norm(np.maximum(0.0, out), axis=2)
                    + np.minimum(0.0, out.max(2))
                    - proxy
                )
                closest = np.minimum(closest, gap.min(1))
        return np.maximum(0.0, 0.003 - closest)

    def arm_collision_template(self) -> tuple[list, np.ndarray, np.ndarray]:
        groups = {}
        for l, s, r in self.body.link_collision_spheres:
            if l not in self.paths:
                groups.setdefault(l, []).append((*s, r))
        link_groups = []
        ancestors = np.zeros(self.n)
        for edge, i, K, KK in self.arm:
            if i is not None:
                ancestors[i] = 1.0
            if edge.child in groups:
                data = np.array(groups[edge.child])
                link_groups.append(
                    (
                        edge.child,
                        data[:, :3],
                        data[:, 3],
                        np.tile(ancestors, (len(data), 1)),
                    )
                )
        radii = np.concatenate([g[2] for g in link_groups] + [self.r, self.r])
        masks = np.vstack(
            [g[3] for g in link_groups] + [np.ones((2 * len(self.r), self.n))]
        )
        return link_groups, radii, masks

    def project(
        self,
        q,
        goal,
        rot,
        local,
        open_points,
        shut_points,
        iterations=13,
        headroom=None,
    ):
        if headroom is None:
            headroom = 0.065 if self.high_lane else 0.033
        link_groups, radii, masks = self.arm_template
        local_hand = np.concatenate([open_points, shut_points], axis=1)
        lo, hi = self.box
        batch = np.arange(len(q))[:, None]
        n = 6
        initial = q.copy()
        for _ in range(iterations):
            frames = {}
            p, R, pivots, axes = self.arm_fk(q, frames)
            x = p + (R @ local[:, :, None])[:, :, 0]
            points = [
                pts @ frames[l][1].transpose(0, 2, 1) + frames[l][0][:, None]
                for l, pts, _, _ in link_groups
            ]
            points.append(local_hand @ R.transpose(0, 2, 1) + p[:, None])
            pts = np.concatenate(points, axis=1)
            excess = np.stack(
                (
                    lo[2] + (-0.011) - pts[:, :, 2],
                    pts[:, :, 2] - hi[2] + headroom,
                    lo[1] + 0.012 - pts[:, :, 1],
                    pts[:, :, 1] - hi[1] + 0.012,
                    pts[:, :, 0] - hi[0] + 0.008,
                ),
                axis=-1,
            )
            normals = np.array(
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ]
            )
            face = excess.argmax(2)
            inward = normals[face]
            depth = excess.max(2)
            front = pts[:, :, 0] - lo[0] + 0.009
            outside = front < depth
            depth = np.minimum(depth, front) + radii
            inward[outside] = [-1.0, 0.0, 0.0]
            for a, b in self.clutter:
                v = pts - np.clip(pts, a, b)
                dist = np.linalg.norm(v, axis=2)
                err = radii + 0.009 - dist
                use = err > depth
                inward[use] = v[use] / np.maximum(dist[use, None], 1e-6)
                depth = np.maximum(depth, err)
            pick = (
                np.argsort(-depth, axis=1)[:, :n]
                if depth.shape[1] <= n
                else np.argpartition(-depth, n, axis=1)[:, :n]
            )
            violation = np.maximum(0.0, depth[batch, pick])
            normal = inward[batch, pick] * ((violation > 0)[:, :, None])
            lever = np.cross(
                pts[batch, pick][:, :, None] - pivots[:, None], normal[:, :, None]
            )
            avoid = (lever * axes[:, None]).sum(-1) * masks[pick]
            W = rot @ R.transpose(0, 2, 1)
            omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
            jt = np.concatenate(
                (
                    np.cross(axes, x[:, None] - pivots),
                    0.055 * axes,
                    2.0 * avoid.transpose(0, 2, 1),
                ),
                axis=2,
            )
            error = np.column_stack((goal - x, 0.055 * omega, 2.0 * violation))
            rhs = (jt @ error[:, :, None])[:, :, 0] + 0.000018 * (initial - q)
            dq = np.linalg.solve(
                jt @ jt.transpose(0, 2, 1) + 0.00015 * np.eye(self.n), rhs[:, :, None]
            )[:, :, 0]
            q = np.clip(
                q + dq / np.maximum(1.0, abs(dq).max(1, keepdims=True) / 0.14),
                *self.limits[: self.n].T,
            )
        return q

    def exit_lane(self) -> tuple[float, float]:
        lo, hi = self.box
        if not self.clutter:
            return 0.022, 0.0
        rise = 0.022
        for a, b in self.clutter:
            if (
                b[0] < self.low[0]
                and b[1] > self.low[1] - 0.002
                and a[1] < self.high[1] + 0.002
            ):
                rise = max(rise, b[2] - self.low[2] + 0.012)
        if rise <= 0.055:
            return rise, 0.0
        options = []
        for offset in np.arange(-0.120, 0.121, 0.01):
            left, right = self.low[1] + offset, self.high[1] + offset
            if left < lo[1] + 0.024 or right > hi[1] - 0.024:
                continue
            dz = 0.022
            for a, b in self.clutter:
                if a[0] > self.high[0] + 0.005:
                    continue
                if b[1] > left - 0.007 and a[1] < right + 0.007:
                    dz = max(dz, b[2] - self.low[2] + 0.015)
            if dz + self.high[2] + 0.010 < hi[2]:
                options.append(
                    (dz + abs(offset) * 0.75, dz, float(offset))
                )
        if not options:
            return 0.022, 0.0
        _, rise, offset = min(options)
        return rise, offset

def _basis(pts: np.ndarray) -> np.ndarray:
    angles = np.linspace(-np.pi / 2, np.pi / 2, 181)
    axes = np.column_stack((np.sin(angles), np.cos(angles), np.zeros_like(angles)))
    axis = axes[np.argmin(np.ptp(pts @ axes.T, axis=0))] if len(pts) > 2 else axes[90]
    if abs(axis[0]) > 0.72:
        axis = np.array([-axis[1], axis[0], 0.0]) * np.sign(axis[0])
    along = np.array([axis[1], -axis[0], 0.0])
    return np.stack([along, axis, [0.0, 0.0, 1.0]])


def cross_section(points: np.ndarray, axis: np.ndarray, center: np.ndarray) -> tuple[float, np.ndarray]:
    around = np.array([axis[1], -axis[0], 0.0])
    t = np.arange(32) * np.pi / 16
    tangent = np.cos(t)[:, None] * around + np.sin(t)[:, None] * [0.0, 0.0, 1.0]
    normals = np.vstack([d * tangent for d in (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)])
    limits = []
    for sign in (-1.0, 1.0):
        slopes = normals + sign * axis
        bound = ((points - center) @ slopes.T).max(0)
        limits.append(
            max(0.0, np.min(bound + 0.0015 * np.linalg.norm(slopes, axis=1)) - 0.0015)
        )
    return (limits[0] + limits[1]), 0.5 * (limits[1] - limits[0]) * axis


def contact_band(pts: np.ndarray, basis: np.ndarray) -> np.ndarray:
    z = pts[:, 2]
    h = np.ptp(z)
    upper = pts[z > z.min() + 0.42 * h]
    if len(upper) < 4:
        upper = pts
    local = pts @ basis.T
    a, b = local.min(0), local.max(0)
    band = upper @ basis.T
    mid = 0.5 * (a + b)
    if np.ptp(band[:, 1]) < 0.65 * (b[1] - a[1]):
        mid[:2] = 0.5 * (band.min(0) + band.max(0))[:2]
        mid[2] = a[2] + 0.61 * h
    elif b[1] - a[1] > 1.6 * (b[0] - a[0]):
        peak = local[z > z.min() + 0.75 * h].mean(0)
        mid[1] += 0.62 * (peak[1] - mid[1])
        mid[2] = a[2] + max(0.014, 0.37 * h)
    else:
        mid[2] = a[2] + np.clip(0.39 * h, 0.014, 0.041)
    c = mid @ basis
    for axis in basis[1::-1]:
        _, shift = cross_section(pts, axis, c)
        c += shift
    return c


def raised_rim(pts: np.ndarray, axes: np.ndarray, center: np.ndarray, height: float) -> np.ndarray:
    along = (pts - center) @ axes[1]
    z = pts[:, 2]
    mid = abs(along) <= 0.010
    if not mid.any() or z[mid].max() > z.min() + 0.25 * height:
        return center
    outer = np.argmax(
        [z[along < along.min() + 0.012].max(), z[along > along.max() - 0.012].max()]
    )
    edge = along.max() - 0.008 if outer else along.min() + 0.008
    band = abs(along - edge) < 0.010
    c = center + axes[1] * edge
    c[2] = max(z.min() + 0.014, 0.5 * (z[band].min() + z[band].max()))
    _, shift = cross_section(pts[band], axes[0], c)
    return c + shift


def parallel_sides(pts: np.ndarray, axes: np.ndarray, center: np.ndarray, floor: float) -> np.ndarray:
    dz = min(0.010, 0.75 * (center[2] - floor))
    bounds = []
    for z in (-dz, 0.0, dz):
        limits = []
        for axis in axes:
            width, shift = cross_section(pts, axis, center + [0.0, 0.0, z])
            limits.append(width * 0.5 + np.array([-1.0, 1.0]) * (shift @ axis))
        bounds.append(limits)
    bottom, _, top = np.asarray(bounds)
    return np.maximum(bottom - top, 0.0).max(1)


def _edge_loss(strip: np.ndarray, axis: np.ndarray, tangent: np.ndarray,
               center: np.ndarray, width: float) -> float:
    if len(strip) < 40:
        return 0.
    rel = strip - center
    depth = rel @ axis
    along = rel @ tangent
    worst = 0.
    for sign in (-1., 1.):
        side = sign * depth
        for offset in (-.010, 0., .010):
            local = np.abs(along - offset) < .006
            if np.count_nonzero(local) < 5:
                worst = max(worst, .005)
                continue
            edge = np.max(side[local])
            heights = rel[local & (side > edge - .004), 2]
            loss = abs(edge - .5 * width) + max(.0, .003 - heights.max(), .003 + heights.min())
            worst = max(worst, float(loss))
    return worst


def _low_pinch(points: np.ndarray, axes: np.ndarray, center: np.ndarray,
               shelf: Box) -> tuple[np.ndarray, int, float]:
    floor = points[:, 2].min()
    height = np.ptp(points[:, 2])
    contact = center.copy()
    contact[2] = max(shelf[0][2] + .006, floor + np.clip(.43 * height, .006, .012))
    best = None
    for i, axis in enumerate(axes[:2]):
        tangent = axes[1 - i]
        length = np.ptp(points @ tangent)
        for fraction in (0., -.16, .16, -.28, .28):
            c = contact + fraction * length * tangent
            transverse = (points - c) @ tangent
            strip = points[abs(transverse) <= .017]
            if len(strip) < 8:
                if fraction:
                    continue
                strip = points
            width, shift = cross_section(strip, axis, c)
            if width < .005:
                continue
            c += shift
            envelope = (strip - c) @ axis
            overhang = np.maximum(0., np.max(abs(envelope)) - .5 * width)
            opening_m = _opening_room(points, c, axis, width)
            limits = c + np.array([[-1.], [1.]]) * (opening_m[:, None] + .002) * axis
            clearance = np.clip(limits, shelf[0], shelf[1]) - limits
            profile = _edge_loss(strip, axis, tangent, c, width)
            loss = (.4 * width + 2 * overhang + .043 * abs(fraction) + 3 * profile
                    + 10 * np.linalg.norm(clearance) + 3 * max(0., .032 - length)
                    + 2 * max(0., opening_m.sum() - .105))
            if best is None or loss < best[0]:
                best = loss, c, i, width
    if best is None:
        widths = np.ptp(points @ axes[:2].T, axis=0)
        return contact, int(np.argmin(widths)), float(min(widths))
    return best[1], best[2], float(best[3])


def _pad_envelope(points: np.ndarray, center: np.ndarray, axis: np.ndarray,
                  *, descent: bool = False) -> np.ndarray:
    across = (points - center) @ axis
    along = (points - center) @ np.array([axis[1], -axis[0], 0.])
    height = points[:, 2] - center[2]
    if descent:
        height = np.minimum(0., height)
    offsets = np.array([0., -.0105, .0105])
    remaining = .011**2 - (along[:, None] - offsets)**2 - height[:, None]**2
    radius = np.sqrt(np.maximum(0., remaining))
    sides = across[:, None, None] * np.array([-1., 1.])
    return np.max(np.where(remaining[:, :, None] > 0., sides + radius[:, :, None], -np.inf), axis=0)


def _opening_room(points: np.ndarray, center: np.ndarray, axis: np.ndarray, width_m: float) -> np.ndarray:
    approach_m = _pad_envelope(points, center, axis, descent=True)
    return np.maximum(approach_m.max(0) + .009, .5 * width_m + .020)


def _ridge_pinch(points: np.ndarray, axes: np.ndarray, shelf: Box) -> tuple[np.ndarray, float] | None:
    z = points[:, 2]
    crown = points[z >= z.min() + .42 * np.ptp(z)]
    if len(crown) < 40:
        return None
    local = crown @ axes.T
    span = np.ptp(local, axis=0)
    if span[0] < max(.045, 2. * span[1]) or span[1] < .008:
        return None
    center = ((local.min(0) + local.max(0)) / 2.) @ axes
    across = abs((points - center) @ axes[1])
    flange = z[across > .5 * span[1] + .003]
    if len(flange) < 8:
        return None
    center[2] = max(center[2], flange.max() + .014)
    if z.max() - center[2] < .010:
        return None
    width, shift = cross_section(crown, axes[1], center)
    center += shift
    strip = crown[abs((crown - center) @ axes[0]) < .017]
    if (len(strip) < 40 or width < .008
            or _edge_loss(strip, axes[1], axes[0], center, width) > .006):
        return None
    limits = center + np.array([[-1.], [1.]]) * (.5 * width + .029) * axes[1]
    if np.any(limits < shelf[0]) or np.any(limits > shelf[1]):
        return None
    return center, float(width)


def _fit(m: _Model, pts: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, ...]:
    lo, hi = m.box
    h = np.ptp(pts[:, 2])
    extent = 0.5 * np.ptp(pts @ B.T, axis=0)
    if max(extent[:2]) < 1.18 * min(extent[:2]):
        B = np.eye(3)
        extent = 0.5 * np.ptp(pts, axis=0)
    center = contact_band(pts, B)
    axes = B[:2]
    widths = np.array([cross_section(pts, a, center)[0] for a in axes])
    upper = pts[pts[:, 2] > m.low[2] + 0.405 * h]
    narrow = len(upper) > 5 and np.ptp(upper[:, 1]) < 0.58 * np.ptp(pts[:, 1])
    if narrow:
        crown = upper[upper[:, 2] > m.low[2] + 0.55 * h]
        if len(crown) < 4:
            crown = upper
        center = (crown.min(0) + crown.max(0)) * 0.5
        center[2] = m.low[2] + 0.55 * h
        center[1] += 0.005
        widths = np.ptp(crown @ axes.T, axis=0)
    if h < 0.03 and not m.clutter:
        center[2] = m.low[2] + 0.008

    slim = h < 0.028 or (h < 0.045 and bool(m.clutter) and min(widths) < 0.035)
    neck = narrow and h > 0.075 and not m.high_lane
    rim = False
    if slim:
        center[2] = m.low[2] + np.clip(0.33 * h, 0.008, 0.014)
        if widths[0] < 0.5 * widths[1]:
            edge = raised_rim(pts, axes, center, h)
            rim = np.linalg.norm(edge - center) > 0.010
            center = edge
        widths = np.array([cross_section(pts, a, center)[0] for a in axes])
    slope = 0.0
    if slim and not rim and widths[1] > 4 * widths[0] and widths[0] > 0.005:
        along = (pts - center) @ axes[1]
        u = along - along.mean()
        slope = np.clip(
            u @ (pts[:, 2] - pts[:, 2].mean()) / max(u @ u, 1e-8), -0.35, 0.35
        )
        if abs(slope) > 0.055:
            offset = pts[:, 2] - slope * along
            center[2] = max(
                m.low[2] + 0.009, 0.5 * (offset.min() + offset.max()) - 0.003
            )
            widths[0], shift = cross_section(pts, axes[0], center)
            center += shift
        else:
            slope = 0.0
    if slim and not slope and h < 0.017 and min(widths) < 0.035:
        center = 0.5 * (m.low + m.high)
        widths = np.ptp(pts @ axes.T, axis=0)
    thin = slim and min(widths) > 0.031
    upright = h > 2.5 * max(widths) and h > 0.08
    if upright:
        center[2] = m.low[2] + 0.64 * h
    if slope:
        move = -np.sign(slope) * 0.022
        center += axes[1] * move
        center[2] += slope * move
    if neck:
        center[2] = m.low[2] + 0.74 * h
    deep = h > 0.065 and hi[0] - m.high[0] < 0.048
    if deep:
        crown = pts[pts[:, 2] > m.low[2] + 0.58 * h]
        if len(crown) > 3:
            center = 0.5 * (crown.min(0) + crown.max(0))
            center[2] = m.low[2] + 0.73 * h
            axes = np.eye(3)[:2]
            for j, a in enumerate(axes):
                widths[j], shift = cross_section(pts, a, center)
                center += shift
    samples = [
        (y, t, r)
        for y in (-1.0, -0.62, -0.27, 0.05, 0.4, 0.75, 1.1)
        for t in (5, 25, 45, 62)
        for r in (-135, -105, -75, -45, 0, 45, 75, 105, 135)
    ]
    init = np.stack([palmar_grasp_basis(y, t)
                     @ euler_xyz_to_matrix(0., 0., np.deg2rad(r)) @ m.basis
                     for y, t, r in samples])
    choice = np.arange(2)
    if max(widths) > 1.35 * min(widths):
        choice[:] = np.argmin(widths)
    if narrow or (
        h < 0.03
        and not m.clutter
        and widths[0] < widths[1]
        and hi[0] - m.high[0] > 0.045
    ):
        choice[:] = 0
    elif h < 0.05 and max(widths) < 2 * min(widths) and min(widths) < 0.055:
        choice[:] = 1
    if slim:
        choice[:] = 1 if min(widths) > 0.065 else np.argmin(widths)
    if neck:
        choice[:] = 1
    wall_room = min(m.low[1] - lo[1], hi[1] - m.high[1])
    near_wall = wall_room < 0.022
    if near_wall:
        choice[:] = 0
        if thin and max(widths) < 1.2 * min(widths):
            yaw = np.sign(0.5 * (hi[1] + lo[1]) - center[1]) * 0.42
            axes = euler_xyz_to_matrix(0, 0, yaw).T[:2]
            widths[0], shift = cross_section(pts, axes[0], center)
            center += shift
    if (
        not near_wall
        and h < 0.065
        and 0.035 < widths[0] < 0.6 * widths[1]
        and widths[1] < 0.115
    ):
        choice[:] = 1
    if thin and widths[0] > 1.35 * widths[1] and not near_wall:
        planar = pts @ axes.T
        middle = 0.5 * (planar.max(0) + planar.min(0))
        relative = (planar - middle) / np.maximum(0.001, np.ptp(planar, axis=0))
        central = np.maximum(abs(relative[:, 0]) - 0.16, 0)
        missing = [np.min(abs(relative[:, 1] - edge) + central) for edge in (-0.5, 0.5)]
        if max(missing) > 0.23 and min(missing) < 0.06:
            choice[:] = 1
            center[:2] = middle @ axes[:, :2]
            center += np.sign(missing[1] - missing[0]) * 0.006 * axes[1]
            center[2] = m.low[2] + 0.42 * h
    if upright or deep:
        choice[:] = 1
    if m.high_lane and h < 0.05:
        choice[:] = np.argmin(widths)
    taper = False
    broad = False
    if not (slim or narrow or deep or upright or near_wall):
        slope_loss = parallel_sides(pts, axes, center, m.low[2])
        if min(widths) > 0.03 and slope_loss.max() > 0.012:
            choice[:] = np.argmin(slope_loss + 0.04 * widths)
            center[2] = max(m.low[2] + 0.012, center[2] - 0.007)
            for j, a in enumerate(axes):
                widths[j], shift = cross_section(pts, a, center)
                center += shift
            taper = True
        elif max(widths) > 0.100 and min(widths) > 0.065:
            broad = True
            center[2] = m.low[2] + 0.011
            choice[:] = [0, 1]
    if taper and min(extent[:2]) > .030 and h < .055:
        m.shallow = True
    shallow = m.shallow
    if shallow and not (rim or slope):
        center, axis_id, width = _low_pinch(pts, B, center, m.box)
        axes = B[:2]
        choice[:] = axis_id
        widths[axis_id] = width
        slim = True
        thin = width > .031
    if m.thin:
        center[2] = max(center[2], lo[2] + .0105)
    pad_extra_m = max(0., m.pad_m - .008)
    if pad_extra_m:
        center[2] = max(center[2], lo[2] + m.pad_m + .002)
    footprint = np.ptp(pts @ B[:2].T, axis=0)
    wide_open = not shallow and min(footprint) > .060 and min(widths) > .055 and not narrow
    if wide_open:
        choice[:] = np.argmin(widths)
    side_entry = (
        not narrow
        and h > 0.080
        and min(footprint) > 0.082
        and max(footprint) < 1.25 * min(footprint)
        and min(widths) > 0.75 * min(footprint)
    )
    if side_entry:
        axes = B[:2]
        local = pts @ B.T
        center = 0.5 * (local.min(0) + local.max(0))
        center[0] -= 0.22 * np.ptp(local[:, 0])
        center[2] = m.low[2] + 0.50 * h
        center = center @ B
        widths[1], shift = cross_section(pts, axes[1], center)
        center += shift
        choice[:] = 1
        wide_open = True
        broad = False
    m.side_entry = side_entry
    axes_per_pose = 1 if choice[0] == choice[1] else 2
    choice = np.tile(choice[:axes_per_pose], len(init))
    R = np.repeat(init, axes_per_pose, axis=0)
    init = R.copy()
    k = len(R)
    rows = np.arange(k)[:, None]
    axis = axes[choice]
    width = widths[choice]
    q = np.tile(0.27 * m.flex, (k, 1))
    path = m.paths[m.body.fingertip_links[m.opposing]]
    q[:, path] = 0.55 * m.home[m.n :][path] + 0.27 * m.flex[path]
    q = np.clip(q, *m.hl.T)
    rest = q.copy()
    initial = m.hand(q, R)[0][:, m.pads]
    low = initial[:, :, 2].copy()
    low[:, m.opposing] = np.inf
    if not np.isfinite(low).any():
        raise ValueError("no opposing contacts")
    fingers = np.argsort(low, axis=1)[:, :2]
    fingers = np.where(
        np.isfinite(np.take_along_axis(low, fingers, axis=1)), fingers, fingers[:, :1]
    )
    pair = np.column_stack((np.full(k, m.opposing), fingers))
    ids, backs = m.pads[pair], m.backs[pair]
    first = initial[rows, pair]
    sign = np.where(((first[:, 0] - first[:, 1:].mean(1)) * axis).sum(1) > 0, 1.0, -1.0)
    if slim and not near_wall and not shallow:
        sign[choice == 0] = -1
    axis = axis * sign[:, None]
    line = axis[:, None, :] * np.array([1, -1, -1])[None, :, None]
    tangent = np.column_stack([axis[:, 1], -axis[:, 0], np.zeros(k)])
    order = np.where(((first[:, 1] - first[:, 2]) * tangent).sum(1) > 0, 1.0, -1.0)
    spread = (
        order[:, None, None]
        * tangent[:, None]
        * np.array([0.0, 0.0105, -0.0105])[None, :, None]
    )
    spread[fingers[:, 0] == fingers[:, 1]] = 0.0
    if slope:
        spread[:, :, 2] = slope * (spread @ axes[1])
    rod = slim and min(widths) < 0.022
    preload = (
        0.004
        if taper
        else 0.003 if rod else 0.006 if thin else -0.002 if slim else 0.002
    )
    if shallow:
        preload = -.002 if m.thin else .002
    contact_extra_m = min(pad_extra_m, max(0., float(np.median(m.r[m.pads])) - .008))
    shut = center + spread + line * (width * 0.5 - preload + contact_extra_m)[:, None, None]
    room_m = None
    support_band = None
    if shallow and not (rim or slope) and np.all(choice == choice[0]):
        pinch_axis = axes[choice[0]]
        opening_m = _opening_room(pts, center, pinch_axis, width[0])
        if opening_m.sum() > .105 or opening_m.max() > .5 * width[0] + .022:
            side = ((line @ pinch_axis) > 0).astype(int)
            room_m = opening_m[side]
        limits = _pad_envelope(pts, center, pinch_axis)
        if np.min(limits) >= width[0] * .5 + .002 and np.ptp(limits, axis=0).max() < .006:
            local_width = limits.sum(1).mean() - .022
            if local_width < .022 or m.thin:
                col = (sign > 0).astype(int)
                order_id = (order * sign > 0).astype(int)
                support_band = np.column_stack((limits[0, col], limits[1 + order_id, 1 - col],
                                                limits[2 - order_id, 1 - col]))
                depth = np.maximum(.003, support_band - .009 + contact_extra_m)
                shut = center + spread + line * depth[:, :, None]
    m.level_closure = support_band is not None
    unused = np.all(m.labels[None, :, None] != pair[:, None, :], axis=2)
    p = (shut - first).mean(1)
    r = m.r
    proxy = np.where(m.labels < 0, r, np.minimum(r, 0.010))
    mid = 0.5 * ((pts @ B.T).max(0) + (pts @ B.T).min(0))
    top = pts[pts[:, 2] > m.low[2] + 0.36 * h] @ B.T
    if len(top) > 3 and np.ptp(top[:, 1]) < 1.3 * extent[1]:
        mid[:2] = 0.5 * (top.min(0) + top.max(0))[:2]
        extent[:2] = 0.5 * np.ptp(top, axis=0)[:2]
    support = proxy.copy()
    support[m.pads] = .010 if m.thin else .006
    if pad_extra_m:
        support[m.pads] = m.pad_m + .001
    for opening in (False, True):
        if opening:
            closed = q.copy()
            rest = q.copy()
        goals = shut + (
            (0.019 if slim and not thin else 0.027) * line if opening else 0.0
        )
        if opening and shallow and support_band is None:
            extra = .023 if m.thin else .020
            goals = center + spread + line * (width * .5 + extra)[:, None, None]
            goals[:, :, 2] = max(center[2] + (.002 if m.thin else .001), lo[2] + .008)
        if opening and support_band is not None:
            goals = center + spread + line * (support_band + .014)[:, :, None]
            goals[:, :, 2] = max(center[2] + .002, lo[2] + .012)
        if opening and room_m is not None:
            gap_m = room_m - ((goals - center) * line).sum(2)
            goals += np.maximum(0., gap_m)[:, :, None] * line
        if opening and wide_open:
            envelope = pts[pts[:, 2] >= center[2] - 0.015]
            silhouette = (envelope - center) @ axis.T
            room = np.column_stack(
                (silhouette.max(0), -silhouette.min(0), -silhouette.min(0))
            )
            goals = center + spread + (room + 0.019)[:, :, None] * line
        if opening and pad_extra_m and (shallow or wide_open):
            goals += line * pad_extra_m
        for _ in range(16 if opening else 24):
            off, J = m.hand(q, R)
            x = off + p[:, None]
            if not opening:
                J = np.concatenate(
                    [
                        np.broadcast_to(0.1 * np.eye(3), J.shape[:-1] + (3,)),
                        -skew(off),
                        J,
                    ],
                    axis=3,
                )
            dim = J.shape[-1]
            weight = np.repeat([1.6, 1.2, 0.91], 3)
            if shallow:
                weight[2::3] *= 2.3
            elif slim or broad:
                weight[2::3] *= 1.8
            A = [J[rows, ids].reshape(k, -1, dim) * weight[None, :, None]]
            b = [(goals - x[rows, ids]).reshape(k, -1) * weight]
            vec = x[rows, backs] - x[rows, ids]
            direction = 0.005 * line + [0, 0, 0.014]
            scale = 0.35 if opening else 0.68
            A.append(scale * (J[rows, backs] - J[rows, ids]).reshape(k, -1, dim))
            b.append(scale * (direction - vec).reshape(k, -1))
            if not opening:
                wrist = R @ m.wrist
                jw = np.zeros((k, 3, dim))
                jw[:, :, :3] = 0.1 * np.eye(3)
                jw[:, :, 3:6] = -skew(wrist)
                point = p + wrist
                residual = (
                    np.clip(point, lo + [-2.0, 0.09, 0.084], hi - [0.14, 0.09, 0.105])
                    - point
                )
                A.append(jw * (abs(residual) > 0.00001)[:, :, None])
                b.append(residual)

            if opening and shallow:
                halfway, jac = m.hand(.5 * (q + closed), R)
                heights = halfway[rows, ids, 2] + p[:, 2, None]
                lower = lo[2] + (.010 if m.thin else .007)
                target = np.clip(heights, lower, max(lower + .001, center[2] + .0015))
                A.append(1.5 * jac[rows, ids, 2] * (target != heights)[:, :, None])
                b.append(3. * (target - heights))

            def avoid(delta, penetration, factor, A=A, b=b, J=J):
                active = penetration > 0
                count = active.sum(axis=1)
                size = int(count.max())
                if not size:
                    return
                row, col = np.nonzero(active)
                dst = np.arange(len(row)) - (count.cumsum() - count)[row]
                mat = np.zeros((k, size, dim))
                rhs = np.zeros((k, size))
                delta = delta[row, col]
                normal = delta / np.maximum(
                    np.linalg.norm(delta, axis=1, keepdims=True), 1e-6
                )
                mat[row, dst] = (normal[:, None, :] @ J[row, col])[:, 0, :] * factor
                rhs[row, dst] = penetration[row, col] * factor
                A.append(mat)
                b.append(rhs)

            if shallow or pad_extra_m:
                penetration = lo[2] + support - x[:, :, 2]
                avoid(np.broadcast_to([0., 0., 1.], x.shape), penetration, 1.8)
            if slim or broad:
                intercept = x @ B.T - mid
                over = (
                    np.abs(intercept[:, :, :2]) < extent[None, None, :2] + 0.014
                ).all(2)
                desired = np.where(over, m.high[2] + 0.006, lo[2] + 0.005) + proxy
                penetration = (desired - x[:, :, 2]) * unused
                avoid(np.broadcast_to([0.0, 0.0, 1.0], x.shape), penetration, 2.0)
            minimum = lo + [-2.0, 0.004, -.010 + 2. * pad_extra_m]
            maximum = hi - [0.005, 0.004, 0.034]
            dz = np.clip(x, minimum + r[None, :, None], maximum - r[None, :, None]) - x
            avoid(dz, np.linalg.norm(dz, axis=2), 2.0)
            d = x @ B.T - mid
            surface = d - np.clip(d, -extent, extent)
            avoid(
                surface @ B,
                proxy
                + (0.003 if opening else -0.008)
                - np.linalg.norm(surface, axis=2),
                1.15,
            )
            for a, u in m.clutter:
                diff = x - np.clip(x, a, u)
                avoid(diff, proxy + 0.003 - np.linalg.norm(diff, axis=2), 1.2)
            prior = rest - q
            reg = np.full(dim, 0.005)
            if not opening:
                W = init @ R.transpose(0, 2, 1)
                omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
                prior = np.column_stack((np.zeros_like(p), omega, prior))
                reg[:3] = 0.001
                reg[3:6] = 0.017
            A = np.concatenate(A, axis=1)
            b = np.column_stack(b)
            At = A.transpose(0, 2, 1)
            H = At @ A + np.diag(reg**2 + 0.008**2)
            rhs = At @ b[:, :, None] + (prior * reg**2)[:, :, None]
            delta = np.linalg.solve(H, rhs)[:, :, 0]
            dq = delta[:, -q.shape[1] :]
            locked = ((q <= m.hl[:, 0] + 1e-5) & (dq < 0)) | (
                (q >= m.hl[:, 1] - 1e-5) & (dq > 0)
            )
            fixed = np.zeros_like(delta)
            fixed[:, -q.shape[1] :] = locked
            delta = np.linalg.solve(H + np.eye(dim) * fixed[:, None, :], rhs)[
                :, :, 0
            ] * (1 - fixed)
            delta *= np.minimum(
                0.8, 0.24 / np.maximum(1e-7, abs(delta).max(axis=1, keepdims=True))
            )
            if not opening:
                p += 0.1 * delta[:, :3]
                K = skew(0.5 * delta[:, 3:6])
                R = np.linalg.solve(np.eye(3) - K, np.eye(3) + K) @ R
                delta = delta[:, 6:]
            q = np.clip(q + delta, *m.hl.T)
        score = np.linalg.norm(b, axis=1) + 0.0015 * np.linalg.norm(q - rest, axis=1)
        if not opening:
            quality = score
            quality += 3 * np.linalg.norm(x[rows, ids] - goals, axis=(1, 2))
    if slim:
        quality += 2 * np.linalg.norm(x[rows, ids] - goals, axis=(1, 2))
    if taper or broad or wide_open:
        opened_pads = m.hand(q, R)[0][rows, ids] + p[:, None]
        closed_pads = m.hand(closed, R)[0][rows, ids] + p[:, None]
        edge = np.max((pts - center) @ line.reshape(-1, 3).T, axis=0).reshape(k, 3)
        room = ((opened_pads - center) * line).sum(2) - edge
        deficit = np.maximum(0.013 - room, 0.0)
        quality += 6 * deficit.max(1) + 2 * deficit.sum(1)
        quality += 3 * np.maximum(0.0, opened_pads[:, :, 2] - center[2] - 0.006).max(1)
        quality += 4 * np.maximum(0.0, closed_pads[:, :, 2] - center[2] - 0.002).max(1)
    if rim or thin or rod:
        closed_points = m.hand(closed, R)[0][rows, ids]
        open_points = m.hand(q, R)[0][rows, ids]
        travel = ((open_points - closed_points) * line).sum(2)
        quality += 8 * np.maximum(0.010 - travel, 0.0).sum(1)
    if shallow:
        start = m.hand(q, R)[0][rows, ids] + p[:, None]
        finish = m.hand(closed, R)[0][rows, ids] + p[:, None]
        reach = np.sum((start - center) * line, axis=2) - width[:, None] / 2
        quality += 8 * np.maximum(.014 - reach, 0.).sum(1)
        if room_m is not None:
            deficit_m = room_m - .003 - ((start - center) * line).sum(2)
            quality += 24 * np.maximum(deficit_m, 0.).sum(1)
        quality += 7 * np.maximum(finish[:, :, 2] - center[2] - .001, 0.).sum(1)
        quality += 9 * np.maximum(lo[2] + .0055 - finish[:, :, 2], 0.).sum(1)
        middle, end = (m.hand(closed + t * (q - closed), R)[0][rows, ids] + p[:, None]
                       for t in (.55, .25))
        peak = np.maximum(middle[:, :, 2], end[:, :, 2])
        quality += 6 * np.maximum(0., peak - center[2] - .004).sum(1)
        path = np.stack([start, middle, end, finish], axis=1)
        heights = path[:, :, :, 2] - lo[2]
        contact = ((path - center) * line[:, None]).sum(3) <= width[:, None, None] / 2 + .010
        ceiling = max(.012, .65 * h) if m.thin else .65 * h
        quality += 5 * np.maximum(heights - ceiling, 0.).max((1, 2), where=contact, initial=0.)
        quality += 5 * np.maximum((.010 if m.thin else .006) - heights, 0.).max((1, 2))
        rocking = np.ptp(heights, axis=2)
        quality += 4 * np.maximum(0., rocking[:, 1:].max(1) - .003)
        shear = ((start - finish) * tangent[:, None]).sum(2)
        quality += 2 * np.maximum(0., abs(shear).max(1) - .007)
        if support_band is not None:
            distances = ((path - center) * line[:, None]).sum(3) - support_band[:, None]
            quality += 12. * np.maximum(.009 - distances[:, 0], 0.).sum(1)
            quality += 8. * np.maximum(distances[:, -1] + .005, 0.).sum(1)
            quality += 10. * np.ptp(distances[:, 1:3], axis=2).max(1)
            quality += 6. * np.maximum(.009 - heights, 0.).max((1, 2))
    quality += 0.65 * score
    if pad_extra_m:
        reach = np.linalg.norm(first[:, 1:] - first[:, :1], axis=2)
        quality += .12 * np.maximum(reach.mean(1) - width, 0.)
        quality += .10 * np.minimum(abs(closed - q).max(1), 1.5)
        quality += .06 * (np.min(fingers, axis=1) >= 3)
    return p, R, q, closed, quality, center


def _rates(body: EmbodimentPublicSpec) -> np.ndarray:
    limits = {s.name: s.velocity_limit_rad_s for s in body.kinematic_joints}
    caps = [3.14] * body.arm_dof + [5.] * body.hand_dof
    return np.array([min(cap, limits.get(name) or cap)
                     for name, cap in zip(body.joint_names, caps, strict=True)]) / 120.


def _spheres(m: _Model, rows: np.ndarray) -> tuple[np.ndarray, ...]:
    frames = {}
    p, R, pivots, axes = m.arm_fk(rows[:, :m.n], frames)
    hand = m.hand(rows[:, m.n:], R, derivatives=False)[0] + p[:, None]
    groups, radii, _ = m.arm_template
    links = [pts @ frames[link][1].transpose(0, 2, 1) + frames[link][0][:, None]
             for link, pts, _, _ in groups]
    xyz = np.concatenate(links + [hand], axis=1)
    r = radii[:xyz.shape[1]]
    return xyz, r, pivots, axes


def _clearance(m: _Model, rows: np.ndarray) -> np.ndarray:
    xyz, r, _, _ = _spheres(m, rows)
    n = xyz.shape[1] - len(m.r)
    gap = np.full((len(rows), 3), np.inf)
    gap[:, 0] = (xyz[:, n:, 2] - m.r - m.table_m).min(1)
    for i, (a, b) in enumerate(m.panels + m.clutter):
        d = np.maximum(a - xyz, xyz - b)
        dist = np.minimum(d.max(2), 0.) + np.linalg.norm(np.maximum(d, 0.), axis=2) - r
        j = int(i >= len(m.panels))
        gap[:, j] = np.minimum(gap[:, j], dist.min(1))
        if n:
            gap[:, 2] = np.minimum(gap[:, 2], dist[:, :n].min(1))
    return gap


def _sweep(m: _Model, paths: np.ndarray) -> np.ndarray:
    gaps = []
    for i in range(0, len(paths), 4):
        group = paths[i:i + 4]
        arc = np.linspace(group[:, :-1], group[:, 1:], 7, axis=2)
        gap = _clearance(m, arc.reshape(-1, len(m.home)))
        gaps.append(gap.reshape(len(group), -1, 3).min(1))
    return np.vstack(gaps)


def _cost(gaps: np.ndarray) -> np.ndarray:
    return np.maximum(0., np.array([-.004, .001, .001]) - gaps) @ [6., 5., 14.]


def _carry_cost(m: _Model, path: np.ndarray) -> np.ndarray:
    q = path[:, -5:, :m.n]
    arc = np.linspace(q[:, :-1], q[:, 1:], 7, axis=2).reshape(len(q), -1, m.n)
    p, R = m.arm_fk(arc.reshape(-1, m.n))[:2]
    p = p.reshape(len(q), -1, 3)
    R = R.reshape(len(q), -1, 3, 3)
    points = m.points @ m.axes.T
    corners = np.array(list(product(*zip(points.min(0), points.max(0))))) @ m.axes
    local = (corners - p[:, 0, None]) @ R[:, 0]
    swept = local[:, None] @ R.transpose(0, 1, 3, 2) + p[:, :, None]
    low, high = swept.min(2), swept.max(2)
    worst = np.zeros(len(q))
    for a, b in m.panels + m.clutter:
        separation = np.maximum(a - high, low - b).max(2)
        worst = np.maximum(worst, -separation.min(1))
    rear = high[:, -1, 0] - m.box[0][0]
    rise = low[:, -1, 2] - m.low[2]
    return 6 * worst + 12 * np.maximum(0., rear + .033) + 12 * np.maximum(0., .088 - rise)


def _bend(m: _Model, samples: np.ndarray) -> np.ndarray:
    initial = samples[:, :m.n].copy()
    q = samples.copy()
    mask = m.arm_template[2]
    for _ in range(18):
        xyz, r, pivots, axes = _spheres(m, q)
        n = len(r) - len(m.r)
        margin = np.full(len(r), .009)
        margin[n:] = .005
        normals = []
        residuals = []
        boxes = m.panels + m.clutter
        for i in range(len(boxes) + 1):
            if i < len(boxes):
                a, b = boxes[i]
                d = np.maximum(a - xyz, xyz - b)
                dist = np.linalg.norm(np.maximum(d, 0.), axis=2) + np.minimum(d.max(2), 0.)
                normal = xyz - np.clip(xyz, a, b)
                inside = dist <= 0.
                if inside.any():
                    face = d[inside].argmax(1)
                    normal[inside] = np.eye(3)[face] * np.sign(xyz[inside] - (a + b) / 2.)
                normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=2, keepdims=True))
            else:
                normal = np.broadcast_to([0., 0., 1.], xyz.shape)
                dist = xyz[:, :, 2] - m.table_m
                dist[:, :n] = np.inf
            depth = margin + r - dist
            if depth.max() < .0005:
                continue
            rows = np.arange(len(q))
            cols = depth.argmax(1)
            normal = normal[rows, cols]
            gradient = np.cross(axes, xyz[rows, cols, None] - pivots)
            derivative = (gradient * normal[:, None]).sum(2) * mask[cols]
            residual = np.maximum(0., depth[rows, cols])
            normals.append(derivative * (residual > 0.)[:, None])
            residuals.append(residual)
        if not normals:
            break
        jac = np.stack(normals, axis=2)
        err = np.stack(residuals, axis=1)
        delta = np.linalg.solve(jac @ jac.transpose(0, 2, 1) + .0008 * np.eye(m.n),
                                jac @ err[:, :, None])[:, :, 0]
        bend = q[:, :m.n] - initial + np.clip(delta, -.065, .065)
        bend[[0, -1]] = 0.
        for _ in range(2):
            bend[1:-1] = (bend[:-2] + 2 * bend[1:-1] + bend[2:]) / 4
        q[:, :m.n] = np.clip(initial + bend, *m.limits[:m.n].T)
    return q


def _entry(m: _Model, path: np.ndarray) -> np.ndarray:
    approach = path[:-6]
    ticks = np.ceil((abs(np.diff(approach, axis=0)) / m.rate).max(1) / 6).astype(int)
    samples = [np.linspace(a, b, max(3, t), endpoint=False)
               for a, b, t in zip(approach, approach[1:], ticks)]
    return _bend(m, np.vstack([*samples, approach[-1]]))


def _roof_gap(m: _Model, rows: np.ndarray) -> float:
    lagged = rows.copy()
    lagged[:, :m.n] = rows[np.maximum(0, np.arange(len(rows)) - 5), :m.n]
    xyz, radii, _, _ = _spheres(m, lagged)
    a, b = m.panels[-1]
    outside = np.maximum(a - xyz, xyz - b)
    distance = np.linalg.norm(np.maximum(0., outside), axis=2) + np.minimum(0., outside.max(2))
    return float((distance - radii).min())


def _entry_cost(m: _Model, rows: np.ndarray) -> float:
    gaps = _clearance(m, rows)
    margin = np.array([.002, .002, .005])
    fade = np.maximum(1. - np.arange(len(rows)) / 16., 0.)
    deficit = np.maximum(0., margin - gaps)
    deficit = np.maximum(0., deficit - fade[:, None] * deficit[0])
    weights = np.array([14., 13., 19.])
    initial_overlap = np.minimum.accumulate(gaps[:, 0] < 0.)
    reentry = np.where(initial_overlap, 0., np.maximum(0., .002 - gaps[:, 0]))
    roof = 0.
    if m.thin or m.level_closure:
        roof = 65. * max(.009 - _roof_gap(m, rows), 0.)
    return float((deficit.max(0) + 4 * deficit.mean(0)) @ weights + 36 * reentry.max() + roof)


def _travel_cost(m: _Model, paths: np.ndarray) -> np.ndarray:
    speed = m.rate.copy()
    speed[:m.n] = np.minimum(speed[:m.n], 2. / 120.)
    ticks = (np.abs(np.diff(paths, axis=1)) / speed).max(2)
    if m.shallow:
        ticks[:, -6:] = np.maximum(ticks[:, -6:], [14., 18., 16., 23., 23., 16.])
        duration = ticks.sum(1) + 12.
    else:
        duration = ticks.sum(1)
    return .00025 * duration + .005 * np.maximum(0., duration - 315.)


def _plan(m: _Model) -> np.ndarray:
    p, R, opened, closed, quality, c = _fit(m, m.points, m.axes)
    home = m.home[: m.n]
    seeds = [home, 0.5 * (home + m.limits[: m.n].mean(1))]
    if m.n > 1:
        seeds.extend(m.elbow_seeds(home))
    idx = np.tile(np.arange(len(p)), len(seeds))
    local = (R.transpose(0, 2, 1) @ (c - p)[:, :, None])[:, :, 0]
    q = m.solve(
        np.repeat(seeds, len(p), axis=0),
        c,
        R[idx],
        local[idx],
        32,
    )
    a, b = m.arm_fk(q)[:2]
    err = np.linalg.norm(a - p[idx], axis=1) + 0.1 * np.linalg.norm(
        b - R[idx], axis=(1, 2)
    )
    both = np.vstack([np.column_stack((q, h[idx])) for h in (opened, closed)])
    gaps = np.vstack([_clearance(m, batch) for batch in np.array_split(both, max(1, len(both) // 160))])
    cost = _cost(gaps.reshape(2, -1, 3).min(0))
    rate = m.rate[:m.n]
    reach_ticks = np.max(np.abs(q - home) / rate, axis=1)
    rank = quality[idx] + 6 * err + cost + .0002 * reach_ticks + .002 * np.maximum(0., reach_ticks - 105)
    selected = np.argsort(rank)[:72]
    selected = selected[np.isfinite(rank[selected])]
    if not selected.size:
        raise ValueError("no finite pinch candidate")
    idx = idx[selected]
    q = q[selected]
    rank = rank[selected]
    R, local, opened, closed = [v[idx] for v in (R, local, opened, closed)]
    lo, hi = m.box
    pull = max(.14, m.high[0] - lo[0] + .060)
    required_rise, lane = m.exit_lane()
    headroom = max(.008, hi[2] - m.high[2] - .018)
    rise = min(headroom, max(.041, required_rise + .008))
    hover = max(rise, .023 + m.high[2] - c[2])
    if m.side_entry:
        hover = .009
    lift = max(.13, rise)
    ident = np.broadcast_to(np.eye(3), R.shape)
    po, pc = (m.hand(hand, ident)[0] for hand in (opened, closed))

    def move(start, x, y, z, hand, project=False):
        goal = np.broadcast_to(c + [x, y, z], local.shape)
        end = m.solve(start, goal, R, local, 16)
        if project:
            end = m.project(
                end, goal, R, local, hand, hand, iterations=10, headroom=0.009
            )
        long_turn = abs(end - start).max(1) > 1.05
        if long_turn.any():
            near_end = m.solve(start, goal, R, local, 12, weight=.055)
            near_end = np.clip(near_end, start - 1.1, start + 1.1)
            a, b = m.arm_fk(near_end)[:2]
            miss = np.linalg.norm(a + (b @ local[:, :, None])[:, :, 0] - goal, axis=1)
            use = long_turn & (miss < .016)
            end[use] = near_end[use]
        a, b = m.arm_fk(end)[:2]
        delta = np.linalg.norm(a + (b @ local[:, :, None])[:, :, 0] - goal, axis=1)
        return end, delta + 0.015 * np.linalg.norm(b - R, axis=(1, 2))

    low_carry = m.high[2] - m.low[2] < .052
    carry = rise
    if low_carry:
        rise = min(rise, max(.025, required_rise))
        carry = min(headroom, max(rise, .046 if m.shallow else .056))
    up, e1 = move(q, 0, lane, rise, pc, True)
    middle, e2 = move(up, -pull * 0.5, lane, carry, pc, True)
    out, e3 = move(middle, -pull, lane, carry, pc, True)
    lifted, e4 = move(out, -pull, lane, lift, pc)
    pre, e5 = move(q, 0, 0, hover, po, True)
    near, e6 = move(pre, -pull * 0.5, lane, hover, po, True)
    stage, e7 = move(near, -pull, lane, hover, po, True)
    wrist = m.arm_fk(stage)[2][:, -1]
    dz = np.minimum(min(lo[2] + .17, hi[2] - .055) - wrist[:, 2], 0.)
    dx = np.minimum(lo[0] - 0.061 - wrist[:, 0], 0.0)
    a, b = m.arm_fk(stage)[:2]
    stage = np.clip(m.solve(
        stage, a + np.column_stack((dx, 0 * dx, dz)), b, np.zeros_like(a), 16
    ), stage - .45, stage + .45)
    err = np.maximum.reduce([e1, e2, e3, e4, e5, e6, e7])
    risk = m.path_entry_cost([stage, near, pre, q], po)
    rank += 3 * risk + 3 * err + np.maximum(wrist[:, 2] - hi[2] + .05, 0.)
    join = np.column_stack
    path = np.stack(
        [np.tile(m.home, (len(q), 1))]
        + [join((a, opened)) for a in (stage, near, pre, q)]
        + [join((a, closed)) for a in (q, up, middle, out, lifted)],
        axis=1,
    )
    a, b = m.arm_fk(home[None])[:2]
    retreat = m.solve(home[None], a + [-0.12, 0.09, -0.063], b, np.zeros_like(a), 20)[0]
    waypoint = join((np.tile(retreat, (len(q), 1)), 0.6 * opened + 0.4 * m.home[m.n :]))
    entries = [path, np.insert(path, 1, waypoint, axis=1)]
    xyz = _spheres(m, m.home[None])[0]
    fingers = xyz[0, -len(m.r):]
    nose = np.max(fingers[:, 0] + m.r)
    if nose >= lo[0] - .025 and a[0, 2] > hi[2] - .05:
        dx = lo[0] - .033 - nose
        dz = max(.015, hi[2] + .039 - np.min(fingers[:, 2] - m.r))
        withdraw = m.solve(home[None], a + [dx, 0., dz], b, np.zeros_like(a), 30)[0]
        clear = np.r_[withdraw, m.home[m.n:]]
        entries.append(np.insert(path, 1, clear, axis=1))
    shortlist = []
    if low_carry:
        entries.append(np.delete(path, 1, axis=1))
    shared = _sweep(m, path[:, 1:])
    rank += _carry_cost(m, path)
    if low_carry:
        forearm_gap = _sweep(m, path[:, -5:])[:, 2]
        rank += 24. * np.maximum(.005 - forearm_gap, 0.)
    for trials in entries:
        ingress = trials[:, :max(2, trials.shape[1] - path.shape[1] + 2)]
        arc = np.linspace(ingress[:, :-1], ingress[:, 1:], 21, axis=2)
        gaps = np.vstack([_clearance(m, batch.reshape(-1, len(m.home))).reshape(len(batch), -1, 3).min(1)
                          for batch in np.array_split(arc, 12)])
        travel = _travel_cost(m, trials)
        common = rank + _cost(shared) + travel
        if trials.shape[1] < path.shape[1]:
            common += 9. * m.path_entry_cost([trials[:, 0, :m.n], near], po)
        cost = common + _cost(gaps)
        for j in np.argsort(cost)[:5]:
            shortlist.append((common[j] - travel[j], trials[j].copy()))
    best = None
    for score, trial in shortlist:
        refined = np.vstack([_entry(m, trial), trial[-6:]])
        for route in (trial, refined):
            travel = _travel_cost(m, route[None])[0]
            if m.shallow:
                route = _seat(route, m.limits)
            rows, close = _timeline(route, m.rate, seat=m.shallow)
            cost = score + _entry_cost(m, rows[:close]) + travel
            if best is None or cost < best[0]:
                best = float(cost), route
    if best is None or not np.isfinite(best[0]):
        raise ValueError("no finite cabinet trajectory")
    path = best[1]
    if m.shallow:
        path = _level_pinch(m, path)
    return path


def _level_pinch(m: _Model, path: np.ndarray) -> np.ndarray:
    grasp = path[-7:-4]
    p, R = m.arm_fk(grasp[:, :m.n])[:2]
    pads = m.hand(grasp[:, m.n:], R, derivatives=False)[0][:, m.pads] + p[:, None]
    fingers = np.argsort(pads[-1, :, 2])
    fingers = fingers[fingers != m.opposing][:2]
    z = pads[:, np.r_[m.opposing, fingers], 2]
    floor = max(m.box[0][2], m.low[2])
    height = m.high[2] - floor
    desired = floor + np.clip(.38 * height, .0105 if m.thin else .006, .012)
    dz = np.clip(desired - np.median(z, axis=1), -.006, .002)
    dz = np.maximum(dz, np.minimum(0., floor + (.010 if m.thin else .0055) - z.min(1)))
    if m.pad_m > .008:
        dz = np.maximum(dz, np.minimum(0., floor + m.pad_m + .001 - z.min(1)))
    if dz.min() > -.001:
        return path
    goal = p + dz[:, None] * [0., 0., 1.]
    adjusted = m.solve(grasp[:, :m.n], goal, R, np.zeros_like(p), 10)
    actual, rotation = m.arm_fk(adjusted)[:2]
    if (np.linalg.norm(actual - goal, axis=1).max() > .0015
            or np.linalg.norm(rotation - R, axis=(1, 2)).max() > .012
            or abs(adjusted - grasp[:, :m.n]).max() > .07):
        return path
    fitted = path.copy()
    fitted[-7:-4, :m.n] = adjusted
    before = _clearance(m, grasp)
    after = _clearance(m, fitted[-7:-4])
    if np.any(after < np.minimum(before, [-.014, -.005, -.002]) - .001):
        return path
    return fitted


def _seat(path: np.ndarray, limits: np.ndarray) -> np.ndarray:
    stroke = path[-5] - path[-6]
    seated = path.copy()
    seated[-5:] = np.clip(seated[-5:] + .09 * stroke, *limits.T)
    return np.insert(seated, len(path) - 5, path[-5], axis=0)


def _timeline(path: np.ndarray, rate: np.ndarray, *, seat: bool = False) -> tuple[np.ndarray, int]:
    ticks = (np.abs(np.diff(path, axis=0)) / rate).max(1)
    if seat:
        ticks[-7:] = np.maximum(ticks[-7:], [14., 18., 12., 16., 23., 23., 16.])
        reserve = np.r_[10. * ticks[:-7] / max(1., ticks[:-7].sum()), 11., 15., 6., 12., 24., 24., 18.]
    else:
        reserve = np.r_[22. * ticks[:-6] / max(1., ticks[:-6].sum()), 14., 31., 12., 14., 14., 17.]
    available = 326
    ticks = np.maximum(ticks, .1)
    if ticks.sum() < available:
        ticks += (available - ticks.sum()) * reserve / reserve.sum()
    else:
        ticks = np.maximum(ticks, 1.)
        ticks *= min(1., 338 / ticks.sum())
    times = np.r_[0., np.cumsum(ticks)]
    t = np.arange(-6, 481 - 6)
    commands = np.stack([np.interp(t, times, row) for row in path.T], axis=1)
    padded = np.pad(commands, ((6, 6), (0, 0)), mode="edge")
    rows = np.stack([np.convolve(axis, np.ones(13) / 13, "valid") for axis in padded.T], axis=1)
    return rows, int(times[-5] + 6)


def _advance(phase: float, tick: int, close: int, risk: float, carried: bool) -> float:
    speed = float(np.clip((1. - risk) / .32, 0., 1.))
    if carried and phase > close and risk < .75:
        late = max(0., tick - phase - 1.)
        speed += min(.35, late / max(16., 343. - tick)) * np.clip((.75 - risk) / .25, 0., 1.)
    return min(float(tick), phase + speed)


def _exit_extension(m: _Model, q: np.ndarray, final: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    wrist = np.stack([q[:m.n], final[:m.n]])
    p, R = m.arm_fk(wrist)[:2]
    carried = (cloud - p[0]) @ R[0] @ R[1].T + p[1]
    shortfall = np.max(carried[:, 0]) - m.box[0][0] + .035
    dx = np.clip(shortfall, 0., .045)
    if dx < .003:
        return np.zeros(m.n)
    goal = p[1:] - [dx, 0., 0.]
    correction = m.solve(wrist[1:], goal, R[1:], np.zeros((1, 3)), 14)[0]
    peak = abs(correction - wrist[1]).max()
    if peak > .20:
        goal = p[1:] - [dx * .195 / peak, 0., 0.]
        correction = m.solve(wrist[1:], goal, R[1:], np.zeros((1, 3)), 14)[0]
    actual, rotation = m.arm_fk(correction[None])[:2]
    if (np.linalg.norm(actual - goal) > .003 or np.linalg.norm(rotation - R[1:]) > .02
            or abs(correction - wrist[1]).max() > .20):
        return np.zeros(m.n)
    trial = np.linspace(final, np.r_[correction, final[m.n:]], 5)
    gaps = _clearance(m, trial)
    if np.any(gaps[1:] < np.minimum(gaps[0], 0.) - .002):
        return np.zeros(m.n)
    return correction - wrist[1]


def _lateral_band(m: _Model, retry: int = 0) -> tuple[np.ndarray, float]:
    floor = m.box[0][2]
    height = m.high[2] - floor
    span = m.high - m.low
    fraction = .56 if height > 1.75 * max(span[:2]) else .40
    level = floor + max(.015, (fraction + (0., -.09, .12)[retry]) * height)
    ridge = _ridge_pinch(m.points, m.axes, m.box)
    if ridge is not None and abs(m.axes[1, 1]) > .8:
        level = max(level, ridge[0][2])
    band = m.points[abs(m.points[:, 2] - level) < .008]
    if len(band) < 12:
        band = m.points
    depth = min((.010, .016, .006)[retry], (.25, .35, .15)[retry] * span[0])
    x = m.points[:, 0].mean() + depth
    strip = band[abs(band[:, 0] - x) < .007]
    if len(strip) < 8:
        strip = band
    a, b = np.quantile(strip[:, 1], [.01, .99])
    return np.array([x, .5 * (a + b), level]), float(b - a)


def _wrap_fit(m: _Model, center: np.ndarray, width: float, seed: np.ndarray,
              pad_m: float) -> tuple[np.ndarray, ...]:
    lo, hi = m.box
    angles = product((-.65, -.25, .15, .55, .95), (.08, .45, .85), (-.55, .05, .65))
    initial = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]) @ m.basis
    rot = np.stack([euler_xyz_to_matrix(roll, pitch, yaw) @ initial for yaw, pitch, roll in angles])
    count = len(rot)
    hand = np.tile(np.clip(seed, *m.hl.T), (2, count, 1))
    size = hand.shape[-1]
    digits = np.r_[m.opposing, np.delete(np.arange(len(m.pads)), m.opposing)[:2]]
    pair = m.pads[digits]
    sign = np.array([-1., 1., 1.])
    goals = np.tile(center, (2, 3, 1))
    goals[:, 1:, 0] += [-.005, .012]
    goals[0, :, 1] = np.array([m.low[1], m.high[1], m.high[1]]) + sign * (pad_m + .010)
    goals[0, :, 2] += .003
    goals[1, :, 1] += sign * (.5 * width + pad_m - .007)
    for site, direction in zip(goals[1], sign):
        delta = m.points[:, [0, 2]] - site[[0, 2]]
        radius2 = pad_m ** 2 - np.sum(delta ** 2, axis=1)
        near = radius2 > 0.
        if near.any():
            surface = direction * m.points[near, 1] + np.sqrt(radius2[near])
            site[1] = direction * (surface.max() - .007)
    palm = center - m.hand(hand[0], rot)[0][:, pair].mean(1)
    radius = m.r.copy()
    radius[m.pads] = pad_m
    bounds = np.array([m.low[0], m.low[1], m.high[1], m.high[2]])
    normals = np.array([[-1., 0., 0.], [0., -1., 0.], [0., 1., 0.], [0., 0., 1.]])
    limit = bounds * [-1., -1., 1., 1.]
    active = np.isin(m.labels, digits)
    tips = np.isin([item[0] for item in m.spheres], [m.body.fingertip_links[i] for i in digits])
    index = np.arange(count)[:, None]
    dim = 6 + 2 * size
    frames = {}
    p, r = m.arm_fk(m.home[None, :m.n], frames)[:2]
    rigid = [(pts @ frames[link][1][0].T + frames[link][0][0] - p[0]) @ r[0]
             for link, pts, _, mask in m.arm_template[0] if mask[0, -2]]
    mount = np.vstack(rigid) if rigid else np.empty((0, 3))
    radii = np.concatenate([rad for _, _, rad, mask in m.arm_template[0] if mask[0, -2]]) if rigid else np.empty(0)
    for _ in range(40):
        matrices, errors = [], []
        offsets, jac = m.hand(hand.reshape(2 * count, size), np.tile(rot, (2, 1, 1)))
        for side in (0, 1):
            block = slice(side * count, (side + 1) * count)
            off = offsets[block]
            xyz = off + palm[:, None]
            J = np.zeros((*off.shape, dim))
            J[..., :3] = .1 * np.eye(3)
            J[..., 3:6] = -skew(off)
            J[..., 6 + side * size:6 + (side + 1) * size] = jac[block]
            weights = np.array([.65, 2.5, .8] if not side else [2.5, 4., 2.5])
            matrices.append((J[:, pair] * weights[None, None, :, None]).reshape(count, 9, dim))
            errors.append(((goals[side] - xyz[:, pair]) * weights).reshape(count, 9))
            vec = xyz[:, m.backs[digits]] - xyz[:, pair]
            desired = np.array([[-.006, -.008, .010], [-.006, .008, .010], [-.006, .008, .010]])
            matrices.append(.45 * (J[:, m.backs[digits]] - J[:, pair]).reshape(count, 9, dim))
            errors.append(.45 * (desired - vec).reshape(count, 9))
            gap = xyz @ normals.T - limit
            margin = radius + .006
            if side:
                margin = np.where(active, radius - .008, radius + .001)
                gap[:, active, 1:3] += np.array([center[1] - m.low[1], m.high[1] - center[1]]) - .5 * width
                margin[tips] = -.1
            depth = margin - gap.max(2)
            normal = normals[gap.argmax(2)]
            for axis, direction, edge in ((2, 1, lo[2] + .003), (2, -1, hi[2] - .051),
                                          (1, 1, lo[1] + .005), (1, -1, hi[1] - .005)):
                over = radius + direction * (edge - xyz[:, :, axis])
                normal[over > depth] = direction * np.eye(3)[axis]
                depth = np.maximum(depth, over)
            pick = np.argsort(-depth, axis=1)[:, :9]
            violation = np.maximum(0., depth[index, pick])
            grad = (normal[index, pick, :, None] * J[index, pick]).sum(2)
            matrices.append(2.5 * grad * (violation > 0.)[:, :, None])
            errors.append(2.5 * violation)
        arm_offset = mount @ rot.transpose(0, 2, 1)
        pose = palm[:, None] + arm_offset
        front = pose[:, :, 0] - lo[0] + radii + .010
        roof = pose[:, :, 2] - hi[2] + radii + .054
        floor = lo[2] + radii + .008 - pose[:, :, 2]
        depth = np.minimum(front, np.maximum(roof, floor))
        normal = np.where((roof > floor)[..., None], [0., 0., -1.], [0., 0., 1.])
        normal[front <= depth] = [-1., 0., 0.]
        ids = np.argsort(-depth, axis=1)[:, :3]
        normal = normal[index, ids]
        row = np.zeros((count, ids.shape[1], dim))
        row[:, :, :3] = .10 * normal
        row[:, :, 3:6] = np.cross(arm_offset[index, ids], normal)
        matrices.append(1.5 * row * (depth[index, ids] > 0.)[..., None])
        errors.append(1.5 * np.maximum(depth[index, ids], 0.))
        A = np.concatenate(matrices, axis=1)
        b = np.column_stack(errors)
        jt = A.transpose(0, 2, 1)
        rhs = (jt @ b[:, :, None])[:, :, 0]
        rhs[:, 6:] += .000045 * (seed - hand).transpose(1, 0, 2).reshape(count, -1)
        lhs = jt @ A + np.eye(dim) * .00021
        step = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        current = hand.transpose(1, 0, 2).reshape(count, -1)
        trial = current + step[:, 6:]
        hit = (trial < np.tile(m.hl[:, 0], 2)) | (trial > np.tile(m.hl[:, 1], 2))
        if hit.any():
            idx, col = np.nonzero(hit)
            lhs[idx, col + 6, col + 6] += 1.
            step = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        step *= .7 / np.maximum(1., abs(step).max(1, keepdims=True) / .24)
        palm += .10 * step[:, :3]
        turn = skew(.5 * step[:, 3:6])
        rot = np.linalg.solve(np.eye(3) - turn, np.eye(3) + turn) @ rot
        hand = np.clip(hand + step[:, 6:].reshape(count, 2, size).transpose(1, 0, 2), *m.hl.T)
    quality = np.linalg.norm(b, axis=1) + .002 * np.linalg.norm(hand[1] - hand[0], axis=1)
    return palm, rot, hand[0], hand[1], quality, pair, goals


def _wrap_route(m: _Model, center: np.ndarray, width: float, seed: np.ndarray,
                pad_m: float, rise_m: float) -> np.ndarray:
    palm, rotation, opened, closed, quality, pair, sites = _wrap_fit(m, center, width, seed, pad_m)
    home = m.home[:m.n]
    starts = np.vstack((home, m.elbow_seeds(home)))
    ids = np.tile(np.arange(len(palm)), len(starts))
    q = m.solve(np.repeat(starts, len(palm), axis=0), palm[ids], rotation[ids], np.zeros_like(palm[ids]), 38)
    pos, rot = m.arm_fk(q)[:2]
    err = np.linalg.norm(pos - palm[ids], axis=1) + .15 * np.linalg.norm(rot - rotation[ids], axis=(1, 2))
    score = quality[ids] + 12. * err + .002 * abs(q - home).max(1)
    order = np.argsort(score)
    distinct = np.unique(ids[order], return_index=True)[1]
    pick = order[np.sort(distinct)]
    score, q, ids = score[pick], q[pick], ids[pick]
    rot, pos, opened, closed = rot[pick], pos[pick], opened[ids], closed[ids]
    lo = m.box[0]
    pull = m.high[0] - lo[0] + .103
    approach = min(pull, center[0] - lo[0] + .042)
    approach_m = .015 if m.low_entry else .005
    offsets = np.array([[-approach, 0., .020], [-.5 * approach, 0., approach_m],
                        [0., 0., rise_m], [-.5 * pull, 0., rise_m], [-pull, 0., rise_m],
                        [-pull, 0., .119]])
    local = np.einsum("bi,bij->bj", center - pos, rot)
    goals = center + offsets[:, None] + np.zeros_like(pos)
    arm = m.solve(np.tile(q, (len(offsets), 1)), goals.reshape(-1, 3), np.tile(rot, (len(offsets), 1, 1)),
                  np.tile(local, (len(offsets), 1)), 32, weight=.085)
    for j in (4, 5):
        block = slice(j * len(q), (j + 1) * len(q))
        arm[block] = m.solve(arm[block], goals[j], rot, local, 28, weight=.033)
    a, r = m.arm_fk(arm)[:2]
    a += np.einsum("bij,bj->bi", r, np.tile(local, (len(offsets), 1)))
    miss = np.linalg.norm(a.reshape(goals.shape) - goals, axis=2)
    miss += .04 * np.linalg.norm(r.reshape(len(offsets), -1, 3, 3) - rot, axis=(2, 3))
    entry, near, up, middle, out, high = arm.reshape(len(offsets), *q.shape)
    score += 4. * miss.max(0) + 10. * miss[2] + 8. * miss[5]
    paths = np.stack([np.column_stack((arm_pose, fingers)) for arm_pose, fingers in
                      ((entry, opened), (near, opened), (q, opened), (q, closed),
                       (up, closed), (middle, closed), (out, closed), (high, closed))], axis=1)
    sample = np.concatenate((paths, .5 * (paths[:, 1:] + paths[:, :-1])), axis=1)
    gaps = _clearance(m, sample.reshape(-1, len(m.home))).reshape(len(q), -1, 3)
    score += 4. * np.maximum([.001, .004, .006] - gaps.min(1), 0.).sum(1)
    score += 30. * np.maximum(.003 - gaps[:, :4, 2].min(1), 0.)
    score += .015 * abs(np.diff(paths[:, :, :m.n], axis=1)).max((1, 2))
    score += _carry_cost(m, paths)
    mid = .5 * (opened + closed)
    pads = m.hand(np.vstack((opened, mid, closed)), np.tile(rot, (3, 1, 1)))[0][:, pair]
    pads = pads.reshape(3, len(q), 3, 3) + pos[:, None]
    sign = np.array([-1., 1., 1.])
    room = (pads[0, :, :, 1] - sites[0, :, 1]) * sign + .010
    preload = (sites[1, :, 1] - pads[2, :, :, 1]) * sign + .007
    score += 12. * np.maximum(.005 - room, 0.).sum(1)
    score += 14. * np.maximum(.004 - preload, 0.).sum(1)
    score += 16. * np.maximum(lo[2] + pad_m + .001 - pads[..., 2], 0.).max((0, 2))
    score += 4. * np.linalg.norm(pads[2] - sites[1], axis=(1, 2))
    depth = np.minimum(pads[1, :, :, 0], pads[2, :, :, 0]) - m.points[:, 0].mean()
    score += 32. * np.maximum(.003 - depth, 0.).sum(1)
    score += 24. * np.maximum(.001 - gaps.min((1, 2)), 0.)
    ticks = (abs(np.diff(paths, axis=1)) / m.rate).max(2).sum(1)
    ticks += (abs(paths[:, 0] - m.home) / m.rate).max(1)
    score += .0008 * ticks + .012 * np.maximum(ticks - 248., 0.)
    wrist_room = np.minimum(q[:, -2] - m.limits[m.n - 2, 0], m.limits[m.n - 2, 1] - q[:, -2])
    score += .16 * np.maximum(.60 - wrist_room, 0.)
    score += 15. * np.maximum(.004 - room.min(1), 0.)
    score += .65 * abs(pads[1] - .5 * (pads[0] + pads[2])).max((1, 2))
    best = int(np.argmin(score))
    return paths[best]


def _bounded_step(previous: np.ndarray, target: np.ndarray, rate: np.ndarray, limits: np.ndarray) -> np.ndarray:
    lower, upper = limits.T
    goal = np.where(np.isfinite(target), target, previous)
    return np.clip(np.clip(goal, lower + 2e-4, upper - 2e-4), previous - rate, previous + rate)


def _has_wrist_geometry(body: EmbodimentPublicSpec) -> bool:
    links = {link for link, _, _ in body.link_collision_spheres}
    parent = {j.child: j for j in body.kinematic_joints}
    link = body.palm_link
    while link in parent and parent[link].joint_type == "fixed":
        link = parent[link].parent
    return (link != body.palm_link and link in links and link in parent and parent[link].parent in links
            and len(body.fingertip_links) == 5)


def _outside_lip(m: _Model, rows: np.ndarray) -> np.ndarray:
    arm = rows[:, :m.n]
    initial = arm.copy()
    for _ in range(48):
        p, r, pivots, axes = m.arm_fk(arm)
        xyz = m.hand(rows[:, m.n:], r, derivatives=False)[0] + p[:, None]
        front = xyz[:, :, 0] + m.r - m.box[0][0] + .023
        floor = m.table_m + .045 + m.r - xyz[:, :, 2]
        idx = np.arange(len(rows))
        nose, base = front.argmax(1), floor.argmax(1)
        excess = np.maximum(np.column_stack((front[idx, nose], floor[idx, base])), 0.)
        excess[[0, -1]] = 0.
        if excess.max() < .001:
            break
        back = -np.cross(axes, xyz[idx, nose, None] - pivots)[:, :, 0]
        up = np.cross(axes, xyz[idx, base, None] - pivots)[:, :, 2]
        jac = np.stack((back, up), axis=2) * (excess > 0.)[:, None]
        jt = jac.transpose(0, 2, 1)
        change = jac @ np.linalg.solve(jt @ jac + .001 * np.eye(2), excess[:, :, None])
        bend = arm - initial + np.clip(change[:, :, 0], -.085, .085)
        bend[[0, -1]] = 0.
        bend[1:-1] = (bend[:-2] + 6. * bend[1:-1] + bend[2:]) * .125
        arm[:] = np.clip(initial + bend, *m.limits[:m.n].T)
    return rows


def _clear_entry(m: _Model, rows: np.ndarray) -> None:
    if len(rows) < 3:
        return
    gaps = _clearance(m, rows)
    if gaps[:, 0].min() >= -.003:
        return
    blocked = np.flatnonzero(gaps[:, 0] < .004)
    window = slice(max(0, int(blocked[0]) - 24), int(blocked[-1]) + 18)
    trial = rows.copy()
    trial[window] = _outside_lip(m, trial[window])
    delta = _bend(m, trial) - rows
    for _ in range(30):
        delta[1:-1] = .25 * (delta[:-2] + 2. * delta[1:-1] + delta[2:])
    trial = _bend(m, rows + delta)
    for t in range(len(trial) - 2, 0, -1):
        trial[t] = np.clip(trial[t], trial[t + 1] - m.rate, trial[t + 1] + m.rate)
    for t in range(1, len(trial)):
        trial[t] = np.clip(trial[t], trial[t - 1] - m.rate, trial[t - 1] + m.rate)
    if not np.array_equal(trial[-1], rows[-1]):
        return
    after = _clearance(m, trial).min(0)
    if after[0] > .002 and np.all(after[1:] >= np.minimum(gaps[:, 1:].min(0), [.003, .005])):
        rows[:] = trial


def _contact_preload(m: _Model, seat: np.ndarray, closed: np.ndarray,
                     pad_m: float, pressure_rad: float) -> tuple[np.ndarray, np.ndarray]:
    samples = np.linspace(seat[m.n:], closed[m.n:], 25)
    palm, rotation = m.arm_fk(seat[None, :m.n])[:2]
    offsets, jac = m.hand(samples, np.repeat(rotation, len(samples), axis=0))
    fingers = np.delete(np.arange(len(m.pads)), m.opposing)[:2]
    contact = closed.copy()
    preload = np.zeros_like(samples[0])
    for finger in (m.opposing, *fingers):
        pad = m.pads[finger]
        positions = offsets[:, pad] + palm
        near = m.points[np.all((m.points >= positions.min(0) - pad_m)
                               & (m.points <= positions.max(0) + pad_m), axis=1)]
        first = len(samples) - 1
        if len(near):
            gap = np.linalg.norm(positions[:, None] - near, axis=2).min(1)
            first = int(np.flatnonzero(gap <= pad_m).min(initial=first))
        joints = m.paths[m.body.fingertip_links[finger]]
        stroke = samples[-1, joints] - samples[0, joints]
        inward = jac[first, pad, 1, joints] * (1. if finger == m.opposing else -1.)
        direction = stroke / max(.01, abs(stroke).max()) + inward / max(.001, abs(inward).max())
        contact[m.n + np.asarray(joints)] = samples[first, joints]
        preload[joints] = pressure_rad * direction / max(.01, abs(direction).max())
    return contact, preload


def _straighten(m: _Model, knots: np.ndarray, local_m: np.ndarray) -> np.ndarray:
    samples = np.linspace(knots[:-1], knots[1:], 9, axis=1)
    rows = np.vstack((samples[:, :-1].reshape(-1, len(m.home)), knots[-1]))
    pos, rot = m.arm_fk(rows[:, :m.n])[:2]
    centers = pos + rot @ local_m
    goal = np.vstack((np.linspace(centers[:-1:8], centers[8::8], 9, axis=1)[:, :-1].reshape(-1, 3),
                      centers[-1]))
    if np.linalg.norm(centers - goal, axis=1).max() < .003:
        return knots
    trial = rows.copy()
    trial[:, :m.n] = m.solve(rows[:, :m.n], goal, rot, np.broadcast_to(local_m, goal.shape), 10, weight=.065)
    trial[::8] = knots
    gaps = _clearance(m, rows).min(0)
    if np.any(_clearance(m, trial).min(0) < np.minimum(gaps, [.003, .004, .006]) - .001):
        return knots
    extra = (abs(np.diff(trial, axis=0)) / m.rate).max(1).sum()
    extra -= (abs(np.diff(knots, axis=0)) / m.rate).max(1).sum()
    return trial if extra <= 12. else knots


def _wrap_segments(m: _Model, path: np.ndarray, preload: np.ndarray, center: np.ndarray) -> list[np.ndarray]:
    entry, near, seat, closed = path[:4]
    palm, rot = m.arm_fk(m.home[None, :m.n])[:2]
    nose = (m.hand(m.home[None, m.n:], rot)[0][0, :, 0] + m.r).max() + palm[0, 0]
    above_roof = nose > m.box[0][0] and palm[0, 2] > m.box[1][2]
    start = m.home
    if above_roof:
        goal = palm + [m.box[0][0] - nose - .045, 0., .015]
        back = m.solve(m.home[None, :m.n], goal, rot, np.zeros_like(goal), 36)[0]
        start = np.r_[back, m.home[m.n:]]
    samples = _outside_lip(m, np.linspace(start, entry, 36))
    if above_roof:
        samples = np.vstack((np.linspace(m.home, start, 16, endpoint=False), samples))
    approach = _bend(m, samples)
    loaded = path[3:].copy()
    loaded[:, m.n:] = np.clip(closed[m.n:] + preload, *m.hl.T)
    pos, rotation = m.arm_fk(seat[None, :m.n])[:2]
    local = (center - pos[0]) @ rotation[0]
    insert = _straighten(m, np.stack((entry, near, seat)), local)
    withdraw = _straighten(m, loaded[1:4], local)
    return [approach, insert, np.stack((seat, closed)),
            np.stack((closed, loaded[0])), loaded[:2], withdraw, loaded[3:]]


def _wrap_timing(segments: list[np.ndarray], rate: np.ndarray) -> list[np.ndarray]:
    spans = [(abs(np.diff(knots, axis=0)) / rate).max(1) for knots in segments]
    minimum = np.array([max(1, int(np.ceil(d.sum()))) for d in spans])
    spare = max(0, 287 - minimum.sum())
    desired = np.maximum(0, [90, 48, 32, 14, 26, 74, 34] - minimum)
    ticks = minimum + np.floor(spare * desired / max(1, desired.sum())).astype(int)
    result = []
    for knots, d, count in zip(segments, spans, ticks, strict=True):
        times = np.r_[0., np.cumsum(d)]
        ramp = min(.15, max(0., 1. - times[-1] / count))
        t = np.arange(1, count + 1) / count
        edge = np.minimum(t, 1. - t)
        u = np.where(edge < ramp, .5 * edge ** 2 / max(ramp, 1e-9), edge - .5 * ramp) / (1. - ramp)
        u = np.where(t < .5, u, 1. - u)
        result.append(np.column_stack([np.interp(u * times[-1], times, axis) for axis in knots.T]))
    return result


def _finger_reserve(m: _Model) -> np.ndarray:
    span = np.ptp(m.hl, axis=1)
    margin = np.minimum(.115, .18 * span)
    for link in m.body.fingertip_links:
        path = m.paths[link]
        if len(path) >= 2:
            lateral = path[1]
            margin[lateral] = min(.185, .23 * span[lateral])
    return m.hl + np.column_stack((margin, -margin))


class _LateralWrap:
    def __init__(self, body: EmbodimentPublicSpec, frame: CloudFrame, seed: np.ndarray,
                 pad_m: float, retry: int) -> None:
        m = self.model = _Model(body, frame)
        self.command = _bounded_step(m.home, m.home, m.rate, m.limits)
        self.stage = "hold"
        self.index = 0
        self.settle_ticks = 0
        self.last = m.home.copy()
        self.stalled = np.zeros(body.hand_dof, dtype=int)
        self.origin_z_m = float(m.points[:, 2].mean())
        self.center, width = _lateral_band(m, retry)
        rise_m = min(.046, m.box[1][2] - m.high[2] - .018)
        if rise_m < .025:
            return
        span = m.high - m.low
        m.low_entry = pad_m > .010 and span[2] < .05 and span[0] < 1.6 * span[1]
        if pad_m > .010:
            m.hl = _finger_reserve(m)
        else:
            reserve = np.minimum(.065, .16 * np.ptp(m.hl, axis=1))
            m.hl = m.hl + np.column_stack((reserve, -reserve))
        m.r[m.labels >= 0] = np.minimum(m.r[m.labels >= 0], pad_m + .001)
        m.arm_template = m.arm_collision_template()
        path = _wrap_route(m, self.center, width, seed, pad_m, rise_m)
        self.seat = path[2]
        self.closed, preload = _contact_preload(m, self.seat, path[3], pad_m, (.18, .21, .15)[retry])
        path[3] = self.closed
        segments = _wrap_segments(m, path, preload, self.center)
        stages = ("entry", "insert", "close", "squeeze", "lift", "withdraw", "raise")
        self.motion = iter(zip(stages, _wrap_timing(segments, m.rate), strict=True))
        self.stage, self.rows = next(self.motion)

    def _ready(self, frame: CloudFrame) -> bool:
        m = self.model
        if self.stage == "insert" and self.settle_ticks < 9:
            if np.max(abs(self.seat[:m.n] - frame.q_rad[:m.n])) > .018:
                self.settle_ticks += 1
                return False
        if self.stage in ("lift", "withdraw"):
            cloud = frame.targets_m[0]
            low, high = cloud.min(0), cloud.max(0)
            if cloud[:, 2].mean(dtype=float) - self.origin_z_m < .018 or low[2] - m.low[2] < .004:
                return False
            if self.stage == "withdraw" and high[0] >= m.box[0][0] - .080:
                return False
        return True

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if not frame.tick or self.stage == "hold" or frame.tick > 355:
            return self.command.copy()
        m = self.model
        lag = abs(self.command - frame.q_rad)
        motion = abs(frame.q_rad - self.last)
        self.last = frame.q_rad.copy()
        if self.index == len(self.rows):
            if not self._ready(frame):
                return self.command.copy()
            self.stage, self.rows = next(self.motion, ("hold", self.rows))
            self.index = 0
            if self.stage == "hold":
                return self.command.copy()
        blocked = (lag > .09) & (motion < .002)
        inserting = self.stage == "insert" and m.low_entry
        if blocked[:m.n].any() or lag[:m.n].max() > (.125 if inserting else .205):
            return self.command.copy()
        target = self.rows[self.index].copy()
        self.index += 1
        fingers = frame.q_rad[m.n:]
        if self.stage in ("entry", "insert"):
            self.stalled = np.where(blocked[m.n:], self.stalled + 1, 0)
            lead = np.where(self.stalled >= 4, .045, .105)
        else:
            lead = .145 if self.stage == "close" else .235
        target[m.n:] = np.clip(target[m.n:], fingers - lead, fingers + lead)
        self.command = _bounded_step(self.command, target, m.rate, m.limits)
        return self.command.copy()


def _prefer_pinch(points: np.ndarray, pad_m: float) -> bool:
    axes = _basis(points)
    span = np.ptp(points @ axes[:2].T, axis=0)
    return np.ptp(points[:, 1]) - span.min() > 2. * pad_m


def _slip_response(drop_m: float, lag_rad: float, loaded: bool) -> float:
    if not loaded:
        return 0.
    slip = np.clip((drop_m - .0015) / .006, 0., 1.)
    reserve = np.clip((.205 - lag_rad) / .095, 0., 1.)
    return float(slip * reserve)


def _seat_pressure(stroke: np.ndarray, error_rad: np.ndarray, rise_m: float) -> float:
    energy = float(stroke @ stroke)
    if energy < .001 or rise_m > .004:
        return 0.
    resistance = float(stroke @ error_rad) / energy
    return float(np.clip((.17 - resistance) / .12, 0., 1.))


def _opposed_pressure(m: _Model, grasp: np.ndarray) -> np.ndarray:
    if len(m.pads) < 3:
        return np.zeros(len(m.hl))
    p, rot = m.arm_fk(grasp[None, :m.n])[:2]
    centers, jac = m.hand(grasp[None, m.n:], rot)
    pads = centers[0, m.pads] + p[0]
    thumb = m.opposing
    distance = np.linalg.norm(pads[:, None] - m.points, axis=2).min(1)
    distance[thumb] = np.inf
    fingers = np.argsort(distance)[:2]
    ids = np.r_[thumb, fingers]
    axis = pads[fingers].mean(0) - pads[thumb]
    axis[2] = 0.
    if np.linalg.norm(axis) < .012:
        return np.zeros(len(m.hl))
    axis /= np.linalg.norm(axis)
    inward = np.array([1., -1., -1.])[:, None] * axis
    normal = np.einsum("ij,ijk->ik", inward, jac[0, m.pads[ids]])
    travel = np.clip(.004 / ((normal ** 2).sum(1) + .0003), 0., 6.)
    return np.clip(travel @ normal, -.085, .085)


class Candidate:
    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...], *, pad_m: float = .008) -> None:
        self.body, = bodies
        self.pad_m = pad_m
        self.retry = 0
        self.extraction: _LateralWrap | None = None
        self.limits = np.asarray(self.body.joint_limits_rad, dtype=float)
        self.rate = _rates(self.body)
        self.preload = 0.
        self.phase = 0.
        self.stalled = 0
        self.stop: np.ndarray | None = None
        self.anchor_m: np.ndarray | None = None

    def begin_retry(self, index: int) -> None:
        self.retry = min(index, 2)

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0 and self.body.hand_dof == 22:
            points = frame.targets_m[0]
            depth, width, height = np.ptp(points, axis=0)
            low_taper = False
            if depth > 1.6 * width and height < .038:
                axes = _basis(points)
                center = contact_band(points, axes)
                loss = parallel_sides(points, axes[:2], center, points[:, 2].min())
                low_taper = bool(loss.min() > .004)
            retry_wrap = self.retry and not _prefer_pinch(points, .009) and height >= .038
            if retry_wrap or (low_taper and not self.retry):
                seed = np.r_[np.tile([0., .3, .45, .45], 3), .1, 0., .3, .45, .45, .85, .75, 0., .15, .2]
                self.extraction = _LateralWrap(self.body, frame, seed, .009, self.retry)
        if self.extraction is not None:
            return self.extraction(frame)
        if frame.tick == 0:
            self.model = _Model(self.body, frame)
            self.model.pad_m = self.pad_m
            if self.pad_m > .008:
                self.model.hl = _finger_reserve(self.model)
            path = _plan(self.model)
            self.rows, self.close = _timeline(path, self.rate, seat=self.model.shallow)
            if self.pad_m > .008 and self.close > 50:
                _clear_entry(self.model, self.rows[:self.close - 50])
            self.stroke = path[-5] - path[-6]
            if self.model.shallow:
                self.stroke = path[-6] - path[-7]
                self.seating = int(np.flatnonzero(
                    np.max(abs(self.rows[:, :self.model.n] - path[-5, :self.model.n]), axis=1) < .012
                ).min(initial=self.close))
            self.stroke[:self.model.n] = 0.
            self.pressure = _opposed_pressure(self.model, path[-5])
            self.command = _bounded_step(frame.q_rad, self.model.home, self.rate, self.limits)
            self.extension = np.zeros(self.model.n)
            self.checked_exit = False
            self.extension_start = self.close + 25.
            self.reset_center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
            self.seat_ticks = 0
            self.contact = 0.
            self.preload = 0.
            self.anchor_m = None
            self.phase = 0.
            self.stalled = 0
            self.stop = None
            margin = np.minimum(.022, .05 * np.ptp(self.limits, axis=1))
            self.lower = np.minimum(self.model.home, self.limits[:, 0] + margin)
            self.upper = np.maximum(self.model.home, self.limits[:, 1] - margin)
        m = self.model
        tick = frame.tick
        if tick > 355:
            return self.command.copy()
        lag = np.abs(self.command - frame.q_rad)
        arm_lag = float(lag[:m.n].max())
        finger_lag = float(lag[m.n:].max())
        risk = arm_lag / .17
        if self.phase < self.close - 16:
            risk = max(risk, finger_lag / .29)
        if m.shallow and self.seating - 5 <= self.phase < self.seating + 6:
            risk = max(risk, min(.90, arm_lag / .070))
        self.stalled = self.stalled + 1 if risk > .93 else 0
        if self.stop is None and (self.stalled >= 13 or risk > 1.4):
            self.stop = np.clip(frame.q_rad, *self.limits.T)
        if self.stop is not None:
            self.command = _bounded_step(self.command, self.stop, .55 * self.rate, self.limits)
            return self.command.copy()
        loaded = False
        if self.phase >= self.close - 1:
            center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
            loaded = center[2] - self.reset_center[2] > .014
        if self.close <= self.phase < self.close + 1 and self.seat_ticks < 6:
            seating = _seat_pressure(self.stroke[m.n:], self.command[m.n:] - frame.q_rad[m.n:],
                                     float(center[2] - self.reset_center[2]))
            self.contact = min(seating, self.contact + .16)
            self.seat_ticks += 1
            if seating > .1:
                risk = max(risk, 1.)
        if tick:
            self.phase = _advance(self.phase, tick, self.close, risk, loaded)
        index = int(self.phase)
        nominal = self.rows[index] + (self.phase - index) * (self.rows[index + 1] - self.rows[index])
        if self.phase >= self.close:
            pos, rot = m.arm_fk(frame.q_rad[None, :m.n])[:2]
            if loaded and self.phase > self.close + 25 and not self.checked_exit:
                self.extension = _exit_extension(m, frame.q_rad, self.rows[-1], frame.targets_m[0])
                self.checked_exit = True
                self.extension_start = self.phase
            local = (center - pos[0]) @ rot[0]
            if self.anchor_m is None:
                self.anchor_m = local
            slip = np.linalg.norm(self.anchor_m - local)
            drop_m = float(rot[0, 2] @ (self.anchor_m - local))
            response = _slip_response(drop_m, finger_lag, loaded)
            demand = .11 + .14 * np.clip((slip - .003) / .015, 0., 1.) + .10 * response
            if m.shallow:
                demand += .05 * np.clip((slip - .002) / .008, 0., 1.)
            demand *= np.clip((.55 - finger_lag) / .25, 0., 1.)
            if m.shallow:
                squeeze = self.stroke[m.n:]
                lag_along = np.dot(squeeze, self.command[m.n:] - frame.q_rad[m.n:])
                resistance = lag_along / max(.001, squeeze @ squeeze)
                demand *= np.clip((.55 - resistance) / .30, 0., 1.)
            self.preload += float(np.clip(demand - self.preload, -.005, .008 + .016 * response))
        nominal += self.preload * self.stroke
        if self.phase >= self.close:
            fingers = frame.q_rad[m.n:]
            self.contact = max(0., self.contact - .018)
            pressure = self.pressure * max(response, self.contact)
            resistance = (nominal[m.n:] - fingers) * np.sign(pressure)
            nominal[m.n:] += pressure * np.clip((.15 - resistance) / .09, 0., 1.)
        nominal[:m.n] += self.extension * np.clip((self.phase - self.extension_start) / 65., 0., 1.)
        if m.pad_m > .008:
            lead = .235 if self.phase >= self.close else .145
            fingers = frame.q_rad[m.n:]
            nominal[m.n:] = np.clip(nominal[m.n:], fingers - lead, fingers + lead)
        nominal = np.clip(nominal, self.lower, self.upper)
        self.command = _bounded_step(self.command, nominal, self.rate, self.limits)
        return self.command.copy()

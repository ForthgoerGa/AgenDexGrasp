"""Front entry and opposed-pad cabinet extraction for the Shadow hand.

The contact fit and arm projection follow the round 20 cabinet teacher.
The controller builds its scene from an unordered pair of world clouds.
"""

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
    """Find axis-aligned faces spanning both dimensions of a cabinet panel."""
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
    """Cluster occupied cells between the inside faces in horizontal projection."""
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
    """Estimate the inner faces and lip from shared edges of broad panels."""
    xyz = np.asarray(environment_m, dtype=float)
    low, high = target_m.min(0), target_m.max(0)
    horizontal = _planes(xyz, 2)
    # INVARIANT: A single low outlier can lie beneath a supporting plane, but the bulk of the target cannot.
    support_limit = min(low[2] + .008, np.quantile(target_m[:, 2], .15) + .003)
    shelves = [(z, pts) for z, pts in horizontal if z <= support_limit]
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
        # INVARIANT: The front edge of a table can extend far beyond the open shelf.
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
        """Batched palm-relative FK and spatial derivatives of each collision center."""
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
        """Damped least squares with a pivot at the object center."""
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
        """Bias the middle of the kinematic chain down or toward the shelf center."""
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
        """Estimate early target contact on the insertion leg in the horizontal object frame."""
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
        """Cache link ancestry and sphere offsets for repeated IK projections."""
        # INVARIANT: The arm link's velocity is a sum over its ancestors only.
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
        """Reorient around the grasp center to separate arm and hand spheres from the walls."""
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
        """Select a horizontal lane which clears the carried target's observed bounds."""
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
    """Intersect a horizontal contact line with the convex support planes of the observed mesh."""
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
    """Move off the empty center of a concave profile to a raised edge."""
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
    """Measure how far each face slopes inward across a pad's contact band."""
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
    """Prefer a continuous side wall across the thumb and both opposing pads."""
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
            # INVARIANT: Pads must meet a side near their equator before crossing the upper edge.
            loss = abs(edge - .5 * width) + max(.0, .003 - heights.max(), .003 + heights.min())
            worst = max(worst, float(loss))
    return worst


def _low_pinch(points: np.ndarray, axes: np.ndarray, center: np.ndarray,
               shelf: Box) -> tuple[np.ndarray, int, float]:
    """Find parallel edges that leave room to descend beside a shallow part."""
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
    """Offset each local silhouette by a spherical pad at contact or along its vertical descent."""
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
    """Reserve nine millimetres beyond the swept pad on each side of the object."""
    approach_m = _pad_envelope(points, center, axis, descent=True)
    return np.maximum(approach_m.max(0) + .009, .5 * width_m + .020)


def _fit(m: _Model, pts: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fit a pair of opposing contact bands, then open the pads at fixed palm pose."""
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
    shallow = m.shallow
    if shallow and not (rim or slope):
        center, axis_id, width = _low_pinch(pts, B, center, m.box)
        axes = B[:2]
        choice[:] = axis_id
        widths[axis_id] = width
        slim = True
        thin = width > .031
    if m.thin:
        # INVARIANT: A rounded pad cannot descend below its support radius while sliding on a shelf.
        center[2] = max(center[2], lo[2] + .0105)
    footprint = np.ptp(pts @ B[:2].T, axis=0)
    # INVARIANT: A broad upper profile must pass between the open pads before they descend to the pinch.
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
    shut = center + spread + line * (width * 0.5 - preload)[:, None, None]
    room_m = None
    support_band = None
    if shallow and not (rim or slope) and np.all(choice == choice[0]):
        pinch_axis = axes[choice[0]]
        opening_m = _opening_room(pts, center, pinch_axis, width[0])
        if opening_m.sum() > .105 or opening_m.max() > .5 * width[0] + .022:
            side = ((line @ pinch_axis) > 0).astype(int)
            room_m = opening_m[side]
        limits = _pad_envelope(pts, center, pinch_axis)
        # INVARIANT: All three pads must reach a continuous side before a level pinch can carry the load.
        if np.min(limits) >= width[0] * .5 + .002 and np.ptp(limits, axis=0).max() < .006:
            local_width = limits.sum(1).mean() - .022
            if local_width < .022 or m.thin:
                col = (sign > 0).astype(int)
                order_id = (order * sign > 0).astype(int)
                support_band = np.column_stack((limits[0, col], limits[1 + order_id, 1 - col],
                                                limits[2 - order_id, 1 - col]))
                # INVARIANT: Opposite sides can present different widths at each finger's tangent offset.
                depth = np.maximum(.003, support_band - .009)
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
                # INVARIANT: The lowest point on the closing arc can lie between the two fitted poses.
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

            if shallow:
                # INVARIANT: The middle phalanges must clear the support for both pad edges to engage.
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
            minimum = lo + [-2.0, 0.004, -0.010]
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
            # INVARIANT: Joint limits can prevent a fitted open pad from reaching the free side of a lip.
            deficit_m = room_m - .003 - ((start - center) * line).sum(2)
            quality += 24 * np.maximum(deficit_m, 0.).sum(1)
        quality += 7 * np.maximum(finish[:, :, 2] - center[2] - .001, 0.).sum(1)
        quality += 9 * np.maximum(lo[2] + .0055 - finish[:, :, 2], 0.).sum(1)
        middle, end = (m.hand(closed + t * (q - closed), R)[0][rows, ids] + p[:, None]
                       for t in (.55, .25))
        # INVARIANT: A rising pad crosses a shallow object's top edge before opposing its side.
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
            # INVARIANT: One pad arriving early can roll the target out before the opposite side arrives.
            quality += 12. * np.maximum(.009 - distances[:, 0], 0.).sum(1)
            quality += 8. * np.maximum(distances[:, -1] + .005, 0.).sum(1)
            quality += 10. * np.ptp(distances[:, 1:3], axis=2).max(1)
            quality += 6. * np.maximum(.009 - heights, 0.).max((1, 2))
    quality += 0.65 * score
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
    """Measure signed panel, clutter and forearm clearances for a batch of poses."""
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
    """Penalize transport through a panel or neighbor and partial extraction of the rear corner."""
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
    """Bend the entry arc away from the roof lip, table, panels and loose objects."""
    initial = samples[:, :m.n].copy()
    q = samples.copy()
    mask = m.arm_template[2]
    # INVARIANT: A sphere moves only at the joints between its link and the arm base.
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
    """Refine the home and insertion arcs while keeping the final descent and pinch fixed."""
    approach = path[:-6]
    ticks = np.ceil((abs(np.diff(approach, axis=0)) / m.rate).max(1) / 6).astype(int)
    samples = [np.linspace(a, b, max(3, t), endpoint=False)
               for a, b, t in zip(approach, approach[1:], ticks)]
    return _bend(m, np.vstack([*samples, approach[-1]]))


def _roof_gap(m: _Model, rows: np.ndarray) -> float:
    """Check the edge of the roof with the fingers leading the arm during entry."""
    lagged = rows.copy()
    lagged[:, :m.n] = rows[np.maximum(0, np.arange(len(rows)) - 5), :m.n]
    xyz, radii, _, _ = _spheres(m, lagged)
    a, b = m.panels[-1]
    outside = np.maximum(a - xyz, xyz - b)
    distance = np.linalg.norm(np.maximum(0., outside), axis=2) + np.minimum(0., outside.max(2))
    return float((distance - radii).min())


def _entry_cost(m: _Model, rows: np.ndarray) -> float:
    gaps = _clearance(m, rows)
    # INVARIANT: A home overlap is unavoidable at the first tick but must diminish on retreat.
    margin = np.array([.002, .002, .005])
    fade = np.maximum(1. - np.arange(len(rows)) / 16., 0.)
    deficit = np.maximum(0., margin - gaps)
    deficit = np.maximum(0., deficit - fade[:, None] * deficit[0])
    weights = np.array([14., 13., 19.])
    initial_overlap = np.minimum.accumulate(gaps[:, 0] < 0.)
    reentry = np.where(initial_overlap, 0., np.maximum(0., .002 - gaps[:, 0]))
    roof = 0.
    if m.thin or m.level_closure:
        # INVARIANT: Low pad clearance cannot mask an earlier collision with the upper lip.
        roof = 65. * max(.009 - _roof_gap(m, rows), 0.)
    return float((deficit.max(0) + 4 * deficit.mean(0)) @ weights + 36 * reentry.max() + roof)


def _travel_cost(m: _Model, paths: np.ndarray) -> np.ndarray:
    """Reserve time for a loaded retreat at the measured arm tracking speed."""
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
    """Compare elbow branches and direct or retracted entry for each contact fit."""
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
        # INVARIANT: A short vertical probe preserves roof clearance until the forearm passes the lip.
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
        # INVARIANT: Lowering the wrist before the last fingertip passes the lip crosses the roof.
        dx = lo[0] - .033 - nose
        dz = max(.015, hi[2] + .039 - np.min(fingers[:, 2] - m.r))
        withdraw = m.solve(home[None], a + [dx, 0., dz], b, np.zeros_like(a), 30)[0]
        clear = np.r_[withdraw, m.home[m.n:]]
        entries.append(np.insert(path, 1, clear, axis=1))
    shortlist = []
    if low_carry:
        # INVARIANT: A direct approach can omit the exterior waypoint if the entire arc clears the roof.
        entries.append(np.delete(path, 1, axis=1))
    shared = _sweep(m, path[:, 1:])
    rank += _carry_cost(m, path)
    if low_carry:
        # INVARIANT: Contact clearance at the finger pads cannot bound the forearm gap during transport.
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
    """Bring the pads to the side band before closing and keep them there through preload."""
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
    """Keep the wrist stationary while the fingers take up the last part of the pinch."""
    stroke = path[-5] - path[-6]
    seated = path.copy()
    seated[-5:] = np.clip(seated[-5:] + .09 * stroke, *limits.T)
    return np.insert(seated, len(path) - 5, path[-5], axis=0)


def _timeline(path: np.ndarray, rate: np.ndarray, *, seat: bool = False) -> tuple[np.ndarray, int]:
    """Spend spare time on the final descent, closure and lift. Round off joint velocity changes."""
    # INVARIANT: A box filter of bounded joint increments preserves their upper bound.
    ticks = (np.abs(np.diff(path, axis=0)) / rate).max(1)
    if seat:
        # INVARIANT: Smoothing over 13 ticks can mix closing and lift unless the wrist rests first.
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
    """Spend recovered tracking margin on finishing withdrawal ahead of the hold."""
    speed = float(np.clip((1. - risk) / .32, 0., 1.))
    if carried and phase > close and risk < .75:
        late = max(0., tick - phase - 1.)
        speed += min(.35, late / max(16., 343. - tick)) * np.clip((.75 - risk) / .25, 0., 1.)
    return min(float(tick), phase + speed)


def _exit_extension(m: _Model, q: np.ndarray, final: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Bound the extra withdrawal needed to bring a rotating payload beyond the shelf."""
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


class Candidate:
    """Use measured arm lag and target slip along the fitted opposition stroke."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        self.body, = bodies
        self.limits = np.asarray(self.body.joint_limits_rad, dtype=float)
        self.rate = _rates(self.body)
        self.preload = 0.
        self.phase = 0.
        self.stalled = 0
        self.stop: np.ndarray | None = None
        self.anchor_m: np.ndarray | None = None

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if frame.tick == 0:
            self.model = _Model(self.body, frame)
            path = _plan(self.model)
            self.rows, self.close = _timeline(path, self.rate, seat=self.model.shallow)
            self.stroke = path[-5] - path[-6]
            if self.model.shallow:
                self.stroke = path[-6] - path[-7]
                self.seating = int(np.flatnonzero(
                    np.max(abs(self.rows[:, :self.model.n] - path[-5, :self.model.n]), axis=1) < .012
                ).min(initial=self.close))
            self.stroke[:self.model.n] = 0.
            self.command = self.model.home.copy()
            self.extension = np.zeros(self.model.n)
            self.checked_exit = False
            self.extension_start = self.close + 25.
            self.reset_center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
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
        if tick >= 360:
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
            self.command += np.clip(self.stop - self.command, -.55 * self.rate, .55 * self.rate)
            return self.command.copy()
        loaded = False
        if self.phase >= self.close - 1:
            center = np.sort(frame.targets_m[0], axis=0).mean(0, dtype=float)
            loaded = center[2] - self.reset_center[2] > .014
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
            demand = (.11 + .14 * np.clip((slip - .003) / .015, 0., 1.))
            if m.shallow:
                demand += .05 * np.clip((slip - .002) / .008, 0., 1.)
            demand *= np.clip((.55 - finger_lag) / .25, 0., 1.)
            if m.shallow:
                # INVARIANT: Additional closure is unnecessary when opposing fingers are already blocked.
                squeeze = self.stroke[m.n:]
                lag_along = np.dot(squeeze, self.command[m.n:] - frame.q_rad[m.n:])
                resistance = lag_along / max(.001, squeeze @ squeeze)
                demand *= np.clip((.55 - resistance) / .30, 0., 1.)
            self.preload += float(np.clip(demand - self.preload, -.005, .008))
        nominal += self.preload * self.stroke
        nominal[:m.n] += self.extension * np.clip((self.phase - self.extension_start) / 65., 0., 1.)
        nominal = np.clip(nominal, self.lower, self.upper)
        self.command = np.clip(self.command + np.clip(nominal - self.command, -self.rate, self.rate),
                               *self.limits.T)
        return self.command.copy()

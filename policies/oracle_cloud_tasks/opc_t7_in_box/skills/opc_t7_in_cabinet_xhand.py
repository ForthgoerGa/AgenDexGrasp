"""Opposed-pad XHand extraction from an unlabelled cabinet surface cloud."""

from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec
from dg_primitives import (
    euler_xyz_to_matrix, hand_kinematic_frame, kinematic_tree_from_embodiment, pose7d_to_matrix,
)

from ._motion import palmar_grasp_basis
from .cloud_policy import CloudFrame


def _limits(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.quantile(points, [.002, .998], axis=0)
    return lo, hi


@dataclass
class _Shelf:
    lo: np.ndarray
    hi: np.ndarray
    obstacles: list[tuple[np.ndarray, np.ndarray]]

    def penetration(self, x: np.ndarray, radii: np.ndarray, headroom_m: float = 0.) -> tuple[np.ndarray, np.ndarray]:
        """Signed depth and escape direction for each collision sphere."""
        X, Y, Z = np.moveaxis(x, -1, 0)
        excess = np.stack((self.lo[2] - Z, Z - self.hi[2] + headroom_m,
                           self.lo[1] - Y, Y - self.hi[1], X - self.hi[0]), axis=-1)
        face = excess.argmax(-1)
        direction = np.array([[0., 0., 1.], [0., 0., -1.], [0., 1., 0.],
                              [0., -1., 0.], [-1., 0., 0.]])[face]
        depth = excess.max(-1)
        # INVARIANT: Outside the opening a sphere can escape either forward or into the free corridor.
        front = X - self.lo[0]
        # INVARIANT: Links outside the cabinet can pass over the roof or around the sides before insertion.
        if not headroom_m:
            exterior = np.where(face == 0, np.inf, .028 - depth)
            direction[exterior < depth] *= -1.
            depth = np.minimum(depth, exterior)
        direction[front < depth] = [-1., 0., 0.]
        depth = np.minimum(depth, front) + radii
        for a, b in self.obstacles:
            delta = x - np.clip(x, a, b)
            distance = np.linalg.norm(delta, axis=-1)
            use = radii - distance > depth
            direction[use] = delta[use] / np.maximum(distance[use, None], 1e-8)
            depth = np.maximum(depth, radii - distance)
        return depth, direction

    def lane(self, low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
        """Trade lateral travel against vertical clearance for the entire carried footprint."""
        best = (np.inf, .025, 0.)
        for dy in np.arange(-.11, .111, .01):
            left, right = low[1] + dy, high[1] + dy
            if left < self.lo[1] + .013 or right > self.hi[1] - .013:
                continue
            dz = .025
            for a, b in self.obstacles:
                if a[0] < high[0] and b[1] > left - .008 and a[1] < right + .008:
                    dz = max(dz, b[2] - low[2] + .015)
            if high[2] + dz < self.hi[2] - .012:
                best = min(best, (dz + .72 * abs(dy), dz, dy))
        return min(best[1], max(.006, self.hi[2] - high[2] - .012)), best[2]


class _NoRoute(ValueError):
    """Insufficient observable geometry or no feasible arm path."""


def _faces(cloud: np.ndarray, axis: int) -> list[tuple[float, np.ndarray]]:
    """Measure local density peaks and require samples throughout each proposed face."""
    if not len(cloud):
        return []
    bins, counts = np.unique(np.rint(cloud[:, axis] / .002).astype(int), return_counts=True)
    histogram = np.zeros(bins[-1] - bins[0] + 9)
    histogram[bins - bins[0] + 4] = counts
    window = np.convolve(histogram, [1., 2., 1.], mode="same")
    offset = bins - bins[0] + 4
    background = np.median(histogram[offset[:, None] + [-4, -3, -2, 2, 3, 4]], axis=1)
    score = window[offset] - 4. * background
    peaks = (window[offset] >= window[offset - 1]) & (window[offset] >= window[offset + 1])
    peaks &= score > np.maximum(22., 6. * np.sqrt(background))
    faces = []
    for i in np.argsort(-score * peaks)[:32]:
        if not peaks[i]:
            break
        points = cloud[np.abs(cloud[:, axis] - bins[i] * .002) <= .0026]
        uv = np.delete(points, axis, axis=1)
        a, b = np.quantile(uv, [.09, .91], axis=0)
        spans = b - a
        if min(spans) < .080 or max(spans) < .12:
            continue
        grid = np.clip(((uv - a) * 5. / spans).astype(int), 0, 4)
        bins_uv = np.bincount(grid[:, 0] * 5 + grid[:, 1], minlength=25)
        dense = bins_uv >= max(1., .007 * len(points))
        if dense.sum() >= 16 and dense.reshape(5, 5)[1:4, 1:4].sum() >= 6:
            faces.append((float(np.median(points[:, axis])), points))
    return faces


def _shelf(env: np.ndarray, low: np.ndarray, high: np.ndarray) -> _Shelf:
    """Fit axial cabinet planes and estimate the mouth from the wall spans."""
    center = (low + high) / 2
    cloud = env[(np.abs(env - center) < [.65, .65, .55]).all(1)]
    horizontal = _faces(cloud, 2)
    floors = [level for level, _ in horizontal if level <= low[2] + .006]
    roofs = [p for p in horizontal if p[0] >= max(low[2] + .10, high[2] - .005)]
    if not floors or not roofs:
        raise _NoRoute("missing support or ceiling")
    floor = max(floors)
    roof, top = min(roofs, key=lambda p: p[0])
    walls = cloud[(cloud[:, 2] > floor + .006) & (cloud[:, 2] < roof - .006)]
    sides = _faces(walls, 1)
    # INVARIANT: A vertical cabinet panel spans the opening height even when a flat obstacle is closer.
    tall = [face for face in sides if np.ptp(np.quantile(face[1][:, 2], [.1, .9])) > .58 * (roof - floor)]
    if tall:
        sides = tall
    left_faces = [p for p in sides if p[0] < low[1] + .003]
    right_faces = [p for p in sides if p[0] > high[1] - .003]
    if not left_faces or not right_faces:
        raise _NoRoute("missing vertical sides")
    left, side_a = max(left_faces, key=lambda p: p[0])
    right, side_b = min(right_faces, key=lambda p: p[0])
    backs = [level for level, _ in _faces(walls, 0) if level > high[0] - .003]
    front = np.median([np.quantile(p[:, 0], .005) for p in (side_a, side_b, top)])
    back = min(backs) if backs else np.median([np.quantile(p[:, 0], .985) for p in (side_a, side_b, top)])
    lo, hi = np.array([front, left, floor]), np.array([back, right, roof])
    if np.any(hi <= lo) or front > center[0] or back < center[0]:
        raise _NoRoute("inconsistent cabinet faces")
    interior = cloud[((cloud > lo + .005) & (cloud < hi - .005)).all(1)]
    obstacles = []
    if len(interior):
        cells, labels = np.unique(np.floor((interior[:, :2] - lo[:2]) / .025), axis=0, return_inverse=True)
        labels = labels.reshape(-1)
        counts = np.bincount(labels)
        remaining = set(np.flatnonzero(counts >= 3))
        while remaining:
            component = set()
            fringe = {min(remaining)}
            while fringe:
                i = fringe.pop()
                component.add(i)
                remaining.remove(i)
                near = np.max(np.abs(cells - cells[i]), axis=1) <= 1
                fringe.update(remaining.intersection(np.flatnonzero(near)))
            points = interior[np.isin(labels, list(component))]
            if len(points) >= 10:
                obstacles.append((points.min(0), points.max(0)))
    return _Shelf(lo, hi, obstacles)


def _section(points: np.ndarray, shelf: _Shelf) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit the opposing support lines in the contact band above the shelf."""
    low, high = _limits(points)
    h = high[2] - low[2]
    angles = np.linspace(-np.pi / 2, np.pi / 2, 91)
    axes = np.column_stack((np.sin(angles), np.cos(angles), np.zeros_like(angles)))
    widths = np.diff(np.quantile(points @ axes.T, [.002, .998], axis=0), axis=0)[0]
    choice = np.argmin(widths + .013 * abs(axes[:, 0]))
    axis = axes[choice]
    forward = np.array([axis[1], -axis[0], 0.])
    slender = h > .070 and h > 1.7 * min((high - low)[:2])
    fraction = .38 if slender else .61 if shelf.obstacles and h > .07 else .46
    z = low[2] + np.clip(h * fraction, .007, .078)
    band = points[np.abs(points[:, 2] - z) <= max(.007, .15 * h)]
    if len(band) < 20:
        band = points
    near, far = np.quantile(band @ forward, [.008, .992])
    depth = (near + far) / 2 - min(.012, max(0., far - near - .08) * .25)
    at_depth = band[np.abs(band @ forward - depth) < max(.010, .19 * (far - near))]
    sites = at_depth if len(at_depth) >= 20 else band
    a, b = np.quantile(sites @ axis, [.008, .992])
    return depth * forward + .5 * (a + b) * axis + [0., 0., z], axis, float(max(.009, b - a))


def _side_sites(points: np.ndarray, midpoint: np.ndarray, axis: np.ndarray,
                height_m: float) -> np.ndarray:
    """Estimate opposite sides within a pad-width strip, excluding the roof of the target."""
    tangent = np.array([axis[1], -axis[0], 0.])
    center = np.array([midpoint[0], midpoint[1], height_m])
    relative = points - center
    lateral = abs(relative @ tangent)
    vertical = abs(relative[:, 2])
    strip = (lateral < .013) & (vertical < .0055)
    if strip.sum() < 12:
        strip = (lateral < .018) & (vertical < .009)
    if strip.sum() < 8:
        strip = lateral <= np.quantile(lateral, .25)
    offsets = relative[strip] @ axis
    penalty = np.maximum(0., lateral[strip] - .006) + np.maximum(0., vertical[strip] - .002)
    edges = [np.quantile(offsets - penalty, .985), np.quantile(offsets + penalty, .015)]
    if edges[0] - edges[1] < .007:
        edges = np.quantile(offsets, [.985, .015])
    return center + np.asarray(edges)[:, None] * axis


def _pad_gap(points: np.ndarray, pads: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Signed travel to the cloud along each outward normal for an 8 mm spherical pad."""
    gaps = np.empty(pads.shape[:-1])
    for i in range(0, len(pads), 16):
        delta = points - pads[i:i + 16, ..., None, :]
        along = np.einsum("...ij,...j->...i", delta, axes[i:i + 16])
        radial_sq = np.maximum(0., np.einsum("...ij,...ij->...i", delta, delta) - along**2)
        # INVARIANT: The outermost intersection of a horizontal ray with expanded samples limits closure.
        radius_sq = .008**2 - radial_sq
        support = np.where(radius_sq >= 0., along + np.sqrt(np.maximum(0., radius_sq)), -np.inf)
        gaps[i:i + 16] = np.minimum(.030, -support.max(axis=-1))
    return gaps


def _opponents(points: np.ndarray, opened: np.ndarray, closed: np.ndarray,
               thumb: int) -> tuple[np.ndarray, np.ndarray]:
    """Identify the opposing moving pad at the same height as the thumb."""
    low, high = _limits(points)
    center = .5 * (low + high)
    offsets = closed - center
    same_side = (offsets[..., :2] * offsets[:, thumb:thumb + 1, :2]).sum(2) >= 0.
    distance = np.empty(closed.shape[:2])
    for i in range(0, len(closed), 16):
        delta = closed[i:i + 16, :, None] - points
        distance[i:i + 16] = np.sqrt(np.einsum("...i,...i->...", delta, delta).min(2))
    stroke = np.linalg.norm(opened - closed, axis=-1)
    merit = distance + .012 * same_side + abs(closed[:, :, 2] - closed[:, thumb:thumb + 1, 2])
    merit -= .35 * np.minimum(stroke, .030)
    merit[:, thumb] = np.inf
    pair = np.column_stack((np.full(len(closed), thumb), merit.argmin(1)))
    axis = closed[:, thumb] - closed[np.arange(len(closed)), pair[:, 1]]
    axis[:, 2] = 0.
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    return pair, np.stack((axis, -axis), axis=1)


def _closure_cost(robot: "_Robot", points: np.ndarray, palm: np.ndarray, rotation: np.ndarray,
                  opened: np.ndarray, grip: np.ndarray, pair: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Estimate where and how the two pad spheres first intercept the object."""
    low, high = _limits(points)
    steps = 9
    fingers = np.linspace(opened, grip, steps, axis=1)
    hand = robot.hand.frames(fingers.reshape(-1, opened.shape[1]), np.repeat(rotation, steps, axis=0),
                             np.repeat(palm, steps, axis=0))
    centers = robot.hand.centers(hand)[0]
    pads = centers[np.arange(len(centers))[:, None], robot.pads[np.repeat(pair, steps, axis=0)]]
    pads = pads.reshape(len(pair), steps, 2, 3)
    distance = np.empty(pads.shape[:-1])
    for i in range(0, len(pair), 4):
        relative = pads[i:i + 4, :, :, None] - points
        distance[i:i + 4] = np.sqrt(np.einsum("...i,...i->...", relative, relative).min(-1))
    hit = distance <= .008
    index = np.where(hit.any(1), hit.argmax(1), steps - 1)
    rows, cols = np.arange(len(pair))[:, None], np.arange(2)
    previous = np.maximum(0, index - 1)
    end = pads[rows, index, cols]
    start = pads[rows, previous, cols]
    distance_before = distance[rows, previous, cols]
    distance_after = distance[rows, index, cols]
    fraction = np.clip((distance_before - .008) / np.maximum(distance_before - distance_after, 1e-6), 0., 1.)
    arrival = previous + fraction
    surface = start + fraction[:, :, None] * (end - start)
    speed = start - end
    approach = (speed * axes).sum(2) / np.maximum(np.linalg.norm(speed, axis=2), 1e-6)
    # INVARIANT: A downward approach to a shallow shoulder loads the shelf before generating a side pinch.
    margin = min(.005, .22 * (high[2] - low[2]))
    cost = .08 * np.maximum(.85 - approach, 0.).sum(1)
    cost += 10. * np.maximum(surface[:, :, 2] - high[2] + margin, 0.).sum(1)
    cost += 3. * np.ptp(surface[:, :, 2], axis=1)
    cost += .035 * np.ptp(arrival, axis=1) + .15 * (~hit.any(1)).sum(1)
    return cost


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.moveaxis(v, -1, 0)
    zero = x * 0
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(v.shape + (3,))


def _error(goal: np.ndarray, actual: np.ndarray) -> np.ndarray:
    product = goal @ actual.transpose(0, 2, 1)
    return .5 * (product - product.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]


class _Chain:
    """Batched calibrated revolute FK and spatial Jacobians in actuator order."""

    def __init__(self, root: str, edges: list[KinematicJointSpec], names: tuple[str, ...],
                 spheres: list[tuple[str, tuple[float, ...], float]]) -> None:
        self.root = root
        self.edges = []
        for joint in edges:
            axis = np.asarray(joint.axis, dtype=float)
            skew = _skew(axis)
            origin = np.array(joint.origin_xyz_m)
            basis = euler_xyz_to_matrix(*joint.origin_rpy_rad)
            index = None if joint.joint_type == "fixed" else names.index(joint.mimic_joint or joint.name)
            self.edges.append((joint, index, origin, basis, axis, skew, skew @ skew))
        self.radii = np.array([s[2] for s in spheres])
        self.local = np.array([s[1] for s in spheres])
        self.groups: dict[str, list[int]] = {}
        for i, (link, _, _) in enumerate(spheres):
            self.groups.setdefault(link, []).append(i)

    def frames(self, q: np.ndarray, rotation: np.ndarray, pos: np.ndarray) -> dict:
        k, n = q.shape
        frames = {self.root: (np.broadcast_to(pos, (k, 3)), np.broadcast_to(rotation, (k, 3, 3)),
                              np.zeros((k, 6, n)))}
        for edge, index, origin, basis, axis, skew, square in self.edges:
            p, r, jac = frames[edge.parent]
            p = p + r @ origin
            r = r @ basis
            if index is not None:
                multiplier = edge.mimic_multiplier if edge.mimic_joint else 1.
                angle = (multiplier * q[:, index] + edge.mimic_offset_rad)[:, None, None]
                direction = r @ axis
                jac = jac.copy()
                jac[:, :3, index] += multiplier * np.cross(p, direction)
                jac[:, 3:, index] += multiplier * direction
                r = r @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * square)
            frames[edge.child] = p, r, jac
        return frames

    def centers(self, frames: dict, derivatives: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        jac = frames[self.root][2]
        k, _, n = jac.shape
        x = np.empty((k, len(self.radii), 3))
        d = np.empty(x.shape + (n,)) if derivatives else None
        for link, indices in self.groups.items():
            p, r, jac = frames[link]
            s = self.local[indices] @ r.transpose(0, 2, 1) + p[:, None]
            x[:, indices] = s
            if d is not None:
                d[:, indices] = jac[:, None, :3] - _skew(s) @ jac[:, None, 3:]
        return x, d


class _Robot:
    def __init__(self, body: EmbodimentPublicSpec) -> None:
        self.n = n = body.arm_dof
        self.limits = np.array(body.joint_limits_rad, dtype=float)
        self.palm = body.palm_link
        self.base = pose7d_to_matrix(body.base_pose_world)
        names = body.joint_names
        speeds = {j.name: j.velocity_limit_rad_s for j in body.kinematic_joints}
        self.rates = np.minimum([speeds.get(j) or np.inf for j in names], [3.14] * n + [5.] * 12)
        incoming = {j.child: j for j in body.kinematic_joints}
        link = self.palm
        arm = []
        while link in incoming:
            arm.insert(0, incoming[link])
            link = incoming[link].parent
        hand = []
        links = {self.palm}
        while pending := [j for j in body.kinematic_joints if j.parent in links and j.child not in links]:
            hand.extend(pending)
            links.update(j.child for j in pending)
        arm_links = {j.child for j in arm} - links
        self.arm = _Chain(link, arm, names[:n], [s for s in body.link_collision_spheres if s[0] in arm_links])
        spheres = [s for s in body.link_collision_spheres if s[0] in links]
        self.pads = len(spheres) + 2 * np.arange(len(body.fingertip_links))
        for tip in body.fingertip_links:
            joint = incoming[tip]
            vec = euler_xyz_to_matrix(*joint.origin_rpy_rad).T @ joint.origin_xyz_m
            along = vec / max(np.linalg.norm(vec), 1e-8)
            spheres.extend((tip, tuple(-d * along), .008) for d in (.008, .024))
        self.hand = _Chain(self.palm, hand, names[n:], spheres)
        self.contacts = np.array([self.hand.groups[tip][0] for tip in body.fingertip_links])
        lo, hi = self.limits[n:].T
        self.flex = np.where(abs(lo + hi) < .15 * (hi - lo), 0., np.where(hi > -lo, hi, lo))
        tree = kinematic_tree_from_embodiment(body)
        order = [names.index(j) - n for j in tree.hand_joint_names]
        frame = hand_kinematic_frame(tree, self.palm, body.fingertip_links,
                                     np.clip(np.zeros_like(lo), lo, hi)[order], (.56 * self.flex)[order])
        self.basis = frame["canonical_to_palm_rot"]
        self.tips = np.array([frame["fingertip_open_palm_m"][link] for link in body.fingertip_links])
        self.thumb = int(np.argmin((self.tips @ self.basis.T)[:, 2]))
        wrist = next(j for j in reversed(arm) if j.joint_type != "fixed")
        fixed_links = [j.child for j in arm[arm.index(wrist):]]
        rigid = [i for link in fixed_links for i in self.arm.groups.get(link, ())]
        home = self.fk(np.zeros((1, n)))
        palm, rotation, _ = home[self.palm]
        local = (self.arm.centers(home)[0][0] - palm[0]) @ rotation[0]
        self.mount_m = local[rigid]
        self.mount_radii_m = self.arm.radii[rigid]

    def fk(self, arm: np.ndarray) -> dict:
        return self.arm.frames(arm, self.base[:3, :3], self.base[:3, 3])

    def solve(self, q: np.ndarray, goal: np.ndarray, rotation: np.ndarray, local: np.ndarray,
              iterations: int = 14) -> tuple[np.ndarray, np.ndarray]:
        """Damped IK with the center of the pad pair as the pivot."""
        for _ in range(iterations):
            p, r, jac = self.fk(q)[self.palm]
            x = p + (r @ local[:, :, None])[:, :, 0]
            j = np.concatenate((jac[:, :3] - _skew(x) @ jac[:, 3:], .15 * jac[:, 3:]), axis=1)
            err = np.column_stack((goal - x, .15 * _error(rotation, r)))
            jt = j.transpose(0, 2, 1)
            dq = np.linalg.solve(jt @ j + .00022 * np.eye(self.n), jt @ err[:, :, None])[:, :, 0]
            q = np.clip(q + dq / np.maximum(1., abs(dq).max(1, keepdims=True) / .28), *self.limits[:self.n].T)
            if abs(dq).max() < .0001:
                break
        p, r, _ = self.fk(q)[self.palm]
        x = p + (r @ local[:, :, None])[:, :, 0]
        return q, np.linalg.norm(goal - x, axis=1) + .09 * np.linalg.norm(rotation - r, axis=(1, 2))


def _fit(robot: _Robot, shelf: _Shelf, target: np.ndarray, alternate: bool) -> tuple[np.ndarray, ...]:
    """Fit the opposed pads and the wrist together, then spread the fingers at fixed wrist pose."""
    low, high = _limits(target)
    center, axis, width = _section(target, shelf)
    if alternate:
        # INVARIANT: A side pinch can move toward the opening without crossing the front edge.
        if abs(axis[0]) > .7 and high[1] - low[1] < .125:
            axis = np.array([0., 1., 0.])
            width = high[1] - low[1]
            center[1] = .5 * (high[1] + low[1])
        if abs(axis[0]) < .55:
            center[0] -= min(.018, .21 * (high[0] - low[0]))
        center[2] = low[2] + max(.012, min(.066, .42 * (high[2] - low[2])))
    rotation = np.stack([
        palmar_grasp_basis(yaw, tilt) @ euler_xyz_to_matrix(0., 0., np.deg2rad(roll)) @ robot.basis
        for yaw in (-.84, -.53, -.20, .09, .37, .57, .78, 1.02, 1.21)
        for tilt in (3., 20., 34., 48.)
        for roll in (-121., -101., -83., -63., -39., 0., 56., 83., 108.)
    ])
    k = len(rotation)
    initial = rotation.copy()
    rows = np.arange(k)[:, None]
    z = (rotation @ robot.tips.T)[:, 2]
    z[:, robot.thumb] = np.inf
    pair = np.column_stack((np.full(k, robot.thumb), np.argsort(z, axis=1)[:, :2]))
    pads = robot.pads[pair]
    contacts = robot.contacts[pair]
    sign = np.where((rotation @ robot.basis[0]) @ axis >= 0., 1., -1.)
    line = sign[:, None, None] * np.array([1., -1., -1.])[None, :, None] * axis
    thin = high[2] - low[2] < .033
    if thin:
        center[2] = shelf.lo[2] + np.clip(.43 * (high[2] - shelf.lo[2]), .006, .010)
        sides = _side_sites(target, center, axis, center[2])
        if np.linalg.norm(sides[0] - sides[1]) > .008:
            center = sides.mean(0)
            width = np.linalg.norm(sides[0] - sides[1])
    squeeze = np.clip(.10 * width, .003, .006) if not thin else .002
    sites = center + (.5 * width - squeeze) * line
    if thin:
        # INVARIANT: A pad center behind its tip must stay outside the face during the last part of closure.
        sites += (.003 + squeeze) * line
    sites[:, 2, 2] += .012 if thin else .018
    lo, hi = robot.limits[robot.n:].T
    q = np.tile(.28 * robot.flex, (k, 1))
    q[:, :3] = [.83, .48, .48] * robot.flex[:3]
    q = np.clip(q, lo, hi)
    chain = robot.hand
    first = chain.centers(chain.frames(q, rotation, np.zeros(3)))[0]
    palm = (sites - first[rows, pads]).mean(1)
    quality = np.zeros(k)
    weight = np.array([[1.25, 1.25, 1.65], [1.25, 1.25, 1.65], [.35, .35, .33]])
    if thin:
        weight[:2, 2] = 2.5
    for opening in (False, True):
        rest = q.copy()
        goals = sites + (.028 * line if opening else 0.)
        for _ in range(12 if opening else 18):
            offset, jac = chain.centers(chain.frames(q, rotation, np.zeros(3)), True)
            x = palm[:, None] + offset
            if not opening:
                jac = np.concatenate((np.broadcast_to(.1 * np.eye(3), jac.shape[:-1] + (3,)),
                                      -_skew(offset), jac), axis=-1)
            dim = jac.shape[-1]
            error = [(weight * (goals - x[rows, pads])).reshape(k, -1)]
            blocks = [(jac[rows, pads] * weight[:, :, None]).reshape(k, -1, dim)]
            if not opening:
                surface_goals = sites + line * (-.004 if thin else squeeze - .0015)
                error.append((1.5 * (surface_goals[:, :2] - x[rows, contacts[:, :2]])).reshape(k, -1))
                blocks.append((1.5 * jac[rows, contacts[:, :2]]).reshape(k, -1, dim))
            depth, normal = shelf.penetration(x, chain.radii, .033)
            depth += .001 if thin else .005
            if thin:
                # INVARIANT: The fingertip spheres locate the shelf contact more precisely than proximal covers.
                over_floor = (normal[:, :, 2] > .99) & (x[:, :, 2] < shelf.lo[2] + .045)
                allowance = np.minimum(.010, np.maximum(chain.radii - .010, 0.))
                depth -= over_floor * allowance
            if opening:
                delta = x - np.clip(x, low, high)
                distance = np.linalg.norm(delta, axis=2)
                penetration = np.minimum(chain.radii, .011) + .003 - distance
                active = penetration > depth
                normal[active] = delta[active] / np.maximum(distance[active, None], 1e-7)
                depth = np.maximum(depth, penetration)
            blocks.append((normal[:, :, None] @ jac)[:, :, 0] * (depth > 0.)[:, :, None] * 2.)
            error.append(np.maximum(0., depth) * 2.)
            if not opening and len(robot.mount_m):
                # INVARIANT: The mounting plate and distal arm link rotate rigidly about the palm.
                mount = robot.mount_m @ rotation.transpose(0, 2, 1)
                violation, inward = shelf.penetration(palm[:, None] + mount, robot.mount_radii_m, .036)
                violation += .007
                active = inward * (violation > 0.)[:, :, None]
                avoidance = np.zeros((k, len(robot.mount_m), dim))
                avoidance[:, :, :3] = .1 * active
                avoidance[:, :, 3:6] = np.cross(mount, active)
                blocks.append(avoidance * 1.6)
                error.append(np.maximum(0., violation) * 1.6)
            if not opening and high[2] - low[2] < .064:
                back = pads[:, :2] + 1
                tip = pads[:, :2]
                blocks.append(.68 * (jac[rows, back] - jac[rows, tip]).reshape(k, -1, dim))
                error.append(.68 * (.006 * line[:, :2] + [0., 0., .014]
                                     - x[rows, back] + x[rows, tip]).reshape(k, -1))
            reg = np.full(dim, .005)
            prior = rest - q
            if not opening:
                reg[:6] = [.001] * 3 + [.052] * 3
                prior = np.column_stack((np.zeros_like(palm), _error(initial, rotation), prior))
            j = np.concatenate(blocks, axis=1)
            residual = np.column_stack(error)
            jt = j.transpose(0, 2, 1)
            matrix = jt @ j + np.diag(reg**2 + .008**2)
            rhs = jt @ residual[:, :, None] + (prior * reg**2)[:, :, None]
            delta = np.linalg.solve(matrix, rhs)[:, :, 0]
            dq = delta[:, -12:]
            locked = ((q <= lo + 1e-5) & (dq < 0.)) | ((q >= hi - 1e-5) & (dq > 0.))
            if locked.any():
                fixed = np.zeros_like(delta)
                fixed[:, -12:] = locked
                delta = np.linalg.solve(matrix + np.eye(dim) * fixed[:, None], rhs)[:, :, 0] * (1. - fixed)
            delta *= np.minimum(.8, .24 / np.maximum(abs(delta).max(1, keepdims=True), 1e-8))
            q = np.clip(q + delta[:, -12:], lo, hi)
            if not opening:
                palm += .1 * delta[:, :3]
                half = _skew(.5 * delta[:, 3:6])
                rotation = np.linalg.solve(np.eye(3) - half, np.eye(3) + half) @ rotation
        quality += (.55 if opening else 1.) * np.linalg.norm(residual, axis=1)
        tips = chain.centers(chain.frames(q, rotation, palm))[0][rows, pads][:, :2]
        if not opening:
            closed = q
            contact = tips
    stroke = ((tips - contact) * line[:, :2]).sum(2)
    quality += 1.6 * np.maximum(.017 - stroke, 0.).sum(1)
    quality += .43 * np.linalg.norm(tips - contact - stroke[:, :, None] * line[:, :2], axis=(1, 2))
    quality += 1.5 * np.maximum(contact[:, :, 2] - center[2] - .003, 0.).sum(1)
    return palm, rotation, q, closed, quality, center


def _sweep(robot: _Robot, shelf: _Shelf, path: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Screen approach, closure and carry at intermediate configurations."""
    k = len(path)
    steps = 15
    samples = np.linspace(path[:, :-1], path[:, 1:], steps, axis=2)
    poses = samples.reshape(-1, path.shape[-1])
    frames = robot.fk(poses[:, :robot.n])
    p, r, _ = frames[robot.palm]
    arm = robot.arm.centers(frames)[0]
    hand = robot.hand.centers(robot.hand.frames(poses[:, robot.n:], r, p))[0]
    radii = np.r_[robot.arm.radii, robot.hand.radii]
    penetration = shelf.penetration(np.concatenate((arm, hand), axis=1), radii)[0]
    worst = penetration.reshape(k, -1).max(1)
    wrist = penetration[:, :len(robot.arm.radii)].reshape(k, -1).max(1, initial=-np.inf)
    reach = hand.reshape(k, -1, hand.shape[1], 3)[:, :3 * steps]
    gap = np.linalg.norm(reach - np.clip(reach, low, high), axis=-1) - np.minimum(.011, robot.hand.radii)
    p = p.reshape(k, -1, 3)[:, 4 * steps:]
    r = r.reshape(k, -1, 3, 3)[:, 4 * steps:]
    corners = np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T
    local = (corners - p[:, :1]) @ r[:, 0]
    cargo = p[:, :, None] + local[:, None] @ r.transpose(0, 1, 3, 2)
    carried = shelf.penetration(cargo[:, steps - 1:], np.zeros(len(corners)))[0]
    score = (5. * np.maximum(worst + .003, 0.) + 2. * np.maximum(.001 - gap.min((1, 2)), 0.)
             + 4. * np.maximum(0., carried.max((1, 2))))
    score += 4. * np.maximum(wrist + .006, 0.)
    return np.where((worst > .025) | (wrist > .013), np.inf, score)


def _route(robot: _Robot, shelf: _Shelf, points: np.ndarray, start: np.ndarray) -> np.ndarray:
    rejected = []
    choices = []
    for alternate in (False, True):
        try:
            route = _search(robot, shelf, points, start, alternate)
        except _NoRoute as exc:
            rejected.append(str(exc))
            continue
        speeds = np.minimum(robot.rates, [2.] * robot.n + [3.] * 12)
        duration = (abs(np.diff(route, axis=0)) / speeds).max(1).sum()
        p, r, _ = robot.fk(route[3:5, :robot.n])[robot.palm]
        frames = robot.hand.frames(route[3:5, robot.n:], r, p)
        centers = robot.hand.centers(frames)[0]
        tips = centers[0, robot.contacts]
        gap = np.linalg.norm(tips[:, None] - points, axis=2).min(1) - robot.hand.radii[robot.contacts]
        risk = max(0., .005 - gap.min())
        pair, axes = _opponents(points, centers[:1, robot.pads], centers[1:, robot.pads], robot.thumb)
        pads = centers[1, robot.pads[pair[0]]]
        miss = max(0., _pad_gap(points, pads, axes[0]).max() + .003)
        choices.append((max(0., duration - 2.65) + 30. * risk + 90. * miss, route))
        if duration <= 2.65 and risk <= .001 and not miss:
            break
    if not choices:
        raise _NoRoute(" / ".join(rejected))
    return min(choices, key=lambda pair: pair[0])[1]


def _search(robot: _Robot, shelf: _Shelf, points: np.ndarray, start: np.ndarray,
            alternate: bool) -> np.ndarray:
    low, high = _limits(points)
    palm, orientation, opened, closed, cost, center = _fit(robot, shelf, points, alternate)
    local = ((center - palm)[:, None] @ orientation)[:, 0]
    home = start[:robot.n]
    mid = robot.limits[:robot.n].mean(1)
    seeds = np.repeat([home, .5 * (home + mid), mid], len(palm), axis=0)
    indices = np.tile(np.arange(len(palm)), 3)
    contact, err = robot.solve(seeds, center, orientation[indices], local[indices], 31)
    quality = cost[indices] + 5. * err + .006 * abs(contact - home).max(1)
    quality += .032 * (abs(contact - home) / robot.rates[:robot.n]).max(1)
    if len(robot.arm.radii):
        arm = robot.arm.centers(robot.fk(contact))[0]
        depth = shelf.penetration(arm, robot.arm.radii, .032)[0].max(1)
        quality += 4. * np.maximum(0., depth + .004)
    chosen = np.argsort(quality)[:144 if alternate else 72]
    ix = indices[chosen]
    touch = contact[chosen]
    quality = quality[chosen]
    rot, local = orientation[ix], local[ix]
    opened, closed = opened[ix], closed[ix]
    pull = max(.100, high[0] - shelf.lo[0] + (.030 if alternate else .055))
    rise, lane = shelf.lane(low, high)
    dz = max(rise, min(.053, .65 * (high[2] - low[2]) + .01))
    lift = max(rise, .082 if alternate else .110)
    if alternate:
        dz = max(rise, min(.037, dz))
    if high[2] - low[2] < .055:
        # INVARIANT: The loaded fingertips should lie on the side below the upper shoulder.
        p0, r0, _ = robot.fk(touch)[robot.palm]
        centers = robot.hand.centers(robot.hand.frames(closed, r0, p0))[0]
        x0 = centers[:, robot.contacts]
        floor = shelf.lo[2] + max(.007, .43 * (high[2] - low[2]))
        lower = np.clip(x0[:, robot.thumb, 2] - floor, 0., .015)
        if high[2] - low[2] < .033:
            distance = np.linalg.norm(x0 - center, axis=2)
            distance[:, robot.thumb] = np.inf
            other = distance.argmin(1)
            pair = np.column_stack((np.full(len(ix), robot.thumb), other))
            rows = np.arange(len(ix))[:, None]
            both = x0[rows, pair, 2]
            pad = centers[rows, robot.pads[pair], 2]
            # INVARIANT: Pad centers sit behind the tips and must stay below the shoulder during load transfer.
            level = shelf.lo[2] + np.clip(.44 * (high[2] - shelf.lo[2]), .009, .012)
            lower = np.clip(pad.mean(1) - level, -.004, .016)
            lower = np.minimum(lower, np.minimum(both.min(1) - .002, pad.min(1) - .007) - shelf.lo[2])
            quality += 3. * np.ptp(pad, axis=1)
        shifted = np.tile(center, (len(ix), 1))
        shifted[:, 2] -= lower
        touch, residual = robot.solve(touch, shifted, rot, local)
        quality += 2. * residual

    def move(q: np.ndarray, dx: float, dy: float, height: float) -> np.ndarray:
        result, residual = robot.solve(q, center + [dx, dy, height], rot, local)
        quality[:] += 2. * residual
        return result

    above = move(touch, 0., 0., dz)
    entry = move(above, -pull, lane, dz)
    if alternate:
        # INVARIANT: A wrist may rotate outside the mouth without sweeping through the roof.
        p, r, _ = robot.fk(home[None])[robot.palm]
        retreat = np.minimum(p[0, 0] - .09, shelf.lo[0] - .21)
        stage_goal = np.array([[retreat, p[0, 1], np.clip(p[0, 2], shelf.lo[2] + .08, shelf.hi[2] - .08)]])
        stage, _ = robot.solve(home[None], stage_goal, r, np.zeros((1, 3)), 24)
        stage = np.tile(stage[0], (len(ix), 1))
        entry[1::3] = stage[1::3]
        front, _ = robot.solve(above[::3], center + [-.70 * pull, lane, dz], rot[::3], local[::3])
        entry[::3] = front
    up = move(touch, 0., 0., rise)
    middle = move(up, -.5 * pull, lane, rise)
    out = move(middle, -pull, lane, rise)
    finish = move(out, -pull, lane, lift)
    grip = np.clip(closed + .10 * (closed - opened), *robot.limits[robot.n:].T)
    po, ro, _ = robot.fk(touch)[robot.palm]
    spread = robot.hand.centers(robot.hand.frames(opened, ro, po))[0]
    held, derivatives = robot.hand.centers(robot.hand.frames(grip, ro, po), True)
    pair, axes = _opponents(points, spread[:, robot.pads], held[:, robot.pads], robot.thumb)
    batch = np.arange(len(pair))[:, None]
    pads = robot.pads[pair]
    gap = _pad_gap(points, held[batch, pads], axes)
    # INVARIANT: Equal pad travel past first touch leaves both digits loaded at the start of lift.
    normal = np.einsum("ijk,ijkl->ijl", axes, derivatives[batch, pads])
    adjustment = np.clip(-.007 - gap, -.006, .007)
    weights = adjustment / ((normal**2).sum(2) + .00024)
    dq = np.einsum("ij,ijk->ik", weights, normal)
    grip = np.clip(grip + np.clip(dq, -.085, .085), *robot.limits[robot.n:].T)
    held = robot.hand.centers(robot.hand.frames(grip, ro, po))[0]
    approach, pinch = spread[:, robot.contacts], held[:, robot.contacts]
    contact = held[batch, pads]
    halfway = .4 * opened + .6 * grip
    mid = robot.hand.centers(robot.hand.frames(halfway, ro, po))[0][batch, pads]
    gap = _pad_gap(points, contact, axes)
    mid_gap = _pad_gap(points, mid, axes)
    # INVARIANT: A lone early pad translates or tips the target before the opposite pad can support it.
    quality += 5. * np.maximum(gap + .004, 0.).sum(1)
    quality += 2. * np.maximum(-gap - .011, 0.).sum(1)
    quality += 2. * np.ptp(gap, axis=1)
    quality += 2. * np.maximum(-mid_gap, 0.).sum(1) + np.ptp(np.minimum(.012, mid_gap), axis=1)
    quality += 3. * np.maximum(mid[:, :, 2] - high[2] + .003, 0.).sum(1)
    if high[2] - low[2] < .065 or min((high - low)[:2]) < .045:
        quality += _closure_cost(robot, points, po, ro, opened, grip, pair, axes)
    change = np.linalg.norm(pinch - approach, axis=2)
    thumb = robot.thumb
    distance = np.linalg.norm(pinch - center, axis=2)
    # INVARIANT: Both opposed contacts must reach the target while the open tips clear its near edges.
    quality += 1.2 * np.maximum(.016 - change[:, thumb], 0.)
    opening_gap = np.linalg.norm(approach - np.clip(approach, low, high), axis=2)
    quality += 5. * np.maximum(0., .012 - opening_gap[:, thumb])
    quality += 3. * np.maximum(0., .010 - opening_gap.min(1))
    quality += .9 * np.maximum(.018 - change.max(1), 0.)
    quality += 2. * np.maximum(0., np.linalg.norm(pinch[:, thumb] - np.clip(
        pinch[:, thumb], low, high), axis=1) - .005)
    distance[:, thumb] = np.inf
    quality += np.maximum(0., distance.min(1) - .5 * np.ptp(points, axis=0).max())
    # INVARIANT: A supported pinch needs a second point across the center from the thumb.
    offsets = pinch - center
    thumb_offsets = offsets[:, thumb]
    separation = np.linalg.norm(offsets - thumb_offsets[:, None], axis=2)
    opposition = (offsets * thumb_offsets[:, None]).sum(2) < 0.
    gap = np.linalg.norm(pinch - np.clip(pinch, low, high), axis=2)
    quality += 4. * gap[:, thumb] + 4. * np.min(
        gap + .025 * ~opposition + .5 * np.maximum(.015 - separation, 0.), axis=1)
    quality += .014 * (abs(opened - grip) / robot.rates[robot.n:]).max(1)
    if high[2] - low[2] < .033:
        # INVARIANT: Pressure on the upper face provides no opposed normal for a side lift.
        pad = held[:, robot.pads]
        pad_height = pad[:, :, 2] - shelf.lo[2]
        band = np.clip(.55 * (high[2] - shelf.lo[2]), .007, .014)
        excess = np.maximum(0., pad_height - band)
        score = np.linalg.norm(pad - center, axis=2) + 2. * excess + .10 * ~opposition
        other = np.argmin(score, axis=1)
        quality += 6. * (excess[:, thumb] + excess[np.arange(len(ix)), other])
        quality += 2. * abs(pad_height[:, thumb] - pad_height[np.arange(len(ix)), other])
    path = np.stack([np.tile(start, (len(ix), 1)),
                     *[np.column_stack((q, opened)) for q in (entry, above, touch)],
                     *[np.column_stack((q, grip)) for q in (touch, up, middle, out, finish)]], axis=1)
    time_s = (abs(np.diff(path, axis=1)) / robot.rates).max(2).sum(1)
    forecast = np.minimum(robot.rates, [2.] * robot.n + [3.] * 12)
    tracked_s = (abs(np.diff(path, axis=1)) / forecast).max(2).sum(1)
    quality += .050 * tracked_s + .60 * np.maximum(0., tracked_s - 2.55)
    quality += .002 * time_s + 2. * np.maximum(0., time_s - 2.68)
    reachable = err[chosen] <= .013
    timed = reachable & (time_s <= 332. / 120.)
    if not reachable.any():
        raise _NoRoute("pinch unreachable")
    if not timed.any():
        raise _NoRoute("joint speed budget exceeded")
    quality[~timed] = np.inf
    for chunk in np.array_split(np.flatnonzero(timed), int(np.ceil(timed.sum() / 12))):
        quality[chunk] += _sweep(robot, shelf, path[chunk], low, high)
    if not np.isfinite(quality).any():
        raise _NoRoute("panel or obstacle interference")
    best = np.inf
    result = None
    for index in np.argsort(quality):
        if quality[index] >= best:
            break
        rows, _ = _schedule(path[index], robot.rates, settle=high[2] - low[2] < .033)
        arm_frames = robot.fk(rows[:353, :robot.n])
        p, r, _ = arm_frames[robot.palm]
        arm = robot.arm.centers(arm_frames)[0]
        hand = robot.hand.centers(robot.hand.frames(rows[:353, robot.n:], r, p))[0]
        depth = shelf.penetration(np.concatenate((arm, hand), axis=1),
                                  np.r_[robot.arm.radii, robot.hand.radii])[0]
        worst = depth.max()
        wrist = depth[:, :len(robot.arm.radii)].max(initial=-np.inf)
        if worst > .025 or wrist > .013:
            continue
        score = quality[index] + 7. * max(0., worst + .002) + 4. * max(0., wrist + .005)
        if score < best:
            best = score
            result = path[index]
    if result is None:
        raise _NoRoute("smoothed trajectory interference")
    return result


def _schedule(knots: np.ndarray, rates: np.ndarray, *, settle: bool = False) -> tuple[np.ndarray, int]:
    """Distribute the speed budget over the waypoints, preserving time for the hold."""
    distance = 120. * abs(np.diff(knots, axis=0))
    minimum = (distance / rates).max(1)
    effective = np.minimum(rates, [2.] * (len(rates) - 12) + [3.] * 12)
    tracking = (distance / effective).max(1)
    dwell = min(18. if settle else 14., max(0., 332. - minimum.sum()))
    spare = np.clip((320. - dwell - minimum.sum()) / max(1., tracking.sum() - minimum.sum()), 0., 1.)
    minimum += spare * (tracking - minimum)
    if minimum.sum() > 332:
        raise _NoRoute("cabinet route exceeds joint speeds")
    duration = max(316. - dwell, minimum.sum() + .15 * (332. - dwell - minimum.sum()))
    edges = np.r_[0., np.cumsum(minimum + (duration - minimum.sum()) *
                                np.array([.03, .05, .10, .15, .16, .22, .21, .08]))]
    closed = edges[4]
    if dwell:
        # INVARIANT: A constant contact waypoint prevents the smoothing kernel from lifting before closure.
        edges[5:] += dwell
        edges = np.insert(edges, 5, closed + dwell)
        knots = np.insert(knots, 5, knots[4], axis=0)
    # INVARIANT: A normalized nonnegative filter preserves position and velocity bounds.
    kernel = np.hanning(21)
    kernel /= kernel.sum()
    ticks = np.arange(-20, 481)
    rows = np.stack([np.convolve(np.interp(ticks, edges, col), kernel, mode="valid") for col in knots.T], axis=1)
    return rows, int(closed + .5 * dwell) + 10


def _synchronize(robot: _Robot, shelf: _Shelf, points: np.ndarray, rows: np.ndarray,
                 close: int, pair: np.ndarray) -> None:
    """Delay the first digit to arrive while the open wrist finishes descending."""
    n = robot.n
    first = max(0, close - 65)
    end = min(len(rows), close + 12)
    segment = rows[first:end]
    p, r, _ = robot.fk(segment[:, :n])[robot.palm]
    fingers = segment[:, n:]
    indices = robot.pads[pair]
    hand = robot.hand
    centers, derivatives = hand.centers(hand.frames(fingers, r, p), True)
    depth = shelf.penetration(centers, hand.radii)[0].max()

    def arrival(x: np.ndarray) -> np.ndarray:
        delta = x[:close - first + 1, indices, None] - points
        hit = np.einsum("...i,...i->...", delta, delta).min(2) <= .008**2
        return np.where(hit.any(0), hit.argmax(0), close - first)

    onset = arrival(centers)
    lead = int(onset.argmin())
    mismatch = int(np.ptp(onset))
    if mismatch <= 2:
        return
    active = abs(derivatives[:, indices[lead]]).max((0, 1)) > 1e-7
    active &= abs(derivatives[:, indices[1 - lead]]).max((0, 1)) < 1e-7
    if not active.any():
        return
    original = fingers[:, active]
    step = robot.rates[n:][active] / 120.
    # INVARIANT: Each finger can traverse its own path independently when the palm motion stays fixed.
    for delay in range(min(mismatch, 16), 1, -2):
        trial = original[np.maximum(0, np.arange(len(original)) - delay)].copy()
        trial[-1] = original[-1]
        for i in range(len(trial) - 2, -1, -1):
            trial[i] = np.clip(trial[i], trial[i + 1] - step, trial[i + 1] + step)
        if abs(trial[0] - original[0]).max() > 1e-8:
            continue
        candidate = fingers.copy()
        candidate[:, active] = trial
        x = hand.centers(hand.frames(candidate, r, p))[0]
        adjusted = arrival(x)
        if np.ptp(adjusted) >= mismatch or adjusted.max() > close - first - 3:
            continue
        if shelf.penetration(x, hand.radii)[0].max() <= max(0., depth) + 1e-7:
            fingers[:, active] = trial
            return


def _capture_sites(points: np.ndarray, pads: np.ndarray, axes: np.ndarray, floor_m: float) -> np.ndarray:
    """Find a shared side band where the pads can close without riding over a shoulder."""
    low, high = _limits(points)
    z = np.mean(pads[:, 2])
    lower = max(floor_m + .008, low[2] + .004, z - .015)
    upper = max(lower, min(high[2] - .004, z + .002))
    levels = np.linspace(lower, upper, 8)
    heights = levels[:, None] + np.array([-.003, 0., .003])
    candidates = np.broadcast_to(pads, (len(levels), 3, 2, 3)).copy()
    candidates[:, :, :, 2] = heights[:, :, None]
    gap = _pad_gap(points, candidates, np.broadcast_to(axes, candidates.shape))
    # INVARIANT: A shrinking section above the contact tilts its outward normal toward the roof.
    slope = (gap[:, 2] - gap[:, 0]) / .006
    overhang = np.maximum(0., slope).max(1)
    correction = abs(gap[:, 1]).sum(1)
    score = .015 * overhang + .45 * correction + .35 * abs(z - levels)
    score += .010 * np.maximum(0., abs(slope).max(1) - 1.)
    score[gap[:, 1].max(1) >= .030] = np.inf
    if not np.isfinite(score).any():
        return pads.copy()
    choice = int(np.argmin(score))
    travel = np.clip(gap[choice, 1] + .005, -.003, .012)
    return candidates[choice, 1] - travel[:, None] * axes


def _capture_step(pads: np.ndarray, jac: np.ndarray, sites: np.ndarray, lag: np.ndarray) -> np.ndarray:
    """Track a material side with independent bounded displacement of each digit."""
    desired = np.clip(sites - pads, -.010, .010)
    j = jac.reshape(6, -1)
    # INVARIANT: Motion already commanded in the contact direction reduces the remaining travel.
    residual = desired.ravel() - j @ lag
    return j.T @ np.linalg.solve(j @ j.T + .00018 * np.eye(6), residual)


def _limit_pressure(jac: np.ndarray, axes: np.ndarray, lag: np.ndarray, gap_m: np.ndarray) -> np.ndarray:
    """Relieve excess inward pad displacement independently on each loaded digit."""
    inward = -np.einsum("ij,ijk->ik", axes, jac)
    # INVARIANT: The normal projection measures pending closure, excluding tangential tracking lag.
    pending = inward @ lag
    allowed = .007 + np.clip(gap_m, 0., .012)
    excess = np.maximum(pending - allowed, 0.)
    scale = excess / ((inward**2).sum(1) + .000035)
    return lag - inward.T @ scale


class _LoadProbe:
    """Detect a failed transfer of support while the fingers are still beside the target."""

    def __init__(self) -> None:
        self.origin: tuple[float, float] | None = None
        self.failures = 0
        self.remaining = 0
        self.done = False

    def observe(self, pads_m: np.ndarray, points_m: np.ndarray, budget: int) -> bool:
        if self.done:
            return False
        height = float(np.mean(pads_m[:, 2]))
        level = float(np.median(points_m[:, 2]))
        if self.origin is None:
            self.origin = height, level
        travel = height - self.origin[0]
        rise = level - self.origin[1]
        # INVARIANT: An opposed pinch carrying a rigid object preserves its height relative to the pads.
        if rise > .004 or travel > .018 or budget <= 0:
            self.done = True
            return False
        if self.remaining == 0:
            self.failures = self.failures + 1 if travel > .003 and travel - rise > .0035 else 0
            if self.failures < 2:
                return False
            self.remaining = min(12, budget)
        self.remaining -= 1
        self.done = self.remaining == 0
        return True


class Candidate:
    """One four-second extraction attempt with grip feedback relative to the moving palm."""

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 12:
            raise ValueError("expected a single XHand")
        self.robot = _Robot(bodies[0])
        self.rows: np.ndarray | None = None
        self.hold_reason: str | None = None
        self.peak_m: float | None = None
        self.extra_rad = np.zeros(12)
        self.phase = 0.
        self.blocked_ticks = 0
        self.retreat_ticks = 0
        self.retries = 0
        self.finger_bias = np.zeros(12)
        self.arm_bias = np.zeros(self.robot.n)
        self.seat_ticks = 0
        self.unbalanced = False
        self.probe = _LoadProbe()
        self.correction = np.zeros(12)
        self.securing = False
        self.pressure_bias = np.zeros(12)

    def _pair(self, knots: np.ndarray, points: np.ndarray) -> None:
        robot = self.robot
        p, r, _ = robot.fk(knots[3:5, :robot.n])[robot.palm]
        frames = robot.hand.frames(knots[3:5, robot.n:], r, p)
        centers = robot.hand.centers(frames)[0]
        opened, closed = centers[:, robot.pads]
        low, high = _limits(points)
        self.initial_m = .5 * (low + high)
        self.low_grasp = high[2] - low[2] < .045
        self.contact_m = centers[1, robot.contacts]
        self.thin_contact = high[2] - low[2] < .033
        pair, axes = _opponents(points, opened[None], closed[None], robot.thumb)
        self.pair = pair[0]
        self.axis = axes[0, 0]
        self.pinch_local_m = (closed[self.pair].mean(0) - p[1]) @ r[1]
        self.vertical_margin_m = .5 * (high[2] - low[2]) + .008
        distance_s = abs(self.rows[:self.close_tick] - knots[3]) / robot.rates
        self.open_tick = int(distance_s.max(axis=1).argmin())
        self.axes_local = axes[0] @ r[1]
        self.capture = self.low_grasp or min((high - low)[:2]) < .045

    def _align(self, frame: CloudFrame) -> bool:
        """Wait at the open waypoint if the wrist could sweep a pad across a side or the roof."""
        if not self.open_tick <= self.phase < self.open_tick + 1:
            return False
        if self.seat_ticks >= 10 or frame.tick - self.phase > self.slack - 12:
            return False
        robot = self.robot
        arm = np.stack((self.previous_rad, frame.q_rad, self.last_measured))[:, :robot.n]
        p, r, _ = robot.fk(arm)[robot.palm]
        # INVARIANT: A rigid point fixed in the palm isolates wrist tracking from finger flexion.
        reference, measured, previous = p + r @ self.pinch_local_m
        error = measured - reference
        lateral_m = abs(error @ self.axis)
        if not self.seat_ticks:
            return bool(lateral_m > .016 or error[2] > self.vertical_margin_m)
        speed_m_s = 120. * np.linalg.norm(measured - previous)
        return bool(lateral_m > .005 or abs(error[2]) > .006 or speed_m_s > .24)

    def _regulate(self, frame: CloudFrame, row: np.ndarray) -> None:
        """Preserve opposed pressure without driving a stalled digit through a moving surface."""
        robot = self.robot
        n = robot.n
        p, r, _ = robot.fk(frame.q_rad[None, :n])[robot.palm]
        frames = robot.hand.frames(frame.q_rad[None, n:], r, p)
        centers, derivatives = robot.hand.centers(frames, True)
        indices = robot.pads[self.pair]
        pads = centers[0, indices]
        axes = self.axes_local @ r[0].T
        gap_m = _pad_gap(frame.targets_m[0], pads, axes)
        lag = row[n:] - frame.q_rad[n:]
        relieved = _limit_pressure(derivatives[0, indices], axes, lag, gap_m)
        target = np.clip(relieved - lag, -.13, .13)
        self.pressure_bias += np.clip(target - self.pressure_bias, -.012, .012)
        row[n:] += self.pressure_bias

    def _seat(self, frame: CloudFrame, row: np.ndarray) -> None:
        """Recenter from observed target displacement and correct the gap on each side separately."""
        robot = self.robot
        points = frame.targets_m[0]
        low, high = _limits(points)
        delta = np.clip(.5 * (low + high) - self.initial_m, -.018, .018)
        delta[2] = np.clip(delta[2], -.003, .004)
        p, r, jac = robot.fk(frame.q_rad[None, :robot.n])[robot.palm]
        if self.phase < self.close_tick - 4:
            linear = jac[0, :3] - _skew(p[0]) @ jac[0, 3:]
            j = np.vstack((linear, .16 * jac[0, 3:]))
            shift = np.linalg.solve(j.T @ j + .0005 * np.eye(robot.n), linear.T @ delta)
            self.arm_bias += np.clip(shift - self.arm_bias, -.002, .002)
        if self.phase < self.close_tick - 17:
            return
        frames = robot.hand.frames(frame.q_rad[None, robot.n:], r, p)
        centers, derivatives = robot.hand.centers(frames, True)
        indices = robot.contacts[self.pair]
        tips = centers[0, indices]
        axes = np.stack((self.axis, -self.axis))
        # INVARIANT: Side contacts are measured at the intended depth and height, excluding an overhang.
        sites = self.contact_m[self.pair] + delta
        difference = points[None] - sites[:, None]
        projection = np.einsum("ijk,ik->ij", difference, axes)
        radial = np.linalg.norm(difference - projection[:, :, None] * axes[:, None], axis=2)
        bound = np.quantile(projection - np.maximum(0., radial - .012), .997, axis=1)
        gap = ((tips - sites) * axes).sum(1) - bound - robot.hand.radii[indices]
        self.unbalanced = bool(gap.max() > .004)
        wanted = sites + (bound - .002)[:, None] * axes
        j = derivatives[0, indices].reshape(6, -1)
        pads = robot.pads[self.pair]
        if self.capture:
            measured = centers[0, pads]
            desired = _capture_sites(points, measured, axes, self.floor_m)
            self.unbalanced = bool(np.max(np.linalg.norm(measured - desired, axis=1)) > .007)
            j = derivatives[0, pads]
            lag = row[robot.n:] + self.finger_bias - frame.q_rad[robot.n:]
            change = _capture_step(measured, j, desired, lag)
            self.finger_bias = np.clip(self.finger_bias + np.clip(change, -.010, .010), -.115, .115)
            return
        if self.phase < self.close_tick - 6:
            # INVARIANT: Advancing a deliberately delayed digit destroys simultaneous side contact.
            pad_gap = _pad_gap(points, centers[0, pads], axes)
            if pad_gap.max() > .003:
                self.unbalanced = True
                return
        error = np.clip(wanted - tips, -.018, .018)
        correction = np.linalg.solve(j.T @ j + .00032 * np.eye(12), j.T @ error.ravel())
        lag = row[robot.n:] + self.finger_bias - frame.q_rad[robot.n:]
        change = np.where((lag * correction > 0.) & (abs(lag) > .075), 0., correction)
        self.finger_bias = np.clip(self.finger_bias + np.clip(change, -.005, .005), -.085, .085)

    def _secure(self, frame: CloudFrame) -> bool:
        """Use the local pad Jacobian to apply opposed pressure during a short vertical probe."""
        if self.probe.done or self.phase < self.close_tick - 2 or self.phase > self.close_tick + 24:
            return False
        robot = self.robot
        p, r, _ = robot.fk(frame.q_rad[None, :robot.n])[robot.palm]
        frames = robot.hand.frames(frame.q_rad[None, robot.n:], r, p)
        centers, derivatives = robot.hand.centers(frames, True)
        indices = robot.pads[self.pair]
        pads = centers[0, indices]
        budget = int(self.slack - (frame.tick - self.phase))
        if not self.probe.observe(pads, frame.targets_m[0], budget):
            return False
        # INVARIANT: The closing displacement is opposite on the two faces, with common downward relief.
        toward = np.stack((-self.axis, self.axis))
        desired = .004 * toward
        desired[:, 2] = np.clip(self.pad_level_m - pads[:, 2], -.005, 0.)
        j = derivatives[0, indices].reshape(6, -1)
        amount = np.linalg.solve(j.T @ j + .00026 * np.eye(12), j.T @ desired.ravel())
        tracking = self.previous_rad[robot.n:] - frame.q_rad[robot.n:]
        free = (tracking * amount <= 0.) | (np.abs(tracking) < .105)
        self.correction += np.clip(np.where(free, amount, 0.), -.009, .009)
        self.correction = np.clip(self.correction, -.095, .095)
        return True

    def _advance(self, frame: CloudFrame) -> None:
        """Pace the Cartesian route by measured arm tracking and unload a persistently blocked wrist."""
        n = self.robot.n
        lag = abs(self.previous_rad - frame.q_rad)
        arm_lag = float(lag[:n].max())
        opening_lag = float(lag[n:].max()) if self.phase < self.close_tick - 40 else 0.
        if self.retreat_ticks:
            self.phase = max(0., self.phase - .80)
            self.retreat_ticks -= 1
            return
        movement = (frame.q_rad - self.last_measured) * np.sign(self.previous_rad - frame.q_rad)
        arm_stop = arm_lag > .125 and movement[lag[:n].argmax()] < .003
        hand_stop = opening_lag > .19 and movement[n + lag[n:].argmax()] < .002
        self.blocked_ticks = self.blocked_ticks + 1 if arm_stop or hand_stop else 0
        if self.blocked_ticks >= 4:
            self.retreat_ticks = 12 if self.retries < 2 else 24
            self.blocked_ticks = 0
            self.retries += 1
            return
        if self._align(frame):
            self.seat_ticks += 1
            return
        self.securing = self._secure(frame)
        if self.securing:
            return
        settling = self.unbalanced or arm_lag > .012 or float(lag[n:].max()) > .075
        if (settling and self.close_tick - 1 <= self.phase <= self.close_tick + 2
                and self.seat_ticks < 10 and frame.tick - self.phase < min(20, self.slack)):
            self.seat_ticks += 1
            return
        rate = min(1., (.15 - arm_lag) / .042, (.24 - opening_lag) / .065)
        self.phase = min(480., self.phase + max(0., rate))

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        robot = self.robot
        points = frame.targets_m[0]
        if self.rows is None:
            start = np.clip(frame.q_rad, *robot.limits.T)
            try:
                shelf = _shelf(frame.environment_m, *_limits(points))
                knots = _route(robot, shelf, points, start)
                low, high = _limits(points)
                self.rows, self.close_tick = _schedule(knots, robot.rates, settle=high[2] - low[2] < .033)
                self.stroke = knots[4, robot.n:] - knots[3, robot.n:]
                self._pair(knots, points)
                self.floor_m = shelf.lo[2]
                if min((high - low)[:2]) < .045 or high[2] - low[2] < .065:
                    _synchronize(robot, shelf, points, self.rows, self.close_tick, self.pair)
                self.pad_level_m = shelf.lo[2] + np.clip(.42 * (high[2] - shelf.lo[2]), .008, .065)
                moving = np.flatnonzero(np.any(abs(np.diff(self.rows, axis=0)) > 1e-8, axis=1))
                self.slack = max(0, 356 - int(moving[-1])) if len(moving) else 0
            except _NoRoute as exc:
                self.hold_reason = str(exc)
                self.rows = np.tile(start, (481, 1))
                self.close_tick = 481
            self.previous_rad = start
        elif self.hold_reason is None:
            self._advance(frame)
        self.last_measured = frame.q_rad.copy()
        index = int(self.phase)
        row = self.rows[index].copy()
        if index < 480:
            row += (self.phase - index) * (self.rows[index + 1] - row)
        if not self.securing and self.close_tick - 51 <= self.phase <= self.close_tick + 5:
            self._seat(frame, row)
        row[:robot.n] += self.arm_bias
        row[robot.n:] += self.finger_bias + self.correction
        if self.phase >= self.close_tick:
            p, rotation, _ = robot.fk(frame.q_rad[None, :robot.n])[robot.palm]
            if self.peak_m is None:
                self.up = rotation[0, 2]
            level = float(np.median((points - p[0]) @ (rotation[0] @ self.up)))
            self.peak_m = level if self.peak_m is None else max(self.peak_m, level)
            drop = np.clip((self.peak_m - level - .003) / .009, 0., 1.)
            lag = (row[robot.n:] - frame.q_rad[robot.n:]) * np.sign(self.stroke)
            preload = .11 if self.thin_contact else .09 if self.low_grasp else .065
            desired = np.clip(self.stroke * (preload + .24 * drop), -.125, .125) * np.clip((.18 - lag) / .12, 0., 1.)
            self.extra_rad += np.clip(desired - self.extra_rad, -.004, .004)
            row[robot.n:] += self.extra_rad
        else:
            self.peak_m = None
            self.extra_rad.fill(0.)
        if self.hold_reason is None and self.phase >= self.close_tick - 16:
            self._regulate(frame, row)
        # INVARIANT: Tracking error bounds the displacement that the servo can accumulate against a stop.
        error_limit = np.r_[np.full(robot.n, .145), np.full(12, .205)]
        row = np.clip(row, frame.q_rad - error_limit, frame.q_rad + error_limit)
        step = robot.rates / 120.
        row = np.clip(row, self.previous_rad - step, self.previous_rad + step)
        row = np.clip(row, *robot.limits.T)
        self.previous_rad = row.copy()
        return row

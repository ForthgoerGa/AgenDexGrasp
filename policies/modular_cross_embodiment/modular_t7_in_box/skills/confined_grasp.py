"""Top entry grasp synthesis in the target's horizontal support frame."""

import time
from dataclasses import replace
from itertools import product

import numpy as np
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    batch_grasp_sweep,
    check_pose_clearance,
    compute_bounds,
    euler_xyz_to_matrix,
    forward_kinematics,
    hand_collision_spheres,
    hand_kinematic_frame,
    inverse_kinematics,
    kinematic_tree_from_embodiment,
    swept_clearance_profile,
    transform_points,
)

from ._motion import path

SOLVER_ERRORS = (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError, KeyError)


class Deadline(ValueError):
    pass


class Geometry:
    def __init__(self, spec, state, debug, cpu_deadline):
        self.cpu_deadline = cpu_deadline
        self.templates = {}
        self.lateral_fits = {}
        self.shapes = {}
        self.shallow = False
        self.avoid_rotation = None
        self.tried = []
        self.alternate = False
        self.debug = debug
        self.reported = set()
        self.failed_ik = None
        (body,) = spec.embodiments
        if len(body.fingertip_links) < 2:
            raise ValueError("insufficient fingers")
        self.robot = state.robot_id
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body)
        self.chain = arm_hand_chain_from_embodiment(body)
        names = self.chain.joint_names
        self.order = [names.index(n) for n in self.tree.active_joint_names]
        self.body_order = [names.index(n) for n in body.joint_names]
        self.fixtures = spec.fixtures
        self.out = [names.index(n) for n in spec.joint_names]
        self.home = np.array([state.positions_rad[state.joint_names.index(n)] for n in names])
        self.limits = np.array(spec.joint_limits_rad)[np.argsort(self.out)]
        self.home = np.clip(self.home, *self.limits.T)
        self.split = self.chain.arm_dof
        self.arm = self.home[: self.split]
        if not self.arm.size or not self.home[self.split:].size:
            raise ValueError("missing arm or hand actuation")
        caps = np.full(len(names), 2.4)
        caps[:self.split] = 1.85
        rated = np.asarray(self.tree.joint_velocity_limits_rad_s, float)[np.argsort(self.order)]
        self.speed = np.minimum(caps, np.where(rated > 0.0, rated, caps))
        self.bounds = self.limits[self.split :].T
        self.neutral = np.clip(np.zeros_like(self.bounds[0]), *self.bounds)
        lo, hi = self.bounds
        self.flex = np.where(abs(lo) > hi, lo, hi)
        self.flex = np.where(abs(hi + lo) < 0.15 * (hi - lo), self.neutral, self.flex)
        frame = hand_kinematic_frame(
            self.tree, body.palm_link, body.fingertip_links, self.neutral, 0.48 * self.flex
        )
        self.basis = frame["canonical_to_palm_rot"]
        tips = np.array(list(frame["fingertip_open_palm_m"].values())) @ self.basis.T
        # The most separated ray opposes the cluster of near-parallel rays.
        self.opponent = np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1))
        self.primary = self.opponent
        self.side = -np.ones(len(tips))
        self.side[self.opponent] = 1.0
        # The helper's nominal +Z may be transverse to the extended digits.
        # In that case construct the basis from extension and observed flexion.
        row = self.side < 0
        extended = tips[row].mean(0)
        if extended[2] < 0.55 * np.linalg.norm(extended):
            closed = np.array(list(frame["fingertip_closed_palm_m"].values())) @ self.basis.T
            distal = extended / max(1e-6, np.linalg.norm(extended))
            curl = (closed - tips)[row].mean(0)
            curl -= distal * (curl @ distal)
            if np.linalg.norm(curl) > 1e-5 and np.linalg.norm(extended) > 1e-5:
                curl /= np.linalg.norm(curl)
                axes = np.stack([curl, np.cross(distal, curl), distal])
                self.basis = axes @ self.basis
                tips = tips @ axes.T
        self.lateral = tips[:, 1].copy()
        self.lateral[self.opponent] = np.median(self.lateral[self.side < 0])
        self.center_y = self.lateral[self.opponent]
        parents = {j.child: j.parent for j in body.kinematic_joints}
        frames = self.frames(self.home)
        self.bases = []
        for tip in body.fingertip_links:
            base = parents[tip]
            while (
                base != body.palm_link
                and np.linalg.norm(frames[base][:3, 3] - frames[tip][:3, 3]) < 0.008
            ):
                base = parents[base]
            self.bases.append(base)
        # Record every actuator on each ray, including coupled joints.
        joints = {j.child: j for j in body.kinematic_joints}
        drivers = {j.name: j for j in body.kinematic_joints}
        self.rays = []
        gains = []
        for i, tip in enumerate(body.fingertip_links):
            link = tip
            while link != body.palm_link:
                j = joints[link]
                if j.joint_type != "fixed":
                    driver, gain = j, 1.0
                    visited = set()
                    while driver.mimic_joint:
                        if driver.name in visited:
                            raise ValueError("cyclic mimic path")
                        visited.add(driver.name)
                        gain *= driver.mimic_multiplier
                        driver = drivers[driver.mimic_joint]
                    col = self.chain.hand_joint_names.index(driver.name)
                    self.rays.append((i, col, j))
                    gains.append(gain)
                link = j.parent
        if not self.rays or not self.neutral.size:
            raise ValueError("no actuated finger rays")
        self.ray_ids = np.array([i for i, _, _ in self.rays], int)
        self.cols = np.array([k for _, k, _ in self.rays], int)
        self.axes = np.array([j.axis for _, _, j in self.rays], float)
        self.axes /= np.maximum(1e-9, np.linalg.norm(self.axes, axis=1, keepdims=True))
        self.axes *= np.asarray(gains)[:, None]
        self.sliding = np.array([j.joint_type == "prismatic" for _, _, j in self.rays])
        links, offsets, radii = zip(*body.link_collision_spheres)
        self.links = tuple(dict.fromkeys(links))
        self.ids = np.array([self.links.index(n) for n in links])
        self.offsets = np.column_stack((offsets, np.ones(len(links))))
        self.radii = np.array(radii)
        # Ignore only the pedestal spheres already embedded in the table at home.
        self.table = spec.table_height_m
        xyz, rad = self.spheres(self.home)
        self.home_gap = check_pose_clearance(
            body, self.home[self.body_order], table_height_m=self.table, fixtures=self.fixtures
        )
        self.clear_at_home = xyz[:, 2] - rad > self.table + 0.001
        # Keep full arm and palm sphere envelopes. The digit envelopes
        # circumscribe long segments, so also test the swept centerlines.
        digits = {j.child for _, _, j in self.rays}
        for edge in body.kinematic_joints:
            parent = edge.parent
            while parent in parents and parent != body.palm_link and parent not in digits:
                parent = parents[parent]
            if parent in digits:
                digits.add(edge.child)
        self.digits = np.array([n in digits for n in links])
        extension = []
        for tip, base in zip(body.fingertip_links, self.bases):
            direction = frames[tip][:3, 3] - frames[base][:3, 3]
            direction /= max(1.0e-6, np.linalg.norm(direction))
            for j, n in enumerate(links):
                if n == base:
                    extension.append(rad[j] + (xyz[j] - frames[tip][:3, 3]) @ direction)
        self.tip_allowance = np.clip(np.median(extension) if extension else 0.005, 0.002, 0.011)
        # A terminal frame can be the joint at the root of the last
        # phalanx. Estimate its working pad from the distal collision
        # envelope. Keep an explicit endpoint frame at its supplied origin.
        self.pad_offsets = np.zeros((len(tips), 3))
        for i, tip in enumerate(body.fingertip_links):
            samples = [np.asarray(v) for link, v, _ in body.link_collision_spheres if link == tip]
            if not samples:
                continue
            # Project in the terminal link's frame. Collision centers behind
            # an endpoint describe the pad itself. Extrapolating them would
            # reverse the distal tangent and the closure Jacobian.
            tip_frame = frames[tip]
            ray = tip_frame[:3, :3].T @ (tip_frame[:3, 3] - frames[self.bases[i]][:3, 3])
            ray /= max(1.e-6, np.linalg.norm(ray))
            offset = max(samples, key=lambda v: v @ ray)
            length = np.linalg.norm(offset)
            if offset @ ray > max(0.006, 0.65 * length):
                self.pad_offsets[i] = offset * (2.0 - 0.006 / length)
        self.extended_pads = np.linalg.norm(self.pad_offsets, axis=1) > 0.
        # Check moving arm and palm separately so a finger envelope cannot
        # mask a collision at the wrist. Retain the complete kinematic tree.
        arm_geometry = replace(
            body,
            link_collision_spheres=tuple(
                sphere
                for sphere, keep in zip(
                    body.link_collision_spheres, self.clear_at_home & ~self.digits
                )
                if keep
            ),
        )

        # Model the articulated finger segments with the same samples as
        # hand_collision_spheres. Segment origins live in their parent links.
        segments = [(body.palm_link, (0.0, 0.0, 0.0), 0.028)]
        for tip, offset in zip(body.fingertip_links, self.pad_offsets):
            if np.any(offset):
                for alpha in (0.5, 1.0):
                    segments.append((tip, tuple(alpha * offset), 0.010))
        for edge in body.kinematic_joints:
            parent = edge.parent
            while parent in parents and parent != body.palm_link:
                parent = parents[parent]
            if parent != body.palm_link:
                continue
            offset = np.asarray(edge.origin_xyz_m)
            length = np.linalg.norm(offset)
            if length < 0.0001:
                continue
            radius = 0.021 if edge.parent == body.palm_link and length < 0.04 else 0.010
            for alpha in (0.35, 0.70, 1.0):
                segments.append((edge.parent, tuple(alpha * offset), radius))
        self.moving_geometry = replace(
            body,
            link_collision_spheres=(arm_geometry.link_collision_spheres + tuple(segments)),
        )

    def measured(self, state):
        values = dict(zip(state.joint_names, state.positions_rad))
        q = np.array([values[name] for name in self.chain.joint_names])
        if not np.isfinite(q).all():
            raise ValueError("invalid joint observation")
        return np.clip(q, *self.limits.T)

    def restart(self, state, previous):
        # Only the start pose and scene-dependent choices change. The palm
        # geometry, joint indexing, templates and absolute deadline stay valid.
        self.home = self.measured(state)
        self.arm = self.home[:self.split]
        self.opponent = self.primary
        self.side.fill(-1.)
        self.side[self.opponent] = 1.
        self.shallow = False
        self.avoid_rotation = previous
        self.tried.append(previous)
        self.alternate = False
        self.reported.clear()

    def check_cpu(self) -> None:
        if (time.process_time() >= self.cpu_deadline
                or time.monotonic() + 4.0 >= getattr(self, "wall_deadline", np.inf)):
            if self.debug:
                self.debug("route", False, "planning cpu budget",
                           dict(remaining_steps=int(self.remaining), templates=len(self.templates)))
            raise Deadline("planning cpu budget")

    def rejection(self, reason, q, p, r, gap, remaining):
        # One sample per failure mode keeps the dev log bounded even when
        # the same obstruction eliminates many adjacent wrist angles.
        if self.debug is None or reason in self.reported:
            return
        self.reported.add(reason)
        actual, rotation = forward_kinematics(self.chain, q)
        self.debug(
            "route",
            False,
            reason,
            {
                "ik_residual_mm": float(1000 * np.linalg.norm(actual - p)),
                "rotation_residual": float(np.linalg.norm(rotation - r)),
                "clearance_mm": float(1000 * gap),
                "remaining_steps": int(remaining),
            },
        )

    def frames(self, q):
        return self.tree.link_transforms(q[self.order], self.body.base_pose_world)

    def spheres(self, q):
        frames = self.frames(q)
        mats = np.array([frames[n][:3] for n in self.links])
        return np.einsum("ijk,ik->ij", mats[self.ids], self.offsets), self.radii

    def pads(self, hand, rot):
        f = self.frames(np.concatenate((self.arm, hand)))
        palm = f[self.body.palm_link]
        tips = np.array([f[t][:3, 3] for t in self.body.fingertip_links])
        bases = np.array([f[t][:3, 3] for t in self.bases])
        if self.extended_pads.any():
            bases[self.extended_pads] = tips[self.extended_pads]
            for i in np.flatnonzero(self.extended_pads):
                tips[i] += f[self.body.fingertip_links[i]][:3, :3] @ self.pad_offsets[i]
        transform = palm[:3, :3] @ rot.T
        direction = (tips - bases) @ transform
        direction /= np.maximum(1e-6, np.linalg.norm(direction, axis=1, keepdims=True))
        points = (tips - palm[:3, 3]) @ transform
        # Jacobian of each endpoint and its unit tangent in the pinch frame.
        pivots = np.array([f[j.child] for _, _, j in self.rays])
        axes = np.einsum("ijk,ik->ij", pivots[:, :3, :3], self.axes)
        delta = np.cross(axes, tips[self.ray_ids] - pivots[:, :3, 3])
        delta[self.sliding] = axes[self.sliding]
        tangent = np.cross(axes @ transform, direction[self.ray_ids])
        tangent[self.sliding] = 0.0
        dp = np.zeros((len(tips), len(hand), 3))
        dt = np.zeros_like(dp)
        np.add.at(dp, (self.ray_ids, self.cols), delta @ transform)
        np.add.at(dt, (self.ray_ids, self.cols), tangent)
        return points, direction, dp, dt

    def pinch(self, width, lateral):
        # Fit tip positions and distal tangents jointly with wrist pitch. The
        # local axes are pinch, finger spread and downward penetration.
        span = width / 2 + 0.006
        desired = self.lateral.copy()
        desired[self.opponent] += lateral

        def orient(angle):
            return euler_xyz_to_matrix(0.0, -angle, 0.0) @ self.basis

        initial = 0.43 * self.flex
        curl = np.where(self.side < 0, 0.09, 0.39)

        def residual(x):
            h, pitch, u, depth = x[:-3], *x[-3:]
            tips, axes, dp, dt = self.pads(h, orient(pitch))
            err = np.r_[
                tips[:, 0] - u - self.side * span,
                0.55 * (tips[:, 2] - depth),
                0.7 * (tips[:, 1] - desired),
                0.026 * (axes[:, 0] + curl * self.side),
                0.018 * (axes[:, 2] - 0.96),
                0.005 * (h - initial),
                0.004 * (pitch - 0.85),
            ]
            jac = np.zeros((len(err), len(x)))
            jac[:-1, :-3] = np.vstack(
                (
                    dp[:, :, 0],
                    0.55 * dp[:, :, 2],
                    0.7 * dp[:, :, 1],
                    0.026 * dt[:, :, 0],
                    0.018 * dt[:, :, 2],
                    0.005 * np.eye(len(h)),
                )
            )
            m = len(tips)
            jac[: 5 * m, -3] = np.r_[
                -tips[:, 2], 0.55 * tips[:, 0], np.zeros(m), -0.026 * axes[:, 2], 0.018 * axes[:, 0]
            ]
            jac[:m, -2] = -1.0
            jac[m : 2 * m, -1] = -0.55
            jac[-1, -3] = 0.004
            return err, jac

        x = np.r_[initial, 0.9, -0.035, 0.14]
        bounds = np.column_stack((self.bounds, [[-0.1, -0.25, 0.02], [1.6, 0.25, 0.35]]))
        x = _fit(residual, x, bounds, 13)
        return orient(x[-3]), x[:-3]


def _fit(residual, x, bounds, iterations):
    for _ in range(iterations):
        err, jac = residual(x)
        step = np.linalg.solve(jac.T @ jac + 2e-5 * np.eye(len(x)), -jac.T @ err)
        trial = np.clip(x + step / max(1.0, np.max(abs(step)) / 0.35), *bounds)
        if np.max(abs(trial - x)) < 1e-5:
            break
        x = trial
    return x


class Obstacles:
    """Box fixtures and convex horizontal projections of movable clutter."""

    def __init__(self, boxes, others, *, sloped=False):
        self.lo, self.hi = boxes.transpose(1, 0, 2)[:, :, None, :]
        yaw = np.linspace(0.0, 2 * np.pi, 20, endpoint=False)
        self.normals = np.array([np.cos(yaw), np.sin(yaw)])
        points = [_vertices(obj) for obj in others]
        self.support = np.array([(p[:, :2] @ self.normals).max(axis=0) for p in points])
        self.ceiling = np.array([p[:, 2].max() for p in points])
        self.slopes = None
        if sloped:
            # Tighten the upper corners of the projection in confined gaps.
            self.slopes = np.vstack((self.normals, np.ones_like(yaw))) / np.sqrt(2.0)
            self.tops = np.array([(p @ self.slopes).max(axis=0) for p in points])

    def gaps(self, xyz, radii, signed=False):
        wall = np.linalg.norm(xyz - np.clip(xyz, self.lo, self.hi), axis=-1).min(axis=0)
        if len(self.support):
            planar = (xyz[:, :2] @ self.normals - self.support[:, None]).max(axis=-1)
            above = xyz[:, 2] - self.ceiling[:, None]
            clutter = np.hypot(np.maximum(0.0, planar), np.maximum(0.0, above))
            if signed:
                clutter += np.minimum(0.0, np.maximum(planar, above))
            if self.slopes is not None:
                slope = (xyz @ self.slopes - self.tops[:, None]).max(axis=-1)
                clutter = np.maximum(clutter, slope)
            wall = np.minimum(wall, clutter.min(axis=0))
        return wall - radii


def _solve(model, seed, pos, rot):
    q = inverse_kinematics(
        model.chain,
        seed,
        pos,
        rot,
        max_iters=30,
        damping=0.018,
        joint_limits_rad=model.limits[: model.split],
    )
    p, r = forward_kinematics(model.chain, q)
    error = np.linalg.norm(p - pos) + 0.2 * np.linalg.norm(r - rot)
    if not np.isfinite(error) or error > 0.001:
        model.failed_ik = (q, pos, rot)
        raise ValueError("unreachable palm pose")
    return q


def _vertices(obj):
    verts = obj.vertices_local_m
    if verts is None or not len(verts):
        verts = np.array(list(product((-0.5, 0.5), repeat=3))) * obj.bbox_extents_m
    return transform_points(verts, obj.pose_world)


class _ContactSurface:
    """Support planes for a vertical approach to the observed convex hull."""

    def __init__(self, points):
        az = np.arange(0.0, 2 * np.pi, np.pi / 24)
        slopes = np.linspace(0.0, np.pi / 2, 9)
        self.normals = np.vstack(
            [
                np.column_stack(
                    (np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.full_like(az, np.sin(e)))
                )
                for e in slopes
            ]
        ).T
        self.support = (points @ self.normals).max(axis=0)

    def distances(self, points):
        return np.max(points @ self.normals - self.support, axis=-1)


def cavity(spec):
    bounds = np.array([compute_bounds(f) for f in spec.fixtures])
    floor = max(spec.table_height_m, bounds[:, 1, 2].min())
    sides = bounds[bounds[:, 1, 2] > floor + 0.001]
    lower, upper = [], []
    for axis in range(2):
        pair = sides[np.argsort(np.diff(sides[:, :, axis], axis=1).ravel())[:2]]
        lower.append(pair[:, 1, axis].min())
        upper.append(pair[:, 0, axis].max())
    return np.array(lower), np.array(upper), floor, sides[:, 1, 2].max(), sides


def shape(m, width, lateral, roll, opening, lean=0.0):
    key = (width, lateral)
    if key not in m.shapes:
        m.shapes[key] = m.pinch(width, lateral)
    rot, ref = m.shapes[key]
    rot = euler_xyz_to_matrix(roll, 0.0, 0.0) @ euler_xyz_to_matrix(0.0, lean, 0.0) @ rot
    row = m.side < 0
    opp = m.opponent
    y = m.lateral.copy() - m.center_y - lateral
    y[opp] = 0.0
    wanted = np.column_stack((m.side * width / 2, y, np.minimum(0.0, y * np.sin(roll))))
    count = len(y)
    weight = np.tile([1.0, 0.28, 0.78], (count, 1))
    weight[opp] = [1.6, 1.0, 1.4]
    trans = np.tile(np.eye(3), (count, 1))
    bounds = np.column_stack((m.bounds, [[-0.26] * 3, [0.26] * 3]))

    def fit(h, pos, space, prior):
        desired = wanted.copy()
        desired[:, 0] += space * m.side
        penalty = np.r_[np.full(len(ref), 0.009), np.full(3, prior)]
        initial = np.r_[h, pos]

        def error(x):
            pts, dirs, dp, dt = m.pads(x[:-3], rot)
            e = (pts + x[-3:] - desired) * weight
            deriv = dp.transpose(0, 2, 1).reshape(-1, len(h))
            mat = np.column_stack((deriv, trans)) * weight.reshape(-1, 1)
            return np.r_[e.ravel(), penalty * (x - initial)], np.vstack((mat, np.diag(penalty)))

        v = _fit(error, initial, bounds, 9)
        q, p = v[:-3], v[-3:]
        pts = m.pads(q, rot)[0] + p
        return q, p, pts

    start = m.pads(ref, rot)[0]
    center = np.array(
        [0.5 * (start[opp, 0] + np.median(start[row, 0])), start[opp, 1], start[opp, 2]]
    )
    touch, p, _ = fit(ref, -center, 0.005, 0.08)
    opened = fit(touch, p, opening, 0.42)
    compression = np.clip(0.24 * width, 0.0075, 0.012)
    compression += 0.25 * max(0.0, m.tip_allowance - 0.003)
    closed = fit(touch, p, -compression, 0.42)
    if m.precision:
        # Keep the isolated pad and its nearest rays. Fold idle rays high
        # enough to avoid engaging adjacent objects during closure.
        dist = np.where(row, abs(y), np.inf)
        active = dist < 0.015
        active[dist.argmin()] = True
        active[opp] = True
        idle = np.ones_like(ref, dtype=bool)
        idle[m.cols[active[m.ray_ids]]] = False

        def fold(pose):
            q, p, _ = pose
            # Fraction of the joint excursion reserved for curling idle rays.
            folded = m.neutral + (0.72 if m.packed else 0.885) * (m.flex - m.neutral)
            q[idle] = folded[idle]
            return q, p, m.pads(q, rot)[0] + p

        opened = fold(opened)
        closed = fold(closed)
        touch[idle] = opened[0][idle]
    balls = []
    for q, origin, pts in (opened, closed):
        xyz, r = hand_collision_spheres(m.tree, q, palm_link=m.body.palm_link)
        balls.append((xyz @ rot.T + origin, r))
        if m.extended_pads.any():
            pads = pts[m.extended_pads]
            balls.append((pads, np.full(len(pads), 0.010)))
    return (
        rot,
        opened,
        closed,
        touch,
        np.vstack([a for a, b in balls]),
        np.hstack([b for a, b in balls]),
    )


def occupied_section(points, along, across, depth):
    u, v = points @ along, points @ across
    span = np.ptp(u)
    best = None
    for x in np.linspace(u.min() + 0.14 * span, u.max() - 0.14 * span, 11):
        mask = (abs(u - x) <= 0.014) & (points[:, 2] >= depth - 0.012)
        if not mask.any():
            continue
        width = np.ptp(v[mask])
        height = np.ptp(points[mask, 2])
        score = width + 0.38 * height - 0.25 * abs(x - u.mean())
        if width > 0.008 and (best is None or score > best[0]):
            best = score, x * along + 0.5 * (v[mask].min() + v[mask].max()) * across
    return None if best is None else best[1]


def proposals(m, target, blockers, confined=False):
    pts = _vertices(target)
    low, high = pts.min(0), pts.max(0)
    height = high[2] - m.floor

    if height < 0.032 and len(pts) > 1:
        # A dense end separated by a long, sparsely sampled shaft offers
        # more material than the midpoint of the enclosing box.
        centered = pts[:, :2] - pts[:, :2].mean(0)
        axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        coordinate = centered @ axis
        local = abs(coordinate - np.median(coordinate)) < 0.028
        if np.mean(local) > 0.72 and np.ptp(coordinate) > 0.07:
            pts = pts[local]
    m.material = pts
    surface = _ContactSurface(pts)
    row = m.side < 0
    opp = m.opponent
    # Trim support planes at the depth reachable by the pads.
    z = m.floor + np.clip(0.18 * height, 0.004, 0.015) + max(0.0, m.tip_allowance - 0.003)
    z = max(z, high[2] - 0.046)
    if confined:
        z = max(z, high[2] - (0.038 if m.crowded else 0.034))
    if m.crowded:
        z += max(0.0, 0.006 - m.tip_allowance) * 0.55
        if height > 0.095:
            z = max(z, high[2] - 0.028)
    if m.shallow:
        z = max(z, high[2] - 0.016)

    z = min(z, high[2] - 0.004)
    az = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    axes = np.array([np.cos(az), np.sin(az), np.zeros_like(az)]).T
    slopes = np.array([0.0, 0.15, 0.35, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0])

    def project(z):
        b = pts @ axes.T
        return np.max(b[:, :, None] + (pts[:, 2, None, None] - z) * slopes, axis=0).min(axis=1)

    hi = project(z)
    lo = -np.roll(hi, len(az) // 2)
    width = hi - lo
    size0 = width.min()
    m.short = size0
    m.oblong = width.max() > 1.85 * size0
    m.corner = np.all(np.minimum(low[:2] - m.lo, m.hi - high[:2]) < 0.019)
    m.exposed = m.corner and height > 0.08
    m.thin = height < 0.032
    m.slot = height < 0.053 and m.oblong
    m.wall_distance = np.min(np.minimum(low[:2] - m.lo, m.hi - high[:2]))
    nearby = 0
    for obstacle in blockers:
        vertices = _vertices(obstacle)
        distance = np.maximum(low - vertices.max(0), vertices.min(0) - high)
        nearby += int(np.linalg.norm(np.maximum(distance, 0.0)) < 0.022)
    # Use the full projected height to distinguish flat stock from objects
    # resting on a tilted or curved face.
    bounds = np.array(list(product((-0.5, 0.5), repeat=3))) * target.bbox_extents_m
    vertical_span = np.ptp(transform_points(bounds, target.pose_world)[:, 2])
    m.packed = m.corner and nearby >= 2 and max(height, vertical_span) < 0.046
    m.precision = m.thin or m.shallow or m.packed or (m.oblong and m.corner and not m.crowded)

    m.target_center = (low + high) / 2
    if confined and m.packed and z < high[2] - 0.024:
        z = high[2] - 0.024
        hi = project(z)
        lo = -np.roll(hi, len(az) // 2)
        width = hi - lo
        size0 = width.min()
    # Use actual occupied sections along the long axis. A convex hull
    # can bridge an empty waist or the tip of a tapered object.
    long_axis = np.cross(axes[width.argmin()], [0., 0., 1.])
    length = pts @ long_axis
    section = None
    if m.oblong and np.ptp(length) > 0.04:
        section = occupied_section(pts, long_axis, axes[width.argmin()], z)
    obs = Obstacles(m.walls, blockers, sloped=True)
    templates = m.templates
    margin = -0.004 if confined else 0.0
    choices = []
    for i in np.argsort(width):
        m.check_cpu()
        # Leave time to fit a route to the best samples already available.
        if choices and time.process_time() > m.cpu_deadline - 2.0:
            break
        w = width[i]
        # For narrow rods an oblique pinch easily runs off the short face.
        if m.thin and m.oblong and w > max(size0 + 0.018, 0.032):
            continue
        if m.crowded:
            if w > 0.109:
                continue
        elif (w > max(size0 + 0.027, 0.048) and height > 0.018) or w > 0.119:
            continue
        frame = np.column_stack((axes[i], np.cross([0.0, 0.0, -1.0], axes[i]), [0.0, 0.0, -1.0]))
        u, v, d = (pts @ frame).T
        pmin, pmax = lo[i], hi[i]
        support = pts[:, 2] > z - 0.006
        a = v[(u >= pmax - 0.005) & support]
        b = v[(u <= pmin + 0.005) & support]
        if not len(a):
            a = v[u >= pmax - 0.005]
        if not len(b):
            b = v[u <= pmin + 0.005]
        if not len(a) or not len(b):
            continue
        near = max(a.min(), b.min())
        far = min(a.max(), b.max())
        mismatch = max(0.0, near - far)
        midpoint = (v.min() + v.max()) / 2
        preferred = np.clip((near + far) / 2, midpoint - 0.021, midpoint + 0.021)
        cy = np.array(
            [
                preferred,
                midpoint,
                preferred - 0.013,
                preferred + 0.013,
                midpoint - 0.028,
                midpoint + 0.028,
            ]
        )
        if m.precision:
            cy = np.r_[cy, midpoint + np.ptp(v) * np.array([-0.40, 0.40])]
        if section is not None:
            cy = np.r_[cy, section @ frame[:, 1]]
        spread = np.array([0.0, 0.004, -0.004])
        centers = (
            np.column_stack(
                (
                    np.tile((pmin + pmax) / 2 + spread, len(cy)),
                    np.repeat(cy, len(spread)),
                    np.full(len(cy) * len(spread), -z),
                )
            )
            @ frame.T
        )
        size = np.clip(round(w / 0.006) * 0.006, 0.012 if m.thin else 0.024, 0.114)
        if confined:
            modes = (
                (0.031, -0.34, 0.009, 0.30),
                (0.031, -0.53, 0.007, 0.20),
                (0.022, -0.29, 0.011, 0.23),
                (0.029, -0.43, 0.005, 0.36),
                (0.019, -0.12, 0.012, 0.31),
                (0.032, -0.3, 0.009, 0.05),
                (-0.020, 0.27, 0.012, 0.22),
                (0.029, 0.0, 0.011, 0.18),
                (0.036, -0.32, 0.003, 0.24),
                (0.039, -0.48, 0.002, 0.35),
                (0.033, -0.53, 0.004, 0.40),
                (0.033, -0.47, 0.005, 0.5),
                (0.03, -0.58, 0.01, 0.24),
                (-0.025, 0.45, 0.010, 0.29),
                (0.018, 0.29, 0.014, 0.22),
                (0.0, 0.15, 0.012, 0.17),
                (0.027, 0.08, 0.014, 0.34),
                (0.028, -0.18, 0.014, 0.47),
                (-0.022, 0.20, 0.008, 0.05),
            )
        else:
            modes = (
                (0.020, 0.0, 0.020, 0.0),
                (0.031, 0.24, 0.018, 0.0),
                (0.0, 0.0, 0.019, 0.0),
                (-0.018, 0.0, 0.018, 0.0),
                (0.03, -0.22, 0.018, 0.0),
                (0.023, -0.15, 0.021, 0.16),
            )
        if confined and m.corner:
            modes += (
                (0.024, 0.16, 0.009, -0.12),
                (-0.024, 0.28, 0.007, 0.08),
                (0.03, -0.06, 0.013, 0.39),
            )
        if m.precision:
            modes = (
                (0.031, 0.04, 0.017, 0.02),
                (0.022, 0.08, 0.017, 0.0),
                (0.013, 0.20, 0.017, 0.12),
                (0.031, -0.22, 0.016, 0.24),
                (0.030, 0.30, 0.016, 0.26),
                (0.021, -0.15, 0.017, 0.12),
            )
            if confined:
                modes += (
                    (0.034, -0.38, 0.009, 0.25),
                    (0.029, -0.38, 0.006, 0.36),
                    (0.030, 0.12, 0.012, 0.39),
                    (0.033, -0.03, 0.008, 0.16),
                    (0.013, -0.1, 0.009, 0.35),
                    (0.037, -0.24, 0.004, 0.34),
                    (0.016, 0.32, 0.009, 0.2),
                    (0.03, 0.29, 0.009, -0.06),
                )
        if confined and m.packed:
            modes = (
                (0.030, -0.34, 0.009, 0.33),
                (0.030, -0.53, 0.008, 0.26),
                (0.033, -0.35, 0.004, 0.49),
                (0.026, -0.08, 0.009, 0.38),
                (0.025, -0.16, 0.008, 0.54),
                (0.028, -0.32, 0.006, 0.58),
                (0.031, -0.48, 0.004, 0.52),
                (-0.025, 0.36, 0.006, 0.29),
                (0.015, -0.48, 0.011, 0.40),
                (0.034, -0.38, 0.004, 0.65),
                (0.01, 0.19, 0.006, 0.46),
                (0.03, 0.21, 0.007, -0.18),
            )
        if m.crowded and not confined:
            modes += (
                (0.032, -0.32, 0.011, 0.20),
                (0.018, 0.21, 0.012, 0.15),
                (0.031, -0.1, 0.012, 0.04),
            )
        if m.shallow:
            # Last admissible approach to an upper edge. Use narrower entry
            # apertures and pitch the wrist further into the opening.
            modes = (
                (0.033, -0.43, 0.004, 0.52),
                (0.027, -0.28, 0.006, 0.61),
                (0.018, -0.13, 0.006, 0.53),
                (0.031, 0.12, 0.008, 0.40),
                (0.032, -0.52, 0.004, 0.42),
                (-0.022, 0.25, 0.006, 0.35),
            )
        nominal = centers
        for lat, roll, space, lean in modes:
            m.check_cpu()
            centers = nominal.copy()
            key = (bool(m.precision), bool(m.packed), size, lat, roll, space, lean)
            if key not in templates:
                try:
                    templates[key] = shape(m, size, lat, roll, space, lean)
                except SOLVER_ERRORS:
                    templates[key] = None
            if templates[key] is None:
                continue
            rot, op, cl, touch, xyz, rad = templates[key]
            world = xyz @ frame.T
            adjusted = templates[key]
            lower = world[:, 2] + centers[0, 2] - rad < m.rim + 0.004
            if lower.any():
                wall_lo = (world[lower, :2] - rad[lower, None]).min(0)
                wall_hi = (world[lower, :2] + rad[lower, None]).max(0)
                if confined:
                    mid = len(world) // 2

                    # Opening and opposed contact have different feasible translations.
                    # Bring the palm back toward the target as the aperture narrows.
                    def limits(section):
                        keep = lower[section]
                        if not keep.any():
                            return np.full(2, -np.inf), np.full(2, np.inf)
                        xy = world[section, :2][keep]
                        radius = rad[section][keep, None]
                        return m.lo + (margin + 0.0006) - (xy - radius).min(0), m.hi - (margin + 0.0006) - (
                            xy + radius
                        ).max(0)

                    lo_o, hi_o = limits(slice(None, mid))
                    lo_c, hi_c = limits(slice(mid, None))
                    if np.any(lo_o > hi_o) or np.any(lo_c > hi_c):
                        continue
                    centers[:, :2] = np.clip(centers[:, :2], lo_o, hi_o)
                    goal_xy = np.clip(nominal[:, :2], lo_c, hi_c)
                    delta = goal_xy - centers[:, :2]
                    delta *= np.minimum(
                        1.0, 0.012 / np.maximum(0.001, np.linalg.norm(delta, axis=1))
                    )[:, None]
                    gap_end = (
                        np.minimum(
                            centers[:, :2] + delta - lo_c, hi_c - centers[:, :2] - delta
                        ).min(1)
                        + (margin + 0.0006)
                    )
                    wall_lo = m.lo + (margin + 0.0006) - lo_o
                    wall_hi = m.hi - (margin + 0.0006) - hi_o
                gap = np.minimum(
                    centers[:, :2] + wall_lo - m.lo, m.hi - centers[:, :2] - wall_hi
                ).min(axis=1)
                if confined:
                    gap = np.minimum(gap, gap_end)
            else:
                gap = np.ones(len(centers))
                delta = np.zeros((len(centers), 2))
            ids = np.flatnonzero(
                (gap >= margin) & (np.linalg.norm(centers - nominal, axis=1) < 0.032)
            )
            if not len(ids):
                continue
            shifts = centers[ids, None]
            entry = shifts + op[2] @ frame.T
            end = shifts + cl[2] @ frame.T
            if confined:
                end[:, :, :2] += delta[ids, None]
            ds = surface.distances(entry)
            goal = surface.distances(end)
            miss = np.maximum(goal[:, opp], goal[:, row].min(axis=1))
            e = ds.min(axis=1)
            balance = np.abs(goal[:, opp] - goal[:, row].min(1))
            cost = (
                0.55 * w
                + 0.50 * mismatch
                + 0.34 * abs(np.repeat(cy, 3)[ids] - midpoint)
                + 5.0 * np.maximum(0.012 - e, 0.0)
                + 3.5 * np.maximum(0.004 - gap[ids], 0.0)
                + 5 * np.maximum(0.0, miss + 0.006)
                + 0.65 * np.maximum(0.0, -0.014 - goal.min(1))
                + 0.9 * balance
                + 0.005 * abs(roll)
                + 0.001 * abs(lat - 0.019) / 0.02
            )
            # Rank by actual opposing pad gaps at entry. A folded idle
            # digit above the mesh must not substitute for an active ray.
            pair = np.where(row, goal, np.inf).argmin(axis=1)
            entry_pair = np.minimum(ds[:, opp], ds[np.arange(len(ids)), pair])
            cost += 4.0 * np.maximum(0.0, max(0.007, m.tip_allowance + 0.003) - entry_pair)
            if m.thin and m.oblong:
                across = end[:, opp] - end[np.arange(len(ids)), pair]
                cost += 3.2 * np.abs(across @ frame[:, 1])
                cost += 4.0 * np.maximum(0., 0.003 - across @ frame[:, 0])
            if m.thin:
                cost += 1.6 * abs(np.repeat(cy, 3)[ids] - midpoint)
                cost += 1.25 * w
            if section is not None:
                cost += 0.34 * np.abs(np.repeat(cy, 3)[ids] - section @ frame[:, 1])
            if m.slot and m.precision and not m.packed:
                top = pts[pts[:, 2] > z - 0.006]
                if len(top):
                    upper = top @ frame
                    uvs = end @ frame
                    dy = np.abs(uvs[:, :, None, 1] - upper[:, 1])
                    dx = np.abs(uvs[:, :, None, 0] - upper[:, 0])
                    nearest = np.hypot(dy, dx).min(2)
                    reach = np.maximum(nearest[:, opp], nearest[:, row].min(1))
                    cost += 2.4 * np.maximum(0.0, reach - 0.013)
            if confined:
                cost += np.linalg.norm(centers[ids] - nominal[ids], axis=1) * 0.22
                cost += np.maximum(0.0, miss - 0.003) * 15.0
            # AABB broad phase followed by sloped support planes for clutter.
            keep = np.argsort(cost)[:5]
            wk = world + shifts[keep]
            gaps = (
                obs.gaps(wk.reshape(-1, 3), np.tile(rad, len(keep)), signed=m.crowded or m.packed)
                .reshape(len(keep), -1)
                .min(1)
            )
            score = cost[keep] + 2.2 * np.maximum(0.002 - gaps, 0.0)
            if m.crowded:
                score = cost[keep] + 5.0 * np.maximum(0.003 - gaps, 0.0)
                score += 0.24 * np.maximum(0.009 - gap[ids[keep]], 0.0)
                score += 0.7 * np.maximum(0.014 - ds[keep].min(axis=1), 0.0)
                if m.exposed:
                    score += 1.8 * np.linalg.norm(end[keep, opp, :2] - m.target_center[:2], axis=1)
                if m.oblong:
                    score += 0.45 * abs(np.repeat(cy, 3)[ids[keep]] - midpoint)
            if m.packed:
                split = len(rad) // 2
                # Score the entire insertion before the hand starts to curl.
                swept = obs.gaps(
                    wk[:, :split].reshape(-1, 3), np.tile(rad[:split], len(keep)), True
                ).reshape(len(keep), -1)
                score += np.maximum(0.0, 0.001 - swept).sum(1) * 0.58
                score += np.maximum(0.0, 0.004 - swept.min(1)) * 2.1
            if confined or (m.slot and m.corner):
                approach_gap = np.minimum(ds[keep, opp], ds[keep][:, row].min(1))
                score += 2.4 * np.maximum(0.010 - approach_gap, 0.0)
                score += 1.5 * np.maximum(0.001 - gaps, 0.0)
            for j in np.argsort(score)[:2]:
                k = keep[j]
                idx = ids[k]
                if confined:
                    local_delta = frame.T @ np.r_[delta[idx], 0.0]
                    adjusted = (
                        rot,
                        op,
                        (cl[0], cl[1] + local_delta, cl[2] + local_delta),
                        touch,
                        xyz,
                        rad,
                    )
                choices.append(
                    (score[j], gap[idx], gaps[j], centers[idx], frame, adjusted, miss[k], e[k])
                )
    if m.avoid_rotation is not None:
        # Rerank before the bounded IK search so nearly identical failed
        # poses cannot occupy every available candidate slot.
        def change_cost(option):
            rotation = option[4] @ option[5][0]
            difference = min(np.linalg.norm(rotation - old) for old in m.tried)
            return option[0] + 0.16 * max(0., 0.85 - difference)
        return sorted(choices, key=change_cost)
    return sorted(choices, key=lambda x: x[0])


def joints(m, choices, target):
    candidates = []
    seed = m.arm
    if m.alternate:
        # Escape singular starts and limits using a seed inside the range.
        seed = 0.4 * m.arm + 0.6 * m.limits[:m.split].mean(axis=1)
        # Interleave lower ranked orientations with the best local fits.
        best = choices[:36]
        tail = choices[36:]
        if tail:
            best.extend(tail[i] for i in np.linspace(0, len(tail)-1, min(120, len(tail)), dtype=int))
        choices = best
    used = []
    for score, gap, block, center, frame, template, miss, entry in choices:
        m.check_cpu()
        if miss >= 0.009:
            continue
        if len(used) >= 100:
            break
        if any(
            np.linalg.norm(center - p) < 0.007 and f[:, 0] @ frame[:, 0] > 0.995 and t is template
            for p, f, t in used
        ):
            continue
        used.append((center, frame, template))
        rot, op, cl, touch, _, _ = template
        r = frame @ rot
        a = center + frame @ op[1]
        b = center + frame @ cl[1]
        try:
            q = _solve(m, seed, a, r)
            carry = _solve(m, q, b, r)
        except SOLVER_ERRORS:
            if m.failed_ik is not None:
                m.rejection("grasp IK", *m.failed_ik, gap, m.remaining)
            continue
        travel = np.max(abs(q - m.arm))
        candidates.append(
            (
                score + 0.002 * travel,
                gap,
                block,
                center,
                r,
                a,
                b,
                np.r_[q, op[0]],
                np.r_[carry, cl[0]],
                touch,
                miss,
                entry,
            )
        )
        if len(candidates) >= 48 or len(used) >= 100:
            break
    if not candidates:
        return []
    rows = np.array([x[8] for x in candidates])[:, m.body_order]
    report = batch_grasp_sweep(
        m.body,
        rows,
        target_pose_world=target.pose_world,
        target_extents_m=target.bbox_extents_m,
        table_height_m=m.table,
        fixtures=m.side_fixtures,
    )
    rank = []
    for item, d in zip(candidates, report):
        score, gap, block, center, r, a, b, start, end, touch, miss, entry = item
        env = d["min_fixture_clearance_m"]
        score += 0.32 * max(0.004 - env, 0.0) + max(0.0, d["min_tip_to_surface_gap_m"] - 0.005)
        if d["opposing_span_m"] < 0.01:
            score += 0.004
        rank.append((score, gap, env, block, center, r, a, b, start, end, touch, miss, entry))
    return sorted(rank, key=lambda a: a[0])


def prepare(m, spec):
    m.lo, m.hi, m.floor, m.rim, m.walls = cavity(spec)
    m.side_fixtures = tuple(f for f in spec.fixtures if compute_bounds(f)[1][2] > m.floor + 0.001)
    m.hz = spec.control_hz
    m.mid = (m.lo + m.hi) / 2


def _sweep(m, rows, arm=False, stride=5):
    return swept_clearance_profile(
        m.moving_geometry if arm else m.body,
        rows[:, m.body_order],
        table_height_m=m.table,
        fixtures=m.side_fixtures,
        sample_stride=stride,
    ).min_clearance_m


def approach(m, top, remaining):
    p, r = forward_kinematics(m.chain, m.arm)
    for dz in (0.0, 0.125, 0.20):
        try:
            points = [m.home]
            if dz:
                stage = _solve(m, m.arm, p + [0.0, 0.0, dz], r)
                points.append(np.r_[stage, m.home[m.split :]])
            points.append(top)
            rows = np.vstack([path(m, [a, b], transit=True) for a, b in zip(points, points[1:])])
            if len(rows) <= remaining and _sweep(m, rows, True) >= -0.017:
                return rows
        except SOLVER_ERRORS:
            continue
    raise ValueError("transfer")


def rise(m, initial, pos, r, delta, n):
    q = initial[: m.split]
    rows = [initial]
    for t in np.linspace(0, 1, n + 1)[1:]:
        q = _solve(m, q, pos + t * delta, r)
        rows.append(np.r_[q, initial[m.split :]])
    return rows


def extraction(m, initial, pos, r, height, budget):
    radial = m.target_center[:2] - np.array(m.body.base_pose_world.xyz_m[:2])
    yaw = np.arctan2(radial[1], radial[0])
    axis = euler_xyz_to_matrix(0.0, 0.0, yaw)
    # Keep the point between opposed pads on a straight vertical line.
    # Rotate about the grasp center if a fixed wrist reaches a joint limit.
    for pitch, power in ((0., 2), (-0.24, 2), (-0.45, 2), (0.32, 2),
                         (-0.54, 1), (-0.76, 1)):
        m.check_cpu()
        q = initial[: m.split]
        rows = [initial]
        try:
            for t in np.linspace(0.0, 1.0, 13)[1:]:
                # At full extension start pivoting toward the base immediately.
                rot = axis @ euler_xyz_to_matrix(0.0, pitch * t**power, 0.0) @ axis.T
                point = pos + [0.0, 0.0, t * height] + (rot - np.eye(3)) @ (pos - m.anchor)
                q = _solve(m, q, point, rot @ r)
                rows.append(np.r_[q, initial[m.split :]])
            up = path(m, rows, 1.88 if budget >= 1.88 * m.hz else 1.5)
            if len(up) <= budget and _sweep(m, up, True) >= -0.018:
                return up
        except SOLVER_ERRORS:
            continue
    raise ValueError("lift reach")


def skew_jac(points):
    return np.cross(np.eye(3)[None, :, :], points[:, None, :]).transpose(0, 2, 1)


def refit(m, option, target):
    """Clear the rim by varying wrist orientation and finger flexion together."""
    score, gap, env, block, center, r, a, b, start, end, touch, miss, entry = option
    size = len(touch)
    hands = np.array([start[m.split :], end[m.split :]])
    palms = np.array([a, b])
    desired = np.array([m.pads(h, r)[0] + p for h, p in zip(hands, palms)])
    rot = r.copy()
    delta = np.zeros(3)
    orig = hands.copy()
    anchor = palms.copy()
    xyz, radii = m.spheres(start)
    near = (~m.digits) & (np.linalg.norm(xyz - a, axis=1) < 0.235)
    cloud = (xyz[near] - a) @ r
    rad = radii[near]
    if not len(cloud):
        return None
    n = 3 + 2 * (3 + size)
    opp = m.opponent
    row = m.side < 0
    # The rigid approximation only drives the search. Recheck the full
    # kinematic tree after solving the two poses.
    for iteration in range(9):
        m.check_cpu()
        regularizer = np.r_[
            np.full(3, 0.010), np.tile(np.r_[np.full(3, 0.048), np.full(size, 0.008)], 2)
        ]
        err = [regularizer * np.r_[delta, np.column_stack((palms - anchor, hands - orig)).ravel()]]
        jac = [np.diag(regularizer)]
        for k in range(2):
            col = 3 + k * (size + 3)
            pts, _, dp, _ = m.pads(hands[k], rot)
            pos = pts + palms[k]
            diff = pos - desired[k]
            wt = np.ones_like(pts)
            wt[row, :2] = 0.63
            wt[:, 2] = 0.7
            wt[opp] = 1.5
            # Limit compression of the opening and leave unused fingers free to rise.
            wt[(diff[:, 2] > 0.0) & row, 2] = 0.24
            wt[:, 2] = np.where(pos[:, 2] < m.floor + 0.004, 1.5, wt[:, 2])
            mat = np.zeros((*pts.shape, n))
            mat[:, :, :3] = skew_jac(pts)
            mat[:, :, col : col + 3] = np.eye(3)
            mat[:, :, col + 3 : col + 3 + size] = dp.transpose(0, 2, 1)
            err.append((diff * wt).ravel())
            jac.append((mat * wt[:, :, None]).reshape(-1, n))
            limits = np.clip(pos[:, :2], m.lo + 0.015, m.hi - 0.015)
            err.append(2.0 * (pos[:, :2] - limits).ravel())
            jac.append((2.0 * mat[:, :2] * (pos[:, :2] != limits)[:, :, None]).reshape(-1, n))
            wrist = cloud @ rot.T
            positions = wrist + palms[k]
            distance = positions[None] - np.clip(
                positions, m.walls[:, 0, None], m.walls[:, 1, None]
            )
            lengths = np.linalg.norm(distance, axis=-1)
            violations = lengths - rad - 0.008
            for j in range(len(m.walls)):
                idx = np.argmin(violations[j])
                if violations[j, idx] >= 0:
                    continue
                normal = distance[j, idx] / max(1.0e-6, lengths[j, idx])
                if lengths[j, idx] < 1.0e-6:
                    normal = np.r_[m.mid - positions[idx, :2], 0.0]
                    normal /= max(1.0e-6, np.linalg.norm(normal))
                line = np.zeros(n)
                line[:3] = np.cross(wrist[idx], normal)
                line[col : col + 3] = normal
                err.append([2.4 * violations[j, idx]])
                jac.append(2.4 * line[None])
        J = np.vstack(jac)
        e = np.concatenate(err)
        step = np.linalg.solve(J.T @ J + np.eye(n) * 0.00003, -J.T @ e)
        step /= max(1.0, np.max(abs(step)) / 0.21)
        delta += step[:3]
        rot = euler_xyz_to_matrix(*step[:3]) @ rot
        update = step[3:].reshape(2, -1)
        palms += update[:, :3]
        hands = np.clip(hands + update[:, 3:], *m.bounds)
        if np.max(abs(step)) < 0.0004:
            break
    positions = []
    qs = []
    wall = 0.1
    surface = _ContactSurface(_vertices(target))
    for h, p, q in zip(hands, palms, (start, end)):
        pts, rs = hand_collision_spheres(m.tree, h, palm_link=m.body.palm_link)
        world = pts @ rot.T + p
        wall = min(wall, Obstacles(m.walls, []).gaps(world, rs).min())
        if wall < -0.007:
            return None
        positions.append(m.pads(h, rot)[0] + p)
        try:
            qs.append(np.r_[_solve(m, q[: m.split], p, rot), h])
        except SOLVER_ERRORS:
            return None
    gaps = surface.distances(positions[1])
    miss = max(gaps[opp], gaps[row].min())
    entry = surface.distances(positions[0]).min()
    if miss >= 0.009 or entry < -0.003:
        return None
    if _sweep(m, np.array(qs), True, 1) < -0.018:
        return None
    updated_touch = np.clip(touch + 0.5 * (hands - orig).sum(0), *m.bounds)
    return score, wall, env, block, center, rot, *palms, *qs, updated_touch, miss, entry


def candidates(m, ranked, target, confined):
    yield from ranked
    if confined and not m.shallow:
        from .parallel_pinch import lateral_options
        original = m.opponent
        for opponent, option in lateral_options(m, target):
            m.opponent = opponent
            m.side[:] = -1.
            m.side[opponent] = 1.
            yield option
        m.opponent = original
        m.side[:] = -1.
        m.side[original] = 1.
    if confined:
        used = []
        for option in ranked:
            if len(used) >= 16:
                break
            r = option[5]
            if any(np.linalg.norm(r - old) < 0.065 for old in used):
                continue
            used.append(r)
            try:
                repaired = refit(m, option, target)
            except Deadline:
                raise
            except SOLVER_ERRORS:
                continue
            if repaired is not None:
                yield repaired


def plan(m, spec, target, blockers, max_steps, confined=False, crowded=False):
    m.remaining = max_steps
    m.check_cpu()
    m.crowded = crowded
    prepare(m, spec)
    choices = proposals(m, target, blockers, confined)
    ranked = joints(m, choices, target)
    extent = max(target.bbox_extents_m)
    desired = spec.extraction_min_z_m + 0.65 * extent + 0.032 - m.target_center[2]
    m.stop_z = m.target_center[2] + desired
    if not ranked and m.debug:
        m.debug(
            "route", False, "no reachable grasps" if choices else "no pad fits",
            dict(choices=len(choices), remaining_steps=int(max_steps),
                 cpu_left_s=float(m.cpu_deadline - time.process_time())),
        )
    inward = m.mid - m.target_center[:2]
    distance = np.linalg.norm(inward)
    shift = np.r_[inward * min(0.15, 0.008 / max(distance, 0.001)), 0.015]
    if m.corner:
        shift[:2] *= 0.14 if m.precision else 0.12
    if m.exposed:
        shift[:2] *= 5.0
    count = 0
    for score, gap, env, block, center, r, a, b, start, end, touch, miss, entry in candidates(
        m, ranked, target, confined
    ):
        m.check_cpu()
        try:
            if any(np.linalg.norm(r - old) < (0.13 if m.alternate else 0.30) for old in m.tried):
                raise ValueError("repeated approach")
            if block < -0.008 and m.wall_distance > 0.038 and not (confined or crowded or m.thin):
                return plan(m, spec, target, blockers, max_steps, False, True)
            if miss >= 0.009 or (entry < 0.0 and not confined):
                raise ValueError("pad clearance")
            gap = min(gap, _sweep(m, np.stack([start, end]), True, 1))
            if gap < -0.018:
                raise ValueError("wrist")
            # Additional approach height when the swept finger segment passes
            # close to a neighboring object or a shallow upper surface.
            extra = 0.0
            if m.slot or block < 0.0 or confined:
                if m.precision:
                    extra = np.clip(0.002 - block, 0.0, 0.004) + 0.001
                else:
                    extra = np.clip(0.004 - block, 0.0, 0.009 if crowded else 0.006) + 0.001
                if m.exposed:
                    extra = 0.0
            if m.packed:
                extra = 0.004
            if m.shallow or m.thin:
                extra = 0.0005
            if extra:
                a = a + [0.0, 0.0, extra]
                b = b + [0.0, 0.0, extra]
                start = start.copy()
                start[: m.split] = _solve(m, start[: m.split], a, r)

            # Transfer the normal load away from the floor as the pads meet.
            amount = 0.002
            end = end.copy()
            # Use fully closed pads for screening, command a compliant preload.
            scale = 0.66 if crowded else 0.90 if m.precision else 0.78
            if m.oblong and not m.thin:
                scale = 0.98 if crowded else 0.88
            if m.exposed:
                scale = 0.88
            if m.thin:
                scale = 0.77 if m.short < 0.016 else 0.98
            if m.packed:
                scale = 0.76
            end[m.split :] = touch + scale * (end[m.split :] - touch)
            if m.slot:
                amount *= 0.30 if m.packed else 0.45
            if m.exposed:
                amount = 0.001
            b = b + [0.0, 0.0, amount]
            end[: m.split] = _solve(m, end[: m.split], b, r)
            actual = m.pads(end[m.split :], r)[0] + b
            errors = _ContactSurface(_vertices(target)).distances(actual)
            miss = max(errors[m.opponent], errors[m.side < 0].min())
            if 0.005 <= miss < 0.012 and (m.shallow or (not m.corner and m.wall_distance < 0.038)):
                # Refine the two nearest opposing pads after adding preload.
                # Move along the normal of the limiting support plane.
                surface = _ContactSurface(_vertices(target))
                ids = [m.opponent, np.where(m.side < 0, errors, np.inf).argmin()]
                for _ in range(3):
                    pts, _, jac, _ = m.pads(end[m.split :], r)
                    plane_gaps = (pts[ids] + b) @ surface.normals - surface.support
                    normal = surface.normals[:, plane_gaps.argmax(1)].T
                    need = np.maximum(0.0, plane_gaps.max(1) - 0.0043)
                    if max(need) < 0.0004:
                        break
                    J = np.sum(jac[ids] * normal[:, None], axis=2)
                    update = J.T @ np.linalg.solve(J @ J.T + np.eye(2) * 0.00025, need)
                    end[m.split :] = np.clip(
                        end[m.split :] - np.clip(update, -0.07, 0.07), *m.bounds
                    )
                actual = m.pads(end[m.split :], r)[0] + b
                errors = surface.distances(actual)
                miss = max(errors[m.opponent], errors[m.side < 0].min())
            if miss >= 0.009:
                raise ValueError("preloaded miss")
            count += 1
            if count > 14:
                break
            dz = m.rim + 0.042 - center[2] - extra
            try:
                top = rise(m, start, a, r, np.array([0.0, 0.0, dz]), 9)
                down = np.vstack((path(m, top[:0:-1], 1.05, transit=True),
                                  path(m, top[1::-1], 0.38)))
                overhead = top[-1]
            except SOLVER_ERRORS:
                if not (m.thin or m.alternate or confined):
                    raise
                # Reach the same point by pivoting around the pinch line
                # while the fingertips travel vertically through the rim.
                m.anchor = center
                reverse = extraction(m, start, a, r, dz, max_steps)
                overhead = reverse[-1]
                down = np.vstack((reverse[-2::-1], start))
            close = path(m, [start, end], 0.65)
            peel = path(m, rise(m, end, b, r, shift, 3), 0.36)
            gap = min(gap, _sweep(m, np.vstack([down, close, peel]), True))
            if gap < -0.018:
                raise ValueError("rim")
            reserve = max_steps - sum(map(len, (down, close, peel))) - int(np.ceil(m.hz * 1.12))
            reach = approach(m, overhead, reserve - int(1.5 * m.hz))
            # Additional entry clearance raises the pad reference itself.
            m.anchor = center + shift
            up = extraction(m, peel[-1], b + shift, r, desired - shift[2], reserve - len(reach))
            if m.debug:
                m.debug(
                    "grasp",
                    True,
                    "aligned",
                    dict(
                        wall_mm=float(gap * 1000),
                        miss_mm=float(miss * 1000),
                        clutter_mm=float(block * 1000),
                        entry_mm=float(entry * 1000),
                        lift_mm=float(desired * 1000),
                        clearance_checked_mm=float(
                            1000 * _sweep(m, np.vstack([down, close, peel, up]), True)
                        ),
                        stop_height_m=float(m.target_center[2] + desired),
                    ),
                )
            m.entry_gap = entry
            return reach, down, close, peel, up, touch
        except SOLVER_ERRORS as exc:
            if isinstance(exc, Deadline):
                raise
            pose = (start[:m.split], a, r)
            if str(exc) == "unreachable palm pose" and m.failed_ik is not None:
                pose = m.failed_ik
            m.rejection(str(exc), *pose, gap, max_steps)
    if not confined:
        return plan(m, spec, target, blockers, max_steps, True, crowded)
    if not m.shallow and m.corner:
        m.shallow = True
        return plan(m, spec, target, blockers, max_steps, True, crowded)
    if not m.alternate and time.process_time() + 2 < m.cpu_deadline:
        m.alternate = True
        m.shallow = False
        m.reported.clear()
        return plan(m, spec, target, blockers, max_steps, False, crowded)
    raise ValueError("no safe extraction")

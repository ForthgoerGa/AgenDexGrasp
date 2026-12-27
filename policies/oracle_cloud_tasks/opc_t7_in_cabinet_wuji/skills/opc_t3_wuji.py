"""Tabletop Wuji pinch planning from one segmented surface and unlabelled surroundings."""

from dataclasses import replace

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import (
    arm_hand_chain_from_embodiment, forward_kinematics, inverse_kinematics, is_thumb_link,
    kinematic_tree_from_embodiment, solve_independent_dls_ik,
)

from ._motion import _finger_paths
from .cloud_policy import CloudFrame
from .opc_t3_xhand import _Columns, _center, _command_limits, _exposed_strip, _footprint


def _low_edge(target: np.ndarray, floor_m: float, footprint: tuple[np.ndarray, float, float, float]) -> bool:
    center, yaw, width, length = footprint
    if length < 1.6 * width:
        return False
    across = (target[:, :2] - center) @ np.array([np.cos(yaw), np.sin(yaw)])
    walls = [target[across * side > .39 * width, 2] for side in (-1., 1.)]
    if min(map(len, walls)) < 8:
        return False
    low, high = sorted(np.quantile(wall, .97) - floor_m for wall in walls)
    return bool(low < .5 * high and high > .025)


def _opposition_error(target: np.ndarray, pads: np.ndarray, thumb: int) -> np.ndarray:
    center = np.quantile(target, (.01, .99), axis=0).mean(0)
    cloud = np.unique(target, axis=0)
    if len(cloud) < 16:
        return np.zeros(len(pads))
    cloud = cloud[::max(1, len(cloud) // 1024)].astype(float) - center
    tips = np.roll(pads, -thumb, axis=1) - center
    flat = tips.reshape(-1, 3)
    norm = (cloud * cloud).sum(1)
    normals = np.empty_like(flat)
    gap = np.empty(len(flat))
    for start in range(0, len(flat), 128):
        batch = flat[start:start + 128]
        distances = norm + np.sum(batch * batch, axis=1, keepdims=True) - 2. * (batch @ cloud.T)
        nearest = cloud[np.argpartition(distances, 8, axis=1)[:, :8]]
        local = nearest - nearest.mean(axis=1, keepdims=True)
        normals[start:start + len(batch)] = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
        gap[start:start + len(batch)] = np.sqrt(np.maximum(0., distances.min(1)))
    normals = normals.reshape(tips.shape)
    gap = gap.reshape(tips.shape[:2])
    across = tips[:, :1] - tips[:, 1:]
    across /= np.maximum(.001, np.linalg.norm(across, axis=2, keepdims=True))
    alignment = np.minimum(abs((across * normals[:, :1]).sum(2)), abs((across * normals[:, 1:]).sum(2)))
    lever = np.linalg.norm(np.cross(tips[:, :1], across), axis=2)
    mismatch = np.maximum(gap[:, :1], gap[:, 1:])
    error = .025 * np.maximum(.85 - alignment, 0.) + np.maximum(lever - .012, 0.)
    return (error + np.maximum(mismatch - .012, 0.)).min(axis=1)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def _apply(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (r @ v[..., None])[..., 0]


class _Digits:

    def __init__(self, body: EmbodimentPublicSpec) -> None:
        tree = kinematic_tree_from_embodiment(body)
        frames = tree.link_transforms(np.zeros(len(tree.active_joint_names)))
        inv = np.linalg.inv(frames[body.palm_link])
        local = {name: inv @ m for name, m in frames.items()}
        joints = {j.name: j for j in body.kinematic_joints}
        wrist = joints[arm_hand_chain_from_embodiment(body).arm_joint_names[-1]].child
        self.wrist_m = local[wrist][:3, 3]
        paths = _finger_paths(body)
        if len(paths) != 5 or any(len(path) != 4 for path in paths):
            raise ValueError("expected five calibrated Wuji digits with four joints each")
        self.indices = np.array(paths) + body.arm_dof
        links = [[joints[body.joint_names[i]] for i in path] for path in self.indices]
        centers = np.array([[local[j.child][:3, 3] for j in path] for path in links])
        thumb = next((i for i, tip in enumerate(body.fingertip_links) if is_thumb_link(tip)), None)
        if thumb is None:
            lengths_m = np.linalg.norm(centers[:, 0, None] - centers[None, :, 0], axis=2)
            thumb = int(np.argmax(np.sort(lengths_m, axis=1)[:, 1]))
        digits = np.delete(np.arange(len(paths)), thumb)
        roots = centers[digits, 0]
        centered = roots - roots.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        row = digits[np.argsort(centered @ axes[:, -1], kind="stable")]
        thumb_tip = local[body.fingertip_links[thumb]][:3, 3]
        ends = np.linalg.norm(centers[row[[0, -1]], 0] - thumb_tip, axis=1)
        if ends[0] > ends[1]:
            row = row[::-1]
        order = np.r_[thumb, row]
        self.indices = self.indices[order]
        self.origins_m = centers[order]
        self.axes = _unit(np.array([[local[j.child][:3, :3] @ j.axis for j in links[i]] for i in order]))
        pads = []
        radii = []
        contact_radii = []
        for i in order:
            tip = body.fingertip_links[i]
            end = links[i][-1].child
            previous, last = centers[i, -2:]
            d = _unit(last - previous)
            pad = local[tip][:3, 3]
            if np.linalg.norm(pad - last) < .004:
                pad = last + .015 * d
            spheres = [(local[k][:3, :3] @ p + local[k][:3, 3], r)
                       for k, p, r in body.link_collision_spheres if k in (end, tip)]
            usable = [(p, r) for p, r in spheres if np.linalg.norm(p - last) > .004]
            p, r = max(usable, key=lambda s: np.linalg.norm(s[0] - last) + s[1], default=(pad, .009))
            pads.append(p)
            radii.append(r)
            offset = np.linalg.norm(pad - p)
            contact_radii.append(min(r, np.clip(offset + .001, .008, .010)) if usable else r)
        self.pads_m = np.array(pads)
        self.radii_m = np.clip(radii, .006, .012)
        self.contact_m = np.clip(contact_radii, .006, .012)
        self.lo, self.hi = np.moveaxis(np.asarray(body.joint_limits_rad)[self.indices], -1, 0)

    def evaluate(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.broadcast_to(np.eye(3), (*q_rad.shape[:2], 3, 3))
        p = np.broadcast_to(self.origins_m[:, 0], (*q_rad.shape[:2], 3))
        points = [p]
        axes = []
        for j in range(4):
            axis = self.axes[:, j]
            axes.append(_apply(r, axis))
            angle = q_rad[:, :, j, None, None]
            skew = np.cross(axis[:, None], np.eye(3)).swapaxes(-2, -1)
            r = r @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew))
            next_m = self.origins_m[:, j + 1] if j < 3 else self.pads_m
            p = p + _apply(r, next_m - self.origins_m[:, j])
            points.append(p)
        xyz_m = np.stack(points, axis=2)
        jac = np.cross(np.stack(axes, axis=2), p[:, :, None] - xyz_m[:, :, :-1])
        return xyz_m, jac.swapaxes(-2, -1)

    def fit(self, seed: np.ndarray, goals_m: np.ndarray) -> np.ndarray:
        q = seed.copy()
        for _ in range(5):
            points, jac = self.evaluate(q)
            jt = jac.swapaxes(-2, -1)
            err = goals_m - points[:, :, -1]
            step = np.linalg.solve(jac @ jt + .012 ** 2 * np.eye(3), err[..., None])
            q = np.clip(q + np.clip((jt @ step)[..., 0], -.17, .17), self.lo, self.hi)
        return q

    def postures(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        samples = (np.arange(1, 769)[:, None] * np.sqrt([2, 3, 5, 7, 11, 13, 17, 19])) % 1.
        flex = np.empty((len(samples), 5, 4))
        flex[:, 0] = [.23, .10, .08, .07] + samples[:, :4] * [.75, .82, .74, .63]
        flex[:, 1:] = [.31, .10, .20, .08] + samples[:, None, 4:] * [.60, .67, .59, .52]
        symmetric = np.minimum(self.hi, -self.lo) > .55 * np.maximum(self.hi, -self.lo)
        flex[:, 1:] = np.where(symmetric[1:], (flex[:, 1:] - .5) * .34, flex[:, 1:])
        flex[:, 0] = np.where(symmetric[0], (flex[:, 0] - .5) * 1.8, flex[:, 0])
        q = np.clip(flex * np.where(-self.lo > self.hi, self.lo, self.hi), self.lo, self.hi)
        wide = flex.copy()
        wide[:, 0, 2:] *= .55
        wide[:, 1:] = np.where(symmetric[1:], flex[:, 1:], -.12 + .60 * samples[:, None, 4:])
        wide = np.clip(wide * np.where(-self.lo > self.hi, self.lo, self.hi), self.lo, self.hi)
        q = np.concatenate((q, wide))
        points, _ = self.evaluate(q)
        pads = points[:, :, -1]
        opposed = pads[:, 1:3].mean(axis=1)
        center = .5 * (opposed + pads[:, 0])
        x = _unit(opposed - pads[:, 0])
        distal = _unit(pads - points[:, :, -2])
        down = _unit(center - points[:, :3, 0].mean(1)) + .65 * distal[:, :3].mean(1)
        y = _unit(np.cross(x, down))
        z = np.cross(x, y)
        basis = np.stack((x, y, z), axis=1)
        local = (pads - center[:, None]) @ basis.transpose(0, 2, 1)
        finger_dir = distal @ basis.transpose(0, 2, 1)
        cost = (.5 * np.abs(local[:, 1, 0] - local[:, 2, 0])
                + np.abs(local[:, 1, 2] - local[:, 2, 2])
                + .7 * np.maximum(.04 + np.sum(center * z, axis=1), 0.)
                + .018 * np.maximum(finger_dir[:, :3, 2] + .78, 0.).sum(1)
                + .030 * np.maximum(finger_dir[:, 1:3, 0] - .06, 0.).sum(1)
                + .035 * np.maximum(-finger_dir[:, 0, 0] - .06, 0.)
                + .3 * np.maximum(-local[:, 3:, 2], 0.).sum(1))
        return q, center, basis, cost


def _support_m(surface_m: np.ndarray, low_m: float) -> float:
    z = surface_m[:, 2]
    z = z[(z <= low_m + .008) & (z > low_m - .1)]
    if len(z) < 8:
        return low_m
    levels, counts = np.unique(np.rint(z * 500.), return_counts=True)
    return float(levels[counts >= .45 * counts.max()].max() / 500.)


class _Clearance:

    def __init__(self, environment_m: np.ndarray, center_m: np.ndarray, floor_m: float) -> None:
        self.center_m = center_m[:2]
        self.height_m = np.full((129, 129), -np.inf)
        clutter = environment_m[environment_m[:, 2] > floor_m + .005]
        index = self._index(clutter)
        inside = (np.abs(index - 64) <= 64).all(1)
        np.maximum.at(self.height_m, tuple(index[inside].T), clutter[inside, 2])

    def _index(self, points: np.ndarray) -> np.ndarray:
        return np.rint((points[..., :2] - self.center_m) / .004).astype(int) + 64

    def penalty(self, xyz_m: np.ndarray) -> np.ndarray:
        index = self._index(xyz_m).clip(4, 124)
        worst = np.full(xyz_m.shape[:-1], -np.inf)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if dx * dx + dy * dy > 10:
                    continue
                above_m = self.height_m[index[..., 0] + dx, index[..., 1] + dy] - xyz_m[..., 2]
                worst = np.maximum(worst, above_m + .010 - .0006 * (dx * dx + dy * dy))
        risk_m = np.clip(worst + .003, 0., .03)
        return 3. * risk_m.max(axis=1) + .20 * risk_m.sum(axis=1)

    def blocked(self, xyz_m: np.ndarray, radius_m: float) -> np.ndarray:
        cells = int(np.ceil(radius_m / .004))
        index = self._index(xyz_m)
        high = np.pad(self.height_m, cells, constant_values=-np.inf)
        ix, iy = np.moveaxis(index.clip(0, 128) + cells, -1, 0)
        hit = np.zeros(xyz_m.shape[:-1], dtype=bool)
        for dx in range(-cells, cells + 1):
            for dy in range(-cells, cells + 1):
                r2 = radius_m ** 2 - .004 ** 2 * (dx * dx + dy * dy)
                if r2 >= 0.:
                    hit |= high[ix + dx, iy + dy] >= xyz_m[..., 2] - np.sqrt(r2)
        return hit


def _retry_regions(xyz_m: np.ndarray, centers: np.ndarray, rotations: np.ndarray,
                   widths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shift_m = np.clip(.19 * np.roll(widths, -6), .005, .022)
    centers = np.repeat(centers, 2, axis=0)
    centers += np.repeat(rotations[:, :, 1] * shift_m[:, None], 2, axis=0) * np.tile(
        [-1., 1.], len(rotations))[:, None]
    local_width = np.repeat(widths, 2)
    for j, center in enumerate(centers):
        rotation = rotations[j // 2]
        local = (xyz_m - center) @ rotation
        stripe = local[(np.abs(local[:, 1]) <= .019) & (local[:, 2] >= -.012)]
        if len(stripe) >= 16:
            left, right = np.quantile(stripe[:, 0], (.005, .995))
            center += .5 * (left + right) * rotation[:, 0]
            local_width[j] = right - left
    return centers, local_width


def _edge_yaw(xyz_m: np.ndarray) -> float:
    angles = np.arange(180) * (np.pi / 180.)
    axis = np.vstack((np.cos(angles), np.sin(angles)))
    extent = np.quantile(xyz_m[:, :2] @ axis, (.006, .994), axis=0)
    widths = extent[1] - extent[0]
    return float(np.argmin(widths) % 15) * np.pi / 180.


def _contact_insets(xyz_m: np.ndarray, centers_m: np.ndarray, rotations: np.ndarray,
                    widths_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
    n = len(centers_m)
    side = np.array([-1., 1., 1.])
    offsets = np.zeros((n, y_m.shape[1], 3))
    for i, (center, rot) in enumerate(zip(centers_m, rotations, strict=True)):
        local = (xyz_m - center) @ rot
        stripe = local[np.abs(local[:, 2]) <= .011]
        if len(stripe) < 16:
            continue
        bins = np.rint(stripe[:, 1] / .002).astype(int)
        x_m = stripe[:, 0]
        for j, sign in enumerate(side):
            for b in np.unique(np.rint(y_m[i, :, j] / .002).astype(int)):
                near = np.abs(bins - b) <= 3
                if np.count_nonzero(near) < 4:
                    continue
                edge = np.quantile(sign * x_m[near], .98)
                in_bin = np.rint(y_m[i, :, j] / .002).astype(int) == b
                offsets[i, in_bin, j] = np.clip(widths_m[i] * .5 - edge - .0015, 0., .025)
    return offsets.reshape(-1, 3)


def _pinch_axes(
    xyz: np.ndarray, contact_z_m: float, thin: bool, retry: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yaw = np.arange(24) * (np.pi / 12.)
    if retry:
        yaw += _edge_yaw(xyz) + (1. if retry % 2 else -1.) * np.deg2rad(6.)
    elif thin:
        yaw += _edge_yaw(xyz)
    n = np.ones_like(yaw)
    x = np.stack((np.cos(yaw), np.sin(yaw), 0. * n), 1)
    z = np.stack((0. * n, 0. * n, n), 1)
    rotations = np.stack((x, np.cross(z, x), z), 2)
    extent = np.quantile(xyz @ x.T, (.006, .994), axis=0)
    widths = extent[1] - extent[0]
    mid = extent.mean(0)
    centers = mid[:, None] * x + np.roll(mid, -6)[:, None] * rotations[:, :, 1] + contact_z_m * z
    return centers, rotations, widths


def _proposals(frame: CloudFrame, hand: _Digits, retry: int = 0) -> tuple[np.ndarray, ...]:
    xyz = np.unique(np.asarray(frame.targets_m[0], dtype=float), axis=0)
    low, high = np.quantile(xyz[:, 2], (.008, .992))
    floor = _support_m(frame.environment_m, low)
    footprint = _footprint(xyz)
    sloped = _low_edge(xyz, floor, footprint)
    thin = high - floor < .033 or sloped
    pad_m = hand.contact_m if thin else hand.radii_m
    min_z = float(np.max(pad_m[:3])) + .0009 if thin else .013
    contact_z = max(floor + min_z, .57 * low + .43 * high, high - .059)
    if sloped:
        contact_z = floor + min_z
    centers, rotations, widths = _pinch_axes(xyz, contact_z, thin, retry)
    across_widths = np.roll(widths, -6)
    if retry:
        centers, widths = _retry_regions(xyz, centers, rotations, widths)
        rotations = np.repeat(rotations, 2, axis=0)
        across_widths = np.repeat(across_widths, 2)
    alignment_cost = np.zeros(len(widths))
    if retry:
        alignment_cost[retry % 2::2] = .016
    else:
        columns = _Columns(frame.environment_m, footprint[0], floor)
        strip = _exposed_strip(xyz, columns, floor, footprint, turn=False)
        if strip is not None:
            axis = np.array([np.cos(strip.yaw_rad), np.sin(strip.yaw_rad)])
            cosine = np.cos(np.pi / 24.) if thin and strip.wall_height_m is None else .96
            aligned = np.abs(rotations[:, :2, 0] @ axis) >= cosine
            centers[aligned, :2] = strip.center_m
            widths[aligned] = strip.width_m
            if strip.wall_height_m is not None:
                centers[aligned, 2] = max(floor + min_z, min(contact_z, floor + .43 * strip.wall_height_m))
            elif thin:
                for i in np.flatnonzero(aligned):
                    local = (xyz - centers[i]) @ rotations[i]
                    band = local[abs(local[:, 1]) <= .009, 0]
                    if len(band) >= 8:
                        left, right = np.quantile(band, (.01, .99))
                        centers[i] += .5 * (left + right) * rotations[i, :, 0]
                        widths[i] = right - left
            alignment_cost[~aligned] = .12

    q, origins, basis, cost = hand.postures()
    pads = hand.evaluate(q)[0][:, :, -1]
    aperture = np.sum((pads[:, 1:3].mean(1) - pads[:, 0]) * basis[:, 0], axis=1)
    fit = np.abs(widths[:, None] + 2. * pad_m[0] - aperture)
    original, wide = np.split(cost + .95 * fit, 2, axis=1)
    choices = np.column_stack((np.argsort(original, axis=1, kind="stable")[:, :6],
                               np.argsort(wide, axis=1, kind="stable")[:, :6] + original.shape[1]))
    row = np.repeat(np.arange(len(centers)), choices.shape[1])
    k = choices.ravel()
    center, rot, width = centers[row], rotations[row], widths[row]
    origin, axes = origins[k], basis[k]
    goal = (pads[k] - origin[:, None]) @ axes.transpose(0, 2, 1)
    signs = np.array([-1., 1., 1., 1., 1.])
    goal[:, :, 0] = signs * (width[:, None] * .5 + pad_m)
    side = np.where(goal[:, 2, 1] >= goal[:, 1, 1], 1., -1.)
    gap = np.clip(np.abs(goal[:, 2, 1] - goal[:, 1, 1]), .018, .026)
    goal[:, 1:, 1] = (side * gap)[:, None] * np.arange(-.5, 3.)
    goal[:, :3, 2] = pad_m[:3] - min_z + .0009 if thin else 0.
    goal[:, 3:, 2] = np.maximum(goal[:, 3:, 2], .006)

    inset = _contact_insets(xyz, centers, rotations, widths, goal[:, :3, 1].reshape(len(centers), -1, 3))
    extra = np.minimum(.011, .85 * inset)

    def adjust(distance_m: float) -> tuple[np.ndarray, np.ndarray]:
        desired = goal.copy()
        desired[:, :, 0] += signs * distance_m
        if distance_m < 0.:
            desired[:, :3, 0] -= signs[:3] * extra
        fingers = hand.fit(q[k], origin[:, None] + desired @ axes)
        joints = hand.evaluate(fingers)[0].reshape(len(k), -1, 3)
        actual = (joints - origin[:, None]) @ axes.transpose(0, 2, 1)
        return fingers, actual

    margin = .006 if thin else .010
    preload = .011 if thin else .014
    if not thin and footprint[2] > .080:
        preload = max(.008, preload - .20 * (footprint[2] - .080))
    opened, approach = adjust(margin)
    closed, grasp = adjust(-preload)
    halfway = hand.evaluate(.5 * (opened + closed))[0].reshape(len(k), -1, 3)
    midway = (halfway - origin[:, None]) @ axes.transpose(0, 2, 1)
    sweep = np.concatenate((approach, midway, grasp), axis=1)
    radii = np.full((5, 5), .009)
    radii[:, -1] = pad_m
    lowest = np.min(sweep[:, :, 2] - np.tile(radii.ravel(), 3), axis=1)
    raise_m = np.maximum(floor + (.0006 if thin else .002) - center[:, 2] - lowest, 0.)
    center[:, 2] += raise_m
    score = cost[k] + .20 * width + 2. * raise_m
    if not retry:
        contacts = midway[:, 4:15:5] @ rot.transpose(0, 2, 1) + center[:, None]
        score += np.maximum(_opposition_error(xyz, contacts, 0) - .004, 0.)
    score += alignment_cost[row]
    desired_closed = goal[:, :3].copy()
    desired_closed[:, :, 0] -= (preload + extra) * signs[:3]
    score += 2.5 * np.maximum(inset - extra, 0.).sum(1) + .45 * np.max(inset, axis=1)
    if thin:
        pad_height = midway[:, 4:15:5, 2] + center[:, None, 2]
        score += 3. * np.maximum(pad_height - high + .002, 0.).sum(1)
        score += np.abs(pad_height - floor - pad_m[:3] - .001).sum(1)
        score += 2. * np.maximum(grasp[:, 4:15:5, 2] + center[:, None, 2] - high + .002, 0.).sum(1)
    score += np.linalg.norm(grasp[:, 4:15:5] - desired_closed, axis=2).sum(1)
    for shape in (approach, midway, grasp):
        fingers = shape.reshape(len(k), 5, 5, 3)[:, 1:]
        distal = fingers[:, :, 3:]
        spacing = np.linalg.norm(np.diff(distal, axis=1), axis=3).min(axis=2)
        score += 1.2 * np.maximum(.016 - spacing, 0.).sum(1)
        spread = side[:, None] * np.diff(distal[:, :, -1, 1], axis=1)
        score += 1.5 * np.maximum(.009 - spread, 0.).sum(1)
    approach_gap = signs[:3] * (approach[:, 4:15:5, 0] - goal[:, :3, 0])
    score += np.abs(approach_gap - margin).sum(1)
    score += 2. * np.maximum(.002 - approach_gap, 0.).sum(1)
    below = approach[:, :, 2] + center[:, None, 2] <= high + .008
    across = np.abs(approach[:, :, 1]) <= .5 * across_widths[row, None] + .008
    clearance_m = radii.ravel() + .001 if thin else .010
    penetration = width[:, None] * .5 + clearance_m - np.abs(approach[:, :, 0])
    score += 2. * np.maximum(np.where(below & across, penetration, 0.), 0.).max(1)
    clearance = _Clearance(frame.environment_m, centers[0], floor)
    score += clearance.penalty(sweep @ rot.transpose(0, 2, 1) + center[:, None])
    palm_rot = rot @ axes
    palm = center - _apply(palm_rot, origin)
    score += 3. * np.maximum(high + .026 - palm[:, 2], 0.)
    if retry:
        world = sweep @ rot.transpose(0, 2, 1) + center[:, None]
        blocked = clearance.blocked(world, .014).any(1)
        wrist = palm + _apply(palm_rot, hand.wrist_m)
        mount = np.linspace(palm, wrist, 5, axis=1)
        blocked |= clearance.blocked(mount, .040).any(1)
        blocked |= np.min(mount[:, :, 2], axis=1) < high + .038
        score[blocked] = np.inf
    score[np.linalg.det(palm_rot) < .99] = np.inf
    return score, palm, palm_rot, opened, closed


def _phase(start: int, stop: int) -> np.ndarray:
    t = np.clip((np.arange(1, 482) - start) / (stop - start), 0., 1.)
    return t * t * (3. - 2. * t)


def _touch_progress(pads_m: np.ndarray, surface_m: np.ndarray, radii_m: np.ndarray,
                    phase: np.ndarray) -> np.ndarray:
    progress = np.repeat(phase[:, None], 5, axis=1)
    dist2 = np.full((len(pads_m), 3), np.inf)
    for start in range(0, len(surface_m), 256):
        delta = surface_m[start:start + 256] - pads_m[:, :3, None]
        dist2 = np.minimum(dist2, np.einsum("ijkl,ijkl->ijk", delta, delta).min(axis=2))
    gap = np.sqrt(dist2) - radii_m[:3]
    crossing = (gap[:-1] > 0.) & (gap[1:] <= 0.)
    if not crossing.any(axis=0).all() or np.any(gap[0] <= 0.):
        return progress
    j = crossing.argmax(axis=0)
    digits = np.arange(3)
    before = gap[j, digits]
    fraction = (j + before / (before - gap[j + 1, digits])) / (len(pads_m) - 1)
    if np.ptp(fraction) < .055:
        return progress
    middle = np.clip(np.median(fraction), .32, .68)
    offset = (fraction - middle) / (4. * middle * (1. - middle))
    progress[:, :3] += (4. * phase * (1. - phase))[:, None] * np.clip(offset, -.15, .15)
    return progress


class _PalmSweep:

    def __init__(self, body: EmbodimentPublicSpec, frame: CloudFrame, floor_m: float) -> None:
        self.body = body
        self.chain = arm_hand_chain_from_embodiment(body)
        nodes = [(offset, radius) for link, offset, radius in body.link_collision_spheres
                 if link == body.palm_link]
        self.offsets_m = np.array([offset for offset, _ in nodes]).reshape(-1, 3)
        self.radii_m = np.array([radius for _, radius in nodes])
        self.floor_m = floor_m
        self.columns = _Columns(frame.environment_m, _center(frame.targets_m[0])[:2], floor_m)

    def points(self, path: np.ndarray) -> np.ndarray:
        palm, rot = forward_kinematics(self.chain, path[:, :self.body.arm_dof], self.body.base_pose_world)
        return self.offsets_m @ rot.transpose(0, 2, 1) + palm[:, None]

    def gap(self, points: np.ndarray) -> np.ndarray:
        bottom = points[..., 2] - self.radii_m
        gap = bottom - self.floor_m
        if len(self.columns.height):
            near = bottom < self.columns.height.max() + .010
            radii = np.broadcast_to(self.radii_m, gap.shape)
            distance = self.columns.clearance(points[near])
            gap[near] = np.minimum(gap[near], distance - radii[near] - .003)
        return gap

    def safe(self, frame: CloudFrame, previous: np.ndarray, command: np.ndarray) -> np.ndarray:
        if not len(self.radii_m):
            return command
        points = self.points(np.stack((previous, command)))
        center = points[-1, :, :2].mean(0)
        self.columns = _Columns(frame.environment_m, center, self.floor_m)
        before, after = self.gap(points).min(axis=1)
        if after < 0. and after <= before:
            command = command.copy()
            command[:self.body.arm_dof] = previous[:self.body.arm_dof]
        return command


class Candidate:

    def __init__(self, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != 1 or bodies[0].hand_dof != 20 or not bodies[0].kinematic_joints:
            raise ValueError("one calibrated Wuji hand is required")
        self.body, = bodies
        self.chain = arm_hand_chain_from_embodiment(self.body)
        self.arm = np.array([self.body.joint_names.index(n) for n in self.chain.arm_joint_names])
        self.hand = _Digits(self.body)
        self.limits, self.step_rad = _command_limits(self.body)
        self.path: np.ndarray | None = None
        self.trim_rad = np.zeros((5, 4))
        self.travel_rad = np.zeros_like(self.trim_rad)
        self.relative_m: float | None = None
        self.blocked = np.zeros(5, dtype=int)
        self.low_part = False
        self.height_trim_rad = np.zeros_like(self.travel_rad)
        self.floor_m = 0.
        self.retry = 0
        self.obstructed = 0
        self.withdraw_tick = 248
        self.stalled = np.zeros(len(self.limits), dtype=int)
        self.measured_rad = np.zeros(len(self.limits))
        self.stall_rad = np.full(len(self.limits), .09)
        self.stall_rad[self.arm] = .065
        self.sweep: _PalmSweep | None = None

    def begin_retry(self, index: int) -> None:
        if type(index) is not int or index < 1 or self.path is not None or self.retry:
            raise ValueError("retry requires a positive index and a fresh controller")
        self.retry = index

    def _plan(self, frame: CloudFrame, *, expanded: bool = False) -> np.ndarray:
        start = np.clip(frame.q_rad, *self.limits.T)
        self.previous = start.copy()
        path = np.tile(start, (481, 1))
        score, palm, rotation, opened, closed = _proposals(frame, self.hand, self.retry)
        low, high = np.quantile(frame.targets_m[0][:, 2], (.008, .992))
        self.floor_m = _support_m(frame.environment_m, low)
        target = frame.targets_m[0]
        self.low_part = high - self.floor_m < .033 or _low_edge(target, self.floor_m, _footprint(target))
        seeds = [start[self.arm]]
        if len(self.arm) == 7:
            seeds.extend(([0., .35, 0., 1.25, 0., .9, 0.], [0., 1.8, 0., -1.3, 0., 2., 0.]))
        regions = 48 if self.retry else 24
        count = 8 if expanded else 3
        options = np.argsort(score.reshape(regions, -1), axis=1, kind="stable")[:, :count]
        selected = (options + np.arange(regions)[:, None] * (len(score) // regions)).ravel()
        if self.retry:
            selected = selected[np.isfinite(score[selected])]
            if not len(selected):
                return path
        index = np.tile(selected, len(seeds))
        p, r = palm[index], rotation[index]
        q0 = np.repeat(seeds, len(selected), axis=0)
        limits = self.limits[self.arm]
        base = self.body.base_pose_world
        speed = self.step_rad[self.arm]

        def solve(q: np.ndarray, position: np.ndarray, orientation: np.ndarray,
                  *, nearby: bool = False) -> tuple[np.ndarray, np.ndarray]:
            solver = solve_independent_dls_ik if nearby else inverse_kinematics
            solved = solver(self.chain, q, position, orientation, base, joint_limits_rad=limits)
            pos, rot = forward_kinematics(self.chain, solved, base)
            residual = np.linalg.norm(pos - position, axis=1) + .20 * np.linalg.norm(rot - orientation, axis=(1, 2))
            return solved, residual

        contact, error = solve(q0, p, r)
        travel = np.max(np.abs(contact - start[self.arm]) / speed, axis=1)
        rank = score[index] + 3. * error + .0002 * travel + .002 * np.maximum(travel - 105., 0.)
        keep = np.argsort(rank, kind="stable")[:128 if expanded else 32]
        rank, index, joints = rank[keep], index[keep], contact[keep]
        if not np.isfinite(rank[0]):
            return path

        def route(inward: np.ndarray) -> tuple[int, np.ndarray] | None:
            q = joints
            max_error = error[keep]
            costs = rank.copy()
            knots = [q]
            result = None
            for height in np.linspace(0., .174, 7)[1:]:
                next_pos = palm[index] + [0., 0., height] + max(0., height - .070) * inward
                next_q, residual = solve(q, next_pos, rotation[index], nearby=True)
                max_error = np.maximum(max_error, residual)
                ticks = np.max(np.abs(next_q - q) / speed, axis=1)
                costs += .004 * np.maximum(ticks - 7., 0.) + 1.5 * residual
                q = next_q
                knots.append(q)
                if len(knots) >= 6:
                    reach = np.max(np.abs(q - start[self.arm]) / speed, axis=1)
                    cost = costs + .003 * np.maximum(reach - 95., 0.) + .00025 * reach + 6. * max_error
                    cost[(max_error > .018) | (reach > 152)] = np.inf
                    best = int(cost.argmin())
                    if np.isfinite(cost[best]):
                        result = int(index[best]), np.asarray(knots)[:, best]
            return result

        chosen = route(np.zeros(3))
        if chosen is None:
            inward = _unit((np.asarray(base.xyz_m) - palm[index]) * [1., 1., 0.])
            chosen = route(.56 * inward)
        if chosen is None:
            return path if expanded else self._plan(frame, expanded=True)
        choice, trajectory = chosen
        segments = len(trajectory) - 1
        phase = segments * (1. - _phase(126, 198) + _phase(248, 345))
        column = np.minimum(phase.astype(int), segments - 1)
        alpha = (phase - column)[:, None]
        arm_path = (1. - alpha) * trajectory[column] + alpha * trajectory[column + 1]
        path[:, self.arm] = start[self.arm] + _phase(0, 126)[:, None] * (arm_path - start[self.arm])
        fingers = self.hand.indices
        self.travel_rad = closed[choice] - opened[choice]
        path[:, fingers] += _phase(0, 120)[:, None, None] * (opened[choice] - start[fingers])
        phase = _phase(199, 241)
        window = slice(199, 241)
        sweep = np.linspace(opened[choice], closed[choice], 17)
        pads = self.hand.evaluate(sweep)[0][:, :, -1]
        pos, rot = forward_kinematics(self.chain, trajectory[:1], base)
        progress = _touch_progress(pads @ rot[0].T + pos[0], frame.targets_m[0],
                                   self.hand.contact_m, phase[window])
        q = opened[choice] + progress[:, :, None] * self.travel_rad
        adjusted = self.hand.evaluate(q)[0][:, 1:, -1]
        spacing = np.linalg.norm(np.diff(adjusted, axis=1), axis=2).min()
        original = np.linalg.norm(np.diff(pads[:, 1:], axis=1), axis=2).min()
        path[:, fingers] += phase[:, None, None] * self.travel_rad
        if spacing >= min(.0175, original - .0002):
            path[window, fingers] = q
        return path

    def _recover(self, frame: CloudFrame, path: np.ndarray) -> None:
        fingers = self.hand.indices
        measured = frame.q_rad[fingers[:3]]
        closed = path[240, fingers]
        if np.max(np.abs(closed[:3] - measured)) > .050:
            return
        p, r = forward_kinematics(self.chain, frame.q_rad[self.arm][None], self.body.base_pose_world)
        points = self.hand.evaluate(path[[198, 240]][:, fingers])[0][:, :, -1]
        opened, pads = points @ r[0].T + p[0]
        axis = _unit((opened[1:3].mean(0) - opened[0]) * [1., 1., 0.])
        width_m = (pads[1:3] - pads[0]) @ axis
        margin_m = width_m - self.hand.contact_m[0] - self.hand.contact_m[1:3]
        stroke_m = min(.009, .4 * float(margin_m.min()))
        if stroke_m < .002:
            return
        goal = pads.copy()
        goal[0] += stroke_m * axis
        goal[1:3] -= stroke_m * axis
        if self.low_part:
            floor = self.floor_m + self.hand.contact_m[:3] + .0007
            goal[:3, 2] = np.maximum(floor, goal[:3, 2] - .002)
        fitted = self.hand.fit(closed[None], ((goal - p[0]) @ r[0])[None])[0]
        extra = fitted - closed
        extra[3:] = 0.
        extra *= min(1., .16 / max(1e-6, np.abs(extra).max()))
        sweep = self.hand.evaluate(np.linspace(closed, closed + extra, 7))[0][:, :, -1]
        spacing = np.linalg.norm(np.diff(sweep[:, 1:], axis=1), axis=2)
        if np.any(spacing.min(axis=0) < np.minimum(.017, spacing[0] - .0002)):
            return
        path[:, fingers] += _phase(240, 256)[:, None, None] * extra
        path[248:, self.arm] = path[236:-12, self.arm]

    def _missed_side(self, frame: CloudFrame, planned: np.ndarray) -> bool:
        arms = np.stack((frame.q_rad[self.arm], planned[self.arm]))
        palm, rotation = forward_kinematics(self.chain, arms, self.body.base_pose_world)
        displacement_m = np.linalg.norm(palm[0] - palm[1])
        if displacement_m < .014:
            return False
        measured = frame.q_rad[self.hand.indices]
        local = self.hand.evaluate(measured[None])[0][0, :3, -1]
        pads = local @ rotation[0].T + palm[0]
        target = frame.targets_m[0]
        gap_m = np.linalg.norm(target - pads[:, None], axis=2).min(axis=1) - self.hand.contact_m[:3]
        if displacement_m > .030 and gap_m.min() < .012 and max(gap_m[0], gap_m[1:].min()) > .008:
            return True
        absent = np.array([gap_m[0] > .012, np.min(gap_m[1:]) > .012])
        if not absent.any():
            return False
        clutter = frame.environment_m[frame.environment_m[:, 2] > self.floor_m + .004]
        exposed = pads[absent[[0, 1, 1]]]
        return bool(np.any(np.sum((clutter - exposed[:, None]) ** 2, axis=2) < .015 ** 2))

    def _yield(self, measured: np.ndarray, desired: np.ndarray) -> np.ndarray:
        delta = desired - measured
        lag = np.abs(delta)
        peak = np.max(lag, axis=1)
        threshold = .095 if self.retry else .115
        self.blocked = np.where(peak > threshold, np.minimum(self.blocked + 1, 12),
                                np.maximum(self.blocked - 1, 0))
        allowance = (.118 if self.low_part else .129) - .002 * self.blocked
        if self.low_part:
            allowance = np.where(peak > .22, .088, allowance)
        if self.retry:
            allowance = np.minimum(allowance, np.where(self.blocked >= 5, .035, .095))
        return measured + np.clip(delta, -allowance[:, None], allowance[:, None])

    def _seat(self, frame: CloudFrame, desired: np.ndarray) -> np.ndarray:
        target = np.zeros_like(desired)
        if frame.tick < 237:
            measured = frame.q_rad[self.hand.indices]
            points, jac = self.hand.evaluate(measured[None])
            p, r = forward_kinematics(self.chain, frame.q_rad[self.arm][None], self.body.base_pose_world)
            pads = points[0, :3, -1] @ r[0].T + p[0]
            top = float(np.quantile(frame.targets_m[0][:, 2], .98))
            goal = np.maximum(self.floor_m + self.hand.contact_m[:3] + .0008, top - .004)
            drop = np.clip(pads[:, 2] - goal, 0., .004)
            clearance = pads[:, 2] - self.floor_m - self.hand.contact_m[:3]
            relief = np.clip(.0002 - clearance, 0., .003)
            tracking = np.max(np.abs(measured[:3] - desired[:3]), axis=1)
            active = (tracking < .085) & (pads[:, 2] < top + .009)
            world = r[0] @ jac[0, :3]
            rhs = np.zeros((3, 3, 1))
            rhs[:, 2, 0] = relief - drop * active
            jt = world.swapaxes(1, 2)
            correction = jt @ np.linalg.solve(world @ jt + .009 ** 2 * np.eye(3), rhs)
            target[:3] = np.clip(correction[:, :, 0], -.055, .055)
        self.height_trim_rad += np.clip(target - self.height_trim_rad, -.005, .005)
        return desired + self.height_trim_rad

    def _tighten(self, frame: CloudFrame, desired: np.ndarray) -> np.ndarray:
        p, _ = forward_kinematics(self.chain, frame.q_rad[self.arm][None], self.body.base_pose_world)
        top = float(np.quantile(frame.targets_m[0][:, 2], .97))
        relative = top - p[0, 2]
        if self.relative_m is None:
            self.relative_m = relative
        slip = np.clip((self.relative_m - relative - .003) / .016, 0., 1.)
        direction = np.clip(self.travel_rad / .15, -1., 1.)
        error = direction * (desired - frame.q_rad[self.hand.indices])
        tracking = np.clip((.16 - error) / .10, 0., 1.)
        extra_rad = direction * tracking * (.018 + .065 * slip)
        self.trim_rad += np.clip(extra_rad - self.trim_rad, -.0025, .0025)
        return desired + self.trim_rad

    def _planning_frame(self, frame: CloudFrame) -> CloudFrame:
        target = frame.targets_m[0]
        floor = _support_m(frame.environment_m, float(np.quantile(target[:, 2], .008)))
        field = _Columns(frame.environment_m, _center(target)[:2], floor)
        visible = target[field.clearance(target) > .009]
        if max(32, .20 * len(target)) <= len(visible) < .60 * len(target):
            return replace(frame, targets_m=(visible,))
        return frame

    def __call__(self, frame: CloudFrame) -> np.ndarray:
        if self.path is None:
            planning = self._planning_frame(frame) if self.retry else frame
            self.path = self._plan(planning)
            self.sweep = _PalmSweep(self.body, frame, self.floor_m)
        if not self.retry and self.travel_rad.any() and 200 <= frame.tick <= 220 and self.obstructed < 3:
            missed = self._missed_side(frame, self.path[frame.tick])
            self.obstructed = self.obstructed + 1 if missed else 0
            if self.obstructed == 3:
                rise = self.path[248:346, self.arm]
                arms = np.vstack((frame.q_rad[self.arm], rise))
                palms, _ = forward_kinematics(self.chain, arms, self.body.base_pose_world)
                clear = np.flatnonzero(palms[1:, 2] >= palms[0, 2])
                self.withdraw_tick = 248 + int(clear[0]) if len(clear) else 345
        if not self.retry and self.obstructed < 3 and frame.tick == 240 and self.travel_rad.any():
            self._recover(frame, self.path)
        desired = self.path[frame.tick].copy()
        arm_lead_rad = .165 if frame.tick < 126 else .104
        measured = frame.q_rad[self.arm]
        desired[self.arm] = measured + np.clip(desired[self.arm] - measured, -arm_lead_rad, arm_lead_rad)
        if not self.retry and self.obstructed >= 3:
            desired[self.hand.indices] = frame.q_rad[self.hand.indices]
            if frame.tick < self.withdraw_tick:
                desired[self.arm] = measured
        elif self.travel_rad.any():
            fingers = self.hand.indices
            if self.retry and self.obstructed < 4 and 165 <= frame.tick < 226:
                lag = np.abs(self.path[frame.tick, self.arm] - measured)
                self.obstructed = self.obstructed + 1 if lag.max() > .10 else 0
            if self.retry and self.obstructed >= 4:
                desired[fingers] = self.path[198, fingers]
                if frame.tick < 248:
                    desired[self.arm] = measured
            elif self.low_part and 200 <= frame.tick < 248:
                desired[fingers] = self._seat(frame, desired[fingers])
            if frame.tick >= 244 and not self.retry:
                desired[fingers] = self._tighten(frame, desired[fingers])
            desired[fingers] = self._yield(frame.q_rad[fingers], desired[fingers])
        lag = self.previous - frame.q_rad
        threshold = self.stall_rad
        stuck = (abs(lag) > threshold) & (abs(frame.q_rad - self.measured_rad) < .002)
        self.measured_rad = frame.q_rad.copy()
        self.stalled = np.where(stuck, self.stalled + 1, 0)
        if frame.tick >= 150 and self.obstructed < 3 and np.any(self.stalled >= 6):
            blocked = (self.stalled >= 6) & ((desired - frame.q_rad) * lag > 0.)
            cap = .55 * threshold[blocked]
            desired[blocked] = frame.q_rad[blocked] + np.clip(desired[blocked] - frame.q_rad[blocked], -cap, cap)
            if self.sweep is not None and frame.tick < 248 and blocked[self.arm].any():
                desired = self.sweep.safe(frame, self.previous, desired)
        command = self.previous + np.clip(desired - self.previous, -self.step_rad, self.step_rad)
        self.previous = np.clip(command, *self.limits.T)
        return self.previous.copy()

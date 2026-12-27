from dataclasses import dataclass, field, replace
import time

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, Pose7D, TaskPublicSpec
from dg_primitives import (
    euler_xyz_to_matrix,
    forward_kinematics,
    solve_independent_dls_ik,
    compute_bounds,
    grasp_approach_basis,
    quat_wxyz_to_matrix,
    matrix_to_quat_wxyz,
    smoothstep_quintic,
    verify_waypoints_kinematics,
    check_pose_clearance,
)

from ._motion import (
    _HAND_ACCEL_RAD_S2,
    _HAND_JERK_RAD_S3,
    Arm,
    arms_for,
    pair_clearance,
    cubic_spline_eval,
    motion_scale,
    trajectory,
)


SOLVER_ERRORS = (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError)


@dataclass
class MotionCache:
    cpu_deadline: float
    templates: tuple = ()
    shapes: dict = field(default_factory=dict)


def _available(cache):
    return cache is None or time.process_time() < cache.cpu_deadline


def detect_bimanual_mode(target: ObjectGeometryView) -> str:
    return "handles" if _rails(target) is not None else "walls"


def curl_from_limits(hand_limits, paths):
    """Flex asymmetric actuators along fingertip paths and leave spread axes neutral."""
    low, high = hand_limits.T
    raw = np.zeros_like(low)
    for path in paths:
        for i in path:
            if high[i] > 0 and low[i] < 0 and min(high[i], -low[i]) >= 0.8 * max(high[i], -low[i]):
                continue
            raw[i] = 0.55 * (high[i] if high[i] >= -low[i] else low[i])
    return np.clip(raw, low, high)


def _grasp_parameters(pose, table_height_m):
    """Select contact depth and lift curl from the room below the target origin."""
    slope = quat_wxyz_to_matrix(pose.quat_wxyz)[2, 0]
    # Move down the slope to reach the lower edge of a pitched end face.
    inclination = np.clip((abs(slope) - 0.1) / 0.45, 0.0, 1.0)
    shift = -0.023 * np.sign(slope) * inclination
    # Let a pitched edge roll onto the pads with less inward compression.
    depth = 0.028 - 0.012 * inclination
    travel = 0.041 + 0.006 * inclination

    # A shallow end face leaves little room for a side grip. As the edge
    # clears the table, hook underneath it with the distal actuators.
    height = pose.xyz_m[2] - table_height_m
    shallow = np.clip((2.0 * depth - height) / depth, 0.0, 1.0)
    thin = np.clip((0.7 * depth - height) / (0.2 * depth), 0.0, 1.0)
    curl = max(0.78 * inclination, shallow * (0.60 + 0.18 * thin))
    return shift, depth, travel, curl, inclination, thin


def _pad_centers(arm, hand):
    joints = np.r_[arm.current[: arm.arm_dof], hand]
    frames = arm.tree.link_transforms(joints[list(arm.active_order)])
    inv = np.linalg.inv(frames[arm.palm_link])
    return np.array([arm.canonical_to_palm @ (inv @ frames[t])[:3, 3] for t in arm.fingertip_links])


def _pad_frame(arm):
    """Recover distal and flexion axes when the palm link is off-axis."""
    q = np.r_[arm.current[:arm.arm_dof], arm.opened()]
    frames = arm.tree.link_transforms(q[list(arm.active_order)])
    inv = np.linalg.inv(frames[arm.palm_link])
    parents = {j.child: j for j in arm.embodiment.kinematic_joints}
    rays = []
    for tip in arm.fingertip_links:
        node = tip
        pivot = tip
        while node != arm.palm_link:
            if node not in parents:
                return arm
            edge = parents[node]
            if edge.joint_type != "fixed":
                pivot = node
            node = edge.parent
        ray = inv[:3, :3] @ (frames[tip][:3, 3] - frames[pivot][:3, 3])
        rays.append(ray / max(1e-6, np.linalg.norm(ray)))
    if not rays or not arm.open_tips_palm_m:
        raise ValueError("missing pad rays")
    distal = np.median(rays, axis=0)
    if np.linalg.norm(distal) < 0.5:
        return arm
    distal /= np.linalg.norm(distal)
    if distal[2] > 0.9:
        return arm
    aligned = np.asarray(rays) @ distal > 0.75
    if not aligned.any():
        return arm
    distal = np.mean(np.asarray(rays)[aligned], axis=0)
    distal /= np.linalg.norm(distal)
    # Ignore lateral mounting offsets in the phalanx origins.
    cardinal = np.eye(3)[np.argmax(abs(distal))]
    if abs(cardinal @ distal) > 0.975:
        distal = np.sign(cardinal @ distal) * cardinal
    opened = arm.opened()
    bent = opened + 0.08 * (arm.closed() - opened)
    delta = (_pad_centers(arm, bent) - _pad_centers(arm, opened)) @ arm.canonical_to_palm
    curl = np.mean(delta[aligned], axis=0)
    curl -= distal * (distal @ curl)
    if np.linalg.norm(curl) < 1e-5:
        return arm
    curl /= np.linalg.norm(curl)
    basis = np.stack((curl, np.cross(distal, curl), distal))
    reach = np.max(np.asarray(arm.open_tips_palm_m) @ distal)
    return replace(arm, canonical_to_palm=basis, finger_reach_m=max(0.02, reach))


def _arms(spec, obs, cache=None):
    if cache is not None and cache.templates:
        return cache.templates
    arms = tuple(_pad_frame(a) for a in arms_for(spec, obs, 2, geometry_only=True))
    if cache is not None:
        cache.templates = arms
    return arms


def _shape_pads(arm, hand, outer_travel, inner_travel, cache=None):
    key = (tuple(arm.indices), hand.tobytes(), outer_travel, inner_travel)
    if cache is not None and key in cache.shapes:
        return cache.shapes[key].copy()
    tips = np.array(arm.open_tips_palm_m) @ arm.canonical_to_palm.T
    long = tips[:, 2] > 0.7 * arm.finger_reach_m
    if not long.any():
        return hand
    mid = np.mean(tips[long, 1])
    goal = tips.copy()
    active = []
    for i, (tip, path) in enumerate(zip(tips, arm.finger_paths)):
        if long[i] and path:
            outer = abs(tip[1] - mid) > 0.021
            goal[i, [0, 2]] += outer_travel if outer else inner_travel
            active.extend(path)
    if not active:
        return hand
    out = hand.copy()
    idx = np.array(sorted(set(active)), dtype=int)
    lo, hi = arm.limits[arm.arm_dof + idx].T

    def error(q):
        return ((_pad_centers(arm, q) - goal)[long] * [1.0, 0.25, 0.8]).reshape(-1)

    eye = np.eye(len(hand))[idx]
    for _ in range(9):
        if not _available(cache):
            break
        residual = error(out)
        if max(abs(residual)) < 0.001:
            break
        jac = np.stack([(error(out + 0.0001 * step) - residual) / 0.0001 for step in eye], axis=1)
        reg = 0.00004
        diff = np.linalg.solve(
            jac.T @ jac + reg * np.eye(len(idx)), jac.T @ residual + reg * (out[idx] - hand[idx])
        )
        out[idx] = np.clip(out[idx] - np.clip(diff, -0.22, 0.22), lo, hi)
    if cache is not None:
        cache.shapes[key] = out.copy()
    return out


def _local_ik(arm, point, rotation, seed):
    q = solve_independent_dls_ik(
        arm.chain, seed, point, rotation, arm.base, joint_limits_rad=arm.limits[:arm.arm_dof],
        limit_margin_rad=0.0, tol=1e-7, max_iters=45,
    )
    p, r = forward_kinematics(arm.chain, q, arm.base)
    return q, np.linalg.norm(p - point) + 0.25 * np.linalg.norm(r - rotation)


def _wrist_preload(arm, opened, distal):
    """Take up elastic rotation of a common wrist in the pad closure direction."""
    used = {i for path in arm.finger_paths for i in path}
    extra = np.zeros_like(opened)
    if not distal.any() or not opened.size:
        return extra
    start = _pad_centers(arm, opened)[distal, 0]
    for i, (low, high) in enumerate(arm.limits[arm.arm_dof:]):
        if i in used or high - low < 1e-5:
            continue
        probe = opened.copy()
        step = np.clip(high - opened[i] if high - opened[i] > 0.02 else low - opened[i], -0.04, 0.04)
        if abs(step) < 1e-5:
            continue
        probe[i] += step
        ray = (_pad_centers(arm, probe)[distal, 0] - start) / step
        gain = np.median(ray)
        if abs(gain) > 0.04 and np.all(ray * gain > 0):
            extra[i] = np.clip(0.045 / gain, low - opened[i], high - opened[i])
    return extra


def _contact_path(
    arm,
    direction,
    contact,
    spec,
    travel,
    flex=0.19,
    tilt=0.0,
    floor_gap=0.0025,
    *,
    hook=False,
    scoop=False,
    cradle=False,
    reserve=0.0,
    report,
    cache,
):
    yaw = np.arctan2(-direction[1], -direction[0])
    opened = arm.opened()
    flexed = curl_from_limits(arm.limits[arm.arm_dof :], arm.finger_paths)
    closed = opened + flex * (flexed - opened)
    # Keep the initial pad sweep small enough to leave space for insertion.
    distal = np.asarray(arm.open_tips_palm_m) @ arm.canonical_to_palm[2] > 0.7 * arm.finger_reach_m
    if distal.any():
        stroke = (_pad_centers(arm, closed) - _pad_centers(arm, opened))[distal, 0]
        if np.median(stroke) > 0.032:
            flex *= 0.026 / np.median(stroke)
            closed = opened + flex * (flexed - opened)
    lifted = closed.copy()
    if scoop or cradle:
        # Keep outside pads extended beside the lip until the center pads lift it.
        tips = np.asarray(arm.open_tips_palm_m) @ arm.canonical_to_palm.T
        long = tips[:, 2] > 0.7 * arm.finger_reach_m
        mid = np.mean(tips[long, 1]) if long.any() else 0.0
        late = []
        for finger, pad, path in zip(long, tips, arm.finger_paths):
            if finger and abs(pad[1] - mid) > 0.021:
                idx = list(path)
                late.extend(path)
                if scoop:
                    closed[idx] = opened[idx] + 0.04 * (flexed[idx] - opened[idx])
        # Seat the outer pads below the center pair as the wrists retreat.
        for tip, path in zip(tips, arm.finger_paths):
            if tip[2] < 0.7 * arm.finger_reach_m or not path:
                continue
            for j in path:
                value = 0.55 if j in late else (0.43 if hook else 0.45)
                if j == path[-1]:
                    value = 0.31 if j in late else 1.05
                lifted[j] = np.clip(
                    opened[j] + value * (flexed[j] - opened[j]), *arm.limits[arm.arm_dof + j]
                )
        if hook or cradle:
            lifted = _shape_pads(arm, lifted, (0.059, -0.022 + reserve * 1.6), (0.062, -0.044), cache)
        else:
            lifted = _shape_pads(arm, lifted, (0.060, -0.020), (0.068, -0.052), cache)
    preload = _wrist_preload(arm, opened, distal)
    if np.any(preload):
        # Sliding along the table before reaching the rim can load the wrist
        # in the wrong direction. Leave room to sweep the pads inward.
        if scoop:
            tilt = 17.0
            travel -= 0.012
            floor_gap = 0.001
        else:
            floor_gap = max(floor_gap, 0.0018)
        closed += preload
        lifted += preload
    pts, radii = arm.collision_spheres(opened)
    curled, curled_radii = arm.collision_spheres(closed)
    if not len(pts) or not len(curled):
        raise ValueError("missing hand collision geometry")
    tips = np.array(arm.open_tips_palm_m)
    pads = tips[distal] if distal.any() else tips
    center = pads.mean(axis=0)
    # A wrist near its flexion limit can still reach the edge with the
    # distal axis leaning away from the arm base. Keep curl facing inward.
    approach = contact - arm.base.xyz_m
    lateral = grasp_approach_basis(yaw, 0)[0][:, 1]
    roll_sign = -np.sign(approach @ lateral)
    if floor_gap < 0:
        # For a long distal phalanx the reported tip may be well above the
        # actual pad. Lean it inward so its lower end engages the lip first.
        extension = np.max(pts @ arm.canonical_to_palm[2] + radii) - arm.finger_reach_m
        tilt += np.clip((extension - 0.025) * 450, 0, 15)
        # On nearly level rows a high pad can slide onto the thin floor of
        # the carrier. Limit insertion to the loaded width of the lowest pads.
        lengths = pads @ arm.canonical_to_palm[2]
        if np.ptp(lengths) < 0.012:
            travel -= 0.009
            # When the tip origin is already at the end of a short pad,
            # reserve some of its radius for sliding along the edge.
            floor_gap -= np.clip(extension - 0.005, 0.0, 0.002)
    angles = [(p, 0, 0) for p in dict.fromkeys((tilt, 0.0, 8.0, 15.0))]
    angles.extend((p, roll_sign * r, roll_sign * y) for p, r, y in (
        (12, 16, 0), (20, 26, 0), (24, 36, 0), (30, 44, 0),
        (10, 28, 20), (12, 40, 30), (25, 40, 25), (42, 30, 20),
        (35, 0, 0), (50, 0, 0), (-15, 0, 0), (-28, 0, 0),
    ))
    for pitch, roll, turn in angles:
        if not _available(cache):
            raise ValueError("IK search deadline")
        basis = grasp_approach_basis(yaw + np.deg2rad(turn), pitch)[0]
        rotation = basis @ euler_xyz_to_matrix(np.deg2rad(roll), 0, 0) @ arm.canonical_to_palm
        if floor_gap < 0 and not roll and not turn:
            # Level staggered rows when the lowest pads all lie to one side
            # of the center of support. Keep the row centered on the rim.
            row = (pads - center) @ rotation.T
            tangent = np.cross(direction, [0.0, 0.0, 1.0])
            along = row @ tangent
            low = row[:, 2] <= row[:, 2].min() + 0.005
            bias = abs(np.mean(along[low]))
            if bias > 0.022:
                slope = along @ row[:, 2] / max(along @ along, 1e-6)
                angle = np.arctan(slope) * np.clip((bias - 0.022) / 0.010, 0, 1)
                # Rotate about the horizontal span axis in world coordinates.
                x, y, _ = direction
                skew = np.array([[0., 0., y], [0., 0., -x], [-y, x, 0.]])
                rotation = (np.eye(3) + np.sin(angle) * skew +
                            (1 - np.cos(angle)) * (skew @ skew)) @ rotation
        palm_pos = contact + 0.035 * direction - rotation @ center
        lowest = min((pts @ rotation[2] - radii).min(), (curled @ rotation[2] - curled_radii).min())
        floor = spec.table_height_m + floor_gap - lowest
        # A table-limited approach leaves less pad area on the end face.
        extra = np.clip(floor - palm_pos[2], 0.0, 0.005)
        palm_pos[2] = max(palm_pos[2], floor)
        try:
            if pitch == tilt and not roll and not turn:
                grasp, error = arm.solve(palm_pos, rotation)
            else:
                grasp, error = _local_ik(arm, palm_pos, rotation, arm.current[:arm.arm_dof])
        except SOLVER_ERRORS:
            continue
        if error > 0.004:
            report("grasp", False, "palm IK", error, palm_pos[2] + lowest - spec.table_height_m)
            continue

        def waypoint(point, frame, seed):
            q, residual = _local_ik(arm, point, frame, seed)
            if residual > 0.006:
                report("waypoint", False, "IK residual", residual, point[2] + lowest - spec.table_height_m)
                raise ValueError("unreachable palm waypoint")
            return q

        try:
            pre = waypoint(palm_pos + np.array([0.0, 0.0, 0.08]), rotation, grasp)
            reach = waypoint(palm_pos + np.array([0.0, 0.0, 0.16]), rotation, pre)
            pinch = palm_pos - (travel + extra) * direction
            close = waypoint(pinch, rotation, grasp)
            gaps = check_pose_clearance(
                arm.embodiment,
                np.r_[close, closed],
                table_height_m=spec.table_height_m,
                fixtures=spec.fixtures,
            )
            gap = min(gaps["min_table_clearance_m"], gaps["min_fixture_clearance_m"])
            if gap < -0.017:
                report("close", False, "deep interference", error, gap)
                continue
            destination = pinch + np.array([0.0, 0.0, 0.15 if scoop else 0.16])
            if scoop:
                destination += direction * (0.028 if hook or cradle else 0.014 if floor_gap < 0 else 0.032)
            lift = waypoint(destination, rotation, close)
        except SOLVER_ERRORS:
            continue
        report("close", True, "contact path", error, gap)
        return (
            np.r_[reach, opened],
            np.r_[pre, opened],
            np.r_[grasp, opened],
            np.r_[close, closed],
            np.r_[lift, lifted],
        )
    raise ValueError("unreachable bimanual contact")


def _straight_wall_path(
    chunks: tuple[ActionChunk, ...], arms: tuple[Arm, ...], hz: float, close_s: float, lift_s: float
) -> tuple[ActionChunk, ...]:
    # A thin edge concentrates contact on fewer pads. Slow the inward
    # approach without stretching the loaded portion of the lift.
    result = list(chunks)
    for index, nodes, duration in ((3, 13, close_s), (4, 21, lift_s)):
        chunk = chunks[index]
        rows = np.array(chunk.targets_rad)
        n = max(len(rows), round(hz * duration))
        initial = np.array(result[index - 1].targets_rad[-1])
        phase = smoothstep_quintic(n)
        rows = initial + phase[:, None] * (rows[-1] - initial)
        knots = np.linspace(0.0, 1.0, nodes)
        for arm in arms:
            indices = arm.indices[: arm.arm_dof]
            start = np.array(chunks[index - 1].targets_rad[-1])[indices]
            end = rows[-1, indices]
            p, r = forward_kinematics(arm.chain, start, arm.base)
            goal, _ = forward_kinematics(arm.chain, end, arm.base)
            targets = p + knots[:, None] * (goal - p)
            seeds = start + knots[:, None] * (end - start)
            path = solve_independent_dls_ik(
                arm.chain,
                seeds,
                targets,
                r,
                arm.base,
                joint_limits_rad=arm.limits[: arm.arm_dof],
                limit_margin_rad=0.0,
                tol=1e-8,
            )
            path[0], path[-1] = start, end
            actual, _ = forward_kinematics(arm.chain, path, arm.base)
            if np.max(np.linalg.norm(actual - targets, axis=1)) > 0.003:
                return chunks
            samples = cubic_spline_eval(knots, path, phase)
            if motion_scale(samples, start, hz, 1.0, 5.0, 40.0) > 1.0 or np.any(
                samples != np.clip(samples, *arm.limits[: arm.arm_dof].T)
            ):
                return chunks
            rows[:, indices] = samples
        result[index] = replace(chunk, targets_rad=tuple(map(tuple, rows)), duration_s=n / hz)
    return tuple(result)


def _support_lip(straight, arms, delay):
    """Synchronize a delayed outer finger flexion on both sides of the carrier."""
    loaded = []
    for chunk in straight:
        if not chunk.action_id.endswith(":lift"):
            loaded.append(chunk)
            continue
        rows = np.array(chunk.targets_rad)
        n = len(rows)
        u = np.clip(np.arange(1, n + 1) / n, 0.0, 1.0)
        for arm in arms:
            tips = np.array(arm.open_tips_palm_m) @ arm.canonical_to_palm.T
            distal = tips[:, 2] > 0.7 * arm.finger_reach_m
            if not distal.any():
                continue
            mid = np.mean(tips[distal, 1])
            for tip, path in zip(tips, arm.finger_paths):
                if tip[2] > 0.7 * arm.finger_reach_m and abs(tip[1] - mid) > 0.021:
                    idx = arm.indices[arm.arm_dof + np.array(path, dtype=int)]
                    t = np.clip((u - delay) / (1.0 - delay), 0.0, 1.0)
                    ramp = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
                    start = np.asarray(loaded[-1].targets_rad[-1])[idx]
                    rows[:, idx] = start + ramp[:, None] * (rows[-1, idx] - start)
        loaded.append(replace(chunk, targets_rad=tuple(map(tuple, rows))))
    return tuple(loaded)


def _curl_on_lift(chunks, arms, fraction, hz):
    """Keep closure continuous through lift and the subsequent feedback motion."""
    if fraction <= 0.0:
        return chunks
    updated = []
    for chunk in chunks:
        stage = chunk.action_id.split(":")[-1]
        if stage in ("lift", "hold"):
            rows = np.array(chunk.targets_rad)
            ramp = smoothstep_quintic(len(rows)) if stage == "lift" else np.ones(len(rows))
            for arm in arms:
                local = arm.distal_local_indices()
                if not local.size:
                    continue
                finger = arm.indices[local]
                flexed = curl_from_limits(arm.limits[arm.arm_dof :], arm.finger_paths)
                delta = flexed[local - arm.arm_dof] - rows[-1, finger]
                start = rows[0, finger]
                rows[:, finger] += ramp[:, None] * fraction * delta
                if (
                    stage == "lift"
                    and motion_scale(
                        rows[:, finger],
                        start,
                        hz,
                        arm.hand_speed_rad_s(local),
                        _HAND_ACCEL_RAD_S2,
                        _HAND_JERK_RAD_S3,
                    )
                    > 1.0
                ):
                    return chunks
            chunk = replace(chunk, targets_rad=tuple(map(tuple, rows)))
        updated.append(chunk)
    return tuple(updated)


def _rails(target):
    """Identify matching outer bars by coincident planar ends in object coordinates."""
    if not target.vertices_local_m:
        return None
    pts = np.asarray(target.vertices_local_m)
    ends = []
    for side in (-1.0, 1.0):
        y = side * pts[:, 1]
        band = pts[y > y.max() - 0.0005]
        if len(band) < 4:
            return None
        lo, hi = band.min(axis=0), band.max(axis=0)
        if hi[0] - lo[0] < 0.045 or hi[2] - lo[2] > 0.032:
            return None
        ends.append((lo, hi))
    (a, b), (c, d) = ends
    if np.max(abs((a + b - c - d)[[0, 2]])) > 0.004:
        return None
    half = np.ptp(pts[:, 1]) / 2
    throat = pts[np.abs(pts[:, 0]) < 0.28 * (b[0] - a[0])]
    if len(throat) and np.any((np.abs(throat[:, 1]) > 0.80 * half) & (np.abs(throat[:, 1]) < 0.88 * half)):
        return None
    return (a + b + c + d) * 0.25, b - a


def _rim_center(target, normal, lateral, radius, span):
    """Bias the row toward a tall part of the rim while spanning the load center."""
    cloud = np.asarray(target.vertices_local_m) @ quat_wxyz_to_matrix(target.pose_world.quat_wxyz).T
    height = cloud[:, 2] - cloud[:, 2].min()
    high = (cloud @ normal > radius - 0.016) & (height > 0.6 * height.max())
    x = cloud[high] @ lateral
    if not x.size:
        return 0.0
    nearest = x[np.argmin(abs(x))]
    return np.clip(nearest, -span * 0.52, span * 0.52)


def _edge_pair(target, arms, span, cache=None, *, corners=False):
    rot = quat_wxyz_to_matrix(target.pose_world.quat_wxyz)
    cloud = np.array(target.vertices_local_m) @ rot.T
    oblique = _contact_schedule(target) == "slope"
    overhang = _contact_schedule(target) == "oblique"
    axis = rot[:, 1].copy()
    axis[2] = 0.0
    if np.linalg.norm(axis) < 1e-6:
        axis = np.subtract(arms[1].base.xyz_m, arms[0].base.xyz_m)
        axis[2] = 0.0
    axis /= max(np.linalg.norm(axis), 1e-6)
    best = None
    for theta in np.deg2rad(np.arange(-40.0, 41.0, 2.0)):
        if not _available(cache):
            raise ValueError("edge search deadline")
        normal = euler_xyz_to_matrix(0.0, 0.0, theta) @ axis
        tangent = np.cross(normal, [0.0, 0.0, 1.0])
        x = cloud @ tangent
        y = cloud @ normal
        cost = (0.34 if oblique else 0.011) * abs(theta)
        if overhang:
            cost = 0.32 * abs(theta - (0.28))
        ends = []
        for sign in (-1.0, 1.0):
            outward = y * sign
            radius = outward.max()
            cap = outward > radius - 0.010
            lower = x[cap].min()
            upper = x[cap].max()
            pad_center = np.clip(0.0, lower, upper)
            cost += abs(pad_center) + 0.55 * max(0.0, span * 0.70 - (upper - lower))
            cost += 0.28 * abs(upper + lower)
            z = cloud[cap, 2]
            if overhang:
                base = cloud[:, 2] <= np.min(cloud[:, 2]) + 0.32 * np.ptp(cloud[:, 2])
                edge = outward - 0.1 * abs(x)
                cost -= min(0.035, edge.max() - edge[base].max()) + 0.18 * min(0.05, z.max())
            ends.append((radius, pad_center, z.min(), z.max()))
        cost += 0.65 * abs(ends[0][1] - ends[1][1])
        cost += 0.14 * abs(ends[0][0] - ends[1][0])
        if corners:
            # Prefer two high points on a line through the carrier center.
            # The force then passes through the load even on a narrow rim.
            cost = sum(abs(x) - radius for radius, x, _, _ in ends)
            cost -= 2.0 * min(z1 for _, _, _, z1 in ends)
        if best is None or cost < best[0]:
            best = cost, normal, tangent, ends
    _, normal, tangent, ends = best
    if np.subtract(arms[0].base.xyz_m, arms[1].base.xyz_m) @ normal > 0.0:
        normal = -normal
        ends.reverse()
    return normal, tangent, ends


def _surface_mode(target):
    bars = _rails(target)
    if bars is not None:
        center, size = bars
        bottom = np.min(np.asarray(target.vertices_local_m)[:, 2])
        return "shallow_rail" if center[2] - bottom < 1.4 * size[2] else "rail"
    if not target.vertices_local_m:
        return "wide"
    size = np.ptp(np.asarray(target.vertices_local_m), axis=0)
    width, length, height = size
    if width >= 0.95 * length:
        return "wide"
    if height < 0.065:
        return "flat"
    if width < 0.6 * length and height < 0.85 * width:
        return "narrow"
    if height >= 0.8 * width:
        return "tall"
    return "wall"


def _pad_drop(arm, cache=None):
    """Available depth of the outer hooks below a loaded central pad row."""
    tips = np.array(arm.open_tips_palm_m) @ arm.canonical_to_palm.T
    long = tips[:, 2] > 0.7 * arm.finger_reach_m
    if not long.any():
        return 0.0
    outer = long & (abs(tips[:, 1] - tips[long, 1].mean()) > 0.021)
    middle = long & ~outer
    if not middle.any() or not outer.any():
        return 0.0
    opened = arm.opened()
    flexed = curl_from_limits(arm.limits[arm.arm_dof :], arm.finger_paths)
    q = opened + 0.185 * (flexed - opened)
    for edge, finger, path in zip(outer, long, arm.finger_paths):
        if finger and path:
            for j in path:
                fraction = (0.31 if edge else 1.05) if j == path[-1] else (0.55 if edge else 0.45)
                q[j] = np.clip(opened[j] + fraction * (flexed[j] - opened[j]), *arm.limits[arm.arm_dof + j])
    q = _shape_pads(arm, q, (0.059, -0.022), (0.062, -0.044), cache)
    pads = _pad_centers(arm, q)
    return pads[outer, 2].min() - pads[middle, 2].max()


def _contact_schedule(target, arms=(), cache=None):
    """Use a longer compression ramp on short faces and high-aspect loads."""
    mode = _surface_mode(target)
    if not target.vertices_local_m:
        return "standard"
    width, length, height = np.ptp(np.asarray(target.vertices_local_m), axis=0)
    slope = abs(quat_wxyz_to_matrix(target.pose_world.quat_wxyz)[2, 0])
    if mode == "flat":
        return "scoop"
    if height < 0.065 and width > 0.7 * length and slope < 0.08:
        return "scoop"
    if mode == "shallow_rail":
        return "hook"
    if mode == "rail":
        if height < 0.16 * length and slope > 0.04:
            return "standard"
        return "soft" if height < 0.4 * length else "standard"
    if mode == "tall" and slope > 0.10:
        return "oblique"
    if mode == "tall" and height > 0.75 * length:
        # Reserve the lateral displacement of the top edge at three degrees
        # of tilt. If a pad cannot stay below the base, use a wall grasp.
        if (
            arms
            and slope < 0.04
            and min(_pad_drop(arm, cache) for arm in arms) > 0.5 * height * np.tan(np.deg2rad(3.0))
        ):
            return "cradle"
        return "soft"
    if mode == "narrow" and slope > 0.4:
        return "slope"
    return "standard"


def plan_bimanual_grasp(spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
                        debug=None, cache=None, *, retry_from=None):
    if target.handle_id not in spec.target_handles or target.pose_world is None:
        raise ValueError("invalid target")
    arms = _arms(spec, obs, cache)

    def report(phase, accepted, reason, error, gap):
        if debug is not None:
            debug(phase, accepted, reason, {
                "ik_mm": float(1000 * error), "clearance_mm": float(1000 * gap),
                "steps_left": float(obs.remaining_budget.max_steps),
            })

    if retry_from is not None:
        arms = tuple(replace(a, current=retry_from[a.indices]) for a in arms)
        return _plan(spec, obs, target, arms, False, report, cache, retry_from)
    rail = _rails(target)
    if rail is not None:
        offset, _ = rail
        height = target.pose_world.xyz_m[2] + offset[2] - spec.table_height_m
        if height < 0.032:
            try:
                return _plan(spec, obs, target, arms, True, report, cache)
            except SOLVER_ERRORS:
                pass
    return _plan(spec, obs, target, arms, False, report, cache)


def _plan(
    spec,
    obs,
    target,
    arms,
    low_bar,
    report,
    cache,
    retry_from=None,
) -> tuple[ActionChunk, ...]:
    if target.handle_id not in spec.target_handles or target.pose_world is None:
        raise ValueError("invalid target")
    if target.vertices_local_m:
        if not np.isfinite(np.asarray(target.vertices_local_m)).all():
            raise ValueError("nonfinite target geometry")
        low, high = compute_bounds(target.vertices_local_m)
    elif target.bbox_extents_m:
        high = np.asarray(target.bbox_extents_m) / 2
        low = -high
    else:
        raise ValueError("missing target geometry")
    rotation = quat_wxyz_to_matrix(target.pose_world.quat_wxyz)
    axis = rotation[:, 1]
    distance = (high[1] - low[1]) / 2
    shift, depth, travel, curl, inclination, thin = _grasp_parameters(
        target.pose_world,
        spec.table_height_m,
    )
    # A pitched object can roll as it leaves the table. Split the difference
    # between level contacts and following the full end-to-end height offset.
    level = 0.55 * inclination
    sign = 1 if (np.subtract(arms[0].base.xyz_m, arms[1].base.xyz_m) @ axis) >= 0 else -1
    # Bias narrow grasps toward the far edge, keeping the pad row on the face.
    spans = []
    for arm in arms:
        tips = np.asarray(arm.open_tips_palm_m) @ arm.canonical_to_palm.T
        pads = tips[tips[:, 2] > 0.7 * arm.finger_reach_m]
        if pads.size:
            spans.append(np.ptp(pads[:, 1]))
    span = max(spans, default=0.0)
    width = high[0] - low[0]
    margin = max(0.0, (width - span) / 2 - 0.002)
    base_center = np.mean([arm.base.xyz_m for arm in arms], axis=0)
    far_side = np.sign((target.pose_world.xyz_m - base_center) @ rotation[:, 0])
    bias = far_side * np.clip(span - 0.55 * width, 0.0, margin)

    def contact_path(*args, **kwargs):
        return _contact_path(*args, **kwargs, report=report, cache=cache)

    paths = []
    speed = 0.88
    mode = _surface_mode(target)
    schedule = _contact_schedule(target, arms, cache)
    retry = retry_from is not None
    walls = detect_bimanual_mode(target) == "walls"
    # For an upright wall with accessible bottom pads, compute a cradle
    # endpoint while retaining the initial full-row pinch.
    low_pinch = walls and schedule in ("standard", "soft") and (
        target.pose_world.xyz_m[2] - spec.table_height_m < .055
    )
    if retry:
        schedule = "cradle"
    travel_adjust, flex_scale = 0.0, 1.0
    close_s = 0.99 + 0.26 * thin
    if schedule == "soft":
        close_s, travel_adjust, flex_scale = 1.49 + 0.15 * thin, -0.002, 0.90
    elif schedule in ("hook", "scoop", "cradle"):
        close_s = 1.51 if schedule == "cradle" else 1.42
    elif schedule == "slope":
        close_s = 1.56
    if retry or schedule == "scoop" or mode not in ("rail", "wide"):
        corners = retry and mode == "flat"
        axis, lateral, edges = _edge_pair(target, arms, span, cache, corners=corners)
        staggered = mode == "tall" and abs(edges[0][3] - edges[1][3]) > .09
        curl = max(curl, 0.32) if mode == "wall" else 0.82
        for arm, normal, (radius, x, z0, z1) in zip(arms, (-axis, axis), edges):
            if schedule in ("hook", "scoop", "cradle"):
                cradle = schedule == "cradle"
                reserve = (
                    max(0.0, (high[2] - low[2]) * np.tan(np.deg2rad(3.0)) - _pad_drop(arm, cache))
                    if cradle
                    else 0.0
                )
                contact = (
                    np.asarray(target.pose_world.xyz_m)
                    + radius * normal
                    + (x * 0.55 - (0.004 - 0.49 * reserve if cradle else 0.0)) * lateral
                )
                contact[2] -= 0.5 * (high[2] - low[2])
                shallow = mode == "flat"
                if corners:
                    contact[2] = spec.table_height_m + .014
                elif shallow:
                    contact += 0.22 * _rim_center(target, normal, lateral, radius, span) * lateral
                stroke = 0.036 if cradle else 0.042 if shallow else 0.039
                if retry:
                    stroke = (0.042 if shallow else travel) + 0.012
                paths.append(
                    contact_path(
                        arm,
                        normal,
                        contact,
                        spec,
                        stroke,
                        0.185 if cradle else 0.16 if shallow else 0.22,
                        4.0 if cradle else 12.0 if shallow else 0.0,
                        -0.0015 if shallow and not retry else 0.003,
                        hook=schedule == "hook",
                        cradle=cradle,
                        reserve=reserve,
                        scoop=True,
                    )
                )
            elif schedule == "slope":
                contact = (
                    np.asarray(target.pose_world.xyz_m) + radius * normal + (x * 0.55 - 0.028) * lateral
                )
                contact[2] -= 0.018
                paths.append(contact_path(arm, normal, contact, spec, 0.032, 0.14, 0.0, 0.003))
            else:
                contact = (
                    np.asarray(target.pose_world.xyz_m)
                    + radius * normal
                    + (x * 0.55 - 0.004) * lateral
                )
                if schedule == "oblique":
                    contact[2] += min(-0.022, z1 - 0.022)
                    travel_adjust = 0.0
                else:
                    contact[2] += min(-0.012, z1 - 0.027)
                    if staggered:
                        # Center the row on the material inside each overhang.
                        cloud = np.asarray(target.vertices_local_m) @ rotation.T
                        along = cloud @ lateral
                        edge = (cloud @ normal > .35 * radius) & (abs(along) < .065)
                        if edge.any():
                            contact += np.clip(np.median(along[edge]), -.03, .03) * lateral
                paths.append(
                    contact_path(arm, normal, contact, spec, 0.041 + travel_adjust, 0.19 * flex_scale,
                                 0.0, cradle=low_pinch)
                )
    else:
        flex, tilt, floor_gap = 0.19, 0.0, 0.0025
        if low_bar:
            bias, travel, curl = 0.007, 0.034, 0.75
            flex, tilt, floor_gap, speed = 0.26, -10.0, 0.003, 0.75
        for arm, direction in zip(arms, (sign * axis, -sign * axis)):
            contact = np.array(target.pose_world.xyz_m) + distance * direction
            contact[:2] += (bias + np.clip(shift, -margin, margin)) * rotation[:2, 0]
            end_rise = distance * direction[2]
            contact[2] = max(spec.table_height_m, contact[2] - depth - level * end_rise)
            direction = direction.copy()
            direction[2] = 0.0
            paths.append(
                contact_path(
                    arm,
                    direction,
                    contact,
                    spec,
                    travel + travel_adjust,
                    flex * flex_scale,
                    tilt,
                    floor_gap,
                    cradle=low_pinch,
                )
            )
    names = ("reach", "pregrasp", "grasp", "close", "lift")
    if not _available(cache):
        raise ValueError("trajectory deadline")
    if retry:
        # Start just outside the object. Skip the long reach from home.
        order = np.argsort(np.concatenate([a.indices for a in arms]))
        start = retry_from
        straight = []
        for name, points, count in zip(names[2:], list(zip(*paths))[2:], (55, 84, 110)):
            end = np.concatenate(points)[order]
            rows = start + smoothstep_quintic(count)[:, None] * (end - start)
            straight.append(ActionChunk(f"{obs.obs_seq}:{name}", obs.obs_seq, tuple(map(tuple, rows)),
                                        count / spec.control_hz, spec.robot_names, spec.joint_names))
            start = end
        straight.append(replace(straight[-1], action_id=f"{obs.obs_seq}:hold",
                                targets_rad=(tuple(start),) * 135, duration_s=135 / spec.control_hz))
    else:
        phases = [(name, np.concatenate(rows)) for name, rows in zip(names, zip(*paths))]
        chunks = trajectory(spec, obs, arms, phases, arm_speed=speed)
        straight = _straight_wall_path(
            chunks, arms, spec.control_hz, close_s, 1.56 if schedule in ("hook", "scoop", "cradle") else 1.34
        )
        if sum(len(c.targets_rad) for c in straight) > obs.remaining_budget.max_steps:
            straight = chunks
        if walls:
            # Reserve the second approach by shortening only the unloaded reach.
            reach = straight[0]
            spare = obs.remaining_budget.max_steps - sum(len(c.targets_rad) for c in straight[:4])
            count = max(round(.58 * len(reach.targets_rad)), len(reach.targets_rad) + spare - 620)
            if count < len(reach.targets_rad):
                order = np.argsort(np.concatenate([a.indices for a in arms]))
                start = np.concatenate([a.current for a in arms])[order]
                rows = start + smoothstep_quintic(count)[:, None] * (reach.targets_rad[-1] - start)
                straight = (replace(reach, targets_rad=tuple(map(tuple, rows)), duration_s=count/spec.control_hz),
                            *straight[1:])
    if schedule in ("hook", "scoop"):
        # Load a compliant wrist only once the pads are level with the lip.
        rows = np.array(straight[3].targets_rad)
        for arm in arms:
            free = set(range(arm.hand_dof)) - {j for path in arm.finger_paths for j in path}
            for j in free:
                index = arm.indices[arm.arm_dof + j]
                begin = straight[2].targets_rad[-1][index]
                ramp = np.clip((np.arange(1, len(rows) + 1) / len(rows) - 0.53) / 0.47, 0, 1)
                rows[:, index] = begin + ramp**2 * (3 - 2 * ramp) * (rows[-1, index] - begin)
        straight = (*straight[:3], replace(straight[3], targets_rad=tuple(map(tuple, rows))), *straight[4:])
    if schedule in ("hook", "scoop", "cradle"):
        straight = _support_lip(straight, arms, 0.13 if schedule in ("hook", "cradle") else 0.08)
    elif not low_pinch:
        straight = _curl_on_lift(straight, arms, curl, spec.control_hz)
    rows = np.vstack([chunk.targets_rad for chunk in straight])
    for arm in arms:
        q = np.vstack((np.tile(arm.current, (3, 1)), rows[:, arm.indices]))
        if not _safe_path(spec, arm, q, report):
            raise ValueError("unsafe bimanual trajectory")
    spacing = pair_clearance(arms, rows)
    if spacing < 0.01:
        report("spacing", spacing > -0.017, "pair clearance", 0.0, spacing)
        if spacing <= -0.017:
            raise ValueError("insufficient arm spacing")
    return straight


def _safe_path(spec, arm, q, debug=None):
    """Allow conservative sphere overlap while screening joint limits and deep collisions."""
    hz = spec.control_hz
    report = verify_waypoints_kinematics(
        arm.embodiment,
        q,
        dt_s=1.0 / hz,
        arm_vel_limit_rad_s=1.0,
        table_height_m=spec.table_height_m,
        fixtures=spec.fixtures,
        sample_stride=5,
    )
    clearance = min(report.min_table_clearance_m, report.min_fixture_clearance_m)
    safe = report.min_joint_margin_rad >= -1e-6 and clearance >= -0.017
    if not safe and debug is not None:
        debug("sweep", False, "joint limit or deep interference", 0.0, clearance)
    return safe


def apply_bimanual_catch_up(
    spec: TaskPublicSpec,
    obs: ObservationFrame,
    initial_z_m: float,
    hold_chunk: ActionChunk,
) -> ActionChunk:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    target = next((o for o in obs.objects if o.handle_id in spec.target_handles), None)
    if target is None or target.pose_world is None or target.pose_world.xyz_m[2] >= initial_z_m + 0.009:
        return hold_chunk
    arms = _arms(spec, obs)
    rows = np.array(hold_chunk.targets_rad, dtype=float)
    phase = smoothstep_quintic(len(rows))
    for arm in arms:
        local = arm.distal_local_indices()
        distal = arm.indices[local]
        if not len(local):
            continue
        flexed = curl_from_limits(arm.limits[arm.arm_dof :], arm.finger_paths)
        delta = np.clip(flexed[local - arm.arm_dof] - rows[-1, distal], -0.07, 0.07)
        rows[:, distal] += phase[:, None] * delta
        if (
            motion_scale(
                rows[:, distal],
                np.asarray(hold_chunk.targets_rad[0])[distal],
                spec.control_hz,
                arm.hand_speed_rad_s(local),
                _HAND_ACCEL_RAD_S2,
                _HAND_JERK_RAD_S3,
            )
            > 1.0
        ):
            return hold_chunk
    return replace(hold_chunk, targets_rad=tuple(map(tuple, rows)))


def apply_bimanual_pitch_follow(
    spec: TaskPublicSpec,
    obs: ObservationFrame,
    initial_pose: Pose7D,
    hold_chunk: ActionChunk,
) -> ActionChunk:
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    target = next((o for o in obs.objects if o.handle_id in spec.target_handles), None)
    if target is None or target.pose_world is None:
        return hold_chunk
    return balance_hold(
        spec, obs, replace(target, pose_world=initial_pose), target.pose_world, None, hold_chunk
    )


def balance_hold(spec, obs, target, measured, sensor, chunk, *, history=(), cache=None):
    handle = target.handle_id
    lift = measured.xyz_m[2] - target.pose_world.xyz_m[2]
    if lift < 0.06:
        return chunk
    rotation = quat_wxyz_to_matrix(measured.quat_wxyz)
    pitch = np.arctan2(rotation[0, 2], rotation[2, 2])
    _, _, _, curl, inclination, thin = _grasp_parameters(target.pose_world, spec.table_height_m)
    # The leveled grasp already rotates the load during ascent. Avoid
    # overcorrecting the residual pitch and unloading one of the end faces.
    gain = 1.02 + 0.2 * min(curl / 0.6, 1.0) * (1.0 - inclination)
    if abs(pitch) > 0.48:
        gain = 1.01
    correction = np.clip(-gain * pitch, -1.2, 1.2) if abs(pitch) > 0.025 else 0.0
    dz = np.zeros(len(spec.robot_names))
    relief = 0.0
    oblique = _contact_schedule(target) == "oblique"
    signed = 0.0
    if sensor:
        weight = max(0.1, 9.81 * sensor.mass_kg.get(handle, 0.0))
        if (
            sensor.fixture_contact_n.get(handle, 0.0) > 1.0
            or sensor.external_support_n.get(handle, 0.0) > 0.25 * weight
            or np.linalg.norm(sensor.linear_velocity_m_s.get(handle, (0.0, 0.0, 0.0))) > 0.12
        ):
            return chunk
        if all(handle in sensor.hand_contact_targets.get(robot, ()) for robot in spec.robot_names):
            up = np.array([sensor.hand_upward_force_n.get(robot, 0.0) for robot in spec.robot_names])
            net = np.array([sensor.hand_net_force_n.get(robot, 0.0) for robot in spec.robot_names])
            # Avoid rolling a light friction hold off the edge to correct
            # tilt when both hands already carry the object clear of support.
            if (lift > 0.12 and 0.4 * weight < min(net) and max(net) < weight
                    and sensor.external_support_n.get(handle, 0.0) <= 0.05
                    and sensor.fixture_contact_n.get(handle, 0.0) <= 0.05):
                return chunk
            if min(net) > 0.1 * weight:
                # Recover height lost to slip only under bilateral contact.
                imbalance = (up.mean() - up) / weight
                if oblique:
                    signed = np.sign(up[1] - up[0]) if up.max() > 0.005 else -np.sign(rotation[2, 1])
                dz += np.clip((0.17 if abs(pitch) > 0.48 else 0.155) - lift, 0.0, 0.036)
                if _surface_mode(target) == "narrow":
                    dz += np.clip(-0.012 * imbalance, -0.005, 0.005)
                else:
                    z_gain = 0.002 if _contact_schedule(target) == "hook" else 0.004
                    dz += np.clip(-z_gain * imbalance, -0.0025, 0.0025)
                # Reduce the moment from opposing normal forces only after lift.
                # Preserve a firm grip when either side is lightly loaded.
                if not curl and not correction and min(net) > 2.0 * weight and max(abs(imbalance)) > 0.2:
                    relief = min(0.005, 0.02 * max(abs(imbalance)))
    hz = spec.control_hz
    settle = round(1.07 * hz)
    n = min(round((2.38 if abs(pitch) > 0.48 else 1.55) * hz), obs.remaining_budget.max_steps - settle)
    if n < 0.4 * hz:
        return chunk
    start = np.asarray(chunk.targets_rad[0])
    previous = np.asarray(history) if len(history) else np.tile(start, (3, 1))
    arms = _arms(spec, obs, cache)
    # Estimate each palm's height error along the observed end-to-end axis.
    # Use less differential travel on thin edges to keep both pads engaged.
    outward = rotation[:, 1]
    center = np.asarray(measured.xyz_m)
    level_gain = 0.7 - 0.35 * thin
    knots = np.linspace(0.0, 1.0, 11)
    phase = smoothstep_quintic(n)
    if abs(pitch) > 0.48:
        t = np.arange(1, n + 1) / n
        s = np.minimum(t, 1.0 - t)
        ramp = 0.39
        u = s / ramp
        d = np.where(u < 1.0, ramp * u**3 * (2.0 - 2.0 * u + 0.6 * u**2), s - 0.4 * ramp) / (
            1.0 - 0.8 * ramp
        )
        phase = np.where(t < 0.5, d, 1.0 - d)
    for scale in (1.0, 0.8, 0.6, 0.4, 0.2):
        if not _available(cache):
            return chunk
        if oblique:
            turns = np.array(
                [euler_xyz_to_matrix(signed * (0.046) * u, correction * u, 0.0) for u in scale * knots]
            )
        else:
            turns = np.array([euler_xyz_to_matrix(0.0, angle, 0.0) for angle in correction * scale * knots])
        rows = np.tile(start, (n, 1))
        for arm, offset in zip(arms, dz):
            indices = arm.indices[: arm.arm_dof]
            q = start[indices]
            p, r = forward_kinematics(arm.chain, q, arm.base)
            lever = (p - center) @ outward
            rise = lever * outward[2]
            goals = center + turns @ (p - center)
            goals += scale * relief * np.sign(lever) * knots[:, None] * outward
            limit = 0.004 if oblique else 0.012
            goals[:, 2] += scale * (offset - np.clip(level_gain * rise, -limit, limit)) * knots
            path = solve_independent_dls_ik(
                arm.chain,
                q,
                goals,
                turns @ r,
                arm.base,
                joint_limits_rad=arm.limits[: arm.arm_dof],
                tol=1e-8,
            )
            path[0] = q
            samples = cubic_spline_eval(knots, path, phase)
            if (
                motion_scale(samples, q, hz, 0.96, 5.0, 32.0) > 1.0
                or np.any(samples != np.clip(samples, *arm.limits[: arm.arm_dof].T))
                or np.linalg.norm(forward_kinematics(arm.chain, path[-1], arm.base)[0] - goals[-1]) > 0.002
            ):
                break
            rows[:, indices] = samples
        else:
            rows = np.vstack([rows, np.tile(rows[-1], (settle, 1))])
            if pair_clearance(arms, rows) < 0.01:
                continue
            commands = np.vstack((previous, rows))
            if not all(_safe_path(spec, arm, commands[:, arm.indices]) for arm in arms):
                continue
            return replace(chunk, targets_rad=tuple(map(tuple, rows)), duration_s=len(rows) / hz)
    return chunk


class ContactControl:
    """Regulate per-hand force through engagement, vertical lift and hold."""

    def __init__(self, chunk, budget, hz, target, retry=False):
        self.shallow = _surface_mode(target) == "flat"
        self.retry = retry
        self.walls = detect_bimanual_mode(target) == "walls"
        self.z0 = target.pose_world.xyz_m[2]
        self.sloped = (abs(quat_wxyz_to_matrix(target.pose_world.quat_wxyz)[2, 1]) > 0.12
                       or _contact_schedule(target) in ("slope", "oblique"))
        self.handle = target.handle_id
        self.hz = hz
        self.close = chunk
        self.previous = 0.0
        self.applied = 0
        self.offset = 0.0
        self.curl = 0.0
        self.axis = quat_wxyz_to_matrix(target.pose_world.quat_wxyz)[:, 1].copy()
        self.axis[2] = 0.0
        reserve = 23 if retry else 40
        self.stride = max(3, int(np.ceil(len(chunk.targets_rad) / max(1, budget.max_actions - reserve))))

    def needs_retry(self, spec, obs, sensor, pose):
        budget = obs.remaining_budget
        if (not self.walls or sensor is None or budget.max_steps <= 460
                or budget.max_actions < 30 or self.cursor < self.dwell + round(.75 * self.hz)):
            return False
        contact = all(self.handle in sensor.hand_contact_targets.get(r, ()) for r in spec.robot_names)
        return pose.xyz_m[2] - self.z0 < .035 or not contact

    def release(self, spec, obs, cache, start):
        """Open along the original grasp approach at the current palm height."""
        end = np.asarray(self.close.targets_rad[0]).copy()
        for arm in _arms(spec, obs, cache):
            idx = arm.indices[:arm.arm_dof]
            p, r = forward_kinematics(arm.chain, end[idx], arm.base)
            actual, _ = forward_kinematics(arm.chain, start[idx], arm.base)
            p[2] = max(p[2], actual[2])
            q, err = _local_ik(arm, p, r, start[idx])
            end[idx] = q if err < .006 else start[idx]
        rows = start + smoothstep_quintic(41)[:, None] * (end - start)
        rows = np.vstack((rows, np.tile(end, (20, 1))))
        return replace(self.close, action_id=f"{obs.obs_seq}:release", targets_rad=tuple(map(tuple, rows)),
                       duration_s=len(rows) / self.hz)

    def advance(self, spec, obs, sensor, cache, pending, debug):
        close = self.close
        n = len(close.targets_rad)
        if sensor is None:
            rows = close.targets_rad[self.applied:]
            return [replace(close, targets_rad=rows, duration_s=len(rows) / self.hz), *pending[1:]]
        net = [sensor.hand_net_force_n.get(r, 0.0) for r in spec.robot_names]
        force = max(net, default=0.0)
        change = force - self.previous
        self.previous = force
        # Stiff contacts can climb past the cap in less than five ticks.
        # Stop the stroke early if the palm servo still has motion in flight.
        braking = force > 55.0 or (force > 30.0 and change > 11.0)
        if self.applied and (braking or self.applied + self.stride >= n) and len(pending) > 1:
            back = (4 if change > 24 else 2) if braking else 0
            start = np.asarray(close.targets_rad[max(0, self.applied - back - 1)])
            debug("pressure", True, "brake" if braking else "seat pads", {
                "force_n": force, "change_n": change, "stroke": self.applied / n,
                "steps_left": obs.remaining_budget.max_steps,
            })
            try:
                return self._lift(spec, obs, cache, start, pending[1])
            except SOLVER_ERRORS as exc:
                debug("pressure", False, str(exc), {"steps_left": obs.remaining_budget.max_steps})
                # Keep the screened nominal path if the vertical IK is singular.
                return pending[1:]
        approach = max(1, n // 4)
        if self.applied < approach and force < 5:
            stop = min(approach, self.applied + 21)
        else:
            stop = min(n, self.applied + self.stride)
        rows = close.targets_rad[self.applied:stop]
        self.applied = stop
        head = replace(close, action_id=f"{close.action_id}:{stop}", targets_rad=rows,
                       duration_s=len(rows) / self.hz)
        if stop == n:
            return [head, *pending[1:]]
        tail = replace(close, action_id=close.action_id + ":press",
                       targets_rad=close.targets_rad[stop:], duration_s=(n - stop) / self.hz)
        return [head, tail, *pending[1:]]

    def _lift(self, spec, obs, cache, start, lift):
        """Translate the grasp vertically and precompute the response to 1 mm of pressure travel."""
        arms = _arms(spec, obs, cache)
        hz = self.hz
        settle = max(135, round(1.16 * hz))
        available = obs.remaining_budget.max_steps - settle - 1
        nominal = np.asarray(lift.targets_rad)
        hooked = nominal[-1]
        # Firm shallow contacts need the complete scoop, including the delayed
        # outer fingers. A weak contact needs a vertical preload first.
        scoop = self.shallow and not self.retry and self.previous >= 18.0
        move = min(len(nominal) if scoop else round(hz * 1.55), available)
        if move < 0.8 * hz:
            raise ValueError("insufficient time to lift")
        self.dwell = min(round((0.25 if self.shallow else 0.14) * hz), available - move)
        if scoop:
            self.dwell = 0
        n = self.dwell + move
        self.rows = np.tile(start, (n + settle, 1))
        self.response = np.zeros_like(self.rows)
        self.hook = np.zeros_like(start)
        knots = np.linspace(0.0, 1.0, 14)
        phase = np.r_[np.zeros(self.dwell), smoothstep_quintic(move), np.ones(settle)]
        base = np.subtract(arms[1].base.xyz_m, arms[0].base.xyz_m)
        base[2] = 0.0
        axis = self.axis if np.linalg.norm(self.axis) > 0.5 else base
        axis = axis / max(np.linalg.norm(axis), 1e-6)
        if axis @ base < 0:
            axis = -axis
        if self.walls:
            # Follow the selected contact faces, including any yaw chosen in _edge_pair.
            idx = arms[0].indices[:arms[0].arm_dof]
            ends = np.asarray(self.close.targets_rad)[[0, -1]][:, idx]
            p, _ = forward_kinematics(arms[0].chain, ends, arms[0].base)
            stroke = p[1] - p[0]
            stroke[2] = 0.0
            if np.linalg.norm(stroke) > 0.005:
                axis = stroke / np.linalg.norm(stroke)
        self.travel_limit = 25.0
        self.curl_limit = 0.42
        if self.walls:
            self.travel_limit, self.curl_limit = (34., .26) if self.sloped else (40., .52)
        solutions = []
        for arm, direction in zip(arms, (axis, -axis)):
            # Interpolate only actuators on the actual fingertip paths.
            # Leave any common wrist preload in place.
            fingers = sorted({j for path in arm.finger_paths for j in path})
            if fingers:
                pads = arm.indices[arm.arm_dof + np.array(fingers, dtype=int)]
                self.hook[pads] = np.clip(hooked[pads] - start[pads], -0.85, 0.85)
            idx = arm.indices[:arm.arm_dof]
            limits = arm.limits[:arm.arm_dof]
            q = start[idx]
            p, r = forward_kinematics(arm.chain, q, arm.base)
            rises = (0.155, 0.14, 0.125)
            if self.walls and not self.shallow:
                rises = (0.225, 0.19, *rises)
            for rise in rises:
                if not _available(cache):
                    raise ValueError("loaded IK deadline")
                goals = p + knots[:, None] * np.array([0.0, 0.0, rise])
                try:
                    path = solve_independent_dls_ik(
                        arm.chain, q, goals, r, arm.base, joint_limits_rad=limits,
                        limit_margin_rad=0.0, tol=1e-7, max_iters=45,
                    )
                    actual, rot = forward_kinematics(arm.chain, path, arm.base)
                    if np.max(abs(actual - goals)) <= 0.005 and np.max(abs(rot - r)) <= 0.035:
                        break
                except SOLVER_ERRORS:
                    continue
            else:
                raise ValueError("loaded vertical IK")
            bias = solve_independent_dls_ik(
                arm.chain, path, actual + direction * 0.001, rot, arm.base,
                joint_limits_rad=limits, limit_margin_rad=0.0, tol=1e-7,
            )
            # Measure the pressure derivative about the achieved path. Large
            # joint jumps near singularities cannot be scaled as a derivative.
            response = bias - path
            if not np.isfinite(response).all() or np.max(abs(response)) > 0.035:
                raise ValueError("unstable pressure IK")
            solutions.append((idx, rise, path, response))
        # Use the shorter reachable rise for both palms at a workspace limit.
        common = min(rise for _, rise, _, _ in solutions)
        for idx, rise, path, response in solutions:
            query = phase if rise == common else phase * (common / rise)
            self.rows[:, idx] = cubic_spline_eval(knots, path, query)
            self.response[:, idx] = cubic_spline_eval(knots, response, query)
        if scoop:
            # Use the screened pad and wrist splines together. Blend out any
            # unexecuted closure to avoid an abrupt jump after braking.
            samples = np.linspace(0, len(nominal) - 1, move).round().astype(int)
            self.rows[:move] = nominal[samples]
            self.rows[move:] = hooked
            self.rows += (1.0 - phase[:, None]) * (start - self.close.targets_rad[-1])
        self.limits = np.asarray(spec.joint_limits_rad).T
        self.rows = np.clip(self.rows, *self.limits)
        self.cursor = 0
        hold_stride = 18
        reserve = int(np.ceil(settle / hold_stride))
        stride = max(7, int(np.ceil(n / max(1, obs.remaining_budget.max_actions - reserve))))
        commands = []
        for begin, end, step in ((0, n, stride), (n, n + settle, hold_stride)):
            for i in range(begin, end, step):
                rows = self.rows[i:min(i + step, end)]
                commands.append(replace(self.close, action_id=f"{self.close.action_id}:{i}:carry",
                                        targets_rad=tuple(map(tuple, rows)), duration_s=len(rows) / hz))
        return commands

    def carry(self, spec, sensor, chunk, pose):
        n = len(chunk.targets_rad)
        pos = self.cursor
        delta = flex = 0.0
        if sensor is not None:
            h = self.handle
            peak = max((sensor.hand_net_force_n.get(r, 0.0) for r in spec.robot_names), default=0.0)
            contact = all(h in sensor.hand_contact_targets.get(r, ()) for r in spec.robot_names)
            weight = max(1.0, 9.81 * sensor.mass_kg.get(h, 0.0))
            up = sum(sensor.hand_upward_force_n.get(r, 0.0) for r in spec.robot_names)
            vz = sensor.linear_velocity_m_s.get(h, (0.0, 0.0, 0.0))[2]
            supported = max(sensor.external_support_n.get(h, 0.0), sensor.fixture_contact_n.get(h, 0.0))
            slip = vz < -0.01 or (pos > self.dwell + 20 and supported > 0.05)
            # Span correction is twice the travel of each palm, in millimeters.
            # Upward normals can vanish on a stable friction pinch.
            goal = np.clip(4.5 * weight, 30.0, 45.0)
            if self.walls:
                rise = pose.xyz_m[2] - self.z0
                # Keep some reserve for servo lag, especially on stiff rims.
                goal = np.clip(48. + 1.5 * weight + 6. * (slip or not contact), 52., 68.)
                if peak > 70.:
                    delta = -np.clip((peak - 60.) * .115, 1.5, 5.)
                    flex = -.035
                elif peak > goal + 5.:
                    delta = max(-1.3, (goal - peak) * .06)
                elif peak < goal - 4.:
                    delta = min(2.5, (goal - peak) * .07)
                if rise > .015 and peak < goal and up < weight:
                    flex = .04
                # On thin rims a growing downward normal can lever the load
                # out of a secure friction grip. Resume tightening on slip.
                if (self.shallow and self.retry and rise > .015 and contact
                        and not slip and peak > 18. and up < 0.):
                    delta = min(delta, 0.)
                    flex = min(flex, 0.)
            elif peak > 62:
                delta = -np.clip(0.064 * (peak - 45), 1.0, 3.5)
                flex = -0.04
            elif peak > 53:
                delta = (47.0 - peak) * 0.055
            elif peak < 15 or ((slip or not contact) and peak < 45):
                delta = np.clip(0.065 * (goal - peak), 1.0, 2.0)
                flex = 0.055 if up < weight else 0.025
            elif peak < 25:
                delta = min(1.2, (goal - peak) * 0.055)
        new = np.clip(self.offset + delta, -12.0, self.travel_limit)
        curl = np.clip(self.curl + flex, 0.0, self.curl_limit)
        ramp = np.minimum(1.0, np.arange(1, n + 1) / (3 if delta <= -1 else min(n, 8)))
        scale = self.offset + ramp * (new - self.offset)
        bend = self.curl + ramp * (curl - self.curl)
        rows = self.rows[pos:pos+n] + scale[:, None] * self.response[pos:pos+n]
        rows += bend[:, None] * self.hook
        self.offset, self.curl = new, curl
        self.cursor += n
        return replace(chunk, targets_rad=tuple(map(tuple, np.clip(rows, *self.limits))))


def _offset_path(spec, arms, chunks, shift, center, yaw, cache=None):
    """Apply the same continuous Cartesian correction through lift and hold."""
    rows = np.vstack([chunk.targets_rad for chunk in chunks])
    ramp_ticks = len(chunks[0].targets_rad)
    ramp = np.r_[smoothstep_quintic(ramp_ticks), np.ones(len(rows) - ramp_ticks)]
    ends = np.cumsum([len(c.targets_rad) for c in chunks]) - 1
    knots = np.unique(np.r_[np.arange(0, len(rows), 14), ends])
    for scale in (1.0, 0.6, 0.3):
        if not _available(cache):
            break
        adjusted = rows.copy()
        blend = ramp[knots] * scale
        for arm in arms:
            idx = arm.indices[:arm.arm_dof]
            q = rows[knots][:, idx]
            p, r = forward_kinematics(arm.chain, q, arm.base)
            if yaw:
                turn = np.array([euler_xyz_to_matrix(0.0, 0.0, yaw * u) for u in blend])
                p = center + np.einsum("ijk,ik->ij", turn, p - center)
                r = turn @ r
            goals = p + blend[:, None] * shift
            limits = arm.limits[:arm.arm_dof]
            path = solve_independent_dls_ik(
                arm.chain, q, goals, r, arm.base, joint_limits_rad=limits,
                limit_margin_rad=0.0, tol=1e-6,
            )
            actual, frames = forward_kinematics(arm.chain, path, arm.base)
            if (np.max(np.linalg.norm(actual - goals, axis=1)) > 0.002
                    or np.max(np.linalg.norm(frames - r, axis=(1, 2))) > 0.015):
                break
            delta = cubic_spline_eval(knots, path - q, np.arange(len(rows)))
            adjusted[:, idx] = np.clip(rows[:, idx] + delta, *limits.T)
            if not _safe_path(spec, arm, adjusted[:, arm.indices]):
                break
        else:
            if pair_clearance(arms, adjusted) < -0.012:
                continue
            result = []
            start = 0
            for chunk in chunks:
                stop = start + len(chunk.targets_rad)
                result.append(replace(chunk, targets_rad=tuple(map(tuple, adjusted[start:stop]))))
                start = stop
            return result, scale
    return chunks, 0.0


def track_carrier(spec, obs, reference, measured, chunks, cache=None):
    """Update both approaches together in the table plane as the carrier moves."""
    shift = np.subtract(measured.xyz_m, reference.xyz_m)
    turn = quat_wxyz_to_matrix(measured.quat_wxyz) @ quat_wxyz_to_matrix(reference.quat_wxyz).T
    yaw = np.arctan2(turn[1, 0], turn[0, 0])
    if np.linalg.norm(shift) < 0.004 and abs(yaw) < 0.04:
        return chunks, reference
    center = np.asarray(reference.xyz_m)
    adjusted, scale = _offset_path(spec, _arms(spec, obs, cache), chunks, shift, center, yaw, cache)
    frame = euler_xyz_to_matrix(0.0, 0.0, yaw * scale) @ quat_wxyz_to_matrix(reference.quat_wxyz)
    return adjusted, Pose7D(tuple(center + scale * shift), tuple(matrix_to_quat_wxyz(frame)))

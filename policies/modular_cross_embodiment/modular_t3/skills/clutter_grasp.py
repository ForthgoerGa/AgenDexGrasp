"""Mesh-guided opposing pad grasp and vertical load transfer."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np
from dg_contracts import ActionChunk
from dg_primitives import (
    batch_grasp_sweep,
    check_pose_clearance,
    hand_collision_spheres,
    quat_wxyz_to_matrix,
    smoothstep_quintic,
    swept_clearance_profile,
)

from ._envelope import grasp_model
from ._motion import Arm, PalmIK, cubic_spline_eval
from .pad_fit import Fingertips
from .scene import occupied_section, section, upper_section, vertices

SOLVER_ERRORS = (ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError, KeyError)


@dataclass
class Grip:
    """One episode's reusable IK, FK cache, fitted shapes and vertical path."""

    arm: Arm
    ik: PalmIK
    rotation: np.ndarray
    palm: np.ndarray
    path: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    height: float
    width: float
    pads: Fingertips
    closing_axis: np.ndarray
    residual_m: float


def fit_clutter_grasp(spec, obs, target, others, debug, deadline, previous=()):
    model = grasp_model(spec, obs)
    mesh = vertices(target)
    if not mesh.size or not np.isfinite(mesh).all():
        raise ValueError("invalid mesh")
    grip = _fit(spec, obs, target, others, debug, deadline, model, mesh, compact=False, previous=previous)
    if grip.height >= 0.035 or grip.width < 0.05 or process_time() >= deadline - 2.0:
        return grip

    # An oblique approach to a thin plate may only catch its corners.
    # If the closed pads still straddle the entire narrow dimension,
    # search again with steeper fingers and a lower landing.
    def excess(candidate):
        pads = candidate.pads
        tips = pads.fk(candidate.closed, candidate.rotation)[0][: pads.n]
        span = (tips[pads.sign > 0].mean(0) - tips[pads.opp]) @ candidate.closing_axis
        return span - candidate.width

    if excess(grip) > 0.0:
        try:
            alternative = _fit(spec, obs, target, others, debug, deadline, model, mesh, compact=True, previous=previous)
            if (
                alternative.residual_m <= max(0.004, grip.residual_m)
                and excess(alternative) < excess(grip)
            ):
                return alternative
        except SOLVER_ERRORS:
            pass
    return grip


def _fit(spec, obs, target, others, debug, deadline, model, mesh, compact, previous):
    arm, frame, u, v = model
    (body,) = spec.embodiments
    ik = PalmIK(arm, deadline)
    pads = Fingertips(arm, body, deadline)
    yaw, width, height, z, spans = section(mesh)
    offset, width = occupied_section(mesh, yaw, width)
    stem = upper_section(mesh, height, spans)
    footprint = mesh
    if stem is not None:
        footprint, yaw, spans = stem
        offset = np.zeros(2)
        width = max(0.022, spans.min())
        z = max(0.52 * height, height - 0.055)
    broad = width > 0.11 and height > 0.045
    narrow = width < 0.05 and height < 0.035
    level = narrow and len(previous) % 2 == 1
    span = width
    if broad:
        z = max(0.016, height - 0.044)
        span += 0.010

    if previous:
        # Refitting against a different cross section changes which links
        # encounter the rim first.
        if broad:
            z += (0.012, -0.009, 0.0)[(len(previous) - 1) % 3]
            span += (0.012, -0.015, 0.0)[(len(previous) - 1) % 3]
        elif stem is not None:
            z = max(0.42 * height, height - 0.070)
        elif height > 0.035:
            z = np.clip(0.38 * height, 0.009, 0.060)
            # On a tapered object the widest band can block the pads
            # before they reach the fitted cross section.
            if len(previous) % 2:
                span = max(width, spans.min())
                offset = np.zeros(2)
        else:
            z = min(0.006, 0.28 * height)

    def fit_shapes(landing, upright=False):
        shapes = []
        for tilt in ((8, 38, 68) if previous and (narrow or stem is not None) else (24, 55)):
            if process_time() >= deadline:
                break
            try:
                shape = pads.seat(frame, u, v, span, height, landing, tilt, upright, level)
                if np.isfinite(shape[0]):
                    shapes.append(shape)
            except SOLVER_ERRORS:
                continue
        return min(shapes, key=lambda x: x[0], default=None)

    fitted = fit_shapes(0.002, True) if compact else fit_shapes(
        z, stem is not None or level or (height > 0.035 and not broad and len(previous) % 2 == 1)
    )
    if fitted is None:
        raise ValueError("no finite opposing fit within budget")
    fit, opened, closed, orient, origin, tips = fitted
    if broad:
        # Split the available clearance between a short opposing ray and
        # the parallel digits. Offset the wrist to clear the proximal pad.
        reach = -tips[0, pads.opp, 0]
        origin[0] -= np.clip(width / 2 + 0.017 - reach, 0, 0.007)
        # A grip near maximum aperture has little room to lower the
        # proximal links. Seat it partway down the side.
        deficit = max(0.0, width + 0.040 - np.ptp(tips[0, :, 0]))
        origin[2] += min(0.018, 1.5 * deficit)
    if compact:
        opened = opened + 0.12 * (closed - opened)
    elif narrow:
        # When a shaft extends into a neighbor's space, refit the
        # proximal links as well as the points of contact.
        cloud = pads.fk(opened + 0.30 * (closed - opened), orient)[0] + origin
        low = cloud[:, 2] < height + 0.004
        overhang = np.max(abs(cloud[low, 0]), initial=0.0) - width / 2
        flared = overhang > 0.024 or origin[2] < 0.5 * frame["finger_reach_m"]
        if not level and flared and process_time() < deadline:
            upright = fit_shapes(0.0065, True)
            if upright is not None:
                fit, opened, closed, orient, origin, tips = upright
        opening_bias = 0.12 if previous else 0.30
        opened = opened + opening_bias * (closed - opened)
        if level:
            # Avoid bringing the outer digits down on clutter when the
            # shaft is shorter than the spread of the finger bank.
            origin[1] -= 0.5 * (tips[1, pads.opp, 1] + tips[1, pads.sign > 0, 1].mean())
    # Sweep the full hand envelope along the descent, scoring clutter overlap
    # separately from angular error across the object's narrow section.
    points, radii = arm.collision_spheres(opened)
    skeleton, _ = hand_collision_spheres(arm.tree, opened[list(arm.hand_order)], palm_link=arm.palm_link)
    if not skeleton.size or not points.size:
        raise ValueError("missing hand envelope")
    angles = yaw + np.arange(36) * np.pi / 18
    # Slide along the grasp line to use gaps beside the target. Keep
    # the thumb near the center of even a short or rounded object.
    if narrow:
        translations = np.array([0.0, -0.012, 0.012, -0.019, 0.019])
        if level:
            translations *= 0.5
    else:
        translations = np.array([0.0, -1.0, 1.0]) * min(0.013, 0.15 * spans.max())
    offsets = np.repeat(translations, len(angles))
    angles = np.tile(angles, len(translations))
    x, y = np.cos(angles), np.sin(angles)
    zero = np.zeros_like(x)
    bases = np.stack(
        [
            np.column_stack([x, y, zero]),
            np.column_stack([-y, x, zero]),
            np.column_stack([zero, zero, zero + 1]),
        ],
        axis=2,
    )
    local = footprint @ bases
    center = 0.5 * (local.min(1) + local.max(1))
    center[:, :2] += offset @ bases[:, :2, :2]
    center[:, 1] += offsets
    center[:, 2] = mesh[:, 2].min()
    rot = bases @ orient
    pos = np.einsum("nij,nj->ni", bases, center + origin)
    world = points @ rot.transpose(0, 2, 1) + pos[:, None]
    landing = pads.fk(opened, orient)[0][: pads.n] + origin
    contact_points = (
        landing @ bases.transpose(0, 2, 1) + np.einsum("nij,nj->ni", bases, center)[:, None]
    )
    # Treat conservative sphere overhang as an advisory cost.
    risk = np.ptp(local[:, :, 0], axis=1) - spans.min()
    if height < 0.035 and not narrow:
        # An oblique pinch across a thin rim spends much of the stroke
        # reaching the edge. Favor the narrow axis even if a neighbor
        # grazes the conservative hand envelope during descent.
        risk *= 5.0
    normals = np.arange(16) * np.pi / 16
    normals = np.array([np.cos(normals), np.sin(normals)])
    xy = contact_points[:, :, :2] @ normals
    if not narrow:
        risk += 0.46 * abs(offsets)
        # Keep enough aperture to pass the widest band during insertion.
        risk += 2.0 * np.maximum(np.ptp(local[:, :, 0], axis=1) - span - 0.010, 0)
    radius = np.linalg.norm(skeleton, axis=1).max() + 0.09
    obstacles = tuple(o for o in (*others, *spec.fixtures) if o.pose_world)
    for obj in obstacles:
        if process_time() >= deadline:
            raise ValueError("planning time exhausted")
        cloud = vertices(obj)
        if not cloud.size:
            continue
        lo, hi = cloud.min(0), cloud.max(0)
        if np.linalg.norm(np.maximum(0, np.maximum(lo - pos, pos - hi)), axis=1).min() > radius:
            continue
        # Vertical insertion clearance against the measured silhouette,
        # including tapered ends of angled neighbors.
        outline = cloud[:, :2] @ normals
        dist = np.maximum(xy - outline.max(0), outline.min(0) - xy).max(2)
        pad_gap = np.maximum(dist, contact_points[:, :, 2] - hi[2])
        shortage = np.maximum(0.018 - pad_gap, 0)
        if narrow:
            risk += 2.4 * shortage.max(1) + 0.75 * shortage.sum(1)
            # Distance to the oriented clutter box.
            axes = quat_wxyz_to_matrix(obj.pose_world.quat_wxyz)
            hull = cloud @ axes
            pad = contact_points @ axes
            distances = np.linalg.norm(pad - np.clip(pad, hull.min(0), hull.max(0)), axis=2)
            risk += 0.9 * np.maximum(0.014 - distances, 0).sum(1)
        else:
            # Losing the only opposing pad prevents a pinch, even if
            # several fingers on the other side can reach the object.
            risk += 1.5 * shortage.max(1) + 0.5 * shortage.sum(1) + shortage[:, pads.opp]
        gap = world - np.clip(world, lo, hi)
        d = np.linalg.norm(gap, axis=2) - radii
        intrusion = np.maximum(0.002 - d, 0)
        risk += 0.36 * intrusion.max(1) + 0.024 * intrusion.sum(1)
    if narrow:
        risk += np.abs(offsets) * 0.18
        if previous:
            # A diagonal finger bank leaves only its outer pad on the shaft.
            risk += 5.0 * (np.ptp(local[:, :, 0], axis=1) - spans.min())
            risk += 1.1 * np.abs(offsets)
    for tried, _ in previous:
        similarity = bases[:, :, 0] @ tried
        risk += (0.045 if narrow else 0.10) * np.maximum(0.0, (similarity - 0.6) / 0.4)
    n = arm.arm_dof
    home = arm.current[:n]
    low, high = arm.limits[:n].T
    seeds = [home, 0.5 * (low + high)]
    if previous and narrow:
        # The current posture is above the scene. Also seed the solve with
        # a known reachable landing, even when its last grasp missed.
        seeds.append(previous[0][1])
    # Low discrepancy joint-limit samples cover alternative elbow poses.
    for i in range(1, 4):
        seeds.append(low + (0.12 + 0.76 * ((np.sqrt(np.arange(n) + 2) * i + 0.37) % 1)) * (high - low))
    ids = np.tile(np.arange(len(pos)), len(seeds))
    start = np.repeat(seeds, len(pos), axis=0)
    # Retain the least obstructed translation of every direction
    # even when all of them have conservative overlap.
    grid = risk.reshape(len(translations), -1)
    cols = np.arange(grid.shape[1])
    best_per_direction = cols + np.argmin(grid, axis=0) * len(cols)
    keep = np.isin(ids, np.r_[np.argsort(risk)[:48], best_per_direction])
    ids, start = ids[keep], start[keep]
    q, err = ik.solve(start, pos[ids], rot[ids])
    # A change of wrist angle only helps if that branch can still seat.
    # Keep current posture among the IK seeds while preferring reachable fits.
    travel = abs(q - home).max(1)
    cost = risk[ids] + err * 2 + 0.003 * travel
    if previous or not narrow:
        cost += 9.0 * np.maximum(err - 0.003, 0.0)
    idx = np.argsort(cost)[:24]
    sel = ids[idx]
    # Follow each IK branch vertically so no wrist flip occurs near contact.
    paths = [q[idx]]
    losses = cost[idx].copy()
    for dz in (0.04, 0.08, 0.12, 0.16):
        new, error = ik.solve(paths[-1], pos[sel] + [0, 0, dz], rot[sel], 14)
        losses += 0.35 * error + 0.02 * np.maximum(0, abs(new - paths[-1]).max(1) - 0.42)
        paths.append(new)
    paths = np.stack(paths, axis=1)
    losses += 0.003 * abs(paths[:, -1] - home).max(1)
    score = np.inf
    best = None
    for k in np.argsort(losses)[:6]:
        if best is not None and process_time() >= deadline:
            break
        j = sel[k]
        path = paths[k]
        qs = np.column_stack(
            (
                np.vstack((np.linspace(home, path[-1], 25), path[::-1], path[0])),
                np.vstack((np.linspace(arm.current[n:], opened, 25), [opened] * len(path), closed)),
            )
        )
        try:
            report = swept_clearance_profile(
                body, qs, table_height_m=spec.table_height_m, obstacle_boxes=obstacles
            )
        except SOLVER_ERRORS:
            continue
        candidate = losses[k] + max(0, -report.min_clearance_m - 0.016)
        if candidate < score:
            score, best = candidate, (j, path, err[idx[k]], report.min_clearance_m)
    if best is None:
        raise ValueError("no finite arm path")
    j, path, residual, gap = best
    # Limited wrist reach can force an oblique grasp. Refit aperture to
    # the actual projection without changing the selected approach frame.
    projection = np.ptp(local[j, :, 0])
    if projection > spans.min() + 0.022 and process_time() < deadline:
        goals = tips[1].copy()
        goals[:, 0] = pads.sign * (0.5 * projection + 0.014)
        floor = pads.r - np.minimum(0.015, 0.68 * pads.r)
        try:
            wider = pads.solve(opened, orient, origin, goals, False, floor, 0.6)[0]
            goals[:, 0] -= pads.sign * 0.033
            squeezed = pads.solve(closed, orient, origin, goals, False, floor, 0.4)[0]
            opened, closed = wider, squeezed
        except SOLVER_ERRORS:
            pass
    q0 = np.r_[path[0], opened]
    q1 = np.r_[path[0], closed]
    check = check_pose_clearance(body, q0, table_height_m=spec.table_height_m)
    sweep = batch_grasp_sweep(
        body,
        [q0, q1],
        target_pose_world=target.pose_world,
        target_extents_m=target.bbox_extents_m,
        table_height_m=spec.table_height_m,
    )
    # Recompute the actual opening after any aperture adjustments.
    tip_open = pads.fk(opened, orient)[0][: pads.n] + origin
    tip_end = pads.fk(closed, orient)[0][: pads.n] + origin
    debug(
        "grasp",
        True,
        "pad fit",
        {
            "compact": float(compact),
            "residual_mm": 1000 * residual,
            "clearance_mm": 1000 * gap,
            "remaining": obs.remaining_budget.max_steps,
            "floor_mm": 1000 * check["min_table_clearance_m"],
            "gap_mm": 1000 * sweep[-1]["min_tip_to_surface_gap_m"],
            "width_mm": 1000 * width,
            "height_mm": 1000 * height,
            "stem": float(stem is not None),
            "yaw": angles[j],
            "fit_mm": 1000 * fit,
            "pre_mm": 1000 * np.ptp(tip_open[:, 0]),
            "post_mm": 1000 * np.ptp(tip_end[:, 0]),
            "opp_z": 1000 * tip_open[pads.opp, 2],
            "digit_z": 1000 * tip_open[pads.sign > 0, 2].mean(),
        },
    )
    return Grip(
        arm, ik, rot[j], pos[j], path, opened, closed, height, width, pads, bases[j, :, 0], residual
    )


def vertical(grip, descending, count):
    paths = grip.path[::-1] if descending else grip.path
    rows = cubic_spline_eval(np.linspace(0, 1, len(paths)), paths, smoothstep_quintic(count))
    return np.clip(rows, *grip.ik.limits)


def recenter(grip, shift):
    if process_time() >= grip.ik.deadline or not grip.path.size:
        return False
    goals = grip.palm + shift + np.arange(len(grip.path))[:, None] * [0, 0, 0.04]
    try:
        updated, err = grip.ik.solve(
            grip.path, goals, np.broadcast_to(grip.rotation, (len(goals), 3, 3)), 10
        )
    except SOLVER_ERRORS:
        return False
    grip.residual_m = float(err[0])
    if err[0] < 0.004 and abs(updated - grip.path).max() < 0.32:
        grip.path = updated
        grip.palm += shift
        return True
    return False


def retry_offset(grip, center, shift, displacement, retreat, table_z):
    """Center a second insertion and leave room for downward curling pads."""
    move = np.clip(shift - displacement, -0.035, 0.035)
    depth = 0.007 if grip.height < 0.035 else 0.012
    move[2] = -min(0.018, retreat + displacement[2] + depth)
    pads = grip.pads
    if grip.height >= 0.035 or process_time() >= grip.ik.deadline:
        return move
    try:
        mid = 0.5 * (grip.opened + grip.closed)
        points = pads.fk(mid, grip.rotation)[0][: pads.n] + grip.palm
        start = pads.fk(grip.opened, grip.rotation)[0][: pads.n] + grip.palm
        # When the middle of the arc is lower than both approach pads,
        # a deeper wrist pose can jam the fingers against the table.
        if np.median(start[:, 2] - points[:, 2]) > 0.002:
            floor = min(points[pads.opp, 2], np.median(points[pads.sign > 0, 2]))
            move[2] = max(move[2], min(0.0, table_z + 0.003 - floor))
        if grip.width < 0.05:
            # Move an off-center pad bank toward the middle of the shaft.
            # This also gives the opposing ray a fresh insertion gap.
            along = np.cross([0.0, 0.0, 1.0], grip.closing_axis)
            middle = 0.5 * (points[pads.opp] + np.mean(points[pads.sign > 0], axis=0))
            offset = (middle + move - center) @ along
            if abs(offset) > 0.008 and (start[pads.opp, 2] - points[pads.opp, 2]) > 0.0:
                move -= along * np.clip(1.5 * offset, -0.020, 0.020)
    except SOLVER_ERRORS:
        pass
    return move


def free_obstructed_pad(grip, obs, spec, command):
    """Fold a blocked outer digit clear if there is independent redundancy."""
    arm = grip.arm
    (state,) = obs.robot_joints
    measured = dict(zip(state.joint_names, state.positions_rad))
    q = np.array([measured[spec.joint_names[k]] for k in arm.indices[arm.arm_dof :]])
    error = abs(q - command)
    if not error.size:
        return
    blocked = int(error.argmax())
    if error[blocked] < 0.022:
        return
    pads = grip.pads
    affected = [i for i, path in enumerate(arm.finger_paths) if blocked in path]
    if not affected or pads.opp in affected:
        return
    start = pads.fk(command, grip.rotation)[0][: pads.n]
    free = [i for i in range(pads.n) if i not in affected and i != pads.opp]
    # Keep at least one free pad opposite the isolated ray.
    if not free:
        return
    toward = np.sign(grip.closed[blocked] - command[blocked])
    lifted = command.copy()
    lifted[blocked] = np.clip(command[blocked] + 0.58 * toward, pads.lb[blocked], pads.ub[blocked])
    end = pads.fk(lifted, grip.rotation)[0][: pads.n]
    if (end[affected, 2] - start[affected, 2]).min() > 0.019:
        grip.opened[blocked] = grip.closed[blocked] = lifted[blocked]


def plan_clutter_grasp(spec, obs, target, distractors, debug=None):
    """Expose the same fitted grasp to callers using the six-chunk interface."""
    # Standalone entry for legacy callers. The live controller plans once
    # and keeps its Grip throughout the episode, including retries.
    grip = fit_clutter_grasp(
        spec, obs, target, distractors, debug or (lambda *args: None), process_time() + 15.0
    )
    arm = grip.arm
    hz = spec.control_hz
    pre = np.r_[grip.path[-1], grip.opened]
    start = np.r_[grip.path[0], grip.opened]
    end = np.r_[grip.path[0], grip.closed]
    count = round(hz * np.clip(abs(pre - arm.current).max() * 0.84, 1.6, 3.0))
    reach = arm.current + smoothstep_quintic(count)[:, None] * (pre - arm.current)

    def segment(descending, hand):
        path = vertical(grip, descending, round((1.55 if descending else 1.65) * hz))
        return np.column_stack((path, np.tile(hand, (len(path), 1))))

    approach, down = np.array_split(segment(True, grip.opened), 2)
    close = start + smoothstep_quintic(round(0.8 * hz))[:, None] * (end - start)
    ascent = segment(False, grip.closed)
    hold = np.tile(ascent[-1], (round(1.5 * hz), 1))
    stages = zip(
        ("reach", "pregrasp", "grasp", "close", "lift", "hold"),
        (reach, approach, down, close, ascent, hold),
    )
    return tuple(
        ActionChunk(
            f"{obs.obs_seq}:{phase}",
            obs.obs_seq,
            tuple(map(tuple, rows[:, np.argsort(arm.indices)])),
            len(rows) / hz,
            spec.robot_names,
            spec.joint_names,
        )
        for phase, rows in stages
    )


def path_clear(arm, plan, spec, bounds):
    """Guard finger adjustments on the previously screened arm trajectory."""
    rows = np.vstack([chunk.targets_rad for chunk in plan])[:, arm.indices]
    low, high = arm.limits.T
    return len(rows) <= spec.budget.max_steps and np.all((rows >= low) & (rows <= high))


def regulate_lift(spec, robot, sensor, chunks, index, initial_obs, debug=None):
    if sensor is None:
        return chunks
    (target,) = spec.target_handles
    contact = target in sensor.hand_contact_targets.get(robot, ())
    upward = sensor.hand_upward_force_n.get(robot, 0.0)
    force = sensor.hand_net_force_n.get(robot, 0.0)
    weight = 9.81 * sensor.mass_kg.get(target, 0.1)
    support = sensor.external_support_n.get(target, 0.0)
    fixture = sensor.fixture_contact_n.get(target, 0.0)
    vz = sensor.linear_velocity_m_s.get(target, (0.0, 0.0, 0.0))[2]
    if force > 32.0 or fixture > 6.0 or support > weight + 12.0:
        gain = -0.04
    # Vertical normal force omits friction. Increase preload only when the
    # target is still supported, contact is missing or an actual slip is observed.
    elif force < 16.0 and (vz < -0.01 or (upward < weight and (not contact or support > 0.20 * weight))):
        gain = 0.035 if contact else 0.07
    else:
        gain = 0.0
    (body,) = spec.embodiments
    hand = [spec.joint_names.index(k) for k in body.joint_names[body.arm_dof :]]
    bounds = np.asarray(spec.joint_limits_rad)[hand]
    closed = np.asarray(chunks[index - 1].targets_rad[-1])[hand]
    opened = np.asarray(chunks[index - 2].targets_rad[-1])[hand]
    # A staged pinch reserves some finger travel for load transfer.
    # Don't drive that full travel into a blocked or heavily loaded grasp.
    reserve = np.asarray(chunks[index].targets_rad[-1])[hand] - closed
    pressure = max(force, support - weight, fixture)
    relief = np.clip((pressure - 10.0) / 10.0, 0.0, 1.0) if np.any(reserve) else 0.0
    if debug:
        debug(
            "lift",
            contact,
            "target contact" if contact else "no target contact",
            {
                "upward_n": upward,
                "net_n": force,
                "weight_n": weight,
                "support_n": support,
                "fixture_n": fixture,
                "vz_m_s": vz,
                "relief": relief,
            },
        )
    if not gain and not relief:
        return chunks
    # Respect joint limits at the end of the staged closure as well.
    final = closed + (1.0 - relief) * reserve
    delta = np.clip(final + gain * (closed - opened), *bounds.T) - final
    result = list(chunks)
    for i in range(index, len(result)):
        rows = np.array(result[i].targets_rad)
        ramp = smoothstep_quintic(len(rows)) if i == index else np.ones(len(rows))
        if relief:
            rows[:, hand] -= relief * (rows[:, hand] - closed)
        rows[:, hand] += ramp[:, None] * delta
        result[i] = replace(result[i], targets_rad=tuple(map(tuple, rows)))
    # Recheck the modified finger arc across the close/lift boundary.
    # The arm path is unchanged and has already cleared the scene bounds.
    adjusted = tuple(result)
    arm, *_ = grasp_model(spec, initial_obs)
    return adjusted if path_clear(arm, adjusted, spec, ()) else chunks


def transfer(spec, initial, obs, sensor, plans, i, fraction, debug):
    """Use the first few millimeters of ascent as a load test."""
    (target,) = spec.target_handles
    (state,) = obs.robot_joints
    robot = state.robot_id
    start_z = {o.handle_id: o.pose_world.xyz_m[2] for o in initial.objects if o.pose_world}
    rises = {
        o.handle_id: o.pose_world.xyz_m[2] - start_z[o.handle_id]
        for o in obs.objects
        if o.pose_world and o.handle_id in start_z
    }
    rise = rises.get(target, 0.0)
    wrong = max((z for h, z in rises.items() if h != target), default=0.0)
    pressure = sensor.hand_net_force_n.get(robot, 0.0)
    load = 9.81 * sensor.mass_kg.get(target, 0.1)
    up = sensor.hand_upward_force_n.get(robot, 0.0)
    contact = target in sensor.hand_contact_targets.get(robot, ())
    debug(
        "transfer",
        contact,
        "load check",
        {
            "rise_mm": 1000 * rise,
            "other_mm": 1000 * wrong,
            "net_n": pressure,
            "up_n": up,
            "weight_n": load,
        },
    )
    (body,) = spec.embodiments
    ids = [spec.joint_names.index(n) for n in body.joint_names[body.arm_dof :]]
    close = np.array(plans[i - 1].targets_rad[-1])[ids]
    arc = close - np.array(plans[i - 2].targets_rad[-1])[ids]
    measured = dict(zip(state.joint_names, state.positions_rad))
    lag = close - np.array([measured[spec.joint_names[j]] for j in ids])
    shape = sorted(next(o.bbox_extents_m for o in initial.objects if o.handle_id == target))
    if wrong > 0.009 and wrong > 0.55 * rise:
        delta = np.clip(-0.32 * arc, -0.22, 0.22)
    elif pressure > 32.0 or sensor.fixture_contact_n.get(target, 0.0) > 4.0:
        delta = np.clip(-0.15 * lag, -0.075, 0.075)
    elif contact and shape[0] < 0.016 and shape[1] > 0.08 and rise > 0.004 and pressure < 18.0:
        # Maintain the load on a very thin edge after lifting off the table.
        delta = np.clip(0.028 * arc, -0.024, 0.024) * np.clip(1.0 - abs(lag) / 0.18, 0.0, 1.0)
    elif (not contact or (up < 0.5 * load and rise < 0.006)) and pressure < 8.0:
        delta = np.clip(0.065 * arc, -0.045, 0.045) * np.clip(1.0 - abs(lag) / 0.16, 0.0, 1.0)
    else:
        return plans
    rows = np.asarray(plans[i].targets_rad).copy()
    end = rows[-1, ids]
    limits = np.asarray(spec.joint_limits_rad)[ids]
    delta = np.clip(end + delta, *limits.T) - end
    length = min(len(rows) - fraction, round(0.65 * spec.control_hz))
    if length < 2:
        return plans
    rows[fraction:, ids] += (
        np.r_[smoothstep_quintic(length), np.ones(len(rows) - fraction - length)][:, None] * delta
    )
    hold = plans[i + 1]
    adjusted = (
        *plans[:i],
        replace(plans[i], targets_rad=tuple(map(tuple, rows))),
        replace(hold, targets_rad=(tuple(rows[-1]),) * len(hold.targets_rad)),
    )
    arm = grasp_model(spec, initial)[0]
    return adjusted if path_clear(arm, adjusted, spec, ()) else plans


def comply(spec, initial, obs, sensor, plans, i, offset, debug):
    """Unload fingers which are already pushing hard partway through closure."""
    (body,) = spec.embodiments
    (state,) = obs.robot_joints
    robot = state.robot_id
    (target,) = spec.target_handles
    hand = [spec.joint_names.index(k) for k in body.joint_names[body.arm_dof :]]
    measured = dict(zip(state.joint_names, state.positions_rad))
    q = np.array([measured[spec.joint_names[j]] for j in hand])
    command = np.asarray(plans[i].targets_rad[offset - 1])[hand]
    lag = command - q
    if not lag.size:
        return plans
    force = sensor.hand_net_force_n.get(robot, 0.0)
    pressure = max(
        force, sensor.external_support_n.get(target, 0.0) - sensor.mass_kg.get(target, 0.1) * 9.81
    )
    debug(
        "close",
        target in sensor.hand_contact_targets.get(robot, ()),
        "pressure",
        {"net_n": force, "lag_rad": float(abs(lag).max()), "pressure_n": pressure},
    )
    # Start unloading sooner on broad surfaces. They intersect more pads
    # simultaneously, so the total normal effort can build up rapidly.
    obj = next(o for o in initial.objects if o.handle_id == target)
    broad_surface = np.median(obj.bbox_extents_m) > 0.110
    if pressure < (8.0 if broad_surface else 15.0) and abs(lag).max() < (
        0.23 if broad_surface else 0.27
    ):
        return plans
    count = len(plans[i].targets_rad) - offset
    length = count / spec.control_hz
    limit = min(0.17, length**3 * 0.96, length**2 * 0.95)
    residual = np.asarray(plans[i].targets_rad[-1])[hand] - command
    load = np.clip((pressure - 5.0) / 16.0 + np.maximum(abs(lag) - 0.08, 0.0) * 2.0, 0.0, 1.0)
    relief = np.where(residual * lag > 0.0, load * (0.54 * residual + 0.28 * lag), 0.0)
    relief = np.clip(relief, -limit, limit)
    result = list(plans)
    for k in range(i, len(plans)):
        rows = np.array(plans[k].targets_rad)
        if k == i:
            rows[offset:, hand] -= smoothstep_quintic(count)[:, None] * relief
        else:
            rows[:, hand] -= relief
        result[k] = replace(plans[k], targets_rad=tuple(map(tuple, rows)))
    arm = grasp_model(spec, initial)[0]
    return tuple(result) if path_clear(arm, result, spec, ()) else plans


def reseat(spec, initial, obs, sensor, plans, i):
    """If contact is absent, relax and squeeze again with a small inward bias."""
    (target,) = spec.target_handles
    (state,) = obs.robot_joints
    robot = state.robot_id
    weight = sensor.mass_kg.get(target, 0.1) * 9.81
    if (
        sensor.hand_upward_force_n.get(robot, 0.0) >= 0.6 * weight
        or sensor.hand_net_force_n.get(robot, 0.0) > 1.6
        or sensor.fixture_contact_n.get(target, 0.0) > 1.0
        or sensor.hand_contact_targets.get(robot, ())
    ):
        return None
    hz = spec.control_hz
    ticks = int(np.ceil(0.54 * hz))
    if sum(len(c.targets_rad) for c in plans[i:]) + 2 * ticks > obs.remaining_budget.max_steps:
        return None
    arm = grasp_model(spec, initial)[0]
    hand = arm.indices[arm.arm_dof :]
    last = np.array(plans[i - 1].targets_rad[-1])
    delta = last[hand] - np.array(plans[i - 2].targets_rad[-1])[hand]
    released = last.copy()
    released[hand] -= np.clip(0.15 * delta, -0.09, 0.09)
    pressed = last.copy()
    limits = np.asarray(spec.joint_limits_rad)[hand]
    pressed[hand] = np.clip(last[hand] + np.clip(0.1 * delta, -0.054, 0.054), *limits.T)
    phase = smoothstep_quintic(ticks)[:, None]
    rows = np.vstack((last + phase * (released - last), released + phase * (pressed - released)))
    retry = replace(
        plans[i - 1],
        action_id=f"{obs.obs_seq}:reseat",
        obs_seq=obs.obs_seq,
        targets_rad=tuple(map(tuple, rows)),
        duration_s=len(rows) / hz,
    )
    result = list(plans)
    for k in range(i, len(plans)):
        rows = np.array(plans[k].targets_rad) + (pressed - last)
        result[k] = replace(plans[k], targets_rad=tuple(map(tuple, rows)))
    if not path_clear(arm, (*plans[:i], retry, *result[i:]), spec, ()):
        return None
    result[i - 1] = replace(
        plans[i - 1],
        targets_rad=plans[i - 1].targets_rad + retry.targets_rad,
        duration_s=plans[i - 1].duration_s + retry.duration_s,
    )
    return retry, tuple(result)

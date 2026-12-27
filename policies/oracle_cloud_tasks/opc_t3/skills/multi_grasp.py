from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import corridor_clearance_m, grasp_approach_basis, phase_ramp, transform_points

from ._motion import (
    _HAND_ACCEL_RAD_S2, _HAND_JERK_RAD_S3, Arm, arms_for, cubic_spline_eval,
    motion_scale, palmar_grasp_basis, quintic, single_plan,
)
from ._pair import plan_pair


@dataclass(frozen=True)
class _Profile:
    alpha: float
    depth_m: float
    gain: float
    gate: float
    lateral_m: float
    lead: float
    rot_rad: float
    spread_rad: float
    sync: float
    pitch_deg: float = 22.


FROZEN = {
    3: _Profile(.71, .144, 4., .11, .007, -.08, -1.65, -.05, 2.),
    4: _Profile(.71, .150, 2., .12, .008, -.06, -1.67, -.065, 4., 21.),
    5: _Profile(.71, .149, 4., .11, .009, -.08, -1.69, 0., 2.),
    6: _Profile(.74, .147, 2., .16, .007, 0., -1.65, -.05, 4.),
}


@dataclass(frozen=True)
class _Grip:
    score: float
    rotation: np.ndarray
    grasp: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    advances: np.ndarray
    scoop_radius_m: float | None = None


def _cloud(obj: ObjectGeometryView) -> np.ndarray:
    if obj.pose_world is None:
        raise ValueError("missing target pose")
    if obj.vertices_local_m:
        local = obj.vertices_local_m
    elif obj.bbox_extents_m:
        local = np.array(list(product((-.5, 0., .5), repeat=3))) * obj.bbox_extents_m
    else:
        raise ValueError("missing target geometry")
    return transform_points(local, obj.pose_world)


def _pair_candidates(clouds, positions, center):
    x, y, _ = positions[1] - positions[0]
    heights = [np.ptp(p[:, 2]) for p in clouds]
    short = min(heights) < .026
    group = np.vstack(clouds)
    opened = np.array([0., -.33, .54, 0.] + [.245, .45]*4)
    flex = np.array([.62, .79, 1., 0.] + [1.08, 1.25]*4)
    for thumb, sign in enumerate((0., np.pi)):
        other = 1-thumb
        diff = heights[other] - heights[thumb]
        tilt = np.clip(diff*145., -1., 6.) if short else 0.
        for turn in (0., -.18, .18, -.38, .38):
            yaw = np.arctan2(y, x) + sign + turn
            rotation, u, v = grasp_approach_basis(yaw, 22.-tilt)
            span = np.ptp(group @ u)
            summed = sum(np.ptp(p @ u) for p in clouds)
            score = (2*abs(turn) + 3*(np.ptp(clouds[thumb] @ v) - np.ptp(clouds[other] @ v))
                     + 3*max(0., span-.128))
            if short:
                score += .8 * (diff < 0.)
                alpha = np.clip(.49 + (.105-summed)*2., .38, .74)
            else:
                alpha = np.clip(.54 + (.105-summed)*3., .44, .78)
            grasp = center + [0., 0., .06] - .0025*tilt*u
            yield _Grip(score, rotation, grasp, opened, opened + alpha*(flex-opened),
                        np.array([.08, -.08, -.08, -.08, -.08]))


def _shape_grip(cfg, clouds, positions, thumb, u, v, hand_y, midpoint, span):
    line = np.array([.026, .004, -.016, -.036]) + cfg.lateral_m
    line[0] -= .060*cfg.spread_rad
    limits = []
    for points in clouds:
        lateral = points @ v - hand_y
        radial = points @ u - midpoint
        miss = np.maximum(np.abs(lateral[:, None]-line) - .007, 0.)
        limits.append((radial[:, None] - 1.6*miss).max(axis=0))
    reach = np.asarray(limits)
    deficit = span/2 - reach.max(axis=0)
    extra = np.clip(cfg.gain*deficit, -.035, .235)
    extra[1:3] *= .55
    phases = np.clip(cfg.sync*deficit, -.12, .22)
    phases[[0, -1]] += cfg.gate
    x = positions @ u - midpoint
    y = positions @ v - hand_y
    front = np.arange(len(x)) != thumb
    ends = np.hypot(line[:, None]-y[front], np.maximum(.004-x[front], 0.))
    missed = np.maximum(ends.min(axis=0)-.012, 0.).sum()
    torque = abs(y[front].mean()) + .6*abs(y[thumb])
    outer = np.flatnonzero(front)[np.argsort(y[front])[[0, -1]]]
    gaps = np.maximum(0., span/2-reach[outer]-.012)
    assignment = gaps[0, :, None] + gaps[1, None, :]
    np.fill_diagonal(assignment, np.inf)
    rank = 30*missed + 23*torque + 9*np.std(x[front]) + min(.80, 36*assignment.min())
    return .65*rank, extra, np.clip(phases, -.2, .24)


def _cluster_candidates(clouds, positions, center):
    cfg = FROZEN[min(len(clouds), 6)]
    group = np.vstack(clouds)
    low = np.ptp(group[:, 2]) < .045
    for thumb, (x, y, _) in enumerate(center-positions):
        for turn in (0., -.24, .24, -.48, .48):
            rotation, u, v = grasp_approach_basis(np.arctan2(y, x)+turn, cfg.pitch_deg)
            radial, lateral = group @ u, group @ v
            span, width = np.ptp(radial), np.ptp(lateral)
            midpoint = (radial.min()+radial.max())/2
            thumb_y = positions[thumb] @ v
            hand_y = .72*thumb_y + .14*(lateral.min()+lateral.max())
            side_y = np.delete(positions @ v, thumb) - hand_y
            block = (clouds[thumb] @ u).min() - radial.min()
            score = (130*block + 45*np.maximum(abs(side_y)-.028, 0.).sum()
                     + 50*abs(thumb_y-hand_y) + .45*abs(turn) + 6*width
                     + 25*max(0., span-.132) + 10*abs(width-.061) + 18*max(0., span-.091))
            rank, extra, phases = _shape_grip(cfg, clouds, positions, thumb, u, v,
                                              hand_y, midpoint, span)
            alpha = np.clip(cfg.alpha + 1.55*(.085-span), .48, .91)
            opened = np.array([0., -.31, .54, -.10] + [.245, .44]*4)
            flex = np.array([.62-(cfg.rot_rad+1.58), .79, 1., 0.] + [1.08, 1.24]*4)
            closed = opened + alpha*(flex-opened)
            closed[3] = cfg.spread_rad
            closed[-2:] += .08
            closed[4:6] += .01
            closed[4:] += np.repeat(extra, 2)
            advances = np.r_[.16+cfg.lead, phases]
            radius = .035 + np.clip((span-.08)*.14, -.005, .008) if low else None
            if low:
                opened = np.array([0., -.51, 1.53, -.11] + [.01, 1.40]*3 + [.30, .93])
                closed = _scoop(closed[None], np.ones((1, 5)), radius, advances)[0]
            grasp = center + [0., 0., .06 + (cfg.depth_m-.147)]
            yield _Grip(score+rank, rotation, grasp, opened, closed, advances, radius)


_SCOOP = (
    ([.39, .25, .17, -.04, -.21, -.37, -.51], [1.38, 1.39, 1.35, 1.47, 1.54, 1.56, 1.53]),
    ([.69, .52, .37, .24, .14, .06, .01], [1.62, 1.67, 1.69, 1.66, 1.61, 1.52, 1.40]),
    ([.94, .76, .61, .48, .38, .32, .30], [1.33, 1.41, 1.42, 1.39, 1.30, 1.15, .93]),
)


def _scoop(rows: np.ndarray, travel: np.ndarray, radius_m: float, advances: np.ndarray) -> np.ndarray:
    stop = radius_m - .05*np.r_[0., advances[1:]]
    radii = .070 + (stop-.070)*travel
    knots = np.linspace(.01, .07, 7)
    for digit, index in enumerate((1, 4, 6, 8, 10)):
        mcp, pip = _SCOOP[0 if digit == 0 else 2 if digit == 4 else 1]
        rows[:, index] = cubic_spline_eval(knots, mcp, radii[:, digit]) + .05*travel[:, digit]**2
        rows[:, index+1] = cubic_spline_eval(knots, pip, radii[:, digit])
    return rows


def _stagger(chunks: tuple[ActionChunk, ...], arm: Arm, grip: _Grip, control_hz: float) -> tuple[ActionChunk, ...]:
    close = chunks[3]
    rows = np.array(close.targets_rad)
    indices = arm.indices[arm.arm_dof:]
    start = np.array(chunks[2].targets_rad[-1])[indices]
    end = rows[-1, indices]
    phase = phase_ramp(len(rows))[:, None]
    warp = .5 * np.sin(np.pi*phase)**2
    travel = quintic(phase + warp*grip.advances)
    progress = np.repeat(travel, [4, 2, 2, 2, 2], axis=1)
    progress[:, 3] = quintic(phase - warp*grip.advances[0])[:, 0]
    hand = start + (end-start)*progress
    if grip.scoop_radius_m is not None:
        scoop = _scoop(hand.copy(), travel, grip.scoop_radius_m, grip.advances)
        origin = _scoop(start[None].copy(), np.zeros((1, 5)), grip.scoop_radius_m, grip.advances)
        hand = scoop + (1-progress)*(start-origin) + progress*(end-scoop[-1])
    hand[-1] = end
    limits = arm.limits[arm.arm_dof:]
    for digit in range(1, arm.hand_dof):
        path = hand[:, digit]
        speed = arm.hand_speed_rad_s(arm.arm_dof + digit)
        if (np.all((limits[digit, 0] <= path) & (path <= limits[digit, 1]))
                and motion_scale(path, start[digit], control_hz, speed, _HAND_ACCEL_RAD_S2, _HAND_JERK_RAD_S3) <= 1.):
            rows[:, indices[digit]] = path
    return (*chunks[:3], replace(close, targets_rad=tuple(map(tuple, rows))), *chunks[4:])


def plan_multi_grasp(
    spec: TaskPublicSpec, obs: ObservationFrame, targets: tuple[ObjectGeometryView, ...],
    distractors: tuple[ObjectGeometryView, ...] = (),
) -> tuple[ActionChunk, ...]:
    if len(targets) < 2 or any(o.handle_id not in spec.target_handles for o in targets):
        raise ValueError("invalid target cluster")
    arm, = arms_for(spec, obs)
    clouds = [_cloud(obj) for obj in targets]
    positions = np.array([(p.min(0)+p.max(0))/2 for p in clouds])
    if len(targets) == 2:
        result = plan_pair(spec, obs, arm, clouds, positions, distractors)
        if result is not None:
            return result
    center = positions.mean(axis=0)
    generate = _pair_candidates if len(targets) == 2 else _cluster_candidates
    options = []
    for grip in generate(clouds, positions, center):
        if arm.tree is not None:
            grasp_point = center + np.array([0., 0., grip.grasp[2] - center[2] - 0.06], dtype=float)
            yaw_u = float(np.arctan2(grip.rotation[1, 2], grip.rotation[0, 2]))
            palm_pos, palm_rot, preshape = arm.preshape_for_grasp(
                grasp_point, palmar_grasp_basis(yaw_u, 22.0), table_height_m=spec.table_height_m, min_tip_clearance_m=0.006,
            )
        else:
            palm_pos, palm_rot, preshape = grip.grasp, grip.rotation, grip.opened
        approach_vec = np.array([0.0, 0.0, -1.0]) if arm.tree is not None else palm_rot[:, 2]
        reach = palm_pos - .15 * approach_vec
        clearance = corridor_clearance_m(palm_pos, reach, distractors, .035)
        if clearance > 0:
            options.append((grip.score + max(0., .04-clearance), grip, palm_pos, palm_rot, preshape))
    for _, grip, palm_pos, palm_rot, preshape in sorted(options, key=lambda item: item[0]):
        contact, error = arm.solve(palm_pos, palm_rot)
        if error > .005:
            continue
        if arm.profile == "xhand":
            closed = arm.ensure_closure(grip.closed, .550001)
            if np.maximum(closed, 0.).mean() < .55:
                raise ValueError("insufficient flexion range")
            opened = preshape if arm.tree is not None else grip.opened
        else:
            opened = preshape
            closed = arm.closed()
        try:
            chunks = single_plan(
                spec, obs, arm, palm_rot, palm_pos, contact, closed,
                preshape=opened, thumb_lead=True,
                approach_dir=np.array([0.0, 0.0, -1.0]) if arm.tree is not None else None,
            )
        except ValueError:
            continue
        return _stagger(chunks, arm, grip, spec.control_hz) if arm.profile == "xhand" else chunks
    raise ValueError("no reachable cluster grasp within budget")

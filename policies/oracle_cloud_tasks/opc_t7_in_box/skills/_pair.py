from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from dg_contracts import ActionChunk, ObjectGeometryView, ObservationFrame, TaskPublicSpec
from dg_primitives import corridor_clearance_m, forward_kinematics

from ._motion import Arm, trajectory


@dataclass(frozen=True)
class PairPose:
    score: float
    rotation: np.ndarray
    grasp: np.ndarray
    opened: np.ndarray
    closed: np.ndarray
    gather_m: np.ndarray


def _tips(arm: Arm, hand: np.ndarray) -> np.ndarray:
    full = np.r_[arm.current[:arm.arm_dof], hand]
    if arm.tree is None:
        raise ValueError("missing hand kinematics")
    frames = arm.tree.link_transforms(full[list(arm.active_order)] if arm.active_order else full)
    if arm.palm_link not in frames or any(link not in frames for link in arm.fingertip_links):
        raise ValueError("missing fingertip transform")
    palm = frames[arm.palm_link]
    tips = np.array([frames[link][:3, 3] for link in arm.fingertip_links])
    return (tips - palm[:3, 3]) @ palm[:3, :3]


def _opposition(tips: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(tips[:, :, None] - tips[:, None, :], axis=-1)
    convergence = np.maximum(distances[0] - distances.min(axis=0), 0.)
    first = np.argmax(convergence.sum(axis=1))
    other = np.arange(tips.shape[1]) != first
    return np.stack((tips[:, first], tips[:, other].mean(axis=1)), axis=1)


def _contact_frame(pads: np.ndarray) -> np.ndarray | None:
    axis = pads[1] - pads[0]
    lateral = np.cross(axis, pads.mean(axis=0))
    if np.linalg.norm(axis) < .001 or np.linalg.norm(lateral) < 1e-6:
        return None
    axis /= np.linalg.norm(axis)
    lateral /= np.linalg.norm(lateral)
    return np.array([axis, lateral, np.cross(axis, lateral)])


def pair_poses(arm: Arm, clouds: list[np.ndarray], positions: np.ndarray,
               table_height_m: float) -> Iterator[PairPose]:
    """Align the closing pads to the two outer faces and leave room for the gap to collapse."""
    order = np.lexsort((positions[:, 1], positions[:, 0]))
    near, far = (clouds[i] for i in order)
    dx, dy, _ = positions[order[1]] - positions[order[0]]
    center = positions.mean(axis=0)
    origin = np.asarray(arm.base.xyz_m)
    if not np.isfinite(positions).all() or np.hypot(dx, dy) < .001:
        return
    closed = arm.closed()
    for pre in (arm._preflex_preshape(1.), arm.opened()):
        path = np.linspace(pre, closed, 7)
        tips = np.array([_tips(arm, q) for q in path])
        if not np.isfinite(tips).all():
            continue
        pads = _opposition(tips)
        frame = _contact_frame(pads[2])
        if frame is None:
            continue
        samples = [arm.collision_spheres(q) for q in path]
        if not all(pts.size and np.isfinite(pts).all() and np.isfinite(r).all() for pts, r in samples):
            continue
        points, radii = samples[0]
        nearest = np.argmin(np.linalg.norm(tips[0, :, None] - points, axis=-1), axis=1)
        pad_radius_m = np.median(radii[nearest])
        if not .001 <= pad_radius_m <= .025:
            continue
        for left, right, sign in ((near, far, 0.), (far, near, np.pi)):
            heights = np.array([np.ptp(p[:, 2]) for p in (left, right)])
            tops = np.array([p[:, 2].max() for p in (left, right)])
            tilt = np.clip(2.5 * (heights[1] - heights[0]), -.12, .12)
            for turn in (0., -.18, .18, -.38, .38):
                angle = np.arctan2(dy, dx) + sign + turn
                u = np.array([np.cos(angle), np.sin(angle), 0.])
                v = np.array([-u[1], u[0], 0.])
                axis = np.cos(tilt) * u + np.array([0., 0., np.sin(tilt)])
                rotation = np.column_stack((axis, v, np.cross(axis, v))) @ frame
                radial = (left - center) @ u, (right - center) @ u
                outer = np.array([radial[0].min(), radial[1].max()])
                inner = np.array([radial[0].max(), radial[1].min()])
                span = np.ptp(outer)
                gap = max(0., inner[1] - inner[0])
                lateral = [(p - center) @ v for p in (left, right)]
                widths = np.array([np.ptp(p) for p in lateral])
                world = pads @ rotation.T
                aperture = (world[:, 1] - world[:, 0]) @ u - 2. * pad_radius_m
                if aperture.max() - aperture.min() < .002:
                    continue
                contact = int(np.argmin(abs(aperture - (span - gap))))
                opening = max(0, contact - 1)
                start = int(np.argmin(abs(aperture[:opening+1] - (span+.009))
                                      + 4. * np.maximum(span+.004-aperture[:opening+1], 0.)))
                if aperture[start] < span - .006 or aperture[start] - aperture.min() < .002:
                    continue
                fraction = np.clip(contact/(len(path)-1) + .18, .68, 1.)
                stop = int(np.ceil(fraction * (len(path)-1)))
                low = min(np.min(pts @ rotation[2] - r) for pts, r in samples[start:stop+1])
                anchor = center + (.75 * outer.mean() + .10 * inner.mean()) * u
                anchor += .25 * sum(p.min() + p.max() for p in lateral) * v
                anchor[2] = max(left[:, 2].min(), right[:, 2].min()) + .36 * heights.min()
                grasp = anchor - world[contact].mean(axis=0)
                grasp[2] = max(grasp[2], table_height_m + .0025 - low)
                miss = np.maximum(world[contact, :, 2] + grasp[2] - tops, 0.)
                if np.any(miss > pad_radius_m):
                    continue
                score = (3. * max(0., span+.004-aperture[start]) + 2. * miss.sum()
                         + max(0., aperture.min() - (span-gap)) + .03 * abs(turn)
                         + .12 * (widths[0] - widths[1]) + .4 * abs(outer.mean())
                         + abs(grasp[2] + world[contact, :, 2].mean() - anchor[2]))
                end = arm.ensure_closure(pre + fraction * (closed-pre), .550001)
                # INVARIANT: The nearer pad must keep moving inward as the wrist follows the farther object.
                travel_m = min(.012, .40 * max(0., gap - .008), .4 * max(0., aperture[start]-aperture[stop]))
                inward = -u if (center-origin) @ u > 0. else u
                yield PairPose(float(score), rotation, grasp, path[start], end, travel_m * inward)


def _clear_of_table(arm: Arm, chunks: tuple[ActionChunk, ...], table_height_m: float) -> bool:
    rows = np.asarray([chunks[2].targets_rad[-1], *chunks[3].targets_rad])[:, arm.indices]
    sample = rows[np.linspace(0, len(rows)-1, min(len(rows), 9), dtype=int)]
    positions, rotations = forward_kinematics(arm.chain, sample[:, :arm.arm_dof], arm.base)
    for q, pos, rot in zip(sample, positions, rotations, strict=True):
        points, radii = arm.collision_spheres(q[arm.arm_dof:])
        if not np.all(points @ rot[2] + pos[2] - radii >= table_height_m):
            return False
    return True


def plan_pair(spec: TaskPublicSpec, obs: ObservationFrame, arm: Arm, clouds: list[np.ndarray],
              positions: np.ndarray, distractors: tuple[ObjectGeometryView, ...]) -> tuple[ActionChunk, ...] | None:
    if arm.tree is None or len(arm.fingertip_links) < 2:
        return None
    if min(spec.budget.max_actions, obs.remaining_budget.max_actions,
           spec.budget.max_steps, obs.remaining_budget.max_steps) < 5:
        raise ValueError("insufficient action budget")
    try:
        candidates = sorted(pair_poses(arm, clouds, positions, spec.table_height_m), key=lambda pose: pose.score)
    except (ValueError, np.linalg.LinAlgError):
        return None
    up = np.array([0., 0., 1.])
    for pose in candidates:
        start, rot = pose.grasp, pose.rotation
        finish = start + pose.gather_m
        if (corridor_clearance_m(start, start + .15*up, distractors, .035) <= 0.
                or corridor_clearance_m(finish, finish + .16*up, distractors, .035) <= 0.):
            continue
        try:
            contact, error = arm.solve(start, rot)
            if error > .005:
                continue
            gathered = contact
            if np.linalg.norm(pose.gather_m) > .001:
                gathered, error = arm.solve(finish, rot, contact)
                if error > .002 or np.max(abs(gathered-contact)) > .20:
                    continue
            pre = arm.waypoint(start + .075*up, rot, contact)
            reach = arm.raised(start + .15*up, rot, pre)
            lift = arm.raised(finish + .16*up, rot, gathered)
            phases = [("reach", np.r_[reach, pose.opened]), ("pregrasp", np.r_[pre, pose.opened]),
                      ("grasp", np.r_[contact, pose.opened]), ("close", np.r_[gathered, pose.closed]),
                      ("lift", np.r_[lift, pose.closed])]
            chunks = trajectory(spec, obs, (arm,), phases)
            if _clear_of_table(arm, chunks, spec.table_height_m):
                return chunks
        except (ValueError, np.linalg.LinAlgError):
            continue
    return None

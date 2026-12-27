"""Build a palmar closing arc from the observed kinematic tree."""

import numpy as np
from dg_primitives import (
    arm_hand_chain_from_embodiment,
    hand_kinematic_frame,
    kinematic_tree_from_embodiment,
)

from ._motion import Arm, _finger_paths


def _curl(arm, tips):
    # The opposing ray is separated from the group of parallel fingers.
    isolation = np.linalg.norm(tips - np.median(tips, axis=0), axis=1)
    opposite = np.argmax(isolation)
    low, high = arm.limits[arm.arm_dof :].T
    extent = np.where(high >= -low, high, low)
    neutral = arm.opened()
    pre, flex = neutral.copy(), neutral.copy()
    for i, path in enumerate(arm.finger_paths):
        if not path:
            continue
        opposed = i == opposite and isolation[i] > 1.25 * np.median(isolation)
        # Rotate the separated ray into opposition before descending.
        if opposed:
            pivot, *path = path
            pre[pivot] = flex[pivot] = np.sign(extent[pivot]) * np.pi / 2
        else:
            # Symmetric travel around neutral usually denotes finger spread.
            path = [k for k in path if min(high[k], -low[k]) < 0.65 * abs(extent[k])]
        if not path:
            continue
        # Distribute total bend along each ray, with stronger distal curl.
        s = np.linspace(0.0, 1.0, len(path))
        weights = 1 + (0.8 if opposed else 0.24) * s
        bend = np.deg2rad(80.0 if opposed else 106.0)
        sign = np.sign(extent[path])
        flex[path] = sign * bend * weights / weights.sum()
        pre[path] = sign * np.deg2rad((-20 + 46 * s) if opposed else (3 + 17 * s))
    return np.clip(pre, low, high), np.clip(flex, low, high)


def grasp_model(spec, obs):
    if not obs.valid or obs.track != spec.track:
        raise ValueError("invalid observation")
    (body,) = spec.embodiments
    (state,) = obs.robot_joints
    tree = kinematic_tree_from_embodiment(body)
    chain = arm_hand_chain_from_embodiment(body)
    names = body.joint_names
    n = body.arm_dof
    if not names[:n] or not names[n:] or len(body.fingertip_links) < 2:
        raise ValueError("missing arm or opposing hand geometry")
    indices = np.array([spec.joint_names.index(key) for key in names])
    bounds = np.asarray(spec.joint_limits_rad)[indices]
    positions = dict(zip(state.joint_names, state.positions_rad, strict=True))
    if not positions.keys() >= set(names):
        raise ValueError("incomplete joint observation")
    home = np.clip([positions[key] for key in names], *bounds.T)
    active = tuple(names.index(key) for key in tree.active_joint_names)
    order = [names.index(key) - n for key in tree.hand_joint_names]
    velocities = dict(zip(tree.active_joint_names, tree.joint_velocity_limits_rad_s, strict=True))
    arm = Arm(
        chain,
        body.base_pose_world,
        indices,
        home,
        bounds,
        n,
        body.hand_dof,
        tree,
        body.palm_link,
        body.fingertip_links,
        hand_order=tuple(order),
        active_order=active,
        velocity_limits=np.array([velocities[key] or np.inf for key in names]),
        finger_paths=_finger_paths(body),
        link_collision_spheres=body.link_collision_spheres,
    )

    def tip_positions(q):
        # Only use the per-link FK. Infer opposition from geometry below.
        snapshot = hand_kinematic_frame(
            tree, body.palm_link, body.fingertip_links, q_open=q[order], q_closed=q[order]
        )
        return np.array([snapshot["fingertip_open_palm_m"][k] for k in body.fingertip_links])

    tips = tip_positions(arm.opened())
    if not np.isfinite(tips).all():
        raise ValueError("opposing fingertips required")
    opened, closed = _curl(arm, tips)
    curled = tip_positions(closed)
    opposite = np.argmax(np.linalg.norm(tips - np.median(tips, axis=0), axis=1))
    fingers = np.arange(len(tips)) != opposite
    distal = np.array([0.0, 0.0, 1.0])
    extended = tips[fingers].mean(0)
    if np.linalg.norm(extended) > 1e-8 and extended[2] < 0.75 * np.linalg.norm(extended):
        distal = extended / max(1.0e-8, np.linalg.norm(extended))
    curl = curled[fingers].mean(0) - extended
    curl -= distal * curl.dot(distal)
    if np.linalg.norm(curl) < 1.0e-7:
        curl = tips[opposite] - extended
        curl -= distal * curl.dot(distal)
    if np.linalg.norm(curl) < 1e-7:
        curl = np.cross(distal, np.eye(3)[np.argmin(abs(distal))])
    curl /= np.linalg.norm(curl)
    cardinal = np.eye(3)[abs(curl).argmax()]
    if abs(cardinal @ curl) > np.cos(np.deg2rad(10.0)) and abs(cardinal @ distal) < 1.0e-7:
        curl = np.sign(cardinal @ curl) * cardinal
    frame = {
        "canonical_to_palm_rot": np.stack([curl, np.cross(distal, curl), distal]),
        "grasp_center_palm_m": 0.5 * (curled[opposite] + curled[fingers].mean(0)),
        "finger_reach_m": max(0.02, np.max(tips[fingers] @ distal)),
    }
    return arm, frame, opened, closed

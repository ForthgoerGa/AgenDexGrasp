"""Palm-normal conditioning for the three A077 vertical tabletop rigs."""

import numpy as np
from scipy.spatial.transform import Rotation

from .profiles import program, read

CELLS = tuple(f"{h}.xArm7.Table.Vertical" for h in ("XHand", "Shadow", "Wuji"))


def downward(direction):
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or d[2] >= 0:
        raise ValueError("Expected a finite world XYZ direction with z < 0")
    d = d / np.max(np.abs(d))
    if d[2] >= 0:
        raise ValueError("Downward component lost at floating point precision")
    return d / np.linalg.norm(d)


def previous_options(cell, d):
    if cell not in CELLS:
        raise ValueError(f"Expected one of {CELLS}")
    options = read("conditional.json")[cell]
    if d[2] >= -np.cos(np.deg2rad(55)):
        band = "oblique"
        if d[2] >= -np.cos(np.deg2rad(75)):
            options += read("side_loop.json")[cell]
            band = "horizontal"
        options += read("oblique.json")[band][cell]
    return options


def conditioned(cell, direction, options=None):
    d = downward(direction)
    if cell not in CELLS:
        raise ValueError(f"Expected one of {CELLS}")
    use_arm = False
    if options is None:
        options = previous_options(cell, d)
        if d[2] >= -np.cos(np.deg2rad(55)):
            profile = read("opposition.json")[cell]
            band = int(d[2] >= -np.cos(np.deg2rad(75)))
            use_arm = read("entry_bands.json")[cell][band]
            if profile["enabled"][band]:
                options += profile["horizontal" if band else "candidates"]
    cfg = program("shared")
    if use_arm:
        cfg["arm_entries"] = read("entries.json")[cell]
    cfg["direction"] = d
    cfg["alignment"] = options[0]
    cfg["alternatives"] = options[1:]
    return cfg


def align(control, p, r, pre, score, info):
    """Rotate each nominal palm toward the command around the opposed pad centre."""
    d = control.cfg["direction"]
    opt = control.cfg["alignment"]
    normal = r[:, :, 0]
    axis = np.cross(normal, d)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, normal @ d)
    turn = np.maximum(angle - np.deg2rad(opt["margin_deg"]), 0)
    delta = Rotation.from_rotvec(
        axis * (turn / np.maximum(sine, 1e-12))[:, None]
    ).as_matrix()
    frame = delta @ r
    if "down_deg" in opt:
        down = np.array([0.0, 0.0, -1.0])
        tangent = down - d * d[2]
        tangent /= np.linalg.norm(tangent)
        yaw = np.deg2rad(opt["az_deg"])
        tangent = tangent * np.cos(yaw) + np.cross(d, tangent) * np.sin(yaw)
        alpha = np.deg2rad(opt["down_deg"])
        axis = d * np.cos(alpha) + tangent * np.sin(alpha)
        turn_axis = np.cross(normal, axis)
        turn_sine = np.linalg.norm(turn_axis, axis=1)
        turn = np.arctan2(turn_sine, normal @ axis)
        frame = (
            Rotation.from_rotvec(
                turn_axis * (turn / np.maximum(turn_sine, 1e-12))[:, None]
            ).as_matrix()
            @ r
        )
    if "twist_deg" in opt:
        twist = Rotation.from_rotvec(frame[:, :, 0] * np.deg2rad(opt["twist_deg"]))
        frame = twist.as_matrix() @ frame
    mid = control.hand["poses"][control.h < 0.05][2]
    target = p + (r - frame) @ mid
    up = np.array([0.0, 0.0, 1.0])
    pads = control.hand["paths"][control.h < 0.05][:12:2].reshape(-1, 3)
    low = target[:, 2] + (frame[:, 2] @ pads.T).min(1) - control.floor
    rise = np.maximum(0.0, 0.007 - low)
    target[:, 2] += opt["clearance"] * rise + opt["dz_mm"] * 0.001
    target += opt["dx_mm"] * 0.001 * frame[:, :, 2]
    if "depth_mm" in opt:
        target += 0.001 * opt["depth_mm"] * frame[:, :, 0]
        target += 0.001 * opt["lateral_mm"] * frame[:, :, 1]
    if "opposition" in opt:
        thumb, fingers = (
            control.hand["paths"][control.h < 0.05][opt["phase"]][0],
            control.hand["paths"][control.h < 0.05][opt["phase"]][1:4],
        )
        centre = thumb + opt["opposition"] * (fingers.mean(0) - thumb)
        delta = frame @ (mid - centre)
        delta[:, 2] *= 0.25
        target += np.clip(delta, -0.022, 0.022)
    approach = pre - p
    blend = opt["vertical"]
    path = (1 - blend) * approach + blend * 0.089 * up
    if opt.get("inward"):
        path = -frame[:, :, 0] * 0.089 + up * 0.016
    path *= 0.089 / np.linalg.norm(path, axis=1, keepdims=True)
    if "backoff" in opt:
        path = 0.089 * up - opt["backoff"] * frame[:, :, 0]
    cost = score + opt["tilt"] * turn + opt["table"] * rise
    cost += 100 * (frame[:, 2, 0] >= 0)
    return target, frame, target + path, cost, info


def choose(plan, points, env, home):
    """Use the A077 point-cloud proxy to compare the hand's fitted alternatives."""
    from .preview import QhullError, build, predict

    cfg = plan.original_cfg
    try:
        model = build(
            plan.robot, points, plan.floor, cfg["preview"].get("density", 540)
        )
    except (ValueError, QhullError):
        return
    if cfg.get("robust_search"):
        from .robust_search import select_grasp

        select_grasp(plan, points, env, home, model, cfg["robust_search"])
        return
    quality = predict(model, plan)
    best = plan
    for option in cfg["alternatives"]:
        if quality >= cfg["preview"]["safe"]:
            break
        trial = type(plan)(plan.robot, dict(cfg, alignment=option, alternatives=[]))
        trial.plan(points, env, home)
        score = predict(model, trial)
        if score > quality + cfg["preview"]["margin"]:
            best, quality = trial, score
    settings = cfg.get("arm_entries")
    if settings and best.ok and quality < cfg["preview"]["safe"]:
        from .arm_entry import arm_paths

        for trial in arm_paths(best, settings):
            value = predict(model, trial)
            if value > quality + cfg["preview"]["margin"]:
                best, quality = trial, value
            if quality >= cfg["preview"]["safe"]:
                break
    if best is not plan:
        plan.__dict__.update(best.__dict__)

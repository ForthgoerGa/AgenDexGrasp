"""Use cloud preview contact order to place the wrist between opposing pads."""

import numpy as np

from .arm_entry import arm_paths
from .pregrasp import reshape, score


def displacement(pads, center, preview, hand):
    thumb = pads[0]
    fingers = pads[1:4].mean(axis=0)
    axis = fingers - thumb
    width = np.linalg.norm(axis)
    if width < 0.015:
        return None
    axis = axis / width
    thumb_time = preview.get("thumb") or 266
    finger_time = preview.get("fingers") or 266
    lag = np.clip((thumb_time - finger_time) / 22, -1, 1)
    correction = {"XHand": 0.015, "Shadow": 0.009, "Wuji": 0.012}[hand]
    offset = center - (thumb + fingers) * 0.5
    across = float(np.clip(0.45 * (offset @ axis) + lag * correction, -0.019, 0.019))
    return across * axis + np.clip(0.35 * (offset - (offset @ axis) * axis), -0.009, 0.009)


def recenter(plan, points, hand, proxy, model, edit, audit):
    preview = audit["original_preview"]
    if preview.get("reason") != "low" or preview["grip"] == 3:
        return
    x, frame, *_ = plan.arm.fk(plan.cmd[plan.grip, :plan.n])
    normal = frame[0, :, 0]
    side = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 0.2:
        return
    side /= np.linalg.norm(side)
    q = plan.cmd[plan.start+24, plan.n:]
    pads = plan.hand["pad_fk"](q) @ frame[0].T + x[0]
    reference = np.quantile(points, [0.08, 0.92], axis=0).mean(0)
    move = displacement(pads, reference, preview, hand)
    if move is None:
        return
    depth = np.clip(1000 * (move[:2] @ normal[:2]) / (normal[:2] @ normal[:2]), -18, 18)
    across = np.clip(1000 * (move @ side), -18, 18)
    dz = np.clip(1000 * move[2] - depth * normal[2], -5, 12)
    audit["shift_mm"] = [round(float(a), 2) for a in (depth, across, dz)]
    route = [(56, 0, 0, depth, across, dz, 10)]
    audit["recenter"] = "unreachable"
    for path in arm_paths(plan, route):
        spread, opening = {"XHand": (0.78, 0.02), "Wuji": (0.52, 0.12),
                           "Shadow": (0.50, 0.10)}[hand]
        trial = reshape(path, spread, opening)
        diag = {}
        audit["shift_preview"] = diag
        quality = score(proxy, trial, edit, diagnostic=diag)
        if quality < 0.45 or diag["paired"] < 12 or diag["grip"] != 3:
            audit["recenter"] = "contact_rejected"
            return
        confirm = {}
        audit["shift_confirm"] = confirm
        if score(model, trial, edit, diagnostic=confirm) < 0.40 or confirm["grip"] != 3:
            audit["recenter"] = "confirm_rejected"
            return
        audit["recenter"] = "accepted"
        trial.pregrasp_mode = "grip_center"
        plan.__dict__.update(trial.__dict__)

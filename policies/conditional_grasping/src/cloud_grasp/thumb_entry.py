"""Align the closing corridor to the observed object before moving the wrist."""

import numpy as np

from .arm_entry import arm_paths
from .pregrasp import approaches, reshape, score
from .preview import build


def routes(plan, points, hand):
    x, frame, *_ = plan.arm.fk(plan.cmd[plan.grip, : plan.n])
    normal = frame[0, :, 0]
    side = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 1e-5:
        return []
    side /= np.linalg.norm(side)
    q = plan.cmd[plan.start + 22, plan.n :]
    pads = plan.hand["pad_fk"](q) @ frame[0].T + x[0]
    thumb = pads[0]
    fingers = pads[1:4].mean(0)
    thumb_share = {"XHand": 0.62, "Wuji": 0.60, "Shadow": 0.53}[hand]
    anchor = thumb_share * thumb + (1 - thumb_share) * fingers
    lower, upper = np.quantile(points, [0.05, 0.95], axis=0)
    center = (lower + upper) / 2
    delta = 1000 * (center - anchor)
    along = float(np.clip(delta @ normal, -9, 13))
    across = float(np.clip(delta @ side, -13, 13))
    minimum = max(0, 1000 * (plan.floor + 0.009 - thumb[2]))
    rise = float(np.clip(max(minimum, delta[2] * 0.32), 0, 10))
    offset = float(np.clip(1000 * (fingers - thumb) @ side * 0.12, -12, 12))
    if abs(normal[2]) > 0.65:
        return [
            (20, 0, 0, along, across, rise, 4),
            (32, offset, 0, 3, offset, 2, 8),
        ]
    return [
        (58, 0, 0, along, across, rise, 9),
        (40, offset, 12, 7, offset, 4, 15),
        (65, -offset, -8, -4, across, rise, 5),
    ]


def refine(plan, points, model, checks, hand):
    audit = {"branch": "preserved", "routes": [], "origin": getattr(plan, "pregrasp_mode", "base")}
    plan.entry_audit = audit
    if not plan.ok or audit["origin"].startswith("path"):
        return
    edit = plan.original_cfg.get("contact_edit")
    proxy = checks[0][0] if checks else model
    if proxy is model or not plan.original_cfg["robust_search"].get("section"):
        proxy = build(plan.robot, points, plan.floor, 540, section="principal")
    audit["original_preview"] = {}
    prior = score(proxy, plan, edit, diagnostic=audit["original_preview"])
    audit["prior"] = round(float(prior), 4)
    if prior > 0.77:
        check = score(model, plan, edit)
        audit["prior_confirm"] = round(float(check), 4)
        if check > 0.65:
            audit["branch"] = "prior_pass"
            return
    spread, draw = {"XHand": (0.76, -0.08), "Wuji": (0.46, -0.14),
                    "Shadow": (0.58, 0.06)}[hand]
    paths = routes(plan, points, hand)
    best = max(0.42, prior * 0.75)
    audit["offered"] = len(paths)
    audit["branch"] = "no_feasible_route"
    winner = None
    for path in arm_paths(plan, paths):
        trial = reshape(path, spread, draw)
        value = score(proxy, trial, edit)
        record = {"route": int(path.arm_route), "value": round(float(value), 4)}
        audit["routes"].append(record)
        audit["branch"] = "preview_rejected"
        if value < 0.45 or 0.5 * (value + 1) <= best:
            continue
        confirm = score(model, trial, edit)
        record["confirm"] = round(float(confirm), 4)
        quality = (value + confirm) / 2
        if confirm < 0.4 or quality <= best + 0.04:
            continue
        best = quality
        winner = trial
        if best > 0.88:
            break
    if winner is not None:
        audit["branch"] = "new_route"
        winner.pregrasp_mode = "center" + str(winner.arm_route)
        plan.__dict__.update(winner.__dict__)
    elif plan.original_cfg["robust_search"].get("entry_recovery"):
        fallback(plan, hand, proxy, model, edit, audit, best)
        if plan.original_cfg["robust_search"].get("grip_center") and audit["recovery"] != "accepted":
            from .grip_center import recenter
            recenter(plan, points, hand, proxy, model, edit, audit)


def fallback(plan, hand, proxy, model, edit, audit, best):
    """Keep the nominal grasp and lift while delaying insertion until the thumb clears the table."""
    back, hover, feed, spread, thumb = {
        "XHand": (68, 22, 12, 0.85, 0.04),
        "Shadow": (52, 30, 10, 0.55, 0.10),
        "Wuji": (60, 26, 12, 0.54, 0.16),
    }[hand]
    audit["recovery"] = "no_ik"
    settings = {"paths": [[back, 0, hover, feed, spread, thumb]]}
    for trial in approaches(plan, settings):
        audit["late_preview"] = {}
        value = score(proxy, trial, edit, diagnostic=audit["late_preview"])
        audit["recovery_primary"] = round(float(value), 4)
        if value < 0.55:
            audit["recovery"] = "primary_fail"
            return
        check = score(model, trial, edit)
        audit["recovery_confirm"] = round(float(check), 4)
        if check < 0.5 or (value + check) / 2 <= best + 0.05:
            audit["recovery"] = "confirm_fail"
            return
        trial.pregrasp_mode = "late_entry"
        audit["recovery"] = "accepted"
        plan.__dict__.update(trial.__dict__)

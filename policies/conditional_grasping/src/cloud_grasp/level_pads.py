"""Use the opposed pad line and a horizontal slice of the observed cloud."""
import numpy as np

from .pregrasp import reshape, score

UP = np.array([0., 0., 1.])


def level_frames(normal, gap):
    """Solve the two wrist rolls that put opposed pads at equal height."""
    lateral = np.cross(UP, normal)
    norm = np.linalg.norm(lateral)
    radius = np.linalg.norm(gap[1:])
    if norm < 1e-6 or radius < 1e-6:
        return None
    lateral /= norm
    vertical = np.cross(normal, lateral)
    ratio = np.clip(-normal[2] * gap[0] / (norm * radius), -1, 1)
    across = np.sqrt(max(0., 1 - ratio ** 2))
    jaw = np.array([1., -1.])[:, None] * lateral * across + ratio * vertical
    ortho = np.cross(normal, jaw)
    y = (gap[1] * jaw - gap[2] * ortho) / radius
    return np.stack([np.broadcast_to(normal, y.shape), y, np.cross(normal, y)], 2)


def descending(normal, hand):
    tangent = -UP + normal * normal[2]
    sine = np.linalg.norm(tangent)
    if sine < 1e-8:
        return normal
    correction = {"XHand": 10., "Shadow": 9., "Wuji": 11.}[hand]
    angle = min(np.deg2rad(correction), 0.5 * np.arcsin(min(1., sine)))
    return normal * np.cos(angle) + tangent * (np.sin(angle) / sine)


def wrist_rise(arm, frame, goal, floor):
    x, basis, _, links = arm.fk(0.5 * (arm.lo + arm.hi))
    local = (links[0, -1] - x[0]) @ basis[0]
    height = goal[:, 2] + (frame @ local)[:, 2] - floor
    return np.maximum(0., 0.078 - height)


def balance_offset(diag, hand):
    t, f = diag.get("thumb"), diag.get("fingers")
    if t is None and f is None:
        return 0.0
    fraction = np.clip(((t or 266) - (f or 266)) / 30., -1., 1.)
    return float(fraction * {"XHand": .014, "Shadow": .008, "Wuji": .011}[hand])


def raise_wrist(frame, anchor, arm, hand):
    from scipy.spatial.transform import Rotation

    x, r, _, joints = arm.fk(0.5 * (arm.lo + arm.hi))
    local = (joints[0, -1] - x[0]) @ r[0] - anchor
    normal = frame[:, :, 0]
    slope = np.cross(normal, frame @ local)[:, 2]
    angle = {"XHand": 6., "Shadow": 19., "Wuji": 8.}[hand]
    rotation = Rotation.from_rotvec(normal * np.sign(slope)[:,None] * np.deg2rad(angle))
    return rotation.as_matrix() @ frame


def span_fit(paths, slab, side, hand):
    width = float(np.ptp(np.quantile(slab @ side, [.025,.975])))
    gaps = paths[:13,1:4].mean(1) - paths[:13,0]
    aperture = np.linalg.norm(gaps[:,1:],axis=1)
    phase = int(np.argmin(abs(aperture - width - .012)))
    share = {"XHand":.48,"Shadow":.45,"Wuji":.46}[hand]
    spread = float(np.clip((width + .024) / max(.04, aperture[0]),.31,1.0))
    advance = {"XHand":.006,"Shadow":.009,"Wuji":.007}[hand] * (1. - spread)
    return width,phase,share,spread,advance


def targets(control, points, hand, p, r, pre, cost, info):
    from .direction import align
    normal = control.cfg["direction"]
    clearance = getattr(control, "cfg", {}).get("alignment", {}).get("wrist_mode", False)
    if clearance:
        normal = descending(normal, hand)
    if control.cfg.get("alignment", {}).get("thin_pinch"):
        from .thin_pinch import fit
        return fit(control, points, hand, r, info)
    if control.cfg.get("alignment", {}).get("slice_grip"):
        from .slice_grip import fit
        return fit(control, points, hand, normal, p, r, pre, cost, info)
    thin = control.h < 0.05
    paths = control.hand["paths"][thin]
    phase, fraction, push = {
        "XHand": (8, 0.56, 0.008),
        "Shadow": (9, 0.50, 0.013),
        "Wuji": (7, 0.57, 0.009),
    }[hand]
    pads = paths[phase]
    gap = pads[1:4].mean(0) - pads[0]
    frames = level_frames(normal, gap)
    if frames is None:
        return align(control, p, r, pre, cost, info)
    # INVARIANT: Opposite rolls share the commanded normal and put the thumb on opposite sides.
    frame = frames[np.arange(len(r)) // 2 % 2]
    anchor = pads[0] + fraction * gap
    balance = control.cfg.get("alignment", {}).get("balance_m")
    if balance is not None:
        frame = raise_wrist(frame, anchor, control.arm, hand)
        anchor = anchor - balance * gap / max(1e-6, np.linalg.norm(gap))
    z = control.floor + 0.52 * control.h
    slice_points = points[np.abs(points[:, 2] - z) <= max(0.016, 0.18 * control.h)]
    if len(slice_points) < 16:
        slice_points = points
    side = np.cross(UP, normal)
    side /= np.linalg.norm(side)
    basis = np.stack([side, np.cross(side, UP)], 1)
    middle = np.quantile(slice_points @ basis, [0.04, 0.96], axis=0).mean(0)
    span = control.cfg.get("alignment", {}).get("span", False)
    if span:
        width, phase, fraction, spread, push = span_fit(paths, slice_points, side, hand)
        pads = paths[phase]
        gap = pads[1:4].mean(0) - pads[0]
        anchor = pads[0] + fraction * gap
        control.span_fit = [round(width*1000,2), phase, round(spread,4)]
    center = basis @ middle + UP * z + push * normal
    goal = center - frame @ anchor
    low = goal[:, 2] + (frame[:, 2] @ paths[:phase+1:2].reshape(-1, 3).T).min(1)
    lift = np.maximum(control.floor + 0.008 - low, 0)
    if clearance:
        wrist = wrist_rise(control.arm, frame, goal, control.floor)
        lift = np.maximum(lift, wrist)
        control.wrist_mm = [round(float(value * 1000), 2) for value in wrist[::2][:2]]
    goal[:, 2] += lift
    approach = goal - normal * 0.078 + UP * 0.021
    if clearance:
        approach = goal - normal * 0.049 + UP * 0.013
    if span:
        approach = goal - normal * (.032 + .048 * spread) + UP * .010
    return goal, frame, approach, 115.0 * lift, info


def refine(plan, points, env, home, hand, proxy, model):
    audit = plan.entry_audit
    reason = audit.get("original_preview", {}).get("reason")
    if reason not in ("low", "short", "angle", "unaligned") or plan.h < 0.05:
        return
    if audit["branch"] == "new_route" or getattr(plan, "pregrasp_mode", "") in ("late_entry", "grip_center"):
        return
    cfg = plan.original_cfg
    opt = dict(cfg["alignment"], multistart=True, entry_scale=0.85, level_hand=hand)
    attempt(plan, points, env, home, hand, proxy, model, opt, "level")
    if cfg["robust_search"].get("wrist_clearance") and audit["level"] != "accepted":
        alt = dict(opt, wrist_mode=True)
        attempt(plan, points, env, home, hand, proxy, model, alt, "wrist")
        if cfg["robust_search"].get("pad_balance") and audit["wrist"] != "accepted":
            offset = balance_offset(audit.get("wrist_preview", {}), hand)
            audit["balance_mm"] = round(offset * 1000, 2)
            attempt(plan, points, env, home, hand, proxy, model,
                    dict(alt, balance_m=offset), "balance")
            if cfg["robust_search"].get("span_entry") and audit["balance"] != "accepted":
                attempt(plan, points, env, home, hand, proxy, model,
                        dict(alt, span=True, balance_m=0.), "span")
                if cfg["robust_search"].get("slice_grip") and audit["span"] in ("no_ik","span_preview_failed","span_confirm_failed"):
                    bias = balance_offset(audit.get("span_preview", {}), hand)
                    attempt(plan, points, env, home, hand, proxy, model,
                            dict(alt, slice_grip=True, balance_m=bias), "slice")
                    if cfg["robust_search"].get("arc_clearance") and audit["slice"] != "accepted":
                        from .slice_grip import clearance_edit
                        change = clearance_edit(audit.get("slice_preview"), hand)
                        if change:
                            attempt(plan, points, env, home, hand, proxy, model,
                                    dict(alt, slice_grip=True, balance_m=bias, arc=change), "arc")


def attempt(plan, points, env, home, hand, proxy, model, opt, mode):
    cfg = plan.original_cfg
    audit = plan.entry_audit
    trial = type(plan)(plan.robot, dict(cfg, alignment=opt, alternatives=[]))
    trial.plan(points, env, home)
    if mode == "span" and hasattr(trial, "span_fit"):
        audit["span_fit"] = trial.span_fit
    if mode == "slice" and hasattr(trial, "slice_fit"):
        audit["slice_fit"] = trial.slice_fit
    if mode == "arc" and hasattr(trial, "slice_fit"):
        audit["arc_fit"] = trial.slice_fit
    if mode == "wrist":
        audit["wrist_mm"] = getattr(trial, "wrist_mm", [])
    if hasattr(trial, "path_check"):
        audit[mode + "_path"] = trial.path_check
    audit[mode] = "no_ik"
    if not trial.ok:
        return
    spread, draw = {"XHand": (0.72, -0.08), "Shadow": (0.48, 0.06), "Wuji": (0.52, -0.12)}[hand]
    if mode == "span":
        if "span_fit" not in audit:
            return
        spread = trial.span_fit[-1]
        draw = {"XHand":.10, "Shadow":.07, "Wuji":.15}[hand] * spread
    if mode == "slice":
        if "slice_fit" not in audit:
            return
        spread = trial.slice_fit["spread"]
        draw = {"XHand":-.06,"Shadow":.04,"Wuji":-.09}[hand] * spread
    if mode == "arc":
        if "arc_fit" not in audit:
            return
        spread = trial.slice_fit["spread"]
        draw = {"XHand":.14, "Shadow":.08, "Wuji":.02}[hand] * spread
    trial = reshape(trial, spread, draw)
    if mode in ("span","slice","arc") and cfg["robust_search"].get("initial_lift"):
        plan.lift_trials = getattr(plan, "lift_trials", []) + [(mode, trial)]
    for name, world in ((mode+"_preview", proxy), (mode+"_confirm", model)):
        diag = {}
        audit[name] = diag
        quality = score(world, trial, cfg.get("contact_edit"), diagnostic=diag)
        if quality < 0.4 or diag["grip"] != 3 or diag["paired"] < 10:
            audit[mode] = name + "_failed"
            return
        if mode in ("slice", "arc"):
            from .slice_grip import stable
            if not stable(diag):
                audit[mode] = name + "_unstable"
                return
    if mode == "span" and cfg["robust_search"].get("early_guard"):
        if any(audit[key][finger] is not None or (audit[key][finger[6:]] or 266) < plan.start
               for key in ("span_preview", "span_confirm")
               for finger in ("early_thumb", "early_fingers")):
            audit[mode] = "early_contact"
            return
    audit[mode] = "accepted"
    trial.pregrasp_mode = {"level":"level_pads", "wrist":"wrist_clearance", "balance":"pad_balance", "span":"span_entry", "slice":"slice_grip", "arc":"arc_clearance"}[mode]
    trial.entry_audit = audit
    plan.__dict__.update(trial.__dict__)

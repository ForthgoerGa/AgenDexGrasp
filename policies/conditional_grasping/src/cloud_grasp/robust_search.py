"""Choose a single arm and hand plan using perturbed cloud previews."""

import math

import numpy as np

from .arm_entry import arm_paths
from .direction import conditioned, downward
from .preview import build, predict


def band(direction):
    tilt = math.degrees(math.acos(-float(downward(direction)[2])))
    return "high" if tilt >= 75 else "mid" if tilt >= 55 else "low"


def configure(cell, direction, profiles):
    cfg = conditioned(cell, direction)
    settings = profiles[cell][band(direction)]
    if settings:
        cfg["robust_search"] = settings
        if settings.get("feedback"):
            cfg["feedback"] = settings["feedback"]
        if settings.get("contact_edit"):
            cfg["contact_edit"] = settings["contact_edit"]
    return cfg


def select_grasp(plan, points, env, home, model, settings):
    cfg = plan.original_cfg
    axis = cfg["direction"][:2].copy()
    norm = np.linalg.norm(axis)
    axis = axis / norm if norm > 1e-8 else np.array([1.0, 0.0])
    side = np.array([-axis[1], axis[0]])
    delta = settings["jitter_mm"] / 1000
    shifts = [
        delta * (math.cos(a) * axis + math.sin(a) * side)
        for a in np.deg2rad(settings["angles"])
    ]
    models = []
    for i, density in enumerate(settings["densities"]):
        mode = settings.get("section") if i == 0 else None
        if mode or density != 540:
            models.append(build(plan.robot, points, plan.floor, density, section=mode))
        else:
            models.append(model)
    checks = list(zip(models, shifts, strict=True))
    best = plan
    quality = -2.0
    tried = 0
    candidates = []

    def consider(candidate):
        if settings.get("axial_mm"):
            from .axial import staged

            line = staged(candidate, settings["axial_mm"])
            if line is not None:
                candidate = line
        nonlocal best, quality, tried
        tried += 1
        score = predict(model, candidate)
        if score >= 0.0:
            total = score
            for j, (proxy, offset) in enumerate(checks):
                value = predict(
                    proxy, candidate, offset=offset, motion_cost=settings["motion_cost"]
                )
                total += max(0.0, value)
                if (total + len(checks) - j - 1) / (len(checks) + 1) <= quality:
                    return False
            score = total / (len(checks) + 1)
        if settings.get("pregrasp") and score >= 0.25:
            candidates.append((score, candidate))
        if score > quality + 0.003:
            best, quality = candidate, score
        return quality >= settings["safe"]

    options = cfg["alternatives"]
    extra = settings["options"]
    order = options[:5] + extra[:6] + options[5:12] + extra[6:] + options[12:]
    if not consider(plan):
        for opt in order:
            trial = type(plan)(plan.robot, dict(cfg, alignment=opt, alternatives=[]))
            trial.plan(points, env, home)
            if consider(trial):
                break
    if best.ok and quality < settings["safe"] and settings["routes"]:
        for trial in arm_paths(best, settings["routes"]):
            if consider(trial):
                break
    if settings.get("pregrasp"):
        from .pregrasp import refine

        refine(best, model, checks, candidates, settings["pregrasp"])
    if settings.get("thumb_entry"):
        from .thumb_entry import refine as refine_entry

        refine_entry(best, points, model, checks, settings["thumb_entry"])
        if settings.get("level_pads") and best.ok:
            from .level_pads import refine as level

            proxy = checks[0][0] if checks and settings.get("section") else None
            if proxy is None and best.entry_audit.get("original_preview"):
                proxy = build(best.robot, points, best.floor, 540, section="principal")
            level(best, points, env, home, settings["thumb_entry"], proxy, model)
    if settings.get("thin_pinch") and best.ok and best.h < 0.05:
        from .thin_pinch import refine as thin_refine
        thin_refine(best, points, env, home, settings["thin_pinch"], model)
    if settings.get("initial_lift") and best.ok:
        from .initial_lift import refine as initial
        initial(best, points, settings, checks, model)
    if best is not plan:
        plan.__dict__.update(best.__dict__)
    plan.robust_score = float(quality)
    plan.tried = tried


def from_cloud(cell, direction, profiles, base, points):
    """Choose a fixed per-hand, per-tilt profile using the commanded radial component."""
    from .near import radial

    d = downward(direction)
    b = band(d)
    side = int(d[:2] @ radial(base, points) < -1e-12)
    settings = profiles[cell][b]
    if "options" in settings:
        if side:
            raise ValueError("Expected a near-side direction for a near-only profile")
        return configure(cell, direction, profiles)
    return configure(cell, direction, {cell: {b: settings[str(side)]}})

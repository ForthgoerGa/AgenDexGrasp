"""Lift the wrist clear of the cloud before turning toward the grasp."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from .pregrasp import score, reshape
from .slice_grip import stable


def early(diag):
    return any(diag.get(key) is not None for key in ("early_thumb", "early_fingers"))


def detour(plan, hand, diag):
    arm = plan.arm
    q = plan.cmd[:, :plan.n]
    start = min(t for t in (diag["early_thumb"], diag["early_fingers"]) if t is not None)
    peak = int(np.clip(start, 29, 73))
    times = np.array([peak//2, peak, (peak+105)//2])
    pos, rot, *_ = arm.fk(q[times])
    rise = {"XHand":.072, "Shadow":.096, "Wuji":.083}[hand]
    goal = pos.copy()
    goal[:,2] += np.array([.56,1.,.61]) * rise
    knots = arm.ik(q[times], goal, rot, 24)
    error, _ = arm.check(knots, goal, rot)
    if not np.isfinite(error).all() or max(error) > .002:
        return None
    curve = PchipInterpolator([0,*times,105],np.vstack((q[0],knots,q[105])))(np.arange(106))
    if np.abs(np.diff(curve,axis=0)).max() > .05:
        return None
    if (arm.fk(curve)[3][:,-2:,2] < plan.floor + np.array([.102,.060])).any():
        return None
    out = reshape(plan,0.,0.)
    out.cmd[1:105,:plan.n] = curve[1:105]
    out.initial_fit = dict(peak=peak, rise_mm=round(rise*1000), first=start)
    return out


def refine(plan, points, settings, checks, model):
    audit = getattr(plan,"entry_audit",{})
    trials = getattr(plan,"lift_trials",[])
    if hasattr(plan,"lift_trials"):
        del plan.lift_trials
    if getattr(plan,"pregrasp_mode","base") not in ("base","pose"):
        return
    if audit.get("branch") in ("prior_pass","new_route"):
        return
    candidates = [("original",plan), *reversed(trials)]
    selected = next(((mode,c) for mode,c in candidates
                     if early(audit.get(mode+"_preview",{}))),None)
    if selected is None:
        return
    mode, source = selected
    audit["initial_source"] = mode
    trial = detour(source,settings["thumb_entry"],audit[mode+"_preview"])
    audit["initial"] = "no_ik"
    if trial is None:
        return
    audit["initial_fit"] = trial.initial_fit
    if checks and settings.get("section"):
        proxy = checks[0][0]
    else:
        from .preview import build
        proxy = build(plan.robot,points,plan.floor,540,section="principal")
    for name, world in (("initial_preview",proxy),("initial_confirm",model)):
        diag = audit[name] = {}
        quality = score(world,trial,plan.original_cfg.get("contact_edit"),diagnostic=diag)
        if quality < .4 or diag["grip"] != 3 or diag["paired"] < 10 or not stable(diag):
            audit["initial"] = name + "_failed"
            return
    audit["initial"] = "accepted"
    trial.pregrasp_mode = "initial_lift"
    trial.entry_audit = audit
    plan.__dict__.update(trial.__dict__)

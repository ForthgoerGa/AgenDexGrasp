"""Place an opposed pinch along the narrow side of a shallow object."""
import numpy as np

from .level_pads import descending, span_fit
from .pregrasp import reshape, score
from .preview import build

UP = np.array([0., 0., 1.])


def narrow_axis(points):
    _, directions = np.linalg.eigh(np.cov(points[:, :2].T))
    return np.r_[directions[:, 0], 0.]


def fit(control, points, hand, seeds, info):
    normal = descending(control.cfg["direction"], hand)
    seat = control.cfg.get("alignment",{}).get("low_seat")
    if seat:
        lower = points[points[:,2] <= control.floor + .54*control.h]
        if len(lower) >= 24:
            points = lower
    side = narrow_axis(points)
    paths = control.hand["paths"][True]
    width, phase, fraction, spread, _ = span_fit(paths, points, side, hand)
    pads = paths[phase]
    gap = pads[1:4].mean(0) - pads[0]
    axis = side - normal * (normal @ side)
    axis /= np.linalg.norm(axis)
    axis = np.array([-1.,1.])[:,None] * axis
    y = (gap[1]*axis - gap[2]*np.cross(normal,axis)) / max(np.linalg.norm(gap[1:]),1.e-8)
    frames = np.stack([np.broadcast_to(normal,y.shape), y, np.cross(normal,y)],2)
    frame = frames[np.arange(len(seeds)) // 2 % 2]
    basis = np.stack([side, np.cross(UP,side)],1)
    mid = np.quantile(points @ basis, [.03,.97], axis=0).mean(0)
    center = basis @ mid + UP * (control.floor + 0.42 * control.h)
    anchor = pads[0] + fraction * gap
    if seat:
        from .level_pads import balance_offset
        bias = balance_offset(seat,hand)
        anchor -= .5*bias*gap/max(np.linalg.norm(gap),1e-6)
        center += {"Shadow":.009,"Wuji":.005,"XHand":.006}[hand]*normal
    goal = center - frame @ anchor
    low = goal[:,2] + (frame[:,2] @ paths[:phase+1].reshape(-1,3).T).min(1)
    lift = np.maximum(control.floor + .004 - low,0.)
    if seat:
        lift = np.maximum(control.floor + .001 - low,0.)
    goal[:,2] += lift
    control.thin_spread = spread
    return goal,frame,goal+UP*.068,115*lift,info


def refine(plan, points, env, home, hand, model):
    if getattr(plan,"pregrasp_mode","base") != "base":
        return
    audit = getattr(plan,"entry_audit",{"branch":"disabled"})
    plan.entry_audit = audit
    cfg = plan.original_cfg
    edit = cfg.get("contact_edit")
    if audit.get("original_preview",{}).get("reason") == "pass":
        return
    proxy = build(plan.robot,points,plan.floor,540,section="principal")
    if "original_preview" not in audit:
        audit["original_preview"] = {}
        score(proxy,plan,edit,diagnostic=audit["original_preview"])
    if audit["original_preview"]["reason"] not in ("low","short"):
        return
    opt = dict(cfg["alignment"],multistart=True,entry_scale=.72,level_hand=hand,thin_pinch=True)
    trial = type(plan)(plan.robot,dict(cfg,alignment=opt,alternatives=[]))
    trial.plan(points,env,home)
    audit["thin"] = "no_ik"
    if not trial.ok:
        return
    draw = {"XHand":.01,"Wuji":.06,"Shadow":.03}[hand]
    trial = reshape(trial,trial.thin_spread,draw)
    for key,world in (("thin_preview",proxy),("thin_confirm",model)):
        diag = audit[key] = {}
        value = score(world,trial,edit,diagnostic=diag)
        if value < .52 or diag["grip"] != 3 or diag["paired"] < 12:
            audit["thin"] = key+"_failed"
            if cfg["robust_search"].get("thin_hold"):
                recover(plan,trial,diag,opt,points,env,home,hand,proxy,model)
            return
    trial.pregrasp_mode = "thin_pinch"
    trial.entry_audit = audit
    audit["thin"] = "accepted"
    plan.__dict__.update(trial.__dict__)


def squeeze(trial, hand):
    from .policy import smooth
    out = reshape(trial,0.,0.)
    u = smooth((np.arange(len(out.cmd)) - (out.grip-20)) / 30.)
    gain = {"Shadow":.09,"Wuji":.13,"XHand":.07}[hand]
    delta = gain * (trial.closed-trial.open)
    for ref in (out.cmd[:,out.n:],out.mix):
        if ref is not None:
            ref[:] = np.clip(ref+u[:,None]*delta,*trial.hand["limits"])
    out.tune = dict(trial.tune,hold_gain=gain)
    return out


def recover(plan,trial,diag,opt,points,env,home,hand,proxy,model):
    cfg = plan.original_cfg
    audit = plan.entry_audit
    hold = diag["grip"] == 3
    audit["hold_fit"] = "squeeze" if hold else "seat"
    audit["hold"] = "no_ik"
    if not hold:
        opt = dict(opt,low_seat=diag)
        trial = type(plan)(plan.robot,dict(cfg,alignment=opt,alternatives=[]))
        trial.plan(points,env,home)
        if not trial.ok:
            return
        trial = reshape(trial,.7*trial.thin_spread,-.05)
    trial = squeeze(trial,hand)
    for key,world in (("hold_preview",proxy),("hold_confirm",model)):
        data = audit[key] = {}
        value = score(world,trial,cfg.get("contact_edit"),diagnostic=data)
        if (value < .52 or data["grip"] != 3 or data["lift"] != 3
                or data["paired"] < 12 or max(data["desk_n"]) > 50.
                or data["early_thumb"] is not None or data["early_fingers"] is not None):
            audit["hold"] = key+"_failed"
            return
    trial.pregrasp_mode = "thin_hold"
    trial.entry_audit = audit
    audit["hold"] = "accepted"
    plan.__dict__.update(trial.__dict__)

"""Refine the final approach and closure from the observed contact geometry."""

import numpy as np
from dg_primitives import swept_clearance_profile


def _smooth(u):
    t = np.clip(u, 0., 1.)
    return t*t*(3.-2.*t)


def follow_target(m, close, probe, delta):
    """Recenter on a displaced target without dragging it back along the shelf."""
    shift = np.linalg.norm(delta[:2])
    if shift < .006 or shift >= .075 or m.expired(.35):
        return
    offset = np.clip(delta, [-.018, -.024, -.003], [.018, .024, .003])
    if delta[2] < -.008:
        # A toppled object calls for a new grasp if this one misses.
        offset[2] = .004
    # Align while open, then maintain the correction until the probe
    # has taken the weight. Join the original route at rest.
    rows = np.vstack([close, probe])
    gain = np.r_[_smooth(np.linspace(0., 2., len(close))),
                 _smooth(np.linspace(1.65, 0., len(probe)))]
    arm = rows[:, :m.n]
    pos, rot = m.arm_fk(arm)[:2]
    goal = pos + gain[:, None]*offset
    q = m.solve(arm, goal, rot, np.zeros_like(pos), 12)
    trial = rows.copy()
    trial[:, :m.n] = q
    miss = np.linalg.norm(m.arm_fk(q)[0]-goal, axis=1).max()

    def gaps(path):
        return np.asarray(swept_clearance_profile(
            m.body, path[::3], sample_stride=1, obstacle_boxes=m.clutter,
            **m.scene).per_tick_min_m)

    before, after = gaps(rows), gaps(trial)
    safe = (miss < .006 and np.all(after >= np.minimum(-.011, before-.002))
            and abs(np.diff(q, axis=0)).max() < .045)
    if m.debug:
        m.debug("recenter", bool(safe), "target displacement", dict(
            shift_mm=float(1000*shift), clearance_mm=float(1000*after.min()),
            ik_mm=float(1000*miss)))
    if safe:
        close[:] = trial[:len(close)]
        probe[:] = trial[len(close):]


def clear_lip(m, rows, spare):
    """Pull the hand outside the lip for the part of the turn crossing the roof."""
    if m.expired(.8) or len(rows) < 40:
        return
    lo, hi = m.box
    p, r = m.arm_fk(rows[:, :m.n])[:2]
    gap = np.asarray(swept_clearance_profile(
        m.body,rows,sample_stride=1,**m.scene).per_tick_min_m)
    # Exclude deliberate contact near the grasp. A deep overlap on the
    # approach can trap a finger above the roof as the wrist drops.
    turn = (p[:,0] < lo[0]+.036) & (p[:,2] > hi[2]-.12)
    risk = np.where(turn,gap,.05)
    i = int(risk.argmin())
    if risk[i] > -.017 or i < 12 or i >= len(rows)-24:
        return
    left, right = max(0,i-int(.74*m.hz)),min(len(rows)-1,i+int(.74*m.hz))
    t = np.arange(left,right+1)
    gain = _smooth(np.minimum((t-left)/(i-left),(right-t)/(right-i))*1.42)
    # A backward translation clears both the side wall and roof. Sample
    # lateral directions as well to accommodate limited wrist retraction.
    shifts = np.array([[-x,y,0.] for x in (.055,.090,.125,.165)
                       for y in (0.,-.065,.065)])
    stride = np.unique(np.r_[np.arange(0,len(t),4),i-left,len(t)-1])
    idx = t[stride]
    goal = p[idx]+gain[stride,None]*shifts[:,None]
    q = rows[idx,:m.n]
    arm = m.solve(np.tile(q,(len(shifts),1)),goal.reshape(-1,3),
                  np.tile(r[idx],(len(shifts),1,1)),np.zeros((goal.size//3,3)),19,.08)
    options = np.tile(rows[idx],(len(shifts),1,1))
    options[:,:,:m.n] = arm.reshape(len(shifts),len(idx),m.n)
    swept = swept_clearance_profile(m.body,options.reshape(-1,len(m.home)),
                                    sample_stride=1,**m.scene)
    gaps = np.array(swept.per_tick_min_m).reshape(len(shifts),-1)
    cost = np.maximum(.008-gaps,0.)
    jumps = np.max(abs(np.diff(options[:,:,:m.n],axis=1)),axis=(1,2))
    rank = cost.max(1)+.12*cost.sum(1)+.032*jumps+.04*np.linalg.norm(shifts,axis=1)
    for k in np.argsort(rank)[:4]:
        trial = rows[t].copy()
        delta = options[k,:,:m.n]-q
        trial[:,:m.n] += np.stack([np.interp(t,idx,d) for d in delta.T],axis=1)
        trial = np.clip(trial,*m.limits.T)
        after = swept_clearance_profile(m.body,trial,sample_stride=1,**m.scene)
        clearance = np.array(after.per_tick_min_m)
        best = clearance[turn[t]].min()
        ok = (best > risk[i]+.006 and np.all(clearance >= np.minimum(-.010,gap[t]-.002))
              and abs(np.diff(trial[:,:m.n],axis=0)).max() < .065)
        if m.debug:
            miss = np.linalg.norm(m.arm_fk(options[k,:,:m.n])[0]-goal[k],axis=1).max()
            m.debug("lip",bool(ok),"retract during turn",dict(
                ik_mm=float(1000*miss),clearance_mm=float(1000*best),
                prior_mm=float(1000*risk[i]),steps=float(spare)))
        if ok:
            rows[t] = trial
            return


def _floor(m, rows):
    p, r = m.arm_fk(rows[:, :m.n])[:2]
    tips = m.hand(rows[:, m.n:], r, False)[0][:, m.pads]
    gap = p[:, 2] + (tips[:, :, 2]-m.r[m.pads]).min(1) - m.box[0][2]
    return gap, p, r


def glide(m, chunks, steps):
    """Compensate the lowest pad's arc, including the joins into open and probe."""
    if m.expired(.12):
        return
    entry, close, probe = chunks[:3]
    opened = entry[-1]
    stroke = close[-1, m.n:] - opened[m.n:]
    # Sample at equal fractions of *finger travel*, independent of retiming.
    progress = (close[:, m.n:] - opened[m.n:]) @ stroke / max(stroke@stroke, 1.e-12)
    phase = np.linspace(0., 1., 5)
    knots = np.linspace(opened, close[-1], 5)
    knots[:, :m.n] = np.stack([np.interp(phase, np.r_[0.,progress], a)
                                for a in np.vstack([opened,close])[:, :m.n].T], axis=1)
    gap, p, r = _floor(m, knots)
    rise = np.maximum(0., .0025-gap)
    if rise.max() < .0001:
        return
    goal = p.copy()
    goal[:, 2] += rise
    q = m.solve(knots[:, :m.n], goal, r, np.zeros_like(p), 14)
    correction = q-knots[:, :m.n]
    knots[:, :m.n] = q
    final, actual, _ = _floor(m, knots)
    miss = np.linalg.norm(actual-goal,axis=1).max()
    margin = swept_clearance_profile(m.body, knots, sample_stride=1, **m.scene)
    safe = miss < .006 and np.max(abs(correction)) < .30
    if m.debug:
        m.debug("glide", bool(safe), "pad arc", dict(
            ik_mm=float(1000*miss), clearance_mm=float(1000*margin.min_clearance_m),
            before_mm=float(1000*gap.min()), after_mm=float(1000*final.min()),
            steps=float(steps-sum(map(len,chunks))-m.hz)))
    if not safe:
        return
    # Apply only the correction so lateral feedback and easing are preserved.
    close[:, :m.n] += np.stack([np.interp(progress, phase, d) for d in correction.T],axis=1)
    span = min(len(entry), int(.36*m.hz))
    entry[-span:, :m.n] += _smooth(np.linspace(0.,1.,span))[:,None]*correction[0]
    probe[:, :m.n] += _smooth(np.linspace(1.,0.,len(probe)))[:,None]*correction[-1]


def align_descent(m, rows, steps):
    """Center the open pads over the grip before dropping past the rim."""
    if m.expired(.38):
        return
    center = m.grasps[-1]
    height = m.high[2]-m.low[2]
    # A lateral detour through clutter can leave the midpoint drifting
    # sideways even for a mid-height grip. Clear the crown before descending.
    elevated = center[2] >= m.low[2] + .62*height
    if height < .055 or not (m.clutter or (m.adaptive and elevated)):
        return
    tail = rows[-min(len(rows),int(1.2*m.hz)):]
    arm = tail[:,:m.n]
    p,r = m.arm_fk(arm)[:2]
    local = (center-p[-1])@r[-1]
    pinch = p+r@local
    offset = pinch-center
    # Cancel lateral drift as the pad midpoint descends from the crown.
    clearance = m.high[2]-center[2]+.014
    near = np.linalg.norm(offset[:,:2],axis=1)
    weight = _smooth((.08-near)/.055)
    weight *= _smooth(np.arange(len(p))/.28/m.hz)
    dz = np.maximum(0., clearance-offset[:,2])
    goal = pinch.copy()
    goal[:,:2] -= weight[:,None]*offset[:,:2]
    goal[:,2] += weight*dz*_smooth(np.arange(len(p))[::-1]/(.34*m.hz))
    q = m.solve(arm, goal, r, np.broadcast_to(local,p.shape), 15,.08)
    def gaps(seq):
        report = swept_clearance_profile(m.body,seq[::3],sample_stride=1,**m.scene)
        return np.asarray(report.per_tick_min_m)
    before = gaps(tail)
    trial = tail.copy()
    trial[:,:m.n] = q
    after = gaps(trial)
    a,b = m.arm_fk(trial[:,:m.n])[:2]
    miss = np.linalg.norm(a+b@local-goal,axis=1).max()
    safe = (miss < .008 and np.all(after >= np.minimum(-.012,before-.002))
            and abs(np.diff(trial,axis=0)).max() <= .065)
    if m.debug:
        m.debug("descent",bool(safe),"align over grip",dict(ik_mm=float(1000*miss),
                clearance_mm=float(1000*after.min()),steps=float(steps)))
    if safe:
        tail[:] = trial

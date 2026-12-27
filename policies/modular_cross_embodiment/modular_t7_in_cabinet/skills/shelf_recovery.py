"""Re-stage and solve a different grasp from measured cabinet geometry."""

import numpy as np
from dg_primitives import pose7d_to_matrix, swept_clearance_profile, transform_points


def retime(rows, ticks):
    """Preserve intermediate waypoints when compressing a smooth trajectory."""
    if ticks >= len(rows):
        return rows
    u = np.linspace(0, len(rows)-1, ticks)
    i = u.astype(int)
    return rows[i] + (u-i)[:,None]*(rows[np.minimum(i+1,len(rows)-1)]-rows[i])


def grasp_yaw(m, rot):
    extension = rot @ m.basis[2]
    return np.arctan2(extension[...,1], extension[...,0])


def stage_again(m, last, opened, pull, remaining):
    """Release at the current site and follow the exit back to open space."""
    q = last.copy()
    q[m.n:] = opened[m.n:]
    release = retime(m.segment(last,q,m.hz,.28), min(64,remaining//14))
    arm = pull[:,:m.n]
    pos, _, pivots, _ = m.arm_fk(arm)
    lo, hi = m.box
    outside = ((np.maximum(pos[:,0],pivots[:,-1,0]) < lo[0]-.102)
               & (pivots[:,-1,2] < hi[2]-.035))
    end = int(np.argmax(outside)) if outside.any() else len(pull)-1
    start = np.argmin(abs(arm[:end+1]-q[:m.n]).max(1))
    retreat = pull[start:end+1].copy()
    retreat[:,m.n:] = q[m.n:]
    # Join from the actual point on the withdrawal, including partial probes.
    blend = np.linspace(1.,0.,len(retreat))[:,None]
    retreat += blend*(q-retreat[0])
    if not outside.any():
        a = retreat[-1:,:m.n]
        p,r,j,_ = m.arm_fk(a)
        delta = np.zeros_like(p)
        delta[0,0] = min(0.,lo[0]-.11-max(p[0,0],j[0,-1,0]))
        delta[0,2] = min(0.,hi[2]-.048-j[0,-1,2])
        out = m.solve(a,p+delta,r,np.zeros_like(p),22,.06)[0]
        retreat = np.vstack([retreat,m.segment(retreat[-1],np.r_[out,q[m.n:]],m.hz,.25)])
    retreat = retime(retreat,min(129,remaining//7))
    return release, np.vstack([retreat,np.tile(retreat[-1],(6,1))])


def _clearance(m, rows):
    report = swept_clearance_profile(m.body, rows.reshape(-1,len(m.home)),
                                     sample_stride=1, **m.scene)
    return np.asarray(report.per_tick_min_m).reshape(len(rows),-1).min(1)


def clear_turn(m, rows):
    """Pull out horizontally before rotating a hand down over the roof."""
    if m.expired(.4):
        return rows
    lo, hi = m.box
    home = m.home
    p,r = m.arm_fk(home[None,:m.n])[:2]
    if p[0,2] <= hi[2] or p[0,0]+m.hand_reach < lo[0]:
        return rows
    # Check the turn separately so overlap at a later grasp cannot
    # mask a collision as the arm leaves home.
    pos = m.arm_fk(rows[:len(rows)//2,:m.n])[0]
    end = max(24,int(np.argmin(pos[:,0])))
    before = _clearance(m,rows[None,:end:3])[0]
    if before >= -.023:
        return rows
    shift = np.array([[x,y,z] for x in (-.16,-.22,-.28)
                      for y in (0.,-.08,.08) for z in (0.,.05)])
    seed = np.tile(home[:m.n],(len(shift),1))
    arms = m.solve(seed,p+shift,r,np.zeros_like(shift),22,.09)
    via = np.tile(home,(len(arms),1))
    via[:,:m.n] = arms
    trials = np.concatenate([np.linspace(home,via,22,axis=1),
                             np.linspace(via,rows[end],22,axis=1)],axis=1)
    gap = _clearance(m,trials)
    distance = abs(via-home).max(1)+abs(via-rows[end]).max(1)
    rank = np.maximum(.005-gap,0)+.004*distance
    for i in np.argsort(rank)[:4]:
        if m.expired(.2):
            break
        turn = retime(m.blend([home,via[i],rows[end]],m.hz,.38),end+1)
        clearance = _clearance(m,turn[None,::2])[0]
        if clearance > before+.006 and abs(np.diff(turn,axis=0)).max() < .045:
            return np.vstack([turn,rows[end+1:]])
    return rows


def distinct_grasp(m, original, failed, previous, attempt, steps):
    """Re-use local pad shapes, solving the arm and exit against the new scene."""
    p, rot, opened, closed, quality, center = original.grasps
    # Transfer the original contact band through the live object transform.
    old = pose7d_to_matrix(original.target.pose_world)
    now = pose7d_to_matrix(m.target.pose_world)
    anchor = now[:3,3] + now[:3,:3] @ old[:3,:3].T @ (center-old[:3,3])
    anchor = np.clip(anchor,m.low,m.high)
    depth = min(attempt, 2)
    anchor[0] += .003*depth
    anchor[2] = max(m.box[0][2]+.009,anchor[2]-.004*depth)
    local = ((center-p)[:,None]@rot)[:,0]
    yaw = grasp_yaw(m,rot)
    allowed = np.ones(len(p),dtype=bool)
    for prior, index in failed:
        allowed &= np.cos(yaw-prior) < np.cos(.075)
        if index is not None:
            allowed[index] = False
    candidates = np.flatnonzero(allowed)
    if not len(candidates):
        raise ValueError("no distinct opposition angle")
    candidates = candidates[np.argsort(quality[candidates])[:76]]
    home = m.home[:m.n]
    seeds = np.vstack([previous[:m.n],home,m.elbow_seeds(home)])
    ids = np.tile(candidates,len(seeds))
    start = np.repeat(seeds,len(candidates),axis=0)
    q = m.solve(start,anchor,rot[ids],local[ids],26,.094)
    pos,r = m.arm_fk(q)[:2]
    reach = np.linalg.norm(pos+(r@local[ids,:,None])[:,:,0]-anchor,axis=1)
    turn = np.linalg.norm(r-rot[ids],axis=(1,2))
    rank = quality[ids] + 6*reach + .05*turn + .006*abs(q-home).max(1)
    # Screen a broad set before pruning to avoid picking many copies of
    # the same contact on different elbow branches.
    pairs = np.stack([np.column_stack((q,h[ids])) for h in (opened,closed)],1)
    gap = _clearance(m,pairs)
    rank += 5*np.maximum(-.014-gap,0.)
    actual = grasp_yaw(m,r)
    for prior,_ in failed:
        rank[np.cos(actual-prior) > np.cos(.055)] = np.inf
    pick = np.argsort(rank)[:36]
    if not np.isfinite(rank[pick[0]]) or m.expired(.12):
        raise ValueError("alternate reach unavailable")
    q, ids, rank = q[pick],ids[pick],rank[pick]
    pos, r, offset = pos[pick], r[pick], local[ids]
    pinch = pos + (r@offset[:,:,None])[:,:,0]
    spread = opened[ids].copy()
    shut = closed[ids].copy()
    stroke = shut-spread
    spread -= .12*stroke
    shut += (.10+.08*depth)*stroke
    thumb = np.unique(m.paths[m.body.fingertip_links[m.opposing]]).astype(int)
    shut[:,thumb] += .09*stroke[:,thumb]
    spread, shut = [np.clip(h,*m.hl.T) for h in (spread,shut)]
    lo,hi = m.box
    distance = max(.16,m.high[0]-lo[0]+.067)
    dz,lane = m.exit_lane(False)
    dz = max(.025,min(.056,dz,hi[2]-m.high[2]-.014))
    hover = min(.068,max(.034,.72*(m.high[2]-m.low[2])))

    def move(initial, shift):
        goal = pinch + shift
        a = m.solve(initial,goal,r,offset,17,.066)
        xyz, orient = m.arm_fk(a)[:2]
        err = np.linalg.norm(xyz+(orient@offset[:,:,None])[:,:,0]-goal,axis=1)
        return a, err

    up, eu = move(q,[0.,0.,dz])
    mid, em = move(up,[-distance*.5,lane,dz])
    out, eo = move(mid,[-distance,lane,dz])
    high, eh = move(out,[-distance,lane,.13])
    pre, ep = move(q,[0.,0.,hover])
    near, en = move(pre,[-distance*.48,lane,hover])
    stage, es = move(near,[-distance,lane,hover])
    wrist = m.arm_fk(stage)[2][:,-1]
    violation = np.maximum(0.,wrist[:,0]-lo[0]+.04)+np.maximum(0.,wrist[:,2]-hi[2]+.033)
    parts = [np.broadcast_to(m.home,(len(ids),len(m.home)))]
    parts.extend(np.column_stack((a,spread)) for a in (stage,near,pre,q))
    parts.extend(np.column_stack((a,shut)) for a in (q,up,mid,out,high))
    paths = np.stack(parts,axis=1)
    rows = np.linspace(paths[:,:-1],paths[:,1:],5,axis=2)
    gap = _clearance(m,rows)
    jumps = abs(np.diff(paths,axis=1)).max(2)
    rank += (3*eu+em+eo+eh+ep+en+es+2*violation+.008*jumps.sum(1)
             + 6*np.maximum(-.016-gap,0.) + .12*np.maximum(jumps.max(1)-1.3,0.))
    if m.clutter:
        scene = swept_clearance_profile(m.body,rows.reshape(-1,len(m.home)),
            sample_stride=1,obstacle_boxes=m.clutter,table_height_m=m.spec.table_height_m)
        obstacle = np.asarray(scene.per_tick_min_m).reshape(len(ids),-1).min(1)
        rank += 2*np.maximum(-.01-obstacle,0.)
    i = int(rank.argmin())
    if (reach[pick[i]] > .026 or gap[i] < -.033 or jumps[i].max() > 1.65
            or not np.isfinite(rank[i])):
        if m.debug:
            m.debug("alternate",False,"route fit",dict(
                ik_mm=float(1000*reach[pick[i]]),clearance_mm=float(1000*gap[i]),
                steps=float(steps-260-int(1.08*m.hz))))
        return None
    m.adaptive = m.fast = m.low_pad = True
    m.stop_at_waypoints = False
    m.enable_tight()
    m.vel = np.minimum(1.95,m.velocity_limits)
    path = paths[i]
    chunks = m.chunks(path,2)
    chunks = time_retry(m,chunks,steps,attempt)
    margin = steps-sum(map(len,chunks))-int(1.08*m.hz)
    if m.debug:
        m.debug("alternate",True,"fresh IK",dict(
            ik_mm=float(1000*reach[pick[i]]),clearance_mm=float(1000*gap[i]),
            steps=float(margin), yaw=float(actual[pick[i]])))
    return chunks, path[4], path[5], int(ids[i])


def time_retry(m,chunks,steps,attempt):
    # Reserve a continuous hold, then divide available motion between
    # insertion, closure, load transfer and the two exit motions.
    available = steps-int(1.08*m.hz)
    minimum = np.array([94,44,35,97,44])
    if available < minimum.sum():
        minimum = np.array([80,36,28,80,36])
    slack = available-minimum.sum()
    if slack < 0:
        raise ValueError("alternate hold unavailable")
    sizes = np.array(list(map(len,chunks)))
    extra = np.maximum(0,sizes-minimum)
    fraction = min(1.,slack/max(1,extra.sum()))
    limits = minimum+(fraction*extra).astype(int)
    if attempt == 1 and available > 910:
        limits = np.minimum(limits,[222,104,80,194,112])
    chunks = [retime(rows,ticks) for rows,ticks in zip(chunks,limits)]
    return chunks


def pivot_grasp(m, original, failed, nominal, exit_path, attempt, steps):
    """Change yaw about the pad midpoint and reenter through the known exit."""
    n = m.n
    p, r = m.arm_fk(nominal[:,:n])[:2]
    fingers = m.hand(nominal[1:2,n:],r[1:2],False)[0][0,m.pads] + p[1]
    thumb = m.opposing
    dist = np.linalg.norm(fingers-fingers[thumb],axis=1)
    dist[thumb] = np.inf
    center = .5*(fingers[thumb]+fingers[dist.argmin()])
    before = pose7d_to_matrix(original.target.pose_world)
    after = pose7d_to_matrix(m.target.pose_world)
    current = after[:3,3] + after[:3,:3] @ before[:3,:3].T @ (center-before[:3,3])
    bias = current-center
    bias[2] = np.clip(bias[2],-.01,.006)
    # Keep candidate orientations close enough to fit the same corridor.
    angles = np.array([.042,-.042,.09,-.09,.16,-.16,.25,-.25])
    if attempt > 1:
        angles *= 1.7
    bank = np.tile(nominal,(len(angles),1,1))
    stroke = nominal[1,n:]-nominal[0,n:]
    bank[:,0,n:] -= .22*stroke
    bank[:,1:,n:] += (.18+.15*(attempt-1))*stroke
    opposing = np.unique(m.paths[m.body.fingertip_links[thumb]]).astype(int)+n
    bank[:,1:,opposing] += (.08+.05*(attempt-1))*stroke[opposing-n]
    bank = np.clip(bank,*m.limits.T)
    local = np.tile((center-p[1])@r[1],(3,1))
    target = p+(r@local[:,:,None])[:,:,0]+bias
    target[:,0] += .004*attempt
    target[0,0] -= .004
    target[:2,2] -= .003*attempt
    target[-1,2] = p[-1,2]+r[-1,2]@local[-1]+.002
    target = np.tile(target,(len(angles),1,1))
    # The farther approach can be out of reach on a short chain. Include
    # a nearer contact on the same object as a second band.
    target[4:,:,0] -= min(.021,.22*(m.high[0]-m.low[0]))
    c, s = np.cos(angles), np.sin(angles)
    yaw = np.tile(np.eye(3),(len(angles),1,1))
    yaw[:,0,0] = yaw[:,1,1] = c
    yaw[:,1,0], yaw[:,0,1] = s,-s
    desired = yaw[:,None]@r
    arms = bank[:,:,:n].reshape(-1,n)
    local = np.tile(local,(len(angles),1))
    arms = m.solve(arms,target.reshape(-1,3),desired.reshape(-1,3,3),local,22,.09)
    bank[:,:,:n] = arms.reshape(-1,3,n)
    actual, rot = m.arm_fk(arms)[:2]
    error = np.linalg.norm(actual+(rot@local[:,:,None])[:,:,0]-target.reshape(-1,3),axis=1)
    error = error.reshape(-1,3).max(1)
    heading = grasp_yaw(m,rot[1::3])
    sweep = np.linspace(bank[:,:-1],bank[:,1:],9,axis=2)
    gap = _clearance(m,sweep)
    loss = 4*error + 4*np.maximum(0.,-.023-gap) + .11*abs(angles)
    loss[4:] += .048
    for old,_ in failed:
        loss[np.cos(heading-old) > np.cos(.018)] = np.inf
    i = int(loss.argmin())
    if not np.isfinite(loss[i]):
        raise ValueError("no fresh wrist angle")
    if gap[i] < -.033 and not m.expired(.16):
        # A toppled object can shift the wrist into a panel. Keep the
        # desired contact point fixed while pitching away from the panel.
        # Evaluate the corrected approach as well as the pinch itself.
        trial = bank[i].copy()
        hand = m.hand(trial[:,n:],np.broadcast_to(np.eye(3),(3,3,3)),False)[0]
        pivot = local[:3]
        trial[:,:n] = m.project(trial[:,:n],target[i],desired[i],pivot,
                                hand,hand,iterations=16,headroom=.005)
        options = np.linspace(bank[i],trial,7)
        xyz, orient = m.arm_fk(options[:,:,:n].reshape(-1,n))[:2]
        actual = xyz.reshape(-1,3,3) + (orient.reshape(-1,3,3,3)@pivot[:,:,None])[:,:,:,0]
        miss = np.linalg.norm(actual-target[i],axis=2).max(1)
        clearance = _clearance(m,np.linspace(options[:,:-1],options[:,1:],9,axis=2))
        angles = grasp_yaw(m,orient[1::3])
        cost = miss + 4*np.maximum(-.014-clearance,0.)
        for old,_ in failed:
            cost[np.cos(angles-old) > np.cos(.018)] = np.inf
        best = int(cost.argmin())
        bank[i], gap[i], error[i], heading[i] = options[best], clearance[best], miss[best], angles[best]
    opened, grip, up = bank[i]
    pull, lift = [q.copy() for q in exit_path]
    # Reverse the original horizontal withdrawal to reach the vertical
    # descent. Insert with fingers open throughout.
    at = np.argmin(abs(pull[:,:n]-m.home[:n]).max(1))
    entry = pull[:at+1][::-1].copy()
    entry[:,n:] = opened[n:]
    blend = np.linspace(1.,0.,len(entry))[:,None]
    entry += blend*(m.home-entry[0]) + (1.-blend)*(up-entry[-1])*np.r_[np.ones(n),0.*stroke]
    # A low payload can pass under the roof on withdrawal, while an open
    # finger traveling back along that path would strike its leading edge.
    if len(entry) > 8 and not m.expired(.22):
        pos, rot = m.arm_fk(entry[:,:n])[:2]
        points = m.hand(entry[:,n:],rot,False)[0][:,m.pads]+pos[:,None]
        early = points[:int(.9*len(entry))]
        overlaps = ((early[:,:,0] > m.low[0]-.008) & (early[:,:,0] < m.high[0]+.008)
                    & (early[:,:,1] > m.low[1]-.008) & (early[:,:,1] < m.high[1]+.008))
        low = early[:,:,2][overlaps].min(initial=m.high[2]+.015)
        dz = min(.037,m.high[2]+.012-low)
        if dz > .01 and m.high[2]-m.low[2] < .060:
            gain = np.linspace(0.,1.,len(pos))
            goal = pos.copy()
            goal[:,2] += dz*gain*gain*(3.-2.*gain)
            lifted = entry.copy()
            lifted[:,:n] = m.solve(entry[:,:n],goal,rot,np.zeros_like(goal),12,.07)
            if _clearance(m,lifted[None,::3])[0] > -.021:
                entry = lifted
    entry = np.vstack([entry,m.segment(entry[-1],opened,m.hz,.40)])
    close = m.segment(opened,grip,m.hz,.48)
    probe = m.segment(grip,up,m.hz,.44)
    pull[:,:n] += np.linspace(1.,0.,len(pull))[:,None]*(up[:n]-pull[0,:n])
    pull[:,n:] = lift[:,n:] = up[n:]
    chunks = time_retry(m,[entry,close,probe,pull,lift],steps,attempt)
    if m.debug:
        m.debug("alternate",True,"pivot",dict(
            ik_mm=float(error[i]*1000),clearance_mm=float(gap[i]*1000),
            steps=float(steps-sum(map(len,chunks))-m.hz),yaw=float(heading[i])))
    return chunks,opened,grip,None


def exposed_section(target, attempt, pressure):
    """Find the narrowest horizontal span of the exposed hull."""
    from .confined_grasp import geometry
    low, high, points, _ = geometry(target)
    height = high[2]-low[2]
    # A high, narrow feature can be pinched above a broad obstructing base.
    crown = points[points[:,2] >= low[2] + .54*height]
    raised = (height > .050 and len(crown) >= 4 and
              np.ptp(crown[:,:2],axis=0).sum() < .72*(high-low)[:2].sum())
    surface = crown if raised else points
    angles = np.linspace(0.,np.pi,90,endpoint=False)
    axes = np.column_stack([np.cos(angles),np.sin(angles),np.zeros_like(angles)])
    widths = np.ptp(surface @ axes.T,axis=0)
    i = np.argmin(widths)
    direction = axes[i]
    along = np.array([-direction[1],direction[0],0.])
    # Change the transverse contact site on successive attempts, staying
    # near the mass center to limit the torque carried by the pads.
    phase = (attempt-1)%3
    side = 1. if along[0] < 0 else -1.
    length = np.ptp(surface@along)
    local = .5*((surface@along).max()+(surface@along).min())
    span = widths[i]
    if not raised and length > 1.7*span:
        # On a tapered part stay on the side with taller opposing faces.
        peak = (points[points[:,2] > high[2]-.15*height]@along).mean()
        side = np.sign(peak-local)
        local += side*(.05,.26,.15)[phase]*length
    else:
        local += side*(0.,.19,-.16)[phase]*length
    across = .5*((surface@direction).max()+(surface@direction).min())
    center = across*direction+local*along
    center[2] = low[2]+(.73*height if raised else max(.007,.39*height))
    if not raised and height < .05:
        center[2] = min(center[2],.012+low[2]) + (.001,-.003,.002)[phase]
    preload = np.clip(.13*span,.002,.008)
    if pressure > 35.:
        preload *= .5
    # A small pivot often rescues a broad grip without a full replan.
    if not raised and length < 1.7*span:
        return None
    return center,direction,span,preload


def refit_section(m, failed, attempt, steps, pressure):
    """Solve a new pinch and a swept route from the measured staging pose."""
    from .confined_grasp import compliant_route, clear_entry
    section = exposed_section(m.target,attempt,pressure)
    if section is None:
        return None
    center,_,span,_ = section
    # Screen at nominal speed before retiming against the remaining ticks.
    nominal = max(steps,1800)
    path,nout = compliant_route(m,nominal,section,failed)
    chunks = m.chunks(path,nout)
    chunks[0] = clear_entry(m,path,chunks,nominal)
    chunks = time_retry(m,chunks,steps,attempt)
    gap = _clearance(m,chunks[0][None,::4])[0]
    jump = max(abs(np.diff(q[:,:m.n],axis=0)).max() for q in chunks)
    safe = gap > -.032 and jump < .075
    if m.debug:
        m.debug("section",bool(safe),"observed cross section",dict(
            clearance_mm=float(gap*1000),width_mm=float(span*1000),
            z_mm=float(1000*(center[2]-m.low[2])),steps=float(steps-sum(map(len,chunks))-m.hz)))
    if safe:
        m.section_grasp = True
        return chunks,chunks[0][-1],chunks[1][-1],None
    return None


def alternate(m, original, failed, nominal, exit_path, attempt, steps, pressure):
    m.vel = np.minimum(1.75,m.velocity_limits)
    m.adaptive = m.fast = m.low_pad = True
    m.stop_at_waypoints = False
    m.enable_tight()
    # If the object barely moved despite appreciable contact, try to
    # seat the existing grasp first. A free miss needs a different fit.
    prior = pose7d_to_matrix(original.target.pose_world)
    live = pose7d_to_matrix(m.target.pose_world)
    shift = np.linalg.norm(live[:3,3]-prior[:3,3])
    turn = np.linalg.norm(live[:3,:3]-prior[:3,:3])
    seated = attempt == 1 and shift < .008 and turn < .16 and 5. < pressure < 25.
    # Short narrow parts are easily lost after rolling. For a raised
    # grip, try the less disruptive adjustments first.
    shallow = m.high[2] - m.low[2] < .050
    if (shallow or attempt >= 3) and not seated and steps >= 580 and not m.expired(8.):
        try:
            refit = refit_section(m,failed,attempt,steps,pressure)
            if refit is not None:
                return refit
        except ValueError as exc:
            if m.debug:
                m.debug("section",False,str(exc),dict(steps=float(steps)))
    # A large reaction at closure suggests the hand bottomed out. A
    # small yaw pivot will tend to load the same surface again.
    if (attempt >= 2 or pressure > 55.) and not m.expired(1.1):
        try:
            result = distinct_grasp(m,original,failed,nominal[1],attempt,steps)
        except ValueError as exc:
            if m.debug:
                m.debug("alternate",False,str(exc),dict(steps=float(steps)))
            result = None
        if result is not None:
            return result
    result = pivot_grasp(m,original,failed,nominal,exit_path,min(attempt,2),steps)
    chunks, opened, grip, _ = result
    # Check the approach as well as the final pose. In particular the
    # measured object shift can send the forearm into a side panel.
    gap = _clearance(m, chunks[0][None,::4])[0]
    if (attempt > 2 or gap < -.038 or pressure > 55.) and not m.expired(5.):
        from .confined_grasp import compliant_route, clear_entry, seat_pinch, spread_entry
        try:
            m.upright = False
            path, nout = compliant_route(m, steps)
            for refine in (seat_pinch, spread_entry):
                path = refine(m, path, nout, steps)
            fresh = m.chunks(path,nout)
            fresh[0] = clear_entry(m,path,fresh,steps)
            fresh = time_retry(m,fresh,steps,attempt)
            other = _clearance(m, fresh[0][None,::4])[0]
            yaw = grasp_yaw(m,m.arm_fk(fresh[1][-1:,:m.n])[1][0])
            novel = all(np.cos(yaw-old) < np.cos(.04) for old,_ in failed)
            accept = other > gap+.006 or (novel and other > min(gap-.005,-.023))
            if m.debug:
                m.debug("replan",bool(accept),"observed fit",dict(
                    clearance_mm=float(1000*other),old_mm=float(1000*gap),
                    steps=float(steps-sum(map(len,fresh))-m.hz)))
            if accept:
                result = fresh, fresh[0][-1], fresh[1][-1], None
        except ValueError as exc:
            if m.debug:
                m.debug("replan",False,str(exc),dict(clearance_mm=float(gap*1000),steps=float(steps)))
    return result


def clear_base(m, chunks, center, steps):
    """Steer the loaded wrist around the shoulder during a deep retraction."""
    if m.expired(.7):
        return
    pull, lift = chunks[3:]
    path = np.vstack([pull,lift])
    arm = path[:,:m.n]
    p,r,j,_ = m.arm_fk(arm)
    base = j[0,0]
    radial = np.linalg.norm(p[:,:2]-base[:2],axis=1)
    if radial.min() > .148:
        return
    # Pivot about the held object so the fingers do not sweep clutter
    # sideways while the wrist moves away from the first arm joint.
    local = (center-p[0])@r[0]
    anchor = p+r@local
    u = np.clip((p[0,0]-p[:,0])/max(.10,p[0,0]-base[0]-.09),0.,1.)
    gain = u*u*(3.-2.*u)
    rank = np.inf
    best = None
    for side in (.57,-.57,.41,-.41):
        if m.expired(.22):
            break
        c,s = np.cos(side*gain),np.sin(side*gain)
        yaw = np.tile(np.eye(3),(len(path),1,1))
        yaw[:,0,0] = yaw[:,1,1] = c
        yaw[:,1,0],yaw[:,0,1] = s,-s
        goal = anchor + gain[:,None]*[0.,0.,.025]
        q = m.solve(arm,goal,yaw@r,np.broadcast_to(local,p.shape),26,.12)
        pos,rot,piv,_ = m.arm_fk(q)
        miss = np.linalg.norm(pos+rot@local-goal,axis=1).max()
        if miss > .016 or abs(np.diff(q,axis=0)).max() > .054:
            continue
        trial = path.copy()
        trial[:,:m.n] = q
        gap = _clearance(m,trial[None,::4])[0]
        room = np.linalg.norm(pos[:,:2]-base[:2],axis=1).min()
        wrist = np.linalg.norm(piv[:,-1]-base,axis=1).min()
        score = (4*miss + 5*max(0.,-.012-gap) + max(0.,.17-room)
                 + max(0.,.19-wrist) + .01*abs(q-arm).max())
        if room > radial.min()+.025 and gap > -.024 and score < rank:
            rank,best = score,trial
            if m.debug:
                m.debug("base",True,"loaded wrist",dict(ik_mm=float(miss*1000),
                    clearance_mm=float(gap*1000),radius_mm=float(room*1000),
                    steps=float(steps-len(path)-m.hz)))
    if best is not None:
        chunks[3],chunks[4] = best[:len(pull)],best[len(pull):]


def secure_load(m, chunks, opened, grip, drift, steps):
    """Keep a slipping pinch engaged as the shelf unloads."""
    pull, lift = chunks[3:]
    stroke = grip[m.n:]-opened[m.n:]
    # Limit the change by both joint excursion and predicted pad motion.
    q = pull[0,m.n:]
    goal = np.clip(q + np.clip(.075 + 7.5*drift, .13, .27)*stroke, *m.hl.T)
    change = np.clip(goal-q, -.16, .16)
    xyz = m.hand(np.stack([q,q+change]),np.tile(np.eye(3),(2,1,1)),False)[0][:,m.pads]
    distance = np.linalg.norm(xyz[1]-xyz[0],axis=1).max()
    change *= min(1., .009/max(distance,1.e-6))
    rows = np.vstack([pull,lift])
    u = np.minimum(1.,np.arange(len(rows))/(.24*m.hz))
    rows[:,m.n:] = np.clip(rows[:,m.n:]+(u*u*(3.-2.*u))[:,None]*change,*m.hl.T)
    gap = _clearance(m, rows[None,::4])[0]
    if m.debug:
        m.debug("grip",True,"probe slip",dict(slip_mm=float(drift*1000),
            clearance_mm=float(gap*1000),steps=float(steps-len(rows)-m.hz)))
    chunks[3], chunks[4] = rows[:len(pull)],rows[len(pull):]


def support_exit(m, chunks, center, rise, steps):
    """Keep a low, unloaded payload off the shelf during arm retraction."""
    if m.expired(.45) or rise > .029:
        return
    pull, lift = chunks[3:]
    path = np.vstack([pull, lift])
    arm = path[:, :m.n]
    p, r = m.arm_fk(arm)[:2]
    # Track the object origin, which can move down as the palm pitches up.
    offset = (center - p[0]) @ r[0]
    anchor = p + r @ offset
    u = np.clip(np.arange(len(path)) / (.36 * m.hz), 0., 1.)
    room = m.box[1][2] - m.high[2] - rise - .013
    dz = np.clip(anchor[0, 2] + .028 - rise - anchor[:, 2], 0., max(0., min(.044, room)))
    dz *= u*u*(3.-2.*u)
    u = np.linspace(0., 1., len(lift))
    dz[len(pull):] *= 1. - u*u*(3.-2.*u)
    if dz.max() < .003:
        return
    def gaps(rows):
        return np.asarray(swept_clearance_profile(
            m.body,rows[::4],sample_stride=1,**m.scene).per_tick_min_m)
    before = gaps(path)
    for scale in (1., .55, .28):
        if m.expired(.18):
            break
        goal = anchor.copy()
        goal[:, 2] += scale*dz
        trial = path.copy()
        q = m.solve(arm, goal, r, np.broadcast_to(offset, p.shape), 14, .11)
        trial[:, :m.n] = q
        xyz, rot = m.arm_fk(q)[:2]
        miss = np.linalg.norm(xyz + rot @ offset - goal, axis=1).max()
        after = gaps(trial)
        safe = (miss < .005 and np.all(after >= np.minimum(-.011, before-.002))
                and abs(np.diff(q, axis=0)).max() < .07)
        if m.debug:
            m.debug("support_exit", bool(safe), "shelf clearance", dict(
                ik_mm=float(miss*1000), clearance_mm=float(after.min()*1000),
                dz_mm=float(scale*dz.max()*1000), steps=float(steps-len(path)-m.hz)))
        if safe:
            chunks[3], chunks[4] = trial[:len(pull)], trial[len(pull):]
            return


def finish_outside(m, lift, obj, measured, steps, initial_z):
    """Keep the measured payload outside and above its episode lift threshold."""
    if m.expired(.19) or not obj.vertices_local_m:
        return lift
    points = transform_points(obj.vertices_local_m, obj.pose_world)
    p, r = m.arm_fk(measured[None, :m.n])[:2]
    local = (points-p[0]) @ r[0]
    center = (np.asarray(obj.pose_world.xyz_m)-p[0]) @ r[0]
    n = m.n
    front = m.box[0][0]

    def reach(arm):
        pos, rot = m.arm_fk(arm)[:2]
        return pos[:,0]+(rot[:,0]@local.T).max(1)-front

    arm = lift[:, :n]
    overhang = reach(arm[-1:])[0]
    pos, rot = m.arm_fk(arm)[:2]
    anchor = pos+rot@center
    # A retry can start with a toppled object. Account for rotation of
    # the grip and for slip accumulated since the original grasp.
    target_z = max(initial_z + .118, (m.spec.extraction_min_z_m or 0.) + .012)
    shortfall = target_z - anchor[-1, 2]
    if overhang < -.014 and shortfall <= .004:
        return lift
    # A folded arm may have limited backward travel at fixed orientation.
    # Relax orientation about the payload and allow lateral room outside.
    progress = np.linspace(0.,1.,len(lift))
    gain = progress*progress*(3.-2.*progress)
    deficit = np.clip(reach(arm).max()+.031, .022, .115) if overhang >= -.014 else 0.
    raise_by = np.clip(shortfall, 0., .085)
    best = max(0., overhang+.014) + max(0., shortfall)
    result = lift
    pivot = np.broadcast_to(center,pos.shape)
    for weight, side in ((.095,0.),(.035,.065),(.025,-.065)):
        if m.expired(.12):
            break
        goal = anchor + gain[:,None]*[-deficit,side,raise_by]
        trial = lift.copy()
        q = m.solve(arm,goal,rot,pivot,18,weight)
        trial[:, :n] = q
        xyz, orientation = m.arm_fk(q)[:2]
        residual = np.linalg.norm(xyz+orientation@center-goal,axis=1).max()
        gap = _clearance(m, trial[None,::3])[0]
        error = reach(q[-1:])[0]
        low = target_z - (xyz[-1] + orientation[-1]@center)[2]
        cost = max(0., error+.014) + max(0., low)
        ok = (cost < best and error <= max(-.008, overhang) and low <= max(.006, shortfall)
              and gap > -.013 and residual < .025
              and abs(np.diff(q,axis=0)).max() < .055)
        if m.debug:
            m.debug("exit",bool(ok),"payload at hold",dict(
                ik_mm=float(1000*residual),clearance_mm=float(1000*gap),
                overhang_mm=float(1000*error),shortfall_mm=float(1000*low),
                steps=float(steps-len(lift)-m.hz)))
        if ok:
            best,result = cost,trial
            if best < .002:
                break
    return result

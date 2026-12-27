"""Choose an accessible cross-section using the calibrated thumb and finger paths."""
import numpy as np

from .level_pads import UP, level_frames, span_fit, wrist_rise


def stable(diag):
    return (diag["lift"] == 3 and max(diag["desk_n"]) <= 50.
            and diag["early_thumb"] is None and diag["early_fingers"] is None)


def section(points, floor, height, basis, reach):
    # Prefer a supported waist with a short reach from the near surface.
    choices = []
    for fraction in (.38, .51, .64, .77):
        z = floor + fraction * height
        slab = points[np.abs(points[:, 2] - z) <= max(.009, .09 * height)]
        if len(slab) < 16:
            continue
        lo, hi = np.quantile(slab @ basis, [.035, .965], axis=0)
        width, depth = hi - lo
        penalty = (2. * max(width - reach, 0.) + .42 * width + .22 * depth
                   + .23 * abs(fraction - .56) * height + max(.067 - z + floor, 0.))
        choices.append((penalty, z, slab))
    if not choices:
        return floor + .55 * height, points
    _, z, slab = min(choices, key=lambda item: item[0])
    return z, slab


def fit(control, points, hand, normal, p, seeds, pre, cost, info):
    side = np.cross(UP, normal)
    side /= np.linalg.norm(side)
    basis = np.stack((side, np.cross(side, UP)), axis=1)
    paths = control.hand["paths"][False]
    open_gap = paths[0, 1:4].mean(0) - paths[0, 0]
    reach = np.linalg.norm(open_gap[1:]) - .012
    z, slab = section(points, control.floor, control.h, basis, reach)
    width, phase, _, spread, _ = span_fit(paths, slab, side, hand)
    pads = paths[phase]
    gap = pads[1:4].mean(0) - pads[0]
    frames = level_frames(normal, gap)
    if frames is None:
        from .direction import align
        return align(control, p, seeds, pre, cost, info)
    frame = frames[np.arange(len(seeds)) // 2 % 2]
    arc = control.cfg["alignment"].get("arc")
    if arc:
        frame = thumb_up(frame, gap, arc["roll"])
    bias = control.cfg["alignment"]["balance_m"]
    anchor = pads[0] + .5 * gap - .65 * bias * gap / np.linalg.norm(gap)
    lo, hi = np.quantile(slab @ basis, [.035, .965], axis=0)
    mid = (lo + hi) * .5
    depth = {"XHand":.042, "Shadow":.048, "Wuji":.037}[hand]
    mid[1] = min(mid[1] + .009, lo[1] + depth)
    center = basis @ mid + UP * z
    if arc:
        center += basis[:, 1] * arc["feed"]
    goal = center - frame @ anchor
    low = goal[:,2] + (frame[:,2] @ paths[:phase+1].reshape(-1,3).T).min(1)
    lift = np.maximum(control.floor + .011 - low, wrist_rise(control.arm,frame,goal,control.floor))
    if arc:
        # The thumb can bottom out after the nominal contact phase.
        thumb_min = goal[:,2] + (frame[:,2] @ paths[:,0,:].T).min(1)
        lift = np.maximum(lift, control.floor + .014 - thumb_min)
    goal[:,2] += lift
    approach = goal - normal * (.047 + .025 * spread) + UP * .023
    control.slice_fit = dict(width_mm=round(width*1000,2), phase=phase, spread=spread,
                             z_mm=round((z-control.floor)*1000,2), bias_mm=round(650*bias,2))
    if arc:
        control.slice_fit.update(arc)
        if arc["early"]:
            back = {"XHand":.085, "Shadow":.098, "Wuji":.09}[hand]
            approach = goal - back * normal + UP * .051
    return goal, frame, approach, 115. * lift, info


def clearance_edit(diag, hand):
    if not diag:
        return None
    early = any(diag[k] is not None for k in ("early_thumb", "early_fingers"))
    low = diag["desk_n"][1] > 50.
    missed = diag["thumb"] is None and diag["fingers"] is not None
    if not (early or low or missed):
        return None
    angle = {"XHand": 14., "Shadow": 9., "Wuji": 11.}[hand]
    return dict(roll=angle if low or missed else 0., early=early,
                feed={"XHand":.012, "Shadow":.015, "Wuji":.009}[hand] if missed else 0.)


def thumb_up(frames, gap, angle):
    """Roll about the palm normal toward the side raising the thumb."""
    from scipy.spatial.transform import Rotation
    normal = frames[:, :, 0]
    slope = np.cross(normal, frames @ -gap)[:, 2]
    twist = normal * np.sign(slope)[:, None] * np.deg2rad(angle)
    return Rotation.from_rotvec(twist).as_matrix() @ frames

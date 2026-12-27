"""Front entry, opposed-pad closure and lift through a shelf opening."""

from time import monotonic, process_time

import numpy as np
from dg_primitives import (
    batch_grasp_sweep,
    compute_bounds,
    euler_xyz_to_matrix,
    pose7d_to_matrix,
    swept_clearance_profile,
    transform_points,
)

from ._motion import Model, palmar_grasp_basis, skew


def corridor(spec):
    """Return the front, side limits, floor and roof from the public cabinet planes."""
    lo, hi = np.array(spec.extraction_aabb_m)
    boxes = [compute_bounds(f) for f in spec.fixtures]
    center = (lo + hi) / 2
    front = min([lo[0]] + [a[0] for a, b in boxes])
    floor = max([lo[2]] + [b[2] for a, b in boxes if b[2] < center[2]])
    roof = min([a[2] for a, b in boxes if a[2] > center[2]] or [hi[2]])
    left = max([lo[1]] + [b[1] for a, b in boxes if b[1] < center[1]])
    right = min([hi[1]] + [a[1] for a, b in boxes if a[1] > center[1]])
    back = min([hi[0]] + [a[0] for a, b in boxes if a[0] > center[0]])
    return np.array([front, left, floor]), np.array([back, right, roof])


def geometry(target):
    low, high = compute_bounds(target)
    pts = (
        transform_points(target.vertices_local_m, target.pose_world)
        if target.vertices_local_m
        else np.array([low, high])
    )
    angles = np.linspace(-np.pi / 2, np.pi / 2, 181)
    axes = np.column_stack((np.sin(angles), np.cos(angles), np.zeros_like(angles)))
    axis = axes[np.argmin(np.ptp(pts @ axes.T, axis=0))] if len(pts) > 2 else axes[90]
    if abs(axis[0]) > 0.72:
        axis = np.array([-axis[1], axis[0], 0.0]) * np.sign(axis[0])
    along = np.array([axis[1], -axis[0], 0.0])
    return low, high, pts, np.stack([along, axis, [0.0, 0.0, 1.0]])


def cross_section(points, axis, center):
    """Intersect a horizontal contact line with the convex support planes of the observed mesh."""
    around = np.array([axis[1], -axis[0], 0.0])
    t = np.arange(32) * np.pi / 16
    tangent = np.cos(t)[:, None] * around + np.sin(t)[:, None] * [0.0, 0.0, 1.0]
    normals = np.vstack([d * tangent for d in (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)])
    limits = []
    for sign in (-1.0, 1.0):
        slopes = normals + sign * axis
        bound = ((points - center) @ slopes.T).max(0)
        limits.append(
            max(0.0, np.min(bound + 0.0015 * np.linalg.norm(slopes, axis=1)) - 0.0015)
        )
    return (limits[0] + limits[1]), 0.5 * (limits[1] - limits[0]) * axis


def grasp_set(m, target, box, clutter, deep=False, section=None):
    """Jointly fit a palm and two opposed digits, then solve for pre-shape."""
    low, high, pts, B = geometry(target)
    lo, hi = box
    height = high[2] - low[2]
    if m.high_lane and height > 0.12 and not deep:
        B = np.eye(3)
    local = pts @ B.T
    center = 0.5 * (local.min(0) + local.max(0)) @ B
    center[2] = low[2] + max(0.010, min(0.070, 0.44 * height))
    if deep:
        center[0] -= min(0.014, 0.20 * (high[0] - low[0]))
        center[2] += min(0.012, 0.10 * height)
    # INVARIANT: A high contact band leaves a passage over a low obstruction at the front.
    if height > 0.075 and np.ptp(local[:, 1]) > 0.055 and not m.upright:
        center[2] = low[2] + height * 0.62
    if clutter and height > 0.07:
        center[2] = low[2] + (0.46 if height > 0.12 else 0.69) * height
        if deep and m.high_lane and height > 0.12:
            center[2] = low[2] + 0.60 * height
    if m.fast and m.high_lane and height>.12:
        center+=[-0.008,0.005,0.008]
    depth, width, _ = np.ptp(local, axis=0)
    base = [
        (yaw, t, roll)
        for yaw in (0.39, 0.56, 0.71, 0.87, 1.04, 1.19)
        for t in (0, 15, 27, 39, 51)
        for roll in (-125, -108, -94, -80, -66, -52)
    ]
    base.extend(
        [
            (-yaw, t, roll)
            for yaw in (0.45, 0.68, 0.87)
            for t in (14, 31, 47)
            for roll in (55, 78, 99, 120)
        ]
    )
    base.extend([(0.0, t, 0) for t in (0, 22, 40)])
    if m.adaptive or m.flat or m.high_lane or m.low_lane:
        base = [
            (yaw, t, roll)
            for yaw in (
                -0.85,
                -0.6,
                -0.38,
                -0.12,
                0.14,
                0.35,
                0.53,
                0.69,
                0.85,
                1.03,
                1.22,
            )
            for t in (3, 21, 34, 47)
            for roll in (-126, -107, -90, -72, -54, -32, 0, 54, 78, 102)
        ]
    if m.flat:
        center[2] = low[2] + max(0.020, min(0.028, 0.52 * height))
    if m.low_lane:
        center[2] = low[2] + 0.58 * height
        center -= (0.15 if not deep else 0.05) * depth * B[0]
    if m.near_edge:
        center[2] = low[2] + 0.022
        center -= B[0] * depth * (0.35 if not deep else 0.17)
    if m.taper:
        # Fit across the depth at the broader side of a sloping top.
        center[2] = low[2] + min(0.026, 0.67 * height)
        _, shift = cross_section(pts, B[1], center)
        center += 1.35 * shift
    if m.distant_wide:
        center[2] = low[2] + height * 0.48
        center -= B[0] * depth * (0.32 if m.fast else .22)
    if m.distant_wide and m.fast:
        base=[(y,t,r) for y in (-.94,-.62,-.29,.15,.40,.66,.89,1.13) for t in (0,12,25,39,53) for r in (-120,-106,-85,-65,-42,-20,22,48,68,85,106)]
        center[2]=low[2]+0.017

    if m.upright:
        base = [
            (yaw, t, roll)
            for yaw in (-0.84, -0.52, -0.22, 0.06, 0.34, 0.6, 0.84, 1.03)
            for t in ((0, 18, 34) if not deep else (10, 30, 48))
            for roll in (-120, -100, -80, -60, -35, 0, 55, 85, 110)
        ]
    if m.small:
        center[2] = low[2]+(.009 if m.rod else .011)
        center -= B[0]*depth*0.0
        base = [(y,t,r) for y in (-.8,-.56,-.37,-.13,.12,.35,.55,.74,.9,1.07,1.22)
                for t in (4,20,33,46) for r in (-122,-106,-90,-73,-56,-32,0,55,78,100,120)]
    narrow_top = False
    if m.adaptive:
        # Fit the projected mesh near the pinch height, excluding a wide base.
        center = .5 * (low + high)
        center[2] = low[2] + max(.011, .51 * height)
        band = pts[abs(pts[:, 2] - center[2]) < .22 * height]
        crown = pts[pts[:, 2] > low[2] + .54 * height]
        narrow_top = len(crown) and height > .055 and np.ptp(crown[:, 1]) < .59 * width
        if narrow_top:
            center[2] = low[2] + .70 * height
            belt = crown[abs(crown[:, 2]-center[2]) < .085*height]
            band = belt if len(belt) >= 5 else crown
        if len(band):
            center[:2] = .5 * (band.min(0) + band.max(0))[:2]
        if not narrow_top and depth < .55 * width:
            center[2] = low[2] + .55 * height
        elif not narrow_top and width > .075 and height < .065:
            center[0] -= .012
    if section is not None:
        center, direction, span, preload = section
        # Keep the collision model aligned with the same upper section.
        if narrow_top:
            band = crown
    rotations = ("rotations", tuple(base))
    if rotations not in m.shapes:
        m.shapes[rotations] = np.stack([
            palmar_grasp_basis(y, t)
            @ euler_xyz_to_matrix(0.0, 0.0, np.deg2rad(r))
            @ m.basis for y, t, r in base
        ])
    R = m.shapes[rotations].copy()
    k = len(R)
    rows = np.arange(k)[:, None]
    init = R.copy()
    opp = m.opposing
    tips = (R @ m.tips.T)[:, 2]
    tips[:, opp] = np.inf
    fingers = np.argsort(tips, axis=1)
    # Only distinct, non-opposing tips can supply secondary contacts.
    pair = np.column_stack((np.full(k, opp), fingers[:, :-1][:, :2]))
    contacts = pair.shape[1]
    ids = m.pads[pair]
    axis = np.tile(B[1], (k, 1))
    if m.taper or (m.low_lane and deep):
        axis[:] = B[0]
    elif deep and height < 0.060 and depth < 0.85 * width:
        axis[::2] = B[0]
    if m.small:
        use_depth=False
        axis[:]=B[0] if use_depth else B[1]
    w = np.ptp(pts @ axis.T, axis=0)
    if section is not None:
        axis[:] = direction
    elif m.taper:
        span, shift = cross_section(pts, B[0], center)
        if span > 0.014:
            w[:] = span
            center += shift
    elif len(pts) > 2 and (m.flat or clutter or height > 0.075 or m.fragile):
        span, shift = cross_section(pts, B[1], center)
        if 0.2 * width < span < 0.89 * width:
            center += shift
            w[np.abs(axis @ B[1]) > 0.95] = span
    if m.small and section is None:
        _,shift=cross_section(pts,B[1] if use_depth else B[0],center)
        center += (.85 if m.rod else .65)*shift
        span,delta=cross_section(pts,axis[0],center)
        if span>.007:
            w[:]=span
            center += delta
    if section is not None:
        w[:] = span
    elif m.adaptive:
        axis[:] = B[0] if depth < .55 * width else np.array([0., 1., 0.])
        if depth >= .55 * width:
            axis[1::3] = B[1]
            axis[2::3] = np.array([.48, .877268, 0.])
        surface = band if len(band) else pts
        if narrow_top:
            center[:2] = .5 * (surface.max(0) + surface.min(0))[:2]
            axis[::2] = B[0]
        w = np.ptp(surface @ axis.T, axis=0)
        w = np.maximum(.012, w)
    side = np.sign(((R @ m.basis[0]) * axis).sum(1))
    side[side == 0] = 1
    line = (side[:, None] * axis)[:, None, :] * np.array([1, -1, -1])[None, :contacts, None]
    q = np.tile(0.28 * m.flex if not deep else 0.13 * m.flex, (k, 1))
    if m.upright:
        q = np.tile((0.19 if deep else 0.30) * m.flex, (k, 1))
    path = m.paths[m.body.fingertip_links[opp]]
    q[:, path] = 0.48 * m.flex[path]
    if path:
        q[:, path[0]] = 0.83 * m.flex[path[0]]
    q = np.clip(q, *m.hl.T)
    rest = q.copy()
    offsets = np.zeros((3, 3))
    offsets[2, 2] = 0.018
    offsets[1, 2] = -0.001
    offsets[:, 0] = 0.0015
    squeeze = np.clip(0.16 * w, 0.004, 0.011)
    if m.broad and not clutter:
        squeeze = np.minimum(0.008, squeeze)
    if m.upright:
        squeeze = 0.009
    if m.flat or m.high_lane or m.low_lane:
        squeeze = np.clip(0.07 * w, 0.0025, 0.006)
    if m.taper:
        squeeze = np.clip(0.12 * w, 0.004, 0.008)
    if m.fragile:
        squeeze = np.clip(0.20 * w, 0.006, 0.013)
    if m.small:
        squeeze=0.0015
        if m.rod:
            squeeze=-.003
            offsets[:,0]-=.0015
        offsets[2,2]=0.01
        offsets[1,2]=0.
    if m.distant_wide and m.fast:
        squeeze=np.minimum(.009,0.06*w)
    if m.adaptive:
        squeeze = np.clip(.075 * w, .002, .006)
        offsets[2,2] = min(.016, .27 * height)
    if section is not None:
        offsets[:2] = 0.
        squeeze[:] = preload
    offsets = offsets[:contacts]
    closed_goals = center + offsets + line * (w * 0.5 - squeeze)[:, None, None]
    first = m.hand(q, R)[0]
    p = (closed_goals - first[rows, ids]).mean(axis=1)
    extent = (local.max(0) - local.min(0)) * 0.5
    mid = 0.5 * (local.max(0) + local.min(0))
    r = m.r
    # INVARIANT: The full spheres constrain fixtures. Pad centerline samples estimate object contact only.
    proxy = np.where(m.labels < 0, r, np.minimum(r, 0.010))
    for opening in (False, True):
        if opening:
            closed = q.copy()
            rest = closed.copy()
        goals = closed_goals + ((0.033 if m.distant_wide and m.fast else .019 if m.rod else .025 if m.small else .030)*line if opening else 0.)
        for step in range(19 if not opening else 13):
            if m.expired(3.):
                if step == 0:
                    raise ValueError("fit deadline")
                break
            off, J = m.hand(q, R)
            x = off + p[:, None]
            # Form derivatives only at contacts and violated constraints.
            # Most of the public spheres remain clear throughout a fit.
            dim = J.shape[-1] + (0 if opening else 6)

            def point_jac(i, j):
                active = J[i,j]
                if opening:
                    return active
                return np.concatenate((
                    np.broadcast_to(.1*np.eye(3),active.shape[:-1]+(3,)),
                    -skew(off[i,j]), active,
                ), axis=-1)

            weight = np.array([1.0, 1.0, 1.4, 1.0, 1.0, 1.4, 0.43, 0.43, 0.38])
            if m.flat or m.low_lane or m.small:
                weight = np.array([1.2, 1.2, 1.8, 1.2, 1.2, 1.8, 0.21, 0.21, 0.16])
            if m.rod:
                weight=np.array([1.2,1.4,2.6,1.2,1.4,2.6,.28,.31,.17])
            weight = weight[:3 * contacts]
            A = [point_jac(rows, ids).reshape(k, -1, dim) * weight[None, :, None]]
            b = [(goals - x[rows, ids]).reshape(k, -1) * weight]
            if not opening and not m.upright:
                wrist = R @ m.wrist
                jw = np.zeros((k, 3, dim))
                jw[:, :, :3] = 0.1 * np.eye(3)
                jw[:, :, 3:6] = -skew(wrist)
                point = p + wrist
                residual = (
                    np.clip(
                        point, lo + [-2.0, 0.101, 0.091], hi - [0.095, 0.101, 0.102]
                    )
                    - point
                )
                outside = np.maximum(0.0, point[:, 0] - lo[0] + 0.10)
                residual = np.clip(residual, -outside[:, None], outside[:, None])
                A.append(jw * (abs(residual) > 0.00001)[:, :, None])
                b.append(residual)
                if (height < 0.062 or narrow_top) and m.backs.size:
                    backs = m.backs[pair[:, :2]]
                    vec = x[rows, backs] - x[rows, ids[:, :2]]
                    direction = 0.006 * line[:, :2] + np.array([0.0, 0.0, 0.014])
                    A.append(
                        0.7 * (point_jac(rows, backs) - point_jac(rows, ids[:, :2])).reshape(k, -1, dim)
                    )
                    b.append(0.7 * (direction - vec).reshape(k, -1))

            def avoid(delta, penetration, factor):
                i, j = np.nonzero(penetration > 0.)
                if not i.size:
                    return
                v = delta[i, j]
                normal = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True),1.e-6)
                counts = np.bincount(i, minlength=k)
                slot = np.arange(i.size) - np.repeat(np.cumsum(counts)-counts, counts)
                block = np.zeros((k, int(counts.max()), dim))
                rhs = np.zeros(block.shape[:2])
                block[i,slot] = (normal[:,None] @ point_jac(i,j))[:,0]*factor
                rhs[i,slot] = penetration[i,j]*factor
                A.append(block)
                b.append(rhs)

            minimum = lo + [-2.0, 0.016, 0.0073 if m.flat else 0.009]
            maximum = hi - [0.014, 0.016, 0.062 if m.high_lane else 0.032]
            if m.upright:
                minimum = lo + [-2.0, 0.009, 0.0067]
                maximum = hi - [0.008, 0.009, 0.025]
            if narrow_top:
                minimum[2] = lo[2] + .003
                maximum[2] = hi[2] - .045
            elif m.adaptive:
                minimum[2] = lo[2] - .009
                maximum[2] = hi[2] - .025
            elif m.low_pad:
                minimum[2] = lo[2] - (0.008 if m.distant_wide and m.fast else .011)
            dz = np.clip(x, minimum + r[None, :, None], maximum - r[None, :, None]) - x
            avoid(dz, np.linalg.norm(dz, axis=2), 3.0)
            d = x @ B.T - mid
            surface = d - np.clip(d, -extent, extent)
            if narrow_top:
                # A full-height bounding box would block the space on
                # both sides of a neck. Use separate base and neck bounds.
                strip = band @ B.T
                neck = x @ B.T
                upper = neck - np.clip(neck, strip.min(0) - [0.,0.,.012],
                                         strip.max(0) + [0.,0.,.018])
                lower = d - np.clip(d,-extent,extent * [1.,1.,.04])
                surface = np.where((np.linalg.norm(lower,axis=2) <
                                    np.linalg.norm(upper,axis=2))[:,:,None], lower, upper)
            avoid(
                surface @ B,
                proxy
                + ((.001 if m.rod else .004) if opening else -.016)
                - np.linalg.norm(surface, axis=2),
                1.5,
            )
            if clutter:
                closest = np.full(x.shape[:2], np.inf)
                vec = np.zeros_like(x)
                for a, h in clutter:
                    v = x - np.clip(x, a, h)
                    distance = (v * v).sum(2)
                    vec = np.where((distance < closest)[:, :, None], v, vec)
                    closest = np.minimum(closest, distance)
                avoid(vec, r + 0.004 - np.sqrt(closest), 2.0)
            prior = rest - q
            reg = np.full(dim, 0.005)
            if not opening:
                W = init @ R.transpose(0, 2, 1)
                omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
                prior = np.column_stack((np.zeros_like(p), omega, prior))
                reg[:3] = 0.001
                reg[3:6] = 0.034 if m.upright else 0.058
            A = np.concatenate(A, axis=1)
            b = np.column_stack(b)
            At = A.transpose(0, 2, 1)
            H = At @ A + np.diag(reg**2 + 0.008**2)
            rhs = At @ b[:, :, None] + (prior * reg**2)[:, :, None]
            delta = np.linalg.solve(H, rhs)[:, :, 0]
            dq = delta[:, -q.shape[1] :]
            locked = ((q <= m.hl[:, 0] + 1e-5) & (dq < 0)) | (
                (q >= m.hl[:, 1] - 1e-5) & (dq > 0)
            )
            fixed = np.zeros_like(delta)
            fixed[:, -q.shape[1] :] = locked
            delta = np.linalg.solve(H + np.eye(dim) * fixed[:, None, :], rhs)[
                :, :, 0
            ] * (1 - fixed)
            delta *= np.minimum(
                0.8, 0.24 / np.maximum(1e-7, abs(delta).max(axis=1, keepdims=True))
            )
            if not opening:
                p += 0.1 * delta[:, :3]
                K = skew(0.5 * delta[:, 3:6])
                R = np.linalg.solve(np.eye(3) - K, np.eye(3) + K) @ R
                delta = delta[:, 6:]
            q = np.clip(q + delta, *m.hl.T)
        score = np.linalg.norm(b, axis=1) + 0.0015 * np.linalg.norm(q - rest, axis=1)
        if not opening:
            quality = score
    quality += 0.6 * score
    open_xyz, closed_xyz, half_xyz = (
        m.hand(a, R, derivatives=False)[0] for a in (q,closed,.5*(q+closed))
    )
    zmin = np.minimum.reduce([
        (xyz[:,:,2] - r).min(1) for xyz in (open_xyz,closed_xyz,half_xyz)
    ])
    dz = np.maximum(
        0.0,
        lo[2]
        + (-0.012 if m.low_pad else 0.0064 if m.upright else 0.008)
        - zmin
        - p[:, 2],
    )
    p[:, 2] += dz
    quality += dz
    pad_close = (closed_xyz[rows, ids] + p[:, None])[:, :2]
    pad_open = (open_xyz[rows, ids] + p[:, None])[:, :2]
    closure = ((pad_open - pad_close) * line[:, :2]).sum(2)
    quality += 1.3 * np.maximum((.009 if m.rod else .017) - closure, 0.0).sum(1)
    quality += 1.6 * np.maximum(pad_close[:, :, 2] - center[2] - 0.004, 0.0).sum(1)
    if m.adaptive:
        quality += 2.5 * np.linalg.norm(pad_close-closed_goals[:,:2],axis=(1,2))
        if m.narrow_depth:
            # Prefer grasps that can descend with both pads clear of the
            # narrow edges before closing along the short axis.
            opening = ((pad_open-center) * line[:,:2]).sum(2)
            quality += 3.0*np.maximum(w[:,None]*.5+.016-opening,0).sum(1)
            quality += np.maximum(.018-closure,0).sum(1)
    elif m.rod:
        gap=np.maximum(0.,-zmin-p[:,2]+lo[2]-.008)
        quality+=1.2*gap
        quality+=4.*np.linalg.norm(pad_close-closed_goals[:,:2],axis=(1,2))
        quality+=4.*.4*np.linalg.norm(pad_close[:,:,2]-center[2],axis=1)
    elif m.small:
        quality += 3.0*np.linalg.norm(pad_close-closed_goals[:,:2],axis=(1,2))
        quality += 3.0*.4*np.linalg.norm(pad_close[:,:,2]-center[2],axis=1)
    quality += 0.35 * np.linalg.norm(
        (pad_open - pad_close) - closure[:, :, None] * line[:, :2], axis=2
    ).sum(1)
    return p, R, q, closed, quality, center


class Planner(Model):
    def __init__(self, spec, obs, target, cpu_deadline, templates, shapes):
        self.started = process_time()
        self.cpu_deadline = cpu_deadline
        self.wall_deadline = monotonic() + obs.remaining_budget.max_wall_s - 12.
        self.templates = templates
        self.shapes = shapes
        _, _, vertices, axes = geometry(target)
        depth, width, height = np.ptp(vertices @ axes.T, axis=0)
        self.upright = (
            height > 0.075
            and width > 0.075
            and depth < 0.65 * width
            and len(obs.objects) == 1
        )
        super().__init__(spec, obs, include_backs=not self.upright)
        self.narrow_depth = depth < .55 * width and height < .065
        self.spec = spec
        self.adaptive = False
        self.section_grasp = False
        self.debug = None
        self.target = target
        self.low, self.high = compute_bounds(target)
        self.box = corridor(spec)
        self.clutter = [
            compute_bounds(o) for o in obs.objects if o.handle_id != target.handle_id
        ]
        self.scene = dict(fixtures=spec.fixtures, table_height_m=spec.table_height_m)
        # A sweep can move the target or a distractor. Reuse the palm
        # orientation library but invalidate fits tied to the old scene.
        self.scene_key = (vertices.tobytes(), np.asarray(self.clutter).tobytes())
        self.hz = spec.control_hz
        self.high_lane = bool(self.clutter and self.exit_lane(False)[0] > 0.05)
        self.span = not self.clutter and width > 0.55 * np.max(
            np.linalg.norm(self.tips, axis=1)
        )
        self.stop_at_waypoints = self.upright or self.span
        self.low_lane = bool(self.clutter and 0.030 < height < 0.065 and width > 0.070)
        # A tall, wide footprint engages proximal links on the descent.
        # Leave part of the stroke for the force-controlled probe.
        self.early_engagement = bool(
            self.clutter and height > width and min(width, depth) > 0.055
        )
        self.sloped = False
        self.flat = False
        self.keep_open = False
        self.low_target = (
            not self.stop_at_waypoints
            and not self.clutter
            and 0.024 < height < 0.060
            and width > 0.035
        )
        self.compact = depth < width
        self.taper = False
        self.near_edge = False
        if self.low_target and width > 0.060:
            local = vertices @ axes.T
            mid = 0.5 * (local.max(0) + local.min(0))
            mid[2] = self.low[2] + 0.78 * height
            span, shift = cross_section(vertices, axes[1], mid @ axes)
            self.sloped = span < .70*width and self.compact
            self.taper = span < 0.70 * width and self.compact and height > 0.040
            # Restrict forward-biased grasps to objects that need the wrist inside the shelf.
            reach = np.max(np.linalg.norm(self.tips, axis=1))
            self.near_edge = (
                depth > 0.75 * width
                and height < 0.42 * width
                and self.low[0] > self.box[0][0] + reach
            )
            if self.taper or self.near_edge:
                self.keep_open = True
                self.flat = True
                self.low_target = False
        extent = self.high - self.low
        self.fragile = extent[1] < 0.023 and extent[2] > 3.0 * extent[1]
        self.broad = extent[2] > 0.075 and extent[1] > 0.055
        self.sides = [
            f
            for f in spec.fixtures
            if compute_bounds(f)[1][1] <= self.box[0][1] + 0.001
            or compute_bounds(f)[0][1] >= self.box[1][1] - 0.001
        ]
        self.side_buffer = 0.014 if self.clutter else 0.011
        self.margin = 0.0075 if self.fragile or extent[2] < 0.025 else 0.006

        self.distant_wide = self.near_edge
        self.shallow = (
            not self.distant_wide
            and depth < 0.55 * width
            and self.low_target
            and not self.taper
            and self.low[0] > self.box[0][0] + 0.09
            and height < 0.037
        )
        self.low_pad = (
            (height < 0.026 and not self.clutter) or self.near_edge or self.low_lane
        )
        if self.near_edge:
            self.near_edge = self.flat = self.keep_open = False
        self.fast=False
        self.after_sweep=False
        self.rod=bool(not self.clutter and height<.019 and width<.026 and depth>2*width)
        self.small = self.rod or (self.sloped and not self.taper)
        if self.small:
            self.low_pad=True
            self.flat=False
            self.keep_open=False
            self.low_target=False
            self.taper=False
            self.shallow=False
        self.tight = False
        if self.low_pad:
            self.enable_tight()

    def elapsed(self):
        return process_time() - self.started

    def expired(self, reserve=0.):
        return (process_time() >= self.cpu_deadline - reserve - .24
                or monotonic() >= self.wall_deadline - reserve)

    def elbow_seeds(self, arm):
        """Bend the midpoint of the chain down or sideways at fixed wrist position."""
        _, _, pivots, axes = self.arm_fk(arm[None])
        pivots, axes = pivots[0], axes[0]
        length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pivots,axis=0),axis=1))]
        elbow = np.argmin(abs(length - .5*length[-1]))
        bend = np.cross(axes, pivots[elbow]-pivots)
        bend[elbow:] = 0.
        wrist = np.cross(axes,pivots[-1]-pivots)
        jac = np.column_stack((bend,wrist))
        goals = np.array([[0.,0.,-.16],[0.,-.18,-.04],[0.,.18,-.04]])
        rhs = jac @ np.column_stack((goals,np.zeros_like(goals))).T
        dq = np.linalg.solve(jac@jac.T + .003*np.eye(self.n),rhs).T
        return np.clip(arm + np.clip(dq,-1.,1.), *self.limits[:self.n].T)

    def palm_ik(self, p, R, c, local, weight):
        key = (self.home[:self.n].tobytes(), c.tobytes(), R.tobytes(),
               local.tobytes(), weight)
        if key not in self.shapes:
            if not len(p) or self.expired():
                raise ValueError("no time or poses for IK")
            home = self.home[:self.n]
            mid = self.limits[:self.n].mean(1)
            initial = np.repeat([home, mid, .5*(home+mid)], len(p), axis=0)
            idx = np.tile(np.arange(len(p)), 3)
            q = self.solve(initial, c, R[idx], local[idx], 30, weight=weight)
            residual = self.arm_fk(q[:,:self.n])
            err = residual[0] + (residual[1] @ local[idx,:,None])[:,:,0] - c
            if np.linalg.norm(err,axis=1).min() > .006 and not self.expired(3.):
                more = np.repeat(self.elbow_seeds(home),len(p),axis=0)
                extra = self.solve(more,c,R[idx],local[idx],24,weight=weight)
                idx, q = np.tile(idx,2), np.vstack([q,extra])
            self.shapes[key] = idx, q
        idx, q = self.shapes[key]
        return idx.copy(), q.copy()

    def template(self, deep=False):
        # Cache relative palm/hand fits for this observed scene. The same
        # template remains valid when only the arm clearance margin changes.
        key = (self.scene_key, deep, self.adaptive, self.flat, self.fast, self.small, self.taper,
               self.upright, self.low_pad, self.near_edge, self.distant_wide)
        if key not in self.templates:
            if self.expired():
                raise ValueError("planning deadline")
            self.templates[key] = grasp_set(self, self.target, self.box, self.clutter, deep)
        self.grasps = self.templates[key]
        return self.grasps

    def enable_tight(self):
        # Full public spheres are bounding volumes. Keep a separate unmodified
        # sweep for other objects and the table, and bound the proxy overlap.
        self.tight = True
        self.margin = -0.0145
        self.side_buffer = 0.001
        self.panel_limit=-.002
        self.panels = [
            f
            for f in self.spec.fixtures
            if compute_bounds(f)[1][2] > self.box[0][2] + 0.001
        ]

    def screen(self, q):
        records = batch_grasp_sweep(
            self.body,
            q,
            target_pose_world=self.target.pose_world,
            target_extents_m=self.high - self.low,
            **self.scene,
        )
        return np.array(
            [
                min(r["min_table_clearance_m"], r["min_fixture_clearance_m"])
                for r in records
            ]
        )

    def sweep(self, q):
        if self.tight:
            return self.objects_clear(q)
        s = swept_clearance_profile(self.body, q, sample_stride=1, **self.scene)
        if s.min_clearance_m < max(0.0065, self.margin):
            return False
        side_gap = swept_clearance_profile(
            self.body,
            q,
            sample_stride=1,
            fixtures=self.sides,
            table_height_m=self.spec.table_height_m,
        ).min_clearance_m
        if self.sides and side_gap < self.side_buffer:
            return False
        if self.clutter:
            c = swept_clearance_profile(
                self.body,
                q,
                sample_stride=1,
                obstacle_boxes=self.clutter,
                table_height_m=self.spec.table_height_m,
            )
            if c.min_clearance_m < 0.0005:
                return False
        return True

    def chunks(self, path, nout):
        """Partition at rest into ingress, closure, load probe, withdrawal and external lift."""
        touch = len(path) - 4 - nout
        if self.stop_at_waypoints:
            times = (
                [0.0] * (len(path) - 5 - nout)
                + [0.65, 0.84, 0.58]
                + [1.48 / nout] * nout
                + [0.82]
            )
            parts = [
                self.segment(a, b, self.hz, t) for a, b, t in zip(path, path[1:], times)
            ]
            return [
                np.vstack(parts[:touch]),
                parts[touch],
                parts[touch + 1],
                np.vstack(parts[touch + 2 : -1]),
                parts[-1],
            ]
        approach = self.blend(path[: touch + 1], self.hz, .285 if self.fast and self.high_lane else .32 if self.fast else .48)
        close = self.segment(path[touch], path[touch + 1], self.hz, .52 if self.fast and self.high_lane else .55 if self.fast else .88)
        up = self.segment(path[touch + 1], path[touch + 2], self.hz, .41 if self.fast and self.high_lane else .48 if self.fast else .65)
        pull = self.blend(path[touch + 2 : -1], self.hz, (1.05 if self.fast else 1.42) / nout)
        lift = self.segment(path[-2], path[-1], self.hz, .58 if self.fast else .84)
        return [approach, close, up, pull, lift]

    def path_entry_cost(self, arms, hand, contact_points=None):
        """Estimate early target contact on the insertion leg in the horizontal object frame."""
        _, _, pts, B = geometry(self.target)
        if contact_points is not None:
            pts = contact_points
        mid = ((pts @ B.T).min(0) + (pts @ B.T).max(0)) * 0.5
        extent = 0.5 * np.ptp(pts @ B.T, axis=0)
        k = len(hand)
        proxy = np.where(self.labels < 0, self.r, np.minimum(self.r, 0.010))
        local = self.hand(hand, np.broadcast_to(np.eye(3), (k, 3, 3)))[0]
        closest = np.full(k, 1.0)
        for a, b in zip(arms, arms[1:]):
            for q in np.linspace(a, b, 5)[1:]:
                p, R = self.arm_fk(q)[:2]
                points = (local @ R.transpose(0, 2, 1) + p[:, None]) @ B.T - mid
                out = abs(points) - extent
                gap = (
                    np.linalg.norm(np.maximum(0.0, out), axis=2)
                    + np.minimum(0.0, out.max(2))
                    - proxy
                )
                closest = np.minimum(closest, gap.min(1))
        return np.maximum(0.0, 0.003 - closest)

    def entry_clear(self, q):
        """Keep proximal links and pads clear of the target before closure."""
        _,_,pts,basis=geometry(self.target)
        cloud=pts@basis.T
        center=(cloud.max(0)+cloud.min(0))*.5
        extent=np.ptp(cloud,axis=0)*.5
        p,R=self.arm_fk(q[:,:self.n])[:2]
        centers=self.hand(q[:,self.n:],R)[0]+p[:,None]
        delta=np.abs(centers@basis.T-center)-extent
        distance=np.linalg.norm(np.maximum(delta,0.),axis=2)
        radii=np.where(self.labels<0,self.r,np.minimum(.009,self.r))
        return np.all(distance>radii-.001)

    def bend_entry(self, q):
        """Add a smooth local correction for tracking error before the grasp."""
        # Over a blocker the high wrist crosses the lip close to the roof.
        # Keep the original straight approach for low shelf grasps.
        if not self.tight or not self.high_lane or self.after_sweep:
            return q
        def clearance(rows):
            return swept_clearance_profile(
                self.body, rows, sample_stride=1, fixtures=self.panels,
                table_height_m=self.spec.table_height_m,
            )
        initial=clearance(q)
        goal=0.00735
        t=int(initial.worst_tick)
        radius=int(self.hz*0.415)
        if initial.min_clearance_m>=goal or t<=radius or t+radius+2>=len(q):
            return q
        eps=.00008
        offsets=eps*np.eye(len(self.home))[:self.n]
        probe=clearance(q[t]+np.vstack((offsets,-offsets)))
        derivative=np.asarray(probe.per_tick_min_m).reshape(2,-1)
        gradient=(derivative[0]-derivative[1])/(2*eps)
        region=slice(t-radius,t+radius+1)
        delta=gradient*(goal-initial.min_clearance_m)/max(.01,gradient@gradient)
        phase=1.-abs(np.arange(-radius,radius+1))/radius
        bump=phase**3*(10.+phase*(-15.+6.*phase))
        for factor in (1.,.70,.46):
            trial=q.copy()
            trial[region,:self.n]+=factor*bump[:,None]*delta
            if np.any(trial<self.limits[:,0]-1.e-8) or np.any(trial>self.limits[:,1]+1.e-8):
                continue
            if clearance(trial).min_clearance_m>initial.min_clearance_m+.00025 and self.sweep(trial):
                return trial
        return q

    def objects_clear(self, q):
        report = swept_clearance_profile(
            self.body,
            q,
            obstacle_boxes=self.clutter,
            sample_stride=1,
            table_height_m=self.spec.table_height_m,
            fixtures=self.spec.fixtures,
        )
        if report.min_clearance_m < self.margin:
            return False
        if self.tight:
            # No overlap tolerance applies to clutter and the table.
            other = swept_clearance_profile(
                self.body,
                q,
                sample_stride=1,
                obstacle_boxes=self.clutter,
                table_height_m=self.spec.table_height_m,
            )
            if other.min_clearance_m < 0.005:
                return False
            walls = swept_clearance_profile(
                self.body,
                q,
                sample_stride=1,
                fixtures=self.panels,
                table_height_m=self.spec.table_height_m,
            )
            if walls.min_clearance_m < self.panel_limit:
                return False
        return (
            not self.sides
            or swept_clearance_profile(
                self.body,
                q,
                sample_stride=1,
                fixtures=self.sides,
                table_height_m=self.spec.table_height_m,
            ).min_clearance_m
            >= self.side_buffer
        )

    def project(
        self,
        q,
        goal,
        rot,
        local,
        open_points,
        shut_points,
        iterations=13,
        headroom=None,
    ):
        """Reorient around the grasp center to separate arm and hand spheres from the walls."""
        if headroom is None:
            headroom = 0.065 if self.high_lane else 0.033
        # INVARIANT: The arm link's velocity is a sum over its ancestors only.
        groups = {}
        for l, s, r in self.body.link_collision_spheres:
            if l not in self.paths:
                groups.setdefault(l, []).append((*s, r))
        link_groups = []
        ancestors = np.zeros(self.n)
        for edge, i, K, KK in self.arm:
            if i is not None:
                ancestors[i] = 1.0
            if edge.child in groups:
                data = np.array(groups[edge.child])
                link_groups.append(
                    (
                        edge.child,
                        data[:, :3],
                        data[:, 3],
                        np.tile(ancestors, (len(data), 1)),
                    )
                )
        radii = np.concatenate([g[2] for g in link_groups] + [self.r, self.r])
        masks = np.vstack(
            [g[3] for g in link_groups] + [np.ones((2 * len(self.r), self.n))]
        )
        local_hand = np.concatenate([open_points, shut_points], axis=1)
        lo, hi = self.box
        batch = np.arange(len(q))[:, None]
        n = 6
        initial = q.copy()
        for _ in range(iterations):
            if self.expired(.7):
                break
            frames = {}
            p, R, pivots, axes = self.arm_fk(q, frames)
            x = p + (R @ local[:, :, None])[:, :, 0]
            points = [
                pts @ frames[l][1].transpose(0, 2, 1) + frames[l][0][:, None]
                for l, pts, _, _ in link_groups
            ]
            points.append(local_hand @ R.transpose(0, 2, 1) + p[:, None])
            pts = np.concatenate(points, axis=1)
            excess = np.stack(
                (
                    lo[2] + (-0.011 if self.low_pad else 0.008) - pts[:, :, 2],
                    pts[:, :, 2] - hi[2] + headroom,
                    lo[1] + 0.012 - pts[:, :, 1],
                    pts[:, :, 1] - hi[1] + 0.012,
                    pts[:, :, 0] - hi[0] + 0.008,
                ),
                axis=-1,
            )
            normals = np.array(
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                ]
            )
            face = excess.argmax(2)
            inward = normals[face]
            depth = excess.max(2)
            front = pts[:, :, 0] - lo[0] + 0.009
            outside = front < depth
            depth = np.minimum(depth, front) + radii
            inward[outside] = [-1.0, 0.0, 0.0]
            for a, b in self.clutter:
                v = pts - np.clip(pts, a, b)
                dist = np.linalg.norm(v, axis=2)
                err = radii + 0.009 - dist
                use = err > depth
                inward[use] = v[use] / np.maximum(dist[use, None], 1e-6)
                depth = np.maximum(depth, err)
            pick = np.argpartition(-depth, n, axis=1)[:, :n]
            violation = np.maximum(0.0, depth[batch, pick])
            normal = inward[batch, pick] * ((violation > 0)[:, :, None])
            lever = np.cross(
                pts[batch, pick][:, :, None] - pivots[:, None], normal[:, :, None]
            )
            avoid = (lever * axes[:, None]).sum(-1) * masks[pick]
            W = rot @ R.transpose(0, 2, 1)
            omega = 0.5 * (W - W.transpose(0, 2, 1))[:, [2, 0, 1], [1, 2, 0]]
            jt = np.concatenate(
                (
                    np.cross(axes, x[:, None] - pivots),
                    0.055 * axes,
                    2.0 * avoid.transpose(0, 2, 1),
                ),
                axis=2,
            )
            error = np.column_stack((goal - x, 0.055 * omega, 2.0 * violation))
            rhs = (jt @ error[:, :, None])[:, :, 0] + 0.000018 * (initial - q)
            dq = np.linalg.solve(
                jt @ jt.transpose(0, 2, 1) + 0.00015 * np.eye(self.n), rhs[:, :, None]
            )[:, :, 0]
            q = np.clip(
                q + dq / np.maximum(1.0, abs(dq).max(1, keepdims=True) / 0.14),
                *self.limits[: self.n].T,
            )
        return q

    def exit_lane(self, deep):
        """Select a horizontal lane which clears the carried target's observed bounds."""
        lo, hi = self.box
        if not self.clutter:
            return 0.022, 0.0
        rise = 0.022
        for a, b in self.clutter:
            if (
                b[0] < self.low[0]
                and b[1] > self.low[1] - 0.002
                and a[1] < self.high[1] + 0.002
            ):
                rise = max(rise, b[2] - self.low[2] + 0.012)
        if rise <= 0.055:
            return rise, 0.0
        options = []
        for offset in np.arange(-0.120, 0.121, 0.01):
            left, right = self.low[1] + offset, self.high[1] + offset
            if left < lo[1] + 0.024 or right > hi[1] - 0.024:
                continue
            dz = 0.022
            for a, b in self.clutter:
                if a[0] > self.high[0] + 0.005:
                    continue
                if b[1] > left - 0.007 and a[1] < right + 0.007:
                    dz = max(dz, b[2] - self.low[2] + 0.015)
            if dz + self.high[2] + 0.010 < hi[2]:
                options.append(
                    (dz + abs(offset) * (0.45 if deep else 0.85), dz, float(offset))
                )
        if not options:
            return 0.022, 0.0
        _, rise, offset = min(options)
        return rise, offset

    def search(self, steps, deep=False):
        """Screen opposing grasps and inverse kinematics, then sweep full timed paths.

        Three starting arm postures can produce different elbow paths for one palm pose.
        The short sweep only removes impossible paths. Every surviving command is checked
        at control frequency with the original public sphere set.
        """
        lo, hi = self.box
        if self.elapsed() > 2.5:
            return
        p, R, opened, closed, quality, c = self.template(deep)
        home = self.home[: self.n]
        local = ((c - p)[:, None, :] @ R)[:, 0]
        idx, q = self.palm_ik(p, R, c, local, .16)
        actual, ori = self.arm_fk(q)[:2]
        diff = np.linalg.norm(actual - p[idx], axis=1) + 0.13 * np.linalg.norm(
            ori - R[idx], axis=(1, 2)
        )
        if self.debug:
            self.debug("reach", bool(diff.min() < .002), "palm IK",
                       dict(ik_mm=float(diff.min()*1000), steps=float(steps)))
        valid = diff < 0.002
        score = quality[idx] + diff + 0.003 * abs(q - home).max(axis=1)
        idx, q, score = idx[valid], q[valid], score[valid]
        if not len(q):
            return
        gap = (
            self.screen(
                np.vstack([np.column_stack((q, a[idx])) for a in (opened, closed)])
            )
            .reshape(2, -1)
            .min(0)
        )
        # INVARIANT: Redundant arm configurations can put a wrist sphere on opposite sides of a panel.
        if self.clutter:
            cg = swept_clearance_profile(
                self.body,
                np.vstack([np.column_stack((q, a[idx])) for a in (opened, closed)]),
                sample_stride=1,
                obstacle_boxes=self.clutter,
            )
            gap = np.minimum(gap, np.array(cg.per_tick_min_m).reshape(2, -1).min(0))
        bad = np.flatnonzero(gap < (0.010 if self.clutter else 0.007))
        if self.tight:
            bad = np.flatnonzero(gap < -0.012)
        if bad.size and not self.upright:
            chosen = bad[
                np.argsort((score + 0.12 * np.maximum(0.0, -gap))[bad])[
                    : (150 if self.clutter else 105)
                ]
            ]
            indices = idx[chosen]
            ident = np.broadcast_to(np.eye(3), (len(chosen), 3, 3))
            opened_pts = self.hand(opened[indices], ident)[0]
            closed_pts = self.hand(closed[indices], ident)[0]
            trial = self.project(
                q[chosen], c, R[indices], local[indices], opened_pts, closed_pts
            )
            pos, r = self.arm_fk(trial)[:2]
            center_err = np.linalg.norm(
                pos + (r @ local[indices, :, None])[:, :, 0] - c, axis=1
            )
            angle = np.linalg.norm(R[indices] - r, axis=(1, 2))
            new_gap = (
                self.screen(
                    np.vstack(
                        [np.column_stack((trial, a[indices])) for a in (opened, closed)]
                    )
                )
                .reshape(2, -1)
                .min(0)
            )
            use = (new_gap >= 0.0054) & (center_err < 0.004) & (angle < 0.66)
            sel = chosen[use]
            gap[sel] = new_gap[use]
            q[sel] = trial[use]
            score[sel] += center_err[use] + 0.029 * angle[use]
        valid = gap >= (-0.014 if self.tight else 0.0053)
        if self.debug:
            self.debug("grasp", bool(valid.any()), "sphere screen", dict(
                ik_mm=float(diff.min()*1000), clearance_mm=float(gap.max()*1000),
                steps=float(steps)))
        selected = np.argsort(score[valid])[:150]
        idx, q, score = (v[valid][selected] for v in (idx, q, score))
        if not len(q):
            return
        opened, closed, local = (v[idx] for v in (opened, closed, local))
        if self.upright:
            p, R = p[idx], R[idx]
        else:
            p, R = self.arm_fk(q)[:2]
        pull = max(0.125, self.high[0] - lo[0] + 0.055)
        lift = max(0.125, (self.spec.extraction_min_z_m or 0.0) - self.low[2] + 0.03)
        rise, lane = self.exit_lane(deep)
        if self.fast and self.distant_wide:rise=0.022
        if self.stop_at_waypoints:
            rise = 0.023 if self.upright else 0.016
        rise = min(rise, hi[2] - self.high[2] - 0.013)
        lift = max(lift, rise)

        use_phase = self.low_lane or (self.high_lane and deep)
        entering = False

        def move(start, x, z, y=0.0):
            goal = np.broadcast_to(c, (len(q), 3)).copy()
            goal[:, 0] += x
            goal[:, 1] += y
            goal[:, 2] += z
            end = self.solve(start, goal, R, local, 13)
            if self.clutter and z < 0.120:
                end = self.project(
                    end,
                    goal,
                    R,
                    local,
                    pc if use_phase and not entering else po,
                    po if use_phase and entering else pc,
                    iterations=9 if self.high_lane else 7,
                    headroom=(0.021 if deep else 0.028) if self.high_lane else 0.011,
                )
            a, b = self.arm_fk(end)[:2]
            err = np.linalg.norm(a + (b @ local[:, :, None])[:, :, 0] - goal, axis=1)
            err += (0.016 if self.clutter else 0.08) * np.linalg.norm(
                R - b, axis=(1, 2)
            )
            return end, err

        if self.clutter:
            ident = np.broadcast_to(np.eye(3), (len(q), 3, 3))
            po, pc = (self.hand(hand, ident)[0] for hand in (opened, closed))
        up, e1 = move(q, 0.0, rise)
        first = (
            -0.012 if abs(lane) > 0.02 else -pull * (0.58 if self.high_lane else 0.5)
        )
        middle, e2 = move(up, first, rise, lane)
        out, e3 = move(middle, -pull, rise, lane)
        lifted, e4 = move(out, -pull, lift, lane)

        def join(arm, hand):
            return np.column_stack((arm, hand))

        carry = [join(a, closed) for a in (up, middle, out, lifted)]
        clear = self.screen(np.vstack(carry)).reshape(4, -1).min(0)
        err = np.maximum.reduce([e1, e2, e3, e4])
        ok = (clear >= (-0.014 if self.tight else 0.0053)) & (
            err < (0.012 if self.clutter else 0.005)
        )
        if not ok.any():
            return
        touch = join(q, opened)
        grip = join(q, closed)
        h = self.high[2] - self.low[2]
        candidates = []
        at_home, home_rot = self.arm_fk(home[None])[:2]
        retreat = self.solve(
            home[None],
            at_home + [-0.12, 0.09, -0.063],
            home_rot,
            np.zeros_like(at_home),
            20,
        )[0]
        valid = np.flatnonzero(ok)
        bad_grasp = np.zeros(len(q), dtype=bool)
        for j in range(0, len(valid), 20):
            sample = valid[j : j + 20]
            qa = np.linspace(touch[sample], grip[sample], 6, axis=1)
            qb = np.linspace(grip[sample], carry[0][sample], 5, axis=1)
            poses = np.concatenate([qa, qb], axis=1)
            report = swept_clearance_profile(
                self.body,
                poses.reshape(-1, poses.shape[-1]),
                sample_stride=1,
                obstacle_boxes=self.clutter,
                **self.scene,
            )
            bad_grasp[sample] = np.min(
                np.array(report.per_tick_min_m).reshape(len(sample), -1), axis=1
            ) < (-0.014 if self.tight else 0.006)
        ok &= ~bad_grasp
        if not ok.any():
            return
        heights = (
            (rise, max(0.041, rise + 0.010))
            if self.clutter
            else (max(rise, min(0.054, h * 0.65 + 0.011)), rise, 0.009)
        )
        if self.distant_wide and self.fast:heights=(.054,.038,.028,.019)
        if self.high_lane:
            heights = (rise, rise - 0.015, 0.024)
        if self.low_lane:
            heights = (max(0.06, rise), 0.042, 0.03)
        if self.keep_open:
            heights = (0.066, 0.046, 0.028, 0.017)
            if self.taper:
                heights = (0.070, 0.057, 0.043, 0.035)
        if self.stop_at_waypoints:
            heights = (
                (min(0.056, h * 0.6 + 0.018), 0.012)
                if self.upright
                else (min(0.048, h * 0.6 + 0.013), 0.015, 0.004)
            )
        if self.small:
            heights=(min(.072,h+.025),min(.057,h+.014),.036,.025,.014)
        entering = True
        for hover in heights:
            pre, e5 = move(q, 0.0, hover)
            near, e6 = move(pre, first if self.clutter else -pull * 0.46, hover, lane)
            stage, e7 = move(near, -pull, hover, lane)
            # The horizontal segment connects two poses on the same x-directed ray.
            position, rotation, pivots, _ = self.arm_fk(stage)
            outside = (pivots[:, -1, 0] < min(0.44, lo[0] - 0.04)) & (
                pivots[:, -1, 2] < 0.20
            )
            entry = [join(a, opened) for a in (stage, near, pre)]
            risk = (
                self.path_entry_cost([stage, near, pre, q], opened)
                if self.small or self.flat
                or self.keep_open
                or self.fragile
                or self.clutter
                or self.distant_wide
                else np.zeros(len(q))
            )
            mask = (
                ok
                & (outside | (not self.low_pad) | self.small)
                & (e5 < (0.025 if self.clutter else 0.005))
                & (e6 < 0.025)
                & (e7 < 0.035)
            )
            if self.after_sweep:
                mask=ok & (e5<.025)
            for i in np.flatnonzero(mask):
                path = [
                    self.home,
                    entry[0][i],
                    entry[1][i],
                    entry[2][i],
                    touch[i],
                    grip[i],
                    carry[0][i],
                    carry[1][i],
                    carry[2][i],
                    carry[3][i],
                ]
                for omit in (
                    ((), (2, 7), (2, 3, 7))
                    if self.stop_at_waypoints
                    else ((), (2,), (2, 3))
                ):
                    if (
                        self.flat or self.high_lane or self.keep_open or self.low_pad
                    ) and 3 in omit:
                        continue
                    if self.small and risk[i]>(.016 if self.rod else .008):continue
                    if self.distant_wide and risk[i] > (0.009 if self.fast else .007):
                        continue
                    if self.low_lane and (risk[i] > 0.010 or 3 in omit):
                        continue
                    if self.keep_open and risk[i] > (0.017 if self.taper else 0.009):
                        continue
                    if self.after_sweep:
                        if not omit and e6[i]>.025:continue
                        omit=(1,)+omit
                    route = [a for j, a in enumerate(path) if j not in omit]
                    dist = np.max(abs(np.diff(route, axis=0)), axis=1)
                    est = np.sum(dist / 0.895 + 0.20)
                    if est > 10.4:
                        continue
                    cost = (
                        score[i]
                        + err[i]
                        + 0.0015 * est
                        + 0.009 * (hover < 0.02)
                        + (0.007 if self.fragile else 0.004) * len(omit)
                        + 1.8 * risk[i]
                    )
                    if self.stop_at_waypoints:
                        est = np.sum(dist / 0.895 + 0.36)
                        if est > 10.55:
                            continue
                        cost = (
                            score[i]
                            + err[i]
                            + 0.0015 * est
                            + 0.004 * (hover < 0.02)
                            + 0.001 * len(omit)
                        )
                        candidates.append((cost, route, 1 if 7 in omit else 2))
                        if self.upright or 7 not in omit:
                            continue
                    else:
                        candidates.append((cost, route, 2))
                    if self.after_sweep:
                        continue
                    waypoint = np.r_[
                        retreat, opened[i] * 0.6 + 0.4 * self.home[self.n :]
                    ]
                    candidates.append(
                        (
                            cost + (0.002 if self.stop_at_waypoints else 0.004),
                            [self.home, waypoint] + route[1:],
                            1 if 7 in omit else 2,
                        )
                    )
        trials = 0
        shortlist = []
        choices = []
        for cost, path, nout in sorted(candidates, key=lambda x: x[0]):
            if self.elapsed() > 4.2:
                break
            chunks = self.chunks(path, nout)
            if sum(map(len, chunks)) + int((1.0 if self.fast and self.high_lane else 1.08) * self.hz) > steps:
                continue
            trials += 1
            if trials > (128 if self.tight and self.clutter else 260):
                break
            shortlist.append((cost, path, nout, chunks))
            choices.append(shortlist[-1])
            if len(shortlist) == 12 or trials == len(candidates):
                result = self.check_group(shortlist)
                if result:
                    return result
                shortlist.clear()
        if shortlist:
            result = self.check_group(shortlist)
            if result:
                return result
        if self.elapsed() < 4. and not self.after_sweep and not self.stop_at_waypoints and (deep or h >= 0.025):
            return self.transit(choices, steps)

    def transit(self, choices, steps):
        """Move different joints early or late within the same travel time, then sweep again."""
        seen = set()
        tries = 0
        for cost, path, nout, chunks in choices:
            if self.elapsed() > 4.2:
                break
            stage = path[1]
            key = tuple(np.round(stage[: self.n], 1))
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > 42:
                break
            distance = np.max(abs(stage - self.home))
            if distance < 0.78:
                continue
            remaining = steps - int((1.0 if self.fast and self.high_lane else 1.08) * self.hz) - sum(map(len, chunks))
            if remaining < 0:
                continue
            suffix = np.vstack(
                [chunks[0][int(self.hz * (distance / 0.895 + 0.40)) :]] + chunks[1:]
            )
            if not self.objects_clear(suffix[::4]):
                continue
            tries += 1
            if tries > 4:
                break
            # The intersection of two reachable boxes gives the slack at a via point.
            start = self.home[: self.n]
            end = stage[: self.n]
            a = np.arange(1, 129)[:, None]
            frac = 0.46 + 0.20 * (np.mod(0.618033989 * a, 1.0) - 0.5)
            radius = distance + np.minimum(0.45, remaining * 0.84 / self.hz) * np.mod(
                a * 0.754877666, 1.0
            )
            lo = np.maximum(start - frac * radius, end - (1.0 - frac) * radius)
            hi = np.minimum(start + frac * radius, end + (1.0 - frac) * radius)
            mid = start + (end - start) * frac
            sample = np.sin(a * np.arange(1, self.n + 1) * 2.439)
            arm = np.clip(
                mid + sample * (0.5 + 0.45 * np.cos(a * 1.455)) * (hi - lo), lo, hi
            )
            via = self.home + frac * (stage - self.home)
            via[:, : self.n] = np.clip(arm, *self.limits[: self.n].T)
            # A sharp reversal while folding the arm can amplify servo velocity.
            # Shorten long reversals before checking the time and clearance.
            low = np.minimum(start, end)
            high = np.maximum(start, end)
            dist = via[:, : self.n] - np.clip(via[:, : self.n], low, high)
            via[:, : self.n] -= np.where(abs(dist) > 1.15, dist * 0.25, 0.0)
            test = np.concatenate(
                (np.linspace(self.home, via, 10)[1:], np.linspace(via, stage, 11)[1:])
            )
            rep = swept_clearance_profile(
                self.body,
                test.reshape(-1, len(stage)),
                sample_stride=1,
                obstacle_boxes=self.clutter,
                **self.scene,
            )
            gap = np.min(np.array(rep.per_tick_min_m).reshape(-1, len(a)), axis=0)
            eligible = np.flatnonzero(gap >= -0.003)
            order = np.argsort(
                -gap[eligible] + 0.015 * (radius[eligible, 0] - distance)
            )
            for j in eligible[order[:12]]:
                route = [self.home, via[j]] + path[1:]
                pieces = self.chunks(route, nout)
                if sum(map(len, pieces)) + int((1.0 if self.fast and self.high_lane else 1.08) * self.hz) > steps:
                    continue
                if self.objects_clear(np.vstack(pieces)):
                    return route, nout

    def check_group(self, group):
        """Filter cheap sub-samples first. Verify survivors at every tick."""
        active=list(range(len(group)))
        for counts in ((11,2,2,5,2),(36,5,5,18,9)):
            test=np.vstack([part[np.linspace(0,len(part)-1,k,dtype=int)]
                            for j in active for part,k in zip(group[j][3],counts)])
            def check(fixtures,obstacles,limit):
                profile=swept_clearance_profile(self.body,test,sample_stride=1,
                          fixtures=fixtures,obstacle_boxes=obstacles,
                          table_height_m=self.spec.table_height_m)
                return np.min(np.array(profile.per_tick_min_m).reshape(len(active),-1),axis=1)>=limit
            if self.tight:
                good=check(self.panels,self.clutter,self.panel_limit)
                if good.any() and self.clutter:good &= check((),self.clutter,.005)
                if good.any():good &= check(self.spec.fixtures,(),self.margin)
            else:
                good=check(self.spec.fixtures,self.clutter,self.margin)
            if good.any() and self.sides:good &= check(self.sides,(),self.side_buffer)
            active=[j for j,ok in zip(active,good) if ok]
            if not active:return
        for i in active:
            _,path,nout,chunks=group[i]
            if self.after_sweep and not self.entry_clear(chunks[0]):
                continue
            if self.objects_clear(np.vstack(chunks)):
                return path,nout

    def settle(self,path,nout,steps):
        # Maintain light preload as the fingers transition from closing to supporting.
        nominal=np.array(path)
        stroke=nominal[-3-nout]-nominal[-4-nout]
        adjust=0.
        fraction=.285
        reserve=.10
        bias=side=0.
        # A third pad near the floor increases downward preload. Raise the
        # contact band in that case, and leave more stroke for the load probe.
        arm=nominal[-4-nout:-3-nout,:self.n]
        p,R=self.arm_fk(arm)[:2]
        pads=p[0]+self.hand(nominal[-4-nout:-3-nout,self.n:],R)[0][0,self.pads]
        floor=self.box[0][2]
        if self.rod:
            fraction=.21
            reserve=.06

        elif self.high[2]-self.low[2]<.040:
            if np.count_nonzero(pads[:,2]<floor+.025)>=3:
                adjust=0.0048
                bias=-0.004
                side=-0.002
                fraction=0.31
                reserve=0.08
            else:
                adjust=-.0022
                bias=-.004
                fraction=.16
                reserve=.02

        for lift in (.014,.006,0.):
            trial=nominal.copy()
            if adjust:
                arm=trial[-4-nout:-2-nout,:self.n]
                p,R=self.arm_fk(arm)[:2]
                trial[-4-nout:-2-nout,:self.n]=self.solve(arm,p+[bias,side,adjust],R,np.zeros_like(p),10)
            trial[-3-nout]-=fraction*stroke
            trial[-2-nout:]-=reserve*stroke
            if lift:
                arm=trial[-2-nout:-1,:self.n]
                p,R=self.arm_fk(arm)[:2]
                trial[-2-nout:-1,:self.n]=self.solve(arm,p+[0.,0.,lift],R,np.zeros_like(p),10)
            chunks=self.chunks(trial,nout)
            if sum(map(len,chunks))+int(self.hz*1.04)<=steps and self.sweep(np.vstack(chunks)):
                return list(trial)
        raise ValueError("pinch clearance")

    def seat(self, path, nout, steps):
        """Partially close at rest and complete the pinch during a short load probe."""
        original = np.array(path)
        stroke = original[-3 - nout] - original[-4 - nout]
        low = self.high[2] - self.low[2]
        at = original[-4 - nout : -2 - nout, : self.n]
        p, R = self.arm_fk(at)[:2]
        pads = (
            self.hand(original[-4 - nout : -2 - nout, self.n :], R)[0][:, self.pads]
            + p[:, None]
        )
        gap = pads[:, :, 2].min() - self.box[0][2]
        # Evaluate the separation of the opposed pads on the closing axis.
        # Short accessible stroke requires a larger initial fraction.
        opening = pads[0, self.opposing]
        _, _, vertices, frame = geometry(self.target)
        axis = frame[1]
        width = np.ptp(vertices @ axis)
        delta = (pads[0] - opening) @ axis
        reach = np.min(
            np.where(
                np.arange(len(delta)) == self.opposing,
                np.inf,
                abs(delta) + np.maximum(0.0, pads[0, :, 2] - opening[2]),
            )
        )
        generous = reach > width + 0.045
        if self.shallow:
            shift = np.clip(0.016 - gap, -0.014, 0.0)
        elif low < 0.019 and not self.clutter:
            shift = np.clip(0.0108 - gap, -0.006, 0.008)
            # Retain more room for pad deflection when the nominal finger
            # stroke approaches the shelf before contacting a thin part.
            contacts = original[-4 - nout : -2 - nout]
            proxy = swept_clearance_profile(
                self.body, contacts, sample_stride=1, **self.scene
            )
            if proxy.worst_obstacle and proxy.min_clearance_m < -0.0105:
                shift = max(shift, -0.008 - proxy.min_clearance_m)
        else:
            shift = np.clip((0.0165 if generous else 0.0182) - gap, 0.0, 0.014)
        for fraction, dz in ((0.20, 0.019), (0.15, 0.008), (0.12, 0.0)):
            if not generous:
                fraction += 0.15
            if low < 0.019 and not self.clutter:
                fraction = 0.315
            if self.shallow:
                fraction = 0.15
            if self.distant_wide:
                fraction = 0.24
            trial = original.copy()
            if abs(shift) > 0.0001:
                trial[-4 - nout : -2 - nout, : self.n] = self.solve(
                    at, p + [0.0, 0.0, shift], R, np.zeros_like(p), 10
                )
            trial[-3 - nout] -= fraction * stroke
            trial[-2 - nout :] -= (
                0.125
                if low < 0.019 and not self.clutter
                else 0.08
                if generous
                else 0.015
            ) * stroke
            if dz > 0:
                arm = trial[-2 - nout : -1, : self.n]
                cp, cr = self.arm_fk(arm)[:2]
                trial[-2 - nout : -1, : self.n] = self.solve(
                    arm, cp + [0.0, 0.0, dz], cr, np.zeros_like(cp), 13
                )
            chunks = self.chunks(trial, nout)
            if sum(map(len, chunks)) + int(self.hz * 1.04) <= steps and self.sweep(
                np.vstack(chunks)
            ):
                return list(trial)
        return path

    def trim(self, path, nout, steps):
        """Compensate for settling under load while keeping the retraction horizontal."""
        if self.small:return self.settle(path,nout,steps)
        if self.shallow and not self.low_pad:
            self.enable_tight()
            self.low_pad = True
        if self.low_pad:
            return self.seat(path, nout, steps)
        if self.early_engagement:
            trial = np.array(path)
            stroke = trial[-3 - nout] - trial[-4 - nout]
            trial[-3 - nout] -= 0.16 * stroke
            trial[-2 - nout :] -= 0.08 * stroke
            pieces = self.chunks(trial, nout)
            if sum(map(len, pieces)) + int(1.07 * self.hz) <= steps and self.sweep(
                np.vstack(pieces[1:])
            ):
                return list(trial)
        if self.taper:
            # Sloping surfaces direct some closing load down. Finish the pinch
            # while the wrist rises, with a second clearance check after retiming.
            trial = np.array(path)
            stroke = trial[-3 - nout] - trial[-4 - nout]
            trial[-3 - nout] -= 0.25 * stroke
            trial[-2 - nout :] -= 0.12 * stroke
            chunks = self.chunks(trial, nout)
            if sum(map(len, chunks)) + int((1.0 if self.fast and self.high_lane else 1.08) * self.hz) <= steps and self.sweep(
                np.vstack(chunks[1:])
            ):
                return list(trial)
        if self.near_edge and not self.tight:
            # A grip toward the accessible edge allows the opposite end to
            # pivot against the floor. Increase the probe rise before pulling.
            trial = np.array(path)
            carry = trial[-2 - nout : -1, : self.n]
            cp, cr = self.arm_fk(carry)[:2]
            for extra in (0.019, 0.012, 0.006):
                trial[-2 - nout : -1, : self.n] = self.solve(
                    carry.copy(), cp + [0.0, 0.0, extra], cr, np.zeros_like(cp), 14
                )
                pieces = self.chunks(trial, nout)
                if sum(map(len, pieces)) + int((1.0 if self.fast and self.high_lane else 1.08) * self.hz) <= steps and self.sweep(
                    np.vstack(pieces[1:])
                ):
                    return list(trial)
        if self.clutter or self.stop_at_waypoints:
            return path
        d = self.high - self.low
        if self.broad:
            dz = 0.016
        elif self.fragile:
            return path
        elif d[1] > 0.11:
            dz = 0.004
        else:
            return path
        original = np.array(path)
        active = original[-2 - nout : -1, : self.n]
        p, R = self.arm_fk(active)[:2]
        for scale in (1.0, 0.5):
            goal = p.copy()
            goal[1:, 2] += dz * scale
            new = self.solve(active, goal, R, np.zeros_like(p), 10)
            trial = original.copy()
            trial[-2 - nout : -1, : self.n] = new
            trial = np.clip(trial, *self.limits.T)
            chunks = self.chunks(trial, nout)
            if sum(map(len, chunks)) + int(1.075 * self.hz) <= steps and self.sweep(
                np.vstack(chunks[1:])
            ):
                return list(trial)
        return path

    def refine(self, path, nout, steps):
        """Re-fit a low target if the pads skim its top or the open hand clips it."""
        arm = path[-3 - nout][None, : self.n]
        wrist, rotation = self.arm_fk(arm)[:2]
        hand = path[-3 - nout][None, self.n :]
        pads = self.hand(hand, rotation)[0][0, self.pads] + wrist[0]
        depth = self.high[2] - pads[self.opposing, 2]
        arms = [p[None, : self.n] for p in path[1 : -3 - nout]]
        risk = self.path_entry_cost(arms, path[-4 - nout][None, self.n :])[0]
        if depth < 0.002 and self.compact and self.high[2] - self.low[2] < 0.040:
            self.flat = True
        elif risk > 0.010:
            self.keep_open = True
        else:
            return path, nout
        result = self.search(steps)
        if result:
            return result
        return path, nout

    def raise_contact(self, path, nout, steps):
        """Allow for pad deflection when loading a shallow side grasp near the floor."""
        if self.low_pad:
            return path
        if not self.taper and not (self.keep_open and not self.flat):
            return path
        dz = 0.0059 if self.taper else 0.003
        active = np.array(path[-4 - nout : -2 - nout])[:, : self.n]
        p, rot = self.arm_fk(active)[:2]
        for scale in (1.0, 0.75, 0.5):
            new = self.solve(
                active, p + [0.0, 0.0, dz * scale], rot, np.zeros_like(p), 10
            )
            trial = np.array(path)
            trial[-4 - nout : -2 - nout, : self.n] = new
            if self.taper:
                carry = trial[-2 - nout : -1, : self.n]
                cp, cr = self.arm_fk(carry)[:2]
                trial[-2 - nout : -1, : self.n] = self.solve(
                    carry, cp + [0.0, 0.0, 0.010 * scale], cr, np.zeros_like(cp), 10
                )
            chunks = self.chunks(trial, nout)
            if sum(map(len, chunks)) + int(
                1.07 * self.hz
            ) <= steps and self.objects_clear(np.vstack(chunks)):
                return list(trial)
        return path

    def center_exit(self,path,nout,steps):
        """Carry through the center over a low blocker, with the full held hull."""
        lo,hi=self.box
        original=np.array(path)
        touch=len(path)-4-nout
        base=original[touch+1,:self.n]
        p,R=self.arm_fk(base[None])[:2]
        center=.5*(self.low+self.high)
        local=(center-p[0])@R[0]
        hull=(transform_points(self.target.vertices_local_m,self.target.pose_world)-p[0])@R[0]
        close=original[touch+1,self.n:]
        fingers=self.hand(close[None],np.eye(3)[None])[0]
        rise=.023
        for a,b in self.clutter:
            if b[0]<self.low[0] and b[1]>self.low[1]-.018 and a[1]<self.high[1]+.018:
                rise=max(rise,b[2]-self.low[2]+.016)
        pull=self.high[0]-lo[0]+.055
        # Try alternative wrist angles about the same load center.
        for dz,side,frac,room in ((0.,0.,.46,.021),(-.003,0.,.45,.019),(-.004,.006,.48,.016),(.003,.01,.42,.024),(.001,-.01,.36,.025),(-.001,.005,.52,.023)):
            shifts=np.array([[0.,0.,rise+dz],[-pull*frac,side,rise+dz],[-pull,side,rise+dz],[-pull,side,.12]])
            goal=center+shifts
            q=np.tile(base,(4,1))
            target_rotation=np.tile(R,(4,1,1))
            focus=np.tile(local,(4,1))
            for i in range(4):
                q[i]=self.solve(q[max(i-1,0)][None],goal[i:i+1],R,local[None],18)[0]
            hand=np.repeat(fingers,4,axis=0)
            q=self.project(q,goal,target_rotation,focus,hand,hand,iterations=18,headroom=np.array([.011,room,room,.011])[:,None])
            pos,rot=self.arm_fk(q)[:2]
            err=np.linalg.norm(pos+rot@local-goal,axis=1)
            trial=original.copy()
            trial[touch+2:,:self.n]=q
            chunks=self.chunks(trial,nout)
            if err.max()>.010 or sum(map(len,chunks))+int(self.hz)>steps:continue
            if not self.objects_clear(np.vstack(chunks)):continue
            carry=swept_clearance_profile(self.body,np.vstack(chunks[3:]),sample_stride=1,
                obstacle_boxes=self.clutter,carried_hull_local_m=hull,**self.scene)
            if carry.min_clearance_m>=.005:return list(trial),nout
        raise ValueError("central carry")

    def plan(self, steps):
        if self.narrow_depth or (
            self.clutter and not self.after_sweep and (self.high_lane or self.low_lane)
        ):
            return compliant_route(self, steps)
        try:
            return self.route(steps)
        except ValueError:
            if self.fast or not self.high_lane or self.high[2]-self.low[2]<.12:
                raise
        self.enable_tight()
        self.fast=True
        path,nout=self.route(steps)
        return self.center_exit(path,nout,steps)

    def route(self, steps):
        path, nout = self.select(steps)
        if self.taper:
            q=path[-3-nout][None]
            p,r=self.arm_fk(q[:,:self.n])[:2]
            pad=p[0]+self.hand(q[:,self.n:],r)[0][0,self.pads[self.opposing]]
            # A contact on the steep upper shoulder slides off. Refit at
            # the lower, flatter belt with an orthogonal pinch.
            if pad[2] > self.low[2]+.76*(self.high[2]-self.low[2]):
                self.small=self.low_pad=True
                self.flat=self.taper=self.keep_open=self.shallow=False
                self.enable_tight()
                path,nout=self.select(steps)
        if self.after_sweep:
            # Reuse the low disengagement pose. The central lane has changed,
            # so check the full insertion and the payload at the new obstacles.
            path,nout=self.fit_panels(path,nout,steps)
            chunks=self.chunks(path,nout)
            if not self.entry_clear(chunks[0]):
                raise ValueError("early target contact")
            p,R=self.arm_fk(path[-3-nout][None,:self.n])[:2]
            _,_,points,_=geometry(self.target)
            hull=(points-p[0])@R[0]
            carry=swept_clearance_profile(self.body,np.vstack(chunks[3:]),sample_stride=1,obstacle_boxes=self.clutter,carried_hull_local_m=hull,**self.scene)
            if carry.min_clearance_m<.005:
                raise ValueError("payload clearance")
            return path,nout
        # Keep the chosen grasp. Lower the entry pivot before translating in x.
        touch = len(path) - 4 - nout
        opening = path[touch][self.n :]
        i = next(
            (
                k
                for k in range(1, touch)
                if np.max(abs(path[k][self.n :] - opening)) < 1.0e-6
            ),
            None,
        )
        if i is None:
            raise ValueError("missing outside pose")
        arm = path[i][None, : self.n]
        p, r, j, _ = self.arm_fk(arm)
        wrist = j[0, -1]
        if wrist[2] >= 0.200 or wrist[0] >= 0.44:
            for height, offset in (
                (
                    0.184 if wrist[2] > 0.22 and not self.stop_at_waypoints else 0.195,
                    0.0,
                ),
                (0.195, 0.0),
                (0.198, -0.020),
                (0.195, -0.030),
                (0.191, -0.040),
                (0.184, -0.015),
                (0.18, 0.015),
            ):
                dz = min(height - wrist[2], 0.0)
                dx = min(0.432 - wrist[0], offset)
                at = self.solve(arm, p + [dx, 0.0, dz], r, np.zeros_like(p), 16)
                w = self.arm_fk(at)[2][0, -1]
                trial = np.array(path)
                trial[i, : self.n] = at[0]
                if w[2] >= 0.2 or w[0] >= 0.44:
                    continue
                chunks = self.chunks(trial, nout)
                if not self.tight and not self.clutter:
                    self.side_buffer = 0.0055
                if sum(map(len, chunks)) + int(
                    self.hz * 1.02
                ) > steps or not self.objects_clear(np.vstack(chunks)):
                    continue
                path = list(trial)
                break
            else:
                raise ValueError("outside approach")
        # Explore the redundant arm posture with the same wrist and palm.
        # Accept a low elbow only if both transit and the remaining budget permit.
        # A tapered top needs the original approach direction to avoid lateral load.
        if not self.clutter and not self.taper:
            alternative = self.lower_elbow(path[i][: self.n])
            if alternative is not None:
                trial = np.array(path)
                trial[i, : self.n] = alternative
                chunks = self.chunks(trial, nout)
                if sum(map(len, chunks)) + int(self.hz * 1.09) <= steps and self.sweep(
                    np.vstack(chunks)
                ):
                    path = list(trial)
        return self.fit_panels(path,nout,steps)

    def fit_panels(self,path,nout,steps):
        """Project tight paths away from upper panels. Only floor gap can be negative."""
        if not self.tight:
            return path,nout
        # For shallow, angled pinches reserve extra tracking space. The
        # long lever from the elbow amplifies small angular tracking errors.
        if self.small or self.distant_wide:
            margins=(0.00645,.00555,.005)
        elif self.high_lane and self.fast and not self.after_sweep:
            margins=(0.00585,.005)
        else:
            margins=(.005,)
        for margin in margins:
            try:
                return self.panel_path(path,nout,steps,margin)
            except ValueError:
                continue
        raise ValueError("tracking clearance")

    def panel_path(self,path,nout,steps,margin):
        self.panel_limit=margin
        self.side_buffer=margin
        trial=np.array(path)
        touch=len(path)-4-nout
        origin=trial[:,:self.n].copy()
        index=np.arange(len(path))
        index[touch+1:]-=1
        # The grasp approach and closure share one stationary arm configuration.
        count=index[-1]+1
        free=np.r_[np.arange(touch+1),np.arange(touch+2,len(path))]
        weight=np.eye(count)[index]
        weight[:,0]=0.
        arm=origin[free]
        centers,rotation=self.arm_fk(arm)[:2]
        center=.5*(self.low+self.high)
        center[2]+=0.0
        if self.distant_wide:center[0]-=.2*(self.high[0]-self.low[0])
        local=(center-centers[touch])@rotation[touch]
        points=centers+rotation@local
        # Bias a shallow pinch down if the constrained wrist must rotate at contact.
        clearance=swept_clearance_profile(self.body,trial[touch:touch+2],fixtures=self.panels,sample_stride=1,table_height_m=self.spec.table_height_m)
        adjust=self.low_pad and not self.small and not self.distant_wide and clearance.min_clearance_m<.005
        if adjust:points[touch,2]-=.00085
        # Filter a small set of samples per pass, then check the entire motion.
        for step in range(9):
            if self.expired(2.):
                break
            pieces=self.chunks(trial,nout)
            if sum(map(len,pieces))+int(self.hz*1.0)>steps:break
            whole=np.vstack(pieces)
            test=whole[::4]
            report=swept_clearance_profile(self.body,test,sample_stride=1,fixtures=self.panels,table_height_m=self.spec.table_height_m)
            if report.min_clearance_m>=margin+.0001 and self.objects_clear(whole):
                return list(trial),nout
            gaps=np.asarray(report.per_tick_min_m)
            picks=np.flatnonzero(gaps<margin+.0015)
            if not len(picks):break
            selected=picks[np.linspace(0,len(picks)-1,min(len(picks),36)).astype(int)]
            k=len(selected)
            sample=test[selected]
            # Find the arc coordinates of samples on the joint-space polyline.
            seg=trial[1:]-trial[:-1]
            offset=sample[:,None]-trial[None,:-1]
            fraction=np.clip((offset*seg).sum(2)/np.maximum((seg*seg).sum(1),1e-10),0.,1.)
            nearest=np.argmin(np.linalg.norm(offset-fraction[:,:,None]*seg,axis=2),axis=1)
            t=fraction[np.arange(k),nearest,None]
            blend=(1.-t)*weight[nearest]+t*weight[nearest+1]
            eps=.00015
            pert=eps*np.eye(len(self.home))[:self.n]
            qs=sample[:,None]+np.vstack([pert,-pert])
            res=swept_clearance_profile(self.body,qs.reshape(-1,len(self.home)),sample_stride=1,fixtures=self.panels,table_height_m=self.spec.table_height_m)
            g=np.array(res.per_tick_min_m).reshape(k,2,self.n)
            gradient=(g[:,0]-g[:,1])/(2*eps)
            A=(blend[:,:,None]*gradient[:,None]).reshape(k,-1)
            b=margin+.00085-gaps[selected]
            A=A*2.;b=b*2.
            # Anchor the pinch point while allowing a little wrist rotation.
            p,r,j,axes=self.arm_fk(arm)
            x=p+r@local
            omega=r@rotation.transpose(0,2,1)
            inv=.5*(omega-omega.transpose(0,2,1))[:,[1,2,0],[2,0,1]]
            for i in range(1,count):
                part=slice(i*self.n,(i+1)*self.n)
                J=np.cross(axes[i],x[i]-j[i]).T
                s=10. if i==touch else 1.4 if i>touch else .30
                K=np.vstack([s*J,0.12*axes[i].T,.012*np.eye(self.n)])
                err=np.r_[s*(points[i]-x[i]),0.12*inv[i],.012*(origin[free[i]]-arm[i])]
                block=np.zeros((len(err),count*self.n))
                block[:,part]=K
                A=np.vstack((A,block))
                b=np.r_[b,err]
            delta=np.linalg.solve(A.T@A+.000045*np.eye(count*self.n),A.T@b).reshape(count,self.n)
            arm=np.clip(arm+delta/max(1.,abs(delta).max()/.08),*self.limits[:self.n].T)
            trial[:,:self.n]=arm[index]
        raise ValueError("panel clearance")

    def select(self, steps):
        tall_lane=self.high_lane and self.high[2]-self.low[2]>.12
        for deep in ((False,) if tall_lane and not self.fast else (False, True)):
            result = self.search(steps, deep)
            if result:
                path, nout = result
                if self.low_target:
                    path, nout = self.refine(path, nout, steps)
                path = self.trim(path, nout, steps)
                return self.raise_contact(path, nout, steps), nout
        if self.distant_wide and not self.fast:
            self.fast=True
            for deep in (False,True):
                result=self.search(steps,deep)
                if result:
                    path,nout=result
                    return self.trim(path,nout,steps),nout
        if self.stop_at_waypoints:
            self.stop_at_waypoints = self.upright = False
            result = self.search(steps)
            if result:
                return result
        if not self.tight and not tall_lane:
            self.enable_tight()
            result = self.search(steps)
            if result:
                return result
        raise ValueError("no clear extraction path")


def movable_blocker(m, obs):
    """Find an explicitly movable obstruction and a bounded lateral parking space."""
    lo, hi = m.box
    fixed = (
        set(m.spec.target_handles)
        | set(m.spec.forbidden_handles)
        | set(m.spec.protected_handles)
    )
    palm = m.labels < 0
    lateral = m.local[palm] @ m.basis[1]
    half = np.max(abs(lateral)+m.r[palm], initial=.025)
    reach = half + .04
    best = None
    for o in obs.objects:
        if o.handle_id in fixed or o.role != "distractor" or o.pose_world is None:
            continue
        a, b = compute_bounds(o)
        if a[0] >= m.high[0] + .015 or b[0] <= lo[0]:
            continue
        if a[1] > m.high[1] + reach or b[1] < m.low[1] - reach:
            continue
        # Keep a clear swept box including a buffer for a small rotation.
        for sign in (-1.0, 1.0):
            gap = hi[1] - b[1] if sign > 0 else a[1] - lo[1]
            room = gap - 0.018
            needed = m.high[1] + reach - a[1] if sign > 0 else b[1] - m.low[1] + reach
            # Never park an off-axis object in the middle of the exit.
            side = .5*(a[1]+b[1]-m.low[1]-m.high[1])
            if sign*side < -.012:
                continue
            for obj in obs.objects:
                if obj.handle_id == o.handle_id:
                    continue
                bottom, top = compute_bounds(obj)
                safe = .011 if obj.handle_id in fixed else .009
                if bottom[0] > b[0] + safe or top[0] < a[0] - safe:
                    continue
                distance = bottom[1] - b[1] if sign > 0 else a[1] - top[1]
                if distance >= 0:
                    if obj.handle_id in fixed:
                        # Leave tipping room for slender upright obstacles.
                        if b[2]-a[2] > 1.4*(b[1]-a[1]):
                            safe = max(safe, b[2] - a[2] + 0.015)
                    room = min(room, distance - safe)
                elif (bottom[1] + top[1] - a[1] - b[1]) * sign > 0:
                    room = 0.0
            shift = min(max(.05, needed), room, .070)
            if shift < .05:
                continue
            cost = max(0.0, needed - shift) + 0.25 * shift - 0.30 * (b[2] - a[2])
            if best is None or cost < best[0]:
                best = (cost, o, sign, shift)
    return best


def clear_lane(m, obs, block):
    """Approach a movable block along x, then sweep across y with the outer pad."""
    _, obj, sign, travel = block
    a, b = compute_bounds(obj)
    lo, hi = m.box
    scene = [compute_bounds(o) for o in obs.objects if o.handle_id != obj.handle_id]
    immutable = (
        set(m.spec.forbidden_handles)
        | set(m.spec.protected_handles)
        | set(m.spec.target_handles)
    )
    fixed = [
        compute_bounds(o)
        for o in obs.objects
        if o.handle_id in immutable or o.role != "distractor"
    ]
    # Generate open and slightly flexed poses in the URDF-derived canonical frame.
    base = [
        (yaw, tilt, roll, curl)
        for yaw in (-0.5, -0.25, 0.0, 0.25, 0.5)
        for tilt in (10, 24, 36, 48)
        for roll in (-100, -72, -40, 0, 45, 75, 100)
        for curl in (0.13, 0.32)
    ]
    R = np.stack(
        [
            palmar_grasp_basis(y, t)
            @ euler_xyz_to_matrix(0.0, 0.0, np.deg2rad(r))
            @ m.basis
            for y, t, r, curl in base
        ]
    )
    hand = np.stack([np.clip(curl * m.flex, *m.hl.T) for _, _, _, curl in base])
    strikes = m.paths[m.body.fingertip_links[m.opposing]]
    hand[:, strikes] = 0.5 * m.flex[strikes]
    points = m.hand(hand, R)[0]
    pads = points[:, m.pads]
    # A leading corner keeps the rest of the hand on the near side.
    ranking = pads @ np.array([1.0, 0.68 * sign, -0.48])
    idx = np.argmax(ranking, axis=1)
    lead = pads[np.arange(len(idx)), idx]
    floor_limit = lo[2] - .007 - np.min(points[:, :, 2] - m.r, axis=1)
    center = 0.5 * (a + b)
    contact = np.tile(center, (len(hand), 1))
    contact[:, 0] = a[0] + 0.42 * (b[0] - a[0])
    contact[:, 1] = (a[1] if sign > 0 else b[1]) - sign * 0.018
    contact[:, 2] = np.maximum(
        lo[2] + np.clip(0.42 * (b[2] - lo[2]), .008, .041), floor_limit + lead[:, 2]
    )
    palm = contact - lead
    local = (lead[:, None] @ R)[:, 0]
    home = m.home[: m.n]
    ids = np.tile(np.arange(len(hand)), 2)
    seed = np.repeat([home, 0.5 * (home + m.limits[: m.n].mean(1))], len(hand), axis=0)
    q = m.solve(seed, contact[ids], R[ids], local[ids], 30)
    p, rot = m.arm_fk(q)[:2]
    err = np.linalg.norm(p - palm[ids], axis=1) + 0.1 * np.linalg.norm(
        rot - R[ids], axis=(1, 2)
    )
    good = (err < 0.003) & (contact[ids, 2] < b[2] + .003)
    q = q[good]
    ids = ids[good]
    if not len(ids):
        return

    def translate(start, xyz):
        dst = contact[ids] + xyz
        arm = m.solve(start, dst, R[ids], local[ids], 17)
        p, rot = m.arm_fk(arm)[:2]
        e = np.linalg.norm(p + (rot @ local[ids, :, None])[:, :, 0] - dst, axis=1)
        return arm, e

    dx = max(0.145, center[0] - lo[0] + 0.12)
    stage, e = translate(q, [-dx, 0.0, 0.0])
    end, l = translate(q, [0.0, sign * (travel + 0.012), 0.0])
    wrist = m.arm_fk(stage)[2][:, -1]
    valid = (
        (e < 0.004) & (l < 0.004) & (wrist[:, 0] < lo[0] - 0.04) & (wrist[:, 2] < 0.198)
    )
    endpts = np.stack(
        [np.column_stack((arm, hand[ids])) for arm in (stage, q, end)], axis=1
    )
    rep = swept_clearance_profile(
        m.body,
        endpts.reshape(-1, len(m.home)),
        sample_stride=1,
        obstacle_boxes=fixed,
        **m.scene,
    )
    minimum = np.array(rep.per_tick_min_m).reshape(-1, 3).min(1)
    valid &= minimum >= -.009
    order = np.flatnonzero(valid)
    if not len(order):
        return
    q0 = np.broadcast_to(m.home, endpts[:, 0].shape)
    dist = np.max(abs(endpts[:, 0] - q0), axis=1) + np.max(
        abs(endpts[:, 1] - endpts[:, 0]), axis=1
    )
    costs = (
        dist + 0.6 * np.max(abs(endpts[:, 2] - endpts[:, 1]), axis=1) - 2.0 * minimum
    )
    p0, r0 = m.arm_fk(home[None])[:2]
    # Back out before lowering the wrist across the roof's leading lip.
    retreat = np.clip(p0[0,0] + m.hand_reach - lo[0], 0., .21)
    outside = m.solve(home[None],p0-[retreat,0.,0.],r0,np.zeros_like(p0))[0]
    for j in order[np.argsort(costs[order])[:48]]:
        if m.elapsed() > 2.:
            break
        st, at, finish = endpts[j]
        via = np.r_[outside, .6*m.home[m.n:] + .4*st[m.n:]]
        approach = m.blend([m.home, via, st, at], m.hz, 0.45)
        # Half a second at 120 Hz, easing briefly at either end.
        u = np.arange(1,61) / 60.
        phase = (u - np.sin(2*np.pi*u)/(2*np.pi))
        push = at + phase[:,None]*(finish-at)
        if len(approach) + len(push) > obs.remaining_budget.max_steps - 650:
            continue
        command = np.vstack([approach, push])
        guard = swept_clearance_profile(
            m.body, command[::6], sample_stride=1, obstacle_boxes=fixed, **m.scene
        )
        if guard.min_clearance_m < -.009:
            continue
        guard = swept_clearance_profile(
            m.body, command, sample_stride=1, obstacle_boxes=fixed, **m.scene
        )
        if guard.min_clearance_m < -.009:
            continue
        other = swept_clearance_profile(
            m.body, command, sample_stride=1, obstacle_boxes=scene,
            table_height_m=m.spec.table_height_m
        )
        if other.min_clearance_m < 0.002:
            continue
        first = swept_clearance_profile(
            m.body,
            approach,
            sample_stride=1,
            obstacle_boxes=[(a, b)],
            table_height_m=m.spec.table_height_m,
        )
        if first.min_clearance_m < -0.002:
            continue
        # Disengage along a short diagonal before reusing this wrist posture.
        goal=contact[ids[j]]+[-0.034,sign*(travel+0.012)*0.07,0.0]
        retreat=m.solve(finish[None,:m.n],goal[None],R[ids[j]][None],local[ids[j]][None],13)[0]
        release=m.segment(finish,np.r_[retreat,at[m.n:]],m.hz,.32)
        free=swept_clearance_profile(m.body,release,sample_stride=1,obstacle_boxes=scene,**m.scene)
        if free.min_clearance_m < -.006:continue
        if len(command) + len(release) > obs.remaining_budget.max_steps - 690:
            continue
        return approach, push, release


def compliant_route(m, steps, section=None, failed=()):
    """Fit an alternate mesh pinch when a rigid, fully clear route is unavailable.

    Rotate about the intended pinch to let the elbow and wrist clear the lip.
    Score signed clearance along the entire route, including the turn from home.
    """
    m.adaptive = m.fast = m.low_pad = True
    m.stop_at_waypoints = m.upright = False
    m.enable_tight()
    m.vel = np.minimum(1.65, m.velocity_limits)
    if section is None:
        m.template()
    else:
        m.grasps = grasp_set(m, m.target, m.box, m.clutter, section=section)
    p, R, opened, shut, quality, c = m.grasps
    local = ((c - p)[:, None] @ R)[:, 0]
    ids, q = m.palm_ik(p, R, c, local, .085)

    def error(q, goal, rotation, offset):
        pos, rot = m.arm_fk(q)[:2]
        dx = pos + (rot @ offset[:, :, None])[:, :, 0] - goal
        return np.linalg.norm(dx, axis=1), np.linalg.norm(rot-rotation, axis=(1,2))

    def clearance(rows):
        samples = rows.reshape(-1, rows.shape[-1])
        gaps = []
        for i in range(0,len(samples),512):
            if m.expired():
                raise ValueError("clearance deadline")
            report = swept_clearance_profile(
                m.body,samples[i:i+512],sample_stride=1,
                obstacle_boxes=m.clutter, **m.scene)
            gaps.extend(report.per_tick_min_m)
        return np.array(gaps).reshape(len(rows), -1).min(1)

    def grasp_gap(q, ids):
        return clearance(np.stack([np.column_stack((q, a[ids])) for a in (opened, shut)], 1))

    dx, turn = error(q, c, R[ids], local[ids])
    gap = grasp_gap(q, ids)
    rank = quality[ids] + 3*dx + .04*turn + 1.4*np.maximum(-.008-gap,0)
    pick = np.argsort(rank)[:185]
    q, ids = q[pick], ids[pick]
    ident = np.broadcast_to(np.eye(3), (len(ids),3,3))
    po, pc = [m.hand(a[ids], ident)[0] for a in (opened, shut)]
    alt = m.project(q, c, R[ids], local[ids], po, pc, iterations=19, headroom=.018)
    q = np.vstack([q,alt])
    ids = np.tile(ids,2)
    dx, turn = error(q, c, R[ids], local[ids])
    gap = grasp_gap(q, ids)
    rank = quality[ids] + 5*dx + .040*turn + 3*np.maximum(-.009-gap,0)
    if section is not None:
        # Evaluate actual opposing pads in the reachable arm pose. Penalize
        # contacts which begin inside the rim or close from the same side.
        _, axis, span, preload = section
        pos, rot = m.arm_fk(q)[:2]
        pads = [m.hand(a[ids],rot,False)[0][:,m.pads]+pos[:,None]-c
                for a in (opened,shut)]
        side = np.sign(pads[0][:,m.opposing]@axis)
        signs = np.full(pads[0].shape[:2],-1.)*side[:,None]
        signs[:,m.opposing] = side
        opening = (pads[0]@axis)*signs
        goal = signs[:,:,None]*axis*(.5*span-preload)
        fit = np.linalg.norm(pads[1]-goal,axis=2)
        fit += np.maximum(.5*span+.012-opening,0.)
        rank += 2.*fit[:,m.opposing]
        fit[:,m.opposing] = np.inf
        rank += 2.*fit.min(1)
        extension = rot @ m.basis[2]
        yaw = np.arctan2(extension[:,1],extension[:,0])
        for old,_ in failed:
            rank += np.maximum(np.cos(yaw-old)-.94,0.)
    vertices = geometry(m.target)[2]
    height = m.high[2] - m.low[2]
    crown = vertices[vertices[:,2] > m.low[2] + .6*height]
    neck = (height > .055 and len(crown) and
            np.ptp(crown[:,1]) < .6*(m.high[1]-m.low[1]))
    if neck:
        # A few mm of error left by wrist projection can put both
        # opposing pads on the same side of a thin handle.
        pos, rot = m.arm_fk(q)[:2]
        pads = m.hand(shut[ids],rot,False)[0][:,m.pads] + pos[:,None]
        radial = pads - c
        thumb = radial[:,m.opposing]
        opposed = np.linalg.norm(radial + thumb[:,None],axis=2)
        opposed[:,m.opposing] = np.inf
        rank += dx + 1.2*opposed.min(1) + abs(thumb[:,2])
        rank += 7*np.maximum(-.015 - gap,0.)
    pick = np.argsort(rank)[:110]
    q, ids, rank, dx = q[pick], ids[pick], rank[pick], dx[pick]
    opened, shut, local = opened[ids], shut[ids], local[ids]
    pos, rot = m.arm_fk(q)[:2]
    origin = pos + (rot @ local[:,:,None])[:,:,0]
    lo, hi = m.box
    pull = max(.14, m.high[0]-lo[0]+.047)
    rise, lane = m.exit_lane(False)
    rise = max(.028, min(rise, hi[2]-m.high[2]-.013))
    if m.high_lane:
        rise = min(.053, rise)
    height = m.high[2]-m.low[2]
    lift = max(.121, rise, (m.spec.extraction_min_z_m or 0.)-m.low[2]+.025)

    def move(start, x, y, z, weight=.075):
        goal = origin + [x,y,z]
        end = m.solve(start, goal, rot, local, 17, weight=weight)
        dist, angle = error(end, goal, rot, local)
        return end, dist + .022*angle

    up, eu = move(q,0,0,rise)
    if m.high_lane:
        # When lifting over clutter, let the wrist pitch down to stay
        # under the roof, keeping the pivot at the pinched section.
        points = m.hand(shut, np.broadcast_to(np.eye(3),rot.shape))[0]
        goal = origin + [0., 0., rise]
        projected = m.project(up, goal, rot, local, points, points,
                              iterations=12, headroom=.005)
        dist, angle = error(projected, goal, rot, local)
        adjusted = dist + .022 * angle
        use = ((dist < .006) & (angle < .7) &
               (clearance(np.column_stack((projected,shut))) >
                clearance(np.column_stack((up,shut))) + .003))
        up[use], eu[use] = projected[use], adjusted[use]
    middle, em = move(up,-pull*.48,lane,rise)
    out, eo = move(middle,-pull,lane,rise)
    lifted, el = move(out,-pull,lane,lift,.048)
    carry_cost = rank + 3*eu + em + eo + el
    if m.high_lane:
        # Catch a proximal phalanx crossing the thin upper section, even
        # when both tips straddle it. The broad base is below this band.
        if neck:
            xyz = m.hand(opened, rot, derivatives=False)[0] + pos[:,None]
            lower, upper = crown.min(0), crown.max(0)
            outside = np.maximum(lower - xyz, xyz - upper)
            distance = (np.linalg.norm(np.maximum(outside,0),axis=2)
                        + np.minimum(outside.max(2),0))
            gap = distance - np.minimum(.011,m.r)
            carry_cost += 4. * np.maximum(-.007-gap.min(1),0.)
    def join(a, h):
        return np.column_stack((a, h))

    carry = [join(a,shut) for a in (q,up,middle,out,lifted)]
    start = np.broadcast_to(m.home, carry[0].shape)
    options = []
    for hover in (min(max(rise,height*.85+.01),.1), .045 if m.high_lane else .025):
        if m.expired() or (options and m.expired(3.)):
            break
        pre, ep = move(q,0,0,hover)
        near, en = move(pre,-.48*pull,lane,hover)
        stage, es = move(near,-pull,lane,hover,.042)
        # Lower the last wrist pivot in front of the opening before advancing.
        at, orient, pivots, _ = m.arm_fk(stage)
        delta = np.minimum(0., [min(.431,lo[0]-.045),1.,hi[2]-.061]-pivots[:,-1])
        stage = m.solve(stage, at+delta, orient, np.zeros_like(at), 15,.055)
        wrist = m.arm_fk(stage)[2][:,-1]
        violation = np.maximum(wrist[:,0]-lo[0]+.04,0)+np.maximum(wrist[:,2]-hi[2]+.04,0)
        risk = m.path_entry_cost([stage,near,pre,q],opened,crown if neck else None)
        if m.high_lane and not neck:
            risk *= .25
        approach = [join(a,opened) for a in (stage,near,pre,q)]
        path = [start]+approach+carry
        inside = np.concatenate([np.linspace(a,b,4,axis=1) for a,b in zip(path[1:],path[2:])],axis=1)
        gap = clearance(inside)
        score = (carry_cost + ep + en + .4*es + 2*violation + 1.6*risk
                 + 3*np.maximum(-.009-gap,0) + .35*np.maximum(.005-gap,0))
        for offset in (0., min(.15,m.hand_reach*.75)):
            if options and m.expired(2.):
                break
            route = path
            if offset:
                back = m.solve(stage, m.arm_fk(stage)[0]-[offset,0,0], m.arm_fk(stage)[1],
                               np.zeros_like(at), 20,.048)
                route = [start,join(back,opened)]+path[1:]
            transit = np.concatenate([np.linspace(a,b,14,axis=1)
                                      for a,b in zip(route,route[1:])][:len(route)-8],axis=1)
            front = clearance(transit)
            dist = np.max(abs(np.diff(route,axis=0)),axis=2)
            cost = score+4*np.maximum(-.008-front,0)+.004*dist.sum(0)+.06*np.maximum(0,dist.max(0)-2.)
            for i in np.argsort(cost)[:15]:
                options.append((cost[i],np.array(route)[:,i],dx[i]))
    best = None
    for cost,path,residual in sorted(options,key=lambda t:t[0]):
        if m.expired(.35) or (best is not None and (cost > best[0] or m.expired(2.))):
            break
        chunks = m.chunks(path,2)
        rows = np.vstack(chunks)
        gap = clearance(rows[None, ::3])[0]
        value = cost + 3*max(0.,-.013-gap)
        if len(rows)+int(1.1*m.hz) <= steps and (best is None or value < best[0]):
            best = value,path,residual,gap
    if not options:
        raise ValueError("no carry candidates")
    if m.debug:
        m.debug("alternate",best is not None,"swept route",dict(
            ik_mm=float((best[2] if best else dx.min())*1000),
            clearance_mm=float((best[3] if best else gap)*1000),steps=float(steps)))
    if best is None:
        raise ValueError("insufficient extraction budget")
    path = best[1]
    if m.narrow_depth and section is None:
        # Finish closing during load transfer to reduce the peak from
        # opposing pads compressing a thin part against the shelf floor.
        path[-5] -= .21 * (path[-5]-path[-6])
    return list(path),2


def clear_entry(m, path, chunks, steps):
    """Find an outside via pose, then smooth out local panel clearance deficits."""
    active = [e.child for e,idx,_,_ in m.arm if idx is not None]
    root_links = set(active[:2])
    radii = m.body.link_collision_spheres
    root_radius = max((r for link,_,r in radii if link in root_links),default=.09)
    wrist_radius = max((r for link,_,r in radii if link == active[-1]),default=.04)
    pivot_buffer = min(.137, root_radius+wrist_radius+.008)

    def gaps(rows, obstacles=()):
        result = []
        for i in range(0,len(rows),512):
            if m.expired(.12):
                raise ValueError("ingress clearance deadline")
            block = rows[i:i+512]
            scene = swept_clearance_profile(
                m.body, block, sample_stride=1, obstacle_boxes=obstacles, **m.scene)
            # A folded wrist can strike the base on an otherwise clear
            # turn. Use a soft clearance around the first arm pivot.
            pivots = m.arm_fk(block[:,:m.n])[2]
            distance = np.linalg.norm(pivots[:,-1] - pivots[:,0],axis=1)
            result.append(np.minimum(scene.per_tick_min_m, distance - pivot_buffer))
        return np.concatenate(result)

    rows = chunks[0]
    before = gaps(rows).min()
    if before >= -.007 or m.expired(.35):
        return rows
    # Choose a waypoint between home and the low outside pose. Sample only
    # arm coordinates. Finger pre-shaping progresses continuously on the turn.
    start, stage = path[0], path[-9]
    length = steps - sum(map(len,chunks[1:])) - int(1.35*m.hz)
    def transit(via):
        return m.blend([start,via]+list(path[-9:-5]),m.hz,.34)

    rng = np.random.default_rng(0)
    via = start + rng.uniform(.18,.79,(220,1))*(stage-start)
    via[:,:m.n] += rng.normal(size=(len(via),m.n))*rng.uniform(.12,.88,(len(via),1))
    p,r = m.arm_fk(start[None,:m.n])[:2]
    retreat = np.array([[-.13,0.,0.],[-.17,.1,-.04],[-.16,-.1,-.03],[-.2,0.,.04]])
    via[:len(retreat),:m.n] = m.solve(np.tile(start[:m.n],(len(retreat),1)),
                                       p+retreat,r,np.zeros_like(retreat))
    via = np.clip(via,*m.limits.T)
    sample = np.concatenate([np.linspace(start,via,14,axis=1),
                             np.linspace(via,stage,14,axis=1)],axis=1)
    stride = 2 if m.expired(3.) else 1
    score = gaps(sample[:,::stride].reshape(-1,len(start))).reshape(len(via),-1)
    cost = np.maximum(.018-score,0)
    dist = np.max(abs(via-start),1)+np.max(abs(via-stage),1)
    rank = cost.max(1)+.2*cost.sum(1)+.003*dist
    def risk(rows):
        loss = np.maximum(.006-gaps(rows[::stride]),0)
        return loss.max()+.003*stride*loss.sum()
    best = risk(rows)
    for i in np.argsort(rank)[:8]:
        if m.expired(.45):
            break
        trial = transit(via[i])
        if len(trial) > length:
            continue
        value = risk(trial)
        if value < best:
            best, rows = value, trial
        if value <= .001:
            break

    # Project broad, overlapping sections away from the nearest obstacle.
    # Smooth weights have zero derivative at the two fixed endpoints.
    t = np.arange(0,len(rows),4)
    scale = np.arange(len(rows))[:,None] - t
    kernel = np.exp(-.5*(scale/(.12*m.hz))**2)
    kernel /= np.maximum(kernel.sum(1,keepdims=True),1.e-8)
    fade = np.minimum(1.,np.minimum(np.arange(len(rows)),np.arange(len(rows))[::-1])/(.22*m.hz))
    kernel *= (fade*fade*(3.-2.*fade))[:,None]
    epsilon = .00015
    basis = np.eye(len(start))[:m.n]*epsilon
    for _ in range(14):
        if m.expired(.50):
            break
        clearance = gaps(rows[t])
        bad = clearance < .007
        if clearance.min() > .002:
            break
        probe = rows[t[bad],None] + np.vstack([basis,-basis])
        values = gaps(probe.reshape(-1,len(start))).reshape(-1,2,m.n)
        gradient = (values[:,0]-values[:,1])/(2*epsilon)
        shift = gradient*((.009-clearance[bad])/(.005+(gradient**2).sum(1)))[:,None]
        trial = rows.copy()
        trial[:,:m.n] += kernel[:,bad] @ np.clip(shift,-.09,.09)
        trial = np.clip(trial,*m.limits.T)
        value = risk(trial)
        if value >= best:
            break
        best,rows = value,trial
    if m.debug and not m.expired(.35):
        m.debug("ingress",True,"via pose",dict(clearance_mm=float(gaps(rows).min()*1000),
                original_mm=float(before*1000),steps=float(length-len(rows))))
    return rows


def approach_above(m, rows, steps):
    """Separate the final descent from forward travel on a shallow approach."""
    if not m.clutter or m.expired(.32):
        return rows
    length = min(len(rows), int(1.25*m.hz))
    tail = rows[-length:]
    arm = tail[:, :m.n]
    pos, rot = m.arm_fk(arm)[:2]
    # Track the intended contact point through wrist rotations. A level
    # approach can plow the target backwards even with well-spread tips.
    goal = .5*(m.low + m.high)
    local = (goal-pos[-1]) @ rot[-1]
    point = pos + rot @ local
    dx = goal[0] - point[:,0]
    at = np.argmin(abs(dx - .052))
    height = m.high[2] - m.low[2]
    wanted = min(.055,.55*height)
    shortfall = wanted - (point[at,2]-goal[2])
    if shortfall < .018 or dx[at] < .028 or at < 12:
        return rows
    u = np.minimum(1.,np.arange(length)/at)
    # Keep the hand raised until the open pads are over the target.
    v = np.minimum(1.,np.arange(length)[::-1]/max(18.,.48*(length-at)))
    ramp = u*u*(3-2*u)*v*v*(3-2*v)
    def gap(q):
        return np.asarray(swept_clearance_profile(
            m.body,q[::3],sample_stride=1,**m.scene).per_tick_min_m)
    before = gap(tail)
    for lift in (min(.055,shortfall),min(.032,.6*shortfall),.015):
        if m.expired(.15):
            break
        aim = point.copy()
        aim[:,2] += lift*ramp
        trial = tail.copy()
        trial[:,:m.n] = m.solve(arm,aim,rot,np.broadcast_to(local,aim.shape),14,.052)
        p,r = m.arm_fk(trial[:,:m.n])[:2]
        miss = np.linalg.norm(p + r @ local - aim,axis=1).max()
        clearance = gap(trial)
        safe = (miss < .007 and np.all(clearance >= np.minimum(before-.002,-.012))
                and abs(np.diff(trial[:,:m.n],axis=0)).max() < .055)
        if m.debug:
            m.debug("approach",bool(safe),"vertical descent",dict(
                clearance_mm=float(clearance.min()*1000),ik_mm=float(miss*1000),
                rise_mm=float(lift*1000),steps=float(steps)))
        if safe:
            return np.vstack([rows[:-length],trial])
    return rows


def seat_pinch(m, path, nout, steps):
    """Lower shallow grasps until the lowest pad nearly meets the shelf.

    Use the pad surface, not the conservative enclosing sphere of the
    full finger link. Preserve a high approach over obstacles.
    """
    start = len(path) - 4 - nout
    joint = np.asarray(path[start:start + 2])
    pinch = np.linspace(joint[0], joint[1], 5)
    p, rot = m.arm_fk(pinch[:, :m.n])[:2]
    xyz = m.hand(pinch[:, m.n:], rot)[0] + p[:, None]
    pad_floor = np.min(xyz[:, m.pads, 2] - m.r[m.pads])
    gap = pad_floor - m.box[0][2]
    # An elevated neck on a broad base cannot be reached at floor level.
    height = m.high[2] - m.low[2]
    if height > .060 or gap < .004:
        return path
    depth = min(.016, gap - .0025)
    trial = np.array(path)
    arm = trial[start:start + 2, :m.n]
    pos, R = m.arm_fk(arm)[:2]
    arm[:] = m.solve(arm, pos - [0.,0.,depth], R, np.zeros_like(pos))
    report = swept_clearance_profile(m.body,trial[start:start + 2],
                                     sample_stride=1, **m.scene)
    residual = np.linalg.norm(m.arm_fk(arm)[0] - pos + [0.,0.,depth],axis=1).max()
    reserve = steps - sum(map(len,m.chunks(trial,nout))) - int(1.1*m.hz)
    accepted = reserve >= 0 and residual < .003 and report.min_clearance_m > -.029
    if m.debug:
        m.debug("seat", bool(accepted), "pad height", dict(
            pad_gap_mm=float(gap*1000), depth_mm=float(depth*1000),
            clearance_mm=float(report.min_clearance_m*1000),
            ik_mm=float(residual*1000), steps=float(reserve)))
    return list(trial) if accepted else path


def spread_entry(m, path, nout, steps):
    """Fit a wider entry around the observed horizontal mesh.

    Optimize finger joints and a small palm translation together. This
    allows an almost stationary digit to brace while the others close.
    """
    touch = len(path) - nout - 4
    opened = path[touch]
    q = opened[m.n:][None].copy()
    arm = opened[None,:m.n]
    p, r = m.arm_fk(arm)[:2]
    _, _, pts, B = geometry(m.target)
    if m.high_lane:
        upper = pts[pts[:,2] > m.low[2]+.6*(m.high[2]-m.low[2])]
        if not len(upper) or np.ptp(upper[:,1]) >= .6*(m.high[1]-m.low[1]):
            return path
        pts, B = upper, np.eye(3)
    bounds = pts @ B.T
    center = .5*(bounds.min(0) + bounds.max(0))
    extent = np.ptp(bounds,axis=0)*.5
    radii = np.where(m.labels < 0,m.r,np.minimum(m.r,.011))
    ref = m.hand(q,r)[0][0] + p
    # Select the horizontal separating plane per digit using the open
    # posture. Keep each digit on its side of the object when descending.
    local = ref @ B.T - center
    margin = abs(local) - extent
    gap = margin.max(1) - radii
    if touch < 2 or gap.min() > (-.009 if m.high_lane else -.001) or (
        not m.adaptive and gap[m.pads].min() > .003
    ):
        return path
    idx = np.argmax(margin[:,:2],axis=1)
    normals = B[idx] * np.sign(local[np.arange(len(idx)),idx])[:,None]
    low = (margin[:,2] < radii+.006) & (m.labels >= 0)
    shift = np.zeros(3)
    if not low.any():
        return path
    design = q[0].copy()
    for _ in range(16):
        if m.expired():
            return path
        rel, jac = m.hand(q,r)
        x = rel[0] + p + shift
        d = ((x-center@B)*normals).sum(1) - extent[idx] - radii
        avoid = low & (d < .005)
        if not np.any(avoid):
            break
        normal = normals[avoid]
        gradients = (normal[:,None,:] @ jac[0,avoid])[:,0]
        J = np.column_stack([.06*normal[:,:2], gradients])
        delta = np.r_[-shift[:2]/.06, design-q[0]]
        rhs = J.T@(.005-d[avoid]) + .00012*delta
        H = J.T@J + .00028*np.eye(len(delta))
        change = np.linalg.solve(H,rhs)
        stop = ((q[0] <= m.hl[:,0]+1.e-5) & (change[2:] < 0)) | (
                 (q[0] >= m.hl[:,1]-1.e-5) & (change[2:] > 0))
        change = np.linalg.solve(H+np.diag(np.r_[0.,0.,stop]),rhs)
        change *= min(.7,.14/max(.001,abs(change).max()))
        shift[:2] = np.clip(shift[:2]+.06*change[:2],-.017,.017)
        q[:] = np.clip(q + change[2:], *m.hl.T)
    trial = np.array(path)
    trial[touch,:m.n] = m.solve(arm,p+shift,r,np.zeros_like(p))[0]
    trial[touch,m.n:] = q[0]
    # Pre-shape before the last horizontal advance. Retain the original
    # grasp center and wrist orientation during the loaded motion.
    trial[max(1,touch-2):touch,m.n:] = q[0]
    a = trial[touch-1:touch,:m.n]
    pp,rr = m.arm_fk(a)[:2]
    trial[touch-1,:m.n] = m.solve(a,pp+shift,rr,np.zeros_like(pp))[0]
    if m.high_lane:
        p1,r1 = m.arm_fk(trial[touch:touch+1,:m.n])[:2]
        fingers = m.hand(q,r1,derivatives=False)[0][0] + p1
        margin = abs(fingers-center)-extent
        risk = max(0., .003-(margin.max(1)-radii).min())
    else:
        risk = m.path_entry_cost([trial[touch,None,:m.n]]*2,q)[0]
    report = swept_clearance_profile(m.body,trial[touch-1:touch+1],
                                     sample_stride=1,**m.scene)
    residual = np.linalg.norm(m.arm_fk(trial[touch:touch+1,:m.n])[0] - p - shift)
    reserve = steps - sum(map(len,m.chunks(trial,nout))) - int(1.15*m.hz)
    accepted = (reserve >= 0 and risk < min(.016, .003-gap.min()) and residual < .004 and
                report.min_clearance_m > -.027)
    if m.debug:
        m.debug("spread", bool(accepted), "open pads",dict(
            risk_mm=float(1000*risk), clearance_mm=float(1000*report.min_clearance_m),
            ik_mm=float(residual*1000),steps=float(reserve)))
    return list(trial) if accepted else path


def raise_carry(m, path, nout, steps):
    """Give an off-center grip room to tip without dragging the free end."""
    if m.clutter or not m.narrow_depth:
        return path
    nominal = np.array(path)
    arm = nominal[-2-nout:-1, :m.n]
    p, r = m.arm_fk(arm)[:2]
    extra = min(.033, .31 * (m.high[1]-m.low[1]))
    for first in (extra, .006, 0.):
        if m.expired():
            break
        trial = nominal.copy()
        goal = p.copy()
        goal[:, 2] += extra
        goal[0, 2] = p[0, 2] + first
        trial[-2-nout:-1, :m.n] = m.solve(arm, goal, r, np.zeros_like(p))
        pieces = m.chunks(trial, nout)
        if sum(map(len, pieces)) + int(1.1*m.hz) > steps:
            continue
        report = swept_clearance_profile(m.body, pieces[3], sample_stride=4, **m.scene)
        if report.min_clearance_m > -.012:
            return list(trial)
    return path


def carry_from_probe(m, chunks, loaded_pose):
    """Maintain the measured lift correction as the arm folds back.

    Compute corrections in world coordinates. A constant joint-space
    offset can drive the pads down as the elbow passes the cabinet lip.
    """
    pull, lift = chunks[3:]
    planned = np.vstack([pull, lift])
    p, r = m.arm_fk(planned[:, :m.n])[:2]
    initial = m.arm_fk(loaded_pose[None, :m.n])[0][0]
    progress = np.clip((p[0, 0] - p[:, 0]) / .16, 0., 1.)
    progress = progress**2 * (3. - 2.*progress)
    height = initial[2] + .023 * progress
    height[len(pull):] = np.maximum(height[len(pull):], p[len(pull):, 2])
    goal = p.copy()
    goal[:, 2] = height
    target = m.solve(planned[:, :m.n], goal, r, np.zeros_like(goal), 12)
    planned[:, :m.n] = target
    planned[:, m.n:] = loaded_pose[m.n:]
    chunks[3] = planned[:len(pull)]
    chunks[4] = planned[len(pull):]


def clear_payload(m, chunks, rise):
    """Use the space that opens above the wrist on the way past clutter."""
    if m.expired(.35) or not m.high_lane:
        return
    pull, lift = chunks[3:]
    rows = np.vstack([pull, lift])
    arm = rows[:, :m.n]
    p, rot = m.arm_fk(arm)[:2]
    travel = np.maximum(0., p[0,0]-p[:,0])
    deficit = min(.064, m.exit_lane(False)[0] - rise)
    if deficit < .01:
        return
    u = np.minimum(travel/.115, 1.)
    dz = np.clip(p[0,2]+deficit-p[:,2],0.,.078) * u*u*(3.-2.*u)
    # Ease back to the original final pose outside the cabinet.
    v = np.linspace(0.,1.,len(lift))
    dz[len(pull):] *= 1. - v*v*(3.-2.*v)
    def gap(q):
        return np.asarray(swept_clearance_profile(
            m.body,q[::3],sample_stride=1,**m.scene).per_tick_min_m)
    baseline = gap(rows)
    for scale in (1.,.75,.5,.3):
        if m.expired(.18):
            break
        goal = p.copy()
        goal[:,2] += scale*dz
        trial = rows.copy()
        trial[:,:m.n] = m.solve(arm,goal,rot,np.zeros_like(p),12)
        clearance = gap(trial)
        if np.any(clearance < np.minimum(-.009,baseline-.003)):
            continue
        if np.max(abs(np.diff(trial[:,:m.n],axis=0))) > .075:
            continue
        chunks[3],chunks[4] = trial[:len(pull)],trial[len(pull):]
        break



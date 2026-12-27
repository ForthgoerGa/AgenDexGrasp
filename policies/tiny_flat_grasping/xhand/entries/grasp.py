"""Full-cloud loop, robot calibration and a057 IK in the NumPy sandbox."""
import hashlib
import numpy as np
from dg_contracts import ActionChunk,EpisodeVerdictSummary

def rotation_vector(r):
    skew=r-r.transpose(0,2,1)
    v=.5*skew[:,[2,0,1],[1,2,0]]
    sn=np.linalg.norm(v,axis=1)
    c=(np.trace(r,axis1=1,axis2=2)-1)*.5
    angle=np.arctan2(sn,c)
    out=v*(angle/np.maximum(sn,1.e-14))[:,None]
    for k in np.flatnonzero((sn<1.e-6)&(c<0)):
        _,vec=np.linalg.eigh(r[k]+r[k].T)
        axis=vec[:,-1]
        out[k]=axis*angle[k]*(-1 if axis@v[k]<0 else 1)
    return out

def shape(t,a,b):
    q=A*a+B*b
    q[ROBOT['cal']['pads']['thumb']]=t
    return np.clip(q,LO,HI)

def run_episode(client):
    spec=client.describe_task()
    limits=np.array(spec.joint_limits_rad)
    controller=Controller(ROBOT,PROGRAM)
    log=hashlib.sha256()
    for k in range(481):
        obs=client.read_observation()
        if obs.obs_seq!=k:raise ValueError("stale observation")
        s=obs.sensors[0]
        h=hashlib.sha256(len(s.target_xyz_f32le).to_bytes(8,'little'))
        h.update(s.target_xyz_f32le)
        h.update(s.environment_xyz_f32le)
        log.update(h.digest())
        obj=np.frombuffer(s.target_xyz_f32le,'<f4').reshape(-1,3)
        env=np.frombuffer(s.environment_xyz_f32le,'<f4').reshape(-1,3)
        q=np.array(obs.robot_joints[0].positions_rad)
        target=controller.step(k,obj,env,q).copy()
        if controller.ok and k>=controller.start:
            target[7:]=grip_at(controller,k,0.)
        if k==480:break
        target=np.clip(target,limits[:,0],limits[:,1])
        if controller.ok:
            if k==0:
                yaw=controller.info[2]
                basis=np.eye(3)
                basis[:2,0]=[np.cos(yaw),np.sin(yaw)]
                delta=controller.cmd[controller.start-10,:7]
                pos=controller.arm.fk(np.stack([controller.cmd[controller.start-54,:7],delta]))[0]
                motion=pos[1]-pos[0]
                servo=Feedback(obj,basis,True,np.linalg.norm(motion[:2])>1.732*abs(motion[2]))
            p,_,jac,_=controller.arm.fk(q[:7])
            phase=int(np.interp(k,[0,controller.start-54,controller.start,controller.grip,479],[0,140,178,245,479]))
            extra,squeeze,thumb=servo.step(phase,obj.mean(0,dtype=float),p[0],jac[0])
            target[:7]+=extra
            if k>=controller.start:
                target[7:]=grip_at(controller,k,squeeze)
            if k==controller.grip:
                vertical_path(controller)
            staged_lift(controller,k,obj,p[0],target,squeeze)
            track_arm(controller,k,q,target)
            if controller.follow_lift:
                visual_lift(controller,k,obj,p[0],target,squeeze)
            if controller.edge_mode in ("seat","catch"):
                follow_breakaway(controller,k,obj,p[0],target,squeeze)
            stabilize_pinch(controller,k,obj,p[0],jac[0],target,squeeze)
            target=np.clip(target,limits[:,0],limits[:,1])
        ack=client.submit_action(ActionChunk(f'step-{k}',k,(tuple(target),),1/spec.control_hz))
        if not ack.accepted or ack.applied_tick!=k+1:raise ValueError("action rejected")
    return EpisodeVerdictSummary(spec.episode_handle,spec.task_id,False,log.hexdigest(),False,obs.obs_seq)

class Arm:
    def __init__(self, robot, palm):
        self.base = robot["base"]
        self.tool = robot["tool"] @ palm
        self.axes = robot["axes"]
        self.offsets = robot["offsets"]
        self.lo, self.hi = robot["limits"]
        self.K = np.cross(np.eye(3), self.axes[:, None, :])
        self.K2 = self.K @ self.K

    def fk(self, q):
        q = np.atleast_2d(q)
        frames = np.broadcast_to(self.base, (len(q), 4, 4))
        rot = (
            np.eye(3)
            + np.sin(q)[..., None, None] * self.K
            + (1 - np.cos(q))[..., None, None] * self.K2
        )
        joints = []
        axes = []
        for i, offset in enumerate(self.offsets):
            frames = frames @ offset
            joints.append(frames[:, :3, 3])
            axes.append(frames[:, :3, :3] @ self.axes[i])
            frames[:, :3, :3] = frames[:, :3, :3] @ rot[:, i]
        m = frames @ self.tool
        x = m[:, :3, 3]
        pos = np.stack(joints, 1)
        a = np.stack(axes, 1)
        jac = np.concatenate([np.cross(a, x[:, None] - pos), a], axis=2).transpose(
            0, 2, 1
        )
        return x, m[:, :3, :3], jac, pos

    def ik(self, seed, pos, rot, iters=28):
        q = np.atleast_2d(seed).copy()
        for _ in range(iters):
            x, r, j, _ = self.fk(q)
            err = np.c_[pos - x, rotation_vector(rot @ r.transpose(0, 2, 1))]
            if abs(err).max() < 0.00008:
                break
            jt = j.transpose(0, 2, 1)
            d = (jt @ np.linalg.solve(j @ jt + 0.001 * np.eye(6), err[..., None]))[
                :, :, 0
            ]
            q = np.clip(
                q + d / np.maximum(1.0, abs(d).max(1, keepdims=True) / 0.22),
                self.lo + 0.015,
                self.hi - 0.015,
            )
        return q

    def check(self, q, pos, rot):
        x, r, _, joints = self.fk(q)
        return np.linalg.norm(pos - x, axis=1) + 0.1 * np.linalg.norm(
            rot - r, axis=(1, 2)
        ), joints

UP = np.array([0.0, 0.0, 1.0])


def smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def interpolate(a, b, n):
    return a + (b - a) * smooth(np.arange(1, n + 1) / n)[:, None]


class Controller:
    def __init__(self, robot, program):
        self.cfg = program
        self.hand = robot["cal"]["pads"]
        self.arm = Arm(robot, self.hand["palm"])
        self.n = len(robot["home"])

    def candidates(self, points):
        cfg = self.cfg
        scale = self.hand["scale"]
        h = self.h
        thin = h < 0.05
        self.open, b, mid, tight = self.hand["poses"][thin]
        flat = np.clip((0.032 - h) / 0.012, 0.0, 1.0)
        tall = np.clip((h - 0.045) / 0.035, 0.0, 1.0)
        curl = cfg["curl"] + flat * tight * cfg["rules"]["tightflat.curl"]
        self.closed = self.hand["shape"](b, 1.12 + curl, 1.4 + curl)
        self.dip = tall * tight * cfg["rules"]["tighthigh.dip"]
        _, axes = np.linalg.eigh(np.cov(points[:, :2].T))
        phi = np.arctan2(*axes[:, 0][::-1])
        # Evaluate the four distinct widths before scoring either approach sign.
        angles = phi + np.arange(4) * np.pi / 4
        widths = np.ptp(
            points[:, :2] @ np.stack([np.cos(angles), np.sin(angles)]), axis=0
        )
        narrow = float(widths.min())
        rod = h < 0.0225 and narrow < 0.030 and widths.max() >= 2.5 * narrow
        slab = not rod and h < 0.0265 and 0.030 <= narrow < 0.070
        dy = cfg["dy"]
        dz = cfg["dz"]
        if rod:
            dy = self.hand["axis_centers"][thin]
            dz += 0.002
        elif slab:
            # Skip the vertical arc if the pads already meet the object at mid-closure.
            clearance = self.hand["aperture"][thin] - narrow - 0.027 * scale
            self.dip -= min(0.004, max(0.0, 0.4 * clearance))
        elif 0.032 <= h < 0.050:
            dz += 0.003
        pitch = np.deg2rad(cfg["pitch"])
        for j in range(8):
            yaw = phi + j * np.pi / 4
            u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            side = np.cross(UP, u)
            xy = points @ np.stack([u, side], 1)
            mn, mx = xy.min(0), xy.max(0)
            w, l = mx - mn
            center = u * (mn[0] + mx[0]) * 0.5 + side * (mn[1] + mx[1]) * 0.5
            r = np.stack(
                [
                    -np.sin(pitch) * u - np.cos(pitch) * UP,
                    side,
                    np.cos(pitch) * u - np.sin(pitch) * UP,
                ],
                1,
            )
            z = (
                0.139 * scale + 0.18 * h
                if thin
                else max(0.154 * scale, 0.123 * scale + 0.47 * h)
            )
            pc = r @ mid
            z += cfg["adapt"] * (-pc[2] - 0.133 * scale)
            along = (0.064 if thin else 0.070) * scale + cfg["adapt"] * (
                pc @ u - 0.068 * scale
            )
            p = (
                center
                + UP * (self.floor + z + dz)
                - u * (along + cfg["dx"])
                - side * dy
            )
            # Approach broad, tall objects from above so the open fingers clear the sides.
            elevation = 60 if h < 0.06 else (35 if h < 0.105 else 15)
            if h >= 0.055 and narrow >= 0.100:
                elevation = 78
            e = np.deg2rad(elevation)
            sector = 8 * np.arctan2(center[1], center[0])
            pref = np.array([np.cos(sector), np.sin(sector), 0.0])
            for sign in (-1, 1):
                pre = p + 0.089 * (np.cos(e) * sign * side + np.sin(e) * UP)
                cost = (
                    (100 * abs(w - 0.150) if rod else 12 * w)
                    + 5 * max(0, w - 0.09)
                    + cfg["diversity"] * (1 - sign * side @ pref)
                )
                yield p, r, pre, cost, (w, l, yaw, z)

    def plan(self, points, env, home):
        self.configure(points)
        self.ref = points.mean(0, dtype=float)
        local = (np.abs(env[:, :2] - self.ref[:2]) < 0.18).all(1)
        self.floor = float(np.median(env[local, 2]))
        self.h = float(points[:, 2].max()) - self.floor
        p, r, pre, score, info = map(np.array, zip(*self.candidates(points)))
        q0 = np.tile(home, (len(p), 1))
        top = pre + 0.084 * UP
        lift = p + 0.162 * UP
        arm = self.arm
        qg = arm.ik(q0, p, r)
        qp = arm.ik(qg, pre, r, 14)
        qt = arm.ik(qp, top, r, 14)
        ql = arm.ik(qg, lift, r, 16)
        error = np.zeros(len(p))
        for q, x in [(qg, p), (qp, pre), (qt, top), (ql, lift)]:
            e, joints = arm.check(q, x, r)
            error = np.maximum(error, e)
            score += 100 * (
                (joints[:, 5, 2] < self.floor + 0.102)
                | (joints[:, 6, 2] < self.floor + 0.060)
            )
        score += (
            0.14 * np.linalg.norm(qt - q0, axis=1)
            + 0.12 * np.linalg.norm(qg - qp, axis=1)
            + np.minimum(error * 3000, 500)
        )
        score += 100 * (abs(qt - q0).max(1) > 2.85)
        score += 100 * (abs(ql - qg).max(1) > 1.5)
        k = int(score.argmin())
        self.error = float(error[k])
        self.info = info[k]
        precision_shape(self)
        self.ok = self.error < 0.003 and score[k] < 90
        self.cmd = np.tile(np.r_[home, np.zeros_like(self.open)], (481, 1))
        if not self.ok:
            return
        # Fit the same eight phases into the existing four-second single attempt.
        lengths = [89, 40, 44, 10, 70, 12, 90, 125]
        self.start, self.end, self.grip, self.high = np.cumsum(lengths)[3:7]
        waypoints = [
            self.cmd[0].copy(),
            np.r_[qt[k], self.open],
            np.r_[qp[k], self.open],
            np.r_[qg[k], self.open],
            np.r_[qg[k], self.open],
            np.r_[qg[k], self.closed],
            np.r_[qg[k], self.closed],
            np.r_[ql[k], self.closed],
            np.r_[ql[k], self.closed],
        ]
        self.cmd[1:] = np.vstack(
            [interpolate(a, b, n) for a, b, n in zip(waypoints, waypoints[1:], lengths)]
        )
        align_before_descent(self,p[k],r[k],pre[k],qp[k],qg[k])
        self.applied = np.zeros(3)
        self.original = self.cmd[[self.start, self.high], : self.n].copy()
        if self.dip:
            x = p[k] + UP * self.dip
            shifted = arm.ik(qg[k], x, r[k], 8)
            if (
                abs(shifted - qg[k]).max() < 0.12
                and arm.check(shifted, x, r[k])[0][0] < 0.001
            ):
                f = np.arange(1, self.end - self.start + 1) / (self.end - self.start)
                self.cmd[self.start + 1 : self.end + 1, : self.n] += (
                    np.sin(np.pi * f) ** 2
                )[:, None] * (shifted - qg[k])

    def correct(self, t, points, follow):
        delta = points.mean(0, dtype=float) - self.ref
        dz = delta[2]
        delta[2] = 0.0
        if follow:
            if np.linalg.norm(delta) > 0.085 or abs(dz) > 0.035:
                return
            delta -= self.applied
        amp = np.linalg.norm(delta)
        if follow:
            if amp < 0.006:
                return
            delta *= min(self.cfg["follow"], 0.018 / amp)
        else:
            if not 0.005 < amp < 0.14:
                return
            delta *= min(1.0, 0.055 / amp)
        q = self.original
        x, r, _, _ = self.arm.fk(q)
        new = self.arm.ik(q, x + self.applied + delta, r, 10)
        if self.arm.check(new, x + self.applied + delta, r)[0].max() > 0.002 or abs(
            new - self.cmd[[self.grip, self.high], : self.n]
        ).max() > (0.21 if follow else 0.42):
            return
        self.applied += delta
        stop = t + (18 if follow else 21)
        a = self.cmd[:, : self.n]
        a[t + 1 : stop + 1] = interpolate(a[t], new[0], stop - t)
        a[stop + 1 : self.grip + 1] = new[0]
        a[self.grip + 1 : self.high + 1] = interpolate(
            new[0], new[1], self.high - self.grip
        )
        a[self.high + 1 :] = new[1]

    def step(self, t, points, environment, q):
        if t == 0:
            self.plan(points, environment, q[: self.n])
        if self.ok and t in (self.start, self.start + 34):
            self.correct(t, points, t != self.start)
        return self.cmd[t]

    def report(self):
        w, l, yaw, z = self.info
        return {
            "w": round(float(1000 * w)),
            "l": round(float(1000 * l)),
            "h": round(self.h * 1000),
            "depth": round(float(z * 1000), 1),
            "yaw": round(float(np.rad2deg(yaw)) % 360),
            "ik": round(self.error * 1000, 2),
            "feasible": bool(self.ok),
        }

ROBOT={'base':np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -0.1], [0.0, 0.0, 0.0, 1.0]]),'axes':np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),'offsets':np.array([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.267], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, -0.0, 0.0, 0.0], [0.0, -3.673205103305044e-06, 0.9999999999932537, 0.0], [-0.0, -0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, 0.0, 0.0, 0.0], [0.0, -3.673205103305044e-06, -0.9999999999932537, -0.293], [0.0, 0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, 0.0, 0.0, 0.0525], [0.0, -3.673205103305044e-06, -0.9999999999932537, 0.0], [0.0, 0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, 0.0, 0.0, 0.0775], [0.0, -3.673205103305044e-06, -0.9999999999932537, -0.3425], [0.0, 0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, 0.0, 0.0, 0.0], [0.0, -3.673205103305044e-06, -0.9999999999932537, 0.0], [0.0, 0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]], [[0.9999999999999999, -0.0, 0.0, 0.076], [0.0, -3.673205103305044e-06, 0.9999999999932537, 0.097], [-0.0, -0.9999999999932537, -3.673205103305044e-06, 0.0], [0.0, 0.0, 0.0, 1.0]]]),'tool':np.array([[-0.0007963271209400492, -0.0007963264582430688, 0.9999993658634434, 0.04750000000000002], [0.0007963264582432654, -0.9999993663687499, -0.00079569232188751, -0.001444244764590208], [0.9999993658634432, 0.0007956923218876863, 0.0007969607521904871, 0.07003103454694704], [0.0, 0.0, 0.0, 1.0]]),'limits':np.array([[-6.28318530718, -2.059, -6.28318530718, -0.19198, -6.28318530718, -1.69297, -6.28318530718], [6.28318530718, 2.0944, 6.28318530718, 3.927, 6.28318530718, 3.14159265359, 6.28318530718]]),'home':np.array([-0.1395574, -0.2879243, -0.1708066, 0.7880175, -0.0538579, 1.0720569, -0.2769]),'cal':{'pads':{'axis_centers':{False:0.006738200818331912,True:0.006727509569040457},'aperture':{False:0.07826087384243458,True:0.09053730328944663},'palm':np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),'thumb':np.array([0, 1, 2]),'scale':0.9519023700671566,'poses':{False:(np.array([1.4910595143388028, -0.279235672863841, 1.0915568956317772, 0.0, 0.32, 0.45, 0.32, 0.45, 0.32, 0.45, 0.32, 0.45]),np.array([1.5237619461005016, 0.6479992662351425, 1.3215384591849355]),np.array([0.08997420756820626, 0.004620312817041023, 0.11733003424042612]),0.2841059638193946,),True:(np.array([1.5376054928396823, -0.524609934533513, 1.107335587256753, 0.0, 0.24, 0.45, 0.24, 0.45, 0.24, 0.45, 0.24, 0.45]),np.array([1.5244942756985407, 0.6461315633147809, 1.323972258280265]),np.array([0.0915989049175659, 0.00457728203006607, 0.11479709736209318]),0.0,)}}}}
PROGRAM={'dz':-0.00525,'dx':0.004,'dy':0.012,'pitch':24.5,'tx':0.009,'tz':-0.003,'oz':-0.012,'ty':-0.004,'curl':-0.0975,'adapt':1,'follow':0.6875,'diversity':0.24,'rules':{'tighthigh.dip':-0.0015,'tightflat.curl':-0.035}}
A=np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
B=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
LO=np.array([0.0, -0.698, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
HI=np.array([1.832, 1.57, 1.57, 0.174, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919])
ROBOT['cal']['pads']['shape']=shape

XHAND = True
def correction_law(t,w,l,h,du,dv,lift,slip,close,pinch,side,speed):
    return (((0.25 if du * du + dv * dv > 25 else 0.32) * max(-3.0, min(3.0, du - max(-0.8, min(0.8, du)))) * max(0, min(1, 0.05 * ((248 if du * du + dv * dv > 25 else 252) - t)))),((0.25 if abs(dv) > 1.5 else 0.12 if w > 1.82 * h and l > 2.65 * h else 0) * max(-3, min(3, dv)) * max(0, min(1, 0.025 * (t - 222) if lift < 1.5 else 0.1 * (t - 200), 0.05 * (246 - t))) if abs(dv) < 4.1 else 0),(0.63 if t < 178 else 0.38 if 207 < t < 244 and abs(du) + abs(dv) > (2.35 if t < 232 else 2.75) else -0.28 if w > 1.82 * h and l > 2.65 * h and (215 < t < 260) and (abs(du) + abs(dv) < 1.25) else 0),(min(0.54, 0.3 * slip) if t > 265 and lift > (3 if w > 2 * h else 125) else -min(1.35, max(0, 0.16 * (1.55 * h - w)) + (0.23 if t < 231 else 0.16) * abs(dv)) * max(0, min(1, 1.76 - 0.08 * abs(t - 235)))),(0))
"""Runtime for a generated, bounded geometric feedback law."""

import numpy as np


class Feedback:
    def __init__(self, obj, rot, pinch, side):
        self.origin = obj.mean(0)
        self.last = self.origin[2]
        _, axes = np.linalg.eigh(np.cov(obj[:, :2].T))
        self.w, self.l = sorted(np.ptp(obj[:, :2] @ axes, axis=0) * 1000)
        self.h = np.ptp(obj[:, 2]) * 1000
        axis = rot[:2, 0]
        a, b = axis / max(1e-6, np.linalg.norm(axis))
        self.basis = np.array([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]])
        self.flags = int(pinch), int(side)
        self.state = np.zeros(5)
        self.limit = np.array(
            [2.5, 2.5, 2.0, 3.0, 0.12] if pinch else [5.0, 5.0, 4.0, 3.0, 0.12]
        )
        self.ref = 0.0

    def step(self, t, center, palm, jac):
        speed = (center[2] - self.last) * 1000
        self.last = center[2]
        if t <= 140:
            return np.zeros(7), 0.0, 0.0
        if t == 245:
            self.ref = center[2] - palm[2]
        du, dv, lift = 1000 * ((center - self.origin) @ self.basis)
        slip = max(0.0, 1000 * (self.ref - center[2] + palm[2])) if t > 245 else 0.0
        close = min(1.0, max(0.0, (t - 178) / 60))
        law = correction_law(
            t,
            float(self.w),
            float(self.l),
            float(self.h),
            float(du),
            float(dv),
            float(lift),
            float(slip),
            close,
            *self.flags,
            float(speed),
        )
        target = np.clip(np.array(law, dtype=float), -self.limit, self.limit) * min(
            1.0, (t - 140) / 35
        )
        self.state += 0.20 * (target - self.state)
        displacement = self.basis @ self.state[:3] * 0.001
        delta = jac.T @ np.linalg.solve(
            jac @ jac.T + 0.002 * np.eye(6), np.r_[displacement, 0.0, 0.0, 0.0]
        )
        return np.clip(delta, -0.045, 0.045), self.state[3], self.state[4]


def reinforce(grip, squeeze, thumb):
    if XHAND:
        grip[1] += thumb
        grip[4::2] += 0.04 * squeeze
        grip[5::2] += 0.02 * squeeze
    else:
        grip[-5] += thumb
        grip[[1, 5, 9, 14]] += 0.04 * squeeze
        grip[[2, 6, 10, 15]] += 0.024 * squeeze

XHAND=True
TUNE={'dx': 0, 'dy': 0, 'dz': -0.8, 'pitch': 0, 'close': 70, 'center': 1.25, 'squeeze': 6, 'margin': 17, 'entry': 3}
"""XArm7 3Eye right thumb and index FK fits at gaps of 0 to 50 mm in 10 mm steps."""

X_PAD = np.array(
    [
        [1.22120094, -0.01427412, 1.19588381, 0.173, 1.11378487, 0.92225942],
        [1.23991498, -0.09386048, 1.23711756, 0.173, 1.03222371, 0.98844569],
        [1.25798112, -0.1705778, 1.27035856, 0.17236275, 0.95315392, 1.04596099],
        [1.27608929, -0.24468201, 1.29648774, 0.14660072, 0.8767192, 1.09561585],
        [1.29289913, -0.31642257, 1.31641035, 0.12949813, 0.8032486, 1.1369648],
        [1.30967641, -0.38533285, 1.33056517, 0.11717723, 0.73268321, 1.17041273],
    ]
)
S_PAD = np.array(
    [
        [0.3481, 0.9135, 0.9903, 0.3622, 0.1452, 1.0702, 0.1116, 0.441, 0.4529],
        [0.2496, 0.8474, 0.9975, 0.3782, 0.0356, 1.0813, 0.1367, 0.5059, 0.5497],
        [0.1801, 0.7845, 0.9982, 0.3872, -0.0570, 1.099, 0.1599, 0.5546, 0.6277],
        [0.1405, 0.7266, 0.9913, 0.3894, -0.1372, 1.1224, 0.1832, 0.5919, 0.692],
        [0.1147, 0.675, 0.9759, 0.3848, -0.2078, 1.1517, 0.2067, 0.6199, 0.7448],
        [0.0967, 0.6307, 0.9509, 0.3732, -0.2715, 1.1966, 0.2084, 0.6418, 0.7894],
    ]
)


def pads(gap_mm):
    grid = X_PAD if XHAND else S_PAD
    u = max(0.0, min(5.0, gap_mm * 0.1))
    i = min(4, int(u))
    q = grid[i] + (u - i) * (grid[i + 1] - grid[i])
    if XHAND:
        return np.r_[q, [0.18, 0.32] * 3]
    return np.r_[
        q[:4], [0.0, 0.23, 0.32, 0.13] * 2, [0.03, 0.0, 0.19, 0.29, 0.1], q[4:]
    ]


"""Thumb-index candidate generator for a057, in the calibrated fingertip frame."""


def precision_candidates(self, points):
    # The pad tables use the wrist frame translated to the palm, with wrist axes.
    self.arm.tool = np.eye(4)
    self.arm.tool[:3, 3] = [0.0475 if XHAND else 0.0675, -0.00145, 0.07004]
    self.dip = 0
    self.open = pinch_joints(self, 30)
    self.closed = pinch_joints(self, 0)
    xy = points[:, :2].astype(float)
    center = xy.mean(0)
    _, axes = np.linalg.eigh(np.cov(xy.T))
    phi = np.arctan2(axes[1, 0], axes[0, 0])
    angle, along, side, depth = (
        ((0.3860693239710546, 0.05759300349418881, 0.10499999999998616, 0.1350393212846794) if self.upright else (0.34, 0.050, 0.031, 0.135)) if XHAND else (0.16, 0.079, 0.030, 0.102)
    )
    angle += np.deg2rad(TUNE["pitch"])
    c, s = np.cos(angle), np.sin(angle)
    for angle in floor_yaws(phi,xy,self.edge_mode):
        yaw = (angle + np.pi / 2) % np.pi - np.pi / 2
        u = np.array([np.cos(yaw), np.sin(yaw)])
        v = np.array([-u[1], u[0]])
        x, y = (xy - center) @ u, (xy - center) @ v
        sections = []
        for cross in np.quantile(y, [0.20, 0.35, 0.50, 0.65, 0.80]):
            near = np.abs(y - cross) <= 0.006
            if near.sum() < 16:
                continue
            left, right = np.quantile(x[near], [0.015, 0.985])
            w = right - left
            mid = (left + right) / 2
            support = np.abs(y - cross) < 0.0035
            count = min(
                (support & (x < left + 0.0028)).sum(),
                (support & (x > right - 0.0028)).sum(),
            )
            cost = (
                w
                + TUNE["center"] * np.hypot(mid, cross)
                + 0.002 * max(0, 6 - count)
                + 5 * max(0, w - 0.039)
            )
            cost += support_cost(x,y-cross,points[:,2],left,right,near)
            mid, w, skew = pad_center(x,y-cross,points[:,2],mid,w,0.65)
            cost += skew
            if self.pad_weight:
                loss, m, span=score_pads(x,y-cross,points[:,2],mid,w)
                cost+=self.pad_weight*loss
                mid+=self.pad_weight*(m-mid)
                w+=self.pad_weight*(span-w)
            if self.edge_mode in ("edges","seat","support"):
                loss,mid,w=floor_section(x,y-cross,points[:,2],mid,w,self.edge_mode)
                cost+=loss
            if self.low_center:
                mid,w=compact_center(x,y-cross,points[:,2],mid,w,self.low_center)
            if self.xspan:
                penalty,mid=xspan_section(x,y-cross,points[:,2],mid,w,self.xspan)
                cost+=penalty
            sections.append((cost, mid, cross, w))
        if not sections:
            sections.append((0.3, 0.0, 0.0, float(np.ptp(x))))
        cost, mid, cross, w = min(sections)
        pt = (
            center
            + u * (mid - along - TUNE["dx"] * 0.001)
            + v * (cross - side - TUNE["dy"] * 0.001)
        )
        z = self.floor + depth + TUNE["dz"] * 0.001
        pos = np.r_[pt, z]
        rot = np.array(
            [[u[0] * c, u[1], -u[0] * s], [u[1] * c, -u[0], -u[1] * s], [-s, 0.0, -c]]
        )
        if self.upright:
            a,b=np.cos(0.4262406642538276),np.sin(0.4262406642538276)
            yaw_frame=np.array([[u[0],-u[1],0.],[u[1],u[0],0.],[0.,0.,1.]])
            rot=yaw_frame@np.array([[1.,0.,0.],[0.,a,-b],[0.,b,a]])@yaw_frame.T@rot
        for sign in (-1, 1):
            pre = pos + np.r_[sign * TUNE["entry"] * 0.001 * v, 0.045]
            yield pos, rot, pre, 100 * cost + 0.10 * abs(yaw), (w, np.ptp(y), yaw, z)


def precision_shape(self):
    self.gap_open = min(50.0, self.info[0] * 1000 + TUNE["margin"])
    self.gap_closed = np.clip(self.info[0] * 1000 - TUNE["squeeze"], 0.0, 43.0)
    if self.wide_gain:
        local=smooth(np.clip((self.info[0]-.026)/.008,0.,1.))
        self.gap_closed=np.clip(self.gap_closed-self.wide_gain*local,0.,43.)
    self.open = pinch_joints(self, self.gap_open)
    self.closed = pinch_joints(self, self.gap_closed)


def grip_at(self, t, pressure):
    phase = smooth(np.clip((t - self.start) / (self.end - self.start), 0.0, 1.0))
    if self.soft:
        return pinch_joints(self, compact_gap(self,phase)-pressure)
    return pinch_joints(self, self.gap_open + (self.gap_closed - self.gap_open) * phase - pressure)

Controller.candidates=precision_candidates

PATCH='walls'
"""Penalize contact patches that narrow upward or push tangentially."""


def support_cost(x, y, z, left, right, near):
    height = z.max() - z.min()
    if height < 0.003:
        return 0.0
    bottom = x[near & (z <= z.min() + 0.35 * height)]
    top = x[near & (z >= z.max() - 0.35 * height)]
    if len(bottom) < 6 or len(top) < 6:
        penalty = 0.006
    else:
        lo, hi = np.quantile(bottom, (0.015, 0.985))
        a, b = np.quantile(top, (0.015, 0.985))
        # An inward slope on either wall lets the part escape downward.
        penalty = min(0.008, max(0.0, a - lo - 0.001) + max(0.0, hi - b - 0.001))
    if PATCH == "opposed":
        offsets = []
        for edge in (x <= left + 0.0018, x >= right - 0.0018):
            yy = y[near & edge]
            if len(yy) < 5:
                return penalty + 0.007
            offsets.append(float(np.median(yy)))
        a, b = offsets
        penalty += min(
            0.008, max(0.0, abs(a - b) - 0.002) + max(0.0, max(abs(a), abs(b)) - 0.0025)
        )
    return (1.8 if XHAND else 2.2) * penalty

"""Locate the midpoint between the two lower walls within a fingertip footprint."""


def pad_center(x, dy, z, mid, width, blend):
    dz = z - z.min()
    within = (np.abs(dy) < 0.0048) & (dz > 0.0012) & (dz < 0.008)
    if within.sum() < 24:
        return mid, width, 0.004
    xx = x[within]
    a, b = np.quantile(xx, (0.025, 0.975))
    offset = 0.5 * (a + b) - mid
    span = b - a
    if span < 0.55 * width or span < 0.005:
        return mid, width, 0.008
    yy = dy[within]
    left = yy[xx <= a + 0.0016]
    right = yy[xx >= b - 0.0016]
    skew = abs(np.median(left) - np.median(right))
    penalty = max(0.0, skew - 0.0015) + max(0.0, abs(offset) - 0.001)
    return (mid + blend * np.clip(offset, -0.002, 0.002),
            width + blend * np.clip(span - width, -0.0015, 0.0015), penalty)

SECTOR=5
LEAN=47
PRECISION=True
"""Full-cloud approach alternatives. This file is frozen inside the policy sandbox."""

native_entries = Controller.candidates


def varied_entries(self, points):
    center = points.mean(0, dtype=float)
    bearing = np.arctan2(center[1], center[0])
    # Spread feasible directions across table positions even for a single frozen policy.
    phase = np.deg2rad(SECTOR * 45) + 10.0 * bearing
    preferred = np.array([np.cos(phase), np.sin(phase), 0.0])
    for i, (pos, rot, original, cost, info) in enumerate(native_entries(self, points)):
        width, length, yaw, _ = info
        tangent = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        tangent *= 1 if i % 2 == 0 else -1
        # Bias motion across the open pads. Both signs use exactly the same contact pose.
        direction = tangent + 0.24 * preferred
        direction /= np.linalg.norm(direction)
        tilt = LEAN
        if PRECISION:
            # A thin object needs clearance under both pads while translating across the desk.
            tilt = min(tilt, 40 if length > 0.065 else 52)
            rise = 0.041
            reach = rise * np.tan(np.deg2rad(tilt))
        else:
            if self.h >= 0.055 and min(width, length) >= 0.100:
                tilt = min(tilt, 34)
            elif self.h < 0.025 and length > 0.10:
                tilt = min(tilt, 48)
            rise = 0.089 * np.cos(np.deg2rad(tilt))
            reach = 0.089 * np.sin(np.deg2rad(tilt))
        pre = pos + rise * UP - reach * direction
        alignment = 1.0 - direction @ preferred
        # Score both approaches using the existing full IK checks including the lift.
        yield pos, rot, pre, cost + 0.83 * alignment, info
        yield pos, rot, original, cost + 2.15, info


Controller.candidates = varied_entries

FINAL_APPROACH={'center_by': 0.68, 'curve': 1.35}
"""Keep the initial direction and finish centering above the object."""


def align_before_descent(c, point, rotation, pre, q_pre, q_grasp):
    # Keep the 44 approach ticks plus ten stationary ticks of the original plan.
    n = 44
    u = np.arange(1, n + 1, dtype=float) / n
    reach = np.linalg.norm((point - pre)[:2])
    if reach < 0.008:
        return
    lateral = smooth(u / FINAL_APPROACH["center_by"])
    # The pads stay above the measured cloud until the horizontal movement ends.
    vertical = smooth(u ** FINAL_APPROACH["curve"])
    path = pre + lateral[:, None] * (point - pre)
    path[:, 2] = pre[2] + vertical * (point[2] - pre[2])
    q0 = interpolate(q_pre, q_grasp, n)
    q = c.arm.ik(q0, path, np.broadcast_to(rotation, (n, 3, 3)), 12)
    err, joints = c.arm.check(q, path, rotation)
    if not np.isfinite(q).all() or err.max() > 0.0008:
        return
    if (
        np.min(joints[:, 5, 2]) < c.floor + 0.102
        or np.min(joints[:, 6, 2]) < c.floor + 0.060
    ):
        return
    q[-1] = q_grasp
    if np.max(np.abs(np.diff(np.vstack((q_pre, q)), axis=0))) > 0.055:
        return
    c.cmd[c.start - 53 : c.start - 9, : c.n] = q

LIFT_PROFILE={'settle': 6, 'slow': True, 'press': 0.0}
"""Bounded lift timing and grip feedback using joint FK and target cloud only."""


def staged_lift(c, t, obj, palm, target, squeeze):
    grip = c.grip
    if t < grip - 10:
        return
    z = float(obj[:, 2].mean(dtype=float))
    if t == grip - 10:
        c.base_z = z
        c.base_relative = z - palm[2]
        c.pause = 0
        c.extra = 0.0
    if t <= grip:
        c.base_z = z
        c.base_relative = z - palm[2]
    age = t - grip - LIFT_PROFILE["settle"] - c.pause
    lag = max(0.0, 1000 * (c.base_relative - z + palm[2]))
    slow = LIFT_PROFILE["slow"]
    if slow and 14 <= age <= 18 and z - c.base_z < 0.0015 and c.pause < 5:
        c.pause += 1
        age -= 1
    if t > grip:
        if slow:
            # Traverse the first ~4 mm in 16 ticks, then smoothly rejoin the lift.
            step = 0.5 * max(0, min(age, 16)) + max(0, age - 16)
        else:
            step = max(0, age)
        idx = grip + min(90, step)
        left = int(idx)
        target[:7] += (c.cmd[left, :7] - c.cmd[t, :7]) + (idx - left) * (
            c.cmd[left + 1, :7] - c.cmd[left, :7]
        )
    gain = LIFT_PROFILE["press"]
    ramp = smooth((t - grip + 10) / 14)
    extra = ramp * min(gain, gain * (0.30 + 0.35 * max(0.0, lag - 0.3)))
    c.extra += 0.25 * (extra - c.extra)
    target[7:] = grip_at(c, t, np.clip(squeeze + c.extra, -3.0, 3.0))

ARM_SERVO='yaw'
"""Bounded tracking of the slow common yaw motion, using joint positions only."""


def track_arm(ctrl, tick, measured, target):
    q = measured[:7]
    desired = target[:7].copy()
    if tick == 0:
        ctrl.last_joint = q.copy()
        ctrl.last_desired = desired
        ctrl.last_step = np.zeros(7)
        ctrl.velocity_error = np.zeros(7)
        return
    step = desired - ctrl.last_desired
    error = ctrl.last_desired - q
    lag = ctrl.last_step - (q - ctrl.last_joint)
    ctrl.velocity_error = 0.50 * ctrl.velocity_error + 0.50 * lag
    accel = step - ctrl.last_step
    ctrl.last_desired = desired
    ctrl.last_joint = q.copy()
    ctrl.last_step = step
    delta = 0.65 * error + 22.0 * ctrl.velocity_error + 2.5 * step
    if ARM_SERVO != "yaw":
        delta += 105.0 * np.clip(accel, -0.00035, 0.00035)
    correction = np.zeros(7)
    correction[0] = correction[2] = (delta[0] + delta[2]) * 0.5
    if ARM_SERVO == "full":
        correction += ctrl.velocity_error * np.array([0, 1.0, 0, 1.5, 2.0, 3.5, 1.5])
    target[:7] += smooth(tick / 25.0) * np.clip(correction, -0.060, 0.060)

"""Tiny XHand 3Cam. Prefer opposed low contact patches and track lift visually."""


def score_pads(x, y, z, mid, width):
    z = z - z.min()
    inside = (z < 0.012) & (np.abs(y) < 0.0085)
    if inside.sum() < 36 or width < 0.006:
        return 0.035, mid, width
    x, y, z = x[inside], y[inside], z[inside]
    # A rounded pad first meets the point with the largest projected extent
    # after subtracting the setback away from the pad center.
    radial = (y / 0.0085)**2 + ((z - 0.0046) / 0.008)**2
    setback = 0.008 * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - radial)))
    sites = []
    penalty = 0.0
    for sign in (-1.0, 1.0):
        inset = sign * x - setback
        edge = np.quantile(inset, 0.995)
        weight = np.clip(1.0 + (inset-edge) / 0.00125, 0, 1)
        weight /= max(weight.sum(), 1e-8)
        cy = weight @ y
        cz = weight @ z
        sites.append((sign*edge, cy, cz))
        penalty += 1.8 * max(0.0, 0.0038 - cz)
        penalty += 0.6 * max(0.0, abs(cy) - 0.001)
        penalty += 0.75 * max(0.0, 0.0010 - np.sqrt(weight @ (z-cz)**2))
    a, b = sites
    span = b[0]-a[0]
    if span < 0.006 or span < 0.67*width:
        return 0.03, mid, width
    penalty += 3.0 * abs(b[1]-a[1]) + 1.3 * abs(b[2]-a[2])
    penalty += 1.4 * max(0, width - span - 0.0015)
    aim = mid + np.clip((b[0]+a[0])*0.5-mid, -0.0012, 0.0012)
    return min(0.03, penalty), aim, width + np.clip(span-width,-0.001,0.001)


def visual_lift(c, tick, obj, palm, target, squeeze):
    if tick < c.start:
        return
    centroid = obj.mean(0, dtype=float)
    if tick == c.start:
        c.last_cloud = centroid
        c.escape = 0.0
        c.lag_mm = 0.0
        c.catch = 0.0
        c.drift_mm = 0.0
    delta = centroid-c.ref
    move = 1000.0 * np.linalg.norm(centroid[:2] - c.last_cloud[:2])
    c.last_cloud = centroid
    drift = 1000.0 * np.linalg.norm(delta[:2])
    # React within a frame if the cloud starts sliding during closure.
    if tick <= c.grip:
        speed = max(0.0, drift - c.drift_mm)
        c.drift_mm = drift
        if drift > 0.35 and move > 0.12 and speed > 0.1:
            c.escape = max(c.escape, min(2.8, 3.4 * (speed-0.10)))
        c.escape *= 0.96
        c.grip_ref = centroid[2]-palm[2]
    if tick > c.grip and tick <= c.grip + 66:
        slip = (c.grip_ref - centroid[2] + palm[2])*1000.0
        c.lag_mm += 0.40 * (slip - c.lag_mm)
        # Latch the correction through the hold only if the object lags the rising palm.
        if delta[2] < 0.060 and drift < 0.008*1000:
            c.catch = max(c.catch, min(2.7, 1.6 * (c.lag_mm - 0.55)))
    relief = c.escape * smooth((c.grip + 17 - tick) / 22) if EASE else 0.0
    add = c.catch - relief
    if add != 0.0:
        target[7:] = grip_at(c, tick, np.clip(squeeze + getattr(c, "extra", 0.0) + add,-3.0,3.0))

OPTIONS={'tiny': {'dy': 0.85, 'margin': -3.0, 'pads': 0.5, 'dx': 1.6, 'dz': -0.6, 'stabilize': 'both', 'follow_gain': 0.38, 'catch_gain': 1.65, 'soft': 0.52, 'low_center': 0.0, 'vertical': [1.0, 0.0], 'xspan': [0.5, 0.0, 0.0]}, 'flat': {'pads': 0.75, 'dz': -0.75, 'squeeze': -2.0, 'dx': -0.8, 'margin': -6.0, 'stabilize': 'both', 'follow_gain': 0.38, 'catch_gain': 1.65, 'edge_mode': 'catch', 'wide': [1.4, 0.0], 'upright': {'elongated': [0.65, 0.4, 0.0, 6.8], 'flat': [0.55, 0.4, 0.0, 7.95]}}, 'feedback': {'x': '(0.25 if du * du + dv * dv > 25 else 0.32) * max(-3.0, min(3.0, du - max(-0.8, min(0.8, du)))) * max(0, min(1, 0.05 * ((248 if du * du + dv * dv > 25 else 252) - t)))', 'y': '(0.25 if abs(dv) > 1.5 else 0.12 if w > 1.82 * h and l > 2.65 * h else 0) * max(-3, min(3, dv)) * max(0, min(1, 0.025 * (t - 222) if lift < 1.5 else 0.1 * (t - 200), 0.05 * (246 - t))) if abs(dv) < 4.1 else 0', 'z': '0.63 if t < 178 else 0.38 if 207 < t < 244 and abs(du) + abs(dv) > (2.35 if t < 232 else 2.75) else -0.28 if w > 1.82 * h and l > 2.65 * h and (215 < t < 260) and (abs(du) + abs(dv) < 1.25) else 0', 'press': 'min(0.54, 0.3 * slip) if t > 265 and lift > (3 if w > 2 * h else 125) else -min(1.35, max(0, 0.16 * (1.55 * h - w)) + (0.23 if t < 231 else 0.16) * abs(dv)) * max(0, min(1, 1.76 - 0.08 * abs(t - 235)))', 'thumb': '0'}}
ORIGINAL_TUNE=dict(TUNE)
EASE=False

def configure(self,points):
    xy=points[:,:2].astype(float)
    angles=np.arange(36)*np.pi/36
    widths=np.ptp(xy@np.stack([np.cos(angles),np.sin(angles)]),axis=0)
    h=max(0.001,float(np.ptp(points[:,2])))
    thin=widths.min()>=1.82*h and widths.max()>2.65*h
    spec=OPTIONS["flat" if thin else "tiny"]
    TUNE.update(ORIGINAL_TUNE)
    for key in ("dx","dy","dz","squeeze","margin","center"):
        TUNE[key]=ORIGINAL_TUNE[key]+spec.get(key,0.)
    self.edge_mode=spec.get("edge_mode","")
    self.stabilize=spec.get("stabilize","")
    self.follow_gain=spec.get("follow_gain",0.38)
    self.catch_gain=spec.get("catch_gain",1.6)
    self.soft=spec.get("soft",0.)
    self.low_center=spec.get("low_center",0.)
    self.vertical=spec.get("vertical")
    self.wide_gain=0.
    if spec.get("wide"):
        pressure,shift=spec["wide"]
        blend=smooth(np.clip((widths.min()-.032)/.007,0.,1.))
        self.wide_gain=pressure*blend
        TUNE["dx"]+=shift*blend
    self.xspan=spec.get("xspan")
    shape_key="flat" if thin else "tiny"
    if not thin and widths.max() >= 1.6*max(h,widths.min()):
        shape_key="elongated"
    fit=OPTIONS["flat"]["upright"].get(shape_key)
    self.upright=fit is not None
    if self.upright:
        TUNE.update(dx=fit[0],dy=fit[1],dz=fit[2],squeeze=fit[3])
    self.pad_weight=spec.get("pads",0.)
    self.follow_lift=spec.get("lift",False)
Controller.configure=configure

"""Search along the measured short axis and rank the two low contact patches."""


def floor_yaws(phi, xy, mode):
    ordinary = phi + np.arange(8) * (np.pi / 8)
    if mode not in ("edges","seat","align","support"):
        return ordinary
    angles = np.arange(90) * (np.pi / 90)
    widths = np.ptp(xy @ np.stack((np.cos(angles), np.sin(angles))), axis=0)
    axis = angles[np.argmin(widths)]
    fine = axis + np.deg2rad(np.array([0.,-4.,4.,-9.,9.]))
    return np.r_[ordinary, fine]


def floor_section(x, y, z, mid, width, mode):
    z = z - z.min()
    # The fingertips occupy a wider strip than the center slice used for scoring.
    near = np.abs(y)<0.0085
    low = near & (z>0.0007) & (z<0.0083)
    if low.sum()<20 or width<0.006:
        return 0.030,mid,width
    lower, upper = np.quantile(x[low], [0.012,0.988])
    spread=upper-lower
    if spread<0.68*width:
        return 0.028,mid,width
    loss=0.0
    sites=[]
    for sign,edge in ((-1,lower),(1,upper)):
        dist=sign*(x-edge)
        patch=low & (dist>=-0.00145)
        if patch.sum()<5:
            return 0.020,mid,width
        sites.append(np.median(y[patch]))
        loss+=max(0.,0.0035-np.ptp(z[patch]))
        loss+=0.6*max(0.,0.006-np.ptp(y[patch]))
        loss+=1.5*max(0.,np.quantile(dist[near],0.99)-0.0016)
    loss+=1.8*max(0.,abs(sites[0]-sites[1])-0.0008)
    loss+=1.4*max(0.,np.ptp(x)-spread-0.004)
    loss+=4.0*max(0.,spread-0.041)
    if mode=="support":
        return min(0.032,loss),mid,width
    return (min(0.032,loss),mid+np.clip((lower+upper)*0.5-mid,-0.001,0.001),
            width+np.clip(spread-width,-0.0012,0.0012))


def follow_breakaway(c,t,points,palm,target,squeeze):
    if t<c.grip:
        return
    center=points.mean(0,dtype=float)
    if t==c.grip:
        c.cloud_at_grip=center
        c.palm_at_grip=palm[2]
        c.extra_mm=0.
        return
    rise=1000.*(center[2]-c.cloud_at_grip[2])
    lift=1000.*(palm[2]-c.palm_at_grip)
    drift=1000.*np.linalg.norm(center[:2]-c.cloud_at_grip[:2])
    if 0.65<lift<10. and drift<4. and rise<0.72*lift:
        c.extra_mm=max(c.extra_mm,min(2.25,1.15*(lift-rise-0.25)))
    if c.extra_mm>0.:
        target[7:]=grip_at(c,t,min(3.,max(squeeze+getattr(c,"extra",0.),c.extra_mm)))

"""Cloud-only correction during final closure and the first millimetres of rise."""


def stabilize_pinch(c, k, obj, palm, jac, target, squeeze):
    mode = c.stabilize
    if not mode or k < c.start:
        return
    center = obj.mean(0, dtype=float)
    shift = 1000. * (center - c.ref)
    drift = np.linalg.norm(shift[:2])
    if k == c.start:
        c.anchor = shift.copy()
        c.prev_shift = shift.copy()
        c.follow_xy = np.zeros(2)
        c.recover = 0.
        c.delay = 0
    if mode in ("track", "both"):
        # Follow the new drift after the native correction and ease out smoothly.
        if k <= c.start + 24:
            c.anchor = shift.copy()
        delta = shift[:2] - c.anchor[:2]
        magnitude = np.linalg.norm(delta)
        gate = smooth((k-c.start-24)/10.) * smooth((c.grip+38-k)/50.)
        aim = delta * min(1., 2.8/max(magnitude, 0.01)) * gate
        c.follow_xy += 0.28 * (aim - c.follow_xy)
        if gate > 0. or np.linalg.norm(c.follow_xy) > 0.01:
            offset = np.r_[c.follow_xy * c.follow_gain * 0.001, np.zeros(4)]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.002*np.eye(6), offset)
            target[:7] += np.clip(dq, -0.016, 0.016)
        if c.start+24 < k < c.grip and drift > 0.65:
            radial = (shift[:2]-c.prev_shift[:2]) @ shift[:2] / drift
            ease = min(1.25, 2.8*max(0.,radial-0.04))*smooth((c.grip-k)/14.)
            if ease > 0.:
                target[7:] = grip_at(c,k,np.clip(squeeze+getattr(c,"extra",0.)-ease,-3.,3.))
        c.prev_shift = shift.copy()
    if mode not in ("settle", "both") or k < c.grip:
        return
    if k == c.grip:
        c.pick_xyz = center
        c.pick_z = palm[2]
        return
    rise = 1000.*(center[2]-c.pick_xyz[2])
    hand = 1000.*(palm[2]-c.pick_z)
    lag = hand-rise
    slide = 1000.*np.linalg.norm(center[:2]-c.pick_xyz[:2])
    if 0.6 < hand < 8. and slide < 3.5 and lag > 0.45 and rise < 0.78*hand:
        c.recover = max(c.recover, min(c.catch_gain, 1.3*(lag-0.35)))
        if lag > 0.8 and c.delay < 6 and k < c.grip+38:
            c.delay += 1
    if c.recover > 0.:
        # Retain any stronger pre-existing visual correction.
        boost = max(c.recover, getattr(c,"catch",0.))
        pressure = max(getattr(c,"extra_mm",0.),squeeze+getattr(c,"extra",0.)+boost)
        target[7:] = grip_at(c,k,np.clip(pressure,-3.,3.))
    if c.delay:
        age = k - c.grip - LIFT_PROFILE["settle"] - c.pause
        def position(a):
            step = min(90.,max(0.,a))
            if LIFT_PROFILE["slow"]:
                step = min(90.,0.5*min(16.,max(0.,a))+max(0.,a-16.))
            left = int(step)
            i = c.grip + left
            return c.cmd[i,:7]+(step-left)*(c.cmd[i+1,:7]-c.cmd[i,:7])
        target[:7] += position(age-c.delay)-position(age)

"""Hand-specific compact-object corrections from the object surface and closure phase."""


def compact_gap(c, phase):
    start, end = c.gap_open, c.gap_closed
    span = start - end
    if span < 7. or phase <= 0. or phase >= 1.:
        return start + (end-start)*phase
    contact = np.clip((start-1000.*c.info[0])/span,0.42,0.80)
    # Move quickly through empty space, then slow down around first contact.
    knot = contact-0.10
    t = phase-knot
    if t < 0.:
        a = phase/knot
        b = 1.-a
        delta = 0.10*a+(1.-c.soft)*knot*a*b
    else:
        a = t/(1.-knot)
        b = 1.-a
        delta = 0.10*b-(1.-c.soft)*(1.-knot)*a*b
    return start-span*np.clip(phase+delta,0.,1.)


def compact_center(x,y,z,mid,width,gain):
    # Estimate where rounded pads meet the lower sides of a compact object.
    h=z-z.min()
    near=(np.abs(y)<0.0065)&(h>0.0008)&(h<0.0075)
    if near.sum()<28:
        return mid,width
    u=x[near]
    setback=0.5*y[near]**2/0.012
    left=np.partition(u+setback,2)[2]
    right=np.partition(u-setback,-3)[-3]
    span=right-left
    if span<0.70*width or span>1.2*width:
        return mid,width
    shift=np.clip(0.5*(left+right)-mid,-0.001,0.001)
    inset=np.clip(width-span,0.,0.0015)
    return mid+gain*shift,width-gain*inset

"""Straighten lift after the last visual correction, preserving both IK endpoints."""


def vertical_path(c):
    if not c.vertical:
        return
    mix,tempo = c.vertical
    q=c.cmd[c.grip:c.high+1,:7]
    arm=c.arm
    endpoints,rot,_,_=arm.fk(q[[0,-1]])
    t=np.linspace(0.,1.,len(q))[:,None]
    u=(1.-tempo)*smooth(t)+tempo*(t**3*(10.-15.*t+6.*t*t))
    path=endpoints[0]+u*(endpoints[1]-endpoints[0])
    orientation=np.broadcast_to(rot[0],(len(q),3,3))
    fit=arm.ik(q.copy(),path,orientation,10)
    fit[[0,-1]]=q[[0,-1]]
    err,_=arm.check(fit,path,orientation)
    if not np.isfinite(fit).all() or err.max()>0.001:
        return
    blend=q+mix*(fit-q)
    blend[[0,-1]]=q[[0,-1]]
    if np.max(np.abs(np.diff(blend,axis=0)))>0.045:
        return
    pos,_,_,joints=arm.fk(blend)
    if (joints[:,5,2].min()<c.floor+0.102 or joints[:,6,2].min()<c.floor+0.060
            or np.diff(pos[:,2]).min() < -0.0001):
        return
    q[:]=blend

"""Use curved fingertip footprints to rank XHand 3Cam grasp sections."""


def xspan_section(x,y,z,mid,width,options):
    balance,reach,offset=options
    above=z-z.min()
    band=(above>.0007)&(above<.009)&(np.abs(y)<.009)
    if band.sum()<18:
        return .014*balance,mid
    u=x[band]
    v=y[band]
    sides=[]
    loss=0.
    for sign in (-1.,1.):
        face=sign*u-v*v/.021
        edge=np.partition(face,-3)[-3]
        weights=np.clip(1.+(face-edge)/.0016,0.,1.)
        center=weights@v/weights.sum()
        sides.append(center)
        loss+=max(0.,abs(center)-.001)
    loss+=2.*abs(sides[0]-sides[1])
    # Avoid pinching an isolated protrusion or starting near maximum aperture.
    cost=balance*min(.012,loss)
    cost+=reach*(2.2*max(0.,.018-width)+2.0*max(0.,width-.034))
    return cost,mid+.001*offset

UPRIGHT_PAD=np.array([[1.1705735590823827, 0.6761082170800534, 0.005000000000000001, -0.0792407055525162, 1.386033644532624, 0.005000000000000001], [1.1702744783720838, 0.6520242437873206, 0.005000000000000001, -0.08639835833363418, 1.364687786755401, 0.005000000000000149], [1.1706149256121596, 0.6280548942261929, 0.005000000000000001, -0.09294001878083105, 1.3432055092261694, 0.005000000000221279], [1.1715098314853374, 0.6041113246383065, 0.005000000000000159, -0.10001892976432758, 1.3215266861590371, 0.005000000007327025], [1.1729460646904821, 0.5802553215450847, 0.005000000000000001, -0.10648851532739395, 1.2997686547402894, 0.0050000000000192625], [1.174846669957526, 0.5565155493787932, 0.005000000000000005, -0.10839773649819688, 1.260221490361429, 0.039087041226187225], [1.1771586189555718, 0.532911992940268, 0.005000000000000001, -0.10459433100594631, 1.209605331747508, 0.09510645110138648], [1.184731045010204, 0.4751504671195421, 0.07111559704350219, -0.09917911966526406, 1.1646045380177528, 0.14084581988164444], [1.1934094432392146, 0.42088649251386606, 0.13099484549046714, -0.09286276864227952, 1.1235237341614244, 0.17932013328759594], [1.2024646540820398, 0.37164500943873374, 0.1814247112958837, -0.08601915092374472, 1.0854251990906518, 0.2122008733309506], [1.2117455499836234, 0.32620860857272155, 0.22460188146169416, -0.07887914025099863, 1.0497426167825223, 0.24049752077495617]])

def pinch_joints(self, gap_mm):
    if not self.upright:
        return pads(gap_mm)
    u=max(0.,min(10.,gap_mm*.2))
    i=min(9,int(u))
    q=UPRIGHT_PAD[i]+(u-i)*(UPRIGHT_PAD[i+1]-UPRIGHT_PAD[i])
    return np.r_[q,[0.18,0.32]*3]

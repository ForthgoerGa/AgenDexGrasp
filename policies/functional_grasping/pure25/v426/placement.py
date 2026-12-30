"""A palm-frame pad model for placing one unused finger after liftoff."""

import numpy as np
from scipy.spatial.transform import Rotation


class Pad:
    """Kinematics of one calibrated digit, with a translational Jacobian."""

    def __init__(self, calibration, chain, zero_pad):
        nodes = calibration["nodes"]
        k = next(i for i, node in enumerate(nodes) if node[2] == int(chain[-1]))
        path = []
        while k >= 0:
            parent, origin, index, axis, _ = nodes[k]
            if parent >= 0:
                path.append((origin, index, axis))
            k = parent
        R = calibration["palm"][:3, :3].T @ nodes[0][1][:3, :3]
        p = np.zeros(3)
        positions, axes, joints = [], [], []
        for origin, index, axis in reversed(path):
            p = p + R @ origin[:3, 3]
            R = R @ origin[:3, :3]
            if index is not None:
                positions.append(p)
                joints.append(index)
                axes.append(R @ axis)
        self.joints = np.asarray(joints, dtype=int)
        if not set(chain).issubset(self.joints):
            raise ValueError("finger chain changed")
        self.centers = np.asarray(positions)
        self.directions = np.asarray(axes)
        self.pad = zero_pad

    def at(self, angles):
        # Product of revolute joint transforms about zero-pose centres.
        rotations = Rotation.from_rotvec(self.directions * angles[:, None]).as_matrix()
        p, r = np.zeros(3), np.eye(3)
        origin, axis = [], []
        for q, center, direction in zip(rotations, self.centers, self.directions):
            origin.append(p + r @ center)
            axis.append(r @ direction)
            p = p + r @ (center - q @ center)
            r = r @ q
        pad = p + r @ self.pad
        return pad, np.cross(axis, pad - origin)

    def solve(self, pose, target, limits):
        q = pose.copy()
        for _ in range(5):
            pad, jac = self.at(q)
            error = target - pad
            if error @ error < 0.001**2:
                break
            dq = jac @ np.linalg.solve(jac.T @ jac + 0.00014 * np.eye(3), error)
            q = np.clip(q + np.clip(dq, -0.19, 0.19), *limits)
        return q, self.at(q)[0]


class Landing:
    """Place a pad on the lower part of the same assigned cross-section.

    No mesh, contact labels or object state are passed to this model. It fits
    a local pad target only once, after a confirmed rise of the XYZ surface.
    """

    def __init__(self, calibration):
        self.chains = np.asarray(calibration["flex"])
        pads = calibration["pad_fk"](np.zeros(calibration["limits"].shape[1]))
        self.digits = [Pad(calibration, g, p) for g, p in zip(self.chains, pads[1:])]

    def plan(self, driver, angles, pc, lead, depth):
        q = angles[7:]
        x, r, *_ = driver.c.arm.fk(angles[:7])
        x, r = x[0], r[0]
        axis = driver.axis
        along = pc @ axis
        lo, hi = along.min() + np.ptp(along) * np.asarray(driver.interval)
        lo, hi = lo + 0.007, hi - 0.007
        if hi - lo < 0.015:
            return None
        pads = x + driver.c.hand["pad_fk"](q) @ r.T
        side = pads[lead + 1] - pads[0]
        side = side - (side @ axis) * axis
        if np.linalg.norm(side) < 0.01:
            return None
        side /= np.linalg.norm(side)
        down = np.cross(axis, side)
        if down[2] > 0.0:
            down = -down
        candidates = []
        for k, digit in enumerate(self.digits):
            if (driver.pinch and k >= 2) or k == lead or abs(k - lead) > 2:
                continue
            if driver.active[k] and driver.baseload[k] > 0.013:
                continue
            g = self.chains[k]
            trial = q.copy()
            trial[g] = q[self.chains[lead]]
            trial = np.clip(trial, *driver.limits)
            seed = trial[digit.joints]
            ref = x + r @ digit.at(seed)[0]
            s = ref @ axis
            u = float(np.clip(s, lo, hi))
            if abs(s - u) > 0.014 or abs(u - pads[lead + 1] @ axis) < 0.011:
                continue
            patch = pc[np.abs(along - u) < 0.009]
            if len(patch) < 18:
                continue
            h, w = patch @ down, patch @ side
            width = np.ptp(w)
            high = h.min() + depth * np.ptp(h)
            region = w >= w.min() + 0.64 * width
            if region.sum() < 6:
                continue
            target = u * axis + (np.median(w[region]) + 0.002) * side + high * down
            dist = np.linalg.norm(ref - target)
            if dist > 0.048:
                continue
            candidates.append((dist + 0.002 * abs(k - lead), k, seed, target))

        if not candidates:
            return None
        _, k, seed, target = min(candidates, key=lambda t: t[0])
        digit, g = self.digits[k], self.chains[k]
        jj = digit.joints
        lower, upper = driver.limits[:, jj].copy()
        for i, j in enumerate(jj):
            window = 0.59 if j in g else 0.16
            lower[i] = max(lower[i], seed[i] - window)
            upper[i] = min(upper[i], seed[i] + window)
        new, pad = digit.solve(seed, r.T @ (target - x), (lower, upper))
        predicted = x + r @ pad
        if np.linalg.norm(predicted - target) > 0.014 or not lo <= predicted @ axis <= hi:
            return None
        # Move only one adjacent digit. Stop free movement at the tracking
        # limit in Staged.step so an earlier obstacle does not get pushed.
        ref = q.copy()
        ref[jj] = new
        ref[g] += np.linspace(0.070, 0.025, len(g))
        diff = np.clip(ref, *driver.limits) - q
        if diff[g].sum() < 0.035 or np.min(diff[jj]) < -0.59 or np.max(diff[jj]) > 1.74:
            return None
        return k, diff

"""Use hand collision surfaces to approach the table while closing.

Follow a smooth upper envelope of the necessary rise across the open hand,
close to the nominal approach with the original target digit trajectories.
No live contact sensing is required.
"""

from copy import copy
import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.spatial.transform import Rotation
from v424.motion import smooth
from v426.staged import Staged
from .seat import Shift


def profile(spec, c, reference, ticks):
    q = reference[ticks]
    pos, orient, *_ = c.arm.fk(q[:, :7])
    inv = np.linalg.inv(c.hand["palm"])
    base = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    base[:, :3, :3] = orient
    base[:, :3, 3] = pos
    base = base @ inv
    heights = []
    matrices = []
    for n, (parent, joint, idx, axis, v) in enumerate(spec["nodes"]):
        transform = (base if parent < 0 else matrices[parent]) @ joint
        if idx is not None:
            spin = Rotation.from_rotvec(q[:, 7 + idx, None] * axis).as_matrix()
            transform[:, :3, :3] = transform[:, :3, :3] @ spin
        matrices.append(transform)
        if v is not None:
            heights.append((transform[:, 2, :3] @ v.T).min(axis=1) + transform[:, 2, 3])
    return np.min(heights, axis=0)


def slope(body, spec, *, commands=None, raise_mm=1.2, settle=0.0, gain=1.0, late=0.75):
    c = body.c
    source = body.cmd.copy()
    if commands is not None:
        source[: len(commands)] = commands
    if isinstance(body.body, Shift):
        source[:, :7] += body.body.arm
        source[:, 7:] = np.clip(source[:, 7:] + body.body.fingers, *body.limits)
    cfg = body.motion
    if cfg.finger >= 0 and cfg.delay > 0 and not cfg.unload:
        group = body.indices[cfg.finger]
        mag = -cfg.delay * smooth((np.arange(len(source)) - cfg.delay_at) / cfg.block_ticks)[:, None]
        source[:, 7 + group] += mag * np.linspace(1.0, 0.5, len(group))
        source[:, 7:] = np.clip(source[:, 7:], *body.limits)
    start = int(c.start)
    grip = int(c.grip)
    ticks = np.arange(max(114, start - 51), grip + 1, 2)
    z = 1000.0 * profile(spec, c, source, ticks)
    # Include a few future ticks in the peak value to clear the table even
    # when the arm and fingertips have different actuator delays.
    correction = np.clip(raise_mm - z, 0.0, 30.0)
    curve = gaussian_filter1d(maximum_filter1d(correction, 7), 2.5)
    t = np.arange(len(body.cmd))
    d = np.interp(t, ticks, curve)
    d *= smooth((t - start + 55.0) / 35.0)
    d = d * gain * (1.0 - (1.0 - late) * smooth((t - start - 27.0) / 38.0))
    d += settle * smooth((t - start + 6.0) / 37.0)
    return d


def compensate(body, spec, *, commands=None, raise_mm=1.2, settle=0.0, gain=1.0, late=0.75):
    if not isinstance(body, Staged):
        return None
    c = body.c
    offset = slope(body, spec, commands=commands, raise_mm=raise_mm, settle=settle, gain=gain, late=late)
    if np.max(abs(offset)) < 0.3:
        return None
    sample = c.cmd[[c.grip, c.high], :7].copy()
    if isinstance(body.body, Shift):
        sample += body.body.arm[[c.grip, c.high]]
    pos, rot, *_ = c.arm.fk(sample)
    move = pos + np.array([0.0, 0.0, 0.016])
    along = c.arm.ik(sample, move, rot, 19)
    if (
        not np.isfinite(along).all()
        or abs(along - sample).max() > 0.38
        or c.arm.check(along, move, rot)[0].max() > 0.001
    ):
        return None
    phase = smooth((np.arange(len(offset)) - c.grip) / max(1, c.high - c.grip))[:, None]
    delta = (along - sample) / 16.0
    arm = offset[:, None] * ((1.0 - phase) * delta[0] + phase * delta[1])
    planned = c.cmd[:, :7] + arm
    if isinstance(body.body, Shift):
        planned += body.body.arm
    if np.any(planned < c.arm.lo) or np.any(planned > c.arm.hi):
        return None
    if np.max(np.abs(np.diff(arm, axis=0))) > 0.036:
        return None
    sweep = c.arm.fk(planned[108 : c.high + 1 : 3])[3]
    if np.min(sweep[:, -2, 2]) < c.floor + 0.102 or np.min(sweep[:, -1, 2]) < c.floor + 0.06:
        return None
    result = copy(body)
    result.body = Shift(body.body, arm, np.zeros_like(c.cmd[:, 7:]))
    return result

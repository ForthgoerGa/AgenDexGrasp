"""Bounded XHand finger adjustments from measured motion and segmented XYZ samples."""

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import arm_hand_chain_from_embodiment, default_xarm7_xhand_chain, forward_kinematics

from .cloud_policy import CloudFrame


_FLEXION = np.array([1, 2, 4, 5, 6, 7, 8, 9, 10, 11])


def _clearance_gain(frame: CloudFrame) -> float:
    target = frame.targets_m[0]
    lower, upper = target.min(axis=0), target.max(axis=0)
    obstacles = frame.environment_m[frame.environment_m[:, 2] > lower[2] + .003]
    if not len(obstacles):
        return 1.
    gap_m = np.maximum(lower - obstacles, obstacles - upper).max(axis=1).min()
    return float(np.clip(gap_m / .025, .25, 1.))


class HandFeedback:
    """Use one instance per attempt with XHand joints in the shared motion planner's order."""

    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        if len(bodies) != (2 if task == "T6" else 1) or any(body.hand_dof != 12 for body in bodies):
            raise ValueError("unexpected XHand layout")
        self._confined = task in ("T3", "T7_in_box", "T7_in_cabinet")
        self._arms = []
        flexion = []
        offset = 0
        for body in bodies:
            if body.kinematic_joints:
                chain = arm_hand_chain_from_embodiment(body)
            elif body.arm_dof == 7:
                chain = default_xarm7_xhand_chain("left" if body.side == "left" else "right")
            else:
                raise ValueError("expected XArm7 or explicit arm kinematics")
            first = offset + body.arm_dof
            self._arms.append((chain, body.base_pose_world, slice(offset, first)))
            flexion.append(first + _FLEXION)
            offset = first + body.hand_dof
        self._indices = np.stack(flexion)
        self._limits_rad = np.array([lim for body in bodies for lim in body.joint_limits_rad])
        self._extra_rad = np.zeros(self._indices.shape)
        self._up: np.ndarray | None = None
        self._peak_m: np.ndarray | None = None

    def _drop_m(self, frame: CloudFrame, closing: bool) -> float:
        palms = [forward_kinematics(chain, frame.q_rad[arm], base) for chain, base, arm in self._arms]
        if closing or self._up is None:
            self._up = np.stack([rotation[2] for _, rotation in palms])
        heights = []
        for (position, rotation), up in zip(palms, self._up, strict=True):
            # INVARIANT: A rigidly carried surface has constant projections on an axis fixed in the palm.
            axis = rotation @ up
            levels = [np.median((points - position) @ axis) for points in frame.targets_m]
            heights.append(sorted(levels))
        current_m = np.array(heights)
        if closing or self._peak_m is None:
            self._peak_m = current_m
        self._peak_m = np.maximum(self._peak_m, current_m)
        return float(np.max(self._peak_m - current_m))

    def adjust(self, frame: CloudFrame, nominal_rad: np.ndarray, phase: str) -> np.ndarray:
        row = np.array(nominal_rad, dtype=float, copy=True)
        if phase not in ("close", "lift", "hold"):
            self._up = self._peak_m = None
            self._extra_rad.fill(0.)
            return row

        drop_m = self._drop_m(frame, phase == "close")
        slip = np.clip((drop_m - .002) / .008, 0., 1.)
        clearance = _clearance_gain(frame) if self._confined else 1.
        flexion = row[self._indices]
        progress = np.clip(flexion[:, 1::2].mean(axis=1, keepdims=True) / .65, 0., 1.)
        lag_rad = flexion - frame.q_rad[self._indices]
        tracking = np.clip((.16 - lag_rad) / .12, 0., 1.)
        desired_rad = progress * tracking * clearance * (.025 + .095 * slip)
        desired_rad[:, ::2] *= .45
        self._extra_rad += np.clip(desired_rad - self._extra_rad, -.002, .005)
        row[self._indices] += self._extra_rad
        return np.clip(row, *self._limits_rad.T)

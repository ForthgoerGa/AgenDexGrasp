"""Wuji distal flexion feedback at 120 Hz from segmented surface clouds and joint encoders."""

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import kinematic_tree_from_embodiment

from ._motion import _finger_paths
from .cloud_policy import CloudFrame


def _scene(frame: CloudFrame) -> tuple[np.ndarray, float]:
    centers_m = []
    clearance_m = .035
    for target_m in frame.targets_m:
        low_m, high_m = np.quantile(target_m, (.02, .98), axis=0)
        centers_m.append((low_m + high_m) * .5)
        nearby_m = frame.environment_m[frame.environment_m[:, 2] > low_m[2] + .004]
        if len(nearby_m):
            delta_m = nearby_m - np.clip(nearby_m, low_m, high_m)
            clearance_m = min(clearance_m, float(np.sqrt(np.min(np.einsum("ij,ij->i", delta_m, delta_m)))))
    return np.asarray(centers_m), clearance_m


class _Hand:
    def __init__(self, body: EmbodimentPublicSpec, start: int) -> None:
        self.body = body
        self.joints = slice(start, start + body.arm_dof + body.hand_dof)
        self.fingers = slice(start + body.arm_dof, self.joints.stop)
        self.tree = kinematic_tree_from_embodiment(body) if body.kinematic_joints else None
        if self.tree is not None:
            self.order = [body.joint_names.index(name) for name in self.tree.active_joint_names]
        self.distal = np.ones(body.hand_dof, dtype=bool)
        if self.tree is not None and body.fingertip_links:
            self.distal.fill(False)
            for path in _finger_paths(body):
                self.distal[list(path[-2:])] = True

    def palm_height_m(self, q_rad: np.ndarray) -> float:
        if self.tree is None:
            return 0.
        frames = self.tree.link_transforms(q_rad[self.joints][self.order], self.body.base_pose_world)
        return float(frames[self.body.palm_link][2, 3])


class HandFeedback:
    """Track relative lift and pair separation while preserving planned arm commands."""

    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        self._pair = task == "T5"
        self._lo, self._hi = np.asarray([lim for b in bodies for lim in b.joint_limits_rad], dtype=float).T
        self._hands: list[_Hand] = []
        self._distal = np.zeros(len(self._lo), dtype=bool)
        start = 0
        for body in bodies:
            hand = _Hand(body, start)
            self._hands.append(hand)
            self._distal[hand.fingers] = hand.distal
            start = hand.joints.stop
        asymmetry = self._hi + self._lo
        self._flex = np.where(np.abs(asymmetry) > .25 * (self._hi - self._lo), np.sign(asymmetry), 0.)
        self._trim_rad = np.zeros_like(self._lo)
        self._open_rad: np.ndarray | None = None
        self._peak_m: np.ndarray | None = None
        self._span_m = 0.

    def _slip_m(self, centers_m: np.ndarray, frame: CloudFrame, closing: bool) -> float:
        palm_m = np.mean([hand.palm_height_m(frame.q_rad) for hand in self._hands])
        height_m = np.sort(centers_m[:, 2] - palm_m)
        span_m = float(np.linalg.norm(centers_m[0] - centers_m[1])) if self._pair else 0.
        if closing or self._peak_m is None:
            self._peak_m = height_m
            self._span_m = span_m
        self._peak_m = np.maximum(self._peak_m, height_m)
        return max(float(np.max(self._peak_m - height_m)), span_m - self._span_m)

    def adjust(self, frame: CloudFrame, nominal_rad: np.ndarray, phase: str) -> np.ndarray:
        nominal = np.asarray(nominal_rad, dtype=float)
        if nominal.shape != self._lo.shape or not np.isfinite(nominal).all():
            raise ValueError("expected one finite nominal position per joint")
        if phase not in ("close", "lift", "hold"):
            self._open_rad = nominal.copy()
            self._trim_rad.fill(0.)
            self._peak_m = None
            return np.clip(nominal, self._lo, self._hi)

        centers_m, clearance_m = _scene(frame)
        slip_m = self._slip_m(centers_m, frame, phase == "close")
        if self._open_rad is None:
            self._open_rad = frame.q_rad.copy()
        travel = nominal - self._open_rad
        direction = np.where(np.abs(travel) > .04, np.sign(travel), self._flex) * self._distal

        lag_rad = direction * (nominal - frame.q_rad)
        tracking = np.clip((.13 - lag_rad) / .10, 0., 1.)
        clearance = .3 + .7 * np.clip(clearance_m / .035, 0., 1.)
        tightening_rad = .015 + .055 * np.clip((slip_m - .003) / .012, 0., 1.)
        requested = direction * tracking * clearance * tightening_rad
        self._trim_rad += np.clip(requested - self._trim_rad, -.003, .003)
        return np.clip(nominal + self._trim_rad, self._lo, self._hi)

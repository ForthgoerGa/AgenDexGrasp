"""Bounded Shadow finger feedback for one segmented cloud attempt."""

import numpy as np

from dg_contracts import EmbodimentPublicSpec
from dg_primitives import kinematic_tree_from_embodiment

from .cloud_policy import CloudFrame


_CURL = {f"{digit}J{joint}": weight for digit in ("FF", "MF", "RF", "LF")
         for joint, weight in ((1, .85), (2, 1.), (3, .45))}
_CURL.update(THJ1=.8, THJ2=.55)


class _Palm:
    def __init__(self, body: EmbodimentPublicSpec, start: int) -> None:
        self.body = body
        self.tree = kinematic_tree_from_embodiment(body) if body.kinematic_joints else None
        if self.tree is not None:
            self.order = [start + body.joint_names.index(name) for name in self.tree.active_joint_names]
        self.reference_m: np.ndarray | None = None

    def slip_m(self, centers_m: np.ndarray, q_rad: np.ndarray, closing: bool) -> float:
        if self.tree is None:
            heights_m = np.sort(centers_m[:, 2])
            if closing or self.reference_m is None:
                self.reference_m = heights_m
            self.reference_m = np.maximum(self.reference_m, heights_m)
            return float(np.max(self.reference_m - heights_m))

        frames = self.tree.link_transforms(q_rad[self.order], self.body.base_pose_world)
        palm = frames[self.body.palm_link]
        rotation = palm[:3, :3]
        local_m = (centers_m - palm[:3, 3]) @ rotation
        if closing or self.reference_m is None:
            self.reference_m = local_m
            return 0.

        # INVARIANT: Rigid transport keeps each center fixed in palm coordinates, including during wrist rotation.
        delta_m = self.reference_m - local_m
        if len(local_m) == 2:
            swapped_m = self.reference_m - local_m[::-1]
            if np.sum(swapped_m ** 2) < np.sum(delta_m ** 2):
                delta_m = swapped_m
        world_m = delta_m @ rotation.T
        return max(float(world_m[:, 2].max()), .5 * float(np.linalg.norm(world_m[:, :2], axis=1).max()))


def _clearance_gain(bounds_m: np.ndarray, environment_m: np.ndarray, margin_m: float) -> float:
    lo, hi = bounds_m
    band = (environment_m[:, 2] > lo[2] + .003) & (environment_m[:, 2] < hi[2] + margin_m)
    xy_m = environment_m[band, :2]
    if not len(xy_m):
        return 1.
    gap_m = np.maximum(lo[:2] - xy_m, xy_m - hi[:2]).max(axis=1).min()
    return float(np.clip(gap_m / margin_m, .25, 1.))


class HandFeedback:
    """Adjust curl only, retaining the nominal arm, spread and thumb opposition."""

    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...]) -> None:
        self._margin_m = .026 if task in ("T7_in_box", "T7_in_cabinet") else .018
        self._palms: list[_Palm] = []
        weights = []
        for body in bodies:
            self._palms.append(_Palm(body, len(weights)))
            weights.extend([0.] * body.arm_dof)
            weights.extend(_CURL.get(name[-4:], 0.) for name in body.joint_names[body.arm_dof:])
        self._indices = np.flatnonzero(weights)
        self._weights = np.asarray(weights)[self._indices]
        limits_rad = np.asarray([limit for body in bodies for limit in body.joint_limits_rad])
        self._lower_rad, self._upper_rad = limits_rad[self._indices].T
        self._bias_rad = np.zeros_like(self._weights)

    def adjust(self, frame: CloudFrame, nominal_rad: np.ndarray, phase: str) -> np.ndarray:
        command_rad = np.array(nominal_rad, dtype=float, copy=True)
        if phase not in ("close", "lift", "hold"):
            self._bias_rad.fill(0.)
            for palm in self._palms:
                palm.reference_m = None
            return command_rad

        sorted_m = [np.sort(points, axis=0) for points in frame.targets_m]
        centers_m = np.array([points.mean(axis=0, dtype=float) for points in sorted_m])
        bounds_m = [points[[len(points) // 50, -1 - len(points) // 50]] for points in sorted_m]
        slip_m = max(palm.slip_m(centers_m, frame.q_rad, phase == "close") for palm in self._palms)
        clearance = min(_clearance_gain(bounds, frame.environment_m, self._margin_m) for bounds in bounds_m)
        slip = np.clip((slip_m - .003) / .012, 0., 1.)

        nominal = command_rad[self._indices]
        lag_rad = np.maximum(nominal - frame.q_rad[self._indices], 0.)
        tracking = .1 / (.1 + lag_rad)
        preload_rad = .018 * np.clip(nominal / .5, 0., 1.)
        desired_rad = self._weights * tracking * clearance * (preload_rad + .09 * slip)
        self._bias_rad += np.clip(.2 * (desired_rad - self._bias_rad), -.006, .006)
        command_rad[self._indices] = np.clip(nominal + self._bias_rad, self._lower_rad, self._upper_rad)
        return command_rad

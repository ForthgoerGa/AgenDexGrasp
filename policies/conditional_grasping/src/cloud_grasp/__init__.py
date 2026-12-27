"""Offline grasp reference generation. No device or transport access."""

from collections.abc import Sequence

import numpy as np

from .direction import conditioned
from .policy import Controller, support_plane
from .profiles import program
from .robot import Robot, load_robot

__all__ = ["Attempt", "Robot", "load_robot"]


def _cloud(xyz_m: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(xyz_m)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 32
        or points.dtype.kind != "f"
        or not np.isfinite(points).all()
    ):
        raise ValueError(
            f"{name}: expected at least 32 finite floating-point XYZ rows in metres"
        )
    return points


class Attempt:
    """One ordered, four-second proposal. The adapter never drives hardware."""

    def __init__(
        self,
        robot: Robot,
        profile: str,
        joint_names: Sequence[str],
        *,
        cell: str | None = None,
        direction: Sequence[float] | None = None,
        near_only: bool = True,
        grasp_profiles: dict | None = None,
    ):
        self.robot = robot
        self.names = tuple(joint_names)
        if len(self.names) != len(robot.names) or set(self.names) != set(robot.names):
            raise ValueError("Joint names must match the URDF exactly once")
        self.order = np.array([self.names.index(name) for name in robot.names])
        self.inverse = np.argsort(self.order)
        if direction is not None and profile != "shared":
            raise ValueError("Direction requires the shared A077 base")
        cfg = (
            program(profile, cell)
            if direction is None
            else conditioned(cell, direction)
        )
        if direction is not None:
            cfg["near_only"] = near_only
        if grasp_profiles is not None:
            if direction is None:
                raise ValueError("Grasp profiles require a direction")
            self.grasp_profiles = grasp_profiles
            self.grasp_cell = cell
        self.controller = Controller(robot.spec, cfg)
        self.tick = 0

    def step(
        self,
        tick: int,
        object_xyz_m: np.ndarray,
        environment_xyz_m: np.ndarray,
        q_rad: np.ndarray,
    ) -> np.ndarray:
        """Return absolute positions in the supplied joint order. Any error ends this attempt."""
        if type(tick) is not int or self.tick != tick or not 0 <= tick <= 480:
            self.tick = -1
            raise ValueError(
                "Expected consecutive ticks 0 through 480. Create a fresh Attempt"
            )
        self.tick = -1
        points = _cloud(object_xyz_m, "object")
        environment = _cloud(environment_xyz_m, "environment")
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("Expected one finite position per joint")
        q = q[self.order]
        lo, hi = self.robot.limits
        excess = np.maximum(lo - q, q - hi)
        if excess.max() > 1e-6:
            j = int(excess.argmax())
            raise ValueError(
                f"Tick {tick}: {self.robot.names[j]} measured outside URDF limits by {excess[j]:.6g} rad"
            )
        if tick == 0:
            if hasattr(self, "grasp_profiles"):
                from .robust_search import from_cloud

                cfg = self.controller.original_cfg
                routed = from_cloud(
                    self.grasp_cell,
                    cfg["direction"],
                    self.grasp_profiles,
                    self.robot.spec["base"],
                    points,
                )
                routed["near_only"] = cfg["near_only"]
                self.controller = Controller(self.robot.spec, routed)
            if abs(q[len(self.robot.spec["home"]) :]).max() > 1e-3:
                raise ValueError(
                    "The planner assumes a zero finger start. Check joint mapping and initial posture"
                )
            centre = points.mean(0, dtype=float)
            local = (np.abs(environment[:, :2] - centre[:2]) < 0.18).all(1)
            if local.sum() < 32:
                raise ValueError("Insufficient local support points near the target")
            floor = support_plane(environment[local, 2], points[:, 2])
            if np.ptp(points, axis=0).min() <= 0 or points[:, 2].max() - floor < 0.025:
                raise ValueError("Degenerate target or height below 25 mm")
        target = self.controller.step(tick, points, environment, q)
        if not self.controller.ok:
            raise RuntimeError("No feasible grasp. Discard attempt")
        if not np.isfinite(target).all() or np.any(
            (target < lo - 1e-9) | (target > hi + 1e-9)
        ):
            raise RuntimeError("Invalid joint reference. Discard attempt")
        self.tick = tick + 1
        return target[self.inverse]

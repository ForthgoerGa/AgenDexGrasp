"""Policy-side input checks and ordered replay of world-frame segmented surface clouds."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dg_contracts import EmbodimentPublicSpec


_TICK_LIMITS = {"T1": 480, "T3": 3600, "T5": 3600, "T6": 1320, "T7_in_box": 3600, "T7_in_cabinet": 3600}


def _matrix(points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points)
    if (xyz.dtype.kind != "f" or xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 32
            or not np.isfinite(xyz).all()):
        raise ValueError("expected at least 32 finite floating XYZ triples in metres")
    xyz = np.array(xyz, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates outside float32 range")
    xyz.setflags(write=False)
    return xyz


@dataclass(frozen=True, slots=True)
class CloudFrame:
    tick: int
    targets_m: tuple[np.ndarray, ...]
    environment_m: np.ndarray
    q_rad: np.ndarray


class CloudAttempt:
    """Call one controller per episode. No sensor dictionary or simulation state passes this boundary."""

    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...],
                 controller: Callable[[CloudFrame], np.ndarray], *, simulated: bool = False,
                 max_ticks: int = 480) -> None:
        if task not in _TICK_LIMITS:
            raise ValueError("unsupported cloud task")
        if type(max_ticks) is not int or max_ticks not in (480, _TICK_LIMITS[task]):
            raise ValueError("expected 480 ticks or the task's full cloud budget")
        if len(bodies) != (2 if task == "T6" else 1) or len({b.side for b in bodies}) != len(bodies):
            raise ValueError("unexpected robot count or duplicate sides")
        self._limits = np.array([lim for b in bodies for lim in b.joint_limits_rad], dtype=float)
        if (self._limits.shape != (sum(b.arm_dof + b.hand_dof for b in bodies), 2)
                or not np.isfinite(self._limits).all() or np.any(self._limits[:, 0] > self._limits[:, 1])):
            raise ValueError("invalid joint layout")
        self._simulated = simulated
        self._controller = controller
        self._pair = task == "T5"
        self._tick = 0
        self._max_ticks = max_ticks
        self._finished = False

    @property
    def finished(self) -> bool:
        """The last observation was terminal. Its reference must not be submitted."""
        return self._finished

    def _joints(self, values: np.ndarray, *, measured: bool = False) -> np.ndarray:
        q = np.array(values, dtype=float, copy=True)
        lo, hi = self._limits.T
        tolerance_rad = .005 if measured and self._simulated else 1e-6
        if (q.shape != lo.shape or not np.isfinite(q).all()
                or np.any(q < lo - tolerance_rad) or np.any(q > hi + tolerance_rad)):
            raise ValueError("invalid joint positions")
        return q

    def step(self, tick: int, object_xyz_m: np.ndarray | tuple[np.ndarray, ...],
             environment_xyz_m: np.ndarray, q_rad: np.ndarray) -> np.ndarray:
        expected, self._tick = self._tick, -1
        if self._finished or type(tick) is not int or tick != expected or not 0 <= tick <= self._max_ticks:
            raise ValueError(f"expected consecutive ticks 0 through {self._max_ticks} until finished")
        clouds = object_xyz_m if isinstance(object_xyz_m, tuple) else (object_xyz_m,)
        if len(clouds) != (2 if self._pair else 1):
            raise ValueError("expected one mask per target")
        targets = tuple(_matrix(p) for p in clouds)
        if any(np.min(np.ptp(p, axis=0)) <= 0.0 for p in targets):
            raise ValueError("degenerate target")
        q = self._joints(q_rad, measured=True)
        q.setflags(write=False)
        frame = CloudFrame(tick, targets, _matrix(environment_xyz_m), q)
        reference = np.clip(self._joints(self._controller(frame)), *self._limits.T)
        self._tick = tick + 1
        if tick == self._max_ticks:
            self._finished = True
        return reference

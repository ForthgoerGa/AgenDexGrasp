"""Offline bridge for a single Tiny06 hand selected on PYTHONPATH."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dg_contracts import ActionChunk, TaskId
from entries import grasp

ROOT = Path(__file__).resolve().parent
SOURCE = Path(grasp.__file__).resolve()
HAND = SOURCE.parent.parent.name
SNAPSHOT = json.loads((ROOT / "snapshot.json").read_text())
if HAND not in SNAPSHOT["policies"] or SOURCE != ROOT / HAND / "entries" / "grasp.py":
    raise ImportError("Select one frozen hand directory before any other entries package")
ROBOT = json.loads((ROOT / HAND / "robot.json").read_text())
LIMITS = np.asarray(ROBOT["joint_limits_rad"])
DOF = len(ROBOT["joint_names"])
Read = Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]]
Emit = Callable[[int, np.ndarray], None]


def _array(data: np.ndarray, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    value = np.ascontiguousarray(data, dtype=dtype)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite array with shape {shape}")
    return value


class _Client:
    def __init__(self, read: Read, emit: Emit):
        self.read = read
        self.emit = emit
        self.tick = 0
        self.last_read = -1

    def describe_task(self) -> SimpleNamespace:
        return SimpleNamespace(joint_limits_rad=LIMITS, control_hz=ROBOT["control_hz"],
                               task_id=TaskId.T1, episode_handle="tiny06-offline")

    def read_observation(self) -> SimpleNamespace:
        k = self.tick
        if self.last_read + 1 != k or k >= ROBOT["frames"]:
            raise RuntimeError("Observation out of sequence")
        target, environment, joints_rad = self.read(k)
        obj = _array(target, (2048, 3), "<f4")
        env = _array(environment, (4096, 3), "<f4")
        q = _array(joints_rad, (DOF,), "<f8")
        if k == 0:
            local = (np.abs(env[:, :2] - obj.mean(0, dtype=float)[:2]) < 0.18).all(1)
            if not local.any() or np.ptp(obj, axis=0).max() < 1e-5:
                raise ValueError("Check target geometry and local tabletop coverage")
        sensor = SimpleNamespace(target_xyz_f32le=obj.tobytes(), environment_xyz_f32le=env.tobytes())
        self.last_read = k
        return SimpleNamespace(obs_seq=k, sensors=[sensor], robot_joints=[SimpleNamespace(positions_rad=q)])

    def submit_action(self, cmd: ActionChunk) -> SimpleNamespace:
        k = self.tick
        if self.last_read != k or cmd.obs_seq != k or k >= ROBOT["commands"] or len(cmd.targets_rad) != 1:
            raise RuntimeError("Command out of sequence")
        goal = _array(cmd.targets_rad[0], (DOF,), "<f8")
        if np.any(goal < LIMITS[:, 0]) or np.any(goal > LIMITS[:, 1]):
            raise ValueError("Command outside simulation limits")
        self.emit(k, goal.copy())
        self.tick += 1
        return SimpleNamespace(accepted=True, applied_tick=self.tick)


def run(read: Read, emit: Emit) -> str:
    """Replay one episode and return its point-cloud stream digest."""
    expected = SNAPSHOT["policies"][HAND]["sha"]
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != expected or expected != ROBOT["policy_sha256"]:
        raise ValueError("Policy and robot metadata must match the evaluated snapshot")
    client = _Client(read, emit)
    result = grasp.run_episode(client)
    if client.tick != ROBOT["commands"] or client.last_read != ROBOT["frames"] - 1:
        raise RuntimeError("Incomplete rollout")
    return result.reason

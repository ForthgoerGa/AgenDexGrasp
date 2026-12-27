"""Compare frozen policy commands with a local Tiny06 training trace."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from adapter import DOF, HAND, ROBOT, run


def replay(path: Path) -> None:
    with np.load(path, allow_pickle=False) as z:
        poses = np.vstack((z["start_pose"], z["pose"]))
        local, env = z["target_local"], z["table"]
        q = np.vstack((ROBOT["initial_robot_q_rad"], z["q"]))
        expected, digest = z["actions"], str(z["received"])
    if poses.shape != (481, 7) or q.shape != (481, DOF) or expected.shape != (480, DOF):
        raise ValueError("Trace shape does not match this hand or horizon")
    if not np.isfinite(expected).all():
        raise ValueError("Non-finite reference commands")

    def read(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pose = poses[k]
        rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        return local @ rotation.T + pose[:3], env, q[k]

    commands = []
    if run(read, lambda k, goal: commands.append(goal)) != digest:
        raise ValueError("Reconstructed point clouds differ from the recorded stream")
    error_rad = np.max(np.abs(np.stack(commands) - expected))
    if error_rad > 1e-6:
        raise ValueError(f"Max command error {error_rad:.9g} rad")
    print(f"{HAND} {path.name}  480 commands  max error {error_rad:.9g} rad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    for trace in parser.parse_args().traces:
        replay(trace)

"""Inspect a local robot or evaluate one recorded attempt without a robot driver."""

import argparse
import time

import numpy as np
from cloud_grasp import Attempt, load_robot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", help="Calibrated robot JSON")
    parser.add_argument("recording", nargs="?", help="NPZ with measured inputs")
    parser.add_argument(
        "--profile", choices=["shared", "a063", "a076", "wuji", "few"], default="shared"
    )
    parser.add_argument(
        "--cell", help="Hand.Arm.Base.Wrist for a frozen few-shot profile"
    )
    args = parser.parse_args()
    if (args.profile == "few") != bool(args.cell):
        parser.error("Provide --cell exactly when using --profile few")
    robot = load_robot(args.robot)
    print("URDF order:", *robot.names)
    print(
        "Inferred thumb:",
        *(
            robot.names[len(robot.spec["home"]) + i]
            for i in robot.spec["cal"]["pads"]["thumb"]
        ),
    )
    if not args.recording:
        return
    with np.load(args.recording, allow_pickle=False) as data:
        names = data["joint_names"].tolist()
        attempt = Attempt(robot, args.profile, names, cell=args.cell)
        xyz = data["object_xyz_m"]
        env = data["environment_xyz_m"]
        q = data["q_rad"]
    if xyz.ndim == 2 and q.ndim == 1 and env.ndim == 2:
        start = time.perf_counter()
        attempt.step(0, xyz, env, q)
        c = attempt.controller
        print(f"Snapshot only, planning {1000 * (time.perf_counter() - start):.2f} ms")
        print(f"Support {c.floor:.4f} m, height {c.h:.4f} m, size rule {c.profile}")
        print(
            f"Entry {c.entry:.1f} deg, palm roll {c.roll:.1f} deg, IK residual {c.error:.6f}"
        )
        print("No execution or grasp outcome measured.")
        return
    if (
        xyz.ndim != 3
        or len(xyz) != 481
        or q.shape != (481, len(names))
        or env.ndim != 2
    ):
        raise ValueError(
            "Expected 481 object and joint frames and one static environment"
        )
    elapsed = []
    commands = []
    for t in range(481):
        start = time.perf_counter()
        commands.append(attempt.step(t, xyz[t], env, q[t]))
        elapsed.append(1000 * (time.perf_counter() - start))
    print(
        f"Profile {args.profile}, size rule {attempt.controller.profile}, 481 proposals"
    )
    print(
        f"Planning {elapsed[0]:.2f} ms, max subsequent step {max(elapsed[1:]):.2f} ms"
    )
    delta = abs(np.diff(commands, axis=0)).max(axis=0)
    errors = abs(np.asarray(commands) - q).max(axis=0)
    for name, step, error in zip(names, delta, errors, strict=True):
        print(f"{name}: peak step {step:.5f} rad, peak reference error {error:.5f} rad")
    print("Offline only. No hardware commands sent.")


if __name__ == "__main__":
    main()

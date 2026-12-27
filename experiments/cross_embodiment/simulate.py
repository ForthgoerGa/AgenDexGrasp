"""Run one simulated trial with a local URDF and optionally save the policy inputs."""

import argparse
from pathlib import Path
import numpy as np
from cloud_grasp.profiles import program
from simulation.objects import prepare
from simulation.rigs import build
from simulation.rollout import run
from simulation.criterion import SAMPLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", help="Hand.Arm.Base.Wrist")
    parser.add_argument("urdf", type=Path)
    parser.add_argument(
        "--index",
        type=int,
        required=True,
        help="Numeric bank index for deterministic sampling and spawn",
    )
    parser.add_argument(
        "--profile", choices=["shared", "few", "a063", "a076", "wuji"], default="shared"
    )
    parser.add_argument(
        "--save", type=Path, help="Write the inputs and joint references to a new NPZ"
    )
    args = parser.parse_args()
    cfg = program(args.profile, args.cell)
    obj = prepare(args.urdf, args.index)
    rig = build(args.cell)
    frames = []

    def capture(t, object_pc, env_pc, q, reference):
        frames.append((object_pc, q, reference))

    ((best, ok),) = run(rig, obj, [cfg], capture if args.save else None)
    print(
        dict(
            cell=args.cell,
            profile=args.profile,
            feasible=ok,
            consecutive=best,
            success=best >= SAMPLES,
        )
    )
    if args.save:
        xyz, q, u = map(np.stack, zip(*frames))
        with args.save.open("xb") as f:
            np.savez(
                f,
                joint_names=np.asarray(rig["joint_names"]),
                object_xyz_m=xyz,
                environment_xyz_m=rig["cloud"],
                q_rad=q,
                reference_rad=u,
            )


if __name__ == "__main__":
    main()

"""Cache live tabletop resets for the offline viewer on a dedicated Isaac host."""

import argparse
import json
from pathlib import Path

import numpy as np
from dg_sim import IsaacPhysxBackend, execute_in_headless_app, launch_headless_app

from scene import FINGERS, KEYS, build_scene
from tabletop_spec import ENVIRONMENT_ID, ENVIRONMENT_SHA256


def collect(path: Path, samples: list[str]) -> None:
    backend = IsaacPhysxBackend()
    rows = {}
    try:
        for hand in FINGERS:
            for sample in samples:
                scene = build_scene(hand, sample)
                initial = [o["spawn_pose"] for o in scene.objects]
                snap = backend.cold_reset(scene)
                final = [p.to_tuple() for p in snap.object_poses]
                dq = max(float(np.max(np.abs(np.subtract(a, b))))
                         for a, b in zip(snap.q_robots, scene.initial_robot_q, strict=True))
                drift = float(np.linalg.norm(np.subtract(initial, final)[:, :3], axis=1).max())
                rows[scene.episode_id] = dict(
                    environment_id=ENVIRONMENT_ID, environment_sha256=ENVIRONMENT_SHA256,
                    scene_sha256=scene.fingerprint(), homes=scene.initial_robot_q, qs=snap.q_robots, initial=initial, final=final,
                    urdf_sha256s=scene.embodiment_urdf_sha256s, lineage=scene.task_metadata["object_lineage"],
                    bases=[e.base_pose_world.to_tuple() for e in scene.embodiments],
                    split=scene.split_digest, dq_rad=dq, drift_m=drift,
                )
                print("RESET", scene.episode_id, dq, drift, flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False))
        tmp.replace(path)
    finally:
        backend.close()
    print("COMPLETED", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples", nargs="+", choices=KEYS, default=list(KEYS))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    execute_in_headless_app(launch_headless_app(), collect, args.out, args.samples)

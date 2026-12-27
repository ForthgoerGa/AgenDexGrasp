#!/usr/bin/env python3
"""Minimal offline demonstration of real-world dual-camera depth fusion + code-policy step.

In hardware deployment:
1. Capture synchronized RGB-D frames from two calibrated Intel RealSense D435 cameras.
2. Track the target object mask across frames with SAM2 from an initial bounding box.
3. Fuse the segmented depth views into `object_xyz_m` and `environment_xyz_m` via
   `fuse_multiview_frame(...)`.
4. Step `cloud_grasp.Attempt` at 120 Hz and forward validated joint position targets
   through your robot safety controller.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from cloud_grasp import Attempt, load_robot
from real_world import CameraCalibration, CameraObservation, fuse_multiview_frame


def _look_at_camera_pose(eye_xyz: tuple[float, float, float], target_xyz: tuple[float, float, float]) -> np.ndarray:
    """Build a proper SE(3) camera-to-world matrix (+Z optical forward, +X right, +Y down)."""
    eye = np.asarray(eye_xyz, dtype=np.float64)
    target = np.asarray(target_xyz, dtype=np.float64)
    z_axis = target - eye
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    t_wc = np.eye(4, dtype=np.float64)
    t_wc[:3, 0] = x_axis
    t_wc[:3, 1] = y_axis
    t_wc[:3, 2] = z_axis
    t_wc[:3, 3] = eye
    return t_wc


def synthetic_dual_d435_demo() -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a dual-camera RGB-D + SAM2 mask observation of a 7.5 cm tabletop cylinder."""
    k = np.array([[305.0, 0.0, 160.0], [0.0, 305.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    focus = (0.48, 0.0, 0.04)
    cam_left = CameraCalibration(
        camera_id="d435_left",
        intrinsics_k=k,
        t_world_camera=_look_at_camera_pose((0.20, -0.36, 0.44), focus),
    )
    cam_right = CameraCalibration(
        camera_id="d435_right",
        intrinsics_k=k,
        t_world_camera=_look_at_camera_pose((0.20, 0.36, 0.44), focus),
    )

    h, w = 240, 320
    views: list[CameraObservation] = []
    for idx, cal in enumerate((cam_left, cam_right)):
        rng = np.random.default_rng(100 + idx)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=1200)
        z_world = rng.uniform(0.002, 0.075, size=1200)
        pts_world = np.column_stack(
            (0.48 + 0.028 * np.cos(theta), 0.0 + 0.028 * np.sin(theta), z_world)
        )
        t_cw = np.linalg.inv(cal.t_world_camera)
        pts_cam = pts_world @ t_cw[:3, :3].T + t_cw[:3, 3]
        u = np.rint(k[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + k[0, 2]).astype(int)
        v = np.rint(k[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + k[1, 2]).astype(int)
        in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (pts_cam[:, 2] > 0.2)
        depth = np.zeros((h, w), dtype=np.float32)
        mask = np.zeros((h, w), dtype=bool)
        depth[v[in_img], u[in_img]] = pts_cam[in_img, 2].astype(np.float32)
        mask[v[in_img], u[in_img]] = True
        views.append(CameraObservation(calibration=cal, depth_m=depth, target_mask=mask))

    return fuse_multiview_frame(views, table_z_m=0.0, include_clutter_obstacles=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-config",
        type=Path,
        help="Optional calibrated robot JSON to run tick-0 planning on the fused cloud",
    )
    args = parser.parse_args()
    obj_pc, env_pc = synthetic_dual_d435_demo()
    print(
        f"Fused dual-view clouds: object={obj_pc.shape} ({obj_pc.dtype}), "
        f"environment={env_pc.shape} ({env_pc.dtype})"
    )
    print(
        f"Object bounds (m): min={np.round(obj_pc.min(0), 4).tolist()}, "
        f"max={np.round(obj_pc.max(0), 4).tolist()}"
    )
    if args.robot_config:
        robot = load_robot(args.robot_config)
        q0 = np.zeros(len(robot.names), dtype=np.float64)
        q0[: len(robot.spec["home"])] = robot.spec["home"]
        attempt = Attempt(robot, "shared", robot.names)
        ref = attempt.step(0, obj_pc, env_pc, q0)
        print(f"Tick-0 reference generated for {len(ref)} joints (offline preview only).")


if __name__ == "__main__":
    main()

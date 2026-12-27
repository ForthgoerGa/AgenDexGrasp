"""Multi-view RGB-D + segmentation mask point-cloud fusion for real-world deployment.

Matches Section IV-E of AgenDexGrasp (arXiv:2612.37328):
- Fuses segmented depth frames (e.g. from two Intel RealSense D435 cameras + SAM2 masks)
  into a world-frame target object point cloud (`object_xyz_m`).
- Constructs the world-frame environment point cloud (`environment_xyz_m`) by combining
  sampled tabletop support-plane points with optional non-target obstacle points above
  the tabletop for dense-clutter scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera intrinsics (3x3) and camera-to-world rigid transform (4x4)."""

    camera_id: str
    intrinsics_k: np.ndarray
    t_world_camera: np.ndarray
    min_depth_m: float = 0.15
    max_depth_m: float = 1.50

    def __post_init__(self) -> None:
        k = np.asarray(self.intrinsics_k, dtype=np.float64)
        t = np.asarray(self.t_world_camera, dtype=np.float64)
        if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError(f"{self.camera_id}: expected finite 3x3 pinhole intrinsics")
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3, :3]) < 0
        ):
            raise ValueError(f"{self.camera_id}: t_world_camera must be a proper SE(3) matrix")
        if not (0.0 < self.min_depth_m < self.max_depth_m):
            raise ValueError(f"{self.camera_id}: invalid depth range")


@dataclass(frozen=True)
class CameraObservation:
    """Synchronized depth map (metres) and target binary mask from one RGB-D camera."""

    calibration: CameraCalibration
    depth_m: np.ndarray
    target_mask: np.ndarray
    robot_mask: np.ndarray | None = None


def backproject_masked_depth(
    depth_m: np.ndarray,
    mask: np.ndarray,
    calibration: CameraCalibration,
) -> np.ndarray:
    """Backproject masked depth pixels into world-frame XYZ coordinates (float32, metres)."""
    depth = np.asarray(depth_m, dtype=np.float64)
    sel = np.asarray(mask, dtype=bool)
    if depth.ndim != 2 or sel.shape != depth.shape:
        raise ValueError("depth_m and mask must be 2D arrays with identical shape")
    valid = (
        sel
        & np.isfinite(depth)
        & (depth >= calibration.min_depth_m)
        & (depth <= calibration.max_depth_m)
    )
    v_idx, u_idx = np.nonzero(valid)
    if len(z := depth[v_idx, u_idx]) == 0:
        return np.empty((0, 3), dtype=np.float32)

    k = np.asarray(calibration.intrinsics_k, dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    x_cam = (u_idx.astype(np.float64) - cx) * z / fx
    y_cam = (v_idx.astype(np.float64) - cy) * z / fy
    xyz_cam = np.column_stack((x_cam, y_cam, z))

    t_wc = np.asarray(calibration.t_world_camera, dtype=np.float64)
    xyz_world = xyz_cam @ t_wc[:3, :3].T + t_wc[:3, 3]
    return xyz_world.astype(np.float32)


def resample_point_cloud(
    points_xyz_m: np.ndarray,
    num_points: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically resample a non-empty point cloud to `num_points` rows."""
    pts = np.asarray(points_xyz_m, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("Expected a non-empty (N, 3) point cloud")
    replace = len(pts) < num_points
    indices = rng.choice(len(pts), size=num_points, replace=replace)
    return pts[indices].astype(np.float32, copy=False)


def sample_tabletop_plane(
    x_bounds_m: tuple[float, float] = (0.12, 0.94),
    y_bounds_m: tuple[float, float] = (-0.50, 0.50),
    table_z_m: float = 0.0,
    num_points: int = 16384,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Sample uniform world-frame points on the tabletop plane (+Z up)."""
    if x_bounds_m[1] <= x_bounds_m[0] or y_bounds_m[1] <= y_bounds_m[0] or num_points < 32:
        raise ValueError("Invalid tabletop bounds or point count")
    rng = np.random.default_rng(seed)
    x = rng.uniform(x_bounds_m[0], x_bounds_m[1], size=num_points)
    y = rng.uniform(y_bounds_m[0], y_bounds_m[1], size=num_points)
    z = np.full(num_points, table_z_m, dtype=np.float64)
    return np.column_stack((x, y, z)).astype(np.float32)


def fuse_multiview_frame(
    views: tuple[CameraObservation, ...] | list[CameraObservation],
    *,
    table_z_m: float = 0.0,
    include_clutter_obstacles: bool = False,
    obstacle_min_height_m: float = 0.006,
    workspace_xy_bounds_m: tuple[float, float, float, float] = (0.12, 0.94, -0.50, 0.50),
    target_num_points: int = 8192,
    environment_num_points: int = 32768,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse multi-camera segmented RGB-D observations into (`object_xyz_m`, `environment_xyz_m`).

    - For general and tiny-object grasping (`include_clutter_obstacles=False`), the environment
      cloud consists of uniform points sampled on the calibrated tabletop support plane.
    - For dense-clutter grasping (`include_clutter_obstacles=True`), non-target depth points
      lying above the tabletop within the workspace are fused with the tabletop plane so the
      closed-loop code policy avoids surrounding obstacles.
    """
    if not views:
        raise ValueError("At least one CameraObservation is required")
    rng = np.random.default_rng(seed)

    target_chunks: list[np.ndarray] = []
    obstacle_chunks: list[np.ndarray] = []
    x_min, x_max, y_min, y_max = workspace_xy_bounds_m

    for obs in views:
        target_mask = np.asarray(obs.target_mask, dtype=bool)
        if obs.robot_mask is not None:
            robot_mask = np.asarray(obs.robot_mask, dtype=bool)
            if robot_mask.shape != target_mask.shape:
                raise ValueError("robot_mask shape must match target_mask")
            eff_target = target_mask & ~robot_mask
        else:
            robot_mask = np.zeros_like(target_mask, dtype=bool)
            eff_target = target_mask

        pts_t = backproject_masked_depth(obs.depth_m, eff_target, obs.calibration)
        if len(pts_t):
            target_chunks.append(pts_t)

        if include_clutter_obstacles:
            non_target_mask = ~target_mask & ~robot_mask
            pts_bg = backproject_masked_depth(obs.depth_m, non_target_mask, obs.calibration)
            if len(pts_bg):
                in_box = (
                    (pts_bg[:, 0] >= x_min)
                    & (pts_bg[:, 0] <= x_max)
                    & (pts_bg[:, 1] >= y_min)
                    & (pts_bg[:, 1] <= y_max)
                    & (pts_bg[:, 2] >= table_z_m + obstacle_min_height_m)
                )
                if np.any(in_box):
                    obstacle_chunks.append(pts_bg[in_box])

    if not target_chunks:
        raise ValueError("No valid target depth points found across camera views")

    raw_target = np.concatenate(target_chunks, axis=0)
    object_xyz_m = resample_point_cloud(raw_target, target_num_points, rng=rng)

    plane_points = sample_tabletop_plane(
        (x_min, x_max),
        (y_min, y_max),
        table_z_m=table_z_m,
        num_points=environment_num_points,
        seed=seed,
    )
    if include_clutter_obstacles and obstacle_chunks:
        raw_obs = np.concatenate(obstacle_chunks, axis=0)
        obs_quota = min(len(raw_obs), environment_num_points // 2)
        sampled_obs = resample_point_cloud(raw_obs, obs_quota, rng=rng)
        sampled_plane = plane_points[: environment_num_points - obs_quota]
        environment_xyz_m = np.concatenate((sampled_plane, sampled_obs), axis=0)
    else:
        environment_xyz_m = plane_points

    return object_xyz_m, environment_xyz_m

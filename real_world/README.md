# Multi-camera perception and robot control

Section IV-E of the AgenDexGrasp paper (arXiv:2612.37328) describes how to supply the policy with measured point clouds.

1. Two calibrated Intel RealSense D435 cameras capture synchronized RGB-D views of the workspace.
2. Give [SAM2](https://github.com/facebookresearch/sam2) a bounding box on frame 0. It tracks the target and segments its mask in each frame.
3. In [`pointcloud_fusion.py`](pointcloud_fusion.py), `backproject_masked_depth(...)` converts masked depth pixels into world-frame XYZ coordinates in metres with `+Z` up and `float32` precision. `fuse_multiview_frame(...)` merges the views into `object_xyz_m` of shape `(8192, 3)` and `environment_xyz_m` of shape `(32768, 3)`.
4. Pass `(tick, object_xyz_m, environment_xyz_m, q_rad)` at 120 Hz to `cloud_grasp.Attempt` for general and cross-embodiment grasping. For clutter, multi-object, bimanual and confined-space tasks, use `skills.make_cloud_candidate`.

For general and tiny-object grasping, `include_clutter_obstacles=False` samples the calibrated tabletop uniformly. For dense clutter, `include_clutter_obstacles=True` adds points on non-target obstacles above the tabletop.

## Run the synthetic dual-D435 example

Run these commands at the repository root after `pip install -e .`.

```bash
python3 real_world/deploy_example.py
```

## Hardware safety

`Attempt.step(...)` returns absolute joint position targets in radians in URDF `joint_names` order. It has no direct connection to the hardware drivers.

Before sending commands to actuators, configure the low-level robot controller to enforce joint position, velocity and torque limits, stale-frame timeouts and full-arm collision checks. Provide an independent hardware emergency stop.

See [`experiments/cross_embodiment/README.md`](../experiments/cross_embodiment/README.md) for the `robot.json` calibration format and the transforms `T_world_base` and `T_last_palm`.

# Cross-embodiment point-cloud policies in `cloud_grasp`

The policy conditions its grasp on robot geometry. Section III-C and Table IV of arXiv:2612.37328 describe the experiments across 80 robot configurations in MuJoCo. Use `cotrain.py` to check candidates across embodiments and `replay.py` to verify hardware trajectories offline. See [dynamic grasping](dynamic_grasping/README.md) for moving objects.

## Frozen profiles

| Profile | File | Description |
|---|---|---|
| `shared` | [`cloud_grasp/tri.json`](cloud_grasp/tri.json) | The frozen A077 rules share parameters across 24 training configurations (`{XHand, Shadow, Wuji} × {xArm7, Franka} × {Table, Wall} × {Parallel, Vertical}`). Use them for zero-shot transfer to unseen hands, arms and mounts. |
| `few` | [`cloud_grasp/few.json`](cloud_grasp/few.json) | Few-shot tuning on 56 unseen configurations with `XHand Pro`, `Sharpa`, `xArm6` or `UR5` took at most 30 minutes per embodiment. |

## Calibration and closed-loop control

Calibration, planning and feedback use no neural network weights. [`cloud_grasp/pads.py`](cloud_grasp/pads.py), [`cloud_grasp/robot.py`](cloud_grasp/robot.py) and [`cloud_grasp/arm.py`](cloud_grasp/arm.py) read the arm and hand URDFs and the mounting transforms `T_world_base` and `T_last_palm` once. They identify the palm frame, five independent finger chains, opposing thumb, flexion axes, finger reach scale and fingertip pad hulls. They compute the closure aperture by forward kinematics, measure the thumb retraction ratio and build the arm's forward and inverse kinematics solvers.

At 120 Hz, [`cloud_grasp/policy.py`](cloud_grasp/policy.py) calls `Controller.step(t, object_pc, env_pc, q_rad)` for ticks `0..480` over 4.0 s. It converts world-frame target surface points `(8192, 3)`, environment support points `(32768, 3)` and measured joint angles `q_rad` into absolute arm and hand joint targets.

The controller plans at `t == 0`. It adjusts finger closure for position, drift and slip during execution. It has no access to ground-truth object poses, meshes or contact forces.

## Run offline unit checks

Run `pip install -e ".[mujoco]"` at the repository root before these checks.

```bash
cd experiments/cross_embodiment
python3 -m unittest discover -s tests -v
```

## Simulate any of the 80 robot configurations

When `AG_ROBOTS_ROOT` is unset, `rigs.py` loads URDFs from [`assets/robots/`](../../assets/robots/) at `<repo>/assets/robots`. Use the bundled sample objects to simulate any `<Hand>.<Arm>.<ArmMount>.<HandMount>` configuration.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd experiments/cross_embodiment

# Seen configuration (zero-shot shared policy)
python3 simulate.py XHand.xArm7.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000

# Unseen hand + unseen arm (zero-shot transfer)
python3 simulate.py XHandPro.xArm6.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000 --profile shared
python3 simulate.py XHandPro.Franka.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000 --profile shared
```

Choose one value for each component of `<Hand>.<Arm>.<ArmMount>.<HandMount>`.

- `Hand`: `XHand`, `Shadow`, `Wuji` (seen) · `XHandPro`, `Sharpa` (unseen)
- `Arm`: `xArm7`, `Franka` (seen) · `xArm6`, `UR5` (unseen)
- `ArmMount`: `Table`, `Wall`
- `HandMount`: `Parallel`, `Vertical`

## Calibrate custom hardware with `robot.json`

Copy [`robot.example.json`](robot.example.json) to `.scratch/robot.json` and fill in your local URDF paths and calibrated $4 \times 4$ rigid transforms.

- `arm_urdf`, `hand_urdf`: paths to your arm and 5-finger hand URDFs (can point to the same combined URDF).
- `arm_base`, `arm_joints`: base link name and ordered 6- or 7-DoF revolute arm joint names.
- `hand_root`: palm root link name (must have 5 independent revolute digit chains admitting the zero pose).
- `T_world_base`: $4 \times 4$ transform from arm base to world frame (`+Z` vertical up, metres).
- `T_last_palm`: $4 \times 4$ transform from `hand_root` to the last arm link, including flange, wrist adapter, and spacers.

Verify calibration and run single-frame or 481-frame recorded NPZ trajectories offline with `replay.py`.

```bash
python3 replay.py ../../.scratch/robot.json
python3 replay.py ../../.scratch/robot.json ../../.scratch/sequence.npz --profile shared
```

This loop sends each frame to the controller. See [`real_world/`](../../real_world/README.md) for RGB-D fusion with two D435 cameras and SAM2.

```python
from cloud_grasp import Attempt, load_robot

robot = load_robot("robot.json")
attempt = Attempt(robot, "shared", joint_names)
for tick in range(481):
    q_target_rad = attempt.step(tick, object_xyz_m[tick], environment_xyz_m, q_measured_rad[tick])
```

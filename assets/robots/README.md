# Robot URDFs in `assets/robots/`

AgenDexGrasp ([arXiv:2612.37328](https://arxiv.org/abs/2612.37328)) uses these lightweight URDFs and meshes for the arms, dexterous hands and wrist mounts. The files include everything needed to calibrate the kinematics, simulate 80 configurations, test dynamic grasping and assemble modular arm-mount-hand combinations.

## Models for 80 configurations in `experiments/cross_embodiment`

[`experiments/cross_embodiment/simulation/rigs.py`](../../experiments/cross_embodiment/simulation/rigs.py) loads the models for all $5 \times 4 \times 2 \times 2 = 80$ `Hand.Arm.ArmMount.HandMount` combinations.

| Component | Role in Table IV | Path | Active DoF | Root / Palm Link |
|---|---|---|---:|---|
| **xArm7** | Seen Arm | `standard/xarm7_xhand_right.urdf` (`arm_xarm7.urdf`) | 7 | `link_base` |
| **Franka Panda** | Seen Arm | `panda/robots/franka_panda.urdf` (`arm_panda.urdf`) | 7 | `panda_link0` |
| **xArm6** | Unseen Arm | `arm_xarm6.urdf` | 6 | `link_base` |
| **UR5** | Unseen Arm | `ur5/ur5.urdf` (`arm_ur5e.urdf` also provided) | 6 | `base_link` |
| **XHand** | Seen Hand | `standard/xarm7_xhand_right.urdf` (`hand_xhand.urdf`) | 12 | `right_hand_link` |
| **Shadow Hand** | Seen Hand | `standard/xarm7_shadow_right.urdf` (`hand_shadow.urdf`) | 22 | `palm` |
| **Wuji Hand** | Seen Hand | `wuji/urdf/right.urdf` (`hand_wuji.urdf`) | 20 | `palm_link` |
| **XHand Pro** | Unseen Hand | `pro/xarm7_xhandpro.urdf` (`hand_xhand_pro.urdf`) | 21 | `right_hand_link` |
| **Sharpa Wave** | Unseen Hand | `hand_sharpa_wave.urdf` | 22 | `right_hand_C_MC` |

## Tabletop, bimanual and modular models in `experiments/tabletop`

For `T6` bimanual grasping, pair `xarm7_xhand_right.urdf` with its mirror `xarm7_xhand_left.urdf`, or `xarm7_shadow_right.urdf` with `xarm7_shadow_left.urdf`. These rigs come preassembled.

[`experiments/tabletop/assembly.py`](../../experiments/tabletop/assembly.py) also accepts modular hands and wrist connectors.

- Table V holds out the Allegro hand, `hand_allegro_v4.urdf` and `hand_allegro_v4_left.urdf`. The Table VII baselines use `hand_inspire_rh56.urdf`.
- The wrist connectors are `mount_straight.urdf` (`straight_0deg`), `mount_bent.urdf` (`bent_90deg`), `mount_quick.urdf` (`eaas_quick_change`) and `mount_sharpa.urdf` (`sharpa_wrist`).

## UR5 driver configuration

The UR5 model uses a loopback address and relative `resources/` paths for simulation. For hardware, configure the robot address and the script and recipe paths for your `ur_robot_driver` installation.

## Attribution

The robot descriptions and meshes come from public ROS and URDF packages by UFactory xArm, Franka Emika, Universal Robots, Robotera XHand, Shadow Robot Company, Wuji Hand, Sharpa, Wonik Robotics Allegro Hand and Inspire Robots. Each model retains its upstream license.

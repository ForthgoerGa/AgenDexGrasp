<div align="center">

# AgenDexGrasp: Universal Cross-Embodiment Dexterous Grasping with Agent-Learned Skills

[![arXiv](https://img.shields.io/badge/arXiv-2612.37328-b31b1b.svg)](https://arxiv.org/abs/2612.37328)
[![Project Page](https://img.shields.io/badge/Project-Website-1F7A66.svg)](https://nus-lins-lab.github.io/AgenDexGraspWeb/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Xin Fei\*, Yuhong Chen\*, Jiawei Li, Yijie Liao, Jiajin Wu, Zhuowei Liang, Rui Yang, Siheng Wang, Yijie Gu, Zhaoyu Mu, Zixuan Liu, Lin Shao†**<br/>
*National University of Singapore · Nanyang Technological University · RoboScience · UC San Diego*

</div>

<p align="center">
  <img src="docs/assets/teaser.jpg" width="100%" alt="Overview of AgenDexGrasp"/>
</p>

In AgenDexGrasp, an autonomous coding agent uses simulation results to write, test and revise closed-loop Python policies for dexterous grasping. Each skill converts target and scene point clouds and measured joint positions into arm and hand joint targets at 120 Hz. The policies use no neural network weights. On setups with two RealSense D435 cameras and SAM2, the policy supplies joint position targets to a low-level robot controller. That controller enforces hardware limits and safety checks.

The policies averaged **87.1% success on unseen objects** across 10 tasks. The tabletop tasks cover general, conditional, dynamic, tiny/flat, functional, multi-object, dense-clutter and bimanual grasping. The other two tasks require extraction from cabinets and boxes.

For each robot, the controller computes the geometry once from its URDF. It uses that geometry in place of robot-specific constants to plan the grasp and adjust it using feedback. The paper evaluates zero-shot transfer across 80 and 504 arm-connector-hand configurations. On unseen configurations in the 80-robot study, success rose from 84.2% with zero-shot transfer to 91.7% with few-shot tuning.

<p align="center">
  <img src="docs/assets/pipeline.jpg" width="96%" alt="AgenDexGrasp Agentic Skill Development and Cross-Embodiment Pipeline"/>
</p>

---

## Repository structure

| Directory | Paper scope | Description |
|---|---|---|
| [`packages/`](packages/) | Infrastructure (`dg_contracts`, `dg_sdk`, `dg_primitives`) | Wire schemas with SI units, policy client SDK, subprocess sandbox worker, SE(3) transforms, and deterministic FK/IK. |
| [`library/`](library/) | Skill Library (`skills`, `entries`) | Reusable grasping functions and closed-loop 120 Hz point-cloud code policies (`opc_t3_*`, `opc_t5_*`, `opc_t6_*`, `opc_t7_in_box_*`, `opc_t7_in_cabinet_*`). |
| [`trusted/`](trusted/) | Simulation, Projection & Judging (`dg_*`) | Asset provenance & split disjointness (`dg_assets`), task compilers (`dg_tasks`), CPU & headless Isaac Sim 6.0 drivers (`dg_sim`), observation projectors (`dg_observe`), single-episode MCP gateway (`dg_gateway`), OS-isolated runner (`dg_runner`), and offline hash-chained judge (`dg_judge`). |
| [`experiments/cross_embodiment/`](experiments/cross_embodiment/README.md) | Section III-C, Table III & Table IV | Shared geometry-conditioned code policy (`cloud_grasp`, A077 `tri.json` + `few.json`), 80-embodiment MuJoCo simulator, multi-embodiment co-training gate (`cotrain.py`), and [Dynamic Grasping](experiments/cross_embodiment/dynamic_grasping/README.md) (`candidate4` + Viser 3D viewer). |
| [`experiments/`](experiments/README.md) | Section III-B and the unified benchmark | `cap_sandbox_train.py` and `isaac_rpc_bridge.py` test candidate changes on paired batches and check for regressions. `tabletop/` assembles 504 rigs. `oracle_cloud_eval.py` and `modular_eval.py` divide evaluations into shards. |
| [`real_world/`](real_world/README.md) | Section IV-E | Multi-camera RGB-D + SAM2 mask backprojection, tabletop/clutter point-cloud fusion, and closed-loop hardware integration example. |
| [`policies/`](policies/README.md) | Tables III, V & VII | Checksummed frozen policy snapshots for the 5 `ORACLE_CLOUD` point-cloud tasks (`oracle_cloud_tasks/`), Conditional, Functional, Tiny/Flat, 504-Embodiment Modular scaling, and MoDex baseline comparisons. |
| [`assets/`](assets/robots/README.md) | Core URDFs & Sample Objects | Bundled lightweight core robot URDFs (`xArm7`, `Franka`, `xArm6`, `UR5`, `XHand`, `Shadow`, `Wuji`, `XHand Pro`, `Sharpa`, `Allegro`, `Inspire`, wrist mounts), Tier-0 synthetic catalog, and sample object URDFs (`mug`, `box`, `cylinder`). |
| [`results/`](results/README.md) | Tables III, IV, V & VII | Verified evaluation tables and paired native-simulator baseline receipts matching **arXiv:2612.37328v2**. |

---

## Quickstart

### 1. Installation

Use Python 3.11 or 3.12 on Linux.

```bash
git clone https://github.com/ForthgoerGa/AgenDexGrasp.git
cd AgenDexGrasp

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[mujoco,pc0,viewer]"
```

For CPU contract checks and unit tests without MuJoCo or Viser, run `python -m pip install -e .`.

### 2. Verify the repository and run tests

The verifier checks import boundaries and `.pyi` contracts. It isolates `packages/` and `library/` from `trusted/` and simulator engines. It runs the unit, sandbox isolation, replay, real-world fusion and cross-embodiment suites.

```bash
python3 -B checks/verify.py
```

### 3. Simulate cross-embodiment and dynamic grasping

These examples use the bundled [`assets/robots/`](assets/robots/README.md) and [`assets/sample_objects/`](assets/sample_objects/). They require no additional asset downloads.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd experiments/cross_embodiment

# 1) Zero-shot general grasping on a seen configuration (XHand + xArm7, Table, Vertical wrist)
python3 simulate.py XHand.xArm7.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000

# 2) Zero-shot transfer to an unseen hand + unseen arm (XHandPro + xArm6, Table, Vertical wrist)
python3 simulate.py XHandPro.xArm6.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000 --profile shared
python3 simulate.py XHandPro.Franka.Table.Vertical ../../assets/sample_objects/mug.urdf --index 20000 --profile shared

# 3) Dynamic grasping on a moving conveyor belt
python3 -m dynamic_grasping.evaluate \
  --object ../../assets/sample_objects/mug.urdf \
  --index 20000 \
  --hand XHand \
  --scene belt \
  --output ../../.scratch/dynamic_demo.jsonl
```

Launch the interactive Viser 3D point-cloud viewer at `http://127.0.0.1:8367`.

```bash
python3 -m dynamic_grasping.viewer --object ../../assets/sample_objects/mug.urdf --index 20000 --port 8367
```

### 4. Fuse two camera views with SAM2

After stopping the viewer, return to the repository root and run the synthetic example.

```bash
cd ../..
python3 real_world/deploy_example.py
```

To calibrate a custom arm-hand URDF, set `T_world_base` and `T_last_palm` in `robot.json`. See [`real_world/README.md`](real_world/README.md) and [`experiments/cross_embodiment/README.md`](experiments/cross_embodiment/README.md).

---

## Skill development and the Isaac Sim benchmark

<p align="center">
  <img src="docs/assets/multi_task.jpg" width="96%" alt="AgenDexGrasp 10 Tasks in Simulation"/>
</p>

### How the agent tests a change

The [coding agent](experiments/README.md) diagnoses failures, proposes a change, simulates it and verifies the result as described in Equation 2. In each iteration, `experiments/cap_sandbox_train.py` and `experiments/isaac_rpc_bridge.py` pair a fresh training batch $\mathcal{B}_k$ with a fixed regression set $\mathcal{R}$. The operating system isolates the policy with `bwrap`, `landlock` and `seccomp`.

For multiple embodiments, `experiments/cross_embodiment/cotrain.py` selects candidates and checks for regressions on 24 paired rigs.

### Datasets and Isaac Sim 6.0

Use the bundled robot URDFs in `assets/robots/` with `export AG_ROBOTS_ROOT="$PWD/assets/robots"`. Configure the General and Functional object banks and NVIDIA Isaac Sim 6.0 at runtime with `AG_XHAND_V1_ROOT`, `DEXGRASP_KIT` and `ISAAC_SIM_ROOT`. The General bank has 99,098 instances and the Functional bank has 236,109.

`dg_assets.AssetRegistry` checks [the split specification](assets/splits/xhand_v1_spec.json) for overlap in `asset_id`, `base_model_id`, `parent_id` and `group_id`.

### Results and policy checksums

[`policies/README.md`](policies/README.md) lists the policies for all 10 tasks. [`results/README.md`](results/README.md) links the reconciled CSV and JSON summaries for Tables III, IV, V, VI and VII.

---

## Citation

Cite the paper if you use AgenDexGrasp in your research.

```bibtex
@article{fei2026agendexgrasp,
  title   = {AgenDexGrasp: Universal Cross-Embodiment Dexterous Grasping with Agent-Learned Skills},
  author  = {Fei, Xin and Chen, Yuhong and Li, Jiawei and Liao, Yijie and Wu, Jiajin and Liang, Zhuowei and Yang, Rui and Wang, Siheng and Gu, Yijie and Mu, Zhaoyu and Liu, Zixuan and Shao, Lin},
  journal = {arXiv preprint arXiv:2612.37328},
  year    = {2026}
}
```

## License

The [MIT License](LICENSE) covers this project. Third-party robot URDFs and meshes in [`assets/robots/`](assets/robots/README.md) retain their upstream licenses.

# Grasp simulation, skill development and evaluation

These experiments reproduce the simulation, policy development and evaluation procedures in AgenDexGrasp ([arXiv:2612.37328](https://arxiv.org/abs/2612.37328)).

## Cross-embodiment and dynamic grasping in MuJoCo

In [`cross_embodiment/`](cross_embodiment/README.md), `cloud_grasp/` calibrates the kinematics and fingertip pads once per URDF with `pads.py`, `robot.py` and `arm.py`. The shared rules in `policy.py` use this geometry across 80 configurations. Use `tri.json` for zero-shot transfer and `few.json` for few-shot transfer.

- `simulate.py` runs one MuJoCo trial for a `<Hand>.<Arm>.<ArmMount>.<HandMount>` configuration.
- `cotrain.py` searches for candidates across embodiments and checks for regressions on 24 paired configurations.
- `replay.py` inspects calibration offline and checks 481-tick trajectories.

In [`cross_embodiment/dynamic_grasping/`](cross_embodiment/dynamic_grasping/README.md), `candidate4.py` and `candidate4.json` control `XHand`, `Shadow` and `Wuji` on a moving conveyor and in a low-friction bowl. Use `evaluate.py` for single or batch runs. Use `viewer.py` to inspect 3D point clouds in Viser.

## How the coding agent tests skills

In Section III-B, Equation 2, the agent diagnoses a failure, proposes an edit, simulates the change and verifies its effect. `cap_sandbox_train.py` runs the candidate in an operating system sandbox. It pairs rollouts on a fresh random batch $\mathcal{B}_k$ and a fixed regression set $\mathcal{R}$. Promotion requires both $\Delta(\mathcal{B}_k) > 0$ and $\Delta(\mathcal{R}) \ge 0$.

- `isaac_rpc_bridge.py` and `dg_fleet_router.py` use TCP and Unix domain sockets for remote procedure calls. They keep headless Isaac Sim GPU workers running separately from sandboxed coding and evaluation nodes.
- `cap_interactive_env.py`, `cap_diagnostics.py` and `cap_visual_debug.py` support developer MCP inspection, diagnosis by failure phase and rendering of meshes and point clouds.
- `cap_batch.py` runs local CPU batches on `tier0` synthetic fixtures or runs Isaac Sim batches.

Run this CPU sandbox check without a GPU or external object dataset.

```bash
export AG_ROBOTS_ROOT="$PWD/assets/robots"
python3 -B experiments/cap_batch.py --out .scratch/cpu-smoke --engine cpu --track G0 --tasks T3 T5 T6 --hands xhand --seeds 0
```

## Benchmark evaluation on 504 embodiments in Isaac Sim 6.0

- [`tabletop/`](tabletop/README.md) compiles frozen `tabletop_v1` scenes and projects camera views. `embodiments.py` and `assembly.py` combine arm, connector and hand URDFs.
- [`task_objects/`](task_objects/README.md) applies deterministic eligibility rules for `T3`, `T5`, `T6B`, `Box` and `Cabinet`.
- [`oracle_cloud_eval.py`](oracle_cloud_eval.md) and `oracle_cloud_plan.py` evaluate the [frozen Table III bundles](../policies/oracle_cloud_tasks/README.md) at 120 Hz using surface point clouds. The single-embodiment tasks are `T3`, `T5`, `T6`, `T7_in_box` and `T7_in_cabinet`.
- `modular_eval.py` and `modular_table_v/` evaluate zero-shot transfer across seen and held-out arms, connectors and hands for Table V.
- `eval_sharded.py` and `fleet_sharded_launcher.py` run shards in parallel and merge their results.
- `render_pointcloud_rollout.py`, `render_mesh_rollout.py`, `render_trace_video.py` and `render_rtx_pool.py` render recorded rollouts offline.

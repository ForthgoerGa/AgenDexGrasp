# Frozen policies and the skill library

AgenDexGrasp implements each skill as a closed-loop program with no neural network weights. The table lists the frozen snapshots and active modules for all 10 tasks, cross-embodiment experiments and baseline comparisons in arXiv:2612.37328.

## Policies for Tables III, IV, V and VII

| Task / Experiment | Observation Input | Paper Table | Frozen Snapshot / Policy Location | Entry Point / Profile |
|---|---|---|---|---|
| General object grasping (single-embodiment + 80 cross-embodiment configurations) | Full / fused surface point cloud + `q` | Table III & Table IV | [`experiments/cross_embodiment/cloud_grasp/`](../experiments/cross_embodiment/cloud_grasp/) | `policy.py` · `tri.json` (`shared` zero-shot) · `few.json` (56-config few-shot) |
| Conditional grasping (15° approach cone) | Surface point cloud + approach vector + `q` | Table III | [`policies/conditional_grasping/`](conditional_grasping/) | `src/cloud_grasp/robust_search.py` · `thin_hold.json` |
| Dynamic object grasping (conveyor & bowl) | Streaming 120 Hz surface point cloud + `q` | Table III | [`experiments/cross_embodiment/dynamic_grasping/`](../experiments/cross_embodiment/dynamic_grasping/) | `candidate4.py` · `candidate4.json` |
| Tiny / flat object grasping | Surface point cloud + `q` | Table III | [`policies/tiny_flat_grasping/`](tiny_flat_grasping/) | `{xhand,shadow,wuji}/entries/grasp.py` · `adapter.py` |
| Functional grasping | Affordance-part point clouds + `q` | Table III | [`policies/functional_grasping/`](functional_grasping/) | `pure25/{five_agent,six_agent,four_agent}.py` |
| Multi-object grasping (`T5`) | 120 Hz per-target & scene point clouds (`ORACLE_CLOUD`) | Table III | [`policies/oracle_cloud_tasks/opc_t5/`](oracle_cloud_tasks/README.md) (active: [`library/skills/`](../library/skills/src/skills/)) | `opc_t5_{xhand,shadow,wuji}.py` via `entries.oracle_cloud:run_candidate` |
| Grasping in dense clutter (`T3`) | 120 Hz target & clutter/table point clouds (`ORACLE_CLOUD`) | Table III | [`policies/oracle_cloud_tasks/opc_t3/`](oracle_cloud_tasks/README.md) (active: [`library/skills/`](../library/skills/src/skills/)) | `opc_t3_{xhand,shadow,wuji}.py` via `entries.oracle_cloud:run_candidate` |
| Bimanual grasping (`T6`) | 120 Hz object & scene point clouds (`ORACLE_CLOUD`) | Table III | [`policies/oracle_cloud_tasks/opc_t6/`](oracle_cloud_tasks/README.md) (active: [`library/skills/`](../library/skills/src/skills/)) | `opc_t6_{xhand,shadow,wuji}.py` via `entries.oracle_cloud:run_candidate` |
| In-cabinet grasping (`T7_in_cabinet`) | 120 Hz target & cabinet/clutter point clouds (`ORACLE_CLOUD`) | Table III | [`policies/oracle_cloud_tasks/opc_t7_in_cabinet/`](oracle_cloud_tasks/README.md) & `opc_t7_in_cabinet_wuji/` | `opc_t7_in_cabinet_{xhand,shadow,wuji}.py` via `entries.oracle_cloud:run_cabinet_candidate` |
| In-box grasping (`T7_in_box`) | 120 Hz target & box-wall point clouds (`ORACLE_CLOUD`) | Table III | [`policies/oracle_cloud_tasks/opc_t7_in_box/`](oracle_cloud_tasks/README.md) (active: [`library/skills/`](../library/skills/src/skills/)) | `opc_t7_in_box_{xhand,shadow,wuji}.py` via `entries.oracle_cloud:run_box_candidate` |
| Transfer across 504 embodiments | Structured state & URDF embodiment descriptor (`G1`) | Table V | [`policies/modular_cross_embodiment/`](modular_cross_embodiment/) | `modular_{t3,t5,t6,t7_in_box,t7_in_cabinet}/entries/*.py` |
| Native MoDex multi-object comparison | Native Isaac Gym state | Table VII | [`policies/modex_multi_object_baseline/`](modex_multi_object_baseline/) | `cap_t5_policy_*.py.txt` |

## Frozen point-cloud policies

[`oracle_cloud_tasks/`](oracle_cloud_tasks/README.md) contains six frozen bundles of `entries/` and `skills/`. Their `policy_sha256` digests match every cell in [the Table III results](../results/table3_single_embodiment/table3_strict1000_five_tasks.json). The bundles are `opc_t3`, `opc_t5`, `opc_t6`, `opc_t7_in_box`, `opc_t7_in_cabinet` and `opc_t7_in_cabinet_wuji`. The last bundle combines all 15 skills. Their bytes match the copies in [`library/`](../library/).

Separate archives contain checksums for [conditional approach-cone grasping](conditional_grasping/README.md), [tiny and flat objects](tiny_flat_grasping/README.md) and [functional affordance grasping](functional_grasping/README.md).

## Shared skills and deployment

The coding agent in `experiments/cap_sandbox_train.py` and the benchmark runners use the editable [skills](../library/skills/src/skills/) and [`oracle_cloud.py` entry point](../library/entries/src/entries/oracle_cloud.py).

The [`cloud_grasp` controller](../experiments/cross_embodiment/README.md) uses robot geometry and point clouds. The 80-embodiment MuJoCo benchmark, [dynamic conveyor and bowl tasks](../experiments/cross_embodiment/dynamic_grasping/README.md) and [dual-D435 deployment with SAM2](../real_world/README.md) share `Attempt`.

## Verify the archives

Each snapshot under `policies/` has a `SHA256SUMS` manifest. Run this loop at the repository root.

```bash
for d in conditional_grasping functional_grasping modex_multi_object_baseline modular_cross_embodiment oracle_cloud_tasks tiny_flat_grasping; do
  (cd "policies/$d" && sha256sum --check --strict SHA256SUMS)
done
```

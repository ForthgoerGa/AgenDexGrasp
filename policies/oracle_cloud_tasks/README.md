# Single-embodiment point-cloud policies for `ORACLE_CLOUD v2`

[Table III of AgenDexGrasp](https://arxiv.org/abs/2612.37328) reports results for 15 frozen closed-loop policies that read surface point clouds at 120 Hz. The study in arXiv:2612.37328 pairs `XHand`, `Shadow` and `Wuji` with five tasks. They cover `T3` dense clutter, `T5` multi-object grasping, `T6` bimanual grasping, `T7` in-cabinet grasping and `T7` in-box grasping.

Each cell covers 1,000 validation episodes on fold 3 of `train` and 1,000 `sealed-test` episodes, for 30,000 episodes in total. The [Table III results](../../results/table3_single_embodiment/table3_strict1000_five_tasks.json) include a SHA-256 receipt per cell. Each final controller in `opc_t7_in_cabinet_wuji/skills/opc_*.py` matches its [active library copy](../../library/skills/src/skills/) byte for byte.

## Frozen bundles in `manifest.json`

Load the complete `entries/` and `skills/` tree with `experiments/oracle_cloud_eval.py --policy-dir <bundle>`.

| Task | Paper Table III Row | Evaluated Hands in Bundle | Bundle Directory | Entrypoint | Bundle `policy_sha256` |
|---|---|---|---|---|---|
| `T3` | Grasping in dense clutter | `xhand`, `shadow`, `wuji` | `opc_t3/` | `entries.oracle_cloud:run_candidate` | `ad6487517486` |
| `T5` | Multi-object grasping | `xhand`, `shadow`, `wuji` | `opc_t5/` | `entries.oracle_cloud:run_candidate` | `b1dd6b02bd6c` |
| `T6` | Bimanual grasping | `xhand`, `shadow`, `wuji` | `opc_t6/` | `entries.oracle_cloud:run_candidate` | `d40834769265` |
| `T7_in_box` | In-box grasping | `xhand`, `shadow`, `wuji` | `opc_t7_in_box/` | `entries.oracle_cloud:run_box_candidate` | `9bed463c1fbc` |
| `T7_in_cabinet` | In-cabinet grasping (`XHand`, `Shadow`) | `xhand`, `shadow` | `opc_t7_in_cabinet/` | `entries.oracle_cloud:run_cabinet_candidate` | `43ff003d0c2c` |
| `T7_in_cabinet` | In-cabinet grasping (`Wuji` + merged 15-skill tree) | `wuji` (all 15 final skills included) | `opc_t7_in_cabinet_wuji/` | `entries.oracle_cloud:run_cabinet_candidate` | `2370e3f1f3e8` |

## The 15 controllers by task and hand

| # | Task | Hand | Frozen Snapshot Module | Active Library Module | Table III Test SR |
|---:|---|---|---|---|---:|
| 1 | `T3` (Dense clutter) | `xhand` | `opc_t3/skills/opc_t3_xhand.py` | [`library/skills/src/skills/opc_t3_xhand.py`](../../library/skills/src/skills/opc_t3_xhand.py) | 88.5% |
| 2 | `T3` (Dense clutter) | `shadow` | `opc_t3/skills/opc_t3_shadow.py` | [`library/skills/src/skills/opc_t3_shadow.py`](../../library/skills/src/skills/opc_t3_shadow.py) | 85.0% |
| 3 | `T3` (Dense clutter) | `wuji` | `opc_t3/skills/opc_t3_wuji.py` | [`library/skills/src/skills/opc_t3_wuji.py`](../../library/skills/src/skills/opc_t3_wuji.py) | 91.0% |
| 4 | `T5` (Multi-object) | `xhand` | `opc_t5/skills/opc_t5_xhand.py` | [`library/skills/src/skills/opc_t5_xhand.py`](../../library/skills/src/skills/opc_t5_xhand.py) | 93.4% |
| 5 | `T5` (Multi-object) | `shadow` | `opc_t5/skills/opc_t5_shadow.py` | [`library/skills/src/skills/opc_t5_shadow.py`](../../library/skills/src/skills/opc_t5_shadow.py) | 95.2% |
| 6 | `T5` (Multi-object) | `wuji` | `opc_t5/skills/opc_t5_wuji.py` | [`library/skills/src/skills/opc_t5_wuji.py`](../../library/skills/src/skills/opc_t5_wuji.py) | 95.5% |
| 7 | `T6` (Bimanual) | `xhand` | `opc_t6/skills/opc_t6_xhand.py` | [`library/skills/src/skills/opc_t6_xhand.py`](../../library/skills/src/skills/opc_t6_xhand.py) | 77.5% |
| 8 | `T6` (Bimanual) | `shadow` | `opc_t6/skills/opc_t6_shadow.py` | [`library/skills/src/skills/opc_t6_shadow.py`](../../library/skills/src/skills/opc_t6_shadow.py) | 80.1% |
| 9 | `T6` (Bimanual) | `wuji` | `opc_t6/skills/opc_t6_wuji.py` | [`library/skills/src/skills/opc_t6_wuji.py`](../../library/skills/src/skills/opc_t6_wuji.py) | 79.2% |
| 10 | `T7_in_box` | `xhand` | `opc_t7_in_box/skills/opc_t7_in_box_xhand.py` | [`library/skills/src/skills/opc_t7_in_box_xhand.py`](../../library/skills/src/skills/opc_t7_in_box_xhand.py) | 85.6% |
| 11 | `T7_in_box` | `shadow` | `opc_t7_in_box/skills/opc_t7_in_box_shadow.py` | [`library/skills/src/skills/opc_t7_in_box_shadow.py`](../../library/skills/src/skills/opc_t7_in_box_shadow.py) | 87.6% |
| 12 | `T7_in_box` | `wuji` | `opc_t7_in_box/skills/opc_t7_in_box_wuji.py` | [`library/skills/src/skills/opc_t7_in_box_wuji.py`](../../library/skills/src/skills/opc_t7_in_box_wuji.py) | 86.6% |
| 13 | `T7_in_cabinet` | `xhand` | `opc_t7_in_cabinet/skills/opc_t7_in_cabinet_xhand.py` | [`library/skills/src/skills/opc_t7_in_cabinet_xhand.py`](../../library/skills/src/skills/opc_t7_in_cabinet_xhand.py) | 71.0% |
| 14 | `T7_in_cabinet` | `shadow` | `opc_t7_in_cabinet/skills/opc_t7_in_cabinet_shadow.py` | [`library/skills/src/skills/opc_t7_in_cabinet_shadow.py`](../../library/skills/src/skills/opc_t7_in_cabinet_shadow.py) | 77.2% |
| 15 | `T7_in_cabinet` | `wuji` | `opc_t7_in_cabinet_wuji/skills/opc_t7_in_cabinet_wuji.py` | [`library/skills/src/skills/opc_t7_in_cabinet_wuji.py`](../../library/skills/src/skills/opc_t7_in_cabinet_wuji.py) | 58.0% |

## Verify and evaluate a bundle

Check every file in the snapshot against `SHA256SUMS`.

```bash
cd policies/oracle_cloud_tasks
sha256sum --check --strict SHA256SUMS
```

For [formal evaluation](../../experiments/oracle_cloud_eval.md), pass the frozen bundle to `--policy-dir`, for example `--policy-dir policies/oracle_cloud_tasks/opc_t5`. Before simulation, `oracle_cloud_eval.py` checks `cap.digest(cap.snapshot(policy_dir)) == plan.policy_sha256`.

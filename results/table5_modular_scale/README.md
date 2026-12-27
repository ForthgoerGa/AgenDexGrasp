# Modular G1 Table V simulation results

The [Modular G1 evaluation snapshot](../../policies/modular_cross_embodiment/README.md) and its [manifest](../../policies/modular_cross_embodiment/manifest.json) cover 7,500 scheduled `sealed-test` episodes in 45 cells. The original [Table V settings](../../experiments/modular_table_v/settings.json) had SHA-256 `0dc46196631244af778a8b4a51a955bcc36662bddc7396048387d68f15e36689`. The public file has SHA-256 `872bc55e6740f4170574b3c1937e64a98f9a1944409ac2722fff1e02ec28150e` because the task specification and its dependent manifest hashes changed.

The run finished on 2026-12-21 at 05:55:17 UTC+8 with Isaac Sim `6.0.0-rc.59+release.41464.5f2772bc.gl`.

| Component | SHA-256 |
| --- | --- |
| Simulator | `e627b52c0c8432b87281754db96fbaa0cdc11113630e4e9d165bf20f2381f088` |
| Protocol | `eabdc6ebfb997dbbaf11056610bcff3352f534c33dcef18422400f595880ab64` |
| Split | `78e7c12cd5a31ce13f28d4db00cdea7ad20e582b8aa3e3675a5c15e0a31cf761` |

The [aggregate counts](scores.csv) include all 45 variant-tier cells, variant totals, task totals and equal-weight means across the five tasks. They also include policy digests and 95% Wilson intervals.

Each task had 1,500 scheduled episodes. The schedule assigned 500 to `Seen` and 250 each to `Tier 1` compositional, `Tier 2` unseen hand, `Tier 3` unseen arm and `Tier 4` full unseen.

Of 7,500 scheduled episodes, 7,353 received valid verdicts, including 5,750 successes. The evaluator excluded 12 `T3` `Seen` episodes as `invalid_asset`. Another 135 remained missing after four infrastructure or compilation attempts. Every cell satisfies `scheduled = valid + missing + invalid_asset`. Policy errors count as valid failures.

`All-3` combines `Seen`, `Tier 1` and `Tier 2`. `All-5` combines all five tiers.

## Task summary and equal-weight mean

| Task | Seen | Tier 1 | Tier 2 | Tier 3 | Tier 4 | All-3 | All-5 | Seen 95% Wilson CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T3 (`t3_clutter`) | 372/458 (81.22%) | 181/223 (81.17%) | 156/232 (67.24%) | 176/229 (76.86%) | 116/229 (50.66%) | 709/913 (77.66%) | 1001/1371 (73.01%) | [77.39%, 84.53%] |
| T5 (`t5_multi`, `t5-pair-v1`) | 379/499 (75.95%) | 184/250 (73.60%) | 198/250 (79.20%) | 182/249 (73.09%) | 91/249 (36.55%) | 761/999 (76.18%) | 1034/1497 (69.07%) | [72.01%, 79.49%] |
| T6 (`t6_bimanual`) | 442/500 (88.40%) | 230/250 (92.00%) | 223/250 (89.20%) | 215/250 (86.00%) | 219/250 (87.60%) | 895/1000 (89.50%) | 1329/1500 (88.60%) | [85.30%, 90.92%] |
| Box (`t7_in_box`) | 410/497 (82.49%) | 190/247 (76.92%) | 190/249 (76.31%) | 174/244 (71.31%) | 146/248 (58.87%) | 790/993 (79.56%) | 1110/1485 (74.75%) | [78.91%, 85.58%] |
| Cabinet (`t7_in_cabinet`, curated v1) | 430/500 (86.00%) | 229/250 (91.60%) | 191/250 (76.40%) | 214/250 (85.60%) | 212/250 (84.80%) | 850/1000 (85.00%) | 1276/1500 (85.07%) | [82.68%, 88.77%] |
| Equal-weight 5-task mean | 82.81% | 83.06% | 77.67% | 78.57% | 63.69% | 81.58% | 78.10% | N/A |

Task-level rates follow the exact rational task aggregation in `experiments/modular_table_v`, and the bottom row reports the unweighted mean across the five task rates in each column.

## Variant breakdown (45 cells)

| Task | Variant | Seen | Tier 1 | Tier 2 | Tier 3 | Tier 4 | All-3 | All-5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T3 | `dense` | 200/236 (84.75%) | 101/118 (85.59%) | 88/120 (73.33%) | 93/121 (76.86%) | 59/121 (48.76%) | 389/474 (82.07%) | 541/716 (75.56%) |
| T3 | `ultra` | 172/222 (77.48%) | 80/105 (76.19%) | 68/112 (60.71%) | 83/108 (76.85%) | 57/108 (52.78%) | 320/439 (72.89%) | 460/655 (70.23%) |
| T5 | `pair` | 379/499 (75.95%) | 184/250 (73.60%) | 198/250 (79.20%) | 182/249 (73.09%) | 91/249 (36.55%) | 761/999 (76.18%) | 1034/1497 (69.07%) |
| T6 | `handles` | 230/250 (92.00%) | 119/125 (95.20%) | 110/125 (88.00%) | 112/125 (89.60%) | 110/125 (88.00%) | 459/500 (91.80%) | 681/750 (90.80%) |
| T6 | `handleless` | 212/250 (84.80%) | 111/125 (88.80%) | 113/125 (90.40%) | 103/125 (82.40%) | 109/125 (87.20%) | 436/500 (87.20%) | 648/750 (86.40%) |
| Box | `standard` | 214/249 (85.94%) | 99/124 (79.84%) | 97/124 (78.23%) | 96/125 (76.80%) | 70/125 (56.00%) | 410/497 (82.49%) | 576/747 (77.11%) |
| Box | `deep` | 196/248 (79.03%) | 91/123 (73.98%) | 93/125 (74.40%) | 78/119 (65.55%) | 76/123 (61.79%) | 380/496 (76.61%) | 534/738 (72.36%) |
| Cabinet | `standard` | 220/250 (88.00%) | 117/125 (93.60%) | 92/125 (73.60%) | 110/125 (88.00%) | 107/125 (85.60%) | 429/500 (85.80%) | 646/750 (86.13%) |
| Cabinet | `clutter` | 210/250 (84.00%) | 112/125 (89.60%) | 99/125 (79.20%) | 104/125 (83.20%) | 105/125 (84.00%) | 421/500 (84.20%) | 630/750 (84.00%) |

## Scene diversity, historical receipt verification, and denominator accounting

| Task | Policy SHA-256 prefix | Scene manifest SHA-256 prefix | Scheduled | Valid | Missing | Invalid asset | Reused receipts | Initial scenes | Distinct instances | Distinct base models | Distinct groups |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T3 | `7cd365d78617` | `d2ca6c81f311` | 1,500 | 1,371 | 117 | 12 | 1,087 | 1,000 | 1,000 | 1,000 | 998 |
| T5 | `bf667b600f54` | `cac577269a93` | 1,500 | 1,497 | 3 | 0 | 0 | 1,000 | 1,000 | 829 | 828 |
| T6 | `9fa72c13b0ae` | `3299f70731f1` | 1,500 | 1,500 | 0 | 0 | 750 | 1,000 | 1,000 | 1,000 | 997 |
| Box | `9dcdc243c699` | `858c77888367` | 1,500 | 1,485 | 15 | 0 | 0 | 1,000 | 1,000 | 1,000 | 997 |
| Cabinet | `770848c4fd29` | `32978a082877` | 1,500 | 1,500 | 0 | 0 | 0 | 1,000 | 37 | 21 | 21 |

Before simulation, the evaluator checked that no target, companion, clutter or protected object in any of the five tasks shared a group with training exposures. `Tier 3` and `Tier 4` reused the first 250 `Seen` initial scene indices (`paired_with_seen`), with identical seeds, variants and pre-installation world digests. `Box` (`T7_in_box`) used the strict 255-rig training roster (`strict_box_seen: true`).

The evaluator credited historical receipts for 1,087 valid `T3` episodes and 750 `T6` `handles` episodes without consulting outcomes. It first verified that the policy, simulator, protocol, rig URDF, seed, scene digest and zero-exposure checks matched. It rescheduled all 104 historical `T3` infrastructure and error slots.

## `Cabinet-Curated-v1` panel disclosure and limitations

The `Cabinet` task (`T7_in_cabinet`) used the `cabinet-front-half-v3` profile. The evaluators fixed the geometry criteria for `curation_id: cabinet-curated-v1` before running the panel. They fitted the criteria on `train` rollouts alone and never read or filtered on `sealed-test` outcomes (`sealed_test_outcomes_accessed: false`).

| Record | SHA-256 |
| --- | --- |
| Predicate | `c40a15f4336ce74d89fdc5f30c90e617eaa9b3eb639baccce6f4dfa3a608df8c` |
| Disclosure | `38331ecb6abe0d1fe2e1cf0a2c6bdc320fdbedec4b333d882f1396176b97a798` |

### Geometry limits

- Require `c60_general_object = true` and `collision_n_pieces <= 3`.
- The sorted static extents must satisfy `s in [0.028, 0.050] m`, `m <= 0.070 m` and `b in [0.050, 0.115] m`.
- Require `h_min >= 0.028 m`, `h_max <= 0.070 m`, `h_max / h_min <= 1.65` and `dz <= 0.115 m`.
- After settling, require shelf height `sh in [0.050, 0.115] m`, uprightness ratio `sh / h_max >= 0.85` and clearance `>= 0.065 m` on both sides.

### Cabinet results

On `cabinet-front-half-v3` training rollouts, the selected panel scored 36/39 (92.31%), with 18/19 in `standard` and 18/20 in `clutter`. The uncurated v3 training set scored 444/540 (82.22%).

The evaluation archive retains the uncurated `sealed-test` baseline recorded before the evaluators froze `cabinet-curated-v1`. The table compares `Seen` results. The frozen panel scored 1,276/1,500 (85.07%) across `All-5`.

| Panel | Seen | 95% Wilson interval | Standard | Clutter |
| --- | --- | --- | --- | --- |
| Uncurated | 140/218 (64.22%) | `[57.66%, 70.29%]` | 69/109 | 71/109 |
| Frozen | 430/500 (86.00%) | `[82.68%, 88.77%]` | 220/250 | 210/250 |

On `sealed-test`, 206 previously unexposed instances across 85 base models met the static limits. The schedule balanced 37 verified upright instances across 21 base models over the 1,000 initial scenes. The `standard` variant used 37 instances from 21 base models. The `clutter` variant used 34 instances from 18 base models.

### T5 comparison and statistical limits

The exploratory `t5-curated-v1` panel used a training-derived predicate with digest `c37814396ca28a60f8d701a1f5d6df7163657a05dfeb393c01e4925f2ae8ef44`. It included 891 instances across 415 base models and scored 367/499 (73.55%) on `Seen`. Table V reports the full uncurated `T5` schedule of 1,000 distinct instances across 829 base models. It scored 379/499 (75.95%) on `Seen`.

Repeated source models and paired `Tier 3` and `Tier 4` controls limit the independence assumption behind binomial Wilson intervals. The `Cabinet` results describe only the curated upright front-half simulation panel. They cannot estimate performance on arbitrary shelf geometries or physical hardware.

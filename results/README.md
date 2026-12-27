# AgenDexGrasp evaluation results

These verified simulation summaries reproduce the tables in *AgenDexGrasp: Universal Cross-Embodiment Dexterous Grasping with Agent-Learned Skills* ([arXiv:2612.37328](https://arxiv.org/abs/2612.37328)).

## Results by paper table

| Paper Table | Directory | Contents | Headline Metric |
|---|---|---|---|
| Table III (`tab:main`) | [`table3_single_embodiment/`](table3_single_embodiment/) | [`table3_summary.csv`](table3_single_embodiment/table3_summary.csv), [`table3_summary.json`](table3_single_embodiment/table3_summary.json), plus per-task verified breakdowns across 10 tabletop & confined-space tasks on `XHand`, `Shadow`, and `Wuji` | 87.14% average success rate on held-out unseen objects (`87.78%` XHand, `87.01%` Shadow, `86.63%` Wuji) |
| Table IV (`tab:xemb`) | [`table4_cross_embodiment_80/`](table4_cross_embodiment_80/) | [`table4_80_embodiments.csv`](table4_cross_embodiment_80/table4_80_embodiments.csv) and [`table4_summary.json`](table4_cross_embodiment_80/table4_summary.json) across 5 hands × 4 arms × 2 arm mounts × 2 hand mounts (24 seen + 56 unseen configurations) | 92.89% on 24 seen configurations (unseen objects), 84.24% zero-shot and 91.72% few-shot across 56 unseen configurations |
| Table V (`tab:modular_scale`) | [`table5_modular_scale/`](table5_modular_scale/) | [`scores.csv`](table5_modular_scale/scores.csv) and [`README.md`](table5_modular_scale/README.md) across 45 task-variant-tier cells (`7` arms × `6` wrist connectors × `12` hands) | 82.81% seen, 83.06% unseen connector, 77.67% unseen hand, 78.57% unseen arm, 63.69% all three unseen |
| Tables VI & VII (`tab:fair`) | [`table7_baseline_comparisons/`](table7_baseline_comparisons/) | [`table7_summary.csv`](table7_baseline_comparisons/table7_summary.csv), [`table7_summary.json`](table7_baseline_comparisons/table7_summary.json), and paired native-simulator receipts against `T(R,O) Grasp`, `DemoGrasp`, `CorDex`, `MoDex`, `AdaClearGrasp`, `DexMimicGen`, `GR00T-N1.7`, and `pi_0.5` | +20.5 percentage points average gain on in-domain splits, 98.0% / 90.0% versus 0.0% / 20.0% on BiDex-100 OOD splits |

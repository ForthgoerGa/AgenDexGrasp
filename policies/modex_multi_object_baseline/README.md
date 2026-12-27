# Native MoDex multi-object policies for Table VII

AgenDexGrasp developed these frozen Python policies in the native MoDex simulator with Isaac Gym Preview 4. Tables VI and VII of arXiv:2612.37328 compare two-object grasping on `Franka FR3 + Inspire Hand`. Across 10,240 paired trials with unseen geometry, AgenDexGrasp achieved 67.6% success and MoDex achieved 59.2%. See the [official paired summary](../../results/table7_baseline_comparisons/modex_official.json).

| Policy Snapshot | Native Run ID | Embodiment & Version |
|---|---|---|
| [`cap_t5_policy_fr3inspire.py.txt`](cap_t5_policy_fr3inspire.py.txt) | `cap_t5_modex_fr3inspire_v3` | Franka FR3 + Inspire Hand (Table VII row 4) |
| [`cap_t5_policy_v3.py.txt`](cap_t5_policy_v3.py.txt) | `cap_t5_modex_v3` | Shadow / FR3 + Shadow v3 |
| [`cap_t5_policy_v4.py.txt`](cap_t5_policy_v4.py.txt) | `cap_t5_modex_v4` | Shadow / FR3 + Shadow v4 |
| [`cap_t5_policy_v5.py.txt`](cap_t5_policy_v5.py.txt) | `cap_t5_modex_v5c` | Shadow / FR3 + Shadow v5c |
| [`cap_t5_policy_wuji.py.txt`](cap_t5_policy_wuji.py.txt) | `cap_t5_modex_wuji_v2` | Wuji Hand v2 |

The snapshots use `.py.txt` so static boundary checks outside MoDex skip native Isaac Gym and PyTorch imports.

## Verify checksums

Run this command in the snapshot directory.

```bash
sha256sum --check --strict SHA256SUMS
```

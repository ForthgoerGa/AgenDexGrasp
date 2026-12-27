# Table V policies for 504 robot configurations

The Modular G1 evaluation uses one frozen policy for each of five tasks. Each policy uses the same entry point across all variants and tiers. `manifest.json` records the source digests and links the policies to `experiments/modular_table_v/settings.json`. See `results/table5_modular_scale/README.md` for the evaluation results.

| Task | Source | Policy SHA-256 prefix | Selection basis |
| --- | --- | --- | --- |
| T3 | `modular_t3/entries/t3_clutter.py` | `7cd365d78617` | Retained incumbent |
| T5 | `modular_t5/entries/t5_multi.py` | `bf667b600f54` | R17, 230 of 270 matched training cases |
| T6 | `modular_t6/entries/t6_bimanual.py` | `9fa72c13b0ae` | Retained incumbent |
| Box | `modular_t7_in_box/entries/t7_in_box.py` | `9dcdc243c699` | Retained incumbent |
| Cabinet | `modular_t7_in_cabinet/entries/t7_in_cabinet.py` | `770848c4fd29` | R34, shared by Standard and Clutter |

## Training comparisons

T5 R17 succeeded in 230 of 270 paired training cases. The baseline succeeded in 229. R17 improved one case and lost none. The comparison includes one reserve case selected in advance to replace a case lost to an infrastructure failure.

Cabinet R34 and the baseline each succeeded in 225 of 270 Standard v1 cases. R34 gained five successes and lost five. In Clutter v2, R34 scored 219/270 against 218/270 for the baseline, with six gains and five losses. Each pilot used 14 target groups across 270 rigs. These counts cover the two training pilots. Table V uses the v3 front-half profile, which covers only the front half of the shelf.

## Verify the snapshot

Run this command in `policies/modular_cross_embodiment/` to check every file listed in `SHA256SUMS`.

```bash
sha256sum --check --strict SHA256SUMS
```

For each policy in `manifest.json`, set `policy_directory` to the directory in its `path` field relative to this archive. Compute `cap_sandbox_train.digest(cap_sandbox_train.snapshot(policy_directory))` and compare it with `policy_sha256`. Check the SHA-256 of the settings file against `settings_sha256`.

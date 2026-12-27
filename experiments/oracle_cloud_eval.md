# Independent surface cloud evaluation

The split owner runs [oracle_cloud_eval.py](oracle_cloud_eval.py) in the approved Isaac runtime. Assign separate owners to authoring, training validation and formal evaluation. The frozen worker accepts one reviewed policy snapshot, a locked schedule and the independent screening record. Use the interactive training RPC only for training.

## Conditions

Use ORACLE_CLOUD v2 at 120 Hz with the surface sampler pinned by [oracle_cloud_plan.py](oracle_cloud_plan.py). Each tick, the simulator projects complete visual surfaces. The policy receives anonymous target masks, the environment surface and measured joint positions with static calibration. Single-arm tasks mount one calibrated embodiment. T6 mounts two matching embodiments. Evaluate camera occlusion and transfer to measured point clouds separately.

The v2 limit is 3,600 actions per episode, or 1,320 for T6. Recovery counts toward the same limit. Score each episode once with at least 480 steps and the original one-second hold. Report any difference from the comparison method's budget.

## Prepare the owner files

Start with a disjoint, authorized object partition. Keep training assets and all their companions in validation fold 3. Use the pinned xhand_v1 catalog and the [task rules](task_objects/README.md). Record the candidate order, settled measurements, counts of excluded and pending scenes, object lineage, exposure checks, robot calibration, runtime and source revision. Verify the frozen archive with `sha256sum --check --strict SHA256SUMS` in its directory. The policy root contains entries and skills. Only the evaluator has access to private plans, simulator files and episode bundles.

Lock one JSON schedule per task, hand and split before dispatch. Its SHA-256 must reach each worker through the approved dispatch record. Each schedule has the following fields.

| Field | Value |
| --- | --- |
| task | T3, T5, T6, T7_in_box or T7_in_cabinet |
| hand | xhand, shadow or wuji |
| split | train or sealed-test |
| controller | incumbent or candidate |
| profile | task-general-v1 for T3 and T5, t6b-side20-v1 for T6, box-min20-v1 for Box, cabinet-front-half-v3 for Cabinet |
| policy_sha256 | cap.digest of the frozen cap.snapshot |
| protocol_sha256, sampler_sha256 | exact v2 protocol and sampler file digests |
| screening_sha256 | SHA-256 of the owner's screening evidence |
| slots | 1,000 rows with slot, asset_id, seed and variant |

Use slots 1 through 1,000 in order. Generate distinct seeds with `eval_suite.episode_seeds` and use `oracle_cloud_plan.layout` for the layout. Allocate 500 slots to each variant. T5 uses 1,000 `t5-pair-v1` pairs.

- For T6, keep 500 `6A_handled` and 500 `6B_handle_free` slots. Check raw handle-free collision pieces with `t6b-side20-v1/gate.py` before building the carrier.
- For Cabinet, apply `cabinet_front_half_v3.prepare_scene` before reset and `cabinet_front_half_v3.general_scene` after settling.

Use a distinct seed whenever an asset appears in multiple scenes. Lock the same policy and controller on both splits. A digest alone cannot establish the origin or completeness of screening evidence. Verify that evidence with the split owner before release.

## Execute and reconcile

```sh
python3 -B experiments/oracle_cloud_eval.py \
  --plan "$OWNER_PLAN" --plan-sha256 "$PLAN_SHA256" --screening "$SCREENING_RECORD" \
  --policy-dir "$FROZEN_POLICY" --policy-python "$ISOLATED_PYTHON" \
  --output "$PRIVATE_RUN" --shard 0 --shards 4 --check-only
```

The check validates files and sharding without opening any catalog or starting a simulator. For an authorized sealed run specify `--allow-sealed-test` as well. After approval by the independent operator, omit `--check-only` to run a partition. Use a single owner ledger with file locks across workers, or assign disjoint partitions to distinct owners with a central dispatch ledger. A shard index is zero-based. Give each worker its own Isaac runtime and cache paths.

Keep the full eligibility ledger and signed telemetry bundles with their owner. A completed policy failure contributes to the denominator. A started slot without a receipt requires owner reconciliation. Check the bundle and late writes before issuing a repair under the same identity. A screening mismatch or missing geometry is unresolved. Never replace a slot because of a policy outcome. Verify policy and plan digests, episode identity, runner isolation and offline judge parity before reporting aggregate wins, valid attempts, missing slots and confidence intervals.

The opt-in cloud receipts preserve sensor metadata and a separate SHA-256 and byte count per point buffer. Replay of raw points requires the owner's original scene and pinned sampler. The policy sees full buffers at every tick. Other observation tracks retain their original audit representation.

# Modular G1 Table V

[settings.json](settings.json) defines the five-task evaluation. Record its exact SHA-256 digest and Git revision in the independent run lock. Keep object lists, exposure records and scene assignments on the private controller. This directory contains the public rules and commitments. Each task uses one frozen policy for all variants and tiers.

## Before control

1. Call `load_settings(expected_sha256)` on the reviewed checkout. Use the
   registered roster and screening hashes with [the original scheduler](../modular_eval.py).
   The roster, split, screening and schedule use the scheduler's compact JSON digest.
   Seen refers to the training rigs. All objects must satisfy sealed evaluation rules.
2. Call `verify_binding(config, task, binding, slots)` for each task. Use the short task
   name in the binding. Each slot contains only zero-based `position`, `index`,
   `seed`, `rig`, short `tier` and short `variant`, in original schedule order.
   Tier 3 and Tier 4 use the same 250 Seen controls. Keep their compiled scene digests.
3. Apply the [catalog and geometry gates](../task_objects/README.md) before policy
   execution. Precommit assignment order and verify all object roles against prior
   exposure. Only Cabinet permits reuse across distinct initial seeds. Its profile
   retains the standard pose, moves the clutter target before settling, then checks
   the front-half boundary and extraction clearance. Keep collision, force, spill
   and success rules unchanged. Report this easier placement separately from
   earlier full-depth runs.
4. Verify the profile handshake, runtime, object and robot digests, policy source,
   and isolation independently. Compute scene commitments using the same effective
   budget as the worker. For Cabinet, prepare the scene once for the survey and
   pass the original case to the worker. Lock every surveyed scene before rollout.
   The public checks grant no access to sealed evaluation. Obtain independent approval before running it.

## Reporting

Use [the operator](../modular_eval_operator.py) and the append-only attempt journal.
Reconcile outstanding attempts before retrying infrastructure faults. A policy
failure counts as a valid loss. Preserve invalid and missing slots, exclusions,
repeats and retry counts. Keep the complete 45-cell audit even when reporting
only five rows.

After checking the independent batch and its evidence, call `combine(config, cells, policies)`. Supply integer counts for each task, variant and tier and the pinned policy digest for each task. The function pools wins and valid episodes and returns exact fractions. Subtract valid episodes from scheduled episodes to find the gap. Count invalid and pending slots separately. Publish only complete runs. Round after computing the unweighted mean across tasks.

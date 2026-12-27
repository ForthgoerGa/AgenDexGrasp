# Task-level object selection

[membership.txt](membership.txt) records training membership for Modular and PC-Transform. Each T5 candidate in the pinned `xhand_v1` training index appears once in sorted asset ID order. Each full line holds 50 IDs. Read two characters per ID, first T3 and then Cabinet. `G` means general, `C` means challenging and `-` means ineligible.

The tool checks the source file and the ordered ID checksum before decoding. It exports the table to `outputs/task-objects.tsv`. Pin the Git revision and all applicable manifests for each batch. The original [rules](task-general-v1/rules.py) and [height gate](cabinet-h20-v1-reference/gate.py) reproduce Cabinet v1. The parent manifest fixes the input index, training split and hashes of all five projections.

| Task | Catalog selection | Required scene check before any action |
| --- | --- | --- |
| T3 | 71,948 general targets with shortest side at least 20 mm | Use the original clutter tiers and folds. |
| T5 | 89,278 candidates | Apply rules.t5 to the scaled t5-pair-v1 scene summary. Both targets must have every side at least 25 mm. |
| T6B | Original handle-free candidates | Run [t6b-side20-v1](t6b-side20-v1/gate.py) on raw target collision pieces before building the carrier. |
| Box | 33,898 general and 12,496 challenging targets fitting both variants | Apply [box-min20-v1](box-min20-v1/gate.py) to the original target collision bounds before dropping it. Keep shortest side ≥ 0.020 m. |
| Cabinet | 6,361 v2 candidates fitting both variants | Apply the [settled scene gate](cabinet_clearance.py) before the first action. |

Cabinet General uses the [cabinet-clearance60-v2 manifest](cabinet-clearance60-v2/manifest.json).
Pass `outputs/cabinet-clearance60-v2/Cabinet/train_feasibility_v2.json` as the training feasibility index.
The original TSV and task-general-v1 lists remain pinned for reproducing v1.
With sorted collision sides s ≤ m ≤ b in millimetres, require 30 ≤ s ≤ 50, b ≥ 50,
b < 2m and m ≤ 1.8s. Apply the same rule on the independent evaluation side.

The Isaac RPC environment defaults to `AG_CABINET_PROFILE=cabinet-clearance60-v2`.
After settlement, require target height ≥ 20 mm and strictly more than 60 mm on
each side along the straight extraction path to the opening. Use world extrema
of transformed collision vertices. Check both side walls and every other object
whose X interval intersects the path from the opening to the rear of the target.
A lateral overlap closes the path. This conservative check uses the full projected
footprint regardless of obstacle height. General excludes these scenes before control.
For all-scene runs or preflight set `AG_CABINET_PROFILE=all` on a separate server.
Non-RPC launchers must apply `general_scene(scene, initial)` to the reset snapshot.
Keep incomplete measurements pending and classify valid exclusions as Challenging.
Pin the profile in the run identity and retain separate counts for excluded scenes.
The scene key includes parent, version, split, tier,
target, seed and variant. Keep measurement receipts with their split owner. Lock the eligible
scene order before running policies. Report prior batches separately.

The independent evaluation owner applies the same rules to its own split. Only train IDs
appear here. Preserve the original split, exposure ledger, tiers, configurations and judge.

### Optional Modular G1 Cabinet condition

A dedicated bridge can select the [front half of the shelf](cabinet-front-half-v1/manifest.json)
with `AG_CABINET_PROFILE=cabinet-front-half-v1`. Use `--profile cabinet-front-half-v1`
for validation lanes. The default remains `cabinet-clearance60-v2`. Use the same v2
training index and pin both manifests. Stage both Python gates from `experiments/task_objects/`.
For a non-RPC reset, call `task_objects.cabinet_front_half.general_scene(scene, initial)`.

Apply the v2 checks to both variants. At the settled reset, the largest world X
coordinate of the target collision vertices must also be at or before the shelf
midpoint (0.630 m for a 0.460 m opening and a 0.340 m depth). Compare without
rounding. The split owner can use `target_depth(scene, initial)` to record the two
coordinates before control. Keep missing measurements pending and count deeper
placements separately. Lock fresh eligible scenes and record the profile in the
run identity. Use a dedicated worker pool and receipt archive for each profile.
The selection changes placement difficulty. Report it separately from full-depth
Cabinet results and preserve the original judge, variants, objects and rig split.

### TRAIN-only front-half clutter condition

The [front-half clutter v2 profile](cabinet-front-half-clutter-v2/manifest.json)
is a separate TRAIN-only condition for `cabinet_clutter`. Set
`AG_CABINET_PROFILE=cabinet-front-half-clutter-v2` on a dedicated Modular G1
worker. Before settling, the bridge translates only the target along X until
its rear collision vertex is 5 mm in front of the shelf midpoint. After
settling, all target vertices must lie between the opening and the midpoint,
inclusive. The original C60 gate still applies. The
profile rejects sealed evaluation and standard Cabinet scenes. Keep its scene
order, receipts and counts separate from front-half-v1 and full-depth C60.

### Modular G1 Cabinet front-half replication

The [v3 manifest](cabinet-front-half-v3/manifest.json) pins both pilot rules
for an independent replication. It reuses the C60 object list. A dedicated
bridge can opt in with `AG_CABINET_PROFILE=cabinet-front-half-v3`. Select the
same profile on validation lanes. The default remains C60. The v2 clutter
pilot retains its TRAIN-only restriction.

| Variant | Before reset | After settling and before control |
| --- | --- | --- |
| Standard | Keep the original target pose | Apply C60 and require the rear vertex to be at or before the midpoint |
| Clutter | Translate only target X to put its rear vertex 5 mm before the midpoint | Apply C60 and keep the entire target between the opening and midpoint, inclusive |

For a survey, call `task_objects.cabinet_front_half_v3.prepare_scene` once
on the original compiled scene **before** calculating `common_scene` and
resetting the simulator. Apply `general_scene` to that result and its settled
state. During execution, pass the original case to the bridge. It performs
the same placement once and tags the prepared scene with the profile.
Use the same effective wall time budget for the survey and execution.
Set `cabinet_profile` in the operator manifest to `cabinet-front-half-v3`
and supply a `scene_sha256` for every scene. Pin the v3 handshake and
compare the activated scene digest with the survey before control.
Use `start_episode` for Cabinet. The single-asset RPC cannot apply this
placement and rejects v3 Cabinet requests.
Pin the manifest chain, bridge revision, task and policy in each
independent schedule. Retain the original rig and seed pairing, all physical
limits, clutter and spill checks.

A profile selection grants no access to a split. Independent validation and
a separate frozen evaluation release remain necessary. Keep pilot and
full-depth evidence separate. Record missing measurements, exclusions,
eligible counts and all scheduled denominators for each variant. Report the
reduced depth and the change in clutter placement with any results.
This profile applies only to Modular G1 Cabinet. Single-hand point-cloud
runs and comparisons against full-depth baselines remain outside its scope.

Run from the checkout with Python 3.11 or newer.

```sh
python3 -I -B experiments/task_objects/catalog.py --source "$TRAIN_INDEX"
python3 -I -B experiments/task_objects/catalog.py --source "$TRAIN_INDEX" --outputs outputs
```

Set `TRAIN_INDEX` to the original training feasibility file before either command. The first command verifies the catalog projections. The second exports the table, recomputes membership, rebuilds both filtered indices and checks all hashes before installing missing directories. Existing directories must match exactly.

Treat `outputs/task-general-v1` and `outputs/cabinet-h20-v1-reference` as generated inputs. The exporter copies `legacy-readme.txt` to `README.md` and checks its digest against the public manifest. Keep new revisions in Git. Change the version whenever selection changes and regenerate runner inputs. T6A retains its existing protocol.

For T6B both owners call `gate.general(target["mesh_pieces"])` before policy execution.
Use the original collision pieces in metres. Align the longest axis with Y as in the carrier.
Project the outer 10% at each end onto a 25 by 25 grid of cell centers in the XZ bounds.
Each side must cover at least 125 cells independently. Count overlapping pieces once.
Keep valid targets below threshold as Challenging and unresolved geometry pending.
Save the two counts and gate digest with the split owner. The bounding box index alone
cannot determine this membership. Lock the selection before rollout.

For Box, the same command derives the training lists from the pinned source and gate.
Pass `outputs/box-min20-v1/Box/train_feasibility_v2.json` as the feasibility index for Box runs only.
The two sorted lists in that directory extend the original TSV. The independent evaluation owner
applies `gate.general` to its own eligible targets before rollout. Treat invalid geometry as pending.
Preserve distractors and report the challenging stratum and previous evaluations separately.

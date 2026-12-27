Task General v1
2026-12-19

Modular G1 and PC-Transform use the same manifest.json and rules.py.
SHA256SUMS covers the manifest, rules and derived files. Publish a new
version for any change to the thresholds. Compare dimensions in metres.
Convert to millimetres only for display.

T3
Select the primary target using bbox_extents_m in train_feasibility_v2.json.
Its shortest side must measure at least 20 mm. Keep both density groups
of 9 to 15 and 16 to 25 objects.

T5
Build each t5-pair-v1 scene under the original rules. Before the policy
runs, call rules.t5(scene_geometry_summary(scene)) for each pair and pose.
All three sides of each scaled target must measure at least 25 mm.
Exclude protected objects from this check. Use T5/candidates.txt only
as the initial pool.

Cabinet
The object must fit both single-object and clutter scenes. Sort its sides
as s <= m <= b. Require 30 mm <= s <= 50 mm, b >= 50 mm, b < 2m and m < 2s.
Select primary targets from Cabinet General v1 and exclude s > 50 mm.
Keep scenes with 1 object or 4 to 5 objects. For T7, use seed % 3 == 1.

T3 and Cabinet each use their own train_feasibility_v2.json, general.txt
and challenging.txt. Report missing geometry and exclude those cases
from both subsets. Keep T6 and Box unchanged.

Keep the xhand_v1 split, folds, exposure records and rig quotas. Keep
backgrounds, difficulty proportions, simulation, physics, judging, time
limits and observations fixed. Start a separate training batch for each
version. Compare policies on the same scenes. Retain previous batches
and all valid failures.

Keep train and sealed-test disjoint. Training reads only train. The
independent evaluator applies the same geometry rules to unseen assets
in isolation. Fix seed order and groups before execution. Never select
objects by policy outcome. Report denominators and coverage separately
for General, Challenging and the original protocol. Cite the geometry
bounds and version in the paper.

# Tasks, observation tracks, and verification levels

## Tasks and suites

| ID | Scope | Primary focus | Release status |
|---|---|---|---|
| `T1` | General 6D grasping | The hand approaches one rigid body from above. If an obstacle blocks that path, the hand approaches from the side. | `ready` (`entries.t1_general`) |
| `T2` | Functional grasping | The grasp must remain stable and keep the functional opening clear. | `declared` |
| `T3` | Grasping in dense clutter | The simulator drops 9 to 15 or 16 to 25 items at random. Check target visibility. The hand must neither pick up extra items nor cause a spill. | `ready` (`entries.t3_clutter`) |
| `T4` | Tiny object grasping | Check penetration and simulation substep resolution for thin plates or nuts under 15 mm. | `declared` |
| `T5` | Multi-object grasping | One hand grasps 2 to 6 objects at once. The support graph records direct and indirect support. | `ready` (`entries.t5_multi`) |
| `T6` | Bimanual grasping | Both hands must maintain contact with carriers with handles (`6A`) or without handles (`6B`). The judge records load share and tilt. | `ready` (`entries.t6_bimanual`) |
| `T7` | Multiple scenes | The [suite](../protocols/suites/t7_multiscene.toml) covers tabletop, shelf and deep box. | `suite_defined` |
| `T7_in_box` | Deep box | [Box extraction](../protocols/tasks/t7_in_box.toml) | `ready_v1` |
| `T7_in_cabinet` | Shelf | [Cabinet extraction](../protocols/tasks/t7_in_cabinet.toml) | `locked` |
| `T8` | Multiple robot hands | Compare signed robot hands under paired initial conditions. | `declared` |
| `T9` | Dynamic scenes | Intercept moving targets, including objects on a conveyor, using only observations available at each step. | `declared` |

## Frozen tabletop training profile

The [tabletop_v1 protocol](../protocols/environments/tabletop_v1.toml) fixes the same T1, T3, T5 and T6 training layouts for standard XHand and ShadowHand right hands. T6 adds a simulated left XHand. These fixtures leave the benchmark release and shared dataset split unchanged. See [Environment verification](../experiments/tabletop/README.md#frozen-training-environment) to check the version lock, scene identity and replay data.

## Policy entry points and runtime configuration

- The task modules `t1_general`, `t3_clutter`, `t5_multi`, `t6_bimanual`, `t7_in_box` and `t7_in_cabinet` expose `entries.<module>:run_episode` through the public SDK.
- Set `AG_XHAND_V1_ROOT`, `AG_ROBOTS_ROOT`, `DEXGRASP_KIT` and `ISAAC_SIM_ROOT` at runtime for private datasets, robot URDFs and headless simulation. Never commit local paths or private host identifiers.
- For `L2`, load archived PhysX traces with `TrustedEpisodeRecord.load_legacy_pilot_bundle`. Run `EpisodeJudge` offline and compare its verdicts with the original verdicts.

## Observation tracks

- `G0` provides settled object geometry and poses at `obs_seq == 0`. Later observations contain only proprioception.
- [G1](#g1-frozen-policy-observations) provides live object geometry, poses and conditional privileged physics for frozen policies.
- `PC0` returns separate target and environment point clouds at reset. Both use one camera view and world coordinates in metres. The robot occludes objects, but the simulator discards points on the robot. Later frames contain only proprioception.
- `V_M` provides calibrated RGB-D frames, proprioception, and a target mask handle. It omits ground-truth poses.
- `V_L` provides calibrated RGB-D frames, proprioception, and a natural language instruction.
- `REAL` provides hardware sensor streams that match `V_M` or `V_L`. It may include tactile summaries.

### G1 frozen policy observations

The [G1 physics contract](../protocols/tracks/g1_physics.toml) supplements the [frozen track definitions](../protocols/tracks/tracks.toml). It defines the fields that frozen CaP policies can read through the SDK and evaluation MCP. A policy may use any subset of the fields available in the current simulation snapshot.

The [504-embodiment modular evaluation](../policies/modular_cross_embodiment/manifest.json) uses G1. The 10-task single-embodiment policies and the 80-embodiment cross-embodiment policies use only the [surface point-cloud contract](../protocols/public/oracle_cloud_v2.toml).

- `task.describe` returns the task ID, episode handle, track, mode, budgets, target, forbidden and protected handles, robot names, public embodiments, joint names and limits, control frequency and table height. Confined tasks may include fixture geometry, an extraction box and a minimum extraction height. The G1 instruction is empty.
- `observation.read` returns the observation sequence, simulation time, track, source, validity, uncertainty and remaining budgets. Each robot reports joint positions and available velocities. G1 leaves joint efforts unset. Every object has an episode-local handle, role, local vertices, bounding box extents and current world pose, including occluded objects. Repeated reads do not advance physics.
- `action.submit` returns the action ID, acceptance, applied tick and reason. `episode.give_up` ends the episode and returns an unsuccessful early termination summary. The offline judge runs separately.

When the snapshot contains object linear velocities, the projector adds one `g1_physics` sensor. Without them, the G1 sensor list is empty. The following fields supplement the common sensor metadata.

| Keys | Fields | Meaning |
|---|---|---|
| Robot name | `hand_upward_force_n`, `hand_net_force_n` | Upward force and net force magnitude in newtons |
| Robot name | `hand_contact_targets` | Object handles in contact with each hand |
| Object handle | `mass_kg`, `linear_velocity_m_s` | Object mass and three velocity components |
| Object handle | `external_support_n`, `fixture_contact_n` | External support and fixture contact loads in newtons |
| Robot link name | `link_contact_forces_n` | Three force components in newtons per robot link. The map is empty if link names or forces are missing or their lengths disagree. |

Only G1 receives these physics maps. Scene links are excluded from the robot link map. The projector withholds the raw scene force array, friction, center of mass, asset and family IDs, split and seed. Hardware deployments need separate perception, calibration or sensing to estimate the privileged quantities.

## Asset splits for `xhand_v1`

All tasks and suites use the split in `assets/splits/xhand_v1_spec.json` or the external dataset at `AG_XHAND_V1_ROOT`.
- Keep `asset_id`, `base_model_id`, `parent_id`, and `group_id` disjoint across splits.
- Assign each axis-rescaled variant to the same split as its `base_model_id`.
- Group assets by `group_id` to create validation folds within `train` only.
- Include only public Tier-0 synthetic recipes in `assets/catalog_tier0.json`.

## Verification levels

- `L0`. Before execution, verify the asset, split, URDF SHA-256 digest, collision aliases, and code digests.
- `L1`. Use negative tests to check the subprocess sandbox, observation projection, token revocation, and separation of `eval` and `dev` MCP tools.
- `L2`. Check that `dg_judge` reproduces the original verdicts from saved hash-chained bundles without running the policy.
- `L3`. Check cold-reset consistency and load sharing between hands. Compare results for `N=1` and `N=K` to verify batch invariance.
- `L4`. Evaluate frozen policy bundles on sealed splits. Report the full sample count and all seven cost dimensions.
- `L5`. Change one factor at a time. Test transfer between geometry tracks `G0` and `G1` and vision tracks `V_M` and `V_L`, between robot hands, and between simulation and hardware.

# xArm7 tabletop

This training profile pairs an xArm7 with a standard XHand or ShadowHand right hand. T6 adds a second xArm7 with a simulated left XHand. Viser and the Python scene builder both default to XHand and PC0. Viser starts with 12 items. The scene builder starts with one bottle. G0, G1 and PC0 use the same physical scene.

## Frozen training environment

The [tabletop_v1 profile](../../protocols/environments/tabletop_v1.toml) sets the robot installation, physics settings, layout order and PC0 calibration. The [version lock](../../protocols/environments/tabletop_v1.lock.json) ties the profile to the shared split specification, four task protocols, three observation tracks, asset file hashes, camera samples and 26 compiled training fixtures. It omits private asset paths and object lists.

Include `protocols/` and `assets/splits/xhand_v1_spec.json` when you package a trusted worker.

Run the first two commands on a clean checkout. They need no private assets. After you install the training fixtures and settled snapshots, load the environment and run `verify.py`.

```bash
python3 -I -B experiments/tabletop/tabletop_spec.py
python3 -I -B -m unittest discover -v -s tests/replay -p 'test_tabletop_protocol.py'
source outputs/tabletop/env.sh
"$PY" -Bu experiments/tabletop/verify.py
```

The trusted worker checks the version when it compiles the scene, resets the simulator and binds observations. The projector accepts only the scene instance bound to the episode. Keep training assets read-only while the worker runs. Restart the worker after you replace the asset cache.

| Field | Meaning |
|---|---|
| `environment_id` | `tabletop_v1` identifies the training profile. |
| `environment_sha256` | The canonical hash of the version lock covers the profile, reference fixtures and applicable protocol hashes. |
| `scene_sha256` | This hash covers physical inputs. Changing the hand changes the hash. Changing the camera, policy or observation track leaves it unchanged. |
| `contract_sha256` | This hash covers each fixture's embodiment fields, budget, instruction and task metadata, including roles, lineage and evaluation parameters. |
| `joints_sha256`, `sha256` | New scored replays record the hashes of measured joint trajectories and object trajectories, respectively. |

For each run, record the profile version, backend build, sample, source lineage, seed, hand, scene hash, observation track and camera seed. To compare hands, use the same sample, source lineage and camera seed.

Use an unlabelled legacy file for offline preview only if its scene hash matches an approved fixture. These files cannot establish which version an evaluation used. CPU Tier-0 uses synthetic fixtures for development.

If you change a locked physical setting, evaluation rule, fixture or observation contract, give the new profile a distinct name and verify its reference data independently. Keep `tabletop_v1` available for replay. You can change the policy or inspection camera without creating a new profile.

Before comparing physics engines, check that each simulator adapter validates the same inputs and supplies its own reset, observation and contact evidence.

## Ownership and reproducibility

- `environment.py` caches the workbench, mounts, robot identities and home joint angles. For each hand, T1, T3 and T5 share one installation. T6 changes the mounts but keeps the workbench. The simulator and viewer use the compiled workbench meshes. Mount decorations affect only the rendering.
- `scene.py` combines the installation, layout and task rules. Both compilers use `dg_tasks.tabletop_task_rules` for T5 and T6. Keep thresholds and contact criteria out of the viewer and renderer. `layouts.py` derives collision and visual transforms, mass and inertia from the same source object.
- `catalog.py` checks the pinned `xhand_v1` training split for every task and hand. The four reference bodies are fixed training examples. Copies and scaled variants inherit the source IDs, group and fold. One layout can include several groups. These examples cannot establish held-out performance.
- `identity.py` excludes the camera, observation track and execution mode from the scene hash. `settle.py` records the reset. `capture.py` projects a live snapshot or checks a cached reset before preview. Rebuild any legacy cache that lacks a matching fingerprint. Scored runs never take state from the viewer.
- The batch runner uses the seed modulo the layout count to select a layout. The batch seed also fixes the PC0 camera seed. PC0 hashes cover the exact `float32` bytes. Compare hashes within the same runtime. Across machines, also compare pixel indices, labels and coordinates. Never round point clouds for scoring.

## Run the viewer on the configured host

Run these commands at the repository root. Keep the local environment script in `outputs/`, which Git ignores.

```bash
source outputs/tabletop/env.sh
"$PY" -B experiments/tabletop/verify.py
bash experiments/tabletop/run.sh
```

Viser listens on loopback port 8128. Each client has separate controls. Change the hand or sample to keep the same camera rig. Draw a new episode to regenerate all camera poses and select one camera.

Choose `Palm` with `Scene only` to inspect the palm. Choose `Camera` with `Clouds only` to inspect the current camera's point clouds. By default, orange points show the target and blue points show the environment. Select `Target only` or `Environment only` to inspect one cloud. The download includes both.

The green camera supplies the policy view. Selecting an orange camera for inspection leaves the policy view unchanged. Download the inspected view as an NPZ file under `Point clouds and export`. The settings JSON under `Workbench, joints and objects` contains privileged data. It includes all twelve camera transforms and optical tilt angles, plus object poses and masses. Keep both downloads out of policy inputs.

## Physical setup

Call `build_scene(hand, sample)` in `scene.py` with `xhand` or `shadow`.

- T1 uses `bottle`, `mug`, `cellphone` or `bowl`. Each sample keeps its reference initial pose, scale, mass, principal inertia and convex parts.
- T3 uses copies of the T1 objects in two fixed layouts with jitter, `clutter12` and `clutter20`. The first three objects are the target, the forbidden object and the protected object, in that order. The rest are distractors.
- T5 samples `multi2` through `multi6` place two to six scaled targets beside a protected phone. One arm must lift every target. PC0 combines all visible target points into one anonymous cloud.
- T6 places the right mount at (0, −0.36, −0.10) m with yaw +60° and the left mount at (0, +0.36, −0.10) m with yaw −60°. Both arms use the same home angles. The simulated left hand mirrors the standard XHand. `carrier` uses a scaled 225 mm bowl with two procedural grips. Both grips count toward mass and appear in collision geometry and rendering. `handle_free` uses a 275 mm bowl without grips.

The tabletop spans x = 0.12 to 0.94 m and y = −0.50 to 0.50 m at z = 0. The single-arm base sits at (0, 0, −0.100) m. The floor sits at z = −0.530 m. The mount adapter preserves the original 90° transform. The ShadowHand adapter has a 20 mm offset.

`ARM` and `FINGERS` in `environment.py` read the joint targets in radians from the profile. The XHand palm origin is (0.250, −0.180, 0.320) m. The ShadowHand palm origin is (0.270, −0.180, 0.320) m. Both local palm normals, +X and −Y, point down in world coordinates. The fingers stay slightly flexed. The simulated mounts have no hardware calibration.

PhysX disables gravity and self-collision for the robot. Viser reads the cached state after 240 steps at 120 Hz. The live projector uses the simulator's reset snapshot. Rebuild the cache after any geometry or pose change.

## Single-view observation

On the trusted host, use `TabletopCompiler(hand, sample)` from `scene.py` and `TabletopProjector()` from `capture.py`. Select the `train` split, the matching task ID and `ObservationTrack.PC0`. Keep this directory on the host import path only.

By default, the projector draws a new 31-bit camera seed when it binds an episode. The simulator seed alone does not determine camera poses. Record `projector.draw_seed` for replay. To repeat a view, use `TabletopProjector(camera_seed=42)`.

The arm base sits at x = 0. Each camera samples a position 43 to 66 cm above the tabletop in its assigned zone.

| Cameras | Table edge | Distance beyond edge | x coordinate |
|---|---|---|---|
| C01 to C06 | Far | 7 to 18 cm | 1.01 to 1.12 m |
| C07 to C09 | Negative Y | 6 to 18 cm | 0.73 to 0.93 m |
| C10 to C12 | Positive Y | 6 to 18 cm | 0.73 to 0.93 m |

Each consecutive group of three cameras uses one downward tilt per band, measured from horizontal. The bands are 38° to 48°, 49° to 56° and 57° to 65°. The sampler shuffles the bands and draws new angles each episode. Azimuth and roll also vary. Each pinhole camera has a 640 × 480 frame and a 78° vertical field of view. The sampler requires all four tabletop corners in frame.

To see the layout, select `Top` and enable `Show cameras and IDs`. Seeds from earlier camera layouts produce different poses.

The simulator chooses one camera uniformly at random. Embree traces rays against visual triangles to compute the first hit depth at each pixel. The projector simplifies large visual meshes and adds no sensor noise.

The point clouds include only hits on the tabletop or scene objects, including obstacles, at world z ≥ 0. The arm, hand and mounts block rays. The projector discards hits on them and leaves those depth pixels empty. The policy, viewer and NPZ export use the same filtered data. The full 3D viewer still shows the robot.

At tick 0 and observation sequence 0, PC0 returns two arrays of visible points in world coordinates, in metres. A point belongs to the target cloud if the first hit is on an instance in the task's target indices. The environment cloud contains the tabletop and all visible non-target objects. A distractor stays in this cloud even if it uses the same asset as the target. If the target is fully occluded, the target cloud is empty. The projector never switches views or adds hidden geometry.

```python
sensor = client.read_observation().sensors[0]
target = sensor.target_points_world_m
environment = sensor.environment_points_world_m
```

If your code reads `points_world_m`, switch to the two tuple properties above. Their packed forms are `target_xyz_f32le` and `environment_xyz_f32le`. Each point uses three little-endian `float32` values.

The digest covers the target byte count, target bytes and environment bytes in that order. Encode the count as an unsigned little-endian 64-bit integer.

The simulator supplies target segmentation. It keeps meshes, object poses, instance IDs and alternate views private. Later frames contain only robot feedback. The probe in `probe/entries` checks both arrays in a subprocess and stops before grasping.

The viewer's NPZ file stores the inspected view.

| Fields | Contents |
|---|---|
| `environment_id`, `environment_sha256`, `scene_sha256` | Profile name, version lock hash and physical input hash |
| `target_xyz_world_m`, `environment_xyz_world_m` | Visible points in world coordinates, in metres |
| `target_pixel_ids`, `environment_pixel_ids` | Row-major pixel indices |
| `depth_m` | Optical Z in metres, with zero for excluded pixels |
| `K`, `T_world_camera` | Camera intrinsics and camera pose in world coordinates |
| `camera`, `downward_tilt_deg`, `policy_camera`, `seed` | Inspected camera, downward tilt, policy camera and seed |

The camera axes point right, down and forward.

## Preparation and cache regeneration

The preview requires NumPy, SciPy, trimesh, fast-simplification, embreex, Viser and Pillow 10.1 or later. Set `AG_XHAND_V1_ROOT` to the approved training split. Set `REFERENCE` to the cross-hand preview and `STANDARD_XHAND` to the standard right-hand URDF. Keep the meshes beside the URDF. Run the preparation commands only when you build the local asset cache.

```bash
export AG_ROBOTS_ROOT="$PWD/outputs/tabletop/robots"
export PYTHONPATH=$(echo "$PWD"/{packages,trusted}/*/src | tr ' ' ':')
python -B experiments/tabletop/prepare.py "$REFERENCE" "$STANDARD_XHAND"
```

If you already have a verified single-arm cache, run `"$PY" -B experiments/tabletop/prepare.py --left-only` to prepare just the left hand. For resets and live runs, use a GPU host with Isaac Sim 6. Set `PY` to that environment's Python interpreter. Write each partial `--samples` run to a separate file.

```bash
source outputs/tabletop/env.sh
export PYTHONPATH="$(echo "$PWD"/{packages,trusted}/*/src | tr ' ' ':'):$PWD/experiments/tabletop:${PYTHONPATH:-}"
"$PY" -B experiments/tabletop/settle.py --out outputs/tabletop/settle.json
"$PY" -B experiments/tabletop/verify.py
"$PY" -B experiments/tabletop/preview.py --out outputs/tabletop/grid.png
"$PY" -B experiments/cap_batch.py --out outputs/tabletop/pc0-reset --engine isaac \
  --observe-only --track PC0 --tasks T5 T6 --hands xhand shadow --workers 2 --seeds 0 1
```

`preview.py` shows the robot through inspection cameras. It supplies no policy observations. The live PC0 command checks only resets and observation transport.

For a scored run, select G0 or G1, omit `--observe-only`, supply a separate `--policy-python` and use a fresh output directory. CPU batch mode supports only synthetic Tier-0 fixtures.

Keep local launchers, environment variables, asset files, manifests and generated outputs out of version control.

## Cross-hand replay

Use one G0 or G1 results directory with T3, T5 and T6 trials for both hands. Install `imageio-ffmpeg` in the trusted preview environment.

`replay.py` checks the scene and object trajectory hashes. For versioned runs, it also checks the joint trajectory hash. It renders measured joint angles and object poses through an inspection camera. The top row uses XHand as the right hand. The bottom row uses ShadowHand. Each trial ends with its recorded verdict and stays on its last frame.

```bash
"$PY" -B experiments/tabletop/replay.py --run outputs/tabletop/g1 --seed 0 \
  --out outputs/tabletop/g1.mp4
```

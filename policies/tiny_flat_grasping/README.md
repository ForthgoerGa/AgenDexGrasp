# Tiny06 · Curated2000 · round 502

The 2026-12-20 Curated2000 evaluation used these three Python policies. Each right hand uses one policy for both Tiny and Flat objects. The controller selects the mode from observed geometry. The source contains all controller parameters. The original [snapshot](snapshot.json) pins the bytes evaluated for each hand.

| xArm7 installation | Source | Joint order, limits and initial pose | Total joints |
| --- | --- | --- | ---: |
| Wuji | [grasp.py](wuji/entries/grasp.py) | [robot.json](wuji/robot.json) | 27 |
| ShadowHand | [grasp.py](shadow/entries/grasp.py) | [robot.json](shadow/robot.json) | 29 |
| XHand3Cam | [grasp.py](xhand/entries/grasp.py) | [robot.json](xhand/robot.json) | 19 |

The [results](../../results/table3_single_embodiment/tiny_flat_scores.csv) cover simulation only. This archive includes no hardware driver, robot assets or hardware success measurements.

## Verify and replay

From the repository root, use Python 3.11+ with NumPy and SciPy. Select one hand per process. The [adapter](adapter.py) uses the repository's public `dg_contracts` package.

```sh
P="$PWD/policies/tiny_flat_grasping"
(cd "$P" && sha256sum --check --strict SHA256SUMS)
hand=wuji  # wuji, shadow or xhand
export PYTHONPATH="$PWD/packages/dg_contracts/src:$P/$hand:$P"
python3 -B -c 'import adapter; print(adapter.HAND, adapter.ROBOT["joint_names"])'
```

If you have a matching Tiny06 training trace, run this command in the same shell. The [replay script](replay.py) reconstructs full point clouds from local samples and poses. It checks the stream digest and compares each command within 1e-6 rad. Keep traces outside Git.

```sh
python3 -B "$P/replay.py" "$TRACE_NPZ"
```

## Offline integration

Call `adapter.run(read, emit)` once per episode. The returned string is a point-cloud digest. The policy has mutable tuning state, so serialize episodes in each process.

- `read(k)` returns three synchronized arrays at ticks 0 through 480. Supply the full target surface (2048 × 3) and environment (4096 × 3) in metres, followed by measured joint positions in radians. The environment excludes the target and robot. Supply tabletop points around the target. The adapter converts the clouds to little-endian float32.
- The world frame has +Z up and the tabletop at z = 0 m. The arm base is at (0, 0, −0.1) m with aligned axes. Use the selected robot's joint order, with the seven arm joints first.
- `emit(k, goal_rad)` receives 480 absolute joint targets at ticks 0 through 479. For offline inspection, append them to a list. The final observation has no command. Simulation used 120 Hz control and six physics steps per command.

The adapter checks sequence, shapes, finite values and simulation target limits. It provides no timing, collision checks, speed limits or emergency stop. Keep commands offline until the installation, calibration, joint mapping, startup transition, sensor coverage and independent hardware protection have been validated. A partial camera view can change the inferred grasp geometry.

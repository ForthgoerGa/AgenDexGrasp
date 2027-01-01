# Functional Grasp v427 deployment adapter

The controller uses the latest segmented object cloud and encoder angles on each tick. Every attempt starts with a new CPU PhysX planning process. The CLI has no robot output mode. Do not stream a preview to hardware.

## Build from a repository checkout

The authorized v426 or v427 runtime supplies six physics and rig files, three numeric robot models, and the six model and configuration JSON files. Use the directory that contains `_engine/` and `config/`. The public checkout intentionally omits simulator binaries, device files, machine settings and recorded trials. Assembling uses an allowlist and checks all 127 source and resource digests. It uses the code policy in this repository, even when given v426 runtime resources.

```bash
python3 -B policies/functional_grasping/deploy/assemble.py "$FG_RUNTIME" ./fg427-release
cd fg427-release
python3 -B -m pip wheel --no-deps --no-build-isolation --no-index -w ./wheels .
python3 -B -m fg427 --version
```

When using a complete distribution, start in its root and skip assembly. The Python package requires Linux, Python 3.10+, NumPy and SciPy. The separate planner requires a compatible, licensed Isaac Sim 6.0 installation, installed extensions, NumPy and SciPy. Set `FG427_PYTHON` to that Python interpreter or its vendor wrapper. No driver is imported by the planner. Both processes run on the same host. The reference simulations use Python 3.12, NumPy 2.3.1 and SciPy 1.17.0 in the planner.

## Input and preflight

Provide an NPZ with only two numeric arrays. Use `xyz` with 128 to 262144 finite 3D points in metres, and `q` with measured angles in radians, arm first in model order. Use an open right hand. The tabletop is at world z = 0. Use one tracked object with no other obstacles. Pass a JSON request such as the following.

```json
{"text":"包握手柄","command":{"intent":{"region":"handle","thumb_contact":"pad"},"mode":"wrap"}}
```

```bash
python3 -B -m fg427 XHand --input input.npz --request request.json --site site.json --frame world --check-only
python3 -B -m fg427 XHand --input input.npz --request request.json --site site.json --frame world --screen under --out new-preview
```

Use `world` for registered clouds, including the object cloud from AgenDexGrasp's multi-view fusion. Use `camera` and an explicit site for optical coordinates. Exit codes 0, 3 and 2 mean the requested check passed, the planner abstained, or an error occurred. A successful input check does not run the planner. A completed physics preview can still fail when executed.

For read-only captures made by `fg427.recording.capture`, keep the original `input.npz` and `metadata.json` together. The CLI checks that file pair automatically. Use `--metadata PATH` to select the sidecar explicitly if the capture was renamed. The check compares the configuration digest, frame, joint order, normalized cloud and joint angles before any simulation. A standalone NPZ does not identify the camera or site. Verify its origin independently.

After a completed read-only preview, including a refusal with exit code 3, generate a local report.

```bash
python3 -B preview_page.py new-preview --input input.npz --site site.json --out inspection.html
```

Open the HTML file offline to inspect the predicted region, contact timing and sampled reference angles on the two modeled objects. It contains a copy of the normalized target cloud and instruction. Keep it private. Timing and load predictions in the viewer come from 120 Hz simulations. The viewer cannot send commands.

## Hardware boundary

Copy the hand's `fg427/config/*.example.json` outside the package. Supply the measured optical and base transforms to world coordinates, the palm to link 7 mounting transform, table dimensions, joint name mapping, zero offsets, limits, calibrated region confidence threshold and sensor timing limits. The mapping is `driver = sign * policy + offset_rad`. Never guess missing hand couplings or joint limits. Start with the read-only adapter in `read_only.py`. It accepts an existing xArmAPI instance. Its hand callback returns a dictionary of measured radians and a monotonic sample time. The target callback returns a tracked foreground cloud with its original capture time and frame. Repeated images must keep their timestamps.

The host must own a hardware emergency stop, motor watchdog, independent collision and force limits, failure recovery and sustained holding. It must check the complete arm and hand paths before allowing execution. Use the observed worst-case latency of this exact installation. Python and the SDK do not provide a real-time guarantee. The nominal period is 1/120 s. A slower rate changes the physics. Hardware must be commissioned separately before allowing output on both the adapter and the bridge. Every output adapter, including a custom one, must implement `approve_preview(paths, period)` and approve the two complete paths before the first reference. Both preview paths and each new reference must meet site limits. At a fault the bridge stops requesting motion and calls the site's stop handler. The arm and hand SDK writes are sequential. A partial write must stop both systems. At tick 480 the site must take over holding. There is no automatic release or retry. A completed handoff and a lift estimate cannot establish finger contact or physical success. The bridge leaves `verified_grasp` unset.

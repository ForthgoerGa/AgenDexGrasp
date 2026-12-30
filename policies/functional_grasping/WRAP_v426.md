# Functional Grasp v426

v426 adds an explicit tabletop pickup and secondary squeeze to v424 for xArm7 with XHand, Wuji or Shadow right hands. A valid pickup must start on the bench, engage the requested region, lift the entire tool, increase load on a different finger and hold with at least three supporting digits including the thumb. An optional stricter test asks that a previously unloaded finger join after separation.

The implementation follows the staging idea in SimToolReal's pre-lift and post-lift rewards. It uses the v424 code policy and an observation-triggered controller. No learned SimToolReal policy or action recording is required. The original entry point, calibration and full26 benchmark remain unchanged. These are additional single-target experiments. They do not revise the paper's Table III.

## Using the planner

Run the commands below at the repository root. The unit tests and the saved-contact evaluator use NumPy and SciPy and do not need Isaac Sim.

```bash
python3 -B -m unittest discover -s tests/functional_v426
(cd policies/functional_grasping && sha256sum --strict --quiet -c SHA256SUMS)
```

For planning, use the existing restored pure25 CPU PhysX runtime with its calibration, scene files, robot models and external inputs. The process must run from the runtime directory so that v424 can load its frozen hand configuration. Import the restored policy before any older modules of the same name. Initialize Kit as in the v424 runner.

```python
import motor
import rig
import v426

hand = "XHand"
spec, digits = rig.load(hand)
tpl = motor.construct(spec, digits)
planner = v426.Planner(hand, spec, tpl)
request = dict(
    text="包握手柄",
    command={"intent": {"region": "handle", "thumb_contact": "pad"}, "mode": "wrap"},
)
ctrl, info = planner.choose(xyz, None, q, **request, require_verified=True)
if ctrl is None:
    reason = info.get("withheld", "no_plan")
else:
    for t in range(480):
        points, angles, is_new_frame = observe_target_and_joints()
        target_rad = ctrl.step(t, points, None, angles, fresh_cloud=is_new_frame)
        simulate_one_control_interval(target_rad)
```

The two callbacks stand for the host's sensor and simulation loop. Use the same initial observation at tick 0. The returned controller is stateful. Call it in order at 120 Hz and pass current feedback every tick. A reused camera frame must have `fresh_cloud=False`. The nominal command array omits the staged correction. Never execute it as an open-loop plan.

- `xyz` is one segmented target with 128 through 262144 finite XYZ samples in metres. Table height is zero. The planner normalizes the input to 8192 points. The arm and hand use measured radians in model order, arm first. Dimensions are 19, 27 and 29 for XHand, Wuji and Shadow.
- The v424 request format accepts `handle`, `middle`, `left`, `right` or `work`, plus `wrap` or `pinch`. Resolve free text upstream. A call with neither argument uses the legacy handle wrap. The evaluated workload uses handle and middle requests.
- The controller consumes the instruction, observed points, calibration, robot angles and its own past references. It receives no test mass, mesh ID, annotated role, table reactions or true contact forces. The reconstruction scorer and the independent execution judge can inspect their own physical scene.
- Public planning keeps the hand-specific search caps of 232, 108 and 174 trials. The extra search uses up to 36 reconstructions and respects both the remaining budget and the v424 extension cap. The three-hand research runner also supports a withdrawal and one regrasp, with up to 14 additional staged trials for that retry. The public API does a single pickup.

## What changes in the motion

[Staged](pure25/v426/staged.py) optionally bends unloaded distal links or holds back one finger while the thumb and a primary finger hook the tool. It waits for three distinct camera observations where both the lower surface and the mean height have risen. Encoder tracking errors provide evidence of resistance. The controller brings the waiting finger in smoothly, redistributes pressure and bounds additional travel, joint deflection and slip corrections. If evidence is weak, the controller limits extra pressure. When separation is absent the preshape returns toward the original grip. Some candidates tighten fingers which are already touching. [Placement](pure25/v426/placement.py) provides an additional pad landing calculation for the Wuji guarded profile.

[Search](pure25/v426/search.py) evaluates staged options on light and heavy point-cloud reconstructions at 0.150 and 0.495 kg. Search favors both models passing, including a separate force and moment challenge. It rewards a common recruited finger, pad support and small motion. When a preferred solution cannot be found, the unrestricted simulation may retain a v424 grasp or an unqualified staged candidate. Every such case remains in the denominator.

| Optional planning constraint | Conditions on both reconstructions |
| --- | --- |
| `require_verified` | Successful staged pickup, response to lift, clearance margins, drift below 9 mm, rotation below 8 degrees, and both load tests pass |
| `require_new_finger` | Also identify a common lightly loaded supporting finger with at least 0.09 rad of measured closure |
| `require_first_contact` | The same candidate finger additionally has no earlier in-zone load at or above 0.35 N |
| `require_low_motion` | Adds tighter motion, thumb load and pad limits to the verified check. May be combined with the other flags |

All flags default to false for broad simulation coverage. Any enabled flag requires the verified check. The separate device adapter always checks verification before output. A rejected plan returns no controller. Inspect `info["selection"]["wrap"]` for preview evidence. A positive prediction cannot certify a real grasp.

## Scoring a physical simulation

```python
result = v426.trial(planner, asset, role=role, record="new_capture.npz", **request)
if "wrap" in result:
    print(result["legacy"]["ok"], result["strict"], result["after"]["new"])
else:
    print(result["reason"])
```

`asset` is the original decomposed collision asset. The judge needs its separate role annotation for handles. Other regions follow the original interval test. Use `protect_work_end=True` to check an annotated keep-out zone on a non-handle request as well. The capture path must be new. The trial includes one uninterrupted final second and no additional wrench test. A third-party trajectory can be scored only with matching, trusted instrumentation.

The test uses the following measurements at 120 Hz.

1. Keep v424's 121 consecutive hold observations. Require at least 100 mm rise for every vertex, 100 mm table clearance, the requested contact region on every observation, displacement below 15 mm and rotation below 0.22 rad. Handle requests also keep the annotated protected end free.
2. Detect initial bench support and the last transition to at least 3 mm clearance with bench load below 0.05 N. Require four consecutive opposed and curled or upward-supporting contacts near the bench. Thumb and finger forces are measured inside the requested interval. Some opposed thumb–finger pair must be present in at least 90% of lift samples and 95% of hold samples. Its non-thumb member may change. The primary hook is the viable finger carrying the greatest median load around separation.
3. Require at least two non-thumb digits to bear at least 0.40 N each and at least 7% each of non-thumb load for 90% of the hold. At least two such digits and the thumb must bear simultaneously for 90% of the hold. Reject aggregate tip fractions at or above 95%.
4. A sustained finger distinct from the primary must receive additional closure of at least 0.02 rad and increase its median measured load by at least 0.50 N and 10% of early load. At least 80% of hold samples must exceed the early load by more than the larger of 0.25 N and 5%. Command change alone is insufficient.

[Quality](pure25/v426/quality.py) calls this conjunction `strict`. It compares short windows around separation so a preloaded secondary finger can pass. [Evidence](pure25/v426/evidence.py) also reports exact-tick checks under `after`. Use these when the timing of a new finger is essential.

| Field | Additional evidence on a single finger |
| --- | --- |
| `after["assist"]` | Closure command grows by at least 0.02 rad from the last command before separation and load grows by at least 0.50 N from the first three airborne readings |
| `after["new"]` | Early median below 0.35 N and measured flexion grows by at least 0.09 rad both from separation and from the pre-lift window |
| `after["fresh"]` | All earlier samples in the requested region during this attempt were below 0.35 N |

Digit zero is the thumb. Digits one through four are index through little. The arrays `early_N` and `measured_rad` exclude the thumb. The array `hold_N` includes it. “Fresh” concerns the measured load in the requested region. It cannot exclude feather-light contact or earlier contact outside that region.

```bash
cd policies/functional_grasping/pure25
python3 -B -m v426.evidence XHand /path/to/capture.npz --require-first-contact
```

This CLI uses the transition-window score and returns 0 for pass and 1 for fail. `--require-first-contact` also requests measured closing and no earlier in-zone load over threshold. To use the exact separation frame, test the corresponding `after` list for non-emptiness. For a research trajectory with two additional 1 s windows, `--require-stress` requires both of those holds and sustained support from the same finger. For the exact-tick version, test `result["stress"] and set(result["after"]["fresh"]) & set(result["retained"]["assist"])` on the output of `grade_capture`. A missing later window cannot be graded as a pass.

The following pattern accepts only an actual joint movement and force gain on a newly recruited digit after separation. Use `fresh` instead of `new` to rule out all prior in-zone load at or above 0.35 N on that digit. A reset, missing capture or no-plan case returns false. Apply the same rule to either policy.

```python
from v426.evidence import grade_capture

def accepted(record, *, mode="new", require_stress=False):
    if mode not in ("new", "fresh", "assist"):
        raise ValueError("Unknown contact mode")
    digits = set(record.get("after", {}).get(mode, []))
    if require_stress:
        digits.intersection_update(record.get("retained", {}).get("assist", []))
        return bool(record.get("stress") and digits)
    return bool(digits)

print(accepted(result, mode="new"))
evidence = grade_capture(hand, "new_capture.npz") if "wrap" in result else {}
print(accepted(evidence, mode="fresh"))
```

The controller estimates lift from the visible surface. Occlusion, camera latency, a changed friction coefficient, compliance and imperfect arm or hand tracking can all change the result. Use independent contact or tactile sensing to verify hardware outcomes. The simulator's pressure thresholds are operational definitions for this benchmark.

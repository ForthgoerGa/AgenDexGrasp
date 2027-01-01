# Functional Grasp v427

This opt-in extension looks for local support below the requested region while the tool is still on the table, followed by a different finger taking load after lift. It keeps the existing v424 and v426 entry points and the full26 evaluation unchanged. These supplementary paired trials do not update the paper's benchmark.

## Planning

Use the existing restored pure25 CPU PhysX process. Its scene module must expose the registered PhysxSchema binding. All contact inspection is confined to hypothetical reconstructions. The deployed observation consists of the segmented cloud, measured joints and instruction. It carries no object identity, actual mass, scene contact or evaluation label.

```python
import motor
import rig
import v427

hand = "XHand"
spec, digits = rig.load(hand)
planner = v427.Planner(hand, spec, motor.construct(spec, digits), screen="under")
ctrl, log = planner.choose(
    xyz, None, measured_q, text="包握手柄",
    command={"intent": {"region": "handle", "thumb_contact": "pad"}, "mode": "wrap"},
)
if ctrl is not None:
    for tick in range(480):
        cloud, q, fresh = observe(tick)
        simulate_tick(ctrl.step(tick, cloud, None, q, fresh_cloud=fresh))
```

`observe` and `simulate_tick` are simulation callbacks. At tick 0 supply the original observation. Use measured angles at every tick. Mark repeated points from the same camera frame with `fresh_cloud=False`. The nominal clock is 120 Hz. A missing controller means abstention. Never dispatch a fallback after abstention. See [the deployment adapter](deploy/README.md) for the hardware boundary.

The parent search uses the v426 limits of 232, 108 and 174 previews for XHand, Wuji and Shadow. v427 spends at most 40 additional previews, including reevaluation of the incumbent and early failures. Candidates vary wrist orientation, vertical clearance and fingertip placement, or solve a new thumb and two-finger opposition. Lightweight and heavyweight proposals use reconstructed geometry at 0.150 and 0.495 kg. The staged controller responds to distinct lift observations and finger tracking error. It limits extra flexion when a joint resists motion.

| Screen | Required evidence on both reconstructions |
| --- | --- |
| under | Default. Region, hold, load challenge, table contact and motion checks. The same primary finger supports locally from below for four consecutive frames. At least one common secondary finger starts sustained loading strictly after separation. |
| fresh | Also require a common secondary finger below 0.35 N of in-region load throughout the pre-lift phase. |
| clear | Also cap robot-to-table peak load at 5 N and normal impulse at 0.30 N s. |
| delayed | Simulation diagnosis only. Retain delayed loading without the two local support checks. |
| compare | Simulation comparison only. Preserve the parent on a failed search. |

The local geometry test looks for two 1 mm interior spheres aligned vertically near a valid upward contact, one in each hull. It establishes a local bearing surface. The screen also checks the modeled contact loads at 480 Hz. Simulator thresholds are not actuator limits. The hardware-facing module exposes only under, fresh and clear.

## Paired validation

On a separate host, 3350 of 3381 assigned first attempts had valid resets. The unrestricted comparison improved the region, lift and one-second hold count from 2008 to 2073. With additional local support, delayed assistance, three-second stability, disturbance and table-load criteria, counts were 11 and 364. The default screen admitted 481 of the 3350 trials. Of those, 414 passed the original criterion and 309 passed the additional checks. The latter is 64.24% among admissions and 9.22% among all valid trials. Unrestricted comparisons and screened operation have different denominators.

In an additional paired replay of those 481 proposals, holding the predicted assisting fingers' flexion references at the last pre-trigger value yielded 276 stable three-second holds. Replaying the complete references yielded 391. This endpoint checks region, lift, motion and disturbance independently of any finger-recruitment label. These results are from simulation with previously evaluated validation families. No physical success rate is available.

## Checks

```bash
python3 -B -m unittest discover -s tests/functional_v427
python3 -B -m unittest discover -s tests/functional_v426
(cd policies/functional_grasping && sha256sum --strict --quiet -c SHA256SUMS)
```

# Dynamic object grasping with `candidate4`

Table III of arXiv:2612.37328 reports 72,366 simulated rollouts on 6,376 unseen test objects. The closed-loop point-cloud policy achieved 93.17% success with `XHand`, 89.73% with `Shadow` and 89.58% with `Wuji`. See the [evaluation summary](../../../results/table3_single_embodiment/dynamic_grasping_results.csv).

The frozen policy [`candidate4.py`](candidate4.py) and its parameters [`candidate4.json`](candidate4.json) use the [`A077`](../cloud_grasp/tri.json) geometric hand calibration and grasp planner. The policy uses no neural network weights.

## Dynamic scenes and control

| Scene | Randomized parameters | Policy behavior |
|---|---|---|
| `belt` (moving conveyor) | Width 0.40 to 0.52 m, length 0.76 to 0.90 m, speed 0.09 to 0.15 m/s along $-Y$ | The controller estimates belt velocity from the motion of the target cloud's centroid. It predicts the interception pose and tracks the target as the hand closes. |
| `bowl` (low-friction bowl) | Paraboloid of diameter 0.64 to 0.76 m and depth 0.10 to 0.15 m, $\mu = 0.024$ | The controller measures 3D translation and rotation at 30 Hz over a sliding 300 ms window. It waits up to 10 s for motion to settle before grasping at 120 Hz with feedback. |

Success requires lifting the object at least **10 cm** relative to its pose at grasp initiation while maintaining valid hand contact for **121 consecutive 120 Hz ticks (1.0 s)**.

## Run a single trial

The evaluator runs in `experiments/cross_embodiment` and loads the bundled [`assets/robots/`](../../../assets/robots/) by default.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd experiments/cross_embodiment

python3 -m dynamic_grasping.evaluate \
  --object ../../assets/sample_objects/mug.urdf \
  --index 20000 \
  --hand XHand \
  --scene belt \
  --output ../../.scratch/dynamic_belt.jsonl
```

Omit `--hand` and `--scene` to evaluate all three hands (`XHand`, `Shadow`, `Wuji`) across both dynamic scenes.

## Inspect a 3D point-cloud replay in Viser

```bash
pip install viser>=1.0
cd experiments/cross_embodiment
python3 -m dynamic_grasping.viewer \
  --object ../../assets/sample_objects/mug.urdf \
  --index 20000 \
  --seed 1219 \
  --port 8367
```

Open `http://127.0.0.1:8367` to change the hand, scene or seed and step through frames. Orange points show the target and blue points show the support surface.

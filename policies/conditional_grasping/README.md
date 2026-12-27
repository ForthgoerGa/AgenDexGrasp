# Conditional grasping with `shared_lt60 · V17`

The frozen policy must approach within $15^\circ$ of the specified 3D direction. On 6,376 unseen test objects, `XHand` achieved 93.79% success, `Shadow` 86.20% and `Wuji` 88.11%. See the [Table III summary](../../results/table3_single_embodiment/conditional_grasping_summary.json).

[`src/full.py`](src/full.py) runs the evaluation. The [direction-conditioned planner](src/cloud_grasp/robust_search.py) uses `configure(...)` and [`thin_hold.json`](src/cloud_grasp/thin_hold.json) with `near_only=True`.

## Run offline checks and unit tests

Run the synthetic tests in this directory with Python 3.11+ and `numpy`, `scipy`, `trimesh`, `fast-simplification` and `mujoco`. They check direction constraints and trajectory generation without the full object dataset.

```bash
sha256sum --check --strict SHA256SUMS
cd src
python3 -B -m unittest discover -s tests -v
```

## Run the full benchmark

Set `AG_ROBOTS_ROOT` to the bundled [`assets/robots`](../../assets/robots/) directory. Prepare `fit/bank` for training and `main/bank` for testing. Use [`commands.py`](commands.py) to generate the sampled approach directions in `commands.json`.

```bash
export AG_ROBOTS_ROOT="$(cd ../.. && pwd)/assets/robots"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd src && python3 -Bu full.py 1) > full.log
```

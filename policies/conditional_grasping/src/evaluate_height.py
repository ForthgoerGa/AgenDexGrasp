"""Rank-match settled object heights to tilt, preserving each object's original azimuth."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cloud_grasp.clouds import world_object
from cloud_grasp.direction import CELLS, conditioned
from cloud_grasp.near import require_near
from cloud_grasp.policy import support_plane
from simulation.rigs import build
from simulation.rollout import run, settle


def load(bank, index):
    with np.load(bank / f"{index}.npz", allow_pickle=False) as data:
        return dict(data)


def measure(job):
    bank, row = job
    spec = build(row["cell"])
    obj = load(bank, row["index"])
    _, _, target, _, state = settle(spec, obj)
    points = world_object(obj["cloud"], state.xmat[target], state.xpos[target])
    centre = points.mean(0, dtype=float)
    np.testing.assert_allclose(centre, row["centre"], atol=1e-6)
    env = spec["cloud"]
    local = (np.abs(env[:, :2] - centre[:2]) < 0.18).all(1)
    floor = support_plane(env[local, 2], points[:, 2])
    require_near(row["near"], spec["base"], points)
    return float(points[:, 2].max() - floor) * 1000


def assign(rows, heights):
    # INVARIANT: More negative z means less tilt from vertically downward.
    order = sorted(range(len(rows)), key=lambda j: (heights[j], rows[j]["index"]))
    z_values = sorted(r["near"][2] for r in rows)
    for rank, j in enumerate(order):
        row = rows[j]
        z = z_values[rank]
        row.update(height_mm=heights[j], rank=rank, matched_z=z)
    return rows


def trial(job):
    bank, row = job
    i = row["index"]
    cell = row["cell"]
    spec = build(cell)
    obj = load(bank, i)
    z = row["matched_z"]
    results = []
    commands = []
    for name in ("near", "far"):
        xy = np.array(row[name][:2])
        vec = np.r_[xy * (np.sqrt(1 - z * z) / np.linalg.norm(xy)), z]
        cfg = conditioned(cell, vec)
        cfg["near_only"] = name == "near"
        (result,) = run(spec, obj, [cfg], direction=vec)
        results.append(result)
        commands.append(vec.tolist())
    return dict(row, matched=results, commands=commands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = list(map(json.loads, args.reference.read_text().splitlines()))
    cells = {c: [r for r in rows if r["cell"] == c] for c in CELLS}
    indices = [r["index"] for r in cells[CELLS[0]]]
    if len(set(indices)) != 512 or any(
        [r["index"] for r in group] != indices for group in cells.values()
    ):
        raise ValueError("Expected the paired 512-object reference")
    args.dest.mkdir(exist_ok=False)
    for c in CELLS:
        build(c)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        print("Measuring settled heights", len(rows), flush=True)
        h = list(pool.map(measure, ((args.bank, r) for r in rows)))
        for r, height in zip(rows, h, strict=True):
            r["height_mm"] = height
        for group in cells.values():
            assign(group, [r["height_mm"] for r in group])
        ranks = np.array([[r["rank"] for r in group] for group in cells.values()])
        print(
            "Ranges in mm",
            np.quantile(h, [0, 0.25, 0.5, 0.75, 1]),
            "cross-hand rank differences",
            np.count_nonzero(ranks != ranks[0]),
            flush=True,
        )
        (args.dest / "assignments.json").write_text(json.dumps(rows))
        done = []
        with (args.dest / "results.jsonl").open("x") as stream:
            for j, result in enumerate(
                pool.map(trial, ((args.bank, r) for r in rows)), 1
            ):
                print(json.dumps(result), file=stream, flush=True)
                done.append(result)
                if j % 96 == 0:
                    print("height", j, len(rows), flush=True)
        for cell in CELLS:
            win = np.array(
                [
                    [o["success"] for o in r["matched"]]
                    for r in done
                    if r["cell"] == cell
                ]
            )
            print(cell, win.sum(0), flush=True)


if __name__ == "__main__":
    main()

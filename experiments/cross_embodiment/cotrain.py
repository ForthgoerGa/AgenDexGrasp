"""Run the final A076 to A077 candidate search and development gate on a local bank."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from cloud_grasp.profiles import program
from simulation.criterion import SAMPLES
from simulation.rigs import build
from simulation.rollout import run

CELLS = [
    ".".join(c)
    for c in product(
        ("XHand", "Shadow", "Wuji"),
        ("xArm7", "Franka"),
        ("Table", "Wall"),
        ("Parallel", "Vertical"),
    )
]


def proposals():
    base = program("a076")

    def alt(**kwargs):
        c = copy.deepcopy(base)
        c["preview"].update(kwargs)
        return c

    def spring(at, cap, k=0.5):
        return dict(at=at, cap=cap, k=k, mode="spring")

    initial = base["preview"]["edits"]
    late = [
        dict(seat=None),
        dict(seat=spring(38, 0.085)),
        dict(seat=spring(31, 0.065, 0.32), x=12, y=9, lead=3),
        dict(seat=None, angle=4, z=-3, lead=6),
    ]
    high = [
        dict(elev=88, open=0.85, more=0.15, z=7),
        dict(elev=40, x=18, y=11, z=8),
        dict(angle=-9, z=13, draw=0.65),
        dict(diversity=0.0, xw=10, yw=7, z=6),
        dict(angle=8, z=6, lead=4, tip=0.2),
        dict(seat=None, elev=83, x=18, y=12, open=0.78, more=0.22),
    ]
    low = [
        dict(lead=4, x=11, y=13, z=-4),
        dict(diversity=0.0, a=35, span=40),
        dict(x=17, y=15, angle=4, z=-5),
        dict(seat=spring(30, 0.095, 0.37), lead=4, tip=0.23),
        dict(angle=-4, z=-3, lead=-2),
    ]
    long = alt(
        edits=initial + late + low,
        high=dict(edits=late + high + initial + low),
        safe=0.88,
        margin=0.024,
    )
    blend = alt(
        edits=late[:2] + initial + low,
        high=dict(edits=high + late + initial),
        safe=0.8,
        margin=0.04,
        density=700,
    )
    firm = alt(
        edits=initial + low + late,
        high=dict(edits=late + initial + high),
        safe=0.84,
        margin=0.035,
        density=420,
    )
    firm["geometry_rule"]["seat"] = spring(31, 0.091, 0.36)
    return [base, long, blend, firm]


def evaluate(job, bank, configs):
    i, j = job
    with np.load(bank / f"{j}.npz", allow_pickle=False) as data:
        obj = dict(data)
    results = run(build(CELLS[i]), obj, configs)
    return [int(best >= SAMPLES) for best, ok in results]


def select(pool, bank, dev):
    if (
        len(set(dev)) != len(dev)
        or len(dev) != 5685
        or any(type(i) != int or i < 20000 or i >= 100000 for i in dev)
    ):
        raise ValueError("Expected the ordered A077 development indices")
    options = proposals()
    pilot = [(16 + k % 8, j) for k, j in enumerate(dev[600:984])]
    counts = np.sum(
        list(pool.map(partial(evaluate, bank=bank, configs=options), pilot)), axis=0
    )
    best = 1 + int(np.argmax(counts[1:]))
    print("Pilot wins", counts, "selected", best, flush=True)
    configs = [options[0], options[best]]
    jobs = [(i, j) for j in dev[5150:5662] for i in range(len(CELLS))]
    paired = pool.map(partial(evaluate, bank=bank, configs=configs), jobs)
    wins = np.array(list(paired)).reshape(512, 24, 2).sum(0)
    print("Development wins by hand", wins.reshape(3, 8, 2).sum(1), flush=True)
    if wins[16:, 1].sum() * 10 <= 9 * 4096 or np.any(wins[:16, 1] < wins[:16, 0]):
        raise RuntimeError("Candidate failed the three-hand development gate")
    return configs[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("dev", type=Path, help="Ordered development index list in JSON")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        chosen = select(pool, args.bank, json.loads(args.dev.read_text()))
    with args.destination.open("x") as output:
        json.dump(chosen, output, indent=2)


if __name__ == "__main__":
    main()

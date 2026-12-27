"""Freeze hand and direction specific eligibility using only observed geometry."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cloud_grasp.clearance import clearance, opening_m, table_bound
from cloud_grasp.clouds import world_object
from cloud_grasp.policy import support_plane
from evaluate_height import build, load, settle


def measure(job):
    bank, cell, index, commands = job
    spec = build(cell)
    obj = load(bank, index)
    _, _, target, _, s = settle(spec, obj)
    pc = world_object(obj["cloud"], s.xmat[target], s.xpos[target])
    env = spec["cloud"]
    local = (np.abs(env[:, :2] - pc.mean(0, dtype=float)[:2]) < 0.18).all(1)
    floor = support_plane(env[local, 2], pc[:, 2])
    opening = opening_m(spec["cal"]["pads"], pc[:, 2].max() - floor < 0.05)
    out = []
    for i, vec in enumerate(commands):
        reason, h, width = clearance(pc, floor, vec, opening)
        height_bound = table_bound(spec["cal"]["pads"], h < 0.05, vec)
        if not reason and h < height_bound:
            reason = "table_clearance"
        out.append(
            {
                "cell": cell,
                "index": index,
                "side": i,
                "direction": vec,
                "skip": reason,
                "table_bound_mm": 1000 * height_bound,
                "height_mm": 1000 * h,
                "width_lower_mm": 1000 * width,
                "opening_mm": 1000 * opening,
            }
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    scenes = {}
    for r in json.loads(args.source.read_text()):
        scenes.setdefault((r["cell"], r["index"]), {})[r["side"]] = r["direction"]
    jobs = [(args.bank, c, i, [a[0], a[1]]) for (c, i), a in scenes.items()]
    for c in sorted({c for c, i in scenes}):
        build(c)
    with get_context("fork").Pool(args.workers) as pool:
        rows = [r for pair in pool.map(measure, jobs, chunksize=2) for r in pair]
    with args.output.open("x") as f:
        json.dump(rows, f)
    print(
        len(rows),
        sum(bool(r["skip"]) for r in rows),
        max(r["width_lower_mm"] for r in rows),
    )


if __name__ == "__main__":
    main()

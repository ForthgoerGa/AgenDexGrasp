"""Evaluate the frozen dynamic policy on a single object or a local split."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from simulation.objects import prepare

from .candidate4 import PROFILES
from .episode import run
from .scene import SCENES, sample_layout


def load_object(path: Path, index: int) -> dict:
    if path.suffix.lower() == ".urdf":
        return prepare(path, index)
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def indices(path: Path) -> list[int]:
    ids = json.loads(path.read_text())
    if (
        not isinstance(ids, list)
        or not ids
        or not all(type(i) is int and i >= 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            "Expected a nonempty JSON list of unique nonnegative integer indices"
        )
    return ids


def evaluate(index: int, *, args):
    seed = args.seed if args.seed is not None else 202612200 + index
    layout = sample_layout(seed)
    obj = load_object(args.bank / f"{index}.npz" if args.bank else args.object, index)
    rows = []
    for hand in [args.hand] if args.hand else PROFILES:
        for scene in [args.scene] if args.scene else SCENES:
            outcome = run(hand, scene, obj, layout)
            rows.append(
                dict(index=index, seed=seed, hand=hand, scene=scene, **asdict(outcome))
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--object", type=Path, help="Single-link URDF or prepared NPZ")
    src.add_argument("--bank", type=Path, help="Directory of indexed NPZ objects")
    p.add_argument("--ids", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--hand", choices=tuple(PROFILES))
    p.add_argument("--scene", choices=SCENES)
    p.add_argument(
        "--seed", type=int, help="Fixed layout seed, default 202612200 + object index"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if bool(args.bank) != bool(args.ids) or bool(args.object) != (
        args.index is not None
    ):
        p.error("Use --object with --index, or --bank with --ids")
    if args.workers < 1 or any(
        v is not None and v < 0 for v in (args.index, args.seed)
    ):
        p.error("Use positive workers and nonnegative indices and seeds")
    ids = indices(args.ids) if args.bank else [args.index]
    counts = Counter()
    wins = Counter()
    with args.output.open("x") as out, ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(partial(evaluate, args=args), ids):
            for row in rows:
                out.write(json.dumps(row) + "\n")
                key = row["hand"], row["scene"]
                counts[key] += 1
                wins[key] += row["success"]
            out.flush()
    for key, n in counts.items():
        print(*key, f"{wins[key]}/{n} ({wins[key] / n:.2%})")


if __name__ == "__main__":
    main()

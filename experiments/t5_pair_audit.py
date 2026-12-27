"""Count pre-settle T5 geometry on a deterministic train schedule without running a policy or simulator."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sharded as ev
from cap_scene_shared import T5_RECIPES, aspect_bucket, mass_bucket, size_bucket, t5_identity
from dg_contracts import ExecutionMode, InvalidContractError, TaskId
from dg_primitives import quat_wxyz_to_matrix


def _stratum(extents: tuple, mass_kg: float) -> str:
    return "|".join((aspect_bucket(extents), size_bucket(max(extents)), mass_bucket(mass_kg)))


def _bounds(obj: dict) -> tuple[np.ndarray, np.ndarray]:
    pose = obj["spawn_pose"]
    points = np.asarray(obj["vertices_local_m"]) @ quat_wxyz_to_matrix(pose[3:]).T + pose[:3]
    return points.min(axis=0), points.max(axis=0)


def cluster_geometry(targets: list[dict]) -> dict[str, float]:
    low, high = np.asarray([_bounds(obj) for obj in targets]).transpose(1, 0, 2)
    gaps = (np.maximum(low[i] - high[j], low[j] - high[i])[:2] for i, j in combinations(range(len(targets)), 2))
    span = high.max(axis=0) - low.min(axis=0)
    return dict(cluster_span_x_m=float(span[0]), cluster_span_y_m=float(span[1]),
                min_xy_aabb_gap_m=min(float(np.linalg.norm(np.maximum(gap, 0.))) for gap in gaps),
                height_range_m=float(np.ptp(high[:, 2] - low[:, 2])),
                total_target_mass_kg=sum(o["hidden_props"]["mass_kg"] for o in targets))


def audit(registry, args: argparse.Namespace) -> dict:
    if args.split != "train" or args.task != "T5" or args.t5_recipe not in T5_RECIPES:
        raise ValueError("audit requires a fixed T5 train schedule")
    assets = ev.schedule(registry, args)
    pool = tuple(a for a in registry.list_assets("train") if ev.compute_cap_train_fold(a.group_id) == args.fold)
    roster = hashlib.sha256()
    scenes = hashlib.sha256()
    sources, compiled, strata, invalid = Counter(), Counter(), Counter(), Counter()
    groups, combinations_seen = set(), set()
    measurements = defaultdict(list)
    repeated = 0
    for i, asset in enumerate(assets):
        seed = ev._indexed_seed(args, i)
        case = ev.FrozenCase("T5", "xhand", "train", seed, "cpu", t5_recipe=args.t5_recipe)
        roster.update(ev._json([seed, asset.asset_id, asset.sha256, asset.group_id]).encode())
        source = _stratum(asset.bbox_extents_m, asset.mass_kg)
        sources[source] += 1
        known = {k: registry.get_asset(k) for k in (asset.base_model_id, asset.parent_id) if k and k != asset.asset_id}
        try:
            scene = ev.FrozenCompiler(case, asset, known, pool).compile_episode(
                TaskId.T5, "train", seed, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        except (ev.InvalidAsset, InvalidContractError) as exc:
            invalid[type(exc).__name__] += 1
            scenes.update(ev._json([i, type(exc).__name__]).encode())
            continue
        targets = [scene.objects[idx] for idx in scene.target_indices]
        target_groups = tuple(sorted(o["group_id"] for o in targets))
        groups.update(target_groups)
        combinations_seen.add(target_groups)
        repeated += len(set(target_groups)) < len(targets)
        compiled[source] += 1
        labels = sorted(_stratum(o["bbox_extents_m"], o["hidden_props"]["mass_kg"]) for o in targets)
        strata[" + ".join(labels)] += 1
        geometry = cluster_geometry(targets)
        for field, value in geometry.items():
            measurements[field].append(value)
        scenes.update(ev._json([i, scene.seed_commitment, target_groups, geometry]).encode())
    quantiles = {field: dict(zip(("min", "p05", "median", "p95", "max"),
                                 np.quantile(values, [0., .05, .5, .95, 1.]).tolist(), strict=True))
                 for field, values in sorted(measurements.items())}
    return dict(schema="t5_train_geometry_v1", stage="pre_settle", task=args.task, split=args.split,
                fold=args.fold, scope=args.scope, base_seed=args.seed, limit=args.limit, **t5_identity(args.t5_recipe),
                n_targets=T5_RECIPES[args.t5_recipe], scheduled=len(assets), compiled=sum(compiled.values()),
                invalid=sum(invalid.values()), invalid_reasons=dict(invalid), scheduled_source_strata=dict(sources),
                compiled_source_strata=dict(compiled), target_stratum_combinations=dict(strata),
                distinct_target_groups=len(groups), distinct_group_combinations=len(combinations_seen),
                scenes_with_repeated_group=repeated, geometry_quantiles=quantiles,
                ordered_roster_sha256=roster.hexdigest(), ordered_geometry_sha256=scenes.hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t5-recipe", choices=T5_RECIPES, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--scope", choices=("base_models", "all_instances", "stratified"), default="base_models")
    parser.add_argument("--limit", type=int, default=0, help="zero schedules the entire requested train fold")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    defaults = argparse.ArgumentParser()
    ev.add_options(defaults)
    args = defaults.parse_args([], namespace=options)
    args.task = "T5"
    report = audit(ev.load_registry(args), args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if not report["compiled"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

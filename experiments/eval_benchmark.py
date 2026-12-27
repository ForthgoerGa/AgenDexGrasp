"""Run a frozen G1 policy on deterministic, held-out train scenes."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_sandbox_train as cap
from cap_scene_shared import T5_RECIPES, check_t5_case, check_t5_identity, check_t5_receipt, t5_identity, t5_options
from dg_judge import compare_paired_runs, wilson_ci95
from embodiments import canonical_id, matrix
from eval_suite import (
    BUDGETS, PROFILES, TASKS, TIERS, aspect_bucket, catalog_id, episode_seeds, generate_split, normalize_split,
    split_stats, validate_split,
)

DIMENSIONS = ("task", "embodiment", "generalization_tier", "scale_bucket", "aspect_bucket", "failure_mode")


def _index(rows: list[dict]) -> dict:
    indexed = {}
    recipe = rows[0].get("t5_recipe") if rows else None
    for row in rows:
        check_t5_identity(row, recipe)
        if recipe:
            check_t5_case(row["task"], row["seed"], recipe)
            check_t5_receipt(row, recipe)
        key = (recipe,) + tuple(row[field] for field in ("task", "embodiment", "seed", "fold", "engine", "scale_profile",
                                            "generalization_tier", "scale_bucket", "aspect_bucket", "scene_sha256"))
        if type(row["success"]) is not bool or key in indexed:
            raise ValueError("invalid or duplicate evaluation")
        indexed[key] = row
    if not indexed:
        raise ValueError("empty evaluation")
    return indexed


def summarize(rows: list[dict], baseline: list[dict] | None = None) -> dict:
    candidates = _index(rows)
    reference = None if baseline is None else _index(baseline)
    if reference is not None and candidates.keys() != reference.keys():
        raise ValueError("baseline must match every episode and scene")

    def stats(keys) -> dict:
        outcomes = [candidates[key]["success"] for key in keys]
        k, n = sum(outcomes), len(outcomes)
        result = dict(k=k, n=n, wilson_ci95=wilson_ci95(k, n))
        if reference is not None:
            before = [reference[key]["success"] for key in keys]
            result.update(baseline_k=sum(before), paired=compare_paired_runs(before, outcomes))
        return result

    report = {"overall": stats(candidates)}
    for field in DIMENSIONS:
        groups = defaultdict(list)
        for key, row in candidates.items():
            groups[row[field]].append(key)
        report[field] = {label: stats(keys) for label, keys in sorted(groups.items())}
    return report


def markdown(report: dict, partition: dict | None = None) -> str:
    lines = ["# Frozen policy evaluation", ""]
    if partition:
        lines.extend(["| active_count | reserved_count | train_fraction | eval_fraction |",
                      "|---:|---:|---:|---:|",
                      f"| {partition['active_count']} | {partition['reserved_count']} | "
                      f"{partition['train_fraction']:.2%} | {partition['eval_fraction']:.2%} |", ""])
    lines += [
        "Failure modes group episodes by the candidate’s first failed check.", "",
        "| Dimension | Group | k/n | Success | Wilson 95% CI | Baseline | Rescued | Regressed | Retained | Both failed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for field, groups in report.items():
        if field == "overall":
            groups = {"all": groups}
        for label, stats in groups.items():
            k, n = stats["k"], stats["n"]
            lo, hi = stats["wilson_ci95"]
            cells = [field, label, f"{k}/{n}", f"{k/n:.1%}", f"{lo:.1%}–{hi:.1%}"]
            if "paired" in stats:
                cells.append(f"{stats['baseline_k']}/{n}")
                cells.extend(str(stats["paired"][key]) for key in ("rescued", "regressed", "retained", "lost"))
            else:
                cells.extend(["—"] * 5)
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def schedule(args, split: dict | None):
    rigs = ([(tier, name) for tier in TIERS for name in split[tier]] if split is not None
            else [("single", args.hand)])
    for task in args.tasks:
        for seed in episode_seeds(task, args.eval_tier, args.num_episodes, args.start, **t5_options(args)):
            for tier, name in rigs:
                yield task, tier, dict(task=task.split("_")[0], hand=name, engine=args.engine, seed=seed,
                                       fold=args.fold, validation=True, fixture=False, split="train", track="G1",
                                       clutter_mode="random_drop", shared_entry=True, scale_profile=args.scale_profile,
                                       **t5_options(args))


def evaluate(args, split: dict | None) -> dict:
    files = cap.snapshot(args.policy or cap.ROOT / "library", library=args.policy is None)
    key = cap.signing_key(args.out)
    rows = []
    with ExitStack() as stack:
        sim = cap.simulator(stack, args.engine)
        for task, tier, payload in schedule(args, split):
            case = cap.Case(**payload)
            compiler = cap.TrainCompiler(case)
            result = cap.local_eval(case, files, sim, args.out / task / case.hand / str(case.seed),
                                    key, args.policy_python or sys.executable,
                                    require_namespace_strict=True, compiler=compiler)
            scene = compiler.last_scene
            meta = scene.task_metadata
            if case.t5_recipe:
                check_t5_receipt(result, case.t5_recipe)
                meta = dict(meta, scale_bucket="nominal", unreadable=None, infeasible=None)
            targets = [scene.objects[i] for i in scene.target_indices]
            aspects = {aspect_bucket(obj["bbox_extents_m"]) for obj in targets}
            label = "success" if result["success"] else (result["failures"] or [result["termination"]])[0]
            fingerprint = cap.digest(dict(objects=scene.objects, robots=scene.embodiment_urdf_sha256s,
                                          seed=scene.seed_commitment, targets=scene.target_indices,
                                          protected=scene.protected_indices, forbidden=scene.forbidden_indices,
                                          metadata={k: v for k, v in meta.items() if k not in ("unreadable", "infeasible")}))
            rows.append(dict(task=task, seed=case.seed, fold=case.fold, engine=case.engine,
                             embodiment=case.hand, generalization_tier=tier, scale_profile=case.scale_profile,
                             scale_bucket=meta["scale_bucket"], aspect_bucket=next(iter(aspects)) if len(aspects) == 1 else "mixed",
                             target_extents_m=[o["bbox_extents_m"] for o in targets],
                             target_masses_kg=[o["hidden_props"]["mass_kg"] for o in targets],
                             unreadable=meta["unreadable"], infeasible=meta["infeasible"],
                             failure_mode=label, scene_sha256=fingerprint, **result))
    return dict(policy_sha256=cap.digest(files), split=split, rows=rows,
                **t5_identity(getattr(args, "t5_recipe", None)))


def _baseline(path: Path, split: dict | None) -> dict:
    reference = json.loads(path.read_text())
    if (not isinstance(reference, dict) or not isinstance(reference.get("rows"), list)
            or not all(isinstance(row, dict) for row in reference["rows"])
            or not isinstance(reference.get("policy_sha256"), str) or "split" not in reference):
        raise ValueError("expected a baseline report with episode rows")
    partition = reference["split"]
    if partition is not None:
        partition = normalize_split(partition)
    if partition != split:
        raise ValueError("baseline embodiment partitions differ")
    _index(reference["rows"])
    check_t5_identity(reference, reference["rows"][0].get("t5_recipe"))
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--eval-tier", choices=BUDGETS, default="standard")
    parser.add_argument("--num-episodes", type=int)
    parser.add_argument("--start", type=int, default=10)
    parser.add_argument("--fold", type=int, choices=range(5), default=3)
    parser.add_argument("--scale-profile", choices=PROFILES)
    parser.add_argument("--t5-recipe", choices=T5_RECIPES)
    parser.add_argument("--engine", choices=("cpu", "isaac"), default="cpu")
    parser.add_argument("--policy-python")
    parser.add_argument("--policy", type=Path, help="frozen checkpoint with entries/ and skills/")
    parser.add_argument("--baseline", type=Path, help="matching report.json")
    rigs = parser.add_mutually_exclusive_group()
    rigs.add_argument("--hand", default="xhand")
    rigs.add_argument("--catalog", type=Path, help="JSON array of available modular IDs")
    rigs.add_argument("--matrix", action="store_true", help="use all declared modular IDs")
    rigs.add_argument("--split-file", type=Path, help="reuse a validated split.json")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.t5_recipe and (args.tasks != ["T5"] or args.scale_profile not in (None, "nominal")):
        parser.error("fixed T5 recipes require --tasks T5 and nominal scale")
    args.scale_profile = args.scale_profile or ("nominal" if args.t5_recipe else "wide")
    if len(set(args.tasks)) != len(args.tasks) or args.start < 0 or (args.num_episodes is not None and args.num_episodes < 1):
        parser.error("expected distinct tasks, nonnegative start and positive episode count")
    if args.engine == "isaac" and not args.policy_python and not args.plan_only:
        parser.error("Isaac requires --policy-python")
    split = None
    if args.catalog or args.matrix:
        names = json.loads(args.catalog.read_text()) if args.catalog else matrix()
        if args.catalog and not isinstance(names, list):
            raise ValueError("expected an array of modular IDs")
        split = generate_split(list(names), args.split_seed)
    elif args.split_file:
        split = normalize_split(json.loads(args.split_file.read_text()))
        ids = [key for group in split.values() for key in group]
        validate_split(ids, split)
    else:
        args.hand = catalog_id(args.hand) if args.plan_only and "__" in args.hand else canonical_id(args.hand)
    if split and not args.plan_only:
        for tier in TIERS:
            for name in split[tier]:
                canonical_id(name)
    reference = _baseline(args.baseline, split) if args.baseline else None
    if reference:
        check_t5_identity(reference, args.t5_recipe)
    args.out.mkdir(parents=True, mode=0o700)
    if split:
        (args.out / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    if args.plan_only:
        plan = [dict(task=task, tier=tier, case=case, **t5_identity(args.t5_recipe))
                for task, tier, case in schedule(args, split)]
        (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        return
    report = evaluate(args, split)
    report["split_stats"] = split_stats(split) if split else None
    report["baseline_policy_sha256"] = reference["policy_sha256"] if reference else None
    report["summary"] = summarize(report["rows"], reference["rows"] if reference else None)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "report.md").write_text(markdown(report["summary"], report["split_stats"]))


if __name__ == "__main__":
    try:
        main()
    except (OSError, cap.BoundaryViolationError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Evaluation stopped ({type(exc).__name__}). Check the catalog, split, runtime and baseline.")

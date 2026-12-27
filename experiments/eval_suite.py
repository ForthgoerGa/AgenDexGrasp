"""Deterministic schedules, embodiment partitions and held-out train scenes."""

import hashlib
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import numpy as np

from cap_batch import ROOT
from cap_scene_shared import FocalAssetPartition, aspect_bucket, clutter_tier_options, t5_residues, t5_seed
from dg_assets import AssetEntry, AssetRegistry, compute_cap_train_fold, load_pinned_train_catalog
from dg_contracts import BoundaryViolationError, InvalidContractError
from dg_tasks import IN_CABINET_VARIANTS, TaskCompiler, rescale_tabletop_object
from embodiments import ALIASES, canonical_id

TASKS = ("T3", "T5", "T6", "T7_in_cabinet", "T7_in_box")
BUDGETS = {"fast": 12, "standard": 32, "full": 100}
TIERS = ("tier1_compositional", "tier2_unseen_hand", "tier3_unseen_arm", "tier4_full_unseen")
PROFILES = {
    "nominal": ("nominal",),
    "wide": ("tiny_35mm", "small_50mm", "medium_75mm", "large_105mm", "elongated", "flat", "heavy"),
    "stress": ("tiny_35mm", "large_105mm", "elongated", "flat", "heavy"),
}


def episode_seeds(task: str, tier: str, num_episodes: int | None = None, start: int = 10, *,
                  t5_recipe: str | None = None) -> list[int]:
    if tier not in BUDGETS:
        raise ValueError("invalid episode tier")
    n = BUDGETS[tier] if num_episodes is None else num_episodes
    if task not in TASKS or type(n) is not int or n <= 0 or type(start) is not int or start < 0:
        raise ValueError("invalid task or episode budget")
    if t5_recipe is not None:
        t5_residues(task, t5_recipe)
        return [t5_seed(i, t5_recipe) for i in range(start, start + n)]
    if task.startswith("T7"):
        residue = 1 if task == "T7_in_cabinet" else 2
        return [3 * i + residue for i in range(start, start + n)]
    return list(range(start, start + n))


def catalog_id(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("expected a string embodiment ID")
    if "__" not in name:
        name = canonical_id(name)
    parts = name.split("__")
    if len(parts) != 3 or not all(re.fullmatch("[a-z0-9_]+", part) for part in parts):
        raise ValueError("expected arm__connector__hand ID")
    arm, connector, hand = parts
    return f"{arm}__{ALIASES.get(connector, connector)}__{hand}"


def _catalog(values: list[str]) -> dict[str, tuple[str, str, str]]:
    triples = {}
    for name in sorted(map(catalog_id, values)):
        if name in triples:
            raise ValueError("expected unique arm__connector__hand IDs")
        triples[name] = tuple(name.split("__"))
    return triples


def _classify(triples: dict, train: list[str]) -> dict[str, list[str]]:
    arms, connectors, hands = (set(column) for column in zip(*(triples[k] for k in train)))
    pairs = {(triples[k][0], triples[k][2]) for k in train}
    groups = {tier: [] for tier in TIERS}
    for key in triples.keys() - set(train):
        a, c, h = triples[key]
        if a in arms and h in hands:
            if (a, h) not in pairs or c not in connectors:
                groups[TIERS[0]].append(key)
        elif a in arms and c in connectors:
            groups[TIERS[1]].append(key)
        elif h in hands and c in connectors:
            groups[TIERS[2]].append(key)
        elif a not in arms and h not in hands and c not in connectors:
            groups[TIERS[3]].append(key)
    return groups


def split_stats(split: dict[str, list[str]]) -> dict:
    train = len(split["train"])
    held = sum(len(split[tier]) for tier in TIERS)
    active = train + held
    return dict(active_count=active, reserved_count=len(split["reserved"]),
                train_fraction=train / active, eval_fraction=held / active)


def normalize_split(split: dict[str, list[str]]) -> dict[str, list[str]]:
    if (not isinstance(split, dict) or set(split) != {"train", "reserved", *TIERS}
            or not all(isinstance(group, list) for group in split.values()) or not split["train"]):
        raise ValueError("incomplete split")
    return {key: list(map(catalog_id, group)) for key, group in split.items()}


def validate_split(catalog: list[str], split: dict[str, list[str]]) -> None:
    triples = _catalog(catalog)
    split = normalize_split(split)
    names = [key for group in split.values() for key in group]
    if len(names) != len(triples) or set(names) != set(triples):
        raise ValueError("split must cover the catalog exactly once")
    eligible = _classify(triples, split["train"])
    for tier in TIERS:
        if not split[tier] or not set(split[tier]).issubset(eligible[tier]):
            raise ValueError(f"missing or leaking components in {tier}")
    stats = split_stats(split)
    if abs(stats["eval_fraction"] - .20) > .5 / stats["active_count"]:
        raise ValueError("expected 20% evaluation rigs among active rigs, rounded to the nearest rig")


def generate_split(catalog: list[str], seed: int = 0) -> dict[str, list[str]]:
    """Maximize train coverage subject to a full-unseen witness and four populated tiers."""
    triples = _catalog(catalog)
    rng = random.Random(seed)
    order = list(triples)
    rng.shuffle(order)
    rank = {name: i for i, name in enumerate(order)}
    best = {}
    for witness in order:
        train = [k for k in order if all(x != y for x, y in zip(triples[k], triples[witness]))]
        if len(train) <= len(best.get("train", [])):
            continue
        groups = _classify(triples, train)
        if not groups[TIERS[0]]:
            pairs = defaultdict(set)
            for key in train:
                arm, _, hand = triples[key]
                pairs[arm, hand].add(key)
            for pair in sorted(pairs.values(), key=len):
                subset = [key for key in train if key not in pair]
                if len(subset) <= len(best.get("train", [])):
                    break
                candidate = _classify(triples, subset)
                if all(candidate.values()):
                    train, groups = subset, candidate
                    break
        if not all(groups.values()):
            continue
        held = {tier: [] for tier in TIERS}
        target = max(len(TIERS), round(len(train) / 4))
        if target != round((len(train) + target) / 5) or sum(map(len, groups.values())) < target:
            continue
        rotation = zip_longest(*(sorted(keys, key=rank.get) for keys in groups.values()))
        for row in rotation:
            for tier, key in zip(TIERS, row):
                if key is not None and sum(map(len, held.values())) < target:
                    held[tier].append(key)
        reserved = set(order).difference(train, *held.values())
        best = dict(train=train, **held, reserved=sorted(reserved))
    if not best:
        raise ValueError("catalog cannot support all four tiers with single component holdouts")
    validate_split(catalog, best)
    return best


def _interleave(groups: dict) -> list:
    queues = [list(reversed(groups[key])) for key in sorted(groups, key=lambda k: hashlib.sha256(str(k).encode()).digest())]
    result = []
    while queues:
        result.extend(queue.pop() for queue in queues)
        queues = [queue for queue in queues if queue]
    return result


def stratify(assets: tuple[AssetEntry, ...], fold: int) -> list[AssetEntry]:
    by_group = defaultdict(list)
    for asset in assets:
        if asset.split_name != "train":
            raise BoundaryViolationError("expected train catalog")
        if compute_cap_train_fold(asset.group_id) == fold:
            by_group[asset.group_id].append(asset)
    if not by_group:
        raise ValueError("empty validation fold")
    for group in by_group.values():
        group.sort(key=lambda a: hashlib.sha256(a.asset_id.encode()).digest())
    strata = defaultdict(list)
    for asset in _interleave(by_group):
        span = max(asset.bbox_extents_m)
        strata[(aspect_bucket(asset.bbox_extents_m), span < .05, span > .10, asset.mass_kg > .3)].append(asset)
    return _interleave(strata)


@lru_cache(maxsize=5)
def _pool(root: str, urdf_root: str, fold: int) -> tuple:
    registry = load_pinned_train_catalog(ROOT / "assets/splits/xhand_v1_spec.json")
    assets = registry.list_assets("train")
    owners = {}
    for asset in assets:
        for key in (asset.asset_id, asset.base_model_id, asset.parent_id,
                    asset.metadata.get("source_base_model_id"), asset.metadata.get("source_parent_id")):
            if key and owners.setdefault(key, asset.group_id) != asset.group_id:
                raise BoundaryViolationError("train lineage crosses groups")
    return registry, stratify(assets, fold)


def _axis_scale(obj: dict, factors: np.ndarray) -> dict:
    def transform(points):
        return tuple(tuple(map(float, point)) for point in np.asarray(points) * factors)

    hidden = obj["hidden_props"].copy()
    volume = float(np.prod(factors))
    hidden["mass_kg"] *= volume
    for axis, factor in zip("xyz", factors):
        key = f"com_{axis}_m"
        if key in hidden:
            hidden[key] *= float(factor)
    inertia = np.array(obj["diagonal_inertia_kg_m2"])
    # INVARIANT: Ixx = integral(y² + z²) dm, so the three second moments scale independently.
    moments = np.maximum(0.0, inertia.sum() / 2 - inertia) * factors**2 * volume
    result = dict(obj, hidden_props=hidden, vertices_local_m=transform(obj["vertices_local_m"]),
                  bbox_extents_m=tuple(map(float, obj["bbox_extents_m"] * factors)),
                  mesh_pieces=tuple(transform(piece) for piece in obj["mesh_pieces"]),
                  diagonal_inertia_kg_m2=tuple(map(float, moments.sum() - moments)), axis_factors=tuple(map(float, factors)))
    if "com_offset_m" in obj:
        result["com_offset_m"] = tuple(map(float, obj["com_offset_m"] * factors))
    return result


def augment(obj: dict, bucket: str, task: str, box_limit_m: float = .139) -> dict:
    if obj["split_name"] != "train":
        raise BoundaryViolationError("train objects required")
    if bucket == "nominal":
        return obj
    stress = bucket in ("elongated", "flat", "heavy")
    span = .095 if stress else int(bucket.split("_")[1][:-2]) / 1000
    if task == "T6":
        span = .19 + span
    if bucket in ("elongated", "flat"):
        dims = np.array(obj["bbox_extents_m"])
        ratios = (1., .32, .32) if bucket == "elongated" else (1., .85, .20)
        obj = _axis_scale(obj, max(dims) * np.array(ratios) / dims)
    factor = span / max(obj["bbox_extents_m"])
    if task == "T7_in_box":
        factor = min(factor, box_limit_m / math.hypot(*obj["bbox_extents_m"]))
    result = rescale_tabletop_object(obj, factor)
    mass = result["hidden_props"]["mass_kg"]
    target = .85 if bucket == "heavy" else min(.65, max(.02, mass))
    result["hidden_props"]["mass_kg"] = target
    result["diagonal_inertia_kg_m2"] = tuple(i * target / mass for i in result["diagonal_inertia_kg_m2"])
    return result


def _fits(obj: dict, task: str, seed: int) -> bool:
    dims = obj["bbox_extents_m"]
    if task == "T7_in_box":
        return math.hypot(*dims) <= .14
    if task == "T7_in_cabinet":
        variant = ("cabinet_standard", "cabinet_clutter")[(seed // 3) % 2]
        return max(dims[:2]) <= .11 and dims[2] <= IN_CABINET_VARIANTS[variant].clear_height_m - .09
    if task == "T6":
        return .04 <= max(dims) <= 1.2
    return max(dims) <= (.108 if task == "T5" else .18)


class _Selection(FocalAssetPartition):
    """Only selected meshes are drawable. Parent records are lineage evidence only."""

    def __init__(self, registry: AssetRegistry, selected: list[AssetEntry]):
        if not selected:
            raise BoundaryViolationError("empty selection")
        known = {}
        for entry in selected:
            for key in (entry.base_model_id, entry.parent_id):
                if key:
                    source = registry.get_asset(key)
                    if source.split_name != "train" or source.group_id != entry.group_id:
                        raise BoundaryViolationError("inconsistent source lineage")
                    known[key] = source
        super().__init__(selected[0], selected[1:], known)

    def partition_view(self, split_name, val_groups=None):
        if split_name != "train":
            raise BoundaryViolationError("unexpected partition")
        return super().partition_view(split_name, val_groups)


def _source_mesh(asset: AssetEntry) -> dict:
    from cap_sandbox_train import _prepare_train_mesh_obj, asset_allowed_root

    meta = asset.metadata
    if not meta["urdf_root"] or not meta["urdf_relpath"]:
        raise FileNotFoundError("missing geometry")
    root = Path(meta["urdf_root"])
    obj = dict(asset_id=asset.asset_id, spawn_pose=(0., 0., 0., 1., 0., 0., 0.),
               hidden_props=dict(mass_kg=asset.mass_kg, fixed=False, friction=asset.friction,
                                 **{f"com_{k}_m": v for k, v in zip("xyz", asset.com_offset_m)}))
    mesh = _prepare_train_mesh_obj(obj, asset, root / meta["urdf_relpath"], asset_allowed_root(root))
    mesh.pop("render_urdf_path")
    return mesh


def _compile(case, task: str, bucket: str, task_id, track, mode, box_limit_m: float):
    from cap_sandbox_train import _build_train_carrier, _build_train_cluster

    registry, pool = _pool(os.environ.get("AG_XHAND_V1_ROOT", ""), os.environ.get("AG_XHAND_V1_URDF_ROOT", ""), case.fold)
    if getattr(case, "funnel", False) and case.validation and case.fold == 3 and not case.fixture:
        from cap_runtime import eval_funnel

        pool = tuple(a for a in pool if eval_funnel._tier(a.group_id) != "T3")
        if not pool:
            raise BoundaryViolationError("empty confirmation pool")
    index = case.seed // 3 if case.task == "T7" else case.seed
    stride = 1 if task == "T6" else 8
    offset = (index * stride + TASKS.index(task) * 997) % len(pool)
    selected = []
    smallest = None
    unreadable = infeasible = 0
    for i in range(len(pool)):
        asset = pool[(offset + i) % len(pool)]
        if asset.split_name != "train" or compute_cap_train_fold(asset.group_id) != case.fold:
            raise BoundaryViolationError("asset outside held-out fold")
        try:
            obj = _source_mesh(asset)
        except (PermissionError, FileNotFoundError):
            unreadable += 1
            continue
        if min(obj["bbox_extents_m"]) <= 0:
            infeasible += 1
            continue
        obj = augment(obj, bucket, task, box_limit_m)
        if not _fits(obj, task, case.seed):
            infeasible += 1
            continue
        if task == "T7_in_box" and bucket == "nominal":
            diameter = math.hypot(*obj["bbox_extents_m"])
            if diameter > box_limit_m:
                if smallest is None or diameter < smallest[0]:
                    smallest = (diameter, asset, obj)
                infeasible += 1
                continue
        if task == "T6":
            obj = _build_train_carrier(obj, case.seed % 2 == 0, prepared=bucket != "nominal")
        selected.append((asset, obj))
        if len(selected) == stride:
            break
    if not selected and smallest is not None:
        selected.append(smallest[1:])
        infeasible -= 1
    if not selected:
        raise ValueError(f"no eligible train meshes ({unreadable} unreadable, {infeasible} infeasible)")
    meshes = {asset.asset_id: obj for asset, obj in selected}
    entries = [replace(asset, bbox_extents_m=obj["bbox_extents_m"], vertices_local_m=obj["vertices_local_m"],
                       mass_kg=obj["hidden_props"]["mass_kg"]) for asset, obj in selected]
    compiler = TaskCompiler(_Selection(registry, entries))
    scene = compiler.compile_episode(task_id, "train", case.seed, track, mode, **clutter_tier_options(case))
    objects = []
    for item in scene.objects:
        mesh = meshes[item["asset_id"]]
        obj = dict(item | mesh, spawn_pose=item["spawn_pose"] if task != "T6" else mesh["spawn_pose"],
                   hidden_props=item["hidden_props"] | mesh["hidden_props"])
        objects.append(obj)
    if task == "T5" and bucket == "nominal" and len(objects) >= 3 and scene.target_indices:
        protected = scene.protected_indices[0] if scene.protected_indices else len(objects) - 1
        objects = _build_train_cluster([objects[i] for i in scene.target_indices], objects[protected], scene.table_height_m)
    metadata = dict(scene.task_metadata, scale_bucket=bucket, unreadable=unreadable, infeasible=infeasible)
    return replace(scene, objects=tuple(objects), task_metadata=metadata)


def compile_validation(case, task_id, track, mode):
    if not case.validation or case.fixture or case.split != "train":
        raise BoundaryViolationError("validation requires real train assets")
    if getattr(case, "t5_recipe", None):
        from cap_runtime import wiring

        bound = wiring.bind_validation(case)
        return wiring.frozen_scene(bound, task_id, bound.partition, bound.seed, track, mode)
    task = case.task
    index = case.seed
    if task == "T7":
        index, remainder = divmod(case.seed, 3)
        if not remainder:
            raise ValueError("expected a confined T7 seed")
        task = TASKS[2 + remainder]
    buckets = PROFILES[case.scale_profile]
    shift = index // len(buckets) if task == "T5" and len(buckets) == 5 else 0
    bucket = buckets[(index + shift) % len(buckets)]
    try:
        return _compile(case, task, bucket, task_id, track, mode, .14 if bucket == "nominal" else .139)
    except InvalidContractError as exc:
        if task != "T7_in_box" or str(exc) not in (
                "cannot fit drop within bin", "no bin-sized objects", "no bin-sized objects in partition"):
            raise
        return _compile(case, task, bucket, task_id, track, mode, .085)

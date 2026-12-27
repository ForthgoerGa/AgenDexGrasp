"""Deterministic asset selection and target binding for frozen evaluations."""

import hashlib
import hmac
import inspect
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import replace
from typing import Sequence

from dg_assets import AssetEntry, AssetRegistry, PartitionView, compute_cap_train_fold
from dg_contracts import BoundaryViolationError, ObservationTrack, TaskId


T5_CARDINALITIES = (2, 3, 4, 2, 3)
T5_RECIPES = {"t5-pair-v1": 2, "t5-triple-v1": 3}


def t5_identity(recipe: str | None) -> dict[str, str]:
    if recipe is None:
        return {}
    if not isinstance(recipe, str) or recipe not in T5_RECIPES:
        raise ValueError("unknown T5 recipe")
    return dict(t5_recipe=recipe, t5_batch_id=f"{recipe}-20261218")


def t5_residues(task: str, recipe: str) -> tuple[int, ...]:
    if task != "T5" or not isinstance(recipe, str) or recipe not in T5_RECIPES:
        raise ValueError("fixed T5 recipe requires task T5")
    return tuple(i for i, n in enumerate(T5_CARDINALITIES) if n == T5_RECIPES[recipe])


def t5_seed(index: int, recipe: str) -> int:
    """Map consecutive schedule positions onto native TaskCompiler seeds, without rejection."""
    cycle = t5_residues("T5", recipe)
    if type(index) is not int or index < 0:
        raise ValueError("invalid T5 index")
    block, pos = divmod(index, len(cycle))
    return block * len(T5_CARDINALITIES) + cycle[pos]


def t5_index(seed: int, recipe: str | None) -> int:
    """Invert the mapping before indexing a stratified pool, even when its size is divisible by five."""
    if recipe is None:
        return seed
    cycle = t5_residues("T5", recipe)
    if type(seed) is not int or seed < 0 or seed % len(T5_CARDINALITIES) not in cycle:
        raise ValueError("seed does not match T5 recipe")
    return (seed // len(T5_CARDINALITIES)) * len(cycle) + cycle.index(seed % len(T5_CARDINALITIES))


def t5_options(case) -> dict[str, str]:
    recipe = getattr(case, "t5_recipe", None)
    return {} if recipe is None else dict(t5_recipe=recipe)


def check_t5_case(task: str, seed: int, recipe: str | None) -> None:
    if recipe is not None:
        if task != "T5":
            raise ValueError("fixed T5 recipe requires task T5")
        t5_index(seed, recipe)


def check_t5_identity(row: dict, recipe: str | None) -> None:
    expected = t5_identity(recipe)
    if any(row.get(k) != expected.get(k) for k in ("t5_recipe", "t5_batch_id")):
        raise ValueError("T5 recipe or batch mismatch")


def check_t5_receipt(row: dict, recipe: str | None) -> None:
    check_t5_identity(row, recipe)
    if recipe is not None:
        n = T5_RECIPES[recipe]
        if (type(row.get("n_targets")) is not int or row["n_targets"] != n
                or type(row.get("n_objects")) is not int or row["n_objects"] != n + 1):
            raise ValueError("T5 receipt cardinality mismatch")


def check_t5_scene(scene, recipe: str, seed: int, primary_asset_id: str) -> None:
    from dg_tasks import compute_seed_commitment, tabletop_task_rules

    check_t5_case(scene.task_id.value, seed, recipe)
    n = T5_RECIPES[recipe]
    rules = tabletop_task_rules(TaskId.T5, cardinality=n)
    commitment = compute_seed_commitment(TaskId.T5, scene.split_name, scene.split_digest, seed,
                                         forced_target_asset_id=primary_asset_id)
    if (scene.seed_commitment != commitment or scene.track != ObservationTrack.G1
            or scene.target_indices != rules.target_indices
            or scene.protected_indices != rules.protected_indices or scene.forbidden_indices
            or len(scene.objects) != n + 1 or scene.objects[0]["asset_id"] != primary_asset_id
            or any(obj["role"] != ("target" if i < n else "protected") for i, obj in enumerate(scene.objects))
            or scene.hold_s != rules.hold_s or scene.max_steps != rules.max_steps
            or scene.budget.max_steps != rules.max_steps or scene.instruction != rules.instruction
            or any(scene.task_metadata.get(k) != v for k, v in rules.metadata.items())):
        raise BoundaryViolationError("compiled T5 scene violates the fixed recipe")
    check_t5_identity(scene.task_metadata, recipe)


TARGET_GEOM_FIELDS = ("n_targets", "min_target_z_m", "min_target_extent_m",
                      "max_target_extent_m", "min_target_max_extent_m")
SCENE_GEOMETRY_FIELDS = (*TARGET_GEOM_FIELDS, "n_objects", "clutter_tier", "t5_recipe", "t5_batch_id")
TRAIN_GEOMETRY_FIELDS = ("extents", "mass_kg", "span_m", *SCENE_GEOMETRY_FIELDS)


def case_wire_dict(case) -> dict:
    payload = vars(case).copy()
    if not case.funnel:
        payload.pop("funnel")
    if case.focal_asset_id is None:
        payload.pop("focal_asset_id")
    if payload.get("t5_recipe") is None:
        payload.pop("t5_recipe", None)
    if case.clutter_tier is None:
        payload.pop("clutter_tier", None)
    if not case.shared_entry:
        payload.pop("shared_entry", None)
    if case.scale_profile is None:
        payload.pop("scale_profile")
    return payload


def clutter_tier_options(case) -> dict[str, str]:
    tier = getattr(case, "clutter_tier", None)
    return {} if tier is None else {"clutter_tier": tier}


def scene_geometry_summary(scene) -> dict[str, int | float | str]:
    targets = [scene.objects[i] for i in scene.target_indices]
    result: dict[str, int | float | str] = dict(n_objects=len(scene.objects), **target_geometry_summary(targets))
    metadata = getattr(scene, "task_metadata", {})
    tier = metadata.get("tier")
    if tier in ("sparse", "dense", "ultra"):
        result["clutter_tier"] = str(tier)
    if isinstance(metadata, Mapping) and "t5_recipe" in metadata:
        recipe = metadata["t5_recipe"]
        check_t5_identity(metadata, recipe)
        result.update(t5_identity(recipe))
        check_t5_receipt(result, recipe)
    return result


def target_geometry_summary(targets: Sequence[dict]) -> dict[str, int | float]:
    extents = [tuple(float(v) for v in obj["bbox_extents_m"]) for obj in targets if obj.get("bbox_extents_m")]
    if not extents:
        return {}
    return dict(
        n_targets=len(extents),
        min_target_z_m=min(e[2] for e in extents),
        min_target_extent_m=min(min(e) for e in extents),
        max_target_extent_m=max(max(e) for e in extents),
        min_target_max_extent_m=min(max(e) for e in extents),
    )


class FocalAssetPartition(AssetRegistry):
    def __init__(self, primary: AssetEntry, companions: Sequence[AssetEntry], known: dict):
        super().__init__()
        selected = [primary, *companions]
        if any(a.split_name != primary.split_name for a in (*selected, *known.values())):
            raise BoundaryViolationError("inconsistent split")
        groups = {}
        for asset in (*selected, *known.values()):
            for key in (asset.asset_id, asset.base_model_id, asset.parent_id,
                        asset.metadata.get("source_base_model_id"), asset.metadata.get("source_parent_id")):
                if key and groups.setdefault(key, asset.group_id) != asset.group_id:
                    raise BoundaryViolationError("inconsistent lineage")
        self.known = known
        self.view = PartitionView(primary.split_name, selected, known_assets=known)
        for robot in AssetRegistry.load_tier0_catalog().list_embodiments(admitted_only=True):
            self.admit_embodiment(robot)

    def partition_view(self, split_name, val_groups=None):
        if split_name != self.view.split_name or val_groups is not None:
            raise BoundaryViolationError("unexpected partition")
        return self.view


def select_companion_assets(pool: Sequence[AssetEntry], primary: AssetEntry, *, split_name: str, task: str,
                            episode_idx: int, count: int = 15, fold: int | None = None) -> list[AssetEntry]:
    if primary.split_name != split_name or (fold is not None and compute_cap_train_fold(primary.group_id) != fold):
        raise BoundaryViolationError("primary outside requested partition")
    if count <= 0:
        return []
    key = hashlib.sha256(f"dg-companions-v2:{split_name}:{fold}:{task}:{episode_idx}:{primary.asset_id}".encode()).digest()
    pool_by_id = {a.asset_id: a for a in pool if a.split_name == split_name and a.asset_id != primary.asset_id
                  and (fold is None or compute_cap_train_fold(a.group_id) == fold)}
    groups = {primary.group_id}
    selected, repeated = [], []
    for name in sorted(pool_by_id, key=lambda k: hmac.digest(key, k.encode(), "sha256")):
        asset = pool_by_id[name]
        (repeated if asset.group_id in groups else selected).append(asset)
        groups.add(asset.group_id)
        if len(selected) == count:
            break
    return selected + repeated[:count - len(selected)]


def aspect_bucket(extents: tuple) -> str:
    small, mid, large = sorted(extents)
    if large >= 2 * mid:
        return "elongated"
    return "flat" if mid >= 2 * small else "compact"


def size_bucket(span_m: float) -> str:
    return "<50mm" if span_m < .05 else ">100mm" if span_m > .10 else "50-100mm"


def mass_bucket(mass_kg: float) -> str:
    return "<100g" if mass_kg < .1 else ">300g" if mass_kg > .3 else "100-300g"


def stratified_order(assets: Sequence[AssetEntry], *, split_name: str, fold: int | None, task: str) -> list[AssetEntry]:
    key = hashlib.sha256(f"dg-order-v2:{split_name}:{fold}:{task}".encode()).digest()

    def rank(value):
        return hmac.digest(key, str(value).encode(), "sha256")

    buckets = defaultdict(deque)
    for asset in sorted(assets, key=lambda a: rank(a.asset_id)):
        if asset.split_name != split_name:
            raise BoundaryViolationError("unexpected asset split")
        if fold is not None and compute_cap_train_fold(asset.group_id) != fold:
            raise BoundaryViolationError("unexpected asset fold")
        extents = asset.bbox_extents_m
        buckets[aspect_bucket(extents), size_bucket(max(extents)), mass_bucket(asset.mass_kg)].append(asset)
    queues = deque(buckets[k] for k in sorted(buckets, key=rank))
    result = []
    while queues:
        queue = queues.popleft()
        result.append(queue.popleft())
        if queue:
            queues.append(queue)
    return result


def balanced_episode_seed(base_seed: int, task: str, idx: int, *, residue: int | None = None,
                          modulus: int | None = None, t5_recipe: str | None = None) -> int:
    base = base_seed * 10007
    if t5_recipe is not None:
        if task != "T5" or residue is not None or modulus is not None:
            raise ValueError("conflicting fixed T5 schedule")
        return t5_seed(base + idx, t5_recipe)
    if task in ("T5", "T6"):
        modulus = 5 if task == "T5" else 2
        if residue is None:
            return base + (-base % modulus) + idx
    elif task in ("T7", "T7_in_cabinet", "T7_in_box"):
        if modulus not in (None, 3, 6):
            raise ValueError("T7 seed modulus must be 3 or 6")
        fixed = {"T7_in_cabinet": 1, "T7_in_box": 2}.get(task)
        if modulus == 6:
            if residue is None:
                residue = base_seed if fixed is None or base_seed % 3 == fixed else fixed
            return base + idx * 6 + (residue - base) % 6
        family = residue % 3 if residue is not None else fixed
        if family is None and base_seed % 3:
            family = base_seed % 3
        cycle = (1, 2, 4, 5) if family is None else (family, family + 3)
        block, pos = divmod(idx, len(cycle))
        return base + (-base % 6) + block * 6 + cycle[pos]
    else:
        return base + idx
    return base + idx * modulus + (residue - base) % modulus


def compile_with_forced_target(compiler, task_id, split_name, seed, track, mode, primary_asset_id, *,
                               clutter_tier: str | None = None):
    compile_episode = compiler.compile_episode
    args = task_id, split_name, seed, track, mode
    parameters = inspect.signature(compile_episode).parameters
    kwargs = {}
    if clutter_tier is not None and "clutter_tier" in parameters:
        kwargs["clutter_tier"] = clutter_tier
    if "forced_target_asset_id" in parameters:
        return compile_episode(*args, forced_target_asset_id=primary_asset_id, **kwargs)
    scene = compile_episode(*args, **kwargs)
    if not scene.target_indices or any(scene.objects[i]["asset_id"] == primary_asset_id for i in scene.target_indices):
        return scene
    index = next((i for i, obj in enumerate(scene.objects) if obj["asset_id"] == primary_asset_id), None)
    first = scene.target_indices[0]
    objects = list(scene.objects)

    def place(dst, obj):
        slot = scene.objects[dst]
        objects[dst] = dict(obj, **{k: slot[k] for k in ("name", "role", "spawn_pose") if k in slot})

    if index is None:
        partition = compiler.asset_registry
        primary = partition.view.get(primary_asset_id)
        single = type(compiler)(FocalAssetPartition(primary, (), partition.known)).compile_episode(*args, **kwargs)
        if len(objects) == 1:
            return single
        place(first, single.objects[single.target_indices[0]])
    else:
        place(first, scene.objects[index])
        place(index, scene.objects[first])
    return replace(scene, objects=tuple(objects))

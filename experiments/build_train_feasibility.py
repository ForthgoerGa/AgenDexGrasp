"""Build the operator's train-only geometric qualification index."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "packages/dg_contracts/src"),
                    *(str(ROOT / "trusted" / name / "src") for name in ("dg_assets", "dg_records", "dg_tasks"))]

from dg_assets import (AssetEntry, AssetRegistry, PartitionView, compute_cap_train_fold,
                       load_pinned_train_catalog, load_urdf_collision_geometry)
from dg_contracts import BoundaryViolationError, InvalidContractError
from dg_tasks import IN_BOX_VARIANTS, IN_CABINET_VARIANTS

if __package__:
    from .cap_scene_shared import aspect_bucket, mass_bucket, size_bucket
else:
    from cap_scene_shared import aspect_bucket, mass_bucket, size_bucket


Probe = Callable[[str, str, int], Mapping[str, Any]]
SPEC = ROOT / "assets/splits/xhand_v1_spec.json"
_CATALOG_LOCK = threading.Lock()


def _guard(path: Path) -> None:
    if any(part.lower() in ("sealed-test", "test.txt") for part in path.parts):
        raise BoundaryViolationError("forbidden partition path")


def _safe_path(path: Path) -> Path:
    path = path.absolute()
    _guard(path)
    if ".." in path.parts or any(p.is_symlink() for p in (*reversed(path.parents), path)):
        raise BoundaryViolationError("unsafe asset path")
    return path


def _catalog(asset_root: Path | None) -> tuple[Path, tuple[AssetEntry, ...]]:
    """Scope the CLI root override to the environment-based repository pin check."""
    with _CATALOG_LOCK:
        previous = os.environ.get("AG_XHAND_V1_ROOT")
        if asset_root is None:
            if not previous:
                raise ValueError("specify --asset-root or AG_XHAND_V1_ROOT")
            return _safe_path(Path(previous)), load_pinned_train_catalog(SPEC).list_assets("train")
        try:
            os.environ["AG_XHAND_V1_ROOT"] = str(asset_root)
            return asset_root, load_pinned_train_catalog(SPEC).list_assets("train")
        finally:
            if previous is None:
                del os.environ["AG_XHAND_V1_ROOT"]
            else:
                os.environ["AG_XHAND_V1_ROOT"] = previous


def _fits(ext: tuple[float, float, float]) -> dict[str, bool]:
    width = max(ext[:2])
    diagonal = math.hypot(*ext)
    flags = dict(fits_t3=width <= .58, fits_t5=True, fits_t6=True)
    for name, spec in IN_CABINET_VARIANTS.items():
        flags["fits_t7_" + name] = width <= .11 and ext[2] <= spec.clear_height_m - .09
    for name in IN_BOX_VARIANTS:
        flags["fits_t7_" + name] = diagonal <= .14
    return flags


def _static(asset: AssetEntry, root: Path | None, urdf_path: Path | None, synthetic: bool) -> dict[str, Any]:
    row = dict(asset_id=asset.asset_id, group_id=asset.group_id, fold=compute_cap_train_fold(asset.group_id),
               stage2_status="unprobed", settle_status="unprobed", valid_attempt_idx=None, excluded_reason=None)

    def exclude(reason: str) -> dict:
        return dict(row, excluded_reason=reason)

    if urdf_path is None:
        if not synthetic:
            return exclude("missing_urdf")
        vertices = asset.vertices_local_m
        ext = asset.bbox_extents_m
    else:
        if root is None:
            return exclude("symlink_or_boundary")
        path = root / urdf_path
        try:
            if not path.is_relative_to(root):
                return exclude("symlink_or_boundary")
            _safe_path(path)
            model = ET.parse(path)
        except BoundaryViolationError:
            return exclude("symlink_or_boundary")
        except FileNotFoundError:
            return exclude("missing_urdf")
        except (ET.ParseError, OSError, LookupError, ValueError):
            return exclude("malformed_urdf")
        for mesh in model.iter("mesh"):
            _guard(Path(mesh.get("filename", "")))
        try:
            geometry = load_urdf_collision_geometry(path, allowed_root=root)
        except BoundaryViolationError:
            return exclude("symlink_or_boundary")
        except FileNotFoundError:
            return exclude("missing_mesh")
        except InvalidContractError as exc:
            if "finite" in str(exc) or "invalid collision vertices" in str(exc):
                return exclude("non_finite_vertices")
            return exclude("malformed_urdf")
        except (OSError, ET.ParseError, LookupError, ValueError, AttributeError, OverflowError):
            return exclude("malformed_urdf")
        ext = tuple(map(float, geometry.bbox_extents_m))
        vertices = geometry.vertices_local_m
    points = np.asarray(vertices, dtype=float)
    if not np.isfinite(points).all() or not np.isfinite(ext).all():
        return exclude("non_finite_vertices")
    if min(ext) <= 1e-4:
        return exclude("zero_extent")
    if np.linalg.matrix_rank(points - points[0]) < 3:
        return exclude("degenerate_volume")
    return dict(row, bbox_extents_m=list(ext), diagonal_m=math.hypot(*ext), aspect_bucket=aspect_bucket(ext),
                size_bucket=size_bucket(max(ext)), mass_bucket=mass_bucket(asset.mass_kg), **_fits(ext))


def _settle(row: dict, task: str, probe: Probe) -> None:
    for idx in range(3):
        result = probe(row["asset_id"], task, idx)
        row.update(max_shift_m=result["max_shift_m"], settle_task=task)
        if result["ok"] is True:
            row.update(stage2_status="passed", settle_status="passed", valid_attempt_idx=idx)
            return
    row.update(stage2_status="failed", settle_status="failed", excluded_reason=result["reason"] or "settle_failed")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def build_train_feasibility(
    assets: Iterable[AssetEntry] | None = None, *, asset_root: str | Path | None = None,
    out_path: str | Path | None = None, urdf_paths: Mapping[str, str | Path] | None = None,
    tier0: bool = False, limit: int | None = None, workers: int = 1,
    recipe_rev: str = "v2", rig_digest: str = "", sim_build: str = "",
    physics_cfg: Mapping[str, Any] | None = None, reset_rev: str = "v2",
    settle_probe_fn: Probe | None = None, task: str = "T3",
) -> dict[str, Any]:
    if workers < 1 or (limit is not None and limit < 0):
        raise ValueError("invalid limit or worker count")
    root = _safe_path(Path(asset_root)) if asset_root is not None else None
    output = _safe_path(Path(out_path)) if out_path is not None else None
    synthetic = assets is None and tier0
    pinned = assets is None and not tier0
    if assets is None:
        if tier0:
            fixtures = AssetRegistry.load_tier0_catalog().list_assets("tier0")
            assets = tuple(replace(a, split_name="train") for a in fixtures)
        else:
            root, assets = _catalog(root)
    paths = urdf_paths or {}
    for path in paths.values():
        _guard(Path(path))
    known, jobs = {}, []
    for asset in assets:
        if asset.split_name != "train" or asset.asset_id in known:
            raise BoundaryViolationError("unique training entries required")
        known[asset.asset_id] = asset
        meta = asset.metadata
        for field in ("urdf_root", "urdf_path", "urdf_relpath"):
            if meta.get(field):
                _guard(Path(meta[field]))
        raw = paths.get(asset.asset_id) or meta.get("urdf_path") or meta.get("urdf_relpath")
        boundary = root
        if meta.get("urdf_root") and asset.asset_id not in paths:
            boundary = Path(meta["urdf_root"])
            if not boundary.is_absolute() and root:
                boundary = root / boundary
            if not pinned and root and not boundary.is_relative_to(root):
                raise BoundaryViolationError("URDF root outside supplied asset root")
            boundary = _safe_path(boundary)
        jobs.append((asset, boundary, Path(raw) if raw else None))
    jobs = sorted(jobs, key=lambda job: job[0].asset_id)[:limit]
    view = PartitionView("train", (job[0] for job in jobs), known_assets=known)
    params = dict(split_digest=view.split_digest, recipe_rev=recipe_rev, rig_digest=rig_digest,
                  sim_build=sim_build, physics_cfg=dict(physics_cfg or {}), reset_rev=reset_rev)
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
    def qualify(job: tuple[AssetEntry, Path | None, Path | None]) -> dict:
        asset, boundary, path = job
        return _static(view.get(asset.asset_id), boundary, path, synthetic)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        entries = {row["asset_id"]: row for row in executor.map(qualify, jobs)}
    exclusions, folds = Counter(), Counter()
    fits = dict.fromkeys(_fits((0., 0., 0.)), 0)
    for row in entries.values():
        if settle_probe_fn and not row["excluded_reason"]:
            _settle(row, task, settle_probe_fn)
        if row["excluded_reason"]:
            exclusions[row["excluded_reason"]] += 1
        else:
            folds[str(row["fold"])] += 1
            for flag in fits:
                fits[flag] += int(row[flag])
    summary = dict(requested=len(entries), qualified=sum(folds.values()), excluded_by_reason=dict(exclusions),
                   fits_counts=fits, fold_counts=dict(folds))
    result = dict(schema="train_feasibility_v2", index_key=key, split_name="train",
                  **params, summary=summary, entries=entries)
    if output is not None:
        _write(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tier0", action="store_true")
    args = parser.parse_args()
    result = build_train_feasibility(asset_root=args.asset_root, out_path=args.out, limit=args.limit,
                                     workers=args.workers, tier0=args.tier0)
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()

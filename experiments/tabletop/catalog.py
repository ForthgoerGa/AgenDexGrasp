"""Single train-only catalog for every tabletop task and robot."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from dg_assets import compute_cap_train_fold, load_pinned_train_catalog
from dg_contracts import BoundaryViolationError

from tabletop_spec import LOCK, ROOT, SPEC, digest

SPLIT_SPEC = ROOT / SPEC["split_spec"]


@lru_cache(maxsize=1)
def _training(root):
    train = root / "train.txt"
    if train.is_symlink():
        raise BoundaryViolationError("symlinked training split")
    registry = load_pinned_train_catalog(SPLIT_SPEC)
    return registry, hashlib.sha256(train.read_bytes()).hexdigest()


def training():
    return _training(Path(os.environ["AG_XHAND_V1_ROOT"]))


def lineage(entry):
    if entry.split_name != "train":
        raise BoundaryViolationError("tabletop requires train assets")
    return dict(
        asset_id=entry.asset_id, split_name=entry.split_name, group_id=entry.group_id,
        base_model_id=entry.metadata["source_base_model_id"],
        parent_id=entry.metadata["source_parent_id"],
        train_fold=compute_cap_train_fold(entry.group_id),
    )


def validate_manifest(data):
    registry, train_sha256 = training()
    if data["train_sha256"] != train_sha256:
        raise BoundaryViolationError("tabletop cache belongs to another split")
    for sample in data["objects"].values():
        info = sample["info"]
        fields = lineage(registry.get_asset(info["asset_id"]))
        for source, key in (("split", "split_name"), ("group", "group_id"),
                            ("parent", "parent_id"), ("base_model_id", "base_model_id")):
            if info[source] != fields[key]:
                raise BoundaryViolationError(f"incorrect tabletop {source}")


def validate_assets(checksums: dict[str, str]) -> None:
    files = {
        k: v for k, v in checksums.items()
        if k != "robots/xarm7_xhand_left.urdf" and not k.endswith(".json")
    }
    if digest(files) != LOCK["asset_files_sha256"]:
        raise BoundaryViolationError("tabletop_v1 visual or collision asset set changed")

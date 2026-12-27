import hashlib
import json
import os
from pathlib import Path

from dg_contracts import BoundaryViolationError, InvalidContractError

from .registry import AssetRegistry


def load_pinned_train_catalog(spec_path: str | Path) -> AssetRegistry:
    """Verify the repository split pin before loading the training catalog."""
    path = Path(spec_path)
    if path.is_symlink() or not path.is_file():
        raise InvalidContractError("missing or symlinked split spec")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(spec, dict) or spec.get("split_name") != "xhand_v1"
            or spec.get("env_var") != "AG_XHAND_V1_ROOT"):
        raise InvalidContractError("expected the xhand_v1 split spec for AG_XHAND_V1_ROOT")
    expected = spec.get("expected_counts")
    for key in ("train_instances", "train_base_models", "train_groups"):
        if not isinstance(expected, dict) or type(expected.get(key)) is not int or expected[key] <= 0:
            raise InvalidContractError(f"invalid xhand_v1 count for {key}")

    directory = os.environ.get("AG_XHAND_V1_ROOT")
    if not directory:
        raise InvalidContractError("missing AG_XHAND_V1_ROOT")
    root = Path(directory)
    sums = root / "SHA256SUMS"
    if root.is_symlink() or sums.is_symlink() or not sums.is_file():
        raise InvalidContractError("missing or symlinked xhand_v1 root or SHA256SUMS")
    with sums.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.get("sha256sums_digest"):
        raise BoundaryViolationError("SHA256SUMS does not match the xhand_v1 split spec")

    registry = AssetRegistry.load_xhand_v1_train_catalog(root)
    train = registry.list_assets("train")
    counts = {
        "train_instances": len(train),
        "train_base_models": len({a.metadata["source_base_model_id"] for a in train}),
        "train_groups": len({a.group_id for a in train}),
    }
    for key, count in counts.items():
        if count != expected[key]:
            raise BoundaryViolationError(f"xhand_v1 {key} mismatch, expected {expected[key]}, got {count}")
    return registry

"""Job-scoped physical installation from a pinned candidate catalog."""

import hashlib
import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from arm_intake import _arm
from environment import Installation, _installation
from rig_catalog import Catalog


@contextmanager
def job_installation(catalog: Catalog, snapshot_pin: str, rig: str, task: str,
                     *, workspace: Path | None = None) -> Iterator[Installation]:
    """Hold the private directory until the worker releases the job and its retries."""
    snapshot = catalog.load(snapshot_pin, rig, task)
    if snapshot.manifest_sha256 != snapshot_pin:
        raise ValueError("unexpected catalog version")
    profile = json.loads(snapshot.profile_json)
    profile.pop("native_left_flange_link", None)
    for field in ("home_rad", "dual_home_rad", "flange_align_xyz_m", "flange_align_rpy_rad"):
        if profile.get(field) is not None:
            profile[field] = tuple(profile[field])
    arm = _arm(profile)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in snapshot.files}
    with tempfile.TemporaryDirectory(dir=workspace, prefix="rig-") as directory:
        root = Path(directory).resolve() / "models"
        snapshot.materialize(root)
        with (root / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump({"sha256": hashes}, stream, sort_keys=True)
        installation = _installation(root, rig, task == "T6", candidate_arm=arm)
        if installation.digests != tuple(hashes[path.name] for path in installation.paths):
            raise ValueError("installation digest mismatch")
        yield installation

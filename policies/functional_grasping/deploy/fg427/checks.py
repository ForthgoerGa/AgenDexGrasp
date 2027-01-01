"""Release consistency checks, independent of Isaac Sim or robot drivers."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile
import numpy as np

from .configuration import HERE, check, load_json


def verify_runtime(root=HERE):
    root = Path(root)
    hashes = load_json(root / "runtime.json")["files"]
    check(bool(hashes), "empty runtime manifest")
    for name, expected in hashes.items():
        path = PurePosixPath(name)
        check(not path.is_absolute() and ".." not in path.parts, "unsafe resource name")
        file = root / path
        check(file.is_file() and not file.is_symlink(), f"missing resource {name}")
        check(
            sha256(file.read_bytes()).hexdigest() == expected,
            f"changed resource {name}",
        )
    return len(hashes)


def read_snapshot(path):
    """Accept only the two small, numeric arrays documented by the CLI."""
    path = Path(path)
    check(path.stat().st_size <= 12 * 1024**2, "snapshot too large")
    try:
        with ZipFile(path) as z:
            check(
                sorted(z.namelist()) == ["q.npy", "xyz.npy"],
                "expected exactly xyz and q",
            )
            check(z.getinfo("q.npy").file_size <= 4096, "joint array too large")
            check(
                z.getinfo("xyz.npy").file_size <= 10 * 1024**2, "cloud array too large"
            )
        with np.load(path, allow_pickle=False) as f:
            return f["xyz"], f["q"]
    except (BadZipFile, EOFError) as exc:
        raise ValueError("invalid snapshot NPZ") from exc

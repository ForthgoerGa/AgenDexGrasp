"""Build a new standalone tree from the repository and authorized runtime resources.

The external root can be an installed fg426, fg427 or a separate support
directory. Only the named files are consulted. No imports or object unpickling.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

DEPLOY = Path(__file__).resolve().parent
ROOT = DEPLOY.parent
EXTERNAL = {
    "_engine/" + name
    for name in ("motor.py", "physics_start.py", "scene.py", "setup424.py", "rig.py", "physics.kit")
}
for hand in ("XHand", "Shadow", "Wuji"):
    EXTERNAL.update({f"_engine/{hand}.npz", f"config/{hand}.model.json", f"config/{hand}.example.json"})


def source(relative, assets):
    key = Path(relative)
    if key.is_absolute() or ".." in key.parts or not key.parts:
        raise ValueError("Invalid manifest entry")
    if relative in EXTERNAL:
        return assets / key
    if key.parts[0] == "cross_a077_tri":
        return ROOT / key
    if key.parts[0] == "_engine" and key.name != "frozen.json":
        return ROOT / "pure25" / key.relative_to("_engine")
    return DEPLOY / "fg427" / key


def assemble(assets, target):
    manifest = DEPLOY / "fg427" / "runtime.json"
    hashes = json.loads(manifest.read_bytes())["files"]
    if target.exists() or not EXTERNAL.issubset(hashes):
        raise ValueError("Use a new output directory and the complete release manifest")
    sources = {}
    for name, digest in hashes.items():
        src = source(name, assets)
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Version mismatch for {name}")
        sources[name] = data
    target.mkdir(parents=True)
    for name, data in sources.items():
        dest = target / "fg427" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    shutil.copy2(manifest, target / "fg427")
    shutil.copy2(ROOT.parents[1] / "LICENSE", target)
    for path in (
        "pyproject.toml",
        "read_only.py",
        "preview_page.py",
        "preview_template.html",
        "requirements-isaacsim.txt",
        "README.md",
    ):
        shutil.copy2(DEPLOY / path, target)
    print(f"Checked and staged {len(sources)} files in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Runtime root with _engine/ and config/")
    parser.add_argument("target", type=Path, help="New deployment directory")
    args = parser.parse_args()
    assemble(args.assets, args.target)

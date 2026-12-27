"""Validate the tracked train catalog and reproduce pinned runner inputs."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import runpy
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "task-general-v1"
SIDE = ROOT / "t6b-side20-v1"
BOX = ROOT / "box-min20-v1"
CLEAR = ROOT / "cabinet-clearance60-v2"
FRONT = ROOT / "cabinet-front-half-v1"
FRONT_CLUTTER = ROOT / "cabinet-front-half-clutter-v2"
FRONT_V3 = ROOT / "cabinet-front-half-v3"
CAB = ROOT / "cabinet-h20-v1-reference"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path}")


def read_catalog(source_path: Path) -> tuple[dict, dict[str, list[str]], bytes]:
    meta = json.loads((CAB / "manifest.json").read_bytes())
    require(BASE / "manifest.json", meta["parent_sha256"])
    require(BASE / "rules.py", meta["parent_rules_sha256"])
    require(CAB / "gate.py", meta["gate_sha256"])
    parent = json.loads((BASE / "manifest.json").read_bytes())
    require(source_path, parent["source_sha256"])
    source = json.loads(source_path.read_bytes())
    candidates = sorted(k for k, row in source["entries"].items() if row["fits_t5"])
    if hashlib.sha256(lines(candidates)).hexdigest() != parent["catalog_sha256"]:
        raise ValueError("Unexpected T5 catalog order")
    labels = {"G": "general", "C": "challenging", "-": "ineligible"}
    codes = "".join((ROOT / "membership.txt").read_text(encoding="ascii").splitlines())
    if len(codes) != 2 * len(candidates):
        raise ValueError("Expected one pair of membership codes per asset")
    pools = {"T5/candidates.txt": candidates}
    for task in ("T3", "Cabinet"):
        for label in ("general", "challenging"):
            pools[f"{task}/{label}.txt"] = []
    table = ["asset_id\tT3\tT5\tCabinet"]
    for asset, a, b in zip(candidates, codes[::2], codes[1::2], strict=True):
        t3, cabinet = labels[a], labels[b]
        table.append(f"{asset}\t{t3}\tcandidate\t{cabinet}")
        pools[f"T3/{t3}.txt"].append(asset)
        if cabinet != "ineligible":
            pools[f"Cabinet/{cabinet}.txt"].append(asset)
    for name, ids in pools.items():
        if hashlib.sha256(lines(ids)).hexdigest() != parent["files"][name]:
            raise ValueError(f"Catalog mismatch for {name}")
    side = json.loads((SIDE / "manifest.json").read_bytes())
    require(BASE / "manifest.json", side["parent_sha256"])
    require(SIDE / "gate.py", side["gate_sha256"])
    box = json.loads((BOX / "manifest.json").read_bytes())
    require(BASE / "manifest.json", box["parent_sha256"])
    require(BOX / "gate.py", box["gate_sha256"])
    predicate = runpy.run_path(str(BOX / "gate.py"))["general"]
    for label in ("general", "challenging"):
        pools[f"Box/{label}.txt"] = []
    for asset in candidates:
        row = source["entries"][asset]
        if row["fits_t7_box_standard"] and row["fits_t7_box_deep"]:
            label = "general" if predicate(row["bbox_extents_m"]) else "challenging"
            pools[f"Box/{label}.txt"].append(asset)
    for name in ("Box/general.txt", "Box/challenging.txt"):
        if hashlib.sha256(lines(pools[name])).hexdigest() != box["files"][name]:
            raise ValueError(f"Box catalog mismatch for {name}")
    clearance = json.loads((CLEAR / "manifest.json").read_bytes())
    require(BASE / "manifest.json", clearance["parent_sha256"])
    require(ROOT / "cabinet_clearance.py", clearance["gate_sha256"])
    front = json.loads((FRONT / "manifest.json").read_bytes())
    require(CLEAR / "manifest.json", front["parent_sha256"])
    require(ROOT / "cabinet_front_half.py", front["gate_sha256"])
    if front["version"] != FRONT.name:
        raise ValueError("Front-half Cabinet version mismatch")
    front_clutter = json.loads((FRONT_CLUTTER / "manifest.json").read_bytes())
    require(FRONT / "manifest.json", front_clutter["parent_sha256"])
    require(ROOT / "cabinet_front_half_clutter.py", front_clutter["gate_sha256"])
    if front_clutter["version"] != FRONT_CLUTTER.name:
        raise ValueError("Front-half clutter Cabinet version mismatch")
    front_v3 = json.loads((FRONT_V3 / "manifest.json").read_bytes())
    require(FRONT_CLUTTER / "manifest.json", front_v3["parent_sha256"])
    require(ROOT / "cabinet_front_half_v3.py", front_v3["gate_sha256"])
    if front_v3["version"] != FRONT_V3.name:
        raise ValueError("Modular front-half Cabinet version mismatch")
    gate = runpy.run_path(str(ROOT / "cabinet_clearance.py"))
    if clearance["version"] != CLEAR.name or gate["VERSION"] != CLEAR.name:
        raise ValueError("Cabinet version mismatch")
    eligible = sorted(pools["Cabinet/general.txt"] + pools["Cabinet/challenging.txt"])
    general = [key for key in eligible if gate["general_object"](source["entries"][key]["bbox_extents_m"])]
    challenging = sorted(set(eligible) - set(general))
    for name, ids in (("Cabinet/general.txt", general), ("Cabinet/challenging.txt", challenging)):
        if hashlib.sha256(lines(ids)).hexdigest() != clearance["files"][name]:
            raise ValueError(f"Cabinet v2 mismatch for {name}")
        pools[f"{CLEAR.name}/{name}"] = ids
    return source, pools, lines(table)


def lines(ids: list[str]) -> bytes:
    return ("\n".join(ids) + "\n").encode()


def subset(source: dict, ids: list[str]) -> bytes:
    rows = {key: source["entries"][key] for key in ids}
    counts = {k: sum(row[k] for row in rows.values()) for k in source["summary"]["fits_counts"]}
    folds = collections.Counter(str(row["fold"]) for row in rows.values())
    summary = dict(qualified=len(rows), requested=len(rows), excluded_by_reason={},
                   fits_counts=counts, fold_counts=folds)
    result = dict(source, entries=rows, summary=summary)
    result.pop("index_key")
    return (json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def build(source: dict, dest: Path, pools: dict[str, list[str]], table: bytes) -> None:
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    rules = runpy.run_path(str(BASE / "rules.py"))
    for task, predicate, fits in (
        ("T3", rules["t3"], ("fits_t3",)),
        ("Cabinet", rules["cabinet"], ("fits_t7_cabinet_standard", "fits_t7_cabinet_clutter")),
    ):
        eligible = {key: row for key, row in source["entries"].items() if all(row[k] for k in fits)}
        selected = sorted(key for key, row in eligible.items() if predicate(row["bbox_extents_m"]))
        if selected != pools[f"{task}/general.txt"] or (
            sorted(set(eligible) - set(selected)) != pools[f"{task}/challenging.txt"]
        ):
            raise ValueError(f"{task} rule and catalog disagree")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        base = stage / BASE.name
        for name, ids in pools.items():
            folder = base
            if name.startswith("Box/"):
                folder = stage / BOX.name
            elif name.startswith(CLEAR.name + "/"):
                folder = stage
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(lines(ids))
        for task in ("T3", "Cabinet"):
            path = base / task / "train_feasibility_v2.json"
            path.write_bytes(subset(source, pools[f"{task}/general.txt"]))
        cabinet = stage / CLEAR.name
        key = "Cabinet/train_feasibility_v2.json"
        (cabinet / key).write_bytes(subset(source, pools[f"{CLEAR.name}/Cabinet/general.txt"]))
        require(cabinet / key, json.loads((CLEAR / "manifest.json").read_bytes())["files"][key])
        (cabinet / "manifest.json").write_bytes((CLEAR / "manifest.json").read_bytes())
        (cabinet / "gate.py").write_bytes((ROOT / "cabinet_clearance.py").read_bytes())
        box = stage / BOX.name
        index = box / "Box/train_feasibility_v2.json"
        index.write_bytes(subset(source, pools["Box/general.txt"]))
        require(index, json.loads((BOX / "manifest.json").read_bytes())["files"]["Box/train_feasibility_v2.json"])
        for name in ("manifest.json", "gate.py"):
            (box / name).write_bytes((BOX / name).read_bytes())
        (base / "README.md").write_bytes((BASE / "legacy-readme.txt").read_bytes())
        for src in (BASE, CAB, SIDE):
            (stage / src.name).mkdir(exist_ok=True)
            for path in (src / "manifest.json", src / ("rules.py" if src == BASE else "gate.py")):
                (stage / src.name / path.name).write_bytes(path.read_bytes())
        checks = dict(manifest["files"], **{"manifest.json": digest(BASE / "manifest.json")})
        for name, expected in checks.items():
            require(base / name, expected)
        (base / "SHA256SUMS").write_text("".join(f"{checks[n]}  {n}\n" for n in sorted(checks)))
        (stage / "task-objects.tsv").write_bytes(table)
        if (dest / "task-objects.tsv").exists():
            require(dest / "task-objects.tsv", digest(stage / "task-objects.tsv"))
        for folder in (BASE.name, CAB.name, BOX.name, SIDE.name, CLEAR.name):
            target = dest / folder
            if target.exists():
                for item in (stage / folder).rglob("*"):
                    if item.is_file():
                        require(dest / item.relative_to(stage), digest(item))
        for folder in (BASE.name, CAB.name, BOX.name, SIDE.name, CLEAR.name):
            if not (dest / folder).exists():
                (stage / folder).rename(dest / folder)
        if not (dest / "task-objects.tsv").exists():
            (stage / "task-objects.tsv").rename(dest / "task-objects.tsv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned xhand_v1 train_feasibility_v2.json")
    parser.add_argument("--outputs", type=Path, help="Reconstruct missing version directories or verify existing ones")
    args = parser.parse_args()
    source, pools, table = read_catalog(args.source)
    if args.outputs:
        build(source, args.outputs, pools, table)
    print(json.dumps({name: len(ids) for name, ids in pools.items()}, sort_keys=True))


if __name__ == "__main__":
    main()

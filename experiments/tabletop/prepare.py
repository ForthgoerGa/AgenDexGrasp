"""Prepare standalone, train-only cross-hand fixtures for AgenDexGrasp."""

import argparse
import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from dg_assets import probe_robot_embodiment_urdf
from dg_contracts import BoundaryViolationError
from catalog import SPLIT_SPEC, training, validate_manifest
from environment import MIRRORS
from tabletop_spec import SAMPLES


def checked(path: Path) -> Path:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise BoundaryViolationError(f"symlink in asset path: {part}")
    return path


def asset_files(root: Path):
    for path in sorted(checked(root).rglob("*")):
        if checked(path).is_file():
            yield path


def digest(path: Path) -> str:
    return hashlib.sha256(checked(path).read_bytes()).hexdigest()


def copy_meshes(model: ET.Element, source: Path, dest: Path, prefix: str = "") -> None:
    for mesh in model.findall(".//mesh"):
        filename = Path(mesh.attrib["filename"])
        if any(p.is_absolute() or ".." in p.parts for p in (filename, Path(prefix))):
            raise ValueError(filename)
        original = checked(source / filename)
        target = checked(dest / prefix / filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or digest(original) != digest(target):
            shutil.copyfile(original, target)
        mesh.set("filename", str(Path(prefix) / filename))


def prepare_left(robots: Path) -> None:
    for hand, mirror in MIRRORS.items():
        derived = mirror(checked(robots / f"xarm7_{hand}_right.urdf").read_bytes())
        path = checked(robots / f"xarm7_{hand}_left.urdf")
        if path.exists():
            if path.read_bytes() != derived:
                raise ValueError(f"{path.name} already exists with another model")
        else:
            path.write_bytes(derived)


def prepare(reference: Path, standard: Path) -> None:
    robots = checked(Path(os.environ["AG_ROBOTS_ROOT"]).absolute())
    checked(reference)
    checked(standard)
    train = checked(Path(os.environ["AG_XHAND_V1_ROOT"]) / "train.txt")
    expected = json.loads(checked(SPLIT_SPEC).read_text())["expected_counts"]["train_instances"]
    training()
    train_sha256 = digest(train)
    ids = train.read_text().splitlines()
    allowed = set(ids)
    if train_sha256 != digest(reference / "split/train.txt") or len(ids) != expected or len(allowed) != expected:
        raise BoundaryViolationError("Training split mismatch")
    data = {"train_sha256": train_sha256, "standard_sha256": digest(standard), "objects": {}}
    checks = {
        h: json.loads(checked(reference / "review" / h / "checks.json").read_text())["objects"]
        for h in ("xhand", "shadow")
    }
    samples = checked(robots.parent / "samples")
    manifest_path = checked(robots.parent / "manifest.json")
    copies = []
    for key in SAMPLES["T1"]:
        src = checked(reference / "samples" / key)
        item = json.loads(checked(src / "info.json").read_text())
        if item["split"] != "train" or item["asset_id"] not in allowed:
            raise BoundaryViolationError(f"Non-training sample: {key}")
        records = {}
        for h, rec in checks.items():
            if rec[key]["info"] != item or rec[key]["asset"] != item["asset_id"]:
                raise ValueError(f"Review mismatch: {h}/{key}")
            records[h] = rec[key]["final_pose_wxyz"]
        data["objects"][key] = {"info": item, "settled": records}
        for file in asset_files(src):
            if file.parent == src:
                copies.append((file, checked(samples / key / file.name)))
    validate_manifest(data)
    robots.mkdir(parents=True, exist_ok=True)
    source = reference / "robot"
    shadow = checked(source / "xarm7_shadow_right.urdf")
    copy_meshes(ET.parse(shadow).getroot(), source, robots)
    shutil.copyfile(shadow, checked(robots / shadow.name))
    arm = ET.parse(checked(source / "xarm7_xhand2camFE_right.urdf")).getroot()
    arm.set("name", "xarm7_xhand_right")
    for el in list(arm):
        if el.get("name", "").startswith("right_hand_"):
            arm.remove(el)
    copy_meshes(arm, source, robots)
    mount = arm.find("joint[@name='xhand_mount_joint']")
    mount.find("child").set("link", "right_hand_link")
    hand = ET.parse(standard).getroot()
    if (
        hand.get("name") != "xhand_right"
        or hand.find("link[@name='right_hand_link']") is None
    ):
        raise ValueError("Expected the standard XHand right palm")
    copy_meshes(hand, standard.parent, robots, "standard")
    arm.extend(hand)
    ET.indent(arm)
    xhand = checked(robots / "xarm7_xhand_right.urdf")
    ET.ElementTree(arm).write(xhand, encoding="utf-8", xml_declaration=True)
    if any(
        v in xhand.read_text().lower()
        for v in ("2eyes", "camfe", "right_hand_palm_link", "xhandpro")
    ):
        raise ValueError("Unexpected hand variant")
    for path, dof in [(xhand, 12), (robots / shadow.name, 22)]:
        desc = probe_robot_embodiment_urdf(path, allowed_root=robots)
        if len(desc["hand_joint_names"]) != dof or len(desc["arm_joint_names"]) != 7:
            raise ValueError(f"Unexpected joint counts: {path.name}")
        print(path.name, desc["sha256"], desc["joint_names"])
    prepare_left(robots)
    for file, target in copies:
        checked(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checked(file), target)
        if digest(file) != digest(target):
            raise ValueError(f"Sample copy mismatch: {file.name}")
    data["sha256"] = {
        str(p.relative_to(robots.parent)): digest(p)
        for path in (robots, samples)
        for p in asset_files(path)
        if p != robots / "xarm7_shadow_left.urdf"
    }
    checked(manifest_path).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("--left-only", action="store_true")
    parser.add_argument("xhand", type=Path, nargs="?")
    args = parser.parse_args()
    if args.left_only:
        from scene import manifest
        root = checked(Path(os.environ["AG_ROBOTS_ROOT"]).absolute())
        cache = json.loads(checked(root.parent / "manifest.json").read_text())
        for rel in cache["sha256"]:
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise BoundaryViolationError("invalid manifest path")
            checked(root.parent / rel)
        manifest(root.parent)
        prepare_left(root)
    elif args.reference and args.xhand:
        prepare(args.reference, args.xhand)
    else:
        parser.error("provide reference and xhand or --left-only")

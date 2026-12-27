"""Stage selected assemblies for a new arm in an isolated, unpublished catalog."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

from assembly import _component, compose
from dg_assets import probe_robot_embodiment_urdf
from dg_contracts import BoundaryViolationError
from embodiments import ARMS, CONNECTORS, HANDS, ArmSpec


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(root: Path, rel: str, hashes: dict[str, str] | None) -> bytes:
    file = root / rel
    if (not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or
            not file.is_file() or file.resolve() != file):
        raise ValueError(f"expected a local component file {rel!r}")
    data = file.read_bytes()
    if hashes is not None and hashes.get(rel) != _digest(data):
        raise ValueError(f"component digest mismatch {rel!r}")
    return data


def _copy_model(root: Path, target: Path, src: str, dst: str,
                hashes: dict[str, str] | None, *, candidate: bool = False) -> None:
    data = _read(root, src, hashes)
    xml = ET.fromstring(data)
    if xml.tag != "robot":
        raise ValueError("expected an expanded URDF")
    for node in xml.iter("mesh"):
        rel = node.attrib["filename"]
        mesh = _read(root, rel, hashes)
        out = Path("candidate_meshes") / rel if candidate else Path(rel)
        if out.parts[0] in {"manifest.json", dst} or len(out.parts) < 2 or not out.suffix:
            raise ValueError("expected a nested mesh")
        dest = target / out
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != mesh:
                raise ValueError("conflicting component mesh")
        else:
            dest.write_bytes(mesh)
        node.set("filename", out.as_posix())
    if candidate:
        data = ET.tostring(xml, encoding="utf-8", xml_declaration=True)
    (target / dst).write_bytes(data)


def _arm(profile: dict) -> ArmSpec:
    arm = ArmSpec(**profile)
    if (not re.fullmatch("[a-z][a-z0-9]*(?:_[a-z0-9]+)*", arm.arm_id)
            or arm.arm_id in ARMS or arm.arm_id in HANDS):
        raise ValueError("expected a new canonical arm ID")
    if type(arm.dof) is not int or not 1 <= arm.dof <= 7:
        raise ValueError("the current arm joint classifier supports up to seven axes")
    if not isinstance(arm.flange_link, str) or not arm.flange_link:
        raise ValueError("missing flange link")
    for row, n in ((arm.home_rad, arm.dof), (arm.dual_home_rad if arm.dual_home_rad is not None
                                           else arm.home_rad, arm.dof),
                   (arm.flange_align_xyz_m, 3), (arm.flange_align_rpy_rad, 3),
                   ((arm.base_z_m, arm.dual_half_spacing_m, arm.dual_yaw_deg), 3)):
        if len(row) != n or not all(type(x) in (float, int) and math.isfinite(x) for x in row):
            raise ValueError("invalid arm dimensions or joint configuration")
    return arm


def _check_arm(model: ET.Element, arm: ArmSpec, flange: str) -> None:
    links = [node.attrib["name"] for node in model.findall("link")]
    if len(links) != len(set(links)) or flange not in links:
        raise ValueError("unknown flange or repeated link")
    parents = {}
    active = []
    for joint in model.findall("joint"):
        child, parent = (joint.find(tag).attrib["link"] for tag in ("child", "parent"))
        if child in parents or child not in links or parent not in links:
            raise ValueError("invalid arm tree")
        parents[child] = parent
        if joint.get("type") == "fixed":
            continue
        if joint.get("type") != "revolute" or joint.find("mimic") is not None:
            raise ValueError("normalize active joints to independent bounded revolute axes")
        lim = joint.find("limit")
        if lim is None:
            raise ValueError("missing joint limits")
        lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError("invalid arm joint interval")
        active.append((child, lo, hi))
    if len(active) != arm.dof or len(set(links) - parents.keys()) != 1:
        raise ValueError("unexpected arm axes or roots")
    for link in links:
        path = set()
        while link in parents:
            if link in path:
                raise ValueError("arm cycle")
            path.add(link)
            link = parents[link]
    chain = []
    link = flange
    while link in parents:
        chain.append(link)
        link = parents[link]
    expected = [child for child, _, _ in active]
    if expected != [x for x in reversed(chain) if x in expected]:
        raise ValueError("arm joint order must follow the base-to-flange chain")
    for home in (arm.home_rad, arm.dual_home_rad or arm.home_rad):
        if any(not lo <= q <= hi for q, (_, lo, hi) in zip(home, active, strict=True)):
            raise ValueError("home outside arm limits")


def _native_left(data: bytes, root: Path, filename: str, flange: str) -> bytes:
    model = ET.fromstring(data)
    component = _component(root, filename, "left_arm_", arm=True)
    for node in list(model):
        if node.get("name", "").startswith("left_arm_"):
            model.remove(node)
    joint = model.find("joint[@name='left_align']/parent")
    if joint is None:
        raise ValueError("missing flange alignment")
    joint.set("link", "left_arm_" + flange)
    model[:0] = list(component)
    return ET.tostring(model, encoding="utf-8", xml_declaration=True)


def stage_candidate(baseline: Path, source: Path, profile: dict, pairs: list[tuple[str, str]],
                    output: Path) -> dict:
    """Emit a private partial build. No caller can promote an assembly from this result."""
    spec = dict(profile)
    left_flange = spec.pop("native_left_flange_link", None)
    arm = _arm(spec)
    if left_flange is not None and (not isinstance(left_flange, str) or not left_flange):
        raise ValueError("missing native left flange")
    baseline, source = baseline.resolve(strict=True), source.resolve(strict=True)
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("select unique connector and hand pairs")
    if output.exists() or output.is_symlink() or any(
            output.resolve().is_relative_to(path) for path in (baseline, source)):
        raise ValueError("expected a fresh output outside input roots")
    original = _read(baseline, "manifest.json", None)
    hashes = json.loads(original)["sha256"]
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "candidate"
        root.mkdir(mode=0o700)
        _copy_model(source, root, arm.urdf_relpath, arm.urdf_relpath, None, candidate=True)
        _check_arm(ET.parse(root / arm.urdf_relpath).getroot(), arm, arm.flange_link)
        left_path = f"arm_{arm.arm_id}_left.urdf"
        if left_flange:
            _copy_model(source, root, left_path, left_path, None, candidate=True)
            _check_arm(ET.parse(root / left_path).getroot(), arm, left_flange)
        elif (source / left_path).exists():
            raise ValueError("specify native_left_flange_link when the vendor supplies a left arm")
        outcomes = []
        for mount_name, hand_name in pairs:
            item = dict(connector=mount_name, hand=hand_name, status="blocked")
            try:
                mount, hand = CONNECTORS[mount_name], HANDS[hand_name]
                inputs = [mount.urdf_relpath, hand.urdf_relpath]
                if hand.native_left:
                    inputs.append(f"hand_{hand_name}_left.urdf")
                for src in filter(None, inputs):
                    _copy_model(baseline, root, src, src, hashes)
                key = f"{arm.arm_id}__{mount_name}__{hand_name}"
                verified = {}
                with tempfile.TemporaryDirectory(dir=root) as folder:
                    for side in ("right", "left"):
                        data = compose(root, arm, mount, hand, side)
                        if side == "left" and left_flange:
                            data = _native_left(data, root, left_path, left_flange)
                        path = Path(folder) / f"{key}_{side}.urdf"
                        path.write_bytes(data)
                        result = probe_robot_embodiment_urdf(path, allowed_root=root)
                        if (len(result["arm_joint_names"]), len(result["hand_joint_names"])) != (arm.dof, hand.dof):
                            raise ValueError("assembly axis count mismatch")
                        verified[path.name] = _digest(data)
                    for name in verified:
                        (Path(folder) / name).rename(root / name)
                item.update(status="assembled", key=key, urdfs=verified)
            except (ValueError, KeyError, OSError, ET.ParseError, BoundaryViolationError) as exc:
                item["reason"] = str(exc)
            outcomes.append(item)
        if _read(baseline, "manifest.json", None) != original:
            raise ValueError("baseline changed during staging")
        files = {p.relative_to(root).as_posix(): _digest(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
        report = dict(schema=1, scope="candidate_only", profile=profile,
                      baseline_manifest_sha256=_digest(original), outcomes=outcomes, sha256=files)
        (root / "candidate.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        root.rename(output)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("CONNECTOR", "HAND"))
    args = parser.parse_args()
    report = stage_candidate(Path(os.environ["AG_ROBOTS_ROOT"]), args.profile.parent,
                             json.loads(args.profile.read_bytes()), [tuple(p) for p in args.pair], args.output)
    print(json.dumps(report["outcomes"]))
    return 0 if all(r["status"] == "assembled" for r in report["outcomes"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

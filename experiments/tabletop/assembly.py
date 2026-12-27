"""Build standalone URDFs in a trusted robot directory."""

import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from embodiments import ZERO, ArmSpec, ConnectorSpec, HandSpec, Vector, canonical_id, components


def _text(values) -> str:
    return " ".join(map(str, values))


def _reflect(model: ET.Element) -> None:
    def reflect(node: ET.Element, key: str, axial: bool = False) -> None:
        x, y, z = map(float, node.attrib[key].split())
        node.set(key, _text((-x, y, -z) if axial else (x, -y, z)))

    for origin in model.iter("origin"):
        if "xyz" in origin.attrib:
            reflect(origin, "xyz")
        if "rpy" in origin.attrib:
            reflect(origin, "rpy", True)
        origin.attrib.pop("quat_xyzw", None)
    for mesh in model.iter("mesh"):
        mesh.attrib.setdefault("scale", "1 1 1")
        reflect(mesh, "scale")
    for inertia in model.iter("inertia"):
        for key in ("ixy", "iyz"):
            if key in inertia.attrib:
                inertia.set(key, str(-float(inertia.attrib[key])))
    for joint in model.findall("joint"):
        if joint.get("type") != "fixed":
            axis = joint.find("axis")
            if axis is None:
                axis = ET.SubElement(joint, "axis")
            axis.attrib.setdefault("xyz", "1 0 0")
            reflect(axis, "xyz", joint.get("type") != "prismatic")


def _namespace(model: ET.Element, prefix: str, arm: bool = False) -> None:
    names = {}
    index = 0
    for joint in model.findall("joint"):
        name = joint.attrib["name"]
        if name in names:
            raise ValueError("duplicate joint name")
        if arm and joint.get("type") != "fixed":
            index += 1
            names[name] = f"{prefix}joint{index}"
        else:
            names[name] = prefix + name
        joint.set("name", names[name])
    for link in model.findall("link"):
        link.set("name", prefix + link.attrib["name"])
    for ref in model.findall("joint/parent") + model.findall("joint/child"):
        ref.set("link", prefix + ref.attrib["link"])
    for mimic in model.findall("joint/mimic"):
        mimic.set("joint", names[mimic.attrib["joint"]])


def _fixed(model: ET.Element, name: str, parent: str, child: str, xyz: Vector, rpy: Vector) -> None:
    joint = ET.SubElement(model, "joint", name=name, type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz=_text(xyz), rpy=_text(rpy))


def _component(root: Path, filename: str, prefix: str, *, arm: bool = False) -> ET.Element:
    path = root / filename
    if path.parent != root or path.is_symlink():
        raise ValueError("expected a standalone component in the robot directory")
    model = ET.parse(path).getroot()
    _namespace(model, prefix, arm)
    return model


def compose(root: Path, arm: ArmSpec, mount: ConnectorSpec, hand: HandSpec, side: str) -> bytes:
    if side not in ("right", "left") or (side == "left" and not hand.mirror_support):
        raise ValueError("unsupported assembly side")
    key = f"{arm.arm_id}__{mount.connector_id}__{hand.hand_id}_{side}"
    model = ET.Element("robot", name=key)
    prefix = side + "_arm_"
    model.extend(_component(root, arm.urdf_relpath, prefix, arm=True))
    flange = side + "_canonical_flange"
    wrist = side + "_canonical_wrist"
    adapter_link = ET.SubElement(model, "link", name=flange)
    ET.SubElement(model, "link", name=wrist)
    _fixed(model, side + "_align", prefix + arm.flange_link, flange,
           arm.flange_align_xyz_m, arm.flange_align_rpy_rad)
    if mount.urdf_relpath:
        adapter = _component(root, mount.urdf_relpath, side + "_mount_")
        links = adapter.findall("link")
        if len(links) != 1 or adapter.findall("joint"):
            raise ValueError("a rigid connector must contain one link")
        model.extend(adapter)
        socket = links[0].attrib["name"]
        _fixed(model, side + "_flange", flange, socket, mount.flange_xyz_m, mount.flange_rpy_rad)
    if mount.spacer_m:
        for kind in ("visual", "collision"):
            sections = [((0., 0., mount.spacer_m / 2), ZERO, mount.spacer_m)]
            if mount.connector_id == "bent_45deg":
                sections.append(((.01767767, 0., .07767767), mount.origin_rpy_rad, .05))
            for xyz, rpy, length_m in sections:
                shape = ET.SubElement(adapter_link, kind)
                ET.SubElement(shape, "origin", xyz=_text(xyz), rpy=_text(rpy))
                ET.SubElement(ET.SubElement(shape, "geometry"), "box", size=_text((.04, .04, length_m)))
    _fixed(model, side + "_connector", flange, wrist, mount.origin_xyz_m, mount.origin_rpy_rad)
    prefix = side + "_hand_"
    _fixed(model, side + "_wrist", wrist, prefix + hand.mount_link,
           hand.wrist_mount_xyz_m, hand.wrist_mount_rpy_rad)
    if side == "left" and hand.native_left:
        _reflect(model)
        model.extend(_component(root, f"hand_{hand.hand_id}_left.urdf", prefix))
    else:
        model.extend(_component(root, hand.urdf_relpath, prefix))
        if side == "left":
            _reflect(model)
    ET.indent(model)
    return ET.tostring(model, encoding="utf-8", xml_declaration=True)


def align_native_leap(model: ET.Element) -> None:
    joint = model.find("joint[@name='joint_eef']")
    if joint is None:
        raise ValueError("missing native LEAP joint_eef")
    origin = joint.find("origin")
    if (origin is None or joint.find("parent[@link='link7']") is None
            or joint.find("child[@link='palm_lower']") is None):
        raise ValueError("unexpected native LEAP mount")
    origin.set("xyz", ".0576 -.03324 .09628")
    link = ET.SubElement(model, "link", name="native_spacer")
    for kind in ("visual", "collision"):
        shape = ET.SubElement(link, kind)
        ET.SubElement(shape, "origin", xyz="0 0 .0375")
        ET.SubElement(ET.SubElement(shape, "geometry"), "box", size=".04 .04 .075")
    _fixed(model, "spacer", "link7", "native_spacer", ZERO, ZERO)


def mirror_preassembled(data: bytes) -> bytes:
    model = ET.fromstring(data)
    _namespace(model, "left_")
    _reflect(model)
    model.set("name", model.attrib["name"].removesuffix("_right") + "_left")
    return ET.tostring(model, encoding="utf-8", xml_declaration=True)


def verify_staged(root: Path, path: Path, model: ET.Element) -> None:
    manifest = root / "manifest.json"
    if not manifest.exists():
        return
    expected = json.loads(manifest.read_text())["sha256"]
    files = {path.name, *(node.attrib["filename"] for node in model.iter("mesh"))}
    for rel in files:
        target = root / rel
        if (rel not in expected or not target.resolve().is_relative_to(root.resolve())
                or hashlib.sha256(target.read_bytes()).hexdigest() != expected[rel]):
            raise ValueError(f"staged asset changed: {rel}")


def assembled_path(root: Path, value: str, side: str) -> Path:
    key = canonical_id(value)
    arm, mount, hand = components(key)
    if side not in ("right", "left"):
        raise ValueError("invalid side")
    path = root / f"{key}_{side}.urdf"
    if path.is_symlink() or root.is_symlink():
        raise ValueError("expected a local assembly")
    if not path.exists():
        data = compose(root, arm, mount, hand, side)
        with tempfile.NamedTemporaryFile(dir=root) as staged:
            staged.write(data)
            staged.flush()
            try:
                os.link(staged.name, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise ValueError("conflicting assembly") from None
    return path

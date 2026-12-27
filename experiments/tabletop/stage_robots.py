"""Extract portable components from operator-supplied robot source trees."""

import argparse
import json
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from math import pi
from pathlib import Path

from assembly import _fixed, align_native_leap, assembled_path, mirror_preassembled
from dg_assets import probe_robot_embodiment_urdf
from embodiments import ARMS, HANDS, PREASSEMBLED, matrix
from prepare import copy_meshes, digest, prepare_left

SHADOW = "robots/xarm7_shadow_right/xarm7_shadow_right.urdf"
XHAND = "robots/xhand_right/urdf/xhand_right.urdf"
FE = "robots/xarm7_xhand2camFE_right/xarm7_xhand2camFE_right.urdf"
PRO = "xarm7_quick_replace_xhandPRO/xarm7_quick_replace_xhandPRO.urdf"
L30 = "xarm7_quick_replace_linkerhand_l30"
SOURCES = {
    "arm_ur5e": ("R", "ur5e.urdf", "base_link", "tool0"),
    "arm_z1": ("U", "z1_description/xacro/z1.urdf", "link00", "link06"),
    "hand_unitree_dex3_1": ("U", "dexterous_hand_description/dex3_1/dex3_1_r.urdf", "right_hand_palm_link", None),
    "hand_allegro_v4": ("A", "right.urdf", "base_link", None),
    "hand_allegro_v4_left": ("A", "left.urdf", "base_link", None),
    "hand_sharpa_wave": ("S", "right_sharpa_wave.urdf", "right_hand_C_MC", None),
    "mount_sharpa": ("S", "right_sharpa_wave_with_wrist.urdf", "right_hand_wrist", "right_hand_wrist"),
    "hand_schunk_svh": ("H", "schunk_hand/schunk_svh_hand_right.urdf", "right_hand_base_link", None),
    "hand_inspire_rh56": ("M", "inspire_hand/RH56DFX-2LR/urdf/inspire_hand_right.urdf",
                          "right_hand_hand_base_link", None),
    "arm_xarm7": ("D", SHADOW, "link_base", "link7"),
    "arm_xarm6": ("D", "urdf/xarm6_xhand_right.urdf", "link_base", "link6"),
    "arm_panda": ("M", "panda/panda_v3.urdf", "panda_link0", "panda_link8"),
    "arm_kuka": ("B", "kuka_iiwa/model.urdf", "lbr_iiwa_link_0", "lbr_iiwa_link_7"),
    "arm_ur10e": ("C", "ur_description/ur10e.urdf", "base_link", "tool0"),
    "hand_xhand": ("D", XHAND, "right_hand_link", None),
    "hand_shadow": ("D", SHADOW, "palm", None),
    "hand_leap": ("D", "robots/xarm7_leap_right/xarm7_leap_right.urdf", "palm_lower", None),
    "hand_wuji": ("T", "wuji_hand/right_extended.urdf", "palm_link", None),
    "hand_ability": ("P", "ability_hand/ability_hand_right_extended.urdf", "base", None),
    "hand_xhand_pro": ("E", PRO, "xhand_right", None),
    "hand_linkerhand_l30": ("E", f"{L30}/{L30}.urdf", "lh_base_link", None),
    "mount_quick": ("E", PRO, "Xhand_____SLDASM", "Xhand_____SLDASM"),
    "mount_straight": ("E", f"{L30}/{L30}.urdf", "lh_connector", "lh_connector"),
    "mount_bent": ("E", f"{L30}_bent/{L30}_bent.urdf", "lh_connector", "lh_connector"),
}


def extract(source: Path, start: str, end: str | None, name: str) -> ET.Element:
    tree = ET.parse(source)
    links = {x.attrib["name"]: x for x in tree.findall("link")}
    joints = tree.findall("joint")
    parents = {j.find("child").attrib["link"]: j.find("parent").attrib["link"] for j in joints}
    selected = {start}
    if end is None:
        while True:
            more = {c for c, p in parents.items() if p in selected} - selected
            if not more:
                break
            selected.update(more)
    else:
        while end != start:
            if end in selected:
                raise ValueError("cyclic flange chain")
            selected.add(end)
            end = parents[end]
    result = ET.Element("robot", name=name)
    result.extend(links[k] for k in sorted(selected))
    result.extend(j for j in joints if j.find("child").get("link") in selected - {start})
    for node in result.iter():
        for attr in ("name", "link", "joint"):
            if attr in node.attrib:
                node.set(attr, node.attrib[attr].removeprefix("xhand_right_xhand_right_right_hand_"))
    return result


def normalize(model: ET.Element, name: str) -> None:
    if name == "arm_z1":
        for link in model.findall("link"):
            for shape in link.findall("collision"):
                link.remove(shape)
            geometry = ET.SubElement(ET.SubElement(link, "collision"), "geometry")
            filename = f"package://z1_description/meshes/collision/z1_Link{link.attrib['name'][-2:]}.STL"
            ET.SubElement(geometry, "mesh", filename=filename)
        ET.SubElement(model, "link", name="tool0")
        _fixed(model, "tool_frame", "link06", "tool0", (.051, 0., 0.), (0., pi / 2, 0.))
    elif name == "hand_unitree_dex3_1":
        ET.SubElement(model, "link", name="socket")
        _fixed(model, "palm_frame", "socket", "right_hand_palm_link", (0., 0., 0.), (0., -pi / 2, 0.))
    elif name == "hand_inspire_rh56":
        ET.SubElement(model, "link", name="socket")
        _fixed(model, "palm_frame", "socket", "right_hand_hand_base_link", (0., 0., .01804), (pi / 2, 0., 0.))
        followers = {j.get("name"): j.find("mimic") for j in model.findall("joint[mimic]")}
        for follower, child in followers.items():
            seen = {follower}
            while (parent := followers.get(child.get("joint"))) is not None:
                source = child.attrib["joint"]
                if source in seen:
                    raise ValueError(f"cyclic Inspire mimic chain at {source}")
                seen.add(source)
                gain = float(child.get("multiplier", "1"))
                offset = float(child.get("offset", "0")) + gain * float(parent.get("offset", "0"))
                child.set("offset", str(offset))
                child.set("multiplier", str(gain * float(parent.get("multiplier", "1"))))
                child.set("joint", parent.attrib["joint"])


PACKAGES = {
    "U": "z1_description", "A": "allegro_hand_v4_description", "R": "ur_description", "S": "right_sharpa_wave",
}


def legacy(root: Path, source: Path) -> None:
    shadow = source / SHADOW
    copy_meshes(ET.parse(shadow).getroot(), shadow.parent, root)
    shutil.copyfile(shadow, root / shadow.name)
    arm = ET.parse(source / FE).getroot()
    arm.set("name", "xarm7_xhand_right")
    for el in list(arm):
        if el.get("name", "").startswith("right_hand_"):
            arm.remove(el)
    copy_meshes(arm, (source / FE).parent, root)
    arm.find("joint[@name='xhand_mount_joint']/child").set("link", "right_hand_link")
    hand = ET.parse(source / XHAND).getroot()
    copy_meshes(hand, (source / XHAND).parent, root, "standard")
    arm.extend(hand)
    ET.indent(arm)
    ET.ElementTree(arm).write(root / "xarm7_xhand_right.urdf", encoding="utf-8", xml_declaration=True)
    prepare_left(root)


def stage(root: Path, sources: dict[str, Path]) -> None:
    legacy(root, sources["D"])
    inputs = {}
    for name, (key, rel, start, end) in SOURCES.items():
        source = sources[key] / rel
        inputs[name] = dict(source=key, urdf=rel, sha256=digest(source))
        model = extract(source, start, end, name)
        normalize(model, name)
        for mesh in model.iter("mesh"):
            filename = mesh.attrib["filename"]
            base = source.parent
            if filename.startswith("package://"):
                if key not in PACKAGES:
                    raise ValueError(f"missing package mapping for {key} ({name})")
                prefix = f"package://{PACKAGES[key]}/"
                if not filename.startswith(prefix):
                    raise ValueError(f"unexpected package for {name}")
                filename = filename.removeprefix(prefix)
                base = sources[key] / ("z1_description" if key == "U" else "")
            original = (base / filename).resolve(strict=True)
            if not original.is_relative_to(sources[key]):
                raise ValueError(f"mesh outside source tree for {name}")
            target = root / "components" / name / original.relative_to(sources[key])
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == "hand_inspire_rh56" and original.suffix == ".glb":
                import trimesh

                target = target.with_suffix(".stl")
                if not target.exists():
                    trimesh.load_scene(original).to_mesh().export(target)
            elif not target.exists():
                shutil.copyfile(original, target)
            mesh.set("filename", str(target.relative_to(root)))
        ET.indent(model)
        ET.ElementTree(model).write(root / f"{name}.urdf", encoding="utf-8", xml_declaration=True)
    assemblies = {}
    for key, family in PREASSEMBLED.items():
        source = sources["D"] / SOURCES[f"hand_{family}"][1]
        model = ET.parse(source).getroot()
        copy_meshes(model, source.parent, root, f"native_{family}")
        if family == "leap":
            align_native_leap(model)
        right = ET.tostring(model, encoding="utf-8", xml_declaration=True)
        for side, data in (("right", right), ("left", mirror_preassembled(right))):
            path = root / f"xarm7_{family}_{side}.urdf"
            path.write_bytes(data)
            assemblies[f"{key}_{side}"] = digest(path)
    for key in matrix():
        arm, _, hand = key.split("__")
        for side in ("right", "left"):
            path = assembled_path(root, key, side)
            desc = probe_robot_embodiment_urdf(path, allowed_root=root)
            if (len(desc["arm_joint_names"]), len(desc["hand_joint_names"])) != (ARMS[arm].dof, HANDS[hand].dof):
                raise ValueError(f"unexpected active joints for {key}")
            assemblies[path.stem] = desc["sha256"]
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    (root / "manifest.json").write_text(json.dumps(dict(inputs=inputs, assemblies=assemblies, sha256=files),
                                                    indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="JSON mapping inventory keys D,E,C,M,B,P,T,A,U,R,S,H to asset roots")
    args = parser.parse_args()
    paths = {k: Path(v).expanduser().resolve(strict=True) for k, v in json.loads(args.sources.read_text()).items()}
    target = Path(os.environ["AG_ROBOTS_ROOT"]).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        stage(Path(staging), paths)
        Path(staging).rename(target)


if __name__ == "__main__":
    main()

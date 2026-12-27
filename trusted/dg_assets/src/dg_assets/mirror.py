"""Derive the left assembly in the right assembly's joint coordinates."""

import math
import re
import xml.etree.ElementTree as ET

from dg_contracts import InvalidContractError

from .urdf_geometry import _vector


def _reflect(value: str, *, axial: bool = False) -> str:
    # INVARIANT: An axial vector transforms by det(M) M for the reflection M = diag(1, -1, 1).
    x, y, z = _vector(value)
    reflected = (-x, y, -z) if axial else (x, -y, z)
    return " ".join(str(float(v)) if v else "0" for v in reflected)


def _left_name(name: str, hand: str) -> str:
    if re.fullmatch(r"joint[1-7]", name):
        return f"left_{name}"
    if hand == "shadow":
        if name == "palm" or name.startswith(("ff", "mf", "rf", "lf", "th", "FF", "MF", "RF", "LF", "TH")):
            return f"left_{name}"
        return name
    return re.sub(r"(^|/)right_", r"\1left_", name)


def mirror_xhand_urdf(xml: bytes) -> bytes:
    """Reflect a verified right xArm7 XHand model across y=0 without resolving its mesh paths."""
    return _mirror(xml, "xhand", "right_hand_link")


def mirror_shadow_urdf(xml: bytes) -> bytes:
    """Reflect a right xArm7 ShadowHand across y=0 at identical joint coordinates."""
    return _mirror(xml, "shadow", "palm")


def _mirror(xml: bytes, hand: str, palm: str) -> bytes:
    try:
        model = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise InvalidContractError(f"invalid {hand} URDF XML") from exc
    links = {link.get("name") for link in model.findall("link")}
    if (
        model.tag != "robot"
        or model.get("name") != f"xarm7_{hand}_right"
        or not {"link_base", palm} <= links
    ):
        raise InvalidContractError(f"expected the standard xarm7_{hand}_right assembly")
    model.set("name", f"xarm7_{hand}_left")
    for node in model.iter():
        for attr in ("name", "link", "joint", "reference"):
            if hand == "shadow" and attr == "name" and node.tag not in ("link", "joint"):
                continue
            if attr in node.attrib:
                node.set(attr, _left_name(node.attrib[attr], hand))
        if node.tag == "origin":
            if "xyz" in node.attrib:
                node.set("xyz", _reflect(node.attrib["xyz"]))
            if "rpy" in node.attrib:
                node.set("rpy", _reflect(node.attrib["rpy"], axial=True))
        elif node.tag == "mesh":
            node.set("scale", _reflect(node.get("scale", "1 1 1")))
        elif node.tag == "inertia":
            for component in ("ixy", "iyz"):
                if component in node.attrib:
                    value = float(node.attrib[component])
                    if not math.isfinite(value):
                        raise InvalidContractError("nonfinite inertia component")
                    node.set(component, str(-value))

    for joint in model.findall("joint"):
        kind = joint.get("type")
        if kind == "fixed":
            continue
        if kind not in ("revolute", "continuous", "prismatic"):
            raise InvalidContractError(f"unsupported {hand} joint type {kind!r}")
        axis = joint.find("axis")
        if axis is None:
            axis = ET.SubElement(joint, "axis")
        axis.set("xyz", _reflect(axis.get("xyz", "1 0 0"), axial=kind != "prismatic"))
    return ET.tostring(model, encoding="utf-8", xml_declaration=True)

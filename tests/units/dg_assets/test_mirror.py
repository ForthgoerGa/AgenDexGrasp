import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from dg_assets import mirror_shadow_urdf, mirror_xhand_urdf
from dg_assets.urdf_geometry import _origin, _vector
from dg_contracts import InvalidContractError

_RIGHT = b"""
<robot name="xarm7_xhand_right">
  <link name="link_base"/>
  <link name="right_hand_link">
    <inertial>
      <origin xyz=".1 -.2 .3" rpy=".2 .4 -.1"/>
      <mass value="1.25"/>
      <inertia ixx="4" iyy="5" izz="6" ixy=".25" ixz="-.5" iyz="-.75"/>
    </inertial>
    <collision>
      <origin xyz=".05 -.02 .01" rpy=".3 -.1 .2"/>
      <geometry><mesh filename="../right_hand/palm.stl" scale=".1 .2 .3"/></geometry>
    </collision>
    <visual><geometry><mesh filename="../right_hand/palm.stl"/></geometry></visual>
  </link>
  <link name="right_finger"/>
  <link name="right_tip"/>
  <joint name="joint7" type="revolute">
    <parent link="link_base"/><child link="right_hand_link"/>
    <origin xyz=".1 -.4 .7" rpy="-.5 .3 .6"/><axis xyz=".36 .48 .8"/>
    <limit lower="-.4" upper="1.1" effort="3" velocity="1"/>
  </joint>
  <joint name="right_finger_joint" type="revolute">
    <parent link="right_hand_link"/><child link="right_finger"/>
    <mimic joint="joint7" multiplier=".4" offset=".2"/>
  </joint>
  <joint name="virtual_tip" type="fixed">
    <parent link="right_finger"/><child link="right_tip"/>
    <origin xyz="0 .1 0"/>
  </joint>
</robot>
"""


def _mesh_point(model: ET.Element, q_rad: float) -> np.ndarray:
    joint = model.find("joint")
    collision = model.find("link/collision")
    assert joint is not None and collision is not None
    axis = joint.find("axis")
    mesh = collision.find("geometry/mesh")
    assert axis is not None and mesh is not None
    x, y, z = _vector(axis.attrib["xyz"])
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    motion = np.eye(4)
    motion[:3, :3] += math.sin(q_rad) * cross + (1 - math.cos(q_rad)) * (cross @ cross)
    point = _vector(mesh.attrib["scale"]) * [0.3, -0.8, 1.1]
    return _origin(joint) @ motion @ _origin(collision) @ np.append(point, 1.0)


class MirrorXHandTests(unittest.TestCase):
    def test_mirrored_mesh_motion_at_identical_joint_coordinates(self) -> None:
        right = ET.fromstring(_RIGHT)
        left = ET.fromstring(mirror_xhand_urdf(_RIGHT))
        for q_rad in (-0.4, 0.0, 0.25, 1.1):
            expected = _mesh_point(right, q_rad) * [1, -1, 1, 1]
            np.testing.assert_allclose(_mesh_point(left, q_rad), expected, atol=1e-12)
        meshes = left.findall(".//mesh")
        self.assertEqual([m.get("filename") for m in meshes], ["../right_hand/palm.stl"] * 2)
        np.testing.assert_array_equal(_vector(meshes[1].attrib["scale"]), [1, -1, 1])

    def test_names_limits_mimic_and_inertia_follow_reflection(self) -> None:
        left = ET.fromstring(mirror_xhand_urdf(_RIGHT))
        self.assertEqual(left.get("name"), "xarm7_xhand_left")
        links = [link.get("name") for link in left.findall("link")]
        self.assertEqual(links, ["link_base", "left_hand_link", "left_finger", "left_tip"])
        self.assertEqual([p.get("link") for p in left.findall("joint/parent")], links[:-1])
        self.assertEqual([c.get("link") for c in left.findall("joint/child")], links[1:])
        arm, finger, tip = left.findall("joint")
        self.assertEqual(arm.get("name"), "left_joint7")
        self.assertEqual(arm.find("limit").attrib, ET.fromstring(_RIGHT).find("joint/limit").attrib)
        self.assertEqual(finger.get("name"), "left_finger_joint")
        self.assertEqual(finger.find("mimic").attrib, {"joint": "left_joint7", "multiplier": ".4", "offset": ".2"})
        np.testing.assert_array_equal(_vector(finger.find("axis").attrib["xyz"]), [-1, 0, 0])
        self.assertIsNone(tip.find("axis"))
        inertial = left.find("link/inertial")
        self.assertEqual(inertial.find("mass").get("value"), "1.25")
        np.testing.assert_allclose(_origin(inertial)[:3, 3], [0.1, 0.2, 0.3])
        inertia = inertial.find("inertia").attrib
        keys = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        self.assertEqual([float(inertia[key]) for key in keys], [4, 5, 6, -0.25, -0.5, 0.75])

    def test_wrong_family_or_unsupported_joint_is_rejected(self) -> None:
        for xml in (
            _RIGHT.replace(b"xarm7_xhand_right", b"xarm7_other_right"),
            _RIGHT.replace(b"right_hand_link", b"other_link"),
            mirror_xhand_urdf(_RIGHT),
            _RIGHT.replace(b"revolute", b"planar"),
        ):
            with self.assertRaises(InvalidContractError):
                mirror_xhand_urdf(xml)

    def test_substring_right_in_material_name_is_preserved(self) -> None:
        tagged = _RIGHT.replace(
            b"<visual><geometry>",
            b'<visual><material name="bright_gray"/><geometry>',
        )
        left = ET.fromstring(mirror_xhand_urdf(tagged))
        mat = left.find(".//material")
        self.assertIsNotNone(mat)
        self.assertEqual(mat.get("name"), "bright_gray")


_SHADOW = (
    _RIGHT.replace(b"xarm7_xhand_right", b"xarm7_shadow_right")
    .replace(b"right_hand_link", b"palm")
    .replace(b"right_finger_joint", b"FFJ4")
    .replace(b"right_finger", b"ffknuckle")
    .replace(b"right_tip", b"fftip")
    .replace(b"virtual_tip", b"FFtip")
)


class MirrorShadowTests(unittest.TestCase):
    def test_shadow_geometry_and_joint_references(self) -> None:
        right = ET.fromstring(_SHADOW)
        left = ET.fromstring(mirror_shadow_urdf(_SHADOW))
        self.assertEqual(left.get("name"), "xarm7_shadow_left")
        self.assertEqual([n.get("name") for n in left.findall("link")],
                         ["link_base", "left_palm", "left_ffknuckle", "left_fftip"])
        arm, finger, tip = left.findall("joint")
        self.assertEqual(arm.get("name"), "left_joint7")
        self.assertEqual(finger.get("name"), "left_FFJ4")
        self.assertEqual(finger.find("parent").get("link"), "left_palm")
        self.assertEqual(finger.find("mimic").get("joint"), "left_joint7")
        self.assertEqual(tip.find("child").get("link"), "left_fftip")
        self.assertIsNone(tip.find("axis"))
        for q_rad in (-.4, 0., 1.1):
            expected = _mesh_point(right, q_rad) * [1, -1, 1, 1]
            np.testing.assert_allclose(_mesh_point(left, q_rad), expected, atol=1e-12)
        inertia = left.find(".//inertia").attrib
        self.assertEqual([float(inertia[k]) for k in ("ixy", "iyz", "ixz")], [-.25, .75, -.5])

    def test_polar_and_axial_axes_and_mount_names(self) -> None:
        xml = _SHADOW.replace(b"</robot>", b"""
            <link name="link7"/><link name="shadow_mount"/>
            <joint name="shadow_mount_joint" type="fixed"/>
            <joint name="THJ5" type="continuous"><axis xyz=".36 .48 .8"/></joint>
            <joint name="LFJ1" type="prismatic"><axis xyz=".36 .48 .8"/></joint>
            <gazebo reference="palm"/>
        </robot>""")
        left = ET.fromstring(mirror_shadow_urdf(xml))
        self.assertIsNotNone(left.find("link[@name='link7']"))
        self.assertIsNotNone(left.find("link[@name='shadow_mount']"))
        self.assertIsNotNone(left.find("joint[@name='shadow_mount_joint']"))
        self.assertEqual(left.find("gazebo").get("reference"), "left_palm")
        for name, expected in (("left_THJ5", [-.36, .48, -.8]), ("left_LFJ1", [.36, -.48, .8])):
            axis = left.find(f"joint[@name='{name}']/axis")
            np.testing.assert_allclose(_vector(axis.get("xyz")), expected)

    def test_invalid_shadow_inputs_rejected(self) -> None:
        for xml in (_RIGHT, b"<robot", mirror_shadow_urdf(_SHADOW), _SHADOW.replace(b"palm", b"other"),
                    _SHADOW.replace(b"revolute", b"floating")):
            with self.assertRaises(InvalidContractError):
                mirror_shadow_urdf(xml)

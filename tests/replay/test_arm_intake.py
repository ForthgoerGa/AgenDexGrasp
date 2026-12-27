import hashlib
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "tabletop"))

from arm_intake import stage_candidate
from embodiments import matrix


def arm_model(side: str) -> str:
    return (f'<robot name="arm"><link name="base_{side}"/><link name="tip_{side}"/>'
            f'<joint name="act" type="revolute"><parent link="base_{side}"/><child link="tip_{side}"/>'
            '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="10" velocity="1"/></joint></robot>')


class CandidateArmTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.folder / "base"
        self.base.mkdir()
        self.src = self.folder / "incoming"
        self.src.mkdir()
        self.dest = self.folder / "out"
        self.profile = dict(arm_id="trial", dof=1, flange_link="tip_R", home_rad=[0.])
        (self.src / "arm_trial.urdf").write_text(arm_model("R"))
        hand = ET.Element("robot", name="hand")
        prev = "base"
        ET.SubElement(hand, "link", name=prev)
        for i in range(6):
            child = f"finger{i}"
            ET.SubElement(hand, "link", name=child)
            joint = ET.SubElement(hand, "joint", name=f"flex{i}", type="revolute")
            ET.SubElement(joint, "parent", link=prev)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "limit", lower="0", upper="1", effort="1", velocity="1")
            prev = child
        data = ET.tostring(hand)
        (self.base / "hand_ability.urdf").write_bytes(data)
        self.manifest = json.dumps({"sha256": {"hand_ability.urdf": hashlib.sha256(data).hexdigest()}})
        (self.base / "manifest.json").write_text(self.manifest)
        self.pair = ("yaw_45deg", "ability")

    def stage(self, *pairs):
        return stage_candidate(self.base, self.src, self.profile, list(pairs or [self.pair]), self.dest)

    def test_incompatible_connector_does_not_block_a_verified_pair(self):
        original = matrix()
        report = self.stage(("straight_0deg", "ability"), self.pair)
        self.assertEqual([x["status"] for x in report["outcomes"]], ["blocked", "assembled"])
        self.assertEqual(len(report["outcomes"][1]["urdfs"]), 2)
        self.assertFalse((self.dest / "manifest.json").exists())
        self.assertEqual(matrix(), original)
        self.assertEqual((self.base / "manifest.json").read_text(), self.manifest)
        self.assertEqual(len(list(self.base.iterdir())), 2)

    def test_native_left_flange_and_links_survive_composition(self):
        (self.src / "arm_trial_left.urdf").write_text(arm_model("L"))
        with self.assertRaisesRegex(ValueError, "native_left_flange_link"):
            self.stage()
        self.profile["native_left_flange_link"] = "tip_L"
        row, = self.stage()["outcomes"]
        self.assertEqual(row["status"], "assembled")
        model = ET.parse(self.dest / f"{row['key']}_left.urdf")
        self.assertIsNotNone(model.find("link[@name='left_arm_base_L']"))
        self.assertIsNone(model.find("link[@name='left_arm_base_R']"))
        self.assertEqual(model.find("joint[@name='left_align']/parent").get("link"), "left_arm_tip_L")

    def test_unpinned_hand_cannot_enter_a_candidate(self):
        (self.base / "hand_ability.urdf").write_text("<robot/>")
        row, = self.stage()["outcomes"]
        self.assertEqual(row["status"], "blocked")
        self.assertIn("digest mismatch", row["reason"])
        self.assertFalse(any(self.dest.glob("*__*.urdf")))

    def test_rejects_escape_and_overwriting_the_active_catalog(self):
        with self.assertRaises(ValueError):
            stage_candidate(self.base, self.src, self.profile, [self.pair], self.base / "new")
        bad = arm_model("R").replace("</robot>", '<mesh filename="../base/hand_ability.urdf"/></robot>')
        (self.src / "arm_trial.urdf").write_text(bad)
        with self.assertRaisesRegex(ValueError, "local component"):
            self.stage()
        self.assertFalse(self.dest.exists())

    def test_out_of_range_home_and_wrong_flange_cannot_stage(self):
        for edit in ({"dual_home_rad": [2.]}, {"flange_link": "missing"}, {"dof": 8}, {"arm_id": "kuka"}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                stage_candidate(self.base, self.src, dict(self.profile, **edit), [self.pair], self.dest)
            self.assertFalse(self.dest.exists())

"""Check preflight behavior without an installed robot or simulator."""

from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "policies/functional_grasping/deploy"
sys.path.insert(0, str(ROOT))
import preview_page
from fg427.bridge import run
from fg427.configuration import site_digest
from fg427.gates import sha
from fg427.recording import verify_capture


class Deployment(TestCase):
    def test_incomplete_approval(self):
        io = SimpleNamespace(
            read=self.fail,
            permitted=self.fail,
            send=self.fail,
            hold=self.fail,
            stop=self.fail,
        )
        with (
            patch("fg427.bridge.Site"),
            self.assertRaisesRegex(ValueError, "incomplete driver"),
        ):
            run(io, {}, text="test", command={}, enable_output=True)

    def test_calibration_and_input(self):
        cfg = {"calibration_id": "A", "offset_rad": 0.0}
        self.assertEqual(
            site_digest(cfg), site_digest(dict(reversed(list(cfg.items()))))
        )
        site = SimpleNamespace(hand="Wuji", cfg=cfg, names=("q",))
        pc = np.ones((8192, 3), dtype=np.float32)
        q = np.zeros(1)
        record = dict(
            version=427,
            hand=site.hand,
            frame="camera",
            calibration_id="A",
            site_sha256=site_digest(cfg),
            xyz_sha256=sha(pc),
            q_sha256=sha(q),
            joint_order=["q"],
            raw_points=5120,
            output=False,
            verified_grasp=None,
        )

        def check():
            verify_capture(record, site, "camera", pc, q, 5120)

        check()
        cfg["offset_rad"] = 0.03
        with self.assertRaisesRegex(ValueError, "site_sha256"):
            check()
        cfg["offset_rad"] = 0.0
        record["frame"] = "world"
        with self.assertRaisesRegex(ValueError, "frame"):
            check()
        record["frame"] = "camera"
        q[0] += 0.05
        with self.assertRaisesRegex(ValueError, "q_sha256"):
            check()

    def test_local_page(self):
        values = dict(instruction="</script><em>sample</em>", active=False, selected=5)
        with (
            TemporaryDirectory() as d,
            patch.object(preview_page, "build_data", return_value=values),
        ):
            dest = Path(d) / "view.html"
            r = preview_page.make_page(None, None, dest)
            self.assertFalse(r["hardware_output"])
            self.assertFalse(r["qualified_preview"])
            self.assertIsNone(r["verified_grasp"])
            text = dest.read_text(encoding="utf-8")
            self.assertNotIn(values["instruction"], text)
            self.assertIn("default-src 'none'", text)
            self.assertNotIn("@@DATA@@", text)
            with self.assertRaises(FileExistsError):
                preview_page.make_page(None, None, dest)

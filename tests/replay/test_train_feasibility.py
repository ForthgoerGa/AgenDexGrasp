import hashlib
import json
import math
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dg_assets import AssetEntry, compute_cap_train_fold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from build_train_feasibility import build_train_feasibility


def link(name, size):
    return (f'<link name="{name}"><collision><geometry><box size="{size}"/>'
            '</geometry></collision></link>')


class FeasibilityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def asset(self, name, xml=None):
        filename = name + ".urdf"
        if xml is not None:
            (self.root / filename).write_text(f'<robot name="fixture">{xml}</robot>')
        return AssetEntry(name, split_name="train", group_id="group-" + name, metadata={"urdf_relpath": filename})

    def test_tier0_key_determinism_parallel_atomic_json_and_limits(self):
        dest = self.root / "index.json"
        params = dict(recipe_rev="r1", rig_digest="rig", sim_build="build",
                      physics_cfg={"gravity": 9.8, "dt_s": .01}, reset_rev="reset2")
        data = build_train_feasibility(tier0=True, workers=3, out_path=dest, **params)
        self.assertEqual(data["schema"], "train_feasibility_v2")
        self.assertEqual(data["split_name"], "train")
        self.assertEqual(data["summary"]["qualified"], data["summary"]["requested"])
        self.assertGreater(data["summary"]["qualified"], 0)
        self.assertEqual(sum(data["summary"]["fold_counts"].values()), data["summary"]["qualified"])
        self.assertEqual(data, json.loads(dest.read_text()))
        self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o600)
        cache = json.dumps(dict(params, split_digest=data["split_digest"]), sort_keys=True)
        self.assertEqual(data["index_key"], hashlib.sha256(cache.encode()).hexdigest()[:24])
        self.assertEqual(data, build_train_feasibility(tier0=True, **params))
        partial = build_train_feasibility(tier0=True, limit=2, **params)
        self.assertNotEqual(data["index_key"], partial["index_key"])
        self.assertEqual(partial["summary"]["requested"], 2)
        for row in data["entries"].values():
            self.assertEqual(row["stage2_status"], "unprobed")
            self.assertEqual(row["fold"], compute_cap_train_fold(row["group_id"]))
            self.assertTrue(row["fits_t5"] and row["fits_t6"])
        with patch("build_train_feasibility.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                build_train_feasibility(tier0=True, out_path=dest, limit=1)
        self.assertEqual(json.loads(dest.read_text()), data)
        self.assertEqual(list(self.root.iterdir()), [dest])

    def test_static_reasons_and_coplanar_positive_extents(self):
        (self.root / "flat.obj").write_text("v 0 0 0\nv 1 0 1\nv 0 1 1\nv 1 1 2\nf 1 2 3\nf 2 3 4\n")
        assets = [
            self.asset("broken", "<link>"),
            self.asset("missing"),
            self.asset("nonfinite", link("a", "nan .1 .1")),
            self.asset("thin", link("a", ".1 .1 .0001")),
            self.asset("plane", '<link name="a"><collision><geometry><mesh filename="flat.obj"/>'
                       '</geometry></collision></link>'),
        ]
        data = build_train_feasibility(assets, asset_root=self.root, workers=2)
        self.assertEqual(data["summary"]["qualified"], 0)
        self.assertEqual(data["summary"]["excluded_by_reason"],
                         dict(malformed_urdf=1, missing_urdf=1, non_finite_vertices=1, zero_extent=1,
                              degenerate_volume=1))

    def test_exact_fit_flags_use_root_frame_geometry_not_catalog_defaults(self):
        joint = ('<joint name="join" type="fixed"><origin xyz=".10 0 0"/>'
                 '<parent link="a"/><child link="b"/></joint>')
        assets = [
            self.asset("large", link("a", ".581 .2 .2")),
            self.asset("edge", link("a", ".58 .1 .1")),
            self.asset("small", link("a", ".06 .06 .06")),
            self.asset("tall", link("a", ".11 .09 .18")),
            self.asset("taller", link("a", ".10 .09 .191")),
            self.asset("joined", link("a", ".04 .04 .04") + link("b", ".04 .04 .04") + joint),
        ]
        data = build_train_feasibility(assets, asset_root=self.root)
        rows = data["entries"]
        self.assertEqual(data["summary"]["qualified"], 6)
        self.assertEqual(data["summary"]["fits_counts"]["fits_t3"], 5)
        self.assertFalse(rows["large"]["fits_t3"])
        self.assertTrue(rows["edge"]["fits_t3"])
        self.assertTrue(rows["tall"]["fits_t7_cabinet_standard"])
        self.assertFalse(rows["tall"]["fits_t7_cabinet_clutter"])
        self.assertFalse(rows["taller"]["fits_t7_cabinet_standard"])
        self.assertTrue(rows["small"]["fits_t7_cabinet_clutter"])
        self.assertFalse(rows["joined"]["fits_t7_cabinet_standard"])
        self.assertAlmostEqual(rows["joined"]["diagonal_m"], math.hypot(.14, .04, .04))
        for flag in ("fits_t7_box_standard", "fits_t7_box_deep"):
            self.assertTrue(rows["small"][flag])
            self.assertFalse(rows["joined"][flag])
        self.assertEqual(rows["joined"]["aspect_bucket"], "elongated")
        self.assertEqual(rows["joined"]["size_bucket"], ">100mm")

    def test_stage2_retries_only_static_survivors_and_preserves_failure_reason(self):
        calls = []

        def settle(asset_id, task, attempt):
            calls.append((asset_id, task, attempt))
            ok = asset_id == "settles" and attempt == 2
            return dict(ok=ok, max_shift_m=0. if ok else .1, reason="" if ok else "unstable")

        assets = [self.asset(name, link("a", ".08 .08 .08")) for name in ("settles", "moves")]
        data = build_train_feasibility(assets+[self.asset("missing")], asset_root=self.root,
                                       settle_probe_fn=settle, task="T6", workers=2)
        self.assertEqual(calls, [(name, "T6", i) for name in ("moves", "settles") for i in range(3)])
        self.assertEqual(data["summary"]["excluded_by_reason"], {"missing_urdf": 1, "unstable": 1})
        self.assertEqual(data["summary"]["qualified"], 1)
        self.assertEqual(data["entries"]["settles"]["valid_attempt_idx"], 2)
        self.assertIsNone(data["entries"]["moves"]["valid_attempt_idx"])
        self.assertEqual(data["entries"]["moves"]["settle_status"], "failed")

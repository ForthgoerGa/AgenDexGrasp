"""Exercise the geometry, search budget and deployment checks without Isaac Sim."""

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "policies/functional_grasping"
sys.path[:0] = [str(ROOT / "pure25"), str(ROOT / "deploy")]
from v427 import screened, Planner
from v427.pressure import stats
from v427.projection import hull, feasible
from v427.search import classify
from v427 import combine
from fg427.gates import validate_pair
from fg427.depth import masked_xyz

TASK = dict(region="handle", mode="wrap")


def pair():
    extra = dict(
        bench=0.0,
        bench4=0.0,
        impulse=0.0,
        desk=True,
        z=0.53,
        peak4=4.0,
        peak=12.0,
        later=[2, 3],
        fresh=[3],
        primary=1,
        geometry=4,
        onset={"2": 8, "3": 17},
    )
    test = dict(
        ok=True,
        wrap=dict(ok=True),
        load=dict(ok=True),
        left=8.0,
        right=9.0,
        free=11.0,
        turn_deg=2.0,
        drift_mm=1.0,
        onset=286,
        extra=extra,
    )
    return [test, deepcopy(test)]


def rank(records):
    with (
        patch("v427.search.pair_score", return_value=12.0),
        patch("v427.search.low_motion", return_value=True),
    ):
        return classify(records, TASK)


class Policy(TestCase):
    def test_screens(self):
        for lvl in range(6):
            for fresh in ([], [2]):
                for clear in (False, True):
                    r = dict(level=lvl, fresh=fresh, clear=clear)
                    self.assertTrue(screened(r, "compare"))
                    self.assertEqual(screened(r, "delayed"), lvl > 0)
                    self.assertEqual(screened(r, "under"), lvl == 5)
                    self.assertEqual(screened(r, "fresh"), lvl == 5 and bool(fresh))
                    self.assertEqual(
                        screened(r, "clear"), lvl == 5 and bool(fresh) and clear
                    )
        self.assertRaises(ValueError, screened, {"level": 0}, "uncertain")

    def test_rank_and_release(self):
        p = pair()
        result = rank(p)
        self.assertTrue(screened(result, "clear"))
        self.assertEqual(result["same"], [2, 3])
        self.assertEqual(result["fresh"], [3])
        for mode in ["under", "fresh", "clear"]:
            validate_pair(mode, result, p, region="handle")
        for mode in ["compare", "delayed"]:
            with self.assertRaises(ValueError):
                validate_pair(mode, result, p, region="handle")

    def test_must_agree(self):
        for side in range(2):
            for attr, value in [
                ("geometry", 3),
                ("desk", False),
                ("later", [4]),
                ("primary", 4),
                ("bench", 18.0001),
                ("bench4", 8.01),
                ("impulse", 1.91),
                ("peak", 90.1),
                ("peak4", 48.1),
            ]:
                p = pair()
                p[side]["extra"][attr] = value
                self.assertFalse(screened(rank(p), "under"))
                with self.assertRaises(ValueError):
                    validate_pair("under", rank(pair()), p, region="handle")
            for attr, value in [
                ("onset", None),
                ("ok", False),
                ("wrap", dict(ok=False)),
                ("load", dict(ok=False)),
                ("right", 7.99),
                ("free", 8.99),
                ("turn_deg", 8.0),
                ("drift_mm", 9.0),
            ]:
                p = pair()
                p[side][attr] = value
                self.assertFalse(screened(rank(p), "under"))
        self.assertEqual(rank(pair()[:1]), {"level": 0})

    def test_secondary_identity(self):
        p = pair()
        p[0]["extra"]["later"] = [2]
        p[0]["extra"]["fresh"] = [2]
        candidate = rank(p)
        self.assertEqual(candidate["same"], [2])
        self.assertFalse(screened(candidate, "fresh"))
        validate_pair("under", candidate, p, region="handle")
        with self.assertRaises(ValueError):
            validate_pair("fresh", candidate, p, region="handle")
        p[1]["extra"]["onset"]["2"] = 0
        with self.assertRaises(ValueError):
            validate_pair("under", candidate, p, region="handle")

    def test_preflight_budget(self):
        ctrl = object()
        parent = SimpleNamespace(
            choose=lambda *args, **kwargs: (None, dict(calls=108, selection={}))
        )
        planner = Planner.__new__(Planner)
        planner.screen = "under"
        planner.parent = parent
        planner.parent_budget = 108
        planner.budget = 148
        planner.additional = 40
        planner.policy = SimpleNamespace(task=lambda *a, **k: TASK)
        xyz = np.random.default_rng(81).normal(size=(8192, 3))
        with patch.object(
            combine,
            "search",
            return_value=(ctrl, dict(calls=40, name="test", rank=dict(level=4))),
        ):
            c, info = planner.choose(xyz, None, np.zeros(27))
            self.assertIsNone(c)
            self.assertEqual(info["calls"], 148)
            self.assertEqual(info["withheld"], "screen")
            with self.assertRaisesRegex(ValueError, "budget"):
                planner.choose(xyz, None, np.zeros(27), budget=147)
        with patch.object(combine, "search", return_value=(None, dict(calls=41))):
            with self.assertRaisesRegex(ValueError, "preview count"):
                planner.choose(xyz, None, np.zeros(27))

    def test_early_failures_count(self):
        runtime = SimpleNamespace(hand="Shadow")
        with (
            patch.object(combine, "Runtime", return_value=runtime),
            patch.object(combine, "tips", return_value={}),
            patch.object(
                combine,
                "models",
                return_value=nullcontext([("light", None), ("heavy", None)]),
            ),
            patch.object(combine, "refinements", return_value=iter(())),
            patch.object(
                combine,
                "candidates",
                side_effect=lambda *a, **k: iter(
                    ("proposal", object()) for _ in range(40)
                ),
            ),
            patch.object(combine, "probe", return_value=({"ok": False}, None)) as probe,
        ):
            result, record = combine.search(
                SimpleNamespace(spec={}), None, None, TASK, None, {"selection": {}}, 40
            )
        self.assertIsNone(result)
        self.assertEqual(record["calls"], probe.call_count)
        self.assertGreater(record["calls"], 0)
        self.assertLessEqual(record["calls"], 40)
        self.assertTrue(all(len(x["pair"]) <= 1 for x in record["checks"]))

    def test_overlap(self):
        faces = hull(
            np.array(
                [
                    [a, b, c]
                    for a in (-0.003, 0.003)
                    for b in (-0.003, 0.003)
                    for c in (-0.003, 0.003)
                ]
            )
        )
        p = np.array([0.0, 0.0, 0.02])
        test = lambda dx: feasible(
            faces, np.eye(3), p + [dx, 0, 0.003], p, 1.00001, 5.0
        )
        self.assertTrue(test(0.0).any())
        self.assertFalse(test(0.008).any())
        self.assertFalse((test(-0.003) & test(0.003)).any())

    def test_independent_substeps(self):
        forces = np.zeros(1920)
        forces[1001:1016] = 9.0
        self.assertEqual(stats(forces)["bench4"], 0.0)
        forces[1016] = 9.0
        self.assertEqual(stats(forces)["bench4"], 9.0)
        self.assertEqual(stats(forces)["impulse"], 0.3)
        forces[5] = 97.0
        self.assertEqual(stats(forces)["bench"], 97.0)
        self.assertEqual(stats(forces)["time"], 1)
        for bad in (forces[:-1], np.full(1920, np.nan)):
            with self.assertRaises(ValueError):
                stats(bad)

    def test_depth_units(self):
        d = np.full((20, 20), 750, dtype=np.uint16)
        mask = d > 0
        xyz = masked_xyz(d, mask, [100, 100, 8, 8], metres_per_unit=0.001)
        np.testing.assert_allclose(xyz[0], [-0.06, -0.06, 0.75])
        with self.assertRaises(ValueError):
            masked_xyz(d, mask.astype(int), [100, 100, 8, 8], metres_per_unit=0.001)

    def test_public_sources_match_distribution(self):
        spec = importlib.util.spec_from_file_location(
            "assemble", ROOT / "deploy/assemble.py"
        )
        assembly = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(assembly)
        data = json.loads((ROOT / "deploy/fg427/runtime.json").read_bytes())
        checked = 0
        for name, digest in data["files"].items():
            if name in assembly.EXTERNAL:
                continue
            path = assembly.source(name, None)
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), digest, name
            )
            checked += 1
        self.assertGreater(checked, 100)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "release"
            with self.assertRaises(FileNotFoundError):
                assembly.assemble(Path(tmp), target)
            self.assertFalse(target.exists())

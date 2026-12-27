import builtins
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from dg_assets import AssetEntry, compute_cap_train_fold
from dg_contracts import BoundaryViolationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.build_train_feasibility import build_train_feasibility
from experiments.cap_runtime.eval_funnel import build_manifest, is_full_train_allowed, sample_dev_cases
sys.path.pop(0)


def guarded(function):
    def check(path, *args, **kwargs):
        if not isinstance(path, int) and {"test.txt", "sealed-test"}.intersection(Path(path).parts):
            raise AssertionError("attempt to access a protected path")
        return function(path, *args, **kwargs)
    return check


class IsolationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        for owner, methods in ((builtins, ("open",)), (io, ("open",)), (os, ("stat", "lstat", "open")),
                               (Path, ("read_text", "read_bytes", "open", "stat", "iterdir"))):
            for name in methods:
                stack.enter_context(patch.object(owner, name, guarded(getattr(owner, name))))

    def test_every_builder_checks_entire_input_before_sampling_or_limiting(self):
        train = [AssetEntry(f"fixture-{i}", split_name="train") for i in range(500)]
        for split in ("sealed-test", "dev", "val", "tier0"):
            pool = train + [AssetEntry("synthetic-invalid", split_name=split)]
            for tier in ("T0", "T1", "T2", "T3"):
                with self.assertRaises(BoundaryViolationError):
                    build_manifest(pool, tier=tier, task="T5", hands=["left"])
            with self.assertRaises(BoundaryViolationError):
                sample_dev_cases(pool, task="T5", ledger=None)
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility(pool, asset_root=self.root, limit=1)

    def test_no_protected_paths_in_io_even_through_nested_mesh_references(self):
        for bad in ("test.txt", "sealed-test/fixture.urdf"):
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility(asset_root=self.root / bad)
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility(tier0=True, out_path=self.root / bad)
            asset = AssetEntry("fixture", split_name="train", metadata={"urdf_relpath": bad})
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility([asset], asset_root=self.root)
            path = self.root / "fixture.urdf"
            path.write_text(f'<robot><link name="a"><collision><geometry><mesh filename="{bad}"/>'
                            '</geometry></collision></link></robot>')
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility([AssetEntry("fixture", split_name="train")], asset_root=self.root,
                                        urdf_paths={"fixture": path})

    def test_train_loader_accepts_only_pinned_synthetic_training_files(self):
        files = {
            "manifest.json": json.dumps(dict(dataset="xhand_v1", train_count=1)),
            "train.txt": "fixture\n",
            "objects.csv": "asset_id,split,group_id,urdf_relpath\nfixture,train,group,fixture.urdf\n",
        }
        for name, data in files.items():
            (self.root / name).write_text(data)
        sums = "".join(f"{hashlib.sha256(data.encode()).hexdigest()}  {name}\n" for name, data in files.items())
        (self.root / "SHA256SUMS").write_text(sums)
        (self.root / "fixture.urdf").write_text('<robot><link name="a"><collision><geometry>'
                                                '<box size=".05 .06 .07"/></geometry></collision></link></robot>')
        spec = self.root / "spec.json"
        spec.write_text(json.dumps(dict(split_name="xhand_v1", env_var="AG_XHAND_V1_ROOT",
                                        sha256sums_digest=hashlib.sha256(sums.encode()).hexdigest(),
                                        expected_counts=dict(train_instances=1, train_groups=1, train_base_models=1))))
        with patch("experiments.build_train_feasibility.SPEC", spec), patch.dict(os.environ, {"AG_XHAND_V1_URDF_ROOT": ""}):
            result = build_train_feasibility(asset_root=self.root)
            self.assertEqual(result["summary"]["qualified"], 1)
            (self.root / "SHA256SUMS").write_text(sums + "\n")
            with self.assertRaises(BoundaryViolationError):
                build_train_feasibility(asset_root=self.root)

    def test_developer_full_train_guard_and_exhaustive_dev_sampling(self):
        for role in ("dev_agent", "unknown"):
            self.assertFalse(is_full_train_allowed(role, include_fold3=True))
        self.assertTrue(is_full_train_allowed("dev_agent", include_fold3=False))
        for role in ("operator", "audit"):
            self.assertTrue(is_full_train_allowed(role, include_fold3=True))
        pool = [AssetEntry(f"fixture-{i}", split_name="train") for i in range(500)]
        for tier in ("T1", "T2", "T3"):
            with self.assertRaises(BoundaryViolationError):
                build_manifest(pool, tier=tier, task="T5", hands=["left"], role="dev_agent")
        expected = {a.group_id for a in pool if compute_cap_train_fold(a.group_id) in (0, 1, 2)}
        for focus in ("balanced", "undersampled", "failures"):
            cases = sample_dev_cases(pool, ledger=None, task="T3", focus=focus, n=len(pool))
            self.assertEqual({c["group_id"] for c in cases}, expected)
            self.assertTrue(all(c["split_name"] == "train" and c["fold"] < 3 for c in cases))

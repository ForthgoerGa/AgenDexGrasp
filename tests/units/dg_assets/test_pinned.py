import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dg_assets import AssetRegistry, load_pinned_train_catalog
from dg_contracts import BoundaryViolationError, InvalidContractError


class PinnedTrainTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = directory / "catalog"
        self.root.mkdir()
        self.enterContext(patch.dict("os.environ", {"AG_XHAND_V1_ROOT": str(self.root)}))
        (self.root / "objects.csv").write_text(
            "asset_id,base_model_id,group_id,split\n"
            "a,base_1,shared,train\nb,base_1,shared,train\nc,base_2,shared,train\n"
        )
        (self.root / "train.txt").write_text("a\nb\nc\n")
        (self.root / "manifest.json").write_text('{"dataset":"xhand_v1","train_count":3}')
        self.sums = self.root / "SHA256SUMS"
        self.sums.write_text("".join(
            f"{hashlib.sha256((self.root / name).read_bytes()).hexdigest()}  {name}\n"
            for name in ("objects.csv", "train.txt", "manifest.json")
        ))
        self.spec_path = directory / "xhand_v1_spec.json"
        self.spec = {
            "split_name": "xhand_v1",
            "env_var": "AG_XHAND_V1_ROOT",
            "sha256sums_digest": hashlib.sha256(self.sums.read_bytes()).hexdigest(),
            "expected_counts": {"train_instances": 3, "train_groups": 1, "train_base_models": 2},
        }
        self.spec_path.write_text(json.dumps(self.spec))

    def test_train_only_counts_external_base_models_and_shared_groups(self):
        with patch.object(AssetRegistry, "load_xhand_v1_catalog", side_effect=AssertionError):
            registry = load_pinned_train_catalog(str(self.spec_path))
        self.assertEqual({a.asset_id for a in registry.list_assets("train")}, {"a", "b", "c"})
        self.assertEqual(registry.get_asset("b").metadata["source_base_model_id"], "base_1")

    def test_changed_checksum_list_rejected_before_catalog_read(self):
        self.sums.write_bytes(self.sums.read_bytes() + b"\n")
        with patch.object(AssetRegistry, "load_xhand_v1_train_catalog") as load:
            with self.assertRaisesRegex(BoundaryViolationError, "SHA256SUMS"):
                load_pinned_train_catalog(self.spec_path)
            load.assert_not_called()

    def test_catalog_contents_still_checked_against_pinned_list(self):
        (self.root / "train.txt").write_text("c\nb\na\n")
        with self.assertRaisesRegex(BoundaryViolationError, "SHA256 mismatch"):
            load_pinned_train_catalog(self.spec_path)

    def test_each_training_count_is_required_and_checked(self):
        for key in self.spec["expected_counts"]:
            with self.subTest(key=key):
                counts = dict(self.spec["expected_counts"])
                counts[key] += 1
                self.spec_path.write_text(json.dumps(dict(self.spec, expected_counts=counts)))
                with self.assertRaisesRegex(BoundaryViolationError, key):
                    load_pinned_train_catalog(self.spec_path)
                del counts[key]
                self.spec_path.write_text(json.dumps(dict(self.spec, expected_counts=counts)))
                with self.assertRaisesRegex(InvalidContractError, key):
                    load_pinned_train_catalog(self.spec_path)

    def test_rejects_redirected_spec_missing_root_and_symlinked_sums(self):
        with patch.dict("os.environ", {"AG_XHAND_V1_ROOT": ""}):
            with self.assertRaises(InvalidContractError):
                load_pinned_train_catalog(self.spec_path)
        for field in ("split_name", "env_var"):
            self.spec_path.write_text(json.dumps(dict(self.spec, **{field: "other"})))
            with self.assertRaises(InvalidContractError):
                load_pinned_train_catalog(self.spec_path)
        self.spec_path.write_text(json.dumps(self.spec))
        target = self.sums.rename(self.root / "copy")
        self.sums.symlink_to(target)
        with self.assertRaisesRegex(InvalidContractError, "symlink"):
            load_pinned_train_catalog(self.spec_path)

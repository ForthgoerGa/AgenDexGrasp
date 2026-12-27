import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from dg_assets import (
    AssetEntry,
    AssetRegistry,
    EmbodimentEntry,
    ExposureRecord,
    LicenseTier,
    PartitionView,
    ReadinessStage,
    build_xarm7_xhand_joint_layout,
    compute_cap_train_fold,
)
from dg_contracts import BoundaryViolationError, InvalidContractError, Pose7D


def _write_xhand_v1_dir(
    root: Path,
    rows: list[dict[str, str]],
    train_ids: list[str],
    test_ids: list[str],
    *,
    tamper_checksum: bool = False,
    dict_splits: bool = False,
    split_col: str = "split",
) -> None:
    headers = ["asset_id", "base_model_id", "parent_id", "group_id", split_col]
    lines = [",".join(headers)]
    for row in rows:
        lines.append(",".join(row.get(h, "") for h in headers))
    (root / "objects.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (root / "test.txt").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    train_sha = hashlib.sha256((root / "train.txt").read_bytes()).hexdigest()
    test_sha = hashlib.sha256((root / "test.txt").read_bytes()).hexdigest()
    splits_doc = (
        {
            "train": {"assets": len(train_ids), "sha256": train_sha},
            "test": {"assets": len(test_ids), "sha256": test_sha},
        }
        if dict_splits
        else {"train": train_ids, "test": test_ids}
    )
    manifest = {
        "dataset": "xhand_v1",
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "splits": splits_doc,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sum_lines = []
    for fname in ("objects.csv", "train.txt", "test.txt", "manifest.json"):
        digest = hashlib.sha256((root / fname).read_bytes()).hexdigest()
        if tamper_checksum and fname == "objects.csv":
            digest = "0" * 64
        sum_lines.append(f"{digest}  {fname}")
    (root / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")


class AssetsTest(unittest.TestCase):
    def test_tier0_catalog_and_json_loading(self):
        reg = AssetRegistry().load_tier0_catalog()
        for obj_id in ("cube", "cylinder", "tray", "mug", "blocker_plate", "tiny_nut", "box_large"):
            entry = reg.get_asset(obj_id)
            self.assertEqual(entry.split_name, "tier0")
            self.assertEqual(entry.license_tier, LicenseTier.TIER0_OPEN)
            self.assertEqual(entry.readiness, ReadinessStage.TASK_SIGNED)

        right = reg.get_embodiment("xarm7_xhand_2camfe_right")
        left = reg.get_embodiment("xarm7_xhand_2camfe_left")
        self.assertEqual(right.link_count, 26)
        self.assertEqual(left.link_count, 26)
        self.assertTrue(reg.is_embodiment_admitted("xarm7_xhand_2camfe_right"))
        self.assertTrue(reg.is_embodiment_admitted("xarm7_xhand_2camfe_left"))
        self.assertEqual(right.base_pose_world.xyz_m, (0.0, -0.58, 0.0))
        self.assertEqual(left.base_pose_world.xyz_m, (0.0, 0.58, 0.0))
        self.assertEqual(len(right.joint_names), 19)
        self.assertEqual(len(left.joint_names), 19)
        self.assertEqual(right.joint_names[:7], tuple(f"right_joint{i}" for i in range(1, 8)))
        self.assertEqual(left.joint_names[:7], tuple(f"left_joint{i}" for i in range(1, 8)))

        for staging_id in (
            "xarm7_xhand_3camfe_left",
            "xarm7_leap_right",
            "xarm7_wuji_left",
            "xarm7_shadow_right_40l",
            "xarm7_shadow_right_36l",
            "patro_xhand_095_right",
            "allegro_floating",
        ):
            self.assertFalse(reg.is_embodiment_admitted(staging_id))
            _ = reg.get_embodiment(staging_id)

        repo_catalog = Path(__file__).resolve().parents[3] / "assets/catalog_tier0.json"
        file_reg = AssetRegistry.load_tier0_catalog(repo_catalog)
        self.assertEqual(file_reg.get_embodiment("xarm7_shadow_right_40l").link_count, 40)
        self.assertEqual(file_reg.get_embodiment("xarm7_shadow_right_36l").link_count, 36)
        self.assertEqual(file_reg.get_asset("box_large").name, "box_large")
        self.assertTrue(file_reg.is_embodiment_admitted("xarm7_xhand_2camfe_right"))
        self.assertFalse(file_reg.is_embodiment_admitted("patro_xhand_095_right"))

        with tempfile.TemporaryDirectory() as tmp:
            cat_path = Path(tmp) / "extra.json"
            cat_path.write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "asset_id": "custom_peg",
                                "name": "peg",
                                "family_id": "primitive_cylinder",
                                "split_name": "tier0",
                                "license_tier": "tier0_open",
                                "readiness": "task_signed",
                                "bbox_extents_m": [0.03, 0.03, 0.08],
                                "mass_kg": 0.12,
                                "friction": 0.55,
                            }
                        ],
                        "exposures": [
                            {
                                "asset_id": "custom_peg",
                                "split_name": "tier0",
                                "campaign_id": "camp_t0",
                                "train_eligible": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            reg2 = AssetRegistry.load_tier0_catalog(cat_path)
            self.assertEqual(reg2.get_asset("custom_peg").name, "peg")
            self.assertEqual(len(reg2.list_exposures("custom_peg")), 1)

    def test_verify_xhand_v1_directory_and_leak_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "xhand_v1"
            root.mkdir()
            rows = [
                {"asset_id": "tr_1", "base_model_id": "bm_tr_1", "parent_id": "", "group_id": "g_tr_1", "split": "train"},
                {"asset_id": "tr_2", "base_model_id": "bm_tr_1", "parent_id": "tr_1", "group_id": "g_tr_1", "split": "train"},
                {"asset_id": "te_1", "base_model_id": "bm_te_1", "parent_id": "", "group_id": "g_te_1", "split": "test"},
            ]
            _write_xhand_v1_dir(root, rows, ["tr_1", "tr_2"], ["te_1"])
            report = AssetRegistry.verify_xhand_v1_directory(root)
            self.assertTrue(report["verified"])
            self.assertEqual(report["train_count"], 2)
            self.assertEqual(report["test_count"], 1)
            loaded = AssetRegistry.load_xhand_v1_catalog(root)
            self.assertEqual(len(loaded.partition_view("train")), 2)
            self.assertEqual(len(loaded.partition_view("sealed-test")), 1)
            dict_root = Path(tmp) / "xhand_v1_dict"
            dict_root.mkdir()
            _write_xhand_v1_dir(dict_root, rows, ["tr_1", "tr_2"], ["te_1"], dict_splits=True)
            dict_report = AssetRegistry.verify_xhand_v1_directory(dict_root)
            self.assertTrue(dict_report["verified"])
            dict_loaded = AssetRegistry.load_xhand_v1_catalog(dict_root)
            self.assertEqual(len(dict_loaded.partition_view("train")), 2)
            self.assertEqual(
                compute_cap_train_fold("g_tr_1", 5),
                compute_cap_train_fold("g_tr_1", 5),
            )
            self.assertTrue(0 <= compute_cap_train_fold("g_tr_1", 5) < 5)

            _write_xhand_v1_dir(root, rows, ["tr_1", "tr_2"], ["te_1"], tamper_checksum=True)
            with self.assertRaises(BoundaryViolationError):
                AssetRegistry.verify_xhand_v1_directory(root)

            for field, bad_val in (
                ("asset_id", "tr_1"),
                ("base_model_id", "bm_tr_1"),
                ("parent_id", "tr_1"),
                ("group_id", "g_tr_1"),
            ):
                bad_rows = [
                    {"asset_id": "tr_1", "base_model_id": "bm_tr_1", "parent_id": "p_tr_1", "group_id": "g_tr_1", "split": "train"},
                    {"asset_id": "te_1", "base_model_id": "bm_te_1", "parent_id": "p_te_1", "group_id": "g_te_1", "split": "test"},
                ]
                if field == "asset_id":
                    _write_xhand_v1_dir(root, bad_rows, ["tr_1"], ["tr_1"])
                else:
                    bad_rows[1][field] = "p_tr_1" if field == "parent_id" else bad_val
                    _write_xhand_v1_dir(root, bad_rows, ["tr_1"], ["te_1"])
                with self.subTest(field=field), self.assertRaises(BoundaryViolationError):
                    AssetRegistry.verify_xhand_v1_directory(root)

    def test_partition_view_isolation_val_fold_and_rescale_inheritance(self):
        reg = AssetRegistry().load_tier0_catalog()
        reg.register_asset(AssetEntry("tr_a", split_name="train", group_id="grp_a"))
        reg.register_asset(AssetEntry("tr_b", split_name="train", group_id="grp_b"))
        reg.register_asset(AssetEntry("dev_a", split_name="dev", group_id="grp_dev"))
        reg.register_asset(AssetEntry("st_a", split_name="sealed-test", group_id="grp_st"))

        rescaled = reg.register_asset(
            AssetEntry("tr_a_scaled", base_model_id="tr_a", scale=0.85, is_rescaled=True)
        )
        self.assertEqual(rescaled.split_name, "train")
        self.assertEqual(rescaled.group_id, "grp_a")

        train_view = reg.partition_view("train", val_groups={"grp_b"})
        self.assertIn("tr_a", train_view)
        self.assertIn("tr_a_scaled", train_view)
        self.assertNotIn("tr_b", train_view)
        self.assertNotIn("dev_a", train_view)
        self.assertNotIn("cube", train_view)

        val_view = reg.partition_view("val", val_groups={"grp_b"})
        self.assertIn("tr_b", val_view)
        self.assertEqual(len(val_view), 1)

        with self.assertRaises(BoundaryViolationError):
            reg.partition_view("val", val_groups={"grp_dev"})
        with self.assertRaises(BoundaryViolationError):
            reg.partition_view("val", val_groups={"grp_unknown"})
        with self.assertRaises(BoundaryViolationError):
            reg.register_asset(
                AssetEntry("tr_a_bad", base_model_id="tr_a", split_name="sealed-test", scale=0.9, is_rescaled=True)
            )
        with self.assertRaises(BoundaryViolationError):
            reg.register_asset(
                AssetEntry("orphan_scaled", base_model_id="missing_base", split_name="train", scale=0.9, is_rescaled=True)
            )
        with self.assertRaises(BoundaryViolationError):
            reg.register_asset(
                AssetEntry("orphan_child", parent_id="missing_parent", split_name="train")
            )
        with self.assertRaises(BoundaryViolationError):
            reg.register_asset(
                AssetEntry("cross_grp", split_name="sealed-test", group_id="grp_a")
            )

        standalone = PartitionView("dev")
        standalone.add(AssetEntry("d1", split_name="dev", group_id="gd1"))
        with self.assertRaises(BoundaryViolationError):
            standalone.add(AssetEntry("t1", split_name="train", group_id="gt1"))
        with self.assertRaises(InvalidContractError):
            PartitionView("bogus_split")

    def test_admit_embodiment_rules(self):
        reg = AssetRegistry().load_tier0_catalog()
        with self.assertRaises(BoundaryViolationError):
            reg.admit_embodiment(reg.get_embodiment("patro_xhand_095_right"))
        with self.assertRaises(BoundaryViolationError):
            reg.admit_embodiment(reg.get_embodiment("allegro_floating"))
        with self.assertRaises(BoundaryViolationError):
            reg.admit_embodiment(reg.get_embodiment("xarm7_shadow_right_40l"))

        joints, limits = build_xarm7_xhand_joint_layout("right")
        base_kwargs = dict(
            embodiment_id="custom_arm",
            side="right",
            base_pose_world=Pose7D((0.0, -0.58, 0.0), (1.0, 0.0, 0.0, 0.0)),
            joint_names=joints,
            joint_limits_rad=limits,
            palm_link="right_hand_palm_link",
            fingertip_links=("right_hand_thumb_tip",),
            arm_dof=7,
            hand_dof=12,
            active_dof=19,
            link_count=24,
            urdf_sha256="abc123",
            collision_aliases=("right_hand_palm_link",),
            ik_calibrated=True,
            is_floating=False,
            readiness=ReadinessStage.TASK_SIGNED,
        )
        reg.admit_embodiment(EmbodimentEntry(**base_kwargs))
        self.assertTrue(reg.is_embodiment_admitted("custom_arm"))

        for bad_override in (
            {"readiness": ReadinessStage.LOAD_VERIFIED},
            {"urdf_sha256": ""},
            {"collision_aliases": ()},
            {"active_dof": 18},
            {"ik_calibrated": False},
            {"is_floating": True},
            {"embodiment_id": "patro_095"},
        ):
            bad = EmbodimentEntry(**{**base_kwargs, **bad_override})
            with self.subTest(bad_override=bad_override), self.assertRaises(BoundaryViolationError):
                reg.admit_embodiment(bad)

        sh40 = reg.get_embodiment("xarm7_shadow_right_40l")
        sh36 = reg.get_embodiment("xarm7_shadow_right_36l")
        signed_40 = EmbodimentEntry(
            **{
                **sh40.__dict__,
                "readiness": ReadinessStage.TASK_SIGNED,
                "ik_calibrated": True,
            }
        )
        signed_36 = EmbodimentEntry(
            **{
                **sh36.__dict__,
                "readiness": ReadinessStage.TASK_SIGNED,
                "ik_calibrated": True,
            }
        )
        reg.admit_embodiment(signed_40)
        reg.admit_embodiment(signed_36)
        self.assertEqual(reg.get_embodiment("xarm7_shadow_right_40l").link_count, 40)
        self.assertEqual(reg.get_embodiment("xarm7_shadow_right_36l").link_count, 36)

        dup_40 = EmbodimentEntry(
            **{
                **signed_40.__dict__,
                "embodiment_id": "xarm7_shadow_right_40l_alias",
                "urdf_sha256": "distinct_sha",
            }
        )
        with self.assertRaises(BoundaryViolationError):
            reg.admit_embodiment(dup_40)

        exp = ExposureRecord(asset_id="cube", split_name="tier0")
        self.assertEqual(exp.license_tier, LicenseTier.TIER0_OPEN)

    def test_verify_xhand_v1_unlisted_empty_dict_and_symlink_guards(self):
        import hashlib
        import json
        import os

        base_rows = [
            {"asset_id": "tr_1", "base_model_id": "bm_tr_1", "parent_id": "", "group_id": "g_tr_1", "split": "train"},
            {"asset_id": "te_1", "base_model_id": "bm_te_1", "parent_id": "", "group_id": "g_te_1", "split": "test"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root_path = Path(tmp)
            unlisted_dir = root_path / "unlisted"
            unlisted_dir.mkdir()
            unlisted_rows = [
                *base_rows,
                {"asset_id": "u_1", "base_model_id": "bm_u_1", "parent_id": "", "group_id": "g_u_1", "split": "train"},
            ]
            _write_xhand_v1_dir(unlisted_dir, unlisted_rows, ["tr_1"], ["te_1"])
            with self.assertRaisesRegex(BoundaryViolationError, "unlisted"):
                AssetRegistry.verify_xhand_v1_directory(unlisted_dir)
            with self.assertRaisesRegex(BoundaryViolationError, "unlisted"):
                AssetRegistry.load_xhand_v1_catalog(unlisted_dir, verify_checksums=False)

            empty_dict_dir = root_path / "empty_dict"
            empty_dict_dir.mkdir()
            _write_xhand_v1_dir(empty_dict_dir, base_rows, ["tr_1"], ["te_1"], dict_splits=True)
            manifest_path = empty_dict_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["splits"]["train"] = {}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            sha_path = empty_dict_dir / "SHA256SUMS"
            new_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            sha_lines = [
                f"{new_manifest_sha}  manifest.json" if line.endswith(" manifest.json") else line
                for line in sha_path.read_text(encoding="utf-8").splitlines()
            ]
            sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(BoundaryViolationError, "missing assets/sha256"):
                AssetRegistry.verify_xhand_v1_directory(empty_dict_dir)

            sym_dir = root_path / "sym"
            sym_dir.mkdir()
            _write_xhand_v1_dir(sym_dir, base_rows, ["tr_1"], ["te_1"])
            train_txt = sym_dir / "train.txt"
            real_txt = sym_dir / "train_real.txt"
            real_txt.write_bytes(train_txt.read_bytes())
            train_txt.unlink()
            os.symlink("train_real.txt", train_txt)
            with self.assertRaisesRegex(InvalidContractError, "symlink"):
                AssetRegistry.verify_xhand_v1_directory(sym_dir)


class TrainAssetsTest(unittest.TestCase):
    def test_train_only_no_sealed_file_access(self):
        from unittest.mock import patch

        rows = [{"asset_id": "a", "split": "train"}, {"asset_id": "b", "split": "test"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_xhand_v1_dir(root, rows, ["a"], ["b"], dict_splits=True)
            sealed = root / "test.txt"
            sealed.chmod(0)
            original = Path.stat

            def guarded(path, *args, **kwargs):
                self.assertNotEqual(path, sealed)
                return original(path, *args, **kwargs)

            with patch.object(Path, "stat", guarded):
                reg = AssetRegistry.load_xhand_v1_train_catalog(root)
                self.assertEqual([a.asset_id for a in reg.list_assets()], ["a"])
                sealed.unlink()
                other = AssetRegistry()
                self.assertIs(other.load_xhand_v1_train_catalog(root), other)
            (root / "objects.csv").write_text("changed")
            with self.assertRaises(BoundaryViolationError):
                AssetRegistry.load_xhand_v1_train_catalog(root)

    def test_train_partition_external_lineage_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"asset_id": "a", "base_model_id": "external", "parent_id": "source"},
                    {"asset_id": "b", "base_model_id": "external", "parent_id": "a"},
                    {"asset_id": "c"}]
            _write_xhand_v1_dir(root, rows, ["a", "b"], ["c"])
            reg = AssetRegistry.load_xhand_v1_train_catalog(root)
            self.assertEqual(set(reg.partition_view("train").asset_ids), {"a", "b"})
            self.assertEqual(reg.get_asset("a").metadata["source_base_model_id"], "external")
            rows[2]["split"] = "val"
            _write_xhand_v1_dir(root, rows, ["a", "b"], ["c"])
            with self.assertRaisesRegex(BoundaryViolationError, "membership"):
                AssetRegistry.load_xhand_v1_train_catalog(root)
            conflict_rows = [
                {"asset_id": "a", "split": "train"},
                {"asset_id": "c", "split": "test"},
            ]
            _write_xhand_v1_dir(root, conflict_rows, ["a"], ["c"])
            (root / "objects.csv").write_text(
                "asset_id,base_model_id,parent_id,group_id,split,split_name\n"
                "a,,,,train,sealed-test\n"
                "c,,,,test,test\n",
                encoding="utf-8",
            )
            sum_lines = [
                f"{hashlib.sha256((root / fn).read_bytes()).hexdigest()}  {fn}"
                for fn in ("objects.csv", "train.txt", "test.txt", "manifest.json")
            ]
            (root / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(BoundaryViolationError, "conflicting split"):
                AssetRegistry.load_xhand_v1_train_catalog(root)
            with self.assertRaisesRegex(BoundaryViolationError, "conflicting split"):
                AssetRegistry.load_xhand_v1_catalog(root)

    def test_train_rejects_leaks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for field in ("base_model_id", "group_id", "parent_id"):
                rows = [{"asset_id": key, field: "same"} for key in ("a", "b")]
                _write_xhand_v1_dir(root, rows, ["a"], ["b"])
                with self.assertRaisesRegex(BoundaryViolationError, field):
                    AssetRegistry.load_xhand_v1_train_catalog(root)
            rows = [{"asset_id": "a", "base_model_id": "base_a", "group_id": ""},
                    {"asset_id": "b", "base_model_id": "base_b", "group_id": "base_a"}]
            _write_xhand_v1_dir(root, rows, ["a"], ["b"])
            with self.assertRaisesRegex(BoundaryViolationError, "group_id"):
                AssetRegistry.verify_xhand_v1_directory(root)
            rows_split_name = [{"asset_id": "a", "split_name": "sealed-test"}, {"asset_id": "b"}]
            _write_xhand_v1_dir(root, rows_split_name, ["a"], ["b"], split_col="split_name")
            with self.assertRaisesRegex(BoundaryViolationError, "membership"):
                AssetRegistry.load_xhand_v1_train_catalog(root)
            link_root = root.parent / (root.name + "_link")
            link_root.symlink_to(root)
            try:
                with self.assertRaises(InvalidContractError):
                    AssetRegistry.load_xhand_v1_catalog(link_root, verify_checksums=False)
                with self.assertRaises(InvalidContractError):
                    AssetRegistry.load_xhand_v1_train_catalog(link_root, verify_checksums=True)
            finally:
                link_root.unlink()
            cross_rows = [{"asset_id": "a", "base_model_id": "shared_ext"},
                          {"asset_id": "b", "parent_id": "shared_ext"}]
            _write_xhand_v1_dir(root, cross_rows, ["a"], ["b"])
            with self.assertRaisesRegex(BoundaryViolationError, "leaks across splits"):
                AssetRegistry.load_xhand_v1_catalog(root, verify_checksums=False)
            bad_split_rows = [{"asset_id": "a", "split": "sealed-test"}, {"asset_id": "b"}]
            _write_xhand_v1_dir(root, bad_split_rows, ["a"], ["b"])
            with self.assertRaisesRegex(BoundaryViolationError, "conflicts"):
                AssetRegistry.load_xhand_v1_catalog(root, verify_checksums=False)

    def test_collision_piece_in_root_frame_includes_child_transform_and_scales(self):
        import numpy as np

        from dg_assets import load_urdf_collision_geometry, rescale_collision_geometry_to_span_m

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "offset.urdf"
            path.write_text(
                '<robot name="offset"><link name="base"/><link name="child">'
                '<collision><origin xyz=".01 0 0"/><geometry><box size=".04 .02 .06"/></geometry></collision>'
                '</link><joint type="fixed" name="mount"><parent link="base"/><child link="child"/>'
                '<origin xyz=".3 .1 .2" rpy="0 0 1.5707963267948966"/></joint></robot>'
            )
            geometry = load_urdf_collision_geometry(path, allowed_root=directory)
        piece, = geometry.pieces
        points = np.asarray(piece.vertices_local_m)
        np.testing.assert_allclose(points, geometry.vertices_local_m)
        np.testing.assert_allclose(points.min(axis=0), (.29, .09, .17))
        np.testing.assert_allclose(points.max(axis=0), (.31, .13, .23))
        np.testing.assert_allclose(np.mean(piece.vertices_link_m, axis=0), (.01, 0., 0.), atol=1e-12)
        scaled = rescale_collision_geometry_to_span_m(geometry, .08)
        np.testing.assert_allclose(scaled.pieces[0].vertices_local_m, points * 2)
        np.testing.assert_allclose(scaled.pieces[0].vertices_local_m, scaled.vertices_local_m)
        np.testing.assert_allclose(scaled.pieces[0].vertices_link_m, np.asarray(piece.vertices_link_m) * 2)

    def test_collision_loading_and_robot_probe(self):
        import struct

        from dg_assets import load_urdf_collision_geometry, probe_robot_embodiment_urdf
        from dg_assets import rescale_collision_geometry_to_span_m

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3")
            (root / "a.stl").write_text("solid a\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendsolid")
            (root / "b.stl").write_bytes(b"solid".ljust(80) + struct.pack(
                "<I12fH", 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0))
            path = root / "robot.urdf"
            shapes = ['<box size="1 2 3"/>', '<sphere radius=".2"/>', '<cylinder radius=".2" length="1"/>']
            shapes.extend(f'<mesh filename="{name}" scale="2 1 1"/>' for name in ("a.obj", "a.stl", "b.stl"))
            path.write_text('<robot><link name="base"/><link name="arm"/><link name="tip"/>'
                            '<joint type="revolute" name="joint1"><parent link="base"/><child link="arm"/></joint>'
                            '<joint type="revolute" name="rh_FFJ1"><parent link="arm"/><child link="tip"/></joint>'
                            '<joint type="fixed" name="mount"><parent link="tip"/><child link="end"/>'
                            '<origin xyz="3 0 0"/></joint><link name="end">' +
                            "".join(f'<collision><origin rpy="0 0 1.5707963267948966"/>'
                                    f'<geometry>{shape}</geometry></collision>' for shape in shapes) +
                            '</link></robot>')
            data = load_urdf_collision_geometry(path, allowed_root=root, max_vertices_per_piece=12)
            self.assertEqual(len(data.pieces), 6)
            self.assertAlmostEqual(data.bbox_min_m[0], 2)
            self.assertLessEqual(len(data.vertices_local_m), 12)
            self.assertTrue(all(len(p.vertices_link_m) <= 12 for p in data.pieces))
            for piece in data.pieces[3:]:
                self.assertAlmostEqual(piece.bbox_max_m[1], 2)
                self.assertEqual(piece.faces, ((0, 1, 2),))
            scaled = rescale_collision_geometry_to_span_m(data)
            self.assertAlmostEqual(scaled.bbox_extents_m[1], 0.265)
            self.assertAlmostEqual(scaled.pieces[0].bbox_max_m[2], 1.5 * 0.265 / 2.5)
            robot = probe_robot_embodiment_urdf(path)
            self.assertEqual(robot["arm_joint_names"], ("joint1",))
            self.assertEqual(robot["hand_joint_names"], ("rh_FFJ1",))
            self.assertEqual(robot["collision_link_count"], 1)
            (root / "sub").symlink_to(root)
            for fn in (load_urdf_collision_geometry, probe_robot_embodiment_urdf):
                with self.assertRaises(BoundaryViolationError):
                    fn(root / "sub" / path.name)
            path.write_text(path.read_text().replace("a.obj", "sub/a.obj"))
            with self.assertRaises(BoundaryViolationError):
                load_urdf_collision_geometry(path, allowed_root=root)
            real_base = root / "real_mount"
            dataset_dir = real_base / "dataset"
            obj_dir = dataset_dir / "item"
            obj_dir.mkdir(parents=True)
            (obj_dir / "part.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3")
            (obj_dir / "obj.urdf").write_text(
                '<robot><link name="base"><collision><geometry><mesh filename="part.obj"/></geometry></collision></link></robot>'
            )
            mount_link = root / "link_mount"
            mount_link.symlink_to(real_base)
            mounted = load_urdf_collision_geometry(
                mount_link / "dataset/item/obj.urdf", allowed_root=mount_link / "dataset"
            )
            self.assertEqual(len(mounted.pieces), 1)
            with self.assertRaises(BoundaryViolationError):
                load_urdf_collision_geometry(root / "sub" / ".." / path.name)

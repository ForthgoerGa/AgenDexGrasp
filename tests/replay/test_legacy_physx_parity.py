import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dg_contracts import TaskId
from dg_judge import EpisodeJudge
from dg_records import TrustedEpisodeRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _box_parts(ext: tuple[float, float, float]) -> list[dict[str, object]]:
    return [
        {
            "shape": "box",
            "size": [ext[0], ext[1], ext[2]],
            "pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        }
    ]


class LegacyPhysxParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = EpisodeJudge()

    def test_synthetic_legacy_t3_t5_t6_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t3_dir = root / "legacy_t3"
            t3_dir.mkdir()
            n_frames = 160
            poses_t3 = np.zeros((n_frames, 2, 7), dtype=np.float64)
            poses_t3[:, :, 3] = 1.0
            poses_t3[:, 0, 0] = 0.42
            poses_t3[:20, 0, 2] = 0.03
            poses_t3[20:, 0, 2] = 0.21
            poses_t3[:, 1, 0] = 0.42
            poses_t3[:, 1, 1] = 0.14
            poses_t3[:, 1, 2] = 0.03
            spawn_t3 = poses_t3[0].copy()
            forces_t3 = np.zeros((n_frames, 2, 3), dtype=np.float64)
            forces_t3[:, 0, 2] = 2.4
            (t3_dir / "scene.json").write_text(
                json.dumps(
                    {
                        "task": 3,
                        "fps": 120.0,
                        "table_z": 0.0,
                        "split": "train",
                        "target_indices": [0],
                        "robots": [{"embodiment_id": "xarm7_xhand_2camfe_right", "base": [0, 0, 0, 1, 0, 0, 0], "joints": []}],
                        "objects": [
                            {"name": "target_cube", "parts": _box_parts((0.06, 0.06, 0.06))},
                            {"name": "neighbor_cube", "parts": _box_parts((0.06, 0.06, 0.06))},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (t3_dir / "metrics.json").write_text('{"success": true, "hold_s": 1.0}', encoding="utf-8")
            np.savez(
                t3_dir / "trace.npz",
                q=np.zeros((n_frames, 1, 19), dtype=np.float64),
                objects=poses_t3,
                initial=spawn_t3,
                forces_N=forces_t3,
                contact_links=np.asarray(["right_hand_thumb_tip", "right_hand_palm_link"]),
            )
            rec_t3 = TrustedEpisodeRecord.load_legacy_pilot_bundle(t3_dir)
            verdict_t3 = self.judge.evaluate(rec_t3)
            self.assertTrue(verdict_t3.success, verdict_t3)
            self.assertAlmostEqual(verdict_t3.metrics["min_lift_m"], 0.18, places=4)

            t5_dir = root / "legacy_t5_n4"
            t5_dir.mkdir()
            poses_t5 = np.zeros((n_frames, 4, 7), dtype=np.float64)
            poses_t5[:, :, 3] = 1.0
            poses_t5[:, :, 0] = 0.44
            poses_t5[:20, :, 2] = 0.03
            poses_t5[20:, :, 2] = 0.21
            spawn_t5 = poses_t5[0].copy()
            cf_t5 = np.zeros((n_frames, 4, 3, 3), dtype=np.float64)
            cf_t5[:, 0, 0, 2] = 2.0
            cf_t5[:, 1, 1, 2] = 2.0
            pf_t5 = np.zeros((n_frames, 4, 4, 3), dtype=np.float64)
            pf_t5[:, 0, 2, 2] = 1.2
            pf_t5[:, 2, 0, 2] = 1.2
            pf_t5[:, 1, 3, 2] = 1.2
            pf_t5[:, 3, 1, 2] = 1.2
            (t5_dir / "scene.json").write_text(
                json.dumps(
                    {
                        "task": 5,
                        "fps": 120.0,
                        "table_z": 0.0,
                        "split": "train",
                        "objects": [{"name": f"obj_{i}", "parts": _box_parts((0.05, 0.05, 0.05))} for i in range(4)],
                    }
                ),
                encoding="utf-8",
            )
            (t5_dir / "metrics.json").write_text('{"success": true, "hold_s": 1.0}', encoding="utf-8")
            np.savez(
                t5_dir / "trace.npz",
                q=np.zeros((n_frames, 1, 19), dtype=np.float64),
                objects=poses_t5,
                initial=spawn_t5,
                contact_forces_N=cf_t5,
                pair_forces_N=pf_t5,
                contact_links=np.asarray(["right_hand_thumb_tip", "right_hand_index_tip", "other_block"]),
            )
            rec_t5 = TrustedEpisodeRecord.load_legacy_pilot_bundle(t5_dir)
            self.assertEqual(rec_t5.task_id, TaskId.T5)
            verdict_t5 = self.judge.evaluate(rec_t5)
            self.assertTrue(verdict_t5.success, verdict_t5)
            self.assertEqual(verdict_t5.metrics["direct_supported_targets"], 2)
            self.assertEqual(verdict_t5.metrics["mediated_supported_targets"], 2)

            pf_broken = pf_t5.copy()
            pf_broken[:, 1, 3, :] = 0.0
            pf_broken[:, 3, 1, :] = 0.0
            np.savez(
                t5_dir / "trace.npz",
                q=np.zeros((n_frames, 1, 19), dtype=np.float64),
                objects=poses_t5,
                initial=spawn_t5,
                contact_forces_N=cf_t5,
                pair_forces_N=pf_broken,
                contact_links=np.asarray(["right_hand_thumb_tip", "right_hand_index_tip", "other_block"]),
            )
            verdict_t5_bad = self.judge.evaluate(TrustedEpisodeRecord.load_legacy_pilot_bundle(t5_dir))
            self.assertFalse(verdict_t5_bad.success)
            self.assertIn("support_chain", verdict_t5_bad.failed_checks)

            t6_dir = root / "legacy_t6"
            t6_dir.mkdir()
            poses_t6 = np.zeros((n_frames, 1, 7), dtype=np.float64)
            poses_t6[:, :, 3] = 1.0
            poses_t6[:, 0, 0] = 0.34
            poses_t6[:20, 0, 2] = 0.04
            poses_t6[20:, 0, 2] = 0.22
            spawn_t6 = poses_t6[0].copy()
            forces_t6 = np.zeros((n_frames, 2, 3), dtype=np.float64)
            forces_t6[:, 0, 2] = 5.0
            forces_t6[:, 1, 2] = 5.0
            (t6_dir / "scene.json").write_text(
                json.dumps(
                    {
                        "task": 6,
                        "fps": 120.0,
                        "table_z": 0.0,
                        "split": "train",
                        "objects": [{"name": "carrier", "parts": _box_parts((0.18, 0.36, 0.08))}],
                    }
                ),
                encoding="utf-8",
            )
            (t6_dir / "metrics.json").write_text(
                '{"success": true, "hold_s": 1.0, "max_tilt_deg": 0.5}',
                encoding="utf-8",
            )
            np.savez(
                t6_dir / "trace.npz",
                q=np.zeros((n_frames, 2, 19), dtype=np.float64),
                objects=poses_t6,
                initial=spawn_t6,
                forces_N=forces_t6,
                contact_links=np.asarray(
                    ["/World/left/left_hand_thumb_link3", "/World/right/right_hand_thumb_link3"]
                ),
            )
            rec_t6 = TrustedEpisodeRecord.load_legacy_pilot_bundle(t6_dir)
            verdict_t6 = self.judge.evaluate(rec_t6)
            self.assertTrue(verdict_t6.success, verdict_t6)
            self.assertAlmostEqual(verdict_t6.metrics["min_left_share"], 0.5, places=4)

    def test_archived_real_physx_bundles(self) -> None:
        traces_root = REPO_ROOT / "demos/traces"
        if not traces_root.is_dir():
            return
        bundle_dirs = (
            traces_root / "task03",
            traces_root / "task03-mixed",
            traces_root / "task05",
            traces_root / "task05-mixed",
            traces_root / "task06",
            REPO_ROOT / "runs/training-examples/case007",
            REPO_ROOT / "runs/training-examples/case010",
            REPO_ROOT / "runs/training-examples/case061",
            REPO_ROOT / "runs/training-examples/case069",
        )
        checked = 0
        for bundle_dir in bundle_dirs:
            if not bundle_dir.is_dir():
                continue
            checked += 1
            metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
            rec = TrustedEpisodeRecord.load_legacy_pilot_bundle(bundle_dir)
            verdict = self.judge.evaluate(rec)
            self.assertEqual(verdict.success, bool(metrics["success"]), f"{bundle_dir}: {verdict}")
            if "min_rise_m" in metrics:
                expected_lift = float(metrics["min_rise_m"])
            else:
                raw_lift = metrics["min_lift_m"]
                expected_lift = float(min(raw_lift) if isinstance(raw_lift, list) else raw_lift)
            self.assertLess(
                abs(float(verdict.metrics["min_lift_m"]) - expected_lift),
                1e-4,
                f"{bundle_dir}: judge={verdict.metrics['min_lift_m']} vs legacy={expected_lift}",
            )
        self.assertEqual(checked, 9)

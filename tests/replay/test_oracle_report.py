import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import oracle_cloud_report as report


class DevelopmentReports(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.schedule = self.root / "schedule.json"
        self.metrics = self.root / "metrics.jsonl"
        self.revision = "a" * 40
        self.row = dict(task="T3", seed=1, hand="wuji", variant="candidate",
                        revision=self.revision, rev=self.revision, track="ORACLE_CLOUD",
                        target_fold=1, target_count=1, protocol_sha256=report.PROTOCOL,
                        sampler_sha256=report.SAMPLER, initial_public="a" * 64, scene_sha256="b" * 64,
                        calibration_sha256="c" * 64, tick=480, final_tick=480, dt=4.,
                        probe_judgment=dict(steps=480, success=True, reason="success"),
                        stop=None, transform_error_m=1.e-7)

    def read(self, planned, rows):
        self.schedule.write_text(json.dumps(planned))
        self.metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return report.read_batch(self.revision, self.schedule, [self.metrics])

    def test_incomplete_duplicate_and_unplanned_shards_never_score(self):
        key = ["T3", 1, "wuji", "candidate"]
        for planned, rows in (([key], []), ([key, key], [self.row]), ([key], [self.row, self.row]),
                              ([key], [dict(self.row, seed=3)]), ([], [])):
            with self.assertRaises(ValueError):
                self.read(planned, rows)

    def test_foreign_protocol_or_unverified_outcome_is_rejected(self):
        for fields in (dict(rev="b" * 40), dict(revision="b" * 40), dict(protocol_sha256="d" * 64),
                       dict(sampler_sha256="e" * 64), dict(track="G1"), dict(split="sealed-test"),
                       dict(target_fold=4), dict(target_fold=3), dict(target_fold=True), dict(validation=True),
                       dict(initial_public=None), dict(calibration_sha256=""), dict(scene_sha256=""),
                       dict(tick=470), dict(dt=float("nan")), dict(transform_error_m=.1), dict(target_count=2),
                       dict(probe_judgment=dict(steps=480, success=True, reason="lost_lift")),
                       dict(error="RuntimeError"), dict(stop={}), dict(final_tick=True)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                report.attempt(dict(self.row, **fields), self.revision)

    def test_containers_and_pair_recipes_must_match_the_seed(self):
        self.assertEqual(report.case_key("T7", 4, "xhand", "candidate")[0], "T7_in_cabinet")
        self.assertEqual(report.case_key("T7", 5, "xhand", "candidate")[0], "T7_in_box")
        for task, seed in (("T7", 3), ("T7_in_box", 4), ("T7_in_cabinet", 5),
                           ("T5", 1), ("T5", 2), ("T3", True), ("T6", -1)):
            with self.assertRaises(ValueError):
                report.case_key(task, seed, "xhand", "candidate")

    def test_reset_rejection_is_unavailable_but_early_policy_stop_is_a_failure(self):
        rejected = dict(task="T3", seed=2, hand="wuji", revision=self.revision,
                        variant="candidate", sampler_sha256=report.SAMPLER, error="RuntimeError",
                        activation_failure=dict(reason="invalid_drop", exception="InvalidContractError",
                                                origin="_validate_settled_drop"))
        stopped = dict(self.row, tick=0, final_tick=0, dt=0, stop=dict(error="ValueError"),
                       probe_judgment=dict(steps=0, success=False, reason="empty_hold"))
        lost = dict(self.row, seed=3, probe_judgment=dict(steps=480, success=False, reason="lost_lift"))
        rows = [dict(self.row, variant="incumbent"), stopped, rejected, dict(rejected, variant="incumbent"),
                dict(lost, variant="incumbent"), dict(self.row, seed=3)]
        plan = [[r["task"], r["seed"], r["hand"], r["variant"]] for r in rows]
        batch = self.read(plan, reversed(rows))
        metrics = report.paired_report(report.select(batch, "incumbent"), report.select(batch, "candidate"))
        setting, = metrics["settings"]
        side = setting["candidate"]
        self.assertEqual((side["scheduled"], side["invalid"], side["valid"], side["successes"]), (3, 1, 2, 1))
        self.assertEqual(side["failures"], {"policy_stop": 1})
        self.assertEqual(side["by_fold"]["1"], {"n": 2, "successes": 1})
        self.assertEqual(setting["paired_n"], 2)
        self.assertEqual(setting["paired"]["rescued"], 1)
        self.assertEqual(setting["paired"]["regressed"], 1)
        self.assertEqual(setting["excluded"], [{"seed": 2, "reason": "invalid_drop"}])
        self.assertFalse(metrics["formal_evaluation"])
        with self.assertRaises(ValueError):
            report.attempt(dict(rejected, tick=0), self.revision)

    def test_unmatched_resets_remain_in_each_full_denominator(self):
        case = ("T3", "wuji", 1)
        before = {case: report.attempt(self.row, self.revision)}
        for field in ("initial_public", "scene_sha256", "calibration_sha256", "target_fold"):
            different = dict(self.row, **{field: 0 if field == "target_fold" else "9" * 64})
            after = {case: report.attempt(different, self.revision)}
            setting, = report.paired_report(before, after)["settings"]
            self.assertEqual(setting["candidate"]["valid"], 1)
            self.assertEqual(setting["paired_n"], 0)
            self.assertEqual(setting["excluded"], [{"seed": 1, "reason": "reset_mismatch"}])
        with self.assertRaises(ValueError):
            report.paired_report(before, {})

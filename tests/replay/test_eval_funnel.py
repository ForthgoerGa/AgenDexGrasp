import json
import os
import stat
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

from dg_assets import AssetEntry, compute_cap_train_fold
from dg_contracts import BoundaryViolationError
from dg_judge import compare_paired_runs, wilson_ci95

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from cap_runtime.eval_funnel import (
    CohortManifest, ExposureLedger, assert_disjoint_blocks, build_manifest, coarse_dev_summary,
    compute_replay_budget, decide_promotion, sample_dev_cases, t1_early_reject,
    task_seed_constraint, task_seed_cycle,
)


def catalog(n):
    return [AssetEntry(f"a{i}", group_id=f"g{i}", split_name="train", mass_kg=(.05, .2, .4)[i % 3])
            for i in range(n)]


class CohortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = catalog(500)

    def manifest(self, tier, epoch=0, pool=None, **kwargs):
        return build_manifest(pool or self.pool, tier=tier, epoch=epoch, task="T6",
                              hands=("left", "right"), recipe_digest="recipe", **kwargs)

    def test_t5_seed_cycles_ignore_skewed_anchors_and_honor_explicit_weights(self):
        with patch.dict(os.environ, DG_T5_TRAIN_RESIDUES=""):
            self.assertEqual(task_seed_cycle("T5", [5, 11, 15]), ((0, 1, 2, 3, 4), 5))
            self.assertEqual(task_seed_constraint("T5", [5, 11]), (None, None))
            self.assertEqual(task_seed_constraint("T5", [1, 11]), (None, None))
            for seeds in ([], [1], [0, 2]):
                self.assertEqual(task_seed_cycle("T5", seeds), ((0, 1, 2, 3, 4), 5))
        with patch.dict(os.environ, DG_T5_TRAIN_RESIDUES="0,0,0,1"):
            cycle, modulus = task_seed_cycle("T5", [2, 3])
            self.assertEqual((cycle, modulus), ((0, 0, 0, 1), 5))
            self.assertEqual(task_seed_constraint("T7", [2, 5]), (2, 3))
            for tier in ("T0", "T1", "T2", "T3"):
                manifest = build_manifest(self.pool, tier=tier, task="T5", hands=("xhand",), epoch=3,
                                          seed_residues=cycle, seed_modulus=modulus)
                residues = [c["seed"] % 5 for c in manifest.cases]
                self.assertEqual(residues, [cycle[i % 4] for i in range(len(residues))])
                if tier == "T2":
                    self.assertEqual((residues.count(0), residues.count(1)), (36, 12))
        for invalid in (" , ", "5", "-1,0", "x"):
            with patch.dict(os.environ, DG_T5_TRAIN_RESIDUES=invalid), self.assertRaises(ValueError):
                task_seed_cycle("T5", [0, 1])

    def test_strict_folds_disjoint_groups_and_stable_audit_under_filtering(self):
        blocks = [self.manifest(f"T{i}") for i in range(4)]
        assert_disjoint_blocks(*blocks)
        with self.assertRaises(BoundaryViolationError):
            assert_disjoint_blocks(*blocks[:3], blocks[2])
        for m, folds in zip(blocks, ({0, 1, 2}, {4}, {3}, {3}), strict=True):
            self.assertEqual(len(m.cases), len(m.group_ids) * (1 if m.tier == "T0" else 2))
            self.assertTrue(all(compute_cap_train_fold(g) in folds for g in m.group_ids))
            self.assertTrue(all(c["split_name"] == "train" for c in m.cases))
        self.assertEqual([len(m.cases) for m in blocks[:3]], [16, 48, 96])
        all_fold3 = {a.group_id for a in self.pool if compute_cap_train_fold(a.group_id) == 3}
        self.assertEqual(set(self.manifest("T2", t2_size=64).group_ids) | set(blocks[3].group_ids), all_fold3)
        filtered = self.manifest("T2", pool=self.pool[50:])
        self.assertTrue(set(filtered.group_ids).isdisjoint(blocks[3].group_ids))
        self.assertEqual(blocks[0].cases[:8], self.manifest("T0", 1).cases[:8])
        self.assertNotEqual(blocks[0].cases[8:], self.manifest("T0", 1).cases[8:])
        self.assertNotEqual(blocks[2].group_ids, self.manifest("T2", 1).group_ids)
        self.assertEqual(blocks[1].manifest_id, self.manifest("T1", pool=self.pool[::-1]).manifest_id)

    def test_small_pool_does_not_repeat_groups(self):
        subset = [a for a in self.pool if compute_cap_train_fold(a.group_id) == 4][:3]
        self.assertEqual(len(self.manifest("T1", pool=subset).cases), 6)

    def test_whole_gate_blocks_rotate_without_reusing_audit_groups(self):
        large = catalog(5500)
        gates = [set(self.manifest("T2", i, large).group_ids) for i in range(3)]
        self.assertEqual(len(set.union(*gates)), 144)
        audit = self.manifest("T3", pool=large)
        self.assertEqual(len(audit.group_ids), 256)
        self.assertTrue(set.union(*gates).isdisjoint(audit.group_ids))
        self.assertEqual(len(self.manifest("T2", pool=large, t2_size=256).group_ids), 256)
        for size in (47, 257):
            with self.assertRaises(ValueError):
                self.manifest("T2", t2_size=size)

    def test_complete_cotrain_gate_replay_has_48_independent_groups(self):
        gate = self.manifest("T2")
        incumbent = [dict(case, success=i < 32) for i, case in enumerate(gate.cases)]
        candidate = [dict(case, success=4 <= i < 64) for i, case in enumerate(gate.cases)]
        decision = decide(incumbent, candidate[::-1])
        self.assertTrue(decision["promoted"])
        self.assertEqual((decision["scheduled"], decision["valid_pairs"], decision["infra_error"]), (96, 96, 0))
        self.assertEqual(decision["unique_groups"], 48)
        self.assertEqual([decision[k] for k in ("retained", "rescued", "regressed", "lost")], [28, 32, 4, 32])
        self.assertAlmostEqual(decision["delta"], 14/48)
        self.assertGreater(decision["p_cluster"], decision["p_mcnemar"])
        self.assertEqual(decision["wilson_ci95_incumbent"], wilson_ci95(32, 96))
        self.assertEqual(decision["wilson_ci95_candidate"], wilson_ci95(60, 96))

    def test_private_persistence_detects_tampering_and_blocks_mutation(self):
        manifest = self.manifest("T1")
        with self.assertRaises(FrozenInstanceError):
            manifest.epoch = 42
        with self.assertRaises(TypeError):
            manifest.cases[0]["seed"] = 123
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cohort"
            manifest.save(path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(CohortManifest.load(path), manifest)
            data = json.loads(path.read_text())
            data["cases"][0]["seed"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                CohortManifest.load(path)

    def test_epoch_budget_overfit_and_audit_triggers_persist(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger"
            ledger = ExposureLedger(path)
            self.addCleanup(ledger.close)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(ledger.db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertFalse(ledger.audit_due())
            self.assertTrue(ledger.audit_due(milestone=True))
            with self.assertRaises(ValueError):
                ledger.record_submission("T2", t1_passed=True, t1_delta=.5)
            for i in range(5):
                self.assertEqual(ledger.record_submission("T1"), i // 3)
            self.assertEqual(ledger.record_submission("T2"), 0)
            with self.assertRaises(ValueError):
                ledger.record_submission("T2", t1_passed=True, t1_delta=.019)
            for _ in range(7):
                ledger.record_submission("T1")
                self.assertEqual(ledger.record_submission("T2", t1_passed=True, t1_delta=.02), 0)
            self.assertEqual(ledger.t2_epoch, 1)
            self.assertEqual([ledger.record_promotion() for _ in range(5)], [False]*4 + [True])
            self.assertFalse(ledger.check_overfit_gap(.8, .7))
            self.assertTrue(ledger.check_overfit_gap(.81, .7))
            other = ExposureLedger(path)
            self.addCleanup(other.close)
            self.assertEqual((other.t1_submissions, other.t2_submissions, other.t2_promotions), (12, 8, 5))
            self.assertEqual((other.t1_epoch, other.t2_epoch), (4, 2))
            self.assertEqual(self.manifest("T2", None, ledger=other).epoch, 2)

    def test_replay_diversity_exposure_and_recent_failure_sampling(self):
        ledger = ExposureLedger()
        self.addCleanup(ledger.close)
        cases = sample_dev_cases(self.pool, ledger=ledger, task="T6")
        self.assertEqual(len(set(c["stratum"] for c in cases)), 3)
        for c in cases:
            ledger.record(group_id=c["group_id"], asset_id=c["asset_id"], tier="T0", epoch=0, round_id="r",
                          task="T6", stratum=c["stratum"], outcome="spill" if c == cases[0] else "success")
        self.assertEqual(ledger.unique_groups_seen(), 16)
        self.assertEqual(ledger.unique_groups_seen("T1"), 0)
        self.assertEqual(ledger.under_sampled_groups(["new", cases[0]["group_id"]], 1), ["new"])
        unseen = sample_dev_cases(self.pool, ledger=ledger, task="T6", focus="undersampled")
        self.assertTrue({c["group_id"] for c in cases}.isdisjoint(c["group_id"] for c in unseen))
        focus = sample_dev_cases(self.pool, ledger=ledger, task="T6", focus="failures", failure_buckets=["spill"])
        self.assertEqual({c["stratum"] for c in focus}, {cases[0]["stratum"]})
        for seeds, strata, expected in ((5, 3, 10), (6, 2, 10), (6, 3, 18)):
            budget = compute_replay_budget(10, distinct_seeds=seeds, distinct_strata=strata)
            self.assertEqual(budget["budget"], expected)

    def test_early_reject_is_strict_with_hand_specific_minimum(self):
        self.assertFalse(t1_early_reject(0., 1., 7))
        self.assertTrue(t1_early_reject(.34, .50, 8))
        self.assertFalse(t1_early_reject(.35, .50, 8))
        self.assertFalse(t1_early_reject(.34, .50, 8, early_reject_margin=.20))


def rows(results):
    return [dict(case_id=str(i), hand="left", tier="T2", group_id=f"private-group-{i}", success=bool(result))
            for i, result in enumerate(results)]


def decide(base, candidate, **kwargs):
    return decide_promotion("best", "best", "candidate", base, candidate, **kwargs)


class PromotionTest(unittest.TestCase):
    def test_cas_and_paired_statistics_match_repo_with_reordered_rows(self):
        before = [True, True] + [False]*12
        after = [True, True] + [True]*10 + [False]*2
        stale = decide_promotion("changed", "best", "candidate", rows(before), rows(after))
        self.assertEqual((stale["verdict"], stale["promoted"], stale["reason"]),
                         ("superseded", False, "incumbent_changed"))
        result = decide(rows(before), rows(after)[::-1])
        self.assertTrue(result["promoted"])
        self.assertEqual(result["verdict"], "promoted")
        for name, count in compare_paired_runs(before, after).items():
            self.assertEqual(result[name], count)
        self.assertEqual(result["wilson_ci95_incumbent"], wilson_ci95(2, 14))
        self.assertEqual(result["wilson_ci95_candidate"], wilson_ci95(12, 14))
        self.assertAlmostEqual(result["p_mcnemar"], 1/1024)
        self.assertEqual(result["per_hand"]["left"]["n"], 14)

    def test_large_exact_tail_and_unusable_rows(self):
        base, candidate = rows([0]*1100), rows([1]*1100)
        self.assertTrue(decide(base, candidate)["promoted"])
        for fields in (dict(success=None), dict(success="false"), *(dict(status=s) for s in ("error", "timeout", "invalid_asset"))):
            result = decide(base[:8], [dict(candidate[0], **fields), *candidate[1:8]])
            self.assertEqual((result["valid_pairs"], result["infra_error"]), (7, 1))
            self.assertFalse(result["promoted"])
        candidate[0].pop("tier")
        self.assertEqual(decide(base[:8], candidate[:8])["reason"], "not_promotion_gate")

    def test_zero_steps_score_as_failure_and_paired_invalid_assets_need_half_valid(self):
        base, candidate = rows([0]*9), rows([1]*9)
        for row in base[:4]:
            row.update(steps=0, failures=["empty_hold"], success=True)
        for row in base[4:] + candidate[4:]:
            row.update(status="invalid_asset", steps=0)
        result = decide(base[:8], candidate[:8])
        self.assertTrue(result["promoted"])
        self.assertEqual((result["scheduled"], result["excluded_invalid_pairs"], result["valid_pairs"]), (8, 4, 4))
        self.assertEqual((result["rescued"], result["retry_cases"]), (4, []))
        self.assertEqual(decide(base, candidate)["reason"], "infra_incomplete")
        for fields in (dict(group_id=""), dict(seed=5), dict(failures=["infra_error"])):
            result = decide(base[:8], candidate[:7] + [dict(candidate[7], **fields)])
            self.assertEqual((result["reason"], result["infra_error"]), ("infra_incomplete", 1))
        result = decide(base[:8], candidate[:8] + [candidate[7]])
        self.assertEqual((result["excluded_invalid_pairs"], result["infra_error"]), (3, 1))

    def test_one_sided_exact_tails_in_both_directions(self):
        for rescued, regressed, p in ((4, 0, .0625), (3, 0, .125), (6, 1, .0625), (7, 2, 46/512), (2, 2, 1.)):
            a = rows([0]*rescued + [1]*regressed)
            b = rows([1]*rescued + [0]*regressed)
            for result, verdict in ((decide(a, b), "promoted"), (decide(b, a), "rejected")):
                self.assertAlmostEqual(result["p_mcnemar"], p)
                self.assertAlmostEqual(result["p_cluster"], p)
                self.assertEqual(result["verdict"], verdict if p <= .1 else "inconclusive")

    def test_missing_infra_and_unusable_pairs_never_promote(self):
        base, candidate = rows([0]*10), rows([1]*10)
        candidate[0]["infra_error"] = True
        result = decide(base, candidate[:-1])
        self.assertEqual((result["verdict"], result["reason"]), ("inconclusive", "infra_incomplete"))
        self.assertEqual((result["scheduled"], result["valid_pairs"], result["infra_error"]), (10, 8, 2))
        self.assertEqual(result["candidate_successes"], 8)
        self.assertEqual([c["case_id"] for c in result["retry_cases"]], ["0", "9"])
        self.assertEqual(decide([], [])["reason"], "infra_incomplete")
        self.assertIsNone(decide([], [])["wilson_ci95_candidate"])
        duplicate = decide(base, rows([1]*10) + rows([1]))
        self.assertEqual((duplicate["scheduled"], duplicate["infra_error"]), (10, 1))
        self.assertFalse(duplicate["promoted"])

    def test_planner_abort_is_failure_and_vetoes_are_explicit(self):
        base, candidate = rows([0]*6), rows([1]*6)
        candidate[0].update(steps=0, termination_reason="give_up")
        result = decide(base, candidate)
        self.assertTrue(result["promoted"])
        self.assertEqual((result["lost"], result["valid_pairs"]), (1, 6))
        for name in ("policy_error", "isolation_violation"):
            result = decide(base, [*candidate, {name: True}])
            self.assertEqual((result["verdict"], result["reason"]), ("rejected", name))
        for tier in ("T0", "T1", "T3"):
            self.assertFalse(decide(base, [dict(r, tier=tier) for r in candidate])["promoted"])

    def test_small_gains_and_correlated_rescues_do_not_promote(self):
        self.assertEqual(decide(rows([0]), rows([1]))["verdict"], "inconclusive")
        base = [dict(r, hand=h) for r in rows([0]*3) for h in ("left", "right")]
        result = decide(base, [dict(r, success=True) for r in base])
        self.assertEqual((result["unique_groups"], result["valid_pairs"]), (3, 6))
        self.assertLess(result["p_mcnemar"], .1)
        self.assertEqual(result["p_cluster"], .125)
        self.assertEqual(result["p_val"], .125)
        self.assertEqual(result["verdict"], "inconclusive")
        base = [dict(r, group_id="common") for r in rows([0]*10)] + [dict(rows([0])[0], case_id="new")]
        result = decide(base, [dict(r, success=r["group_id"] == "common") for r in base])
        self.assertEqual(result["delta"], .5)

    def test_per_hand_and_critical_subtype_regression_and_negative_delta(self):
        for field, value in (("hand", "right"), ("subtype", "6A"), ("subtype", "6B"),
                             ("subtype", "box_standard"), ("subtype", "box_deep"),
                             ("subtype", "cabinet_standard"), ("subtype", "cabinet_clutter"),
                             ("subtype", "T5_tier_a"), ("subtype", "T5_tier_b")):
            base, candidate = rows([1]*4+[0]*20), rows([0]*4+[1]*20)
            for r in base[:4]+candidate[:4]:
                r[field] = value
            self.assertTrue(decide(base, candidate)["promoted"])
            self.assertEqual(decide(base, candidate, min_stratum_n=4)["reason"], "stratum_regression")
            for r in base[4:16] + candidate[4:16]:
                r[field] = value
            for r in candidate[4:16]:
                r["success"] = False
            self.assertEqual(decide(base, candidate)["reason"], "stratum_regression")
        result = decide(rows([1]*5), rows([0]*5), max_stratum_regression=1.)
        self.assertEqual((result["verdict"], result["reason"]), ("rejected", "paired_regression"))

    def test_robot_force_is_a_public_failure_bucket(self):
        candidate = rows([0, 0, 0])
        for row in candidate:
            row["failures"] = ["excessive_robot_force"]
        result = decide(rows([0, 0, 0]), candidate)
        self.assertEqual(coarse_dev_summary(result)["top_3_failures"], ["excessive_robot_force"])

    def test_rescue_fallback_seed_pairing_and_safe_summary(self):
        base = rows([0]*5+[1]*10+[0])
        for i, r in enumerate(base):
            r.pop("case_id")
            r.update(asset_id="private-id", seed=i, subtype="6A" if i < 5 else "6B")
        candidate = [dict(r, success=True) for r in base]
        candidate[-1].update(success=False, reason="private-id")
        result = decide(base, candidate[::-1], min_delta=.5, min_stratum_n=5)
        self.assertTrue(result["promoted"])
        self.assertEqual(result["worst_stratum_gain"], 1.)
        summary = coarse_dev_summary(result)
        self.assertEqual(set(summary), {"verdict", "promoted", "reason", "candidate_rate_rounded",
                                        "wilson_ci95_rounded", "delta_rounded", "top_3_failures"})
        self.assertNotIn("private", json.dumps(summary))

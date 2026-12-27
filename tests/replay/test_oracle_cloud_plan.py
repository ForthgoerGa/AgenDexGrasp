"""Use synthetic schedules to exercise fixed single-hand cloud evaluations."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import cap_sandbox_train
from dg_contracts import BoundaryViolationError
from eval_suite import episode_seeds
import oracle_cloud_plan as plan


def schedule(task="T3", split="train"):
    recipe = "t5-pair-v1" if task == "T5" else None
    seeds = episode_seeds(task, "full", 1000, 20, t5_recipe=recipe)
    rows = [dict(slot=i, seed=s, asset_id=f"synthetic-{i}", variant=plan.layout(task, s))
            for i, s in enumerate(seeds, 1)]
    return dict(task=task, hand="xhand", controller="candidate", split=split, profile=plan.PROFILES[task],
                policy_sha256="1" * 64, protocol_sha256=plan.PROTOCOL, sampler_sha256=plan.SAMPLER,
                screening_sha256="2" * 64, slots=rows)


def parse(doc, **kwargs):
    data = json.dumps(doc).encode()
    return plan.parse_plan(data, sha256(data).hexdigest(), **kwargs)


class CloudPlanTests(unittest.TestCase):
    def test_task_seeds_and_non_divisible_shards_cover_each_key_once(self):
        for task in plan.PROFILES:
            batch = parse(schedule(task))
            groups = [batch.partition(i, 37) for i in range(37)]
            ids = [batch.receipt(s) for shard in groups for s in shard]
            self.assertEqual((len(ids), len(set(ids))), (1000, 1000))
            self.assertEqual(sorted(s.slot for group in groups for s in group), list(range(1, 1001)))

    def test_split_is_explicit_and_keys_cannot_cross_splits(self):
        doc = schedule(split="sealed-test")
        for flag in (False, 1, "true"):
            with self.assertRaises(BoundaryViolationError):
                parse(doc, allow_sealed_test=flag)
        other = parse(doc, allow_sealed_test=True)
        train = parse(schedule())
        self.assertNotEqual(other.receipt(other.slots[0]), train.receipt(train.slots[0]))

    def test_scope_cannot_change_under_same_experiment(self):
        for key, value in (("profile", "cabinet-front-half-v1"), ("controller", "custom"),
                           ("policy_sha256", "0" * 64), ("task", "T6"), ("split", "test"),
                           ("hand", "both"), ("sampler_sha256", "b" * 64), ("protocol_sha256", "e" * 64)):
            with self.subTest(key=key), self.assertRaises(BoundaryViolationError):
                parse(schedule("T7_in_cabinet") | {key: value})

    def test_reject_missing_replayed_and_relabelled_slots(self):
        for change in (dict(slot=True), dict(seed=22), dict(variant="ultra"),
                       dict(asset_id=""), dict(success=True), dict(seed=False)):
            doc = schedule()
            doc["slots"][0].update(change)
            with self.subTest(change=change), self.assertRaises(BoundaryViolationError):
                parse(doc)
        doc["slots"].pop()
        with self.assertRaises(BoundaryViolationError):
            parse(doc)

    def test_reject_bad_digest_or_duplicate_fields_before_loading_any_catalog(self):
        data = json.dumps(schedule()).encode().replace(b'"hand":', b'"hand": "shadow", "hand":')
        for expected in ("1" * 64, sha256(data).hexdigest()):
            with self.assertRaises(BoundaryViolationError):
                plan.parse_plan(data, expected)

    def test_require_balanced_layout_even_with_distinct_valid_seeds(self):
        doc = schedule("T7_in_box")
        doc["slots"][0].update(seed=3005, variant="box_deep")
        with self.assertRaises(BoundaryViolationError):
            parse(doc)

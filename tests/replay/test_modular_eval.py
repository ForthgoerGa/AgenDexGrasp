import sys
import unittest
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import modular_eval as m


def fixture(task: str) -> tuple:
    arms = [f"arm{i}" for i in range(5)] + ["kuka"]
    adapters = [f"adapter{i}" for i in range(5)]
    hands = [f"hand{i}" for i in range(11)]

    def rigs(a, c, h):
        return ["__".join(x) for x in product(a, c, h)]

    train = rigs(arms, adapters, hands)
    one = rigs(arms, ["yaw_45deg"], hands)[::2][:27]
    two = rigs(arms, adapters, ["allegro_v4"])[:27]
    three = rigs(["xarm7"], adapters, hands)[:27]
    four = ["xarm7__yaw_45deg__allegro_v4"]
    split = dict(train=train, reserved=["kuka__yaw_45deg__allegro_v4"])
    split.update(zip(m.TIERS, (one, two, three, four)))
    screening = dict(train_verified=train[:270], train_box_verified=train[15:270],
                     unseen_tiers_verified=dict(zip(m.TIERS, (one[:20], two[:23], [], []))))
    roster = train[15:270] if task == "T7_in_box" else train[:270]
    frozen = m.Freeze(task, "a" * 64, "b" * 64, "c" * 64, "d" * 64,
                      m.digest(roster), m.digest(split), m.digest(screening))
    return frozen, split, screening, roster


def success(row: m.Episode) -> m.Attempt:
    return m.Attempt(row.key, 1, "ok", True, "a" * 64, "b" * 64, m.digest(row.index), row.bucket)


class ModularEvaluationTest(unittest.TestCase):
    def test_every_extension_has_the_same_scene_as_a_real_task_control(self):
        for task in m.TASKS:
            args = fixture(task)
            rows = m.schedule(*args)
            self.assertEqual(len({e.key for e in rows}), 1500)
            self.assertEqual(rows, m.schedule(*args))
            self.assertEqual(Counter(e.legacy_slot for e in rows[:1000]),
                             {"legacy_control": 500, m.TIERS[0]: 250, m.TIERS[1]: 250})
            self.assertEqual(sum(e.tier == m.OUTSIDE for e in rows), 30 if task == "T7_in_box" else 0)
            for k, size in ((2, 27), (3, 1)):
                group = [e for e in rows if e.tier == m.TIERS[k]]
                self.assertEqual(len({e.rig for e in group}), size)
                self.assertEqual(len({e.index for e in group}), 250)
                self.assertEqual(sorted(Counter(e.bucket for e in group).values()),
                                 [50, 100, 100] if task == "T5" else [125, 125])
                for e in group:
                    self.assertIn(rows[e.index].rig, args[-1])
                    self.assertEqual(rows[e.index].seed, e.seed)
            self.assertFalse(set(args[1]["reserved"]) & {e.rig for e in rows})

    def test_strict_box_schedule_fills_only_outside_slots_and_preserves_original_schedule(self):
        frozen, split, screening, roster = fixture("T7_in_box")
        before = m.schedule(frozen, split, screening, roster)
        strict = dict(screening, strict_box_seen=True)
        after = m.schedule(replace(frozen, screening_sha256=m.digest(strict)), split, strict, roster)
        self.assertEqual(len(set(r.key for r in after)), 1500)
        self.assertNotEqual(before[0].run, after[0].run)
        self.assertEqual(Counter(r.tier for r in after), {m.SEEN: 500, **{k: 250 for k in m.TIERS}})
        self.assertEqual(Counter(r.bucket for r in after if r.tier == m.SEEN),
                         {"box_standard": 250, "box_deep": 250})
        self.assertEqual(len({r.rig for r in after if r.tier == m.SEEN}), 250)
        for old, new in zip(before[:1000], after[:1000], strict=True):
            self.assertEqual((old.index, old.seed, old.bucket), (new.index, new.seed, new.bucket))
            if old.tier == m.OUTSIDE:
                self.assertIn(new.rig, roster)
            else:
                self.assertEqual((old.rig, old.tier), (new.rig, new.tier))
        for row in after[1000:]:
            self.assertEqual(after[row.index].tier, m.SEEN)
            self.assertEqual(after[row.index].seed, row.seed)
        self.assertEqual(m.schedule(frozen, split, screening, roster), before)
        other, *args = fixture("T6")
        with self.assertRaisesRegex(ValueError, "strict_box_seen"):
            m.schedule(other, args[0], dict(args[1], strict_box_seen=True), args[2])

    def test_refuses_component_drift_even_when_digests_are_refreshed(self):
        f, s, c, a = fixture("T7_in_box")
        with self.assertRaises(ValueError):
            m.schedule(f, s, c, c["train_verified"])
        s[m.TIERS[3]][0] = "other__yaw_45deg__allegro_v4"
        with self.assertRaisesRegex(ValueError, "component"):
            m.schedule(replace(f, split_sha256=m.digest(s)), s, c, a)

    def test_counts_retries_once_and_keeps_policy_failures_in_denominator(self):
        args = fixture("T6")
        rows = m.schedule(*args)
        a, b = map(success, rows[1000:1002])
        attempts = [replace(a, status="error", success=False), replace(a, number=2),
                    replace(b, status="policy_failure", success=False),
                    replace(success(rows[2]), status="invalid_asset", success=False)]
        attempts.extend(replace(success(rows[3]), status="timeout", success=False, number=i)
                        for i in range(1, 5))
        r = m.summarize(*args, attempts)
        self.assertFalse(r["complete"])
        self.assertEqual(len(r["pending"]), 1496)
        self.assertEqual(r["overall"]["attempts"], 8)
        self.assertEqual(r["overall"]["valid"], 2)
        self.assertEqual(r["overall"]["wins"], 1)
        self.assertEqual(r["overall"]["statuses"]["timeout"], 1)
        self.assertEqual(r["paired"][m.TIERS[2] + "_to_" + m.TIERS[3]]["paired"]["regressed"], 1)

    def test_rejects_bad_receipts_and_nonidentical_scenes(self):
        args = fixture("T3")
        a, b = map(success, m.schedule(*args)[1000:1002])
        for bad in (replace(b, scene_sha256="e" * 64), replace(b, bucket="wrong"),
                    replace(b, policy_sha256="f" * 64), replace(b, simulator_sha256="e" * 64),
                    replace(b, status="policy_failure"), replace(b, number=2), a,
                    replace(a, number=2), replace(b, key="alien")):
            with self.assertRaises(ValueError):
                m.summarize(*args, [a, bad])

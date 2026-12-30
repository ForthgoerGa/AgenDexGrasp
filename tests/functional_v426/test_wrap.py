"""Deterministic contract tests for v426. Tests need only NumPy and SciPy."""

from pathlib import Path
import sys
from types import SimpleNamespace
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "policies/functional_grasping/pure25"))
from v426.quality import evaluate, FLEX, DOF
from v426.staged import Staged, Motion, ease, floor_height
from v426 import search


def evidence(hand, steps=480, onset=276, *, preload=False):
    """Table, opposed hook, airborne contact, then one uninterrupted hold."""
    size = steps + 1
    contact = np.zeros((size, 5, 8))
    table = np.ones(size)
    table[onset:] = 0.0
    bottom = 0.14 * np.clip((np.arange(size) - onset + 2) / 70, 0.0, 1.0)
    contact[235:, 0, 0] = 8.0
    contact[235:, 0, 1] = -8.0
    contact[235:, 1, 0:2] = 5.0
    if preload:
        contact[235:, 2, 0:2] = 1.0
    contact[onset + 16 :, 2, 0:2] = 3.0
    q = np.zeros((size, DOF[hand]))
    group = 7 + np.array(FLEX[hand])
    q[235:, group[0]] = 0.60
    q[onset + 12 :, group[1]] = 0.16
    return [hand, contact, table, bottom, q, q[1:].copy(), dict(ok=True, tip_dominated=False)]


class QualityTests(unittest.TestCase):
    def test_true_sequence_all_hands_and_extended_hold(self):
        for h in FLEX:
            for n in (480, 690):
                with self.subTest(h=h, n=n):
                    result = evaluate(*evidence(h, n))
                    self.assertTrue(result["ok"])
                    self.assertEqual(result["off"], 276)
                    self.assertEqual(result["primary"], 1)
                    self.assertEqual(result["recruited"], [2])
                    self.assertEqual(result["assist"], [2])
                    self.assertEqual(result["fingers"], 2)

    def test_reinforcing_is_distinct_from_recruitment(self):
        r = evaluate(*evidence("Wuji", preload=True))
        self.assertTrue(r["ok"])
        self.assertEqual(r["assist"], [2])
        self.assertFalse(r["recruited"])

    def test_legacy_and_tip_dominance_cannot_be_overridden(self):
        for key, value in [("ok", False), ("tip_dominated", True)]:
            data = evidence("XHand")
            data[-1][key] = value
            self.assertFalse(evaluate(*data)["ok"])

    def test_table_contact_and_hook_required(self):
        for mode in ("no_table", "straight", "late", "lands_again"):
            with self.subTest(mode=mode):
                a = evidence("Shadow")
                if mode == "no_table":
                    a[2][:] = 0.0
                elif mode == "straight":
                    a[4][:] = 0.0
                elif mode == "late":
                    a[1][:287] = 0.0
                else:
                    a[2][410] = 1.0
                self.assertFalse(evaluate(*a)["checks"]["table_hook"])

    def test_upward_wrap_support(self):
        a = evidence("Wuji")
        a[4][:] = 0.0
        a[1][235:, 1, 7] = 0.60
        self.assertTrue(evaluate(*a)["ok"])

    def test_airborne_throw_rejected(self):
        a = evidence("Wuji")
        a[1][289:319] = 0.0
        result = evaluate(*a)
        self.assertTrue(result["checks"]["distributed"])
        self.assertFalse(result["checks"]["lift_support"])
        self.assertFalse(result["ok"])

    def test_brief_graze_and_insignificant_force_rejected(self):
        for mode in ("graze", "weak", "small_fraction", "unopposed"):
            a = evidence("XHand")
            if mode == "graze":
                a[1][400:, 2] = 0.0
            elif mode == "weak":
                a[1][300:, 2, 0:2] = 0.20
            elif mode == "small_fraction":
                a[1][300:, 2, 0:2] = 0.50
                a[1][300:, 1, 0:2] = 18.0
            else:
                a[1][368:, 0, 1] = 8.0
            self.assertFalse(evaluate(*a)["ok"], mode)

    def test_distinct_assist_and_measured_load_gain(self):
        for mode in ("only_primary", "no_gain", "command_only", "static"):
            a = evidence("Shadow", preload=True)
            if mode == "only_primary":
                a[5][280:, 7:] = a[5][270, 7:]
                a[5][280:, 8] += 0.2
                a[1][280:, 1, 0:2] = 6.0
            elif mode == "no_gain":
                a[1][235:, 2, 0:2] = 3.0
            elif mode == "command_only":
                a[1][300:, 2] = 0.0
            else:
                a[5][:] = a[5][-1]
            self.assertFalse(evaluate(*a)["checks"]["tighten"], mode)

    def test_incomplete_invalid_and_negative_evidence(self):
        for i in range(1, 6):
            data = evidence("XHand")
            data[i] = data[i][1:]
            with self.assertRaises(ValueError):
                evaluate(*data)
            data = evidence("XHand")
            data[i].flat[14] = np.nan
            with self.assertRaises(ValueError):
                evaluate(*data)
        data = evidence("Shadow")
        data[1][0, 0, 0] = -0.25
        with self.assertRaises(ValueError):
            evaluate(*data)


def body_for(hand, *, free=()):
    cmd = np.zeros((481, DOF[hand]))
    g = np.array(FLEX[hand])
    cmd[:, 7 + g[:, 0]] = [0.084, 0.036, 0.027, 0.011]
    thumb = np.setdiff1d(np.arange(DOF[hand] - 7), g.flatten())[:3]
    cmd[:, 7 + thumb] = 0.08
    limits = np.zeros((2, DOF[hand] - 7))
    limits[0], limits[1] = -0.22, 0.13
    c = SimpleNamespace(
        grip=265, start=191, high=355, free=free, hand=dict(thumb=thumb, flex=g, limits=limits)
    )
    return SimpleNamespace(cmd=cmd, c=c, step=lambda t, pc, env, q: cmd[t].copy())


def task(mode="wrap"):
    return dict(region="handle", mode=mode, frame=np.eye(3), interval=(0.0, 0.55))


PC = np.zeros((8192, 3))


class ControlTests(unittest.TestCase):
    def test_smoothstep_and_outliers(self):
        self.assertEqual([ease(x) for x in (-1.0, 0.0, 0.5, 1.0, 2.0)], [0.0, 0.0, 0.5, 1.0, 1.0])
        pc = PC.copy()
        pc[:8, 2] = -0.5
        self.assertEqual(floor_height(pc), 0.0)

    def test_no_airborne_trigger_from_timer_or_isolated_frames(self):
        for hand in FLEX:
            raw = body_for(hand)
            c = Staged(raw, hand, PC, task(), Motion(delay=0.07))
            q = np.zeros(DOF[hand])
            for t in range(1, 480):
                pc = PC + [0.0, 0.0, 0.020] if t in (202, 265, 266, 310) else PC
                out = c.step(t, pc, None, q)
            self.assertIsNone(c.onset)
            np.testing.assert_array_equal(out, raw.cmd[-1])

    def test_after_clearance_only_fingers_change(self):
        for hand in FLEX:
            raw = body_for(hand)
            prior = raw.cmd.copy()
            c = Staged(raw, hand, PC, task(), Motion(squeeze=0.25, curl=0.035, track=0.20))
            q = np.zeros(DOF[hand])
            for t in range(1, 480):
                out = c.step(t, PC if t < 281 else PC + [0.0, 0.0, 0.018], None, q)
                np.testing.assert_array_equal(out[:7], raw.cmd[t, :7])
                if t < 283:
                    np.testing.assert_array_equal(out, raw.cmd[t])
                self.assertTrue((out[7:] <= raw.c.hand["limits"][1]).all())
                self.assertTrue((out[7:] >= raw.c.hand["limits"][0]).all())
            self.assertEqual(c.onset, 283)
            self.assertGreater(np.linalg.norm(out[7:] - raw.cmd[-1, 7:]), 0.03)
            np.testing.assert_array_equal(prior, raw.cmd)

    def test_repeated_camera_frame_is_not_multiple_confirmations(self):
        raw = body_for("XHand")
        c = Staged(raw, "XHand", PC, task(), Motion())
        high = PC + [0.0, 0.0, 0.03]
        q = np.zeros(19)
        for t in range(190, 310):
            c.step(t, PC if t < 278 else high, None, q, fresh=t <= 278)
        self.assertEqual(c.clear, 1)
        self.assertIsNone(c.onset)
        c.step(310, high, None, q)
        self.assertIsNone(c.onset)
        c.step(311, high, None, q)
        self.assertEqual(c.onset, 311)

    def test_airborne_cloud_without_tracking_error_does_not_push(self):
        for hand in FLEX:
            raw = body_for(hand)
            c = Staged(
                raw,
                hand,
                PC,
                task(),
                Motion(squeeze=0.3, couple=0.4, track=0.23, stabilize=0.4, assist=0.04),
            )
            current = raw.cmd[0].copy()
            for t in range(190, 360):
                pc = PC if t < 278 else PC + [0.0, 0.0, 0.014]
                current = c.step(t, pc, None, current)
                np.testing.assert_array_equal(current, raw.cmd[t])
            self.assertIsNone(c.primary)
            self.assertFalse(c.preload.any() or c.latch.any() or c.fine.any())

    def test_blocked_companion_stops_at_feedback_limit(self):
        raw = body_for("XHand")
        c = Staged(raw, "XHand", PC, task(), Motion(track=0.23, target=0.035))
        c.onset = 265
        c.primary = 0
        c.prev = np.full(12, 0.118)
        for t in range(266, 317):
            c.support(t, np.zeros(12))
        np.testing.assert_array_equal(c.fine, np.zeros(12))
        for t in range(317, 327):
            c.support(t, c.prev)
        self.assertGreater(c.fine.sum(), 0.0)
        self.assertTrue((c.fine <= 0.23).all())
        self.assertEqual(c.fine[c.indices[0]].sum(), 0.0)

    def test_bottom_clearance_not_centroid_alone(self):
        raw = body_for("Wuji")
        c = Staged(raw, "Wuji", PC, task(), Motion())
        tilted = PC.copy()
        tilted[1000:, 2] = 0.035
        for t in range(190, 355):
            c.step(t, tilted, None, np.zeros(27))
        self.assertIsNone(c.onset)

    def test_frozen_hand_order(self):
        raw = body_for("Shadow")
        raw.c.hand["flex"] = raw.c.hand["flex"][::-1]
        with self.assertRaises(ValueError):
            Staged(raw, "Shadow", PC, task(), Motion())


class SearchTests(unittest.TestCase):
    def test_budget_with_skips_and_failed_load(self):
        class Backend:
            hand = "Shadow"
            score = None

            @contextmanager
            def stages(self, pc, task):
                yield (0, 1)

            def alternatives(self, pc, task, q, body):
                for i in range(40):
                    yield i % 4, body

        raw = body_for("Shadow")
        for cap in range(0, 33):
            with patch.object(search, "probe", return_value=({"ok": False}, None)) as fn:
                ctrl, item, tape = search.select(Backend(), raw, PC, task(), np.zeros(29), cap)
                self.assertEqual(fn.call_count, item["trials"])
                self.assertLessEqual(fn.call_count, cap)
                self.assertFalse(item["verified"])
                self.assertIs(ctrl, raw)
                self.assertIsNone(tape)

    def test_one_preview_does_not_certify(self):
        record = dict(
            ok=True,
            wrap=dict(ok=True),
            onset=280,
            right=13.0,
            left=13.0,
            free=14.0,
            drift_mm=1.0,
            turn_deg=1.0,
            load=dict(ok=True),
        )
        self.assertFalse(search.secure([record], task()))
        self.assertFalse(search.secure([record, dict(ok=False)], task()))
        self.assertFalse(search.secure([record, dict(record, onset=None)], task()))
        self.assertFalse(search.secure([record, dict(record, right=0.0)], task()))
        self.assertTrue(search.secure([record, record], task()))
        self.assertTrue(search.robust([record, record], task()))
        self.assertFalse(search.robust([record, dict(record, load=dict(ok=False))], task()))


if __name__ == "__main__":
    unittest.main()

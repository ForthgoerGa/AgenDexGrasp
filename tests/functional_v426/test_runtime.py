"""Exercise the planning adapter without starting Kit."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from test_wrap import PC, body_for, task
from v426 import research, search
from v426.runtime import Runtime


def good(primary=1, recruited=(2,), load=True):
    return dict(
        ok=True,
        onset=281,
        left=20.0,
        right=15.0,
        free=21.0,
        drift_mm=1.0,
        turn_deg=2.0,
        all_pad=0.6,
        all_tip=0.3,
        finger_pad=0.5,
        min_rise_mm=150.0,
        bottom_mm=151.0,
        load=dict(ok=load, drift_mm=1.0, turn_deg=2.0),
        wrap=dict(
            ok=True,
            primary=primary,
            recruited=list(recruited),
            fingers=3,
            measured_rad=[0.0, 0.28, 0.18, 0.0],
            hold_N=[12.0, 8.0, 3.0, 1.0, 0.0],
            duty=[1.0, 1.0, 0.7, 0.0],
            second_share=0.24,
            checks=dict(table_hook=True, distributed=True, tighten=True),
        ),
    )


class FakeRuntime:
    hand = "XHand"
    score = None

    @contextmanager
    def stages(self, pc, intent):
        yield 0, 1

    def backup(self, pc, intent, q):
        yield 800, None
        yield 801, body_for(self.hand)

    def alternatives(self, *args):
        return iter(())


class RuntimeTests(unittest.TestCase):
    def test_previews_must_agree_on_the_new_finger(self):
        a = good()
        b = good(recruited=(3,))
        self.assertTrue(search.joined([a, b]))
        self.assertFalse(search.sustained_new([a, b]))
        self.assertTrue(search.sustained_new([a, a]))
        b = good()
        b["wrap"]["measured_rad"][1] = 0.02
        self.assertFalse(search.sustained_new([a, b]))
        self.assertFalse(search.robust([a, good(load=False)], task()))

    def test_first_contact_needs_the_same_finger_in_each_model(self):
        a = good()
        b = good()
        self.assertFalse(search.common_fresh([a]))
        self.assertFalse(search.common_fresh([a, b]))
        a["fingers"] = {"first_contact": [2, 3]}
        b["fingers"] = {"first_contact": [4]}
        self.assertFalse(search.common_fresh([a, b]))
        b["fingers"]["first_contact"] = [2]
        self.assertTrue(search.common_fresh([a, b]))

    def test_disturbance_must_pass_on_both_reconstructions(self):
        light, heavy = good(), good(load=False)
        with patch.object(search, "probe", side_effect=[(light, ("light",)), (heavy, None)]):
            ctrl, plan, _ = search.select(FakeRuntime(), body_for("XHand"), PC, task(), np.zeros(19), 2)
        self.assertIsNotNone(ctrl)
        self.assertTrue(plan["verified"])
        self.assertFalse(plan["load_verified"])
        self.assertFalse(plan["low_motion"])
        self.assertEqual(plan["trials"], 2)

    def test_motion_filter_rejects_small_contacts_or_rotation(self):
        a = good()
        self.assertTrue(search.low_motion([a, a]))
        self.assertFalse(search.low_motion([a, dict(a, all_pad=0.15)]))
        self.assertFalse(search.low_motion([a, dict(a, load=dict(a["load"], turn_deg=4.5))]))
        self.assertFalse(search.low_motion([a, dict(a, load=dict(a["load"], drift_mm=3.0))]))

    def test_closing_hand_does_not_release_leading_digit(self):
        log = [dict(preview=[good(), good()])]
        m = search.handover("Wuji", task(), log)
        self.assertEqual(m.finger, 1)
        for trial in log[0]["preview"]:
            trial["wrap"]["hold_N"] = [15.0, 6.0, 3.0, 4.0, 7.0]
        p = search.handover("Wuji", task("pinch"), log)
        self.assertEqual(p.finger, 1)

    def test_no_parent_requires_two_qualified_previews(self):
        q = np.zeros(19)
        for ok in (True, False):
            responses = [(good(), ("light",)), (good() if ok else {"ok": False}, None)]
            with patch.object(search, "probe", side_effect=responses):
                ctrl, plan, tape = search.select(FakeRuntime(), None, PC, task(), q, 2)
            self.assertEqual(plan["trials"], 2)
            self.assertEqual(ctrl is not None, ok)
            self.assertEqual(plan["verified"], ok)
            self.assertEqual(tape is not None, ok)
            if ok:
                self.assertEqual(plan["source"], "backup_801")
                self.assertTrue(plan["load_verified"])
                self.assertIsNone(ctrl.onset)
            else:
                self.assertEqual(plan["profile"], "no_plan")

    def test_original_seated_without_proposal_is_untouched(self):
        rt = Runtime.__new__(Runtime)
        rt.planner = None
        seated = SimpleNamespace(c="unchanged")
        module = SimpleNamespace(choices=lambda pc, t, q, raw: raw)
        with patch.dict(sys.modules, first418=module):
            updated = rt.alternatives(PC, task(), np.zeros(19), seated)
        self.assertIsNot(updated, seated)
        self.assertIsNone(updated.proposal)
        self.assertFalse(hasattr(seated, "proposal"))
        self.assertEqual(updated.c, seated.c)

    def test_resolution_and_resource_cleanup(self):
        module = SimpleNamespace(reconstruct=MagicMock(), apply_mass=MagicMock())
        pl = SimpleNamespace(h="Wuji", reconstruct=MagicMock())
        with patch.dict(sys.modules, {"v424.shape": module}):
            for level, bins in ((413, 13), (414, 16), (415, 9)):
                rt = Runtime(pl, selection=dict(needed=level))
                self.assertEqual(rt.light_bins, bins)
                switched = Runtime(pl, selection=dict(needed=level, extension=dict(changed=True)))
                self.assertEqual(switched.light_bins, 13)
            first = MagicMock()
            with patch.object(rt, "stage", side_effect=[first, RuntimeError("incomplete")]):
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    with rt.stages(PC, task()):
                        self.fail("incomplete proxies")
            first.close.assert_called_once_with()

    def test_parent_and_retry_budgets_include_changed_trace(self):
        backbone = MagicMock()
        fake = SimpleNamespace(light_bins=13)
        raw = object()
        for retry, allocated in ((True, 50), (False, 104)):
            for used in (0, 11, allocated - 3, allocated):
                sel = dict(trials={"413": 37, "414": used}, extension=dict(trials=2, changed=True))
                with (
                    patch.dict(sys.modules, boost423=SimpleNamespace(choose=backbone)),
                    patch.object(research, "Runtime", return_value=fake),
                    patch.object(research, "select", return_value=(raw, dict(trials=0), "new")) as choose,
                ):
                    ctrl, info, tape = research.choose(
                        PC, task(), np.zeros(19), retry, limit=35, cached=(raw, sel, "old")
                    )
                self.assertIs(ctrl, raw)
                self.assertEqual(tape, "new")
                self.assertEqual(
                    choose.call_args.args[-1], max(0, min(14 if retry else 35, allocated - used - 3))
                )
                self.assertNotIn("wrap", sel)
                self.assertEqual(info["wrap"]["budget"], max(0, allocated - used - 3))
        backbone.assert_not_called()


if __name__ == "__main__":
    unittest.main()

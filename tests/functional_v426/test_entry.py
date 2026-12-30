"""The public wrapper shares v424 budgets, but can abstain on unverified plans."""

import sys
import types
from unittest import TestCase
from unittest.mock import patch, MagicMock
import numpy as np
from test_wrap import task, PC
from v426 import Planner, search, runtime


class EntryTests(TestCase):
    def setUp(self):
        self.planner = Planner.__new__(Planner)
        self.planner.budget = 108
        self.planner.policy = MagicMock()
        self.planner.policy.task.return_value = task()

        class Controller:
            def __init__(self, ctrl, task):
                self.body = ctrl

            def step(self, t, points, environment, q):
                return self.body.cmd[t].copy()

        modules = {
            "v424": types.SimpleNamespace(Controller=Controller),
            "v424.search": types.SimpleNamespace(digest=lambda t: "replacement"),
            "v424.grounding": types.SimpleNamespace(observation=lambda p: p),
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self, verified=True, load=True, joined=True, calls=93, parent=True, **options):
        previous = types.SimpleNamespace(body=object()) if parent else None
        self.planner.policy.choose.return_value = (
            previous,
            dict(calls=calls, selection=dict(trials={"413": 34})),
        )
        ctrl = object()
        plan = dict(
            verified=verified, load_verified=load, same_new_finger=joined, source="backup_801", trials=2
        )
        with (
            patch.object(runtime, "Runtime", return_value=types.SimpleNamespace(light_bins=13)),
            patch.object(search, "select", return_value=(ctrl, plan, ["replacement"])) as fn,
        ):
            candidate, info = self.planner.choose(PC, None, np.zeros(27), **options)
        self.assertEqual(fn.call_args.args[-1], min(108 - calls, 36, 104 - (calls - 34)))
        self.assertEqual(info["calls"], calls + 2)
        self.assertEqual(info["preview_sha256"], "replacement")
        self.assertEqual(info["version"], 426)
        if not parent:
            self.assertEqual(info["selection"]["selected"], "backup_801")
        return candidate, info

    def test_public_controller_does_not_recount_a_stale_frame(self):
        import v424
        from v426 import _feedback_controller
        from v426.staged import Staged, Motion
        from test_wrap import body_for

        body = body_for("XHand")
        staged = Staged(body, "XHand", PC, task(), Motion())
        wrapper = _feedback_controller(v424.Controller, staged, task())
        wrapper.dof = 19
        q = np.zeros(19)
        for i in range(300):
            wrapper.step(i, PC if i < 278 else PC + [0, 0, 0.02], None, q, fresh_cloud=i <= 278)
        self.assertIsNone(staged.onset)
        self.assertEqual(staged.clear, 1)
        with self.assertRaisesRegex(ValueError, "boolean"):
            wrapper.step(300, PC, None, q, fresh_cloud=1)
        with self.assertRaisesRegex(ValueError, "joint"):
            wrapper.step(300, PC, None, q[:-1])
        with self.assertRaisesRegex(ValueError, "cloud"):
            wrapper.step(300, None, None, q)

    def test_withhold_unverified(self):
        self.assertIsNotNone(self.plan(verified=False, load=False)[0])
        self.assertIsNone(self.plan(verified=False, require_verified=True)[0])
        self.assertEqual(self.plan(load=False, require_verified=True)[1]["withheld"], "unverified_load")
        self.assertIsNotNone(self.plan(joined=False, require_verified=True)[0])
        self.assertIsNone(self.plan(joined=False, require_new_finger=True)[0])
        self.assertIsNone(self.plan(load=False, require_new_finger=True)[0])
        self.assertIsNotNone(self.plan(parent=False, require_new_finger=True)[0])

    def test_reject_wrong_budget_or_non_boolean(self):
        for opts in (
            {"budget": 109},
            {"budget": True},
            {"require_verified": 1},
            {"require_new_finger": "yes"},
        ):
            with self.assertRaises(ValueError):
                self.planner.choose(PC, None, np.zeros(27), **opts)
        self.planner.policy.choose.assert_not_called()


class CriteriaTests(TestCase):
    def test_verification_order(self):
        from v426 import withhold

        start = dict(verified=True, load_verified=True, same_new_finger=True)
        self.assertIsNone(withhold(start, require_new_finger=True))
        self.assertEqual(withhold(start, require_first_contact=True), "prior_contact")
        self.assertEqual(withhold(start, require_low_motion=True), "motion_or_load_margin")
        full = dict(start, first_contact_both=True, low_motion=True)
        self.assertIsNone(withhold(full, require_first_contact=True, require_low_motion=True))
        self.assertEqual(
            withhold(dict(full, same_new_finger=1), require_first_contact=True), "no_common_new_finger"
        )
        self.assertEqual(
            withhold(dict(full, load_verified=False), require_low_motion=True), "unverified_load"
        )
        self.assertIsNone(withhold({}, require_verified=False))
        with self.assertRaises(ValueError):
            withhold(full, require_low_motion=1)

    def test_an_approved_plan_can_still_fail(self):
        from v426 import passed

        wrap = dict(ok=True, recruited=[2])
        history = dict(visible=[2], first_contact=[])
        self.assertTrue(passed(wrap, history, require_new_finger=True))
        self.assertFalse(passed(wrap, history, require_first_contact=True))
        self.assertFalse(passed(wrap, dict(history, first_contact=[3]), require_first_contact=True))
        self.assertTrue(passed(wrap, dict(history, first_contact=[2]), require_first_contact=True))
        self.assertFalse(passed(dict(wrap, ok=False), history))
        self.assertFalse(passed(dict(wrap, recruited=[]), history, require_new_finger=True))

from __future__ import annotations

import concurrent.futures
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from eval_progress import Closure, Ledger, consume, identity


class EvalProgressTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "queue.sqlite"
        self.clock = 1000
        self.version = {"source_rev": "release", "profile": "general"}
        self.plan = {"one": ["a", "b"], "two": ["c"]}
        self.queue = self.open()

    def open(self, tasks=None, limit=4):
        return Ledger(self.path, batch="batch", compatibility=self.version, tasks=tasks or self.plan,
                      max_attempts=limit, clock=lambda: self.clock)

    def add(self, name, width=4, register=True):
        if register:
            for i in range(width):
                self.queue.ready(name, i, self.version)

    def test_concurrent_claims_freeze_each_task_before_execution(self):
        self.add("p", 8)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            claims = [c for c in pool.map(lambda i: self.queue.claim("p", i), range(8)) if c]
        self.assertEqual(sorted(c.item for c in claims), ["a", "b", "c"])
        self.assertEqual(self.queue.remaining(), 0)
        a, b, c = sorted(claims, key=lambda x: x.item)
        self.queue.complete(a.token, "eligible", identity(a.token))
        self.assertIsNone(self.queue.claim("p", a.lane))
        self.queue.complete(c.token, "eligible", identity(c.token))
        execute = self.queue.claim("p", a.lane)
        self.assertEqual((execute.phase, execute.item), ("execute", "c"))
        self.queue.complete(b.token, "excluded", identity(b.token))
        self.assertIsNone(self.queue.claim("p", a.lane))
        self.assertEqual(self.queue.claim("p", b.lane).item, "a")

    def test_plan_and_worker_identity_survive_restart(self):
        self.add("p", register=False)
        with self.assertRaises(ValueError):
            self.queue.ready("p", 0, {"source_rev": "release", "profile": "other"})
        self.assertIsNone(self.queue.claim("p", 0))
        self.queue.ready("p", 0, self.version)
        with self.assertRaises(ValueError):
            self.queue.ready("p", 0, self.version)
        c = self.queue.claim("p", 0)
        other = self.open()
        self.assertEqual(other.outstanding(), [c])
        self.assertIsNone(other.claim("p", 0))
        for tasks in ({"one": ["b", "a"], "two": ["c"]}, {"two": ["c"], "one": ["a", "b"]}):
            with self.assertRaises(ValueError):
                self.open(tasks)
        with self.assertRaises(ValueError):
            self.open(limit=9)

    def test_late_receipt_precedes_retry_and_duplicated_import_is_idempotent(self):
        self.add("p", 1)
        c = self.queue.claim("p", 0)
        self.clock += 60
        expired = self.queue.expire(idle_s=5, measure_s=60, execute_s=120)
        self.assertEqual(expired, [("p", 0)])
        self.assertEqual(self.queue.remaining(), 2)
        self.assertEqual(self.queue.drain("p"), 1)
        self.assertIsNone(self.queue.claim("p", 0))
        receipt = identity(c.token)
        closed = Closure("p", 0, True, True, {c.token: receipt}, identity("inventory"))
        with self.assertRaises(ValueError):
            self.queue.reconcile(closed)
        with self.assertRaises(ValueError):
            self.queue.complete(c.token, "loss", receipt)
        self.queue.complete(c.token, "eligible", receipt)
        self.queue.complete(c.token, "eligible", receipt)
        with self.assertRaises(ValueError):
            self.queue.complete(c.token, "excluded", receipt)
        self.queue.reconcile(closed)
        self.assertEqual(self.queue.report()["recovered"], 1)
        self.assertEqual(self.queue.report()["lanes"], [])

    def test_no_evidence_no_retry_then_recover_same_slot_without_stale_overwrite(self):
        for i in range(1, 5):
            job = f"p{i}"
            self.add(job, 1)
            c = self.queue.claim(job, 0)
            self.assertEqual((c.number, c.item), (i, "a"))
            self.queue.quarantine(job, 0)
            with self.assertRaises(ValueError):
                self.queue.reconcile(Closure(job, 0, True, False, {}, identity("still live")))
            self.queue.reconcile(Closure(job, 0, True, True, {}, identity(job)), timeout=True)
            with self.assertRaises(ValueError):
                self.queue.complete(c.token, "eligible", identity("late"))
        self.add("new", 2)
        self.assertEqual(self.queue.claim("new", 0).item, "b")
        self.assertEqual(self.queue.claim("new", 1).item, "c")
        self.assertEqual(self.queue.report()["timeout_rate"], 1)
        self.assertIn(dict(task="one", state="missing_measure", n=1), self.queue.report()["tasks"])

    def test_one_consumer_per_lane_and_terminal_failure_is_a_real_receipt(self):
        self.add("p", 1, register=False)
        stop = threading.Event()
        seen = []

        def run(c):
            seen.append(c.phase)
            if c.phase == "execute":
                stop.set()
                return "loss", identity(c.token)
            return ("eligible" if c.item == "a" else "excluded"), identity(c.token)

        consume(self.queue, "p", 0, lambda: self.version, run, stop)
        self.assertEqual(seen, ["measure", "measure", "execute"])
        self.clock += 119
        report = self.queue.report()
        self.assertEqual((report["valid_per_min"], report["producing_lanes"], report["geometry"]), (0.5, 1, 2))
        self.clock += 1
        self.assertEqual(self.queue.report()["valid"], 0)

    def test_transport_error_holds_attempt_and_partial_drain_preserves_sibling(self):
        self.add("p", 2, register=False)
        with self.assertRaises(TimeoutError):
            consume(self.queue, "p", 0, lambda: self.version, Mock(side_effect=TimeoutError()), threading.Event())
        self.queue.ready("p", 1, self.version)
        self.assertEqual(self.queue.claim("p", 1).item, "b")
        self.assertEqual(self.queue.drain("p"), 2)
        with self.assertRaises(ValueError):
            self.queue.ready("p", 2, self.version)
        for c in self.queue.outstanding():
            self.queue.complete(c.token, "eligible", identity(c.token))
        self.assertIsNone(self.queue.claim("p", 1))

    def test_duplicate_evidence_cannot_consume_another_slot(self):
        self.add("p", 2)
        a, b = (self.queue.claim("p", i) for i in range(2))
        self.queue.complete(a.token, "excluded", identity(a.token))
        with self.assertRaises(sqlite3.IntegrityError):
            self.queue.complete(b.token, "eligible", identity(a.token))
        self.assertEqual(self.queue.outstanding(), [b])

    def test_idle_lane_expires_without_releasing_busy_sibling(self):
        self.add("p", 2)
        c = self.queue.claim("p", 1)
        self.clock += 10
        self.assertEqual(self.queue.expire(idle_s=5, measure_s=30, execute_s=60), [("p", 0)])
        self.assertEqual(self.queue.outstanding(), [c])
        self.assertEqual(self.queue.drain("p"), 1)
        self.clock += 21
        self.assertEqual(self.queue.expire(idle_s=5, measure_s=30, execute_s=60), [("p", 1)])
        self.assertEqual(self.queue.outstanding(), [c])

import json
import sqlite3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from experiments.cap_runtime.incidents import (
        IncidentStore, classify_severity, compute_fingerprint, sanitize_untrusted,
    )
finally:
    sys.path.pop(0)


class IncidentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "private" / "incidents.sqlite"
        self.store = IncidentStore(self.path)
        self.addCleanup(self.store.close)

    def test_wal_storm_preserves_all_298_occurrences(self):
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        for i in range(298):
            category = ("reset", "submit", "telemetry")[i % 3] if i < 288 else "other"
            self.store.report(category=category, title=f"case {i}", detail=f"record {i}",
                              call_site="shared" if i < 288 else f"site_{i}", now=i,
                              provenance={"seed": i, "round": i, "host": f"node-{i}"})
        tickets = self.store.list_tickets()
        self.assertEqual(len(tickets), 13)
        self.assertEqual(sorted(t["occurrence_count"] for t in tickets), [1] * 10 + [96] * 3)
        self.assertEqual(self.store.stats()["occurrences"], 298)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("SELECT count(*) FROM occurrences").fetchone()[0], 298)
        db.close()

    def test_normalized_fingerprints_and_priority_order(self):
        fields = dict(tool="dev_reset", error_class="", call_site="a", failure_stage="before", protocol_rev="r1")
        key = compute_fingerprint(category="  MCP_BUG ", **fields)
        self.assertRegex(key, "^[a-f0-9]{24}$")
        self.assertEqual(key, compute_fingerprint(category="mcp_bug", **fields))
        for field in fields:
            self.assertNotEqual(key, compute_fingerprint(category="mcp_bug", **{**fields, field: "different"}))
        for expected, values in (
            ("P0", ("isolation", "split", "judge", "protocol", "BoundaryViolationError")),
            ("P1", ("reset", "submit", "lease", "TimeoutError", "disconnect", "RuntimeError", "FileExistsError")),
            ("P2", ("unit", "telemetry", "diagnostic", "missing_observation", "mcp_bug")),
            ("P3", ("feature_request", "other")),
        ):
            for value in values:
                with self.subTest(value=value):
                    self.assertEqual(classify_severity(category="other", error_class=value, failure_stage=""), expected)
        self.assertEqual(classify_severity(category="reset", error_class="Timeout", failure_stage="judge"), "P0")

    def test_resolved_stale_report_and_recurrence_after_deployment(self):
        def report(rev, now):
            return self.store.report(category="reset", title="example", detail="example",
                                     provenance={"mcp_rev": rev}, now=now)

        ticket_id = report("r1", 0)["ticket_id"]
        self.store.resolve(ticket_id, fixed_in_rev="r2", summary="fix", now=1)
        stale = report("r1", 2)
        self.assertEqual((stale["status"], stale["fixed_in_rev"], stale["reopened"]), ("resolved", "r2", False))
        self.assertTrue(report("r2", 3)["reopened"])
        self.assertEqual(report("r2", 4)["status"], "reopened")
        self.assertEqual([e["event_type"] for e in self.store.poll_outbox()],
                         ["ticket_triggered", "ticket_resolved", "ticket_reopened"])
        self.store.resolve(ticket_id, fixed_in_rev="r3")
        for rev in ("r2", "r3", "r4"):
            self.store.publish_notice(mcp_rev=rev, sim_rev="")
        self.assertFalse(report("r2", 5)["reopened"])
        self.assertTrue(report("r4", 6)["reopened"])
        self.assertEqual(self.store.list_tickets(status="reopened")[0]["reopened_count"], 2)

    def test_outbox_thresholds_ack_and_persistence(self):
        for category in ("feature_request", "mcp_bug", "timeout", "isolation"):
            for i in range(4):
                self.store.report(category=category, title="case", detail=str(i))
        events = self.store.poll_outbox()
        self.assertEqual([e["payload"]["severity"] for e in events], ["P2", "P1", "P0"])
        self.store.ack_outbox(events[1]["seq"])
        second = IncidentStore(self.path)
        self.addCleanup(second.close)
        self.assertEqual(second.poll_outbox(events[0]["seq"], limit=1), [events[2]])

    def test_coalesced_notices_keep_cursor_per_session(self):
        seq = self.store.publish_notice(mcp_rev="v1", sim_rev="a", resolved_tickets=["a"], changes=["x"],
                                        refresh_tools=True)
        latest = self.store.publish_notice(mcp_rev="v2", sim_rev="b", resolved_tickets=["a", "b"], changes=["y"])
        self.assertEqual(self.store.next_notice_for("first", 0),
                         dict(seq=latest, mcp_rev="v2", sim_rev="b", resolved_tickets=["a", "b"],
                              changes=["x", "y"], refresh_tools=True))
        self.assertFalse(self.store.next_notice_for("second", seq)["refresh_tools"])
        self.assertIsNone(self.store.next_notice_for("first", latest))

    def test_bad_provenance_rolls_back_ticket_and_outbox(self):
        with self.assertRaises(ValueError):
            self.store.report(category="reset", title="oops", detail="oops", provenance={"x": float("nan")})
        self.assertEqual(self.store.stats(), dict(tickets=0, occurrences=0, pending_outbox=0))

    def test_scrubs_credentials_and_controls_before_storage(self):
        private = [".".join(map(str, ip)) for ip in ((10, 0, 1, 2), (172, 31, 1, 2), (192, 168, 2, 3))]
        private.extend([".".join(map(str, (100, i, 1, 2))) for i in (64, 127)])
        private.extend(["fc00::1", "FDFF::2", "fe80::1", "febf::2", "/" + "Users/sample/file"])
        path = "/" + "home/" + "sample/path"
        text = ('KEY=hidden {"token":"hidden value"} Bearer hidden api_key=hidden password=hidden '
                + " ".join(private) + " " + path + " 127.0.0.1\t\n a\x00b")
        clean = sanitize_untrusted(text)
        self.assertTrue(clean.endswith("127.0.0.1 ab"))
        self.assertEqual(sanitize_untrusted("abcdef", max_chars=3), "abc")
        ticket = self.store.report(category="submit", title=text, detail=text,
                                   provenance={"nested": [{"access_token": "hidden", "context": text}]})
        stored, rows = self.store.triage_context(ticket["ticket_id"])
        for value in ["hidden", "value", *private, path]:
            self.assertNotIn(value, json.dumps([stored, rows]))

    def test_threaded_reports_across_connections_do_not_lose_increments(self):
        other = IncidentStore(self.path)
        self.addCleanup(other.close)

        def report(i):
            return (self.store, other)[i % 2].report(category="reset", title="t", detail=str(i))["occurrence_count"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(pool.map(report, range(120)))
        self.assertEqual(sorted(counts), list(range(1, 121)))
        self.assertEqual(other.stats(), dict(tickets=1, occurrences=120, pending_outbox=1))

import hashlib
import json
import sqlite3
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "tabletop"))
import rig_catalog as catalog
import test_arm_intake as intake


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RigCatalogTest(unittest.TestCase):
    def setUp(self):
        stage = intake.CandidateArmTest()
        stage.setUp()
        self.addCleanup(stage.doCleanups)
        self.report = stage.stage(("straight_0deg", "ability"), stage.pair)
        self.root = stage.folder
        self.candidate = stage.dest
        self.item = self.report["outcomes"][1]
        self.rig = self.item["key"]
        self.db = self.root / "catalog.sqlite"
        self.deployment = catalog.Deployment("pilot", self.report["baseline_manifest_sha256"], "a"*64, "b"*64)
        self.catalog = catalog.Catalog(self.db, self.deployment)
        self.empty = self.catalog.pin()

    def evidence(self, task="T3", version=1):
        checks = {name: dict(passed=True, samples=2, report_sha256=sha(f"{name}-{version}".encode()))
                  for name in ("geometry", "physics", "force")}
        return dict(schema=1, rig=self.rig, deployment=asdict(self.deployment), task=task,
                    candidate_sha256=sha((self.candidate / "candidate.json").read_bytes()),
                    urdfs=self.item["urdfs"].copy(), sides=["right", "left"] if task == "T6" else ["right"],
                    checks=checks)

    def publish(self, evidence, task="T3", expected=None):
        raw = json.dumps(evidence).encode()
        path = self.root / sha(raw)
        path.write_bytes(raw)
        return self.catalog.publish(self.candidate, self.rig, task, path, approved_sha256=sha(raw),
                                    expected_head=expected or self.catalog.pin())

    def test_only_qualified_task_activates_and_old_job_keeps_original_bytes(self):
        first = self.publish(self.evidence())
        job = self.catalog.load(first, self.rig, "T3")
        with self.assertRaises(ValueError):
            self.catalog.load(first, self.rig, "T6")
        second = self.publish(self.evidence("T6"), "T6")
        self.assertNotEqual(first, second)
        self.assertEqual(self.catalog.load(second, self.rig, "T6").files, job.files)
        (self.candidate / "candidate.json").unlink()
        (self.candidate / (self.rig + "_right.urdf")).write_bytes(b"changed")
        reopened = catalog.Catalog(self.db, self.deployment)
        self.assertEqual(reopened.load(first, self.rig, "T3"), job)
        job.materialize(self.root / "private")
        for name, data in job.files:
            self.assertEqual((self.root / "private" / name).read_bytes(), data)
        self.assertEqual(reopened.rollback(second), first)
        self.assertEqual(reopened.pin(), first)
        self.assertEqual(reopened.load(second, self.rig, "T6").files, job.files)

    def test_static_and_cross_bound_evidence_rejected_without_losing_good_task(self):
        good = self.publish(self.evidence())
        for change in (lambda x: x["checks"].pop("force"),
                       lambda x: x["checks"]["physics"].update(passed=False),
                       lambda x: x["checks"]["geometry"].update(samples=0),
                       lambda x: x["deployment"].update(simulator_sha256="c"*64),
                       lambda x: x.update(sides=["right"]), lambda x: x.update(task="T3"),
                       lambda x: x.update(rig="other"), lambda x: x.update(candidate_sha256="0"*64),
                       lambda x: x["urdfs"].update({self.rig + "_left.urdf": "0"*64})):
            evidence = self.evidence("T6")
            change(evidence)
            with self.assertRaises(ValueError):
                self.publish(evidence, "T6")
        with self.assertRaises(ValueError):
            self.publish(self.report, "T6")
        with self.assertRaises(ValueError):
            self.catalog.publish(self.candidate, self.rig, "T6", self.candidate / "candidate.json",
                                 approved_sha256="0"*64, expected_head=good)
        with self.assertRaises(ValueError):
            self.catalog.publish(self.candidate, self.rig, "T3", self.root / sha(json.dumps(self.evidence()).encode()),
                                 approved_sha256=None, expected_head=good)
        self.assertEqual(self.catalog.pin(), good)
        self.assertTrue(self.catalog.load(good, self.rig, "T3").files)
        other = catalog.Catalog(self.db, replace(self.deployment, name="second"))
        with self.assertRaises(ValueError):
            other.load(good, self.rig, "T3")

    def test_corrupt_content_isolated_and_rollback_works_even_with_damaged_head(self):
        first = self.publish(self.evidence())
        second = self.publish(self.evidence("T6"), "T6")
        bad = self.catalog.load(second, self.rig, "T6").evidence_sha256
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE content SET data=? WHERE digest IN (?, ?)", (b"broken", bad, second))
        with self.assertRaises(ValueError):
            self.catalog.pin()
        self.assertEqual(self.catalog.rollback(second), first)
        self.assertEqual(self.catalog.pin(), first)

    def test_corrupt_evidence_does_not_disable_another_task(self):
        self.publish(self.evidence())
        pin = self.publish(self.evidence("T6"), "T6")
        bad = self.catalog.load(pin, self.rig, "T6").evidence_sha256
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE content SET data=? WHERE digest=?", (b"broken", bad))
        with self.assertRaises(ValueError):
            self.catalog.load(pin, self.rig, "T6")
        self.assertTrue(self.catalog.load(pin, self.rig, "T3").files)

    def test_failed_transaction_rolls_back_new_content_and_preserves_pointer(self):
        first = self.publish(self.evidence())
        with closing(sqlite3.connect(self.db)) as db, db:
            count = db.execute("SELECT count(*) FROM content").fetchone()
            db.execute("CREATE TRIGGER reject BEFORE UPDATE ON heads BEGIN SELECT RAISE(ABORT,'fault'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.publish(self.evidence("T6"), "T6")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM content").fetchone(), count)
            db.execute("DROP TRIGGER reject")
        self.assertEqual(self.catalog.pin(), first)
        self.assertEqual(self.catalog.rollback(first), self.empty)

    def test_concurrent_publication_has_one_winner_and_no_partial_reads(self):
        first = self.publish(self.evidence())
        barrier = Barrier(6)

        def writer(version):
            barrier.wait(timeout=10)
            try:
                return self.publish(self.evidence(version=version), expected=first)
            except ValueError as exc:
                self.assertIn("stale publication", str(exc))
                return None

        def reader():
            barrier.wait(timeout=10)
            return {self.catalog.load(self.catalog.pin(), self.rig, "T3").manifest_sha256 for _ in range(10)}

        with ThreadPoolExecutor(max_workers=6) as pool:
            writers = [pool.submit(writer, n) for n in (2, 3)]
            readers = [pool.submit(reader) for _ in range(4)]
            winners = [f.result() for f in writers if f.result()]
            self.assertEqual(winners, [self.catalog.pin()])
            for future in readers:
                self.assertLessEqual(future.result(), {first, winners[0]})
        self.assertEqual(self.catalog.rollback(winners[0]), first)

    def test_tampered_or_linked_model_rejected_and_extra_code_ignored(self):
        evidence = self.evidence()
        (self.candidate / "plugin.py").write_text("raise RuntimeError()")
        pin = self.publish(evidence)
        self.assertNotIn("plugin.py", dict(self.catalog.load(pin, self.rig, "T3").files))
        target = self.candidate / (self.rig + "_left.urdf")
        backup = target.rename(self.root / "outside")
        target.symlink_to(backup)
        with self.assertRaises(ValueError):
            self.publish(evidence)
        target.unlink()
        target.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.publish(evidence)
        self.assertEqual(self.catalog.pin(), pin)

"""Track preordered validation slots and reconcile independent Isaac receipts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS plan (singleton INTEGER PRIMARY KEY CHECK(singleton=1), digest TEXT);
CREATE TABLE IF NOT EXISTS slots (
    position INTEGER PRIMARY KEY, task TEXT NOT NULL, item TEXT UNIQUE NOT NULL,
    state TEXT NOT NULL DEFAULT 'measure', attempts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS drained (job TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS lanes (
    job TEXT NOT NULL, lane INTEGER NOT NULL, state TEXT NOT NULL, seen REAL NOT NULL, closure TEXT,
    PRIMARY KEY(job,lane)
);
CREATE TABLE IF NOT EXISTS attempts (
    token TEXT PRIMARY KEY, position INTEGER REFERENCES slots, phase TEXT NOT NULL, number INTEGER NOT NULL,
    job TEXT NOT NULL, lane INTEGER NOT NULL, started REAL NOT NULL, closed REAL,
    outcome TEXT, proof TEXT, interrupted INTEGER NOT NULL DEFAULT 0,
    UNIQUE(position,phase,number), FOREIGN KEY(job,lane) REFERENCES lanes
);
CREATE UNIQUE INDEX IF NOT EXISTS one_attempt ON attempts(position) WHERE closed IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS one_owner ON attempts(job,lane) WHERE closed IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS one_receipt ON attempts(proof) WHERE outcome IN
    ('eligible','excluded','win','loss');
"""


def identity(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Claim:
    token: str
    task: str
    item: str
    phase: str
    number: int
    job: str
    lane: int


@dataclass(frozen=True)
class Closure:
    """Facts checked by the trusted controller after fencing the original process."""

    job: str
    lane: int
    controller_released: bool
    process_exited: bool
    receipts: Mapping[str, str]
    evidence: str


def require(value: object, message: str) -> None:
    if not value:
        raise ValueError(message)


def check_digest(value: str) -> None:
    require(isinstance(value, str) and len(value) == 64 and
            all(x in '0123456789abcdef' for x in value), "Expected a SHA-256 evidence digest")


class Ledger:
    """One private SQLite database per immutable plan. All times are Unix seconds."""

    def __init__(self, path: Path, *, batch: str, compatibility: dict, tasks: dict[str, list[str]],
                 max_attempts: int = 4, clock: Callable[[], float] = time.time):
        require(bool(batch and tasks and compatibility.get("source_rev")), "Incomplete batch identity")
        require(type(max_attempts) is int and max_attempts > 0, "Invalid retry budget")
        require(all(name and isinstance(items, list) and items and
                    all(isinstance(item, str) and item for item in items)
                    for name, items in tasks.items()), "Empty task or slot")
        self.path, self.clock, self.limit = path.absolute(), clock, max_attempts
        self.compatibility = json.loads(json.dumps(compatibility, allow_nan=False))
        ordered = [(name, item) for name, items in tasks.items() for item in items]
        self.digest = identity([batch, compatibility, ordered, max_attempts])
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        require(path.stat().st_mode & 0o077 == 0, "Use a private controller database")
        with closing(sqlite3.connect(path, timeout=30)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM plan").fetchone():
                db.execute("INSERT INTO plan VALUES(1,?)", (self.digest,))
                db.executemany("INSERT INTO slots(position,task,item) VALUES(?,?,?)",
                               ((i, *row) for i, row in enumerate(ordered)))
            require(db.execute("SELECT digest FROM plan").fetchone()[0] == self.digest, "Plan drift")
            stored = db.execute("SELECT task,item FROM slots ORDER BY position")
            require([tuple(row) for row in stored] == ordered, "Changed slot order")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def remaining(self) -> int:
        """Slots that can be claimed now, excluding open attempts and unfinished screens."""
        with self.transaction() as db:
            row = db.execute("""SELECT COUNT(*) FROM slots s WHERE state IN ('measure','execute')
                AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.position=s.position AND a.closed IS NULL)""")
            return row.fetchone()[0]

    def outstanding(self) -> list[Claim]:
        with self.transaction() as db:
            return [Claim(**dict(r)) for r in db.execute("""SELECT token,task,item,phase,number,job,lane
                FROM attempts a JOIN slots s USING(position) WHERE closed IS NULL ORDER BY position""")]

    def ready(self, job: str, lane: int, observed: dict) -> None:
        """Register a fresh bridge once, after the operator's authenticated handshake."""
        require(job and type(lane) is int and lane >= 0, "Invalid bridge identity")
        require(all(k in observed and observed[k] == v for k, v in self.compatibility.items()),
                "Bridge attestation mismatch")
        with self.transaction() as db:
            require(not db.execute("SELECT 1 FROM drained WHERE job=?", (job,)).fetchone(), "Job draining")
            changed = db.execute("INSERT OR IGNORE INTO lanes(job,lane,state,seen) VALUES(?,?,'ready',?)",
                                 (job, lane, self.clock()))
            require(changed.rowcount == 1, "Lane already registered or retired")

    def accepting(self, job: str, lane: int) -> bool:
        with self.transaction() as db:
            return bool(db.execute("""SELECT 1 FROM lanes WHERE job=? AND lane=? AND state='ready'
                AND EXISTS (SELECT 1 FROM slots WHERE state IN ('measure','execute'))""",
                                   (job, lane)).fetchone())

    def claim(self, job: str, lane: int) -> Claim | None:
        """Only a registered idle controller can take the next slot in plan order."""
        with self.transaction() as db:
            now = self.clock()
            changed = db.execute("""UPDATE lanes SET seen=? WHERE job=? AND lane=? AND state='ready'
                AND NOT EXISTS(SELECT 1 FROM attempts WHERE job=? AND lane=? AND closed IS NULL)""",
                                 (now, job, lane, job, lane))
            if not changed.rowcount:
                return None
            slot = db.execute("""SELECT * FROM slots WHERE state IN ('measure','execute')
                AND NOT EXISTS(SELECT 1 FROM attempts a WHERE a.position=slots.position AND closed IS NULL)
                ORDER BY position LIMIT 1""").fetchone()
            if slot is None:
                return None
            token = secrets.token_hex(16)
            number = slot["attempts"] + 1
            db.execute("INSERT INTO attempts(token,position,phase,number,job,lane,started) VALUES(?,?,?,?,?,?,?)",
                       (token, slot["position"], slot["state"], number, job, lane, now))
            db.execute("UPDATE slots SET attempts=? WHERE position=?", (number, slot["position"]))
            return Claim(token, slot["task"], slot["item"], slot["state"], number, job, lane)

    @staticmethod
    def _advance(db: sqlite3.Connection, task: str) -> None:
        db.execute("""UPDATE slots SET state='execute',attempts=0 WHERE task=? AND state='eligible'
            AND NOT EXISTS(SELECT 1 FROM slots WHERE task=? AND state IN ('measure','missing_measure'))""",
                   (task, task))

    def complete(self, token: str, outcome: str, receipt: str) -> None:
        """Import a verified, attempt-bound receipt, including after transport loss."""
        check_digest(receipt)
        with self.transaction() as db:
            a = db.execute("SELECT * FROM attempts WHERE token=?", (token,)).fetchone()
            require(a, "Unknown attempt")
            allowed = ("eligible", "excluded") if a["phase"] == "measure" else ("win", "loss")
            require(outcome in allowed, "Wrong phase")
            if a["closed"] is not None:
                require((a["outcome"], a["proof"]) == (outcome, receipt), "Conflicting late receipt")
                return
            now = self.clock()
            db.execute("UPDATE attempts SET closed=?,outcome=?,proof=? WHERE token=?",
                       (now, outcome, receipt, token))
            db.execute("UPDATE slots SET state=? WHERE position=?", (outcome, a["position"]))
            db.execute("UPDATE lanes SET seen=? WHERE job=? AND lane=?", (now, a["job"], a["lane"]))
            if a["phase"] == "measure":
                task = db.execute("SELECT task FROM slots WHERE position=?", (a["position"],)).fetchone()[0]
                self._advance(db, task)

    def quarantine(self, job: str, lane: int) -> None:
        with self.transaction() as db:
            db.execute("UPDATE lanes SET state='stale' WHERE job=? AND lane=? AND state!='closed'", (job, lane))
            db.execute("UPDATE attempts SET interrupted=1 WHERE job=? AND lane=? AND closed IS NULL",
                       (job, lane))

    def expire(self, *, idle_s: float, measure_s: float, execute_s: float) -> list[tuple[str, int]]:
        """A local timeout stops admission but never authorizes another execution."""
        limits = dict(ready=idle_s, measure=measure_s, execute=execute_s)
        require(all(math.isfinite(x) and x > 0 for x in limits.values()), "Invalid timeout")
        with self.transaction() as db:
            now = self.clock()
            stale = [(row["job"], row["lane"]) for row in db.execute("""
                SELECT l.job,l.lane,COALESCE(a.phase,l.state) AS activity,COALESCE(a.started,l.seen) AS since
                FROM lanes l LEFT JOIN attempts a ON l.job=a.job AND l.lane=a.lane AND a.closed IS NULL
                WHERE l.state='ready' OR (l.state='draining' AND a.token IS NOT NULL)""") if now - row["since"] >= limits[row["activity"]]]
            db.executemany("UPDATE lanes SET state='stale' WHERE job=? AND lane=?", stale)
            db.executemany("UPDATE attempts SET interrupted=1 WHERE job=? AND lane=? AND closed IS NULL", stale)
            return stale

    def reconcile(self, closure: Closure, *, timeout: bool = False) -> None:
        """Call after importing all recovered valid receipts for this lane."""
        check_digest(closure.evidence)
        require(closure.controller_released is True and closure.process_exited is True, "Still live")
        key = (closure.job, closure.lane)
        with self.transaction() as db:
            actual = dict(db.execute("""SELECT token,proof FROM attempts WHERE job=? AND lane=?
                AND outcome IN ('eligible','excluded','win','loss')""", key))
            require(actual == closure.receipts, "Unreconciled receipt inventory")
            changed = db.execute("UPDATE lanes SET state='closed',closure=? WHERE job=? AND lane=? AND state='stale'",
                                 (closure.evidence, *key))
            require(changed.rowcount == 1, "Quarantine before reconciliation")
            a = db.execute("SELECT * FROM attempts WHERE job=? AND lane=? AND closed IS NULL", key).fetchone()
            if a:
                db.execute("UPDATE attempts SET closed=?,outcome=?,proof=? WHERE token=?",
                           (self.clock(), "timeout" if timeout else "no_receipt", closure.evidence, a["token"]))
                if a["number"] >= self.limit:
                    db.execute("UPDATE slots SET state=? WHERE position=?",
                               ("missing_" + a["phase"], a["position"]))

    def drain(self, job: str) -> int:
        """Stop new claims. Leave each in-flight attempt with its original owner."""
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO drained VALUES(?)", (job,))
            db.execute("UPDATE lanes SET state='draining' WHERE job=? AND state='ready'", (job,))
            return db.execute("SELECT COUNT(*) FROM attempts WHERE job=? AND closed IS NULL", (job,)).fetchone()[0]

    def report(self, seconds: int = 120) -> dict:
        require(type(seconds) is int and seconds > 0, "Invalid window")
        with self.transaction() as db:
            now = self.clock()
            lanes = list(db.execute("""SELECT l.job,l.lane,
                CASE WHEN l.state='stale' THEN 'stale' WHEN a.token IS NOT NULL THEN a.phase
                     ELSE l.state END AS activity
                FROM lanes l
                LEFT JOIN attempts a ON a.job=l.job AND a.lane=l.lane AND a.closed IS NULL
                WHERE l.state!='closed'"""))
            rows = list(db.execute("""SELECT job,lane,COUNT(*) AS attempts,
                SUM(outcome IN ('win','loss')) AS valid, SUM(outcome IN ('eligible','excluded')) AS geometry,
                SUM(outcome='timeout') AS timeouts, SUM(outcome='no_receipt') AS absent,
                SUM(interrupted AND outcome IN ('win','loss','eligible','excluded')) AS recovered
                FROM attempts WHERE closed>? AND closed<=? GROUP BY job,lane""", (now - seconds, now)))
            totals = {k: sum(row[k] for row in rows)
                      for k in ("attempts", "valid", "geometry", "timeouts", "absent", "recovered")}
            tasks = [dict(row) for row in db.execute("SELECT task,state,COUNT(*) AS n FROM slots GROUP BY task,state")]
            return dict(as_of=now, seconds=seconds, **totals, tasks=tasks,
                        lanes=list(map(dict, lanes)), receipts=list(map(dict, rows)),
                        producing_lanes=sum(row["valid"] > 0 for row in rows),
                        producing_jobs=len({row["job"] for row in rows if row["valid"]}),
                        valid_per_min=60 * totals["valid"] / seconds,
                        timeout_rate=totals["timeouts"] / totals["attempts"] if totals["attempts"] else None)


def consume(queue: Ledger, job: str, lane: int, handshake: Callable[[], dict],
            execute: Callable[[Claim], tuple[str, str]], stop: threading.Event,
            *, idle_s: float = 1) -> None:
    """Use one authenticated persistent bridge. The operator verifies and persists each receipt."""
    require(idle_s > 0, "Invalid idle wait")
    queue.ready(job, lane, handshake())
    try:
        while not stop.is_set():
            attempt = queue.claim(job, lane)
            if attempt is None:
                if not queue.accepting(job, lane):
                    return
                stop.wait(idle_s)
                continue
            outcome, proof = execute(attempt)
            queue.complete(attempt.token, outcome, proof)
    finally:
        queue.quarantine(job, lane)

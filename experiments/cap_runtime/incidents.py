"""Durable, deduplicated development incidents and deployment notices."""

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets(
    ticket_id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE NOT NULL, severity TEXT NOT NULL,
    status TEXT NOT NULL, category TEXT NOT NULL, tool TEXT NOT NULL, error_class TEXT NOT NULL,
    failure_stage TEXT NOT NULL, protocol_rev TEXT NOT NULL, call_site TEXT NOT NULL,
    title_sanitized TEXT NOT NULL, occurrence_count INTEGER NOT NULL, first_seen_ts REAL NOT NULL,
    last_seen_ts REAL NOT NULL, fixed_in_rev TEXT, assigned_to TEXT,
    reopened_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS occurrences(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
    ts REAL NOT NULL, provenance_json TEXT NOT NULL, detail_sanitized TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_ticket ON occurrences(ticket_id, id);
CREATE TABLE IF NOT EXISTS outbox(
    seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, event_type TEXT NOT NULL,
    ticket_id TEXT NOT NULL, payload_json TEXT NOT NULL, consumed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pending ON outbox(seq) WHERE consumed=0;
CREATE TABLE IF NOT EXISTS runtime_notices(
    seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, mcp_rev TEXT NOT NULL,
    sim_rev TEXT NOT NULL, payload_json TEXT NOT NULL
);
"""

_CREDENTIAL = re.compile(r"token|secret|passw(?:or)?d|key|auth|credential", re.I)
_ASSIGNMENT = re.compile(
    rf"""(?<![\w-])["']?(?=[\w-]*(?:{_CREDENTIAL.pattern}))[\w-]+["']?\s*[:=]\s*"""
    r"""(?:"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|[^\s,;}\]]+)""", re.I
)
_PRIVATE_IP = re.compile(r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|"
                         r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|169\.254|127\.\d{1,3})(?:\.\d{1,3}){2}(?!\d)")
_TAG = re.compile(r"<\s*/?\s*UNTRUSTED_POLICY_BUG_REPORT_DATA\s*>", re.I)


def sanitize_untrusted(text: str, *, max_chars: int = 400) -> str:
    text = "".join(c for c in text if c.isspace() or not unicodedata.category(c).startswith("C"))
    text = " ".join(text.split())
    text = _TAG.sub("[report delimiter]", text)
    text = re.sub(r"(?i)\bBearer\s+[^\s,;'\"}]+", "<redacted>", text)
    text = _ASSIGNMENT.sub("<redacted>", text)
    text = re.sub(r"(?i)\b(?:token|api[_-]?key|password|secret)\s+\S+|\bsk-[\w-]+", "<redacted>", text)
    text = _PRIVATE_IP.sub(lambda m: m[0] if m[0] == "127.0.0.1" else "<private-ip>", text)
    text = re.sub(r"(?i)\b(?:f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:.]+(?:%[\w.-]+)?", "<private-ip>", text)
    text = re.sub(r"""/(?:home|Users)/[^/\s'"]+(?:/[^\s'"]*)?""", "<path>", text)
    return text[:max(0, max_chars)]


def compute_fingerprint(*, category: str, tool: str, error_class: str, call_site: str,
                        failure_stage: str, protocol_rev: str) -> str:
    fields = (category, tool, error_class, call_site, failure_stage, protocol_rev)
    normalized = [" ".join(field.lower().split()) for field in fields]
    return hashlib.sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()[:24]


def classify_severity(*, category: str, error_class: str, failure_stage: str) -> str:
    value = " ".join((category, error_class, failure_stage)).lower()
    if re.search("isolation|split|judge|protocol|boundary", value):
        return "P0"
    if re.search(r"reset|submit|(?<!re)lease|time[ _-]?out|disconnect|runtime|file[ _-]?exists", value):
        return "P1"
    if re.search(r"unit|telemetry|diagnostic|missing[ _-]?observation|mcp[ _-]?bug", value):
        return "P2"
    return "P3"


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {sanitize_untrusted(str(k)): "<redacted>" if _CREDENTIAL.search(str(k)) else _clean(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return sanitize_untrusted(value) if isinstance(value, str) else value


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class IncidentStore:
    def __init__(self, db_path: Path | str):
        path = Path(db_path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.executescript("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; "
                                   "PRAGMA synchronous=NORMAL;" + _SCHEMA)
        except sqlite3.Error:
            self.close()
            raise

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield self._db

    def _ticket(self, ticket_id: str) -> dict[str, Any]:
        row = self._db.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
        if row is None:
            raise KeyError(ticket_id)
        return dict(row)

    def _emit(self, event: str, ticket: Mapping[str, Any], ts: float, **extra: Any) -> None:
        payload = {key: ticket[key] for key in ("severity", "status", "occurrence_count", "fixed_in_rev")}
        self._db.execute("INSERT INTO outbox(ts,event_type,ticket_id,payload_json) VALUES(?,?,?,?)",
                         (ts, event, ticket["ticket_id"], _json({**payload, **extra})))

    def _recurs(self, old: sqlite3.Row, rev: str, ts: float) -> bool:
        if old["status"] not in ("resolved", "closed"):
            return False
        fixed = old["fixed_in_rev"]
        if not fixed:
            previous = self._db.execute("SELECT provenance_json FROM occurrences WHERE ticket_id=? "
                                        "ORDER BY id DESC LIMIT 1", (old["ticket_id"],)).fetchone()
            return ts > old["last_seen_ts"] or bool(rev and rev != json.loads(previous[0]).get("mcp_rev"))
        if rev == fixed:
            return True
        deployed = self._db.execute("SELECT MIN(seq) FROM runtime_notices WHERE mcp_rev=?", (fixed,)).fetchone()[0]
        if deployed is None:
            return False
        if not rev:
            return ts > old["last_seen_ts"]
        return self._db.execute("SELECT 1 FROM runtime_notices WHERE seq>? AND mcp_rev=? LIMIT 1",
                                (deployed, rev)).fetchone() is not None

    def report(self, *, category: str, title: str, detail: str, tool: str = "", error_class: str = "",
               failure_stage: str = "", call_site: str = "", protocol_rev: str = "",
               provenance: Mapping[str, Any] | None = None, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        fields = dict(category=category, tool=tool, error_class=error_class, failure_stage=failure_stage,
                      protocol_rev=protocol_rev, call_site=call_site)
        fingerprint = compute_fingerprint(**fields)
        ticket_id = "INC-" + fingerprint
        severity = classify_severity(category=category, error_class=error_class, failure_stage=failure_stage)
        source = _clean(provenance or {})
        with self._write() as db:
            old = db.execute("SELECT * FROM tickets WHERE fingerprint=?", (fingerprint,)).fetchone()
            reopened = old is not None and self._recurs(old, source.get("mcp_rev", ""), ts)
            if old is None:
                db.execute("INSERT INTO tickets(ticket_id,fingerprint,severity,status,category,tool,error_class,"
                           "failure_stage,protocol_rev,call_site,title_sanitized,occurrence_count,first_seen_ts,"
                           "last_seen_ts) VALUES(?,?,?,'open',?,?,?,?,?,?,?,1,?,?)",
                           (ticket_id, fingerprint, severity, *map(sanitize_untrusted, fields.values()),
                            sanitize_untrusted(title), ts, ts))
            else:
                ticket_id = old["ticket_id"]
                db.execute("UPDATE tickets SET occurrence_count=occurrence_count+1,last_seen_ts=max(last_seen_ts,?),"
                           "status=?,reopened_count=reopened_count+? WHERE ticket_id=?",
                           (ts, "reopened" if reopened else old["status"], int(reopened), ticket_id))
            db.execute("INSERT INTO occurrences(ticket_id,fingerprint,ts,provenance_json,detail_sanitized) "
                       "VALUES(?,?,?,?,?)", (ticket_id, fingerprint, ts, _json(source), sanitize_untrusted(detail)))
            ticket = self._ticket(ticket_id)
            count = ticket["occurrence_count"]
            if reopened:
                self._emit("ticket_reopened", ticket, ts)
            elif ticket["status"] not in ("resolved", "closed") and (
                (severity in ("P0", "P1") and count == 1) or (severity == "P2" and count == 2)
            ):
                self._emit("ticket_triggered", ticket, ts)
            return dict(ticket_id=ticket_id, fingerprint=fingerprint, severity=severity, status=ticket["status"],
                        fixed_in_rev=ticket["fixed_in_rev"], occurrence_count=count, reopened=reopened)

    def resolve(self, ticket_id: str, *, fixed_in_rev: str, summary: str = "",
                now: float | None = None) -> dict[str, Any]:
        with self._write() as db:
            db.execute("UPDATE tickets SET status='resolved',fixed_in_rev=? WHERE ticket_id=?",
                       (sanitize_untrusted(fixed_in_rev), ticket_id))
            ticket = self._ticket(ticket_id)
            self._emit("ticket_resolved", ticket, time.time() if now is None else now,
                       summary=sanitize_untrusted(summary))
            return ticket

    def mark_needs_operator(self, ticket_id: str, *, reason: str) -> dict[str, Any]:
        with self._write() as db:
            db.execute("UPDATE tickets SET status='needs_operator_approval' WHERE ticket_id=?", (ticket_id,))
            ticket = self._ticket(ticket_id)
            self._emit("needs_operator_approval", ticket, time.time(), reason=sanitize_untrusted(reason))
            return ticket

    def queue_triage(self, ticket_id: str) -> dict[str, Any]:
        with self._write() as db:
            db.execute("UPDATE tickets SET status='queued_triage' WHERE ticket_id=? "
                       "AND status IN ('open','reopened') AND severity IN ('P1','P2')", (ticket_id,))
            return self._ticket(ticket_id)

    def triage_context(self, ticket_id: str, limit: int = 3) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        with self._lock:
            ticket = self._ticket(ticket_id)
            rows = self._db.execute("SELECT * FROM occurrences WHERE ticket_id=? ORDER BY id DESC LIMIT ?",
                                    (ticket_id, max(0, limit)))
            return ticket, [dict(row) for row in rows]

    def poll_outbox(self, after_seq: int = 0, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM outbox WHERE consumed=0 AND seq>? ORDER BY seq LIMIT ?",
                                    (after_seq, max(0, limit)))
            return [dict(row, payload=json.loads(row["payload_json"])) for row in rows]

    def latest_outbox_seq(self) -> int:
        with self._lock:
            return self._db.execute("SELECT coalesce(max(seq),0) FROM outbox").fetchone()[0]

    def ack_outbox(self, seq: int) -> None:
        with self._write() as db:
            db.execute("UPDATE outbox SET consumed=1 WHERE seq=?", (seq,))

    def publish_notice(self, *, mcp_rev: str, sim_rev: str, resolved_tickets: Sequence[str] = (),
                       changes: Sequence[str] = (), refresh_tools: bool = False) -> int:
        payload = _clean(dict(resolved_tickets=resolved_tickets, changes=changes, refresh_tools=refresh_tools))
        with self._write() as db:
            cursor = db.execute("INSERT INTO runtime_notices(ts,mcp_rev,sim_rev,payload_json) VALUES(?,?,?,?)",
                                (time.time(), sanitize_untrusted(mcp_rev), sanitize_untrusted(sim_rev), _json(payload)))
            return int(cursor.lastrowid)

    def next_notice_for(self, session_id: str, last_seen_seq: int) -> dict[str, Any] | None:
        """The session owns its cursor so reconnects can replay unobserved notices."""
        resolved: dict[str, None] = {}
        changes: dict[str, None] = {}
        refresh = False
        latest = None
        with self._lock:
            for row in self._db.execute("SELECT * FROM runtime_notices WHERE seq>? ORDER BY seq", (last_seen_seq,)):
                latest = row
                payload = json.loads(row["payload_json"])
                resolved.update(dict.fromkeys(payload["resolved_tickets"]))
                changes.update(dict.fromkeys(payload["changes"]))
                refresh |= payload["refresh_tools"]
        if latest is None:
            return None
        return dict(seq=latest["seq"], mcp_rev=latest["mcp_rev"], sim_rev=latest["sim_rev"],
                    resolved_tickets=list(resolved), changes=list(changes), refresh_tools=refresh)

    def list_tickets(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM tickets WHERE (? IS NULL OR status=?) "
                                    "ORDER BY last_seen_ts DESC,ticket_id LIMIT ?", (status, status, max(0, limit)))
            return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            counts = self._db.execute("SELECT count(*),coalesce(sum(occurrence_count),0),"
                                      "(SELECT count(*) FROM outbox WHERE consumed=0) FROM tickets").fetchone()
            return dict(tickets=counts[0], occurrences=counts[1], pending_outbox=counts[2])

    def close(self) -> None:
        with self._lock:
            self._db.close()

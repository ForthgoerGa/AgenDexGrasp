"""Private fleet router. Episode ownership is bound to a single bridge TCP stream."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import secrets
import signal
import socket
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cap_runtime.rpc_pool import Frame, PrivateServer, TERMINAL, encode_frame, open_state_db, read_frame
else:
    from .cap_runtime.rpc_pool import Frame, PrivateServer, TERMINAL, encode_frame, open_state_db, read_frame

PRIORITIES = {"interactive": 4, "dev_replay": 4, "confirmation": 3, "broad": 1, "render": 0}
ROLES = {"train", "sealed", "modular"}


def error(message: str, **fields: Any) -> Frame:
    return dict(ok=False, error=message, **fields)


def _is_backend_slot_dead(reply: Frame) -> bool:
    return not reply.get("ok", True) and any(
        marker in str(reply.get("error", "")) for marker in ("disconnected during ", "batch backend is closed"))


def duration(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid duration")
    return min(300.0, value)


class Backend:
    def __init__(self, spec: Frame, expected: Frame):
        self.id = spec["id"]
        self.host = spec["gpu_host"]
        self.address = (spec["host"], int(spec["port"]))
        self.role = spec["role_tag"]
        self.hands = spec.get("hands") or []
        if self.role not in ROLES or not isinstance(self.hands, list):
            raise ValueError("invalid capabilities")
        if "token_path" in spec:
            path = Path(spec["token_path"])
            if path.is_symlink() or not path.is_file():
                raise ValueError("invalid token file")
            self.token = path.read_text().strip()
        else:
            self.token = spec["token"]
        if not self.token.isascii() or len(self.token) < 16:
            raise ValueError("invalid backend token")
        self.signature = (deepcopy(spec), self.token, deepcopy(expected))
        self.expected = expected
        self.info: Frame = {}
        self.reason = ""
        self.retired = self.draining = self.in_use = False
        self.failures: deque[float] = deque()
        self.retry_at = 0.0
        self.socket_lock = threading.Lock()
        self.sock: socket.socket | None = None
        self.reader = None

    @property
    def state(self) -> str:
        if self.draining:
            return "draining"
        if self.reason:
            return "quarantined"
        if self.retry_at:
            return "breaker_open"
        return "busy" if self.in_use else "ready"

    def close(self) -> None:
        with self.socket_lock:
            sock, reader = self.sock, self.reader
            self.sock = self.reader = None
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if reader:
            reader.close()

    def call(self, payload: Frame, timeout_s: float) -> Frame:
        data = encode_frame(dict(payload, token=self.token))
        try:
            with self.socket_lock:
                if self.sock is None:
                    if payload["op"] != "hello_v2":
                        raise OSError("lost connection")
                    self.sock = socket.create_connection(self.address, timeout_s)
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    self.reader = self.sock.makefile("rb")
                sock, reader = self.sock, self.reader
            sock.settimeout(timeout_s)
            sock.sendall(data)
            reply = read_frame(reader)
            if type(reply.get("ok")) is not bool:
                raise OSError("invalid bridge response")
            return reply
        except (OSError, ValueError) as exc:
            self.close()
            raise OSError("bridge connection lost") from exc

    def probe(self, timeout_s: float) -> bool:
        self.info = self.call(dict(op="hello_v2"), timeout_s)
        if not self.info["ok"]:
            self.reason = "hello_v2 rejected"
        else:
            self.reason = next((f"{k} mismatch" for k, v in self.expected.items()
                                if k not in self.info or self.info[k] != v), "")
        if self.reason:
            self.close()
        return not self.reason


@dataclass
class Job:
    request: Frame
    seq: int
    row: Frame
    tried: list[Backend] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)
    abandoned: bool = False

    def matches(self, b: Backend) -> bool:
        hand = self.request.get("hand")
        return (b.role == self.request["role"]
                and (not hand or not b.hands or hand in b.hands))


@dataclass
class Lease:
    backend: Backend
    recipe: Frame
    public: Frame
    interval_s: float
    active: bool
    episode: str | None = None
    interactive: bool = False
    next_at: float = 0.0
    lock: Any = field(default_factory=threading.Lock)


class FleetRouter:
    def __init__(self, socket_path: str | Path, config: str | Path | Frame, *,
                 allowed_uid: int | None = None, expected_compat: Frame | None = None,
                 state_db: str | Path | None = None, drain_timeout_s: float = 30,
                 cooldown_s: float = 30, max_attempts: int = 3, timeout_s: float = 360.0,
                 max_results: int = 1024, allowed_roles: Collection[str] | None = None,
                 preflight_timeout_s: float = 2.0):
        self.allowed_roles = frozenset(("train", "modular") if allowed_roles is None else allowed_roles)
        if (not self.allowed_roles or not self.allowed_roles <= ROLES
                or "sealed" in self.allowed_roles and len(self.allowed_roles) != 1):
            raise ValueError("invalid role combination")
        if any(not math.isfinite(t) or t <= 0 for t in (timeout_s, preflight_timeout_s)):
            raise ValueError("invalid timeout")
        self.preflight_timeout_s = preflight_timeout_s
        self.config = config
        self.expected = expected_compat
        self.drain_timeout_s = drain_timeout_s
        self.cooldown_s = cooldown_s
        self.max_attempts = max_attempts
        self.timeout_s = timeout_s
        self.limit = max(1, max_results)
        self.cv = threading.Condition()
        self.reload_lock = threading.Lock()
        self.stopping = False
        self.backends: list[Backend] = []
        self.pending: list[Job] = []
        self.jobs: dict[str, Job] = {}
        self.history: OrderedDict[str, Frame] = OrderedDict()
        self.leases: dict[str, Lease] = {}
        self.lost: OrderedDict[str, tuple[str, Frame]] = OrderedDict()
        self.inflight = Counter()
        self.turn: dict[str, int] = {}
        self.seq = self.total = self.failovers = 0
        self.db = open_state_db(state_db) if state_db else None
        if self.db:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS ops(id TEXT PRIMARY KEY,state TEXT,body TEXT)")
            states = ",".join("?" for _ in TERMINAL)
            for (body,) in self.db.execute(f"SELECT body FROM ops WHERE state NOT IN ({states})",
                                           tuple(TERMINAL)).fetchall():
                row = json.loads(body)
                state = "RECONCILE_REQUIRED" if row["state"] == "RUNNING" else "INFRA_RETRYABLE"
                self._store(dict(row, state=state, result=error("router_restarted")))
        self.reload()
        self.server = PrivateServer(socket_path, self.dispatch, allowed_uid, timeout=timeout_s)

    def reload(self) -> Frame:
        with self.reload_lock:
            cfg = self.config if isinstance(self.config, dict) else json.loads(Path(self.config).read_text())
            expected = cfg.get("expected_compat", {})
            if not isinstance(expected, dict):
                raise ValueError("invalid expected_compat")
            expected = {**expected, **(self.expected or {})}
            if any(spec["role_tag"] not in self.allowed_roles for spec in cfg["backends"]):
                raise ValueError("backend outside allowed roles")
            new = [Backend(spec, expected) for spec in cfg["backends"]]
            if len({b.id for b in new}) != len(new) or len({b.address for b in new}) != len(new):
                raise ValueError("duplicate backend")
            with self.cv:
                old = {b.id: b for b in self.backends if not b.retired}
            to_probe = []
            for i, b in enumerate(new):
                prev = old.get(b.id)
                if prev and prev.signature == b.signature and not prev.reason:
                    new[i] = prev
                else:
                    to_probe.append(b)

            def probe(b: Backend) -> None:
                try:
                    b.probe(min(10, self.timeout_s))
                except OSError:
                    b.reason = "hello_v2 unavailable"

            with ThreadPoolExecutor(max_workers=min(32, max(1, len(to_probe)))) as pool:
                list(pool.map(probe, to_probe))
            with self.cv:
                for b in self.backends:
                    if b not in new:
                        b.retired = b.draining = True
                        if b.in_use:
                            new.append(b)
                        else:
                            b.close()
                self.backends = new
                self.cv.notify_all()
                return self._status()

    def _store(self, row: Frame) -> None:
        key = row["operation_id"]
        if self.db:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO ops VALUES (?,?,?)",
                                (key, row["state"], json.dumps(row, allow_nan=False)))
        if row["state"] in TERMINAL:
            self.history[key] = row
            if len(self.history) > self.limit:
                self.history.popitem(last=False)

    def _state(self, job: Job, state: str, **fields: Any) -> None:
        job.row.update(state=state, **fields)
        if "operation_id" in job.row:
            self._store(job.row)
            if state in TERMINAL:
                del self.jobs[job.row["operation_id"]]
        if state in TERMINAL:
            job.done.set()
        self.cv.notify_all()

    def _lookup(self, key: str) -> Frame | None:
        if key in self.jobs:
            return self.jobs[key].row
        if key in self.history:
            self.history.move_to_end(key)
            return self.history[key]
        if self.db:
            stored = self.db.execute("SELECT body FROM ops WHERE id=?", (key,)).fetchone()
            if stored:
                return json.loads(stored[0])
        return None

    def _validate(self, req: Frame) -> None:
        payload = req.get("payload")
        role = req.setdefault("role", "train")
        if role not in self.allowed_roles:
            raise ValueError("invalid role")
        timeout = req.get("timeout_s", self.timeout_s)
        if type(timeout) not in (int, float) or not math.isfinite(timeout):
            raise ValueError("invalid timeout")
        req["timeout_s"] = min(self.timeout_s, max(1.0, timeout))
        if payload is None and req["op"] == "lease_open":
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("op"), str):
            raise ValueError("invalid payload")
        split = "sealed-test" if role == "sealed" else "train"
        for obj in (payload, payload.get("case") or {}):
            if not isinstance(obj, dict) or obj.get("split", split) != split:
                raise ValueError("role mismatch")
            if obj.get("hand"):
                if req.get("hand") and req["hand"] != obj["hand"]:
                    raise ValueError("hand mismatch")
                req["hand"] = obj["hand"]
        if req["op"] == "submit" and payload["op"] == "start_episode":
            raise ValueError("start_episode requires lease_open")

    def _queue(self, req: Frame) -> Frame:
        opening = req["op"] == "lease_open"
        wait = req.get("wait_ms", 30000 if opening else 0) / 1000
        if not 0 <= wait <= threading.TIMEOUT_MAX:
            raise ValueError("invalid wait_ms")
        req["tenant"] = req.get("tenant") or req.get("owner_id", "default")
        if not isinstance(req["tenant"], str):
            raise ValueError("invalid tenant")
        if opening or req["op"] == "submit":
            self._validate(req)
            req.setdefault("priority", "interactive" if opening else "dev_replay")
            if req["priority"] not in PRIORITIES:
                raise ValueError("invalid priority or tenant")
        if opening:
            req["lease_s"] = duration(req.get("lease_s", 90))
            row = dict(state="SUBMITTED")
        else:
            key = req["operation_id"]
            if not isinstance(key, str) or not key:
                raise ValueError("invalid operation_id")
            row = self._lookup(key)
            role = req.get("role", "train")
            if row and (role not in self.allowed_roles or role != row["role"]
                        or not secrets.compare_digest(req["tenant"].encode(), row.get("owner_id", "default").encode())):
                return error("forbidden")
            if req["op"] == "submit":
                digest = hashlib.sha256(json.dumps(req["payload"], sort_keys=True,
                                                   allow_nan=False).encode()).hexdigest()
                identity = dict(request_digest=req.get("request_digest", digest), payload_digest=digest,
                                role=req["role"], release=req.get("release", ""),
                                policy_digest=req.get("policy_digest", ""))
                if row and any(row.get(k) != v for k, v in identity.items()):
                    return error("operation_id_conflict", operation_id=key)
                if not row:
                    row = dict(ok=True, operation_id=key, queued_at=time.time(), owner_id=req["tenant"], **identity)
            if not row:
                return error("unknown_operation")
            if "state" in row:
                job = self.jobs.get(key)
                if job and req["op"] == "cancel":
                    if job not in self.pending:
                        return error("already_dispatched", state=row["state"])
                    self.pending.remove(job)
                    self._state(job, "CANCELLED", result=None)
                elif job and wait:
                    self.cv.wait_for(job.done.is_set, wait)
                return row.copy()
        self.seq += 1
        job = Job(req, self.seq, row)
        if not opening:
            self.jobs[key] = job
        self.pending.append(job)
        self._state(job, "SUBMITTED")
        if wait:
            self.cv.wait_for(job.done.is_set, wait)
        if not opening:
            return row.copy()
        if not job.done.is_set():
            job.abandoned = True
            if job in self.pending:
                self.pending.remove(job)
            return error("lease_timeout")
        return row["result"]

    def _status(self) -> Frame:
        backends = [dict(id=b.id, gpu_host=b.host, role_tag=b.role, state=b.state, in_use=b.in_use,
                         quarantine_reason=b.reason, source_rev=b.info.get("source_rev"),
                         budget_digest=b.info.get("budget_digest")) for b in self.backends]
        depths = Counter(j.request["priority"] for j in self.pending)
        return dict(ok=True, backends=backends, queue_depth_by_priority={p: depths[p] for p in PRIORITIES},
                    active_leases=len(self.leases), total_dispatched=self.total, failovers=self.failovers,
                    quarantined_count=sum(bool(b.reason) for b in self.backends))

    def dispatch(self, req: Frame) -> Frame:
        op = req["op"]
        if op == "reload":
            return self.reload()
        if op in ("lease_call", "lease_keepalive", "lease_close"):
            return self._lease(req)
        with self.cv:
            if self.stopping:
                return error("stopping")
            if op == "status":
                return self._status()
            if op in ("drain_host", "drain_backend"):
                targets = [b for b in self.backends if (b.host == req["gpu_host"] if op == "drain_host"
                                                        else b.id == req["backend_id"])]
                if not targets:
                    return error("unknown_backend")
                for b in targets:
                    b.draining = True
                    if not b.in_use:
                        b.close()
                self.cv.notify_all()
                ready = self.cv.wait_for(lambda: not any(b.in_use for b in targets), self.drain_timeout_s)
                return dict(ok=True, state="READY" if ready else "DRAINING")
            if op in ("undrain_host", "undrain_backend"):
                targets = [b for b in self.backends if not b.retired and (
                    b.host == req["gpu_host"] if op == "undrain_host" else b.id == req["backend_id"])]
                if not targets:
                    return error("unknown_backend")
                for b in targets:
                    b.draining = False
                    b.reason = ""
                    b.failures.clear()
                    b.retry_at = 0
                self.cv.notify_all()
                return self._status()
            if op in ("submit", "poll", "cancel", "lease_open"):
                return self._queue(req)
            return error("unknown_op")

    def _failure(self, b: Backend) -> None:
        now = time.monotonic()
        # INVARIANT: Failure window must span at least two full RPC timeouts so consecutive hung calls trip the circuit breaker.
        window_s = max(60.0, self.timeout_s * 2.0 + 30.0)
        with self.cv:
            while b.failures and b.failures[0] < now - window_s:
                b.failures.popleft()
            b.failures.append(now)
            if b.retry_at or len(b.failures) >= 2:
                b.retry_at = now + self.cooldown_s

    def _release(self, b: Backend, tenant: str | None = None) -> None:
        if tenant is not None:
            self.inflight[tenant] -= 1
            if not self.inflight[tenant]:
                del self.inflight[tenant]
        b.in_use = False
        if b.draining:
            b.close()
        if b.retired:
            self.backends.remove(b)
        self.cv.notify_all()

    def _recover(self, b: Backend) -> None:
        try:
            b.probe(min(self.timeout_s, 10))
        except OSError:
            self._failure(b)
        else:
            with self.cv:
                b.failures.clear()
                b.retry_at = 0
        finally:
            with self.cv:
                self._release(b)

    def _preflight(self, b: Backend) -> bool:
        for _ in range(2):
            try:
                return b.probe(min(self.timeout_s, self.preflight_timeout_s))
            except OSError:
                self._failure(b)
                if b.retry_at:
                    break
        return False

    def _retry_or_finish(self, job: Job, result: Frame) -> None:
        if len(job.tried) < self.max_attempts and not (job.abandoned or self.stopping):
            self.failovers += 1
            self.pending.append(job)
            self._state(job, "SUBMITTED")
        else:
            self._state(job, "INFRA_RETRYABLE", result=result)

    def _execute(self, job: Job, b: Backend) -> None:
        req = job.request
        tenant = req["tenant"]
        if not self._preflight(b):
            with self.cv:
                self._release(b, tenant)
                self._retry_or_finish(job, error("backend_unavailable"))
            return
        with self.cv:
            if job.abandoned:
                self._release(b, tenant)
                return
            self._state(job, "LEASED", backend_id=b.id)
            self._state(job, "RUNNING")
            self.total += 1
        opening = req["op"] == "lease_open"
        payload = req.get("payload")
        try:
            result = b.call(payload, req["timeout_s"]) if payload else dict(ok=True)
            state = "COMPLETED" if result["ok"] else "POLICY_FAILURE"
        except OSError:
            self._failure(b)
            state, result = "RECONCILE_REQUIRED", error("transport_after_dispatch")
        except ValueError as exc:
            state, result = "POLICY_FAILURE", error(str(exc))
        else:
            if payload and _is_backend_slot_dead(result):
                with self.cv:
                    b.reason = "slot_disconnected"
                    b.close()
                    self._release(b, tenant)
                    self._retry_or_finish(job, result)
                return
        with self.cv:
            if opening and result["ok"] and not job.abandoned and not self.stopping:
                lease_id = secrets.token_urlsafe(18)
                public = dict(ok=True, lease_id=lease_id, lease_token=secrets.token_urlsafe(24),
                              owner_id=tenant, backend_id=b.id, expires_at=time.time() + req["lease_s"])
                lease = Lease(b, req, public, req["lease_s"], req.get("keepalive_active", True))
                self._remember(lease, payload or {}, result)
                self.leases[lease_id] = lease
                result = dict(public, result=result)
            else:
                if opening:
                    b.close()
                self._release(b, tenant)
            self._state(job, state, result=result)

    def _remember(self, lease: Lease, payload: Frame, reply: Frame) -> None:
        if "episode_id" in reply and payload.get("op") == "start_episode":
            lease.episode = reply["episode_id"]
            lease.interactive = bool(payload.get("interactive", False))
            lease.interval_s = min(lease.interval_s, reply.get("idle_timeout_s") or lease.interval_s)
            lease.recipe["payload"] = payload
        if payload.get("op") in ("finish_episode", "finish_interactive"):
            lease.episode = None
        if not lease.episode or payload.get("op") != "ping":
            lease.next_at = time.monotonic() + max(5.0, lease.interval_s / 3)

    def _drop(self, lease: Lease, lost: bool) -> Frame:
        public = lease.public
        key = public["lease_id"]
        with self.cv:
            self.leases.pop(key)
            if lost or lease.episode:
                lease.backend.close()
            self._release(lease.backend, public["owner_id"])
            if not lost:
                return dict(ok=True)
            reply = error("lease_lost", error_type="BridgeTransportError", lease_id=key, backend_id=lease.backend.id,
                          reopen_recipe=lease.recipe)
            self.lost[key] = (public["lease_token"], reply)
            if len(self.lost) > self.limit:
                self.lost.popitem(last=False)
            return reply

    def _quarantine_dead_slot(self, lease: Lease) -> None:
        with self.cv:
            lease.backend.reason = "slot_disconnected"
            self.failovers += 1
            self._drop(lease, True)

    def _lease(self, req: Frame) -> Frame:
        key, token = req["lease_id"], req["lease_token"]
        if not isinstance(key, str):
            return error("invalid_lease_token")
        with self.cv:
            lease = self.leases.get(key)
            secret, lost = self.lost.get(key, ("", {}))
            if lease:
                secret = lease.public["lease_token"]
            if not secret or not isinstance(token, str) or not token.isascii() or not secrets.compare_digest(secret, token):
                return error("invalid_lease_token")
            if not lease:
                return lost
        with lease.lock:
            with self.cv:
                if key not in self.leases:
                    return self.lost.get(key, ("", error("lease_closed")))[1]
                if time.time() >= lease.public["expires_at"]:
                    return self._drop(lease, True)
                if req["op"] == "lease_close":
                    return self._drop(lease, False)
                if req["op"] == "lease_keepalive":
                    lease.public["expires_at"] = max(lease.public["expires_at"], time.time() + duration(req.get("lease_s", 90)))
                    lease.active = req.get("keepalive_active", True)
                    return dict(ok=True, expires_at=lease.public["expires_at"])
            checked = dict(req, role=lease.recipe["role"], hand=lease.recipe.get("hand"))
            self._validate(checked)
            payload = req["payload"]
            if lease.backend.hands and checked.get("hand") and checked["hand"] not in lease.backend.hands:
                return error("hand mismatch")
            try:
                interval = lease.interval_s
                if payload["op"] == "extend_lease":
                    interval = max(interval, duration(payload.get("lease_s", interval)))
                reply = lease.backend.call(payload, checked["timeout_s"])
            except OSError:
                self._failure(lease.backend)
                return self._drop(lease, True)
            if reply["ok"]:
                with self.cv:
                    self._remember(lease, payload, reply)
                    lease.public["expires_at"] = max(lease.public["expires_at"], time.time() + interval)
            elif _is_backend_slot_dead(reply):
                self._quarantine_dead_slot(lease)
            elif reply.get("error_type") == "ReplayTokenError":
                return self._drop(lease, True)
            return reply

    def _renew(self, lease: Lease) -> None:
        try:
            if time.time() >= lease.public["expires_at"]:
                self._drop(lease, True)
                return
            payload = dict(op="ping")
            if lease.episode and lease.interactive:
                payload = dict(op="extend_lease", episode_id=lease.episode, lease_s=lease.interval_s)
            reply = lease.backend.call(payload, self.timeout_s)
            if (payload["op"] == "extend_lease" and not reply["ok"]
                    and (reply.get("error_type") == "UnauthorizedToolError" or "unknown rpc op" in reply.get("error", ""))):
                reply = lease.backend.call(dict(op="ping"), self.timeout_s)
            if _is_backend_slot_dead(reply):
                self._quarantine_dead_slot(lease)
            elif not reply["ok"]:
                self._drop(lease, True)
            else:
                with self.cv:
                    lease.next_at = time.monotonic() + max(5.0, lease.interval_s / 3)
        except OSError:
            self._failure(lease.backend)
            self._drop(lease, True)
        finally:
            lease.lock.release()

    def _schedule(self) -> None:
        with self.cv:
            while not self.stopping:
                for lease in list(self.leases.values()):
                    due = lease.active and time.monotonic() >= lease.next_at
                    if (due or time.time() >= lease.public["expires_at"]) and lease.lock.acquire(False):
                        threading.Thread(target=self._renew, args=(lease,), daemon=True).start()
                for b in self.backends:
                    if b.state == "breaker_open" and not b.in_use and time.monotonic() >= b.retry_at:
                        b.in_use = True
                        threading.Thread(target=self._recover, args=(b,), daemon=True).start()
                tenants = {j.request["tenant"] for j in self.pending} | self.inflight.keys()
                self.turn = {t: self.turn[t] for t in tenants if t in self.turn}
                heap = [(-PRIORITIES[j.request["priority"]], self.inflight[t],
                         (self.turn.get(t, 0), j.seq), j)
                        for j in self.pending for t in (j.request["tenant"],)]
                heapq.heapify(heap)
                while heap:
                    job = heapq.heappop(heap)[-1]
                    choices = [b for b in self.backends if job.matches(b)
                               and b.state in ("busy", "ready", "breaker_open")]
                    untried = [b for b in choices if b not in job.tried]
                    busy = {b.address for b in self.backends if b.in_use}
                    ready = [b for b in untried or choices if b.state == "ready" and b.address not in busy]
                    if not choices:
                        self.pending.remove(job)
                        self._state(job, "INFRA_RETRYABLE", result=error("no_compatible_backend"))
                    if not ready:
                        continue
                    if job.tried:
                        ready.sort(key=lambda b: b.host == job.tried[-1].host)
                    b = ready[0]
                    self.pending.remove(job)
                    job.tried.append(b)
                    self.inflight[job.request["tenant"]] += 1
                    self.seq += 1
                    self.turn[job.request["tenant"]] = self.seq
                    b.in_use = True
                    self._state(job, "ADMITTED")
                    threading.Thread(target=self._execute, args=(job, b), daemon=True).start()
                    break
                else:
                    self.cv.wait(0.05)

    def serve_forever(self) -> None:
        scheduler = threading.Thread(target=self._schedule, daemon=True)
        scheduler.start()
        try:
            self.server.serve_forever(0.05)
        finally:
            self.server.server_close()
            with self.cv:
                self.stopping = True
                for job in self.pending:
                    self._state(job, "INFRA_RETRYABLE", result=error("stopping"))
                self.pending.clear()
                self.cv.notify_all()
            scheduler.join()
            for lease in list(self.leases.values()):
                with lease.lock:
                    if lease.public["lease_id"] in self.leases:
                        self._drop(lease, True)
            with self.cv:
                self.cv.wait_for(lambda: not any(b.in_use for b in self.backends), self.drain_timeout_s)
                for b in self.backends:
                    b.close()
                if self.db and not self.jobs:
                    self.db.close()

    def shutdown(self) -> None:
        self.server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-compat-json", type=json.loads)
    parser.add_argument("--state-db", type=Path)
    parser.add_argument("--drain-timeout-s", type=float, default=30)
    parser.add_argument("--allowed-roles", default="train,modular")
    parser.add_argument("--timeout-s", type=float, default=360.0)
    parser.add_argument("--preflight-timeout-s", type=float, default=2.0)
    args = parser.parse_args()
    router = FleetRouter(args.socket, args.config, expected_compat=args.expected_compat_json,
                         state_db=args.state_db, drain_timeout_s=args.drain_timeout_s,
                         allowed_roles=[role.strip() for role in args.allowed_roles.split(",")],
                         timeout_s=args.timeout_s, preflight_timeout_s=args.preflight_timeout_s)
    signal.signal(signal.SIGHUP, lambda *_: threading.Thread(target=router.reload, daemon=True).start())
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=router.shutdown, daemon=True).start())
    router.serve_forever()


if __name__ == "__main__":
    main()

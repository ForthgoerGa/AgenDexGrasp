"""Local fleet RPC transport, lease adapter and asynchronous job receipts."""

from __future__ import annotations

import json
import os
import secrets
import socket
import socketserver
import sqlite3
import stat
import struct
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, BinaryIO

Frame = dict[str, Any]
MAX_RPC_BYTES = 64 << 20
TERMINAL = {"COMPLETED", "POLICY_FAILURE", "INFRA_RETRYABLE", "RECONCILE_REQUIRED", "CANCELLED"}


def encode_frame(body: Frame) -> bytes:
    data = (json.dumps(body, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_RPC_BYTES:
        raise ValueError("RPC message exceeds size limit")
    return data


def read_frame(stream: BinaryIO) -> Frame:
    line = stream.readline(MAX_RPC_BYTES + 1)
    if not line or len(line) > MAX_RPC_BYTES or not line.endswith(b"\n"):
        raise OSError("closed, oversized or truncated RPC frame")
    try:
        body = json.loads(line.decode("utf-8"))
        if isinstance(body, dict):
            return body
    except (ValueError, RecursionError):
        pass
    raise OSError("malformed RPC frame")


def unix_rpc(path: Path | str, body: Frame, timeout_s: float) -> Frame:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(os.fspath(path))
        sock.sendall(encode_frame(body))
        with sock.makefile("rb") as stream:
            return read_frame(stream)


class _Handler(socketserver.StreamRequestHandler):
    timeout = 360.0

    def setup(self) -> None:
        self.timeout = self.server.client_timeout
        super().setup()

    def handle(self) -> None:
        try:
            _, uid, _ = struct.unpack("iII", self.request.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")))
            if uid != self.server.allowed_uid:
                self.wfile.write(encode_frame(dict(ok=False, error="forbidden")))
                return
            while True:
                body = read_frame(self.rfile)
                try:
                    response = encode_frame(self.server.dispatch(body))
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    response = encode_frame(dict(ok=False, error=str(exc)))
                except Exception as exc:
                    response = encode_frame(dict(ok=False, error=type(exc).__name__))
                self.wfile.write(response)
        except OSError:
            return


class LimitedThreads:
    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def open_state_db(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    return sqlite3.connect(path, check_same_thread=False)


class PrivateServer(LimitedThreads, socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, path: Path | str, dispatch: Callable[[Frame], Frame], allowed_uid: int | None,
                 timeout: float = 360.0):
        self.client_timeout = timeout
        self.slots = threading.BoundedSemaphore(256)
        self.allowed_uid = os.getuid() if allowed_uid is None else allowed_uid
        self.dispatch = dispatch
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.identity = None
        super().__init__(str(path), _Handler, bind_and_activate=False)
        try:
            if self.path.exists():
                info = self.path.lstat()
                if stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid():
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                        probe.settimeout(0.2)
                        try:
                            probe.connect(str(path))
                        except ConnectionRefusedError:
                            if self._identity() == (info.st_dev, info.st_ino):
                                self.path.unlink()
            self.server_bind()
            self.identity = self._identity()
            self.path.chmod(0o600)
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def _identity(self) -> tuple[int, int] | None:
        try:
            info = self.path.lstat()
            return info.st_dev, info.st_ino
        except FileNotFoundError:
            return None

    def server_close(self) -> None:
        super().server_close()
        if self.identity and self._identity() == self.identity:
            self.path.unlink(missing_ok=True)


class RouterRpcClient:
    def __init__(self, socket_path: Path | str, *, timeout_s: float = 360.0):
        self.socket_path = socket_path
        self.timeout_s = timeout_s

    def call(self, op: str, **params: Any) -> Frame:
        return unix_rpc(self.socket_path, dict(op=op, **params), self.timeout_s)

    def status(self) -> Frame:
        return self.call("status")

    def submit(self, payload: dict, *, operation_id: str, role: str = "train",
               priority: str = "dev_replay", tenant: str | None = None, release: str = "",
               owner_id: str = "default", timeout_s: float | None = None,
               policy_digest: str = "", hand: str | None = None, wait_ms: int = 0) -> dict:
        return self.call("submit", payload=payload, operation_id=operation_id, role=role,
                         priority=priority, tenant=tenant or owner_id, release=release,
                         timeout_s=self.timeout_s if timeout_s is None else timeout_s,
                         policy_digest=policy_digest, hand=hand, wait_ms=wait_ms)

    def poll(self, operation_id: str, *, wait_ms: int = 0, role: str = "train",
             tenant: str | None = None, owner_id: str = "default") -> Frame:
        return self.call("poll", operation_id=operation_id, wait_ms=wait_ms, role=role, tenant=tenant or owner_id)

    def cancel(self, operation_id: str, *, role: str = "train",
               tenant: str | None = None, owner_id: str = "default") -> Frame:
        return self.call("cancel", operation_id=operation_id, role=role, tenant=tenant or owner_id)

    def submit_and_wait(self, payload: dict, *, operation_id: str, poll_interval_s: float = 0.05,
                        timeout_s: float = 360.0, **params: Any) -> dict:
        deadline = time.monotonic() + timeout_s
        client = RouterRpcClient(self.socket_path, timeout_s=min(timeout_s, self.timeout_s))
        receipt = client.submit(payload, operation_id=operation_id, **params)
        while receipt.get("ok") and receipt["state"] not in TERMINAL:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(operation_id)
            client.timeout_s = min(self.timeout_s, remaining)
            wait_ms = max(1, int(1000 * min(poll_interval_s, client.timeout_s / 2)))
            receipt = client.poll(operation_id, role=params.get("role", "train"),
                                  tenant=params.get("tenant") or params.get("owner_id", "default"),
                                  wait_ms=wait_ms)
        return receipt

    def lease_open(self, hand: str | None = None, *, owner_id: str = "default",
                   lease_s: float = 90.0, role: str = "train", keepalive_active: bool = True,
                   payload: dict | None = None, wait_ms: int = 30000,
                   priority: str | None = None, tenant: str | None = None, timeout_s: float | None = None) -> Frame:
        options = {k: v for k, v in (("priority", priority), ("tenant", tenant)) if v is not None}
        return self.call("lease_open", hand=hand, owner_id=owner_id, role=role, lease_s=lease_s,
                         payload=payload, keepalive_active=keepalive_active, wait_ms=wait_ms,
                         timeout_s=self.timeout_s if timeout_s is None else timeout_s, **options)

    def lease_call(self, lease_id: str, lease_token: str, payload: dict, *, timeout_s: float | None = None) -> Frame:
        return self.call("lease_call", lease_id=lease_id, lease_token=lease_token, payload=payload,
                         timeout_s=self.timeout_s if timeout_s is None else timeout_s)

    def lease_keepalive(self, lease_id: str, lease_token: str, lease_s: float = 90.0,
                        *, keepalive_active: bool = True) -> Frame:
        return self.call("lease_keepalive", lease_id=lease_id, lease_token=lease_token,
                         lease_s=lease_s, keepalive_active=keepalive_active)

    def lease_close(self, lease_id: str, lease_token: str) -> Frame:
        return self.call("lease_close", lease_id=lease_id, lease_token=lease_token)

    def drain_host(self, gpu_host: str) -> Frame:
        return self.call("drain_host", gpu_host=gpu_host)

    def drain_backend(self, backend_id: str) -> Frame:
        return self.call("drain_backend", backend_id=backend_id)

    def reload(self) -> Frame:
        return self.call("reload")

    @contextmanager
    def lease_endpoint(self, hand: str | None = None, **options: Any) -> Iterator[LeaseEndpoint]:
        lease = self.lease_open(hand, **options)
        if not lease.get("ok"):
            raise ConnectionError(lease.get("error"))
        endpoint = LeaseEndpoint(self, lease)
        try:
            yield endpoint
        finally:
            self.lease_close(endpoint.lease_id, endpoint.lease_token)


class LeaseEndpoint:
    def __init__(self, client: RouterRpcClient, lease: Frame):
        self.client = client
        self.lease_id = lease["lease_id"]
        self.lease_token = lease["lease_token"]
        self.backend_id = lease["backend_id"]
        self.start = lease.get("result")

    def call(self, payload: dict) -> Frame:
        return self.client.lease_call(self.lease_id, self.lease_token, payload)

    def keepalive(self, lease_s: float = 90.0) -> Frame:
        return self.client.lease_keepalive(self.lease_id, self.lease_token, lease_s)


def router_available(socket_path: Path | str | None) -> bool:
    if not socket_path:
        return False
    try:
        status = RouterRpcClient(socket_path, timeout_s=0.2).status()
        return status.get("ok") is True and isinstance(status.get("backends"), list)
    except OSError:
        return False


@contextmanager
def lease_endpoint(hand: str, *, socket_path: Path | str | None = None,
                   **options: Any) -> Iterator[LeaseEndpoint | None]:
    if not router_available(socket_path):
        yield None
        return
    with RouterRpcClient(socket_path).lease_endpoint(hand, **options) as endpoint:
        yield endpoint


class JobProgress:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.stage = "queued"
        self.completed = self.total = 0

    def begin(self, stage: str, total: int, cached: int = 0) -> None:
        if (stage not in ("dev_replay", "t1_screen", "t2_confirm")
                or type(total) is not int or type(cached) is not int or not 0 <= cached <= total):
            raise ValueError("invalid progress")
        with self.lock:
            if self.stage != stage:
                self.stage = stage
                self.completed = self.total = 0
            self.completed += cached
            self.total += total

    def advance(self, count: int = 1) -> None:
        with self.lock:
            if type(count) is not int or not 0 <= count <= self.total - self.completed:
                raise ValueError("invalid case count")
            self.completed += count

    def snapshot(self) -> Frame:
        with self.lock:
            return dict(elapsed_s=time.monotonic() - self.started, stage=self.stage,
                        completed_cases=self.completed, total_cases=self.total)


JOB_PROGRESS: ContextVar[JobProgress | None] = ContextVar("job_progress", default=None)


class AsyncJobTracker:
    """Snapshot receipts may be polled across restarts when state_db is supplied."""

    def __init__(self, incumbent_digest: str | None = None, *, max_workers: int = 4,
                 state_db: Path | str = ":memory:", max_pending: int = 8):
        self.max_pending = max_pending
        self.incumbent_digest = incumbent_digest
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.cv = threading.Condition()
        self.pending: dict[str, Future] = {}
        self.progress: dict[str, JobProgress] = {}
        self.db = open_state_db(state_db)
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, body TEXT)")
        for job_id, body in self.db.execute("SELECT id,body FROM jobs").fetchall():
            row = json.loads(body)
            if row["status"] == "pending":
                self._save(dict(row, status="interrupted", completed_at=time.time()))
        if incumbent_digest is not None:
            self.set_incumbent(incumbent_digest)

    def _save(self, row: Frame) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?)",
                            (row["job_id"], json.dumps(row, allow_nan=False)))

    def current_incumbent(self) -> str | None:
        with self.cv:
            return self.incumbent_digest

    def set_incumbent(self, digest: str) -> None:
        with self.cv:
            self.incumbent_digest = digest
            for (body,) in self.db.execute("SELECT body FROM jobs").fetchall():
                row = json.loads(body)
                if (row["status"] == "pending" and row.get("kind", "eval") == "eval"
                        and row["incumbent_digest"] != digest and not row["superseded"]):
                    self._save(dict(row, superseded=True))

    def _load_receipt(self, job_id: str) -> Frame:
        row = self.db.execute("SELECT body FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        return json.loads(row[0])

    def _finish(self, job_id: str, future: Future) -> None:
        with self.cv:
            try:
                receipt = self._load_receipt(job_id)
                try:
                    self._save(dict(receipt, status="completed", completed_at=time.time(), result=future.result()))
                except Exception as exc:
                    self._save(dict(receipt, status="failed", completed_at=time.time(),
                                    result=dict(error=type(exc).__name__)))
            finally:
                self.progress.pop(job_id, None)
                self.pending.pop(job_id, None)
                self.cv.notify_all()

    def submit(self, work: Callable[..., Any] | Future, *args: Any, wait_ms: int = 0,
               incumbent_digest: str | None = None, kind: str = "eval", **kwargs: Any) -> Frame:
        with self.cv:
            if len(self.pending) >= self.max_pending:
                raise RuntimeError("too many queued jobs")
            if self.incumbent_digest is None:
                self.incumbent_digest = incumbent_digest or ""
            digest = self.incumbent_digest if incumbent_digest is None else incumbent_digest
            job_id = secrets.token_hex(16)
            progress = JobProgress()

            def execute():
                token = JOB_PROGRESS.set(progress)
                try:
                    return work(*args, **kwargs)
                finally:
                    JOB_PROGRESS.reset(token)

            future = work if isinstance(work, Future) else self.pool.submit(execute)
            self._save(dict(job_id=job_id, status="pending", submitted_at=time.time(), completed_at=None,
                            kind=kind, incumbent_digest=digest, result=None,
                            superseded=kind == "eval" and digest != self.incumbent_digest))
            self.pending[job_id] = future
            self.progress[job_id] = progress
            future.add_done_callback(lambda f: self._finish(job_id, f))
            return self.poll(job_id, wait_ms=wait_ms)

    eval_submit = submit

    def dev_replay_batch(self, work, *args, **kwargs) -> Frame:
        return self.submit(work, *args, kind="replay", **kwargs)

    def poll(self, job_id: str, *, wait_ms: int = 0) -> Frame:
        with self.cv:
            if wait_ms:
                self.cv.wait_for(lambda: job_id not in self.pending, timeout=wait_ms / 1000)
            receipt = self._load_receipt(job_id)
            if job_id in self.progress:
                receipt.update(self.progress[job_id].snapshot())
            return receipt

    def close(self) -> None:
        self.pool.shutdown(wait=True)
        with self.cv:
            self.cv.wait_for(lambda: not self.pending)
            self.db.close()

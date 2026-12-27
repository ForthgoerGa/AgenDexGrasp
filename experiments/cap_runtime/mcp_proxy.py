"""Private development MCP transport with independently replaceable workers."""

import inspect
import json
import os
import secrets
import select
import socket
import struct
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Event, Lock, Thread, current_thread
from typing import Any

from .incidents import sanitize_untrusted

_Message = dict[str, Any]
_PEERCRED = struct.Struct("iII")
_BIND_LOCK = Lock()
_MAX_FRAME_BYTES = 1 << 20
_METHODS = ("initialize", "ping", "tools/list", "tools/call")


def _frame(message: _Message) -> bytes:
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _error(request_id: Any, code: int, message: str) -> _Message:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _result(request: _Message, result: _Message) -> _Message:
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}


def _tool_result(data: _Message) -> _Message:
    return {"structuredContent": data, "content": [{"type": "text", "text": json.dumps(data, allow_nan=False)}]}


def _initialize(is_dev: bool) -> _Message:
    return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {"listChanged": True} if is_dev else {}},
            "serverInfo": {"name": "dg-gateway", "version": "0.1.0"}}


@dataclass(eq=False)
class _Session:
    client: socket.socket
    writer: Lock = field(default_factory=Lock)
    last_seen_seq: int = 0
    pending: deque[bytes] = field(default_factory=deque)

    _partial_in_flight: bool = False
    _deferred: deque[bytes] = field(default_factory=lambda: deque(maxlen=1))

    def send(self, response: _Message) -> None:
        data = _frame(response)
        with self.writer:
            self._flush(time.monotonic() + 1.)
            if self._partial_in_flight:
                with suppress(OSError):
                    self.client.shutdown(socket.SHUT_RDWR)
                self.client.close()
                raise ConnectionError("partial MCP notification")
            self.client.sendall(data)
            self._flush(time.monotonic())

    def notify(self, data: bytes, deadline: float) -> None:
        if not self.writer.acquire(timeout=max(0, deadline - time.monotonic())):
            self._deferred.append(data)
            return
        try:
            if len(self.pending) < 32:
                self.pending.append(data)
            self._flush(deadline)
        finally:
            self.writer.release()

    def _flush(self, deadline: float) -> None:
        if self._deferred and len(self.pending) < 32:
            self.pending.append(self._deferred.popleft())
        try:
            poller = select.poll()
            poller.register(self.client, select.POLLOUT)
            while self.pending:
                remaining = max(0., deadline - time.monotonic())
                if not poller.poll(int(remaining * 1000)):
                    return
                try:
                    sent = self.client.send(self.pending[0], socket.MSG_DONTWAIT)
                except (BlockingIOError, InterruptedError):
                    if remaining > 0:
                        continue
                    return
                if not sent:
                    return
                self._partial_in_flight = sent < len(self.pending[0])
                if self._partial_in_flight:
                    self.pending[0] = self.pending[0][sent:]
                else:
                    self.pending.popleft()
                if time.monotonic() >= deadline:
                    return
        except (OSError, ValueError):
            return


class _UdsServer:
    def __init__(self, socket_path: Path | str, auth_token: str | None, allowed_uid: int | None = None,
                 allowed_pgid: int | None = None):
        self.socket_path = Path(socket_path)
        self._token = auth_token
        self._uid = os.getuid() if allowed_uid is None else allowed_uid
        self._pgid = allowed_pgid
        self._lifecycle = Lock()
        self._state = Condition()
        self._stopping = Event()
        self._listener: socket.socket | None = None
        self._bound: os.stat_result | None = None
        self._clients: dict[_Session, Thread] = {}
        self._notice_seq = 0

    def start(self) -> Path:
        with self._lifecycle:
            if self._listener is not None:
                return self.socket_path
            self.socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                with _BIND_LOCK:
                    previous = os.umask(0o177)
                    try:
                        listener.bind(str(self.socket_path))
                    finally:
                        os.umask(previous)
                self._bound = self.socket_path.lstat()
                self.socket_path.chmod(0o600)
                listener.listen()
                listener.settimeout(0.2)
                self._stopping.clear()
                self._thread = Thread(target=self._accept, args=(listener,), daemon=True)
                self._thread.start()
            except Exception:
                listener.close()
                self._unlink()
                raise
            self._listener = listener
            return self.socket_path

    def _unlink(self) -> None:
        with suppress(FileNotFoundError):
            if self._bound and os.path.samestat(self._bound, self.socket_path.lstat()):
                self.socket_path.unlink()
        self._bound = None

    def _allowed(self, client: socket.socket) -> bool:
        raw = client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED.size)
        pid, uid, _ = _PEERCRED.unpack(raw)
        return uid == self._uid and (self._pgid is None or
                                     (pid > 0 and self._pgid > 0 and os.getpgid(pid) == self._pgid))

    def _accept(self, listener: socket.socket) -> None:
        while not self._stopping.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                if not self._allowed(client):
                    client.close()
                    continue
                with self._state:
                    if len(self._clients) >= 32 or self._stopping.is_set():
                        client.close()
                        continue
                    session = _Session(client, last_seen_seq=self._notice_seq)
                    thread = Thread(target=self._serve, args=(session,), daemon=True)
                    self._clients[session] = thread
                    try:
                        thread.start()
                    except RuntimeError:
                        del self._clients[session]
                        client.close()
            except OSError:
                client.close()

    def _serve(self, session: _Session) -> None:
        client = session.client
        try:
            with client.makefile("rb") as stream:
                while not self._stopping.is_set():
                    line = stream.readline(_MAX_FRAME_BYTES + 1)
                    if not line.endswith(b"\n") or self._stopping.is_set():
                        return
                    try:
                        request = json.loads(line.decode())
                        _frame(request)
                    except (ValueError, RecursionError):
                        session.send(_error(None, -32700, "Parse error"))
                        continue
                    if (not isinstance(request, dict) or request.get("jsonrpc") != "2.0"
                            or not isinstance(request.get("method"), str)
                            or type(request.get("id")) not in (str, int, float, type(None))):
                        session.send(_error(None, -32600, "Invalid Request"))
                        continue
                    if "id" not in request:
                        continue
                    params = request.get("params", {})
                    if not isinstance(params, dict):
                        session.send(_error(request["id"], -32602, "Invalid params"))
                        continue
                    supplied = params.pop("token", request.pop("token", None))
                    if self._token is not None and (not isinstance(supplied, str) or not secrets.compare_digest(
                            self._token.encode(), supplied.encode(errors="surrogatepass"))):
                        session.send(_error(request["id"], -32001, "Unauthorized"))
                        continue
                    self._respond(session, request)
        except OSError:
            return
        finally:
            with self._state:
                self._clients.pop(session, None)
            with suppress(OSError):
                client.shutdown(socket.SHUT_RDWR)
            with session.writer:
                client.close()

    def _respond(self, session: _Session, request: _Message) -> None:
        raise NotImplementedError

    def close(self) -> None:
        with self._lifecycle:
            if self._listener is None:
                return
            self._stopping.set()
            with suppress(OSError):
                self._listener.shutdown(socket.SHUT_RDWR)
            self._listener.close()
            self._thread.join()
            with self._state:
                self._state.notify_all()
                clients = self._clients.copy()
            for session in clients:
                with suppress(OSError):
                    session.client.shutdown(socket.SHUT_RDWR)
            for thread in clients.values():
                if thread is not current_thread():
                    thread.join(timeout=1)
            self._listener = None
            self._unlink()


class McpWorkerServer(_UdsServer):
    """Wrap a JSON-RPC handler taking a request and optionally a gateway token."""

    def __init__(self, socket_path: Path | str, handler_fn: Callable[..., _Message | None], *,
                 rev: str, schema_sha256: str, auth_token: str | None):
        super().__init__(socket_path, auth_token)
        self._rev = rev
        self._schema = schema_sha256
        self._handler = handler_fn
        self._takes_token = "token" in inspect.signature(handler_fn).parameters

    def _respond(self, session: _Session, request: _Message) -> None:
        method = request["method"]
        if method == "worker/ready":
            session.send(_result(request, dict(ok=True, rev=self._rev, schema_sha256=self._schema, pid=os.getpid())))
        elif method in ("initialize", "ping"):
            session.send(_result(request, _initialize(True) if method == "initialize" else {}))
        elif method in ("tools/list", "tools/call"):
            try:
                response = self._handler(request, token=self._token) if self._takes_token else self._handler(request)
                if not isinstance(response, dict):
                    raise ValueError("invalid handler response")
                if "jsonrpc" not in response:
                    response = _result(request, response)
                session.send(response)
            except OSError:
                raise
            except Exception:
                session.send(_error(request["id"], -32603, "Internal error"))
        else:
            session.send(_error(request["id"], -32601, "Method not found"))


@dataclass(frozen=True)
class _Generation:
    path: Path
    rev: str
    schema: str
    token: str | None = field(repr=False)
    sim_rev: str = ""


def _inject_notice(result: _Message, notice: _Message) -> None:
    structured = result.setdefault("structuredContent", {})
    if isinstance(structured, dict):
        structured["_runtime_notice"] = notice
    content = result.get("content")
    if not isinstance(content, list):
        return
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "text" or not isinstance(item.get("text"), str):
            continue
        try:
            data = json.loads(item["text"])
            if isinstance(data, dict):
                data["_runtime_notice"] = notice
                item["text"] = json.dumps(data, allow_nan=False)
        except (ValueError, RecursionError):
            continue


class UdsMcpProxy(_UdsServer):
    def __init__(self, client_sock_path: Path | str, *, auth_token: str | None = None, allowed_uid: int | None = None,
                 allowed_pgid: int | None = None, is_dev: bool = True, drain_timeout_s: float = 10.0,
                 request_timeout_s: float = 60.0):
        super().__init__(client_sock_path, auth_token, allowed_uid, allowed_pgid)
        self._is_dev = is_dev
        self._drain_timeout = drain_timeout_s
        self._request_timeout = request_timeout_s
        self._swap = Lock()
        self._active: _Generation | None = None
        self._previous: _Generation | None = None
        self._draining = False
        self._in_flight = 0
        self._swap_count = 0
        self._runtime_notice: _Message = {}

    def status(self) -> _Message:
        with self._state:
            return dict(active_rev=self._active.rev if self._active else None,
                        active_schema_sha256=self._active.schema if self._active else None,
                        previous_rev=self._previous.rev if self._previous else None, in_flight=self._in_flight,
                        swap_count=self._swap_count, notice_seq=self._notice_seq, connected_clients=len(self._clients))

    def dev_runtime_status(self) -> _Message:
        return _tool_result(self.status())

    def _rpc(self, path: Path, token: str | None, request: _Message) -> _Message:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as worker:
            probing = request.get("method") == "worker/ready"
            timeout = min(10., self._request_timeout) if probing else self._request_timeout
            deadline = time.monotonic() + timeout
            worker.settimeout(timeout)
            worker.connect(str(path))
            worker.sendall(_frame(request if token is None else dict(request, token=token)))
            line = bytearray()
            while len(line) <= _MAX_FRAME_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                if probing and self._stopping.is_set():
                    raise RuntimeError("proxy stopping")
                worker.settimeout(min(.1, remaining) if probing else remaining)
                try:
                    block = worker.recv(65536)
                except TimeoutError:
                    if not probing:
                        raise
                    continue
                if not block:
                    break
                line.extend(block)
                if b"\n" in block:
                    break
        if not line.endswith(b"\n") or len(line) > _MAX_FRAME_BYTES:
            raise ValueError("invalid worker frame")
        response = json.loads(line.decode())
        if (not isinstance(response, dict) or response.get("jsonrpc") != "2.0"
                or "id" not in response or response["id"] != request["id"]
                or ("result" in response) == ("error" in response)):
            raise ValueError("invalid worker response")
        _frame(response)
        return response

    def _probe(self, path: Path, rev: str, token: str | None, sim_rev: str = "") -> _Generation:
        if self._stopping.is_set():
            raise RuntimeError("proxy stopping")
        try:
            ready = self._rpc(path, token, {"jsonrpc": "2.0", "id": 1, "method": "worker/ready"}).get("result")
        except (OSError, ValueError, RecursionError) as exc:
            raise RuntimeError("worker probe failed") from exc
        if (not isinstance(ready, dict) or ready.get("ok") is not True or ready.get("rev") != rev
                or not isinstance(ready.get("schema_sha256"), str) or not ready["schema_sha256"]):
            raise RuntimeError("worker readiness mismatch")
        return _Generation(path, rev, ready["schema_sha256"], token, sim_rev)

    def register_initial_worker(self, worker_sock: Path, *, rev: str, schema_sha256: str | None = None,
                                worker_token: str | None = None) -> _Message:
        with self._swap:
            if self._active is not None:
                raise RuntimeError("worker already registered")
            generation = self._probe(worker_sock, rev, worker_token)
            if schema_sha256 is not None and generation.schema != schema_sha256:
                raise RuntimeError("worker schema mismatch")
            with self._state:
                self._active = generation
                return self.status()

    def _flip(self, generation: _Generation, resolved_tickets: Sequence[str], changes: Sequence[str],
              *, drain: bool) -> _Message:
        resolved = list(map(sanitize_untrusted, resolved_tickets))
        summaries = list(map(sanitize_untrusted, changes))
        with self._state:
            if self._active is None:
                raise RuntimeError("no active worker")
            self._draining = drain
            self._state.notify_all()
            try:
                if drain and not self._state.wait_for(lambda: not self._in_flight or self._stopping.is_set(),
                                                      timeout=self._drain_timeout):
                    raise RuntimeError("worker drain timed out")
                if self._stopping.is_set():
                    raise RuntimeError("proxy stopping")
                refresh = generation.schema != self._active.schema
                self._previous, self._active = self._active, generation
                self._swap_count += 1
                self._notice_seq += 1
                self._runtime_notice = dict(seq=self._notice_seq, mcp_rev=generation.rev, sim_rev=generation.sim_rev,
                                            resolved_tickets=resolved, changes=summaries, refresh_tools=refresh)
                clients = list(self._clients) if refresh and self._is_dev else []
            finally:
                self._draining = False
                self._state.notify_all()
        notification = _frame({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        deadline = time.monotonic() + 0.2
        for session in clients:
            session.notify(notification, deadline)
        return self.status()

    def swap_worker(self, new_worker_sock: Path, *, rev: str, sim_rev: str = "", resolved_tickets: Sequence[str] = (),
                    changes: Sequence[str] = (), worker_token: str | None = None,
                    canary_fn: Callable[[Path], bool] | None = None) -> _Message:
        with self._swap:
            generation = self._probe(new_worker_sock, rev, worker_token, sim_rev)
            if canary_fn is not None:
                try:
                    passed = canary_fn(new_worker_sock)
                except Exception as exc:
                    raise RuntimeError("worker canary failed") from exc
                if not passed:
                    raise RuntimeError("worker canary failed")
            return self._flip(generation, resolved_tickets, changes, drain=True)

    def rollback(self) -> _Message:
        with self._swap:
            if self._previous is None:
                raise RuntimeError("no previous generation")
            return self._flip(self._previous, (), ("Rollback",), drain=False)

    def _respond(self, session: _Session, request: _Message) -> None:
        method = request["method"]
        if method not in _METHODS:
            session.send(_error(request["id"], -32601, "Method not found"))
            return
        if method in ("initialize", "ping"):
            session.send(_result(request, _initialize(self._is_dev) if method == "initialize" else {}))
            return
        with self._state:
            self._state.wait_for(lambda: not self._draining or self._stopping.is_set())
            if self._stopping.is_set():
                return
            generation = self._active
            notice = self._runtime_notice
            self._in_flight += 1
        try:
            if self._is_dev and method == "tools/call" and request.get("params", {}).get("name") == "dev_runtime_status":
                response = _result(request, self.dev_runtime_status())
            elif generation is None:
                response = _error(request["id"], -32000, "No active worker")
            else:
                try:
                    response = self._rpc(generation.path, generation.token, request)
                except (ValueError, OSError, RecursionError):
                    response = _error(request["id"], -32000, "Worker unavailable")
            if (self._is_dev and method == "tools/call" and isinstance(response.get("result"), dict)
                    and notice and notice["seq"] > session.last_seen_seq):
                _inject_notice(response["result"], notice)
                session.last_seen_seq = notice["seq"]
            session.send(response)
        finally:
            with self._state:
                self._in_flight -= 1
                self._state.notify_all()


class ReleaseSymlinkWatcher:
    def __init__(self, current_link: Path | str, on_change: Callable[[str], bool | None]):
        self._link = Path(current_link)
        self._on_change = on_change
        self._stop = Event()
        self._thread: Thread | None = None

    def _read(self) -> str | None:
        try:
            return os.readlink(self._link)
        except OSError:
            return None

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = Thread(target=self._watch, args=(self._read(),), daemon=True)
            self._thread.start()

    def _watch(self, previous: str | None) -> None:
        while not self._stop.wait(0.5):
            target = self._read()
            if target is not None and target != previous:
                try:
                    if self._on_change(target) is not False:
                        previous = target
                except (OSError, RuntimeError, ValueError, KeyError):
                    continue

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not current_thread():
            self._thread.join()
        self._thread = None

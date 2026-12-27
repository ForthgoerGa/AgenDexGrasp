import json
import os
import select
import socket
import struct
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from typing import Any

from .mcp import McpJsonRpcServer


_MAX_CLIENTS = 32
_NOTIFICATION_TIMEOUT_S = 2.0


def _frame(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _same_pid_ns(pid_a: int, pid_b: int) -> bool:
    try:
        st_a = os.stat(f"/proc/{pid_a}/ns/pid")
        st_b = os.stat(f"/proc/{pid_b}/ns/pid")
        st_self = os.stat("/proc/self/ns/pid")
    except OSError:
        return False
    return (st_a.st_dev, st_a.st_ino) == (st_b.st_dev, st_b.st_ino) and (
        (st_a.st_dev, st_a.st_ino) != (st_self.st_dev, st_self.st_ino)
    )


def _is_descendant(peer_pid: int, root_pid: int) -> bool:
    current = peer_pid
    seen: set[int] = set()
    while current > 1 and current not in seen:
        if current == root_pid:
            return True
        seen.add(current)
        try:
            text = Path(f"/proc/{current}/status").read_text(encoding="utf-8")
        except OSError:
            return False
        parent = 0
        for line in text.splitlines():
            if line.startswith("PPid:"):
                try:
                    parent = int(line.split(":", 1)[1].strip())
                except ValueError:
                    return False
                break
        if parent <= 0 or parent == current:
            return False
        current = parent
    return current == root_pid


class UdsMcpBroker:
    def __init__(self, server: McpJsonRpcServer, token: str, socket_path: Path | str, *,
                 max_frame_bytes: int = 1 << 20, allowed_uid: int | None = None,
                 allowed_pgid_fn: Callable[[], int | None] | None = None):
        if type(max_frame_bytes) is not int or max_frame_bytes <= 0:
            raise ValueError("invalid max_frame_bytes")
        self._server = server
        self._token = token
        self._path = Path(socket_path)
        self._max_frame_bytes = max_frame_bytes
        self._uid = os.getuid() if allowed_uid is None else allowed_uid
        self._pgid = allowed_pgid_fn
        self._lifecycle = Lock()
        self._stopping = Event()
        self._listener: socket.socket | None = None
        self._thread: Thread | None = None
        self._bound: os.stat_result | None = None
        self._clients: dict[socket.socket, Thread] = {}
        self._writers: dict[socket.socket, Lock] = {}
        self._clients_lock = Lock()

    @property
    def socket_path(self) -> Path:
        return self._path

    def start(self) -> Path:
        with self._lifecycle:
            if self._listener is not None:
                return self._path
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(str(self._path))
                self._bound = self._path.lstat()
                self._path.chmod(0o600)
                listener.listen()
                listener.settimeout(0.2)
                self._stopping.clear()
                thread = Thread(target=self._accept, args=(listener,), daemon=True)
                thread.start()
            except Exception:
                listener.close()
                self._unlink()
                raise
            self._listener = listener
            self._thread = thread
            return self._path

    def _unlink(self) -> None:
        if self._bound is not None:
            with suppress(FileNotFoundError):
                if os.path.samestat(self._path.lstat(), self._bound):
                    self._path.unlink()
            self._bound = None

    def _allowed(self, client: socket.socket) -> bool:
        if not sys.platform.startswith("linux"):
            return True
        credentials = struct.Struct("iII")
        pid, uid, _ = credentials.unpack(client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size))
        if uid != self._uid:
            return False
        if self._pgid is None:
            return True
        target = self._pgid()
        if target is None or pid <= 0 or target <= 0:
            return False
        try:
            if os.getpgid(pid) == target:
                return True
        except OSError:
            pass
        return _same_pid_ns(pid, target) or _is_descendant(pid, target)

    def _accept(self, listener: socket.socket) -> None:
        while not self._stopping.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            thread = Thread(target=self._serve, args=(client,), daemon=True)
            with self._clients_lock:
                if len(self._clients) >= _MAX_CLIENTS:
                    client.close()
                    continue
                self._clients[client] = thread
                try:
                    thread.start()
                except RuntimeError:
                    del self._clients[client]
                    client.close()

    def _serve(self, client: socket.socket) -> None:
        writer = Lock()
        try:
            if not self._allowed(client):
                return
            with self._clients_lock:
                self._writers[client] = writer
            with client.makefile("rb") as stream:
                while not self._stopping.is_set():
                    line = stream.readline(self._max_frame_bytes + 1)
                    if not line.endswith(b"\n") or self._stopping.is_set():
                        return
                    try:
                        request = json.loads(line.decode("utf-8"))
                    except (ValueError, RecursionError):
                        response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                    else:
                        if isinstance(request, dict):
                            request.pop("token", None)
                            if isinstance(request.get("params"), dict):
                                request["params"].pop("token", None)
                        response = self._server.handle(request, token=self._token)
                    if response is not None:
                        with writer:
                            client.sendall(_frame(response))
        except OSError:
            return
        finally:
            with self._clients_lock:
                self._writers.pop(client, None)
                del self._clients[client]
            with writer:
                client.close()

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> int:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        view = memoryview(_frame(message))
        with self._clients_lock:
            writers = self._writers.copy()
        notified = 0
        for client, writer in writers.items():
            deadline = time.monotonic() + _NOTIFICATION_TIMEOUT_S
            acquired = writer.acquire(timeout=_NOTIFICATION_TIMEOUT_S)
            try:
                if not acquired:
                    raise TimeoutError("client writer stalled")
                with self._clients_lock:
                    if self._writers.get(client) is not writer:
                        continue
                sent = 0
                while sent < len(view):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("notification stalled")
                    try:
                        if not select.select([], [client], [], remaining)[1]:
                            raise TimeoutError("notification stalled")
                        count = client.send(view[sent:], socket.MSG_DONTWAIT)
                    except (BlockingIOError, InterruptedError):
                        continue
                    if not count:
                        raise BrokenPipeError("client disconnected")
                    sent += count
                notified += 1
            except (OSError, ValueError):
                with self._clients_lock:
                    if self._writers.pop(client, None) is not None:
                        with suppress(OSError):
                            client.shutdown(socket.SHUT_RDWR)
            finally:
                if acquired:
                    writer.release()
        return notified

    def close(self) -> None:
        with self._lifecycle:
            if self._listener is None:
                return
            self._stopping.set()
            self._listener.close()
            if self._thread is not None:
                self._thread.join()
            with self._clients_lock:
                clients = self._clients.copy()
                for client in clients:
                    with suppress(OSError):
                        client.shutdown(socket.SHUT_RDWR)
            for thread in clients.values():
                if thread is not current_thread():
                    thread.join()
            self._listener = self._thread = None
            self._unlink()

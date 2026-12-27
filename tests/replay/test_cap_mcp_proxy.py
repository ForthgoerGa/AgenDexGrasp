import json
import os
import secrets
import select
import socket
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from experiments.cap_runtime.mcp_proxy import McpWorkerServer, ReleaseSymlinkWatcher, UdsMcpProxy, _Session
finally:
    sys.path.pop(0)


class Client:
    def __init__(self, case, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        case.addCleanup(self.sock.close)
        self.sock.connect(str(path))
        self.buffer = b""
        self.seq = 0

    def send(self, method="tools/call", name="example", **extra):
        self.seq += 1
        params = dict(name=name, arguments={}) if method == "tools/call" else {}
        message = dict(jsonrpc="2.0", method=method, id=self.seq, params=params, **extra)
        self.sock.sendall(json.dumps(message).encode() + b"\n")

    def receive(self):
        while b"\n" not in self.buffer:
            if not select.select([self.sock], [], [], 3)[0]:
                raise TimeoutError("no message")
            block = self.sock.recv(65536)
            if not block:
                raise ConnectionError("unexpected EOF")
            self.buffer += block
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def request(self, *args, **kwargs):
        self.send(*args, **kwargs)
        return self.receive()


class FramingTests(unittest.TestCase):
    def test_partial_notification_finishes_before_response_or_disconnects(self):
        for writable in (True, False):
            left, right = socket.socketpair()
            with left, right:
                client = Mock(wraps=left)
                session = _Session(client)
                data = b'{"method":"changed"}\n'
                sent = bytearray()

                def partial_write(frame, flags):
                    sent.extend(frame[:5])
                    return min(5, len(frame))

                client.send.side_effect = partial_write
                client.sendall.side_effect = sent.extend
                with patch.object(select, "select", side_effect=ValueError):
                    session.notify(data, time.monotonic())
                    self.assertTrue(session._partial_in_flight)
                    if writable:
                        session.send(dict(id=1))
                        self.assertEqual(sent, data + b'{"id":1}\n')
                    else:
                        with patch.object(select, "poll") as poll:
                            poll.return_value.poll.return_value = []
                            with self.assertRaises(ConnectionError):
                                session.send(dict(id=1))
                        client.sendall.assert_not_called()
                        client.close.assert_called_once()

    def test_watcher_retries_failed_target_until_success(self):
        callback = Mock(side_effect=[False, RuntimeError(), True])
        watcher = ReleaseSymlinkWatcher(Path("current"), callback)
        with patch.object(watcher, "_read", return_value="next"), patch.object(
                watcher._stop, "wait", side_effect=[False] * 4 + [True]):
            watcher._watch("old")
        self.assertEqual(callback.call_count, 3)

    def test_stopped_proxy_does_not_probe(self):
        proxy = UdsMcpProxy("unused", request_timeout_s=7200.)
        proxy._stopping.set()
        with patch.object(proxy, "_rpc") as rpc, self.assertRaises(RuntimeError):
            proxy._probe(Path("absent"), "rev", None)
        rpc.assert_not_called()


class ProxyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.started = Event()
        self.release = Event()
        self.keys = {rev: secrets.token_hex(16) for rev in ("rev1", "rev2")}
        self.first = self.worker("rev1", "schema1")
        self.second = self.worker("rev2", "schema2")
        self.proxy = self.start_proxy("client", allowed_uid=os.getuid(), allowed_pgid=os.getpgrp())
        self.addCleanup(self.release.set)

    def worker(self, rev, schema):
        def handle(request, token=None):
            if token != self.keys[rev] or "token" in request or "token" in request.get("params", {}):
                raise ValueError("token isolation failed")
            if request["method"] == "tools/list":
                return {"tools": [{"name": rev}]}
            if request["params"]["name"] == "slow":
                self.started.set()
                if not self.release.wait(5):
                    raise TimeoutError
            content = {"rev": rev}
            return dict(jsonrpc="2.0", id=request["id"],
                        result={"structuredContent": content, "content": [
                            {"type": "text", "text": json.dumps(content)}, {"type": "text", "text": "plain"}]})

        server = McpWorkerServer(self.root / rev, handle, rev=rev, schema_sha256=schema, auth_token=self.keys[rev])
        self.addCleanup(server.close)
        return server.start()

    def start_proxy(self, name, **options):
        proxy = UdsMcpProxy(self.root / name, **options)
        self.addCleanup(proxy.close)
        self.assertEqual(proxy.start(), self.root / name)
        proxy.register_initial_worker(self.first, rev="rev1", schema_sha256="schema1", worker_token=self.keys["rev1"])
        return proxy

    def swap(self, proxy, **options):
        return proxy.swap_worker(self.second, rev="rev2", worker_token=self.keys["rev2"], **options)

    def client(self, proxy=None):
        client = Client(self, (proxy or self.proxy).socket_path)
        self.assertEqual(client.request("ping")["result"], {})
        return client

    def check_notice(self, response, rev, seq):
        result = response["result"]
        structured = result["structuredContent"]
        self.assertEqual(structured["rev"], rev)
        self.assertEqual(json.loads(result["content"][0]["text"]), structured)
        self.assertEqual(result["content"][1]["text"], "plain")
        notice = structured["_runtime_notice"]
        self.assertEqual((notice["seq"], notice["mcp_rev"], notice["refresh_tools"]), (seq, rev, True))
        return notice

    def check_changed(self, message):
        self.assertEqual(message, {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})

    def test_swap_drains_old_requests_and_preserves_both_sessions(self):
        self.assertEqual(self.proxy.socket_path.stat().st_mode & 0o777, 0o600)
        slow, queued = self.client(), self.client()
        capabilities = slow.request("initialize")["result"]["capabilities"]
        self.assertEqual(capabilities["tools"], {"listChanged": True})
        slow.send(name="slow")
        self.assertTrue(self.started.wait(2))
        with self.proxy._state:
            sockets = {session.client for session in self.proxy._clients}
        self.assertEqual(len(sockets), 2)
        timeouts = {sock: sock.gettimeout() for sock in sockets}
        settimeout = socket.socket.settimeout
        mutations = []

        def track_timeout(sock, value):
            if sock in sockets:
                mutations.append(value)
            settimeout(sock, value)

        with patch.object(socket.socket, "settimeout", track_timeout), ThreadPoolExecutor(max_workers=1) as pool:
            swap = pool.submit(self.swap, self.proxy, sim_rev="sim2", resolved_tickets=["case"], changes=["fix"])
            try:
                with self.proxy._state:
                    self.assertTrue(self.proxy._state.wait_for(lambda: self.proxy._draining, timeout=2))
                queued.send()
                self.assertFalse(select.select([queued.sock], [], [], 0.05)[0])
                self.assertEqual(self.proxy.status()["in_flight"], 1)
            finally:
                self.release.set()
            self.assertEqual(slow.receive()["result"]["structuredContent"], {"rev": "rev1"})
            status = swap.result(timeout=3)
            self.assertEqual((status["active_rev"], status["previous_rev"], status["connected_clients"]),
                             ("rev2", "rev1", 2))
            self.check_changed(slow.receive())
            messages = sorted([queued.receive(), queued.receive()], key=lambda m: "id" in m)
            self.check_changed(messages[0])
            notice = self.check_notice(messages[1], "rev2", 1)
            self.assertEqual((notice["sim_rev"], notice["resolved_tickets"], notice["changes"]), ("sim2", ["case"], ["fix"]))
            self.assertEqual(self.check_notice(slow.request(), "rev2", 1), notice)
        self.assertEqual(mutations, [])
        self.assertEqual({sock: sock.gettimeout() for sock in sockets}, timeouts)
        for client in (slow, queued):
            again = client.request()["result"]
            self.assertEqual(again["structuredContent"], {"rev": "rev2"})
            self.assertNotIn("_runtime_notice", again["content"][0]["text"])
            self.assertEqual(client.request("tools/list")["result"]["tools"], [{"name": "rev2"}])

    def test_rollback_and_second_notice_on_same_client(self):
        client = self.client()
        self.swap(self.proxy)
        self.check_changed(client.receive())
        self.check_notice(client.request(), "rev2", 1)
        start = time.monotonic()
        status = self.proxy.rollback()
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual((status["active_rev"], status["previous_rev"], status["swap_count"]), ("rev1", "rev2", 2))
        self.check_changed(client.receive())
        self.check_notice(client.request(), "rev1", 2)
        local = client.request(name="dev_runtime_status")["result"]["structuredContent"]
        self.assertEqual(local["notice_seq"], 2)
        self.assertNotIn("_runtime_notice", local)
        self.assertNotIn(self.keys["rev1"], json.dumps(local))

    def test_schema_unchanged_sends_only_notice(self):
        client = self.client()
        self.proxy.swap_worker(self.first, rev="rev1", worker_token=self.keys["rev1"])
        result = client.request()["result"]["structuredContent"]
        self.assertFalse(result["_runtime_notice"]["refresh_tools"])

    def test_busy_writer_defers_notification_without_losing_the_frame(self):
        client = self.client()
        with self.proxy._state:
            session = next(iter(self.proxy._clients))
        with session.writer:
            self.swap(self.proxy)
            self.assertFalse(select.select([client.sock], [], [], 0)[0])
        client.send()
        self.check_changed(client.receive())
        self.check_notice(client.receive(), "rev2", 1)

    def test_bad_probe_and_failed_canary_leave_active_generation_unchanged(self):
        client = self.client()
        initial = self.proxy.status()
        with self.assertRaises(RuntimeError):
            self.swap(self.proxy, canary_fn=lambda path: False)
        with self.assertRaises(RuntimeError):
            self.proxy.swap_worker(self.second, rev="wrong", worker_token=self.keys["rev2"])
        with self.assertRaises(RuntimeError):
            self.proxy.swap_worker(self.second, rev="rev2", worker_token=self.keys["rev1"])
        with self.assertRaises(RuntimeError):
            self.proxy.swap_worker(self.root / "missing", rev="rev2")
        self.assertEqual(self.proxy.status(), initial)
        self.assertEqual(client.request()["result"]["structuredContent"], {"rev": "rev1"})

    def test_drain_timeout_releases_barrier_without_switching(self):
        proxy = self.start_proxy("short", drain_timeout_s=0.05)
        client = self.client(proxy)
        client.send(name="slow")
        self.assertTrue(self.started.wait(2))
        with self.assertRaisesRegex(RuntimeError, "drain"):
            self.swap(proxy)
        self.release.set()
        self.assertEqual(client.receive()["result"]["structuredContent"], {"rev": "rev1"})
        self.assertEqual(client.request()["result"]["structuredContent"], {"rev": "rev1"})
        self.assertEqual(proxy.status()["notice_seq"], 0)

    def test_non_dev_hides_change_capability_and_notices(self):
        proxy = self.start_proxy("nondev", is_dev=False)
        client = self.client(proxy)
        self.assertEqual(client.request("initialize")["result"]["capabilities"]["tools"], {})
        self.swap(proxy)
        self.assertEqual(client.request()["result"]["structuredContent"], {"rev": "rev2"})

    def test_worker_probe_is_private_and_front_token_is_separate(self):
        key = secrets.token_hex(16)
        proxy = self.start_proxy("private", auth_token=key)
        client = Client(self, proxy.socket_path)
        self.assertEqual(client.request()["error"]["code"], -32001)
        self.assertEqual(client.request("worker/ready", token=key)["error"]["code"], -32601)
        self.assertEqual(client.request(token=key)["result"]["structuredContent"], {"rev": "rev1"})

    def test_peer_credentials_reject_wrong_uid_and_pgid(self):
        for name, options in (("uid", {"allowed_uid": os.getuid() + 1}), ("pgid", {"allowed_pgid": os.getpgrp() + 1})):
            with self.subTest(name=name):
                proxy = self.start_proxy(name, **options)
                client = Client(self, proxy.socket_path)
                with self.assertRaises(ConnectionError):
                    client.request("initialize")
                self.assertEqual(proxy.status()["connected_clients"], 0)

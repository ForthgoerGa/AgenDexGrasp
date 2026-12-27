from __future__ import annotations

import json
import os
import secrets
import socket
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from cap_runtime.rpc_pool import AsyncJobTracker, PrivateServer, RouterRpcClient, lease_endpoint, router_available
from dg_fleet_router import Backend, FleetRouter


class BridgeHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        bridge = self.server
        bridge.connections.add(self.request)
        bridge.accepted += 1
        episode = None
        try:
            while line := self.rfile.readline((64 << 20) + 1):
                if not line.endswith(b"\n") or len(line) > 64 << 20:
                    return
                req = json.loads(line.decode("utf-8"))
                op = req["op"]
                if not secrets.compare_digest(req["token"], bridge.token):
                    reply = dict(ok=False, error="unauthorized", error_type="ReplayTokenError")
                elif op in ("hello_v2", "ping"):
                    bridge.hellos += 1
                    reply = dict(ok=True, protocol_version="v2", source_rev=bridge.rev,
                                 budget_digest=bridge.budget)
                elif bridge.slot_error:
                    reply = dict(ok=False, error=bridge.slot_error, error_type="RuntimeError")
                elif op == "start_episode":
                    episode = secrets.token_hex(16)
                    reply = dict(ok=True, episode_id=episode, idle_timeout_s=req["lease_s"])
                elif op in ("extend_lease", "gateway_op", "finish_interactive"):
                    if not episode or episode != req.get("episode_id"):
                        reply = dict(ok=False, error_type="ReplayTokenError", error="unknown interactive episode")
                    else:
                        if op == "extend_lease":
                            bridge.extended.set()
                        if op == "finish_interactive":
                            episode = None
                        reply = dict(ok=True, reply=op)
                else:
                    bridge.jobs.append(req)
                    if req.get("block"):
                        bridge.entered.set()
                        bridge.release.wait(4)
                    if req.get("disconnect"):
                        return
                    reply = dict(ok=not req.get("fail"), backend=bridge.name)
                self.wfile.write((json.dumps(reply, allow_nan=False) + "\n").encode("utf-8"))
                self.wfile.flush()
        except OSError:
            pass
        finally:
            bridge.connections.discard(self.request)


class Bridge(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, name: str, budget: str = "2160", port: int = 0):
        super().__init__(("127.0.0.1", port), BridgeHandler)
        self.name, self.budget = name, budget
        self.rev = "current"
        self.slot_error = ""
        self.token = secrets.token_urlsafe(24)
        self.jobs = []
        self.connections = set()
        self.accepted = self.hellos = 0
        self.extended = threading.Event()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread = threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

    def spec(self) -> dict:
        return dict(id=self.name, gpu_host=self.name, host="127.0.0.1", port=self.server_address[1],
                    token=self.token, role_tag="train", hands=["hand"])

    def disconnect(self) -> None:
        for connection in list(self.connections):
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self) -> None:
        self.release.set()
        self.shutdown()
        self.disconnect()
        self.server_close()
        self.thread.join()


def eventually(predicate, timeout_s: float = 2) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition timed out")
        time.sleep(0.005)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("dg_fleet_router.PrivateServer"))
        self.specs = [dict(id=str(i), gpu_host=str(i), host="127.0.0.1", port=i, role_tag="train",
                           token=secrets.token_hex(16)) for i in range(1, 4)]

    def test_close_during_send_uses_the_pinned_reader(self):
        backend = Backend(self.specs[0], {})
        stream = backend.reader = Mock()
        sock = backend.sock = Mock()
        sock.sendall.side_effect = lambda data: backend.close()
        stream.readline.side_effect = ValueError("closed")
        with self.assertRaises(OSError):
            backend.call(dict(op="ping"), 2.)
        stream.close.assert_called_once()
        sock.close.assert_called_once()
        self.assertIsNone(backend.reader)
        self.assertIsNone(backend.sock)

    def test_private_server_cleans_failed_bind_and_drops_overflow(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "private" / "router"
        with patch.object(PrivateServer, "server_bind", side_effect=path.touch), patch.object(
                PrivateServer, "server_activate", side_effect=OSError):
            with self.assertRaises(OSError):
                PrivateServer(path, Mock(), None)
            self.assertFalse(path.exists())
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        with patch.object(PrivateServer, "server_bind", side_effect=path.touch), patch.object(
                PrivateServer, "server_activate"), PrivateServer(path, Mock(), None, timeout=12.) as server:
            self.assertEqual(server.client_timeout, 12.)
            self.assertTrue(all(server.slots.acquire(False) for _ in range(256)))
            overflow = Mock()
            server.process_request(overflow, None)
            overflow.close.assert_called_once()
            replacement = path.with_suffix(".replacement")
            replacement.touch()
            replacement.replace(path)
        self.assertTrue(path.exists())

    def test_parallel_reload_preserves_drain_and_validates_before_probe(self):
        barrier = threading.Barrier(3, timeout=2)

        def probe(backend, timeout_s):
            barrier.wait()
            return True

        with patch.object(Backend, "probe", probe):
            router = FleetRouter("unused", dict(backends=self.specs))
        router.dispatch(dict(op="drain_backend", backend_id="1"))
        with patch.object(Backend, "probe") as new_probe:
            self.assertEqual(router.reload()["backends"][0]["state"], "draining")
            for role in ("sealed", "any"):
                router.config = dict(backends=[dict(self.specs[0], role_tag=role)])
                with self.assertRaises(ValueError):
                    router.reload()
            new_probe.assert_not_called()
        with self.assertRaises(ValueError):
            router.dispatch(dict(op="lease_open", role="sealed"))

    def test_owner_bound_poll_cancel_and_timeout_clamping(self):
        router = FleetRouter("unused", dict(backends=[]))
        for timeout, expected in ((.1, 1.), (7., 7.), (900., 360.)):
            req = dict(op="submit", payload=dict(op="eval_episode"), owner_id="owner",
                       operation_id=str(timeout), timeout_s=timeout)
            row = router.dispatch(req)
            self.assertEqual((row["owner_id"], req["timeout_s"]), ("owner", expected))
            for op in ("poll", "cancel"):
                for role, tenant in (("train", "other"), ("modular", "owner")):
                    self.assertFalse(router.dispatch(dict(op=op, operation_id=str(timeout),
                                                          role=role, tenant=tenant))["ok"])
            self.assertEqual(router.dispatch(dict(op="cancel", operation_id=str(timeout),
                                                  tenant="owner"))["state"], "CANCELLED")

    def test_recovery_lease_traffic_and_idle_expiry(self):
        calls = []

        def call(backend, payload, timeout_s):
            calls.append((payload["op"], timeout_s))
            if payload["op"] == "start_episode":
                return dict(ok=True, episode_id="one")
            if payload["op"] == "extend_lease" and len(calls) == 2:
                return dict(ok=False, error_type="UnauthorizedToolError")
            return dict(ok=True)

        self.enterContext(patch.object(Backend, "call", call))
        router = FleetRouter("unused", dict(backends=self.specs[:1]))
        router.backends[0].retry_at = time.monotonic() + .1
        scheduler = threading.Thread(target=router._schedule, daemon=True)
        scheduler.start()

        def stop():
            with router.cv:
                router.stopping = True
                router.cv.notify_all()
            scheduler.join(2)

        self.addCleanup(stop)
        row = router.dispatch(dict(op="lease_open", payload=dict(op="start_episode"), lease_s=20,
                                   keepalive_active=False, wait_ms=2000))
        self.assertIn(("hello_v2", 2.), calls)
        lease = router.leases[row["lease_id"]]
        self.assertFalse(lease.interactive)
        auth = dict(lease_id=row["lease_id"], lease_token=row["lease_token"])
        calls.clear()
        lease.lock.acquire()
        router._renew(lease)
        self.assertEqual(calls, [("ping", 360.)])
        lease.interactive = True
        lease.lock.acquire()
        router._renew(lease)
        self.assertEqual([op for op, _ in calls], ["ping", "extend_lease", "ping"])
        self.assertTrue(router.dispatch(dict(op="lease_call", payload=dict(op="extend_lease", lease_s=60), **auth))["ok"])
        self.assertGreater(lease.public["expires_at"], time.time() + 58)
        with router.cv:
            lease.public["expires_at"] = time.time() - 1
        eventually(lambda: not router.leases)
        self.assertEqual(router.dispatch(dict(op="lease_close", **auth))["error_type"], "BridgeTransportError")


class RouterTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "router.sock"
        self.a, self.b, self.c = Bridge("node01"), Bridge("node02"), Bridge("node03", "1320")
        for bridge in (self.a, self.b, self.c):
            self.addCleanup(bridge.stop)
        self.config = dict(backends=[b.spec() for b in (self.a, self.b, self.c)],
                           expected_compat=dict(protocol_version="v2", budget_digest="2160", source_rev="current"))
        token_path = self.root / "key"
        token_path.write_text(self.config["backends"][0].pop("token") + "\n")
        self.config["backends"][0]["token_path"] = str(token_path)
        self.start()
        self.addCleanup(self.stop)

    def start(self, **params) -> None:
        self.config_file = self.root / "config.json"
        self.config_file.write_text(json.dumps(self.config))
        self.router = FleetRouter(self.path, self.config_file, state_db=self.root / "ops.db",
                                  cooldown_s=0.35, drain_timeout_s=1, max_results=2, **params)
        self.thread = threading.Thread(target=self.router.serve_forever, daemon=True)
        self.thread.start()
        self.client = RouterRpcClient(self.path, timeout_s=4)

    def stop(self) -> None:
        self.a.release.set()
        self.b.release.set()
        self.router.shutdown()
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(self.path.exists())

    def reload(self) -> dict:
        self.config_file.write_text(json.dumps(self.config))
        return self.client.reload()

    def states(self) -> dict:
        return {row["id"]: row["state"] for row in self.client.status()["backends"]}

    def submit(self, key: str, **data) -> dict:
        return self.client.submit_and_wait(dict(op="eval_episode", **data), operation_id=key, timeout_s=3)

    def test_private_socket_auth_compatibility_and_persistent_connection(self) -> None:
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertTrue(router_available(self.path))
        with lease_endpoint("hand", socket_path=None) as endpoint:
            self.assertIsNone(endpoint)
        status = self.client.status()
        self.assertEqual(status["quarantined_count"], 1)
        self.assertIn("budget_digest", status["backends"][2]["quarantine_reason"])
        self.assertEqual(self.states()["node03"], "quarantined")
        self.assertEqual(self.submit("one")["backend_id"], "node01")
        self.assertEqual(self.submit("two")["backend_id"], "node01")
        self.assertEqual(self.a.accepted, 1)
        self.a.disconnect()
        self.assertEqual(self.submit("three")["backend_id"], "node01")
        self.assertEqual(self.a.accepted, 2)
        self.a.rev = "old"
        self.assertEqual(self.submit("four")["backend_id"], "node02")
        self.assertEqual(self.states()["node01"], "quarantined")
        self.assertFalse(self.c.jobs)
        self.stop()
        self.start(allowed_uid=os.getuid() + 1)
        self.assertEqual(self.client.status()["error"], "forbidden")

    def test_transport_failover_and_single_half_open_recovery(self) -> None:
        self.assertEqual(self.submit("first")["backend_id"], "node01")
        port = self.a.server_address[1]
        self.a.stop()
        start = time.monotonic()
        result = self.submit("second")
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 0.2)
        self.assertEqual(result["result"]["backend"], "node02")
        self.assertEqual(self.states()["node01"], "breaker_open")
        self.assertEqual(self.client.status()["failovers"], 1)
        self.assertEqual(self.submit("third")["backend_id"], "node02")
        replacement = Bridge("node01", port=port)
        self.addCleanup(replacement.stop)
        replacement.token = self.a.token
        eventually(lambda: self.states()["node01"] == "ready")
        self.assertEqual(replacement.hellos, 1)
        self.assertEqual(self.submit("fourth")["backend_id"], "node01")
        self.assertFalse(self.c.jobs)

    def test_loss_after_execution_requires_reconciliation_no_retry(self) -> None:
        result = self.submit("ambiguous", disconnect=True)
        self.assertEqual(result["state"], "RECONCILE_REQUIRED")
        self.assertEqual(self.submit("ambiguous", disconnect=True), result)
        self.assertFalse(self.b.jobs)
        self.assertEqual(len(self.a.jobs), 1)

    def test_dead_slot_returns_original_error_and_retires_lease_until_reload(self) -> None:
        self.a.slot_error = "slot 0 disconnected during cold_reset"
        with self.client.lease_endpoint("hand") as endpoint:
            reply = endpoint.call(dict(op="start_episode", lease_s=30))
            self.assertEqual(reply, dict(ok=False, error=self.a.slot_error, error_type="RuntimeError"))
            status = self.client.status()
            self.assertEqual((status["active_leases"], status["failovers"]), (0, 1))
            self.assertEqual(status["backends"][0]["quarantine_reason"], "slot_disconnected")
            self.assertEqual(endpoint.call(dict(op="ping"))["error"], "lease_lost")
        self.a.slot_error = ""
        with self.client.lease_endpoint("hand"):
            self.assertEqual(self.states()["node02"], "busy")
            self.assertEqual(self.states()["node01"], "quarantined")
        self.assertEqual(self.reload()["backends"][0]["state"], "ready")

    def test_dead_slot_during_lease_open_fails_over_and_renewal_quarantines(self) -> None:
        self.a.slot_error = "batch backend is closed"
        start = dict(op="start_episode", interactive=True, lease_s=30)
        opened = self.client.lease_open("hand", payload=start, keepalive_active=False)
        self.assertEqual(opened["backend_id"], "node02")
        lease = self.router.leases[opened["lease_id"]]
        self.b.slot_error = "slot 0 disconnected during extend_lease"
        lease.lock.acquire()
        self.router._renew(lease)
        status = self.client.status()
        self.assertEqual((status["active_leases"], status["failovers"]), (0, 2))
        self.assertEqual([b["quarantine_reason"] for b in status["backends"][:2]], ["slot_disconnected"] * 2)

    def test_dead_slot_submit_fails_over_once_and_caches_success(self) -> None:
        self.a.slot_error = "batch backend is closed"
        result = self.submit("closed")
        self.assertEqual((result["state"], result["result"]["backend"]), ("COMPLETED", "node02"))
        self.assertEqual(self.submit("closed"), result)
        self.assertEqual(len(self.b.jobs), 1)
        status = self.client.status()
        self.assertEqual(status["failovers"], 1)
        self.assertEqual(status["backends"][0]["quarantine_reason"], "slot_disconnected")
        self.assertFalse(status["backends"][0]["in_use"])
        self.assertIsNone(self.router.backends[0].sock)

    def test_dead_slot_at_attempt_limit_is_an_infrastructure_failure(self) -> None:
        self.router.max_attempts = 1
        self.a.slot_error = "slot 0 disconnected during step"
        result = self.submit("limited")
        self.assertEqual(result["state"], "INFRA_RETRYABLE")
        self.assertEqual(result["result"]["error"], self.a.slot_error)
        self.assertFalse(self.b.jobs)
        self.assertEqual(self.states()["node01"], "quarantined")

    def test_preflight_prefers_another_host_over_second_slot_on_failed_host(self) -> None:
        self.c.budget = "2160"
        self.config["backends"][1]["gpu_host"] = "node01"
        self.assertTrue(self.reload()["ok"])
        self.a.stop()
        self.assertEqual(self.submit("prefer-other", hand="hand")["backend_id"], "node03")
        self.assertFalse(self.b.jobs)

    def test_hand_filter_and_explicit_digest_conflicts(self) -> None:
        self.config["backends"][0]["hands"] = ["other"]
        self.assertTrue(self.reload()["ok"])
        payload = dict(op="dev_replay", case=dict(hand="hand"))
        req = dict(operation_id="bound", payload=payload, wait_ms=1000)
        result = self.client.call("submit", request_digest="one", **req)
        self.assertEqual(result["backend_id"], "node02")
        conflict = self.client.call("submit", request_digest="two", **req)
        self.assertEqual(conflict["error"], "operation_id_conflict")
        self.assertFalse(self.a.jobs)
        self.assertEqual(len(self.b.jobs), 1)

    def test_interactive_lease_keepalive_auth_and_loss(self) -> None:
        start = dict(op="start_episode", case=dict(hand="hand", split="train"), interactive=True, lease_s=12)
        lease = self.client.lease_open("hand", owner_id="trainer", lease_s=12, payload=start)
        auth = lease["lease_id"], lease["lease_token"]
        payload = dict(op="gateway_op", episode_id=lease["result"]["episode_id"], request={})
        self.assertEqual(self.client.lease_call(*auth, payload)["reply"], "gateway_op")
        self.assertEqual(self.client.lease_call(auth[0], "wrong", payload)["error"], "invalid_lease_token")
        self.assertEqual(self.client.status()["active_leases"], 1)
        self.assertEqual(self.submit("other")["backend_id"], "node02")
        expiry = self.client.lease_keepalive(*auth, lease_s=800)["expires_at"]
        self.assertTrue(299 < expiry - time.time() <= 300)
        self.assertTrue(self.a.extended.wait(6))
        self.a.stop()
        lost = self.client.lease_call(*auth, payload)
        self.assertEqual(lost["error"], "lease_lost")
        self.assertEqual(lost["error_type"], "BridgeTransportError")
        self.assertEqual(lost["lease_id"], auth[0])
        self.assertEqual(lost["backend_id"], "node01")
        self.assertEqual(lost["reopen_recipe"]["op"], "lease_open")
        self.assertEqual(self.client.lease_call(*auth, payload), lost)
        self.assertEqual(self.client.lease_call(auth[0], "wrong", payload)["error"], "invalid_lease_token")
        self.assertEqual(self.client.status()["active_leases"], 0)
        self.assertEqual(len(self.b.jobs), 1)

    def test_lease_context_close_and_expiry(self) -> None:
        with self.client.lease_endpoint("hand") as endpoint:
            start = endpoint.call(dict(op="start_episode", interactive=True, lease_s=30))
            self.assertTrue(endpoint.call(dict(op="finish_interactive", episode_id=start["episode_id"]))["ok"])
        self.assertEqual(self.states()["node01"], "ready")
        lease = self.client.lease_open("hand", lease_s=0.08, keepalive_active=False)
        eventually(lambda: not self.client.status()["active_leases"])
        self.assertEqual(self.client.lease_close(lease["lease_id"], lease["lease_token"])["error"], "lease_lost")

    def test_priority_cancel_deduplication_conflict_and_wal_restart(self) -> None:
        self.client.drain_host("node02")
        self.client.submit(dict(op="dev_replay", block=True), operation_id="block")
        self.assertTrue(self.a.entered.wait(1))
        for name in ("broad", "dev_replay", "interactive", "render"):
            payload = dict(op="dev_replay", name=name)
            reply = self.client.submit(payload, operation_id=name, priority=name)
            self.assertIn("queued_at", reply)
            self.assertEqual(self.client.submit(payload, operation_id=name), reply)
        self.assertEqual(self.client.cancel("render")["state"], "CANCELLED")
        self.assertEqual(self.client.status()["queue_depth_by_priority"]["broad"], 1)
        self.a.release.set()
        self.assertEqual(self.client.poll("broad", wait_ms=1500)["state"], "COMPLETED")
        self.assertEqual([j["name"] for j in self.a.jobs[1:]], ["dev_replay", "interactive", "broad"])
        payload = dict(op="dev_replay", name="broad")
        self.assertEqual(self.client.submit(payload, operation_id="broad")["state"], "COMPLETED")
        self.assertEqual(self.submit("broad")["error"], "operation_id_conflict")
        self.assertFalse(self.client.submit(payload, operation_id="broad", release="new")["ok"])
        self.assertEqual(self.submit("failure", fail=True)["state"], "POLICY_FAILURE")
        self.stop()
        self.start()
        self.assertEqual(self.client.submit(payload, operation_id="broad")["state"], "COMPLETED")
        self.assertEqual(len(self.a.jobs), 5)

    def test_atomic_reload_role_and_hand_isolation(self) -> None:
        self.config["backends"][1]["role_tag"] = "sealed"
        self.assertFalse(self.reload()["ok"])
        self.config["backends"][1]["role_tag"] = "any"
        self.assertFalse(self.reload()["ok"])
        self.config["backends"][1]["role_tag"] = "modular"
        self.assertTrue(self.reload()["ok"])
        self.client.drain_host("node01")
        self.assertEqual(self.submit("train")["state"], "INFRA_RETRYABLE")
        self.assertFalse(self.b.jobs)
        self.assertFalse(self.client.submit(dict(op="eval_episode", split="train"),
                                            role="sealed", operation_id="mismatch")["ok"])
        self.assertFalse(self.client.submit(dict(op="dev_replay"), role="sealed", operation_id="denied")["ok"])
        self.assertEqual(self.client.submit_and_wait(dict(op="dev_replay"), role="modular",
                         operation_id="isolated")["backend_id"], "node02")
        self.assertEqual(self.submit("bad-hand", hand="other")["state"], "INFRA_RETRYABLE")
        self.config_file.write_text("{")
        self.assertFalse(self.client.reload()["ok"])
        self.assertEqual(self.states()["node01"], "draining")
        self.config["backends"].pop(1)
        self.assertTrue(self.reload()["ok"])
        self.assertEqual(self.states()["node01"], "draining")
        self.assertEqual(self.submit("again")["state"], "INFRA_RETRYABLE")
        self.assertEqual(len(self.b.jobs), 1)

    def test_owner_role_checks_cover_duplicate_submit_cancel_and_poll(self):
        self.client.drain_host("node02")
        self.client.submit(dict(op="dev_replay", block=True), operation_id="running")
        self.assertTrue(self.a.entered.wait(1))
        payload = dict(op="dev_replay")
        self.client.submit(payload, operation_id="bound", owner_id="owner")
        for fields in (dict(tenant="stranger"), dict(role="modular", tenant="owner")):
            self.assertFalse(self.client.submit(payload, operation_id="bound", **fields)["ok"])
            self.assertFalse(self.client.poll("bound", **fields)["ok"])
            self.assertFalse(self.client.cancel("bound", **fields)["ok"])
        self.assertEqual(self.client.poll("bound", tenant="owner")["state"], "SUBMITTED")
        self.assertEqual(self.client.cancel("bound", owner_id="owner")["state"], "CANCELLED")
        with self.assertRaises(ValueError):
            FleetRouter(self.root / "other", self.config, allowed_roles={"sealed", "train"})
        link = self.root / "linked"
        link.symlink_to(self.root / "ops.db")
        with self.assertRaises(OSError):
            FleetRouter(self.root / "other", self.config, state_db=link)
        self.assertEqual((self.root / "ops.db").stat().st_mode & 0o777, 0o600)

    def test_breaker_recovery_retains_queued_job(self):
        self.client.drain_host("node02")
        with self.router.cv:
            self.router.backends[0].retry_at = time.monotonic() + .25
        self.client.submit(dict(op="dev_replay"), operation_id="queued")
        self.assertEqual(self.client.poll("queued", wait_ms=50)["state"], "SUBMITTED")
        self.assertEqual(self.client.poll("queued", wait_ms=1500)["state"], "COMPLETED")

    def test_client_traffic_renews_without_interactive_default(self):
        with self.client.lease_endpoint("hand", lease_s=15) as endpoint:
            start = endpoint.call(dict(op="start_episode", lease_s=15))
            lease = self.router.leases[endpoint.lease_id]
            self.assertFalse(lease.interactive)
            self.assertFalse(self.client.lease_call([], endpoint.lease_token, dict(op="ping"))["ok"])
            with self.router.cv:
                lease.public["expires_at"] = time.time() + 1
            self.assertTrue(endpoint.call(dict(op="ping"))["ok"])
            self.assertGreater(lease.public["expires_at"], time.time() + 13)
            endpoint.call(dict(op="extend_lease", lease_s=40, episode_id=start["episode_id"]))
            self.assertGreater(lease.public["expires_at"], time.time() + 38)

    def test_draining_finishes_inflight_and_prevents_new_dispatches(self) -> None:
        self.client.submit(dict(op="dev_replay", block=True), operation_id="running")
        self.assertTrue(self.a.entered.wait(1))
        with ThreadPoolExecutor() as pool:
            drained = pool.submit(self.client.drain_host, "node01")
            eventually(lambda: self.states()["node01"] == "draining")
            self.assertFalse(drained.done())
            self.assertEqual(self.submit("new")["backend_id"], "node02")
            self.a.release.set()
            self.assertEqual(drained.result(2)["state"], "READY")
        self.assertEqual(self.client.poll("running")["state"], "COMPLETED")
        self.assertEqual(len(self.a.jobs), 1)

    def test_round_robin_with_a_single_slot_and_a_noisy_tenant(self) -> None:
        self.client.drain_backend("node02")
        self.client.submit(dict(op="eval_episode", block=True), operation_id="busy", tenant="noisy")
        self.assertTrue(self.a.entered.wait(1))
        for name in ("first", "second", "third", "quiet"):
            self.client.submit(dict(op="eval_episode", name=name), operation_id=name,
                               tenant="quiet" if name == "quiet" else "noisy")
        self.a.release.set()
        self.assertEqual(self.client.poll("third", tenant="noisy", wait_ms=1500)["state"], "COMPLETED")
        self.assertEqual([job["name"] for job in self.a.jobs[1:]], ["quiet", "first", "second", "third"])

    def test_reload_retires_inflight_backend_and_probes_replacement(self) -> None:
        self.client.submit(dict(op="eval_episode", block=True), operation_id="running")
        self.assertTrue(self.a.entered.wait(1))
        self.config["backends"].pop(0)
        self.c.budget = "2160"
        self.assertTrue(self.reload()["ok"])
        self.assertEqual(self.states(), dict(node01="draining", node02="ready", node03="ready"))
        self.a.release.set()
        self.assertEqual(self.client.poll("running", wait_ms=1000)["state"], "COMPLETED")
        self.assertNotIn("node01", self.states())
        self.assertEqual(self.submit("new")["backend_id"], "node02")

    def test_undrain_backend_restores_maintained_backend_to_ready(self) -> None:
        drained = self.client.call("drain_backend", backend_id="node01")
        self.assertEqual(drained["state"], "READY")
        self.assertEqual(self.states()["node01"], "draining")
        self.assertTrue(self.reload()["ok"])
        self.assertEqual(self.states()["node01"], "draining")
        restored = self.client.call("undrain_backend", backend_id="node01")
        self.assertTrue(restored["ok"])
        self.assertEqual(self.states()["node01"], "ready")

    def test_long_timeout_consecutive_failures_trip_breaker(self) -> None:
        backend = self.router.backends[0]
        self.router.timeout_s = 360.0
        now = time.monotonic()
        with self.router.cv:
            backend.failures.clear()
            backend.failures.append(now - 300.0)
        self.router._failure(backend)
        self.assertEqual(backend.state, "breaker_open")


class TrackerTests(unittest.TestCase):
    def test_persistence_failure_releases_pending_waiters(self):
        tracker = AsyncJobTracker("old")
        future = Future()
        tracker.pending["missing"] = future
        with self.assertRaises(KeyError):
            tracker._finish("missing", future)
        self.assertFalse(tracker.pending)
        tracker.close()

    def test_tracker_bound_and_only_pending_eval_superseded(self):
        tracker = AsyncJobTracker("old", max_pending=2)
        self.addCleanup(tracker.close)
        completed = tracker.submit(lambda: 1, wait_ms=1000)
        replay, evaluation = Future(), Future()
        self.addCleanup(replay.cancel)
        self.addCleanup(evaluation.cancel)
        preview = tracker.dev_replay_batch(replay)
        pending = tracker.submit(evaluation)
        with self.assertRaisesRegex(RuntimeError, "too many queued jobs"):
            tracker.submit(lambda: 1)
        tracker.set_incumbent("new")
        self.assertEqual(tracker.current_incumbent(), "new")
        self.assertTrue(tracker.poll(pending["job_id"])["superseded"])
        for job in (completed, preview):
            self.assertFalse(tracker.poll(job["job_id"])["superseded"])

    def test_obsolete_future_and_receipts_survive_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "receipts.db"
            tracker = AsyncJobTracker("first", state_db=db)
            future = Future()
            pending = tracker.eval_submit(future, wait_ms=1)
            self.assertEqual(pending["status"], "pending")
            tracker.set_incumbent("next")
            future.set_result({"score": 2})
            done = tracker.poll(pending["job_id"])
            self.assertTrue(done["superseded"])
            self.assertEqual(done["result"], {"score": 2})
            current = tracker.dev_replay_batch(lambda: [1], wait_ms=500)
            self.assertFalse(current["superseded"])
            self.assertEqual(current["status"], "completed")
            tracker.close()
            reopened = AsyncJobTracker("next", state_db=db)
            self.assertEqual(reopened.poll(done["job_id"]), done)
            reopened.close()

import hashlib
import io
import json
import os
import socket
import struct
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import Event, Lock
from unittest.mock import Mock, patch

from dg_contracts import (
    ActionChunk, ActionReceipt, BoundaryViolationError, BudgetExceededError,
    ExecutionBudget, ExecutionMode, GatewayEndpoint, InvalidContractError,
    ObservationFrame, ObservationTrack, ReplayTokenError, StaleObservationError,
    SensorFrameView, TaskId, TaskPublicSpec, UnauthorizedToolError, to_json_dict,
)
from dg_gateway import GatewaySession, McpJsonRpcServer, UdsMcpBroker


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.time = 0
        self.steps = 0
        self.reads = 0
        self.reasons = []
        self.events = []
        self.spec = TaskPublicSpec(
            TaskId.T1, "ep", ("target",), (), (), ("right",), ("a", "b"),
            ((-1., 1.), (0., 1.)), 10., ObservationTrack.G0, ExecutionMode.FROZEN_POLICY,
            ExecutionBudget(5, 2, 2.),
        )
        self.session = self.make_session()
        self.chunk = ActionChunk("a", 0, ((0., 0.), (1., 1.)), 0.2)

    def audit(self, kind, payload):
        self.events.append((kind, payload))

    def make_session(self, apply=None, **limits):
        spec = replace(self.spec, budget=replace(self.spec.budget, **limits))
        return GatewaySession(spec, "secret", self.read, apply or self.apply,
                              self.reasons.append, clock=lambda: self.time, audit_sink=self.audit)

    def read(self, seq, budget):
        self.reads += 1
        return ObservationFrame(seq, self.steps / 10, self.spec.track, "sim", True, {}, (), (), (), budget)

    def apply(self, chunk, steps):
        self.steps += steps
        return ActionReceipt(chunk.action_id, True, self.steps, "accepted")

    def test_compact_audit_preserves_full_sensor_buffers_on_policy_wire(self):
        spec = replace(self.spec, track=ObservationTrack.ORACLE_CLOUD)
        raw = struct.pack("<fff", .1, .2, .3) * 8192
        sensor = SensorFrameView("target_0", (1, 8192, 3), "surface",
                                 target_xyz_f32le=raw, environment_xyz_f32le=raw * 4)

        def read(seq, budget):
            return replace(self.read(seq, budget), track=spec.track, sensors=(sensor,))

        for enabled in (True, False):
            session = GatewaySession(spec, "fixture", read, self.apply, self.reasons.append,
                                     cloud_receipts=enabled)
            frame = session.read_observation()
            self.assertEqual(frame.sensors, (sensor,))
            self.assertEqual(frame, session.read_observation())
            observations, _, _ = session.export_audit()
            self.assertEqual(len(observations), 1)
            wire = to_json_dict(frame)
            self.assertEqual(observations[0]["remaining_budget"], wire["remaining_budget"])
            if enabled:
                view, = observations[0]["sensors"]
                self.assertNotIn("target_xyz_f32le", view)
                self.assertNotIn("environment_xyz_f32le", view)
                self.assertEqual(view["xyz_receipt"]["target"]["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(view["xyz_receipt"]["environment"]["bytes"], len(raw) * 4)
                self.assertLess(len(json.dumps(observations)), 2048)
            else:
                self.assertEqual(observations[0], wire)

    def test_token_lifetime(self):
        self.assertIsInstance(self.session, GatewayEndpoint)
        self.session.verify_token("secret")
        for token in ("bad", None, "字"):
            with self.assertRaises(ReplayTokenError):
                self.session.verify_token(token)
        self.session.revoke()
        for fn in (self.session.describe_task, self.session.read_observation,
                   lambda: self.session.verify_token("secret"), lambda: self.session.submit_action(self.chunk)):
            with self.assertRaises(ReplayTokenError):
                fn()

    def test_idempotent_reads_and_actions(self):
        frame = self.session.read_observation()
        self.time += 0.2
        self.assertEqual(frame, self.session.read_observation())
        self.assertEqual((self.reads, self.steps), (1, 0))
        receipt = self.session.submit_action(self.chunk)
        self.assertIs(receipt, self.session.submit_action(self.chunk))
        self.assertEqual(self.steps, 2)
        next_frame = self.session.read_observation()
        self.assertEqual(next_frame.obs_seq, 1)
        self.assertEqual(next_frame.remaining_budget, ExecutionBudget(3, 1, 1.8))
        obs, actions, _ = self.session.export_audit()
        self.assertEqual((len(obs), len(actions)), (2, 1))
        with self.assertRaises(BoundaryViolationError):
            self.session.submit_action(replace(self.chunk, duration_s=0.3))

    def test_rejected_action_preserves_frame_and_budget(self):
        calls = []

        def reject(chunk, steps):
            calls.append(chunk)
            return ActionReceipt(chunk.action_id, False, 0, "rejected")

        session = self.make_session(reject)
        frame = session.read_observation()
        receipt = session.submit_action(self.chunk)
        self.assertFalse(receipt.accepted)
        self.assertIs(receipt, session.submit_action(self.chunk))
        self.assertEqual(calls, [self.chunk])
        self.assertEqual([(p["accepted"], p["idempotent_hit"]) for k, p in self.events[1:]],
                         [(False, False), (False, True)])
        self.assertEqual(frame, session.read_observation())
        self.assertEqual(session.export_audit()[1], ())

    def test_uncertain_step_revokes_before_retry(self):
        def fail(chunk, steps):
            raise RuntimeError("step failed")

        session = GatewaySession(self.spec, "token", self.read, fail, self.reasons.append)
        with self.assertRaises(RuntimeError):
            session.submit_action(self.chunk)
        with self.assertRaises(ReplayTokenError):
            session.submit_action(self.chunk)

    def test_stale_and_future(self):
        self.session.submit_action(self.chunk)
        for seq in (0, 2):
            with self.assertRaises(StaleObservationError):
                self.session.submit_action(replace(self.chunk, action_id="b", obs_seq=seq))
        self.assertEqual(self.steps, 2)

    def test_bad_joint_rows(self):
        for change in (dict(targets_rad=((0.,),)), dict(targets_rad=((0., 1.), (0., -1.))),
                       dict(robot_ids=("left",)), dict(joint_names=("b", "a"))):
            with self.assertRaises(BoundaryViolationError):
                self.session.submit_action(replace(self.chunk, **change))
        self.assertEqual(self.steps, 0)

    def test_max_steps(self):
        with self.assertRaisesRegex(BudgetExceededError, "action exceeds remaining steps"):
            self.session.submit_action(replace(self.chunk, targets_rad=((0., 1.),), duration_s=0.6))
        self.assertEqual(self.events[-1][0], "tool_denied")
        self.session.verify_token("secret")
        last = replace(self.chunk, targets_rad=((0., 1.),), duration_s=0.5)
        receipt = self.session.submit_action(last)
        self.assertIs(receipt, self.session.submit_action(last))
        self.assertEqual(self.steps, 5)
        self.assertEqual(self.session.peek_budget().max_steps, 0)
        with self.assertRaises(BudgetExceededError):
            self.session.submit_action(replace(self.chunk, action_id="b", obs_seq=1))
        with self.assertRaises(ReplayTokenError):
            self.session.read_observation()

    def test_max_actions(self):
        self.session.submit_action(self.chunk)
        second = replace(self.chunk, action_id="b", obs_seq=1)
        receipt = self.session.submit_action(second)
        self.assertIs(receipt, self.session.submit_action(second))
        self.assertTrue(self.events[-1][1]["idempotent_hit"])
        self.assertEqual(self.session.peek_budget().max_actions, 0)
        with self.assertRaises(BudgetExceededError):
            self.session.submit_action(replace(second, action_id="c", obs_seq=2))
        with self.assertRaises(ReplayTokenError):
            self.session.submit_action(second)

    def test_exhausted_snapshots_are_available_without_projecting_invalid_frames(self):
        for limit, value in (("max_steps", 2), ("max_actions", 1)):
            with self.subTest(limit=limit):
                session = self.make_session(**{limit: value})
                session.submit_action(self.chunk)
                with self.assertRaises(BudgetExceededError):
                    session.read_observation()
                self.assertEqual(getattr(session.peek_budget(), limit), 0)
                self.assertEqual(self.reads, 0)
                with self.assertRaises(ReplayTokenError):
                    session.verify_token("secret")

    def test_wall_deadline(self):
        self.session.read_observation()
        self.time = 2
        self.assertEqual(self.session.peek_budget().max_wall_s, 0)
        self.session.verify_token("secret")
        with self.assertRaises(BudgetExceededError):
            self.session.describe_task()
        with self.assertRaises(ReplayTokenError):
            self.session.submit_action(self.chunk)
        with self.assertRaises(ReplayTokenError):
            self.session.read_observation()
        self.assertEqual([kind for kind, _ in self.events], ["tool_call"] + ["tool_denied"] * 3)

    def test_max_tool_calls_and_hz_validation(self):
        with self.assertRaises(InvalidContractError):
            GatewaySession(self.spec, "token", self.read, self.apply, self.reasons.append, hz=0.0)
        limited_spec = replace(self.spec, budget=ExecutionBudget(5, 4, 2.0, max_tool_calls=2))
        limited = GatewaySession(limited_spec, "token", self.read, self.apply, self.reasons.append)
        limited.describe_task()
        self.assertEqual(limited.read_observation().remaining_budget.max_tool_calls, 0)
        with self.assertRaises(BudgetExceededError):
            limited.describe_task()
        with self.assertRaises(ReplayTokenError):
            limited.read_observation()

    def test_five_dimensional_snapshot_cached_reads_and_counts(self):
        session = self.make_session(max_tool_calls=4, max_tokens=20)
        self.assertEqual(session.record_token_usage(4, 3, tokens_cached=2, tokens_cache_write=1,
                                                    tokens_reasoning=2), 7)
        self.time = 0.5
        frame = session.read_observation()
        self.assertEqual(frame.remaining_budget, ExecutionBudget(5, 2, 1.5, 13, 3))
        self.time = 1
        cached = session.read_observation()
        self.assertEqual(cached, frame)
        self.assertIsNot(cached, frame)
        self.assertEqual([p["cached"] for k, p in self.events], [False, True])
        session.submit_action(self.chunk)
        self.assertEqual(session.peek_budget(), ExecutionBudget(3, 1, 1., 13, 1))
        counts = session.tool_call_counts()
        self.assertEqual(counts, {"total": 3, "denied": 0, "by_tool": {"observation.read": 2, "action.submit": 1}})
        counts["by_tool"].clear()
        self.assertEqual(session.tool_call_counts()["by_tool"]["observation.read"], 2)
        session.submit_action(self.chunk)
        with self.assertRaises(BudgetExceededError):
            session.submit_action(self.chunk)
        self.assertEqual(session.tool_call_counts()["denied"], 1)

    def test_token_accounting_validation_exact_limit_and_revocation(self):
        session = self.make_session(max_tokens=5)
        for field in ("tokens_in", "tokens_out", "tokens_cached", "tokens_cache_write", "tokens_reasoning"):
            for value in (-1, True, 0.5, "1"):
                with self.subTest(field=field, value=value), self.assertRaises(InvalidContractError):
                    session.record_token_usage(**{"tokens_in": 0, "tokens_out": 0, field: value})
        self.assertEqual(session.record_token_usage(1, 2), 3)
        self.assertEqual(session.record_token_usage(1, 1), 5)
        self.assertEqual(session.read_observation().remaining_budget.max_tokens, 0)
        with self.assertRaisesRegex(BudgetExceededError, "token_budget_exhausted"):
            session.record_token_usage(0, 1)
        self.assertEqual(self.events[-1], ("tool_denied", {"reason": "token_budget_exhausted",
                                                          "tokens_used": 6, "max_tokens": 5}))
        self.assertEqual(session.export_audit()[2], "token_budget_exhausted")
        self.assertEqual(session.peek_budget().max_tokens, 0)
        with self.assertRaises(ReplayTokenError):
            session.describe_task()
        self.assertEqual(self.session.record_token_usage(100, 200), 300)
        self.assertEqual(self.session.peek_budget(), self.spec.budget)

    def test_revoke_during_apply_preserves_final_receipt_and_audit(self):
        def final_action(chunk, steps):
            session.revoke()
            return self.apply(chunk, steps)

        session = self.make_session(final_action)
        receipt = session.submit_action(self.chunk)
        self.assertIs(session._receipts["a"][1], receipt)
        self.assertEqual(session.current_obs_seq(), 1)
        self.assertEqual(session.peek_budget(), ExecutionBudget(3, 1, 2.))
        self.assertEqual(session.export_audit()[1], (to_json_dict(self.chunk),))
        self.assertEqual(self.events[-1][0], "tool_call")
        self.assertTrue(self.events[-1][1]["accepted"])
        with self.assertRaises(ReplayTokenError):
            session.submit_action(self.chunk)

    def test_give_up_at_tool_call_ceiling(self):
        session = self.make_session(max_tool_calls=1)
        session.describe_task()
        self.assertTrue(session.give_up("done").terminated_early)
        self.assertEqual(session.peek_budget().max_tool_calls, 0)
        self.assertEqual(session.tool_call_counts()["total"], 2)
        self.assertEqual([(k, p["tool"]) for k, p in self.events],
                         [("tool_call", "task.describe"), ("tool_call", "episode.give_up")])

    def test_give_up(self):
        self.assertTrue(self.session.give_up("halt").terminated_early)
        self.assertEqual(self.reasons, ["halt"])
        self.assertEqual(self.session.export_audit(), ((), (), "halt"))
        with self.assertRaises(ReplayTokenError):
            self.session.give_up("again")

    def rpc(self, server, method, **params):
        return server.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, "secret")

    def test_eval_surface(self):
        server = McpJsonRpcServer(self.session)
        self.assertIn("capabilities", self.rpc(server, "initialize")["result"])
        self.assertEqual(server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, "bad")["error"]["code"],
                         -32001)
        tools = self.rpc(server, "tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools],
                         ["task.describe", "observation.read", "action.submit", "episode.give_up"])
        for name in ("dev.reset", "dev.replay", "dev.inspect_failure", "unknown"):
            with self.assertRaises(UnauthorizedToolError):
                server.call_tool(name, {}, "secret")
            self.assertEqual(self.rpc(server, "tools/call", name=name)["error"]["code"], -32003)
        for name, args in (("task.describe", {}), ("observation.read", {}),
                           ("action.submit", {"chunk": to_json_dict(self.chunk)}),
                           ("episode.give_up", {"reason": "done"})):
            self.assertIn("result", self.rpc(server, "tools/call", name=name, arguments=args))

    def test_dev_surface(self):
        server = McpJsonRpcServer(self.session, True, {"dev.reset": lambda: {"ok": True}})
        self.assertEqual(self.rpc(server, "initialize")["result"]["capabilities"], {"tools": {"listChanged": True}})
        self.assertEqual(len(self.rpc(server, "tools/list")["result"]["tools"]), 7)
        self.assertEqual(server.call_tool("dev.reset", {}, "secret"), {"ok": True})

    def test_rpc_distinguishes_bad_parameters_from_internal_errors(self):
        handler = Mock()
        server = McpJsonRpcServer(self.session, True, {"dev.reset": handler})
        invalid = {"code": -32602, "message": "Invalid params"}
        self.assertEqual(self.rpc(server, "tools/call")["error"], invalid)
        for field in ("action_id", "obs_seq", "targets_rad", "duration_s"):
            chunk = to_json_dict(self.chunk)
            del chunk[field]
            self.assertEqual(self.rpc(server, "tools/call", name="action.submit", arguments={"chunk": chunk})["error"],
                             invalid)
        for exc in (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            with self.subTest(exc=exc):
                handler.side_effect = exc("private detail")
                error = self.rpc(server, "tools/call", name="dev.reset")["error"]
                if exc in (ValueError, TypeError):
                    self.assertEqual(error, invalid)
                else:
                    self.assertEqual(error, {"code": -32603, "message": "Internal error", "data": {"type": exc.__name__}})

    def test_mcp_lifecycle_and_authenticated_notifications(self):
        server = McpJsonRpcServer(self.session, audit_sink=self.audit)
        for version in ("2024-11-05", "future"):
            initialized = self.rpc(server, "initialize", protocolVersion=version)["result"]
            self.assertEqual(initialized["protocolVersion"], "2024-11-05")
            self.assertEqual(initialized["capabilities"], {"tools": {}})
            self.assertIn("name", initialized["serverInfo"])
        self.assertEqual(self.rpc(server, "ping")["result"], {})
        for method in ("notifications/initialized", "ping", "unknown", "tools/call"):
            notification = {"jsonrpc": "2.0", "method": method}
            self.assertIsNone(server.handle(notification, "secret"))
            self.assertIsNone(server.handle(notification, "incorrect"))
            self.assertEqual(self.events[-1][0], "tool_denied")
        self.assertEqual(self.session.tool_call_counts()["total"], 0)
        self.assertNotIn("incorrect", json.dumps(self.events))

    def test_tool_aliases_and_schema(self):
        with self.assertRaises(ValueError):
            McpJsonRpcServer(self.session, tool_name_style="other")
        server = McpJsonRpcServer(self.session, tool_name_style="underscore")
        tools = self.rpc(server, "tools/list")["result"]["tools"]
        schemas = {tool["name"]: tool["inputSchema"] for tool in tools}
        self.assertEqual(list(schemas), ["task_describe", "observation_read", "action_submit", "episode_give_up"])
        for name in schemas:
            self.assertRegex(name, "^[a-zA-Z0-9_-]{1,64}$")
        action = schemas["action_submit"]
        self.assertEqual(action["required"], ["chunk"])
        chunk = action["properties"]["chunk"]
        self.assertEqual(set(chunk["required"]), {"action_id", "obs_seq", "targets_rad", "duration_s"})
        self.assertEqual(set(chunk["properties"]), set(to_json_dict(self.chunk)))
        self.assertEqual(chunk["properties"]["targets_rad"]["items"]["items"]["type"], "number")
        self.assertEqual(schemas["episode_give_up"]["required"], ["reason"])
        self.assertEqual(schemas["episode_give_up"]["properties"]["reason"]["type"], "string")
        self.assertEqual(server.call_tool("task.describe", {}, "secret"), self.spec)
        self.assertEqual(server.call_tool("task_describe", {}, "secret"), self.spec)
        self.assertEqual(server.call_tool("observation_read", {}, "secret").obs_seq, 0)
        self.assertTrue(server.call_tool("action_submit", {"chunk": to_json_dict(self.chunk)}, "secret").accepted)
        self.assertTrue(server.call_tool("episode_give_up", {"reason": "halt"}, "secret").terminated_early)

    def test_rpc_error_codes_and_sequence_recovery(self):
        server = McpJsonRpcServer(self.session)

        def submit(chunk):
            return self.rpc(server, "tools/call", name="action_submit", arguments={"chunk": to_json_dict(chunk)})

        self.assertIn("result", submit(self.chunk))
        stale = submit(replace(self.chunk, action_id="b"))["error"]
        self.assertEqual(stale["code"], -32005)
        self.assertEqual(stale["data"], {"current_obs_seq": 1})
        self.assertEqual(submit(replace(self.chunk, duration_s=0.3))["error"]["code"], -32002)
        self.assertEqual(self.rpc(server, "tools/call", name="dev_reset")["error"]["code"], -32003)
        self.time = 2
        self.assertEqual(submit(self.chunk)["error"]["code"], -32004)
        self.assertEqual(self.rpc(server, "tools/list")["error"]["code"], -32001)
        self.assertEqual([k for k, p in self.events], ["tool_call"] + ["tool_denied"] * 4)

    def test_rpc_audits_invalid_params_denials_and_digests_without_secrets(self):
        logs = []
        server = McpJsonRpcServer(self.session, audit_sink=lambda kind, payload: logs.append((kind, payload)))
        self.assertIn("result", self.rpc(server, "tools/list", token="client-token"))
        for args in ([], {"chunk": {}}, {"chunk": {**to_json_dict(self.chunk), "obs_seq": True}}):
            self.assertEqual(self.rpc(server, "tools/call", name="action.submit", arguments=args)["error"]["code"],
                             -32602)
        with self.assertRaises(UnauthorizedToolError):
            server.call_tool("dev.reset", {}, "secret")
        self.assertEqual(server.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"}, "incorrect")["error"]["code"],
                         -32001)
        self.assertEqual(self.rpc(server, "tools/call", name="episode.give_up",
                                  arguments={"reason": "private", "extra": 1})["error"]["code"], -32602)
        self.assertEqual([kind for kind, _ in logs], ["tool_call"] + ["tool_denied"] * 6)
        for kind, event in logs:
            self.assertGreaterEqual(event["latency_ms"], 0)
            self.assertRegex(event["args_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(logs[-1][1]["args_sha256"], hashlib.sha256(b'{"extra":1,"reason":"private"}').hexdigest())
        for secret in ("secret", "client-token", "incorrect", "private"):
            self.assertNotIn(secret, json.dumps(logs))
        limited = McpJsonRpcServer(self.session, max_frame_bytes=32)
        self.assertEqual(self.rpc(limited, "tools/list")["error"]["code"], -32600)


class NotificationDeadlineTests(unittest.TestCase):
    def test_full_socket_buffer_is_dropped_by_deadline(self):
        broker = UdsMcpBroker(Mock(), "key", "unused")
        sender, peer = socket.socketpair()
        with sender, peer:
            broker._writers[sender] = Lock()
            send = socket.socket.send

            def check_mode(client, view, flags):
                self.assertIsNone(client.gettimeout())
                self.assertEqual(flags, socket.MSG_DONTWAIT)
                return send(client, view, flags)

            with patch.object(socket.socket, "send", check_mode):
                self.assertEqual(broker.send_notification("ping"), 1)
                self.assertEqual(json.loads(peer.recv(1024))["method"], "ping")
            with self.assertRaises(BlockingIOError):
                while True:
                    sender.send(b"x" * 8192, socket.MSG_DONTWAIT)
            started = time.monotonic()
            self.assertEqual(broker.send_notification("ping"), 0)
            self.assertLessEqual(time.monotonic() - started, 2.2)
            self.assertNotIn(sender, broker._writers)
            self.assertIsNone(sender.gettimeout())


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.path = Path("broker/mcp.sock")
        self.server = Mock(spec=McpJsonRpcServer)
        self.server.handle.return_value = {"jsonrpc": "2.0", "id": 4, "result": {}}
        self.pending = Queue()
        self.socket_type = socket.socket
        self.listener = Mock(spec=self.socket_type)
        self.listener.accept.side_effect = self.accept
        self.listener.close.side_effect = lambda: self.pending.put(None)
        self.factory = self.enterContext(patch("dg_gateway.transport.socket.socket", return_value=self.listener))
        self.mkdir = self.enterContext(patch.object(Path, "mkdir", autospec=True))
        self.chmod = self.enterContext(patch.object(Path, "chmod", autospec=True))
        self.unlink = self.enterContext(patch.object(Path, "unlink", autospec=True))
        self.enterContext(patch.object(Path, "lstat", return_value=os.stat_result((0,) * 10)))

    def accept(self):
        client = self.pending.get()
        if client is None:
            raise OSError("closed")
        return client, ""

    def start(self, **options):
        broker = UdsMcpBroker(self.server, "episode-secret", self.path, **options)
        self.addCleanup(broker.close)
        self.assertEqual(broker.start(), self.path)
        return broker

    def peer(self, data, uid=None):
        client = Mock(spec=self.socket_type)
        client.getsockopt.return_value = struct.pack("iII", os.getpid(), os.getuid() if uid is None else uid, 0)
        client.makefile.return_value = io.BytesIO(data)
        client.closed = Event()
        client.close.side_effect = client.closed.set
        return client

    def connect(self, data, *, uid=None):
        client = self.peer(data, uid)
        self.pending.put(client)
        self.assertTrue(client.closed.wait(2))
        return client

    def test_permissions_concurrent_clients_and_shutdown(self):
        broker = self.start(allowed_pgid_fn=os.getpgrp)
        self.assertEqual(broker.start(), broker.socket_path)
        self.factory.assert_called_once_with(socket.AF_UNIX, socket.SOCK_STREAM)
        self.mkdir.assert_called_once_with(self.path.parent, mode=0o700, parents=True, exist_ok=True)
        self.listener.bind.assert_called_once_with(str(self.path))
        self.chmod.assert_called_once_with(self.path, 0o600)
        idle = self.peer(b"")
        blocked = Event()
        released = Event()

        def wait_for_shutdown(limit):
            blocked.set()
            released.wait(3)
            return b""

        idle.makefile.return_value.readline = wait_for_shutdown
        idle.shutdown.side_effect = lambda how: released.set()
        self.pending.put(idle)
        self.assertTrue(blocked.wait(2))
        client = self.connect(b'{"jsonrpc":"2.0","id":4,"method":"ping","token":"bad","params":{"token":"bad"}}\n')
        client.sendall.assert_called_once_with(b'{"jsonrpc":"2.0","id":4,"result":{}}\n')
        self.server.handle.assert_called_once_with({"jsonrpc": "2.0", "id": 4, "method": "ping", "params": {}},
                                                   token="episode-secret")
        broker.close()
        broker.close()
        idle.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        idle.close.assert_called()
        self.listener.close.assert_called_once()
        self.unlink.assert_called_once_with(self.path)

    def test_notifications_and_sequential_clients(self):
        self.server.handle.side_effect = [None, self.server.handle.return_value, self.server.handle.return_value]
        self.start(allowed_pgid_fn=None)
        ping = b'{"jsonrpc":"2.0","id":4,"method":"ping"}\n'
        first = self.connect(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n' + ping)
        second = self.connect(ping)
        for client in (first, second):
            client.sendall.assert_called_once_with(b'{"jsonrpc":"2.0","id":4,"result":{}}\n')
        self.assertEqual(self.server.handle.call_count, 3)

    def test_broadcast_serializes_with_responses_and_drops_broken_writers(self):
        broker = self.start(allowed_pgid_fn=os.getpgrp)
        method = "notifications/tools/list_changed"
        self.assertEqual(broker.send_notification(method), 0)
        self.enterContext(patch("dg_gateway.transport.select.select", side_effect=lambda r, w, x, t: ([], w, [])))
        writing, release, notified = Event(), Event(), Event()

        def send(frame):
            if "id" in json.loads(frame):
                writing.set()
                release.wait(3)
            else:
                notified.set()

        def connect_idle(ping):
            client = self.peer(b"")
            ready, done = Event(), Event()
            lines = [b'{"jsonrpc":"2.0","id":4,"method":"ping"}\n'] if ping else []

            def read(limit):
                ready.set()
                if lines:
                    return lines.pop()
                done.wait(5)
                return b""

            client.makefile.return_value.readline = read
            client.shutdown.side_effect = lambda how: done.set()
            def notify(view, flags):
                send(bytes(view))
                return len(view)

            client.send.side_effect = notify
            if ping:
                client.sendall.side_effect = send
            self.pending.put(client)
            self.assertTrue(ready.wait(2))
            return client

        first = connect_idle(True)
        second = connect_idle(False)
        self.assertTrue(writing.wait(2))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(broker.send_notification, method, {"seq": i}) for i in range(2)]
            try:
                self.assertFalse(notified.wait(.1))
            finally:
                release.set()
            self.assertEqual([job.result(timeout=2) for job in jobs], [2, 2])
        for client in (first, second):
            frames = [bytes(call.args[0]) for call in client.send.call_args_list]
            self.assertCountEqual(frames, [
                b'{"jsonrpc":"2.0","method":"notifications/tools/list_changed","params":{"seq":0}}\n',
                b'{"jsonrpc":"2.0","method":"notifications/tools/list_changed","params":{"seq":1}}\n',
            ])
        first.send.side_effect = BrokenPipeError
        self.assertEqual(broker.send_notification(method), 1)
        self.assertTrue(first.closed.wait(2))
        self.assertEqual(broker.send_notification(method), 1)
        self.assertEqual(first.send.call_count, 3)
        second.send.assert_called_with(b'{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}\n',
                                       socket.MSG_DONTWAIT)
        broker.close()
        self.assertEqual(broker.send_notification(method), 0)

    def test_notification_retries_partial_sends_without_changing_reader_mode(self):
        broker = self.start()
        busy, healthy = self.peer(b""), self.peer(b"")
        frame = b'{"jsonrpc":"2.0","method":"ping"}\n'
        healthy.send.side_effect = [InterruptedError, BlockingIOError, 3, len(frame) - 3]
        writer = Lock()
        with writer, patch("dg_gateway.transport._NOTIFICATION_TIMEOUT_S", .05), patch(
                "dg_gateway.transport.select.select", return_value=([], [healthy], [])):
            with broker._clients_lock:
                broker._writers.update({busy: writer, healthy: Lock()})
            self.assertEqual(broker.send_notification("ping"), 1)
        busy.send.assert_not_called()
        busy.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        healthy.settimeout.assert_not_called()
        self.assertEqual(healthy.send.call_count, 4)
        self.assertEqual(healthy.send.call_args.args, (frame[3:], socket.MSG_DONTWAIT))

    def test_fail_closed_when_allowed_pgid_fn_returns_none(self):
        with patch("dg_gateway.transport.sys", platform="linux"), patch.object(socket, "SO_PEERCRED", create=True):
            broker = self.start(allowed_pgid_fn=lambda: None)
            client = self.connect(b'{"jsonrpc":"2.0","id":4,"method":"ping"}\n', uid=os.getuid())
            client.makefile.assert_not_called()
            self.server.handle.assert_not_called()
            broker.close()

    def test_broker_jsonrpc_round_trip_with_revocation(self):
        spec = TaskPublicSpec(
            TaskId.T1, "ep", ("target",), (), (), ("right",), ("a",),
            ((-1., 1.),), 10., ObservationTrack.G0, ExecutionMode.FROZEN_POLICY,
            ExecutionBudget(5, 2, 2., max_tool_calls=1),
        )
        session = GatewaySession(spec, "episode-secret", Mock(), Mock(), Mock(), clock=lambda: 0.)
        self.server = McpJsonRpcServer(session, tool_name_style="underscore")
        self.start()
        client = self.connect(
            b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            b'{"jsonrpc":"2.0","method":"tools/call","id":1,"params":{"name":"task_describe","token":"fake"}}\n'
            b'{"jsonrpc":"2.0","method":"tools/call","id":2,"params":{"name":"episode.give_up",'
            b'"arguments":{"reason":"done"}}}\n'
            b'{"jsonrpc":"2.0","method":"ping","id":3}\n'
        )
        responses = [json.loads(call.args[0]) for call in client.sendall.call_args_list]
        self.assertEqual([reply["id"] for reply in responses], [1, 2, 3])
        self.assertEqual(responses[0]["result"]["structuredContent"], to_json_dict(spec))
        self.assertTrue(responses[1]["result"]["structuredContent"]["terminated_early"])
        self.assertEqual(responses[2]["error"]["code"], -32001)
        self.assertNotIn("episode-secret", json.dumps(responses))

    def test_frame_limit_and_parse_error(self):
        ping = b'{"jsonrpc":"2.0","id":4,"method":"ping"}'
        self.start(max_frame_bytes=len(ping))
        client = self.connect(b'{\n' + ping + b'\n' + ping + b' \n' + ping + b'\n')
        error, result = (json.loads(call.args[0]) for call in client.sendall.call_args_list)
        self.assertEqual(error["error"]["code"], -32700)
        self.assertEqual(result["result"], {})
        self.assertEqual(self.server.handle.call_count, 1)

    def test_rejected_linux_peers_never_reach_server(self):
        with patch("dg_gateway.transport.sys", platform="linux"), patch.object(socket, "SO_PEERCRED", create=True):
            broker = self.start(allowed_pgid_fn=lambda: 999_999_999)
            for uid in (os.getuid() + 1, os.getuid()):
                client = self.connect(b'{"jsonrpc":"2.0","id":4,"method":"ping"}\n', uid=uid)
                client.getsockopt.assert_called_once_with(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
                client.makefile.assert_not_called()
            self.server.handle.assert_not_called()
            broker.close()

    def test_bind_failure_does_not_remove_another_listener(self):
        self.listener.bind.side_effect = OSError("address in use")
        broker = UdsMcpBroker(self.server, "different", self.path)
        with self.assertRaises(OSError):
            broker.start()
        broker.close()
        self.listener.close.assert_called_once()
        self.unlink.assert_not_called()

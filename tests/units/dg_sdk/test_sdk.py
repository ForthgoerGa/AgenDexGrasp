import io
import json
import os
import select
import socket
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from dg_contracts import (
    ActionChunk, BoundaryViolationError, BudgetExceededError, ExecutionBudget, ExecutionMode,
    ObservationFrame, ObservationTrack, ReplayTokenError, StaleObservationError,
    TaskId, TaskPublicSpec, to_json_dict,
)
from dg_sdk import PolicyClient, ReplayGatewayDouble, run_stdio_bridge
from dg_sdk.mcp_bridge import main as bridge_main
from dg_sdk.sandbox_worker import main


class SdkTests(unittest.TestCase):
    def setUp(self):
        budget = ExecutionBudget(2, 1, 1)
        self.spec = TaskPublicSpec(
            TaskId.T1, "test", ("obj",), (), (), ("right",), ("joint1",), ((-1, 1),),
            10, ObservationTrack.G0, ExecutionMode.FROZEN_POLICY, budget,
        )
        self.frame = ObservationFrame(3, 0, self.spec.track, "cpu", True, {}, (), (), (), budget)
        self.gateway = ReplayGatewayDouble(self.spec, [self.frame])
        self.client = PolicyClient(self.gateway)
        self.chunk = ActionChunk("act", 3, ((0.,), (.2,)), .2)

    def test_replay_lifecycle(self):
        self.assertEqual(self.client.describe_task(), self.spec)
        with self.assertRaises(StaleObservationError):
            self.client.submit_action(self.chunk)
        self.assertEqual(self.client.read_observation(), self.frame)
        self.assertEqual(self.client.submit_action(self.chunk).applied_tick, 2)
        self.assertEqual(self.gateway.actions, (self.chunk,))
        with self.assertRaises(ReplayTokenError):
            self.client.submit_action(self.chunk)
        self.client.read_observation()
        with self.assertRaises(BudgetExceededError):
            self.client.submit_action(ActionChunk("other", 3, ((0.,),), .1))
        self.assertEqual(self.client.give_up("stop").steps_executed, 2)
        with self.assertRaises(BoundaryViolationError):
            self.client.read_observation()

    def test_frame_isolation(self):
        self.client.read_observation().uncertainty["x"] = 1
        self.assertEqual(self.client.read_observation().uncertainty, {})

    def test_worker_gateway_error(self):
        with patch("sys.stdin", io.StringIO('{"ok":false,"error":"denied"}\n')), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("dg_sdk.sandbox_worker.EntryPoint.load", return_value=PolicyClient.describe_task):
            self.assertEqual(main([]), 1)
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1]),
                         {"op": "worker_done", "ok": False, "error": "denied"})

    def test_worker_round_trip(self):
        def policy(client):
            client.describe_task()
            client.read_observation()
            client.submit_action(self.chunk)
            return client.give_up("stop")

        self.client.read_observation()
        receipt = self.client.submit_action(self.chunk)
        summary = self.client.give_up("stop")
        replies = [self.spec, self.frame, receipt, summary]
        lines = "".join(json.dumps({"ok": True, "result": to_json_dict(r)})+"\n" for r in replies)
        with patch("sys.stdin", io.StringIO(lines)), patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("dg_sdk.sandbox_worker.EntryPoint.load", return_value=policy):
            self.assertEqual(main(["entries.t1_general:run_episode"]), 0)
        messages = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([m["op"] for m in messages],
                         ["describe_task", "read_observation", "submit_action", "give_up", "worker_done"])
        self.assertEqual(messages[2]["chunk"], to_json_dict(self.chunk))
        self.assertEqual(messages[-1]["summary"], to_json_dict(summary))


def _framed(payload: bytes) -> bytes:
    return f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload


class BridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path("broker.sock")
        peer, endpoint = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        self.peer = self.enterContext(peer)
        self.endpoint = self.enterContext(endpoint)
        self.create = self.enterContext(patch("dg_sdk.mcp_bridge.socket.socket"))
        self.sock = self.create.return_value.__enter__.return_value
        self.sock.fileno.return_value = self.endpoint.fileno()
        self.sock.setblocking.side_effect = self.endpoint.setblocking
        self.sock.send.side_effect = self.endpoint.send
        self.sock.recv.side_effect = self.endpoint.recv
        self.input_closed = threading.Event()
        self.sock.shutdown.side_effect = lambda how: self.input_closed.set()

    def _read_request(self, expected: bytes) -> None:
        received = bytearray()
        while len(received) < len(expected):
            self.assertTrue(select.select([self.peer], [], [], 5)[0])
            chunk = self.peer.recv(len(expected) - len(received))
            self.assertTrue(chunk)
            received.extend(chunk)
        self.assertEqual(received, expected)

    def _exchange(
        self, client: bytes, expected: bytes, replies: bytes, *, limit: int = 1 << 20,
        status: int = 0, flushes: int = 1,
    ) -> bytes:
        output = io.BytesIO()
        flushed = threading.Event()
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))

        def on_flush() -> None:
            if flush.call_count == flushes:
                flushed.set()

        with patch.object(output, "flush", side_effect=on_flush) as flush:
            result = pool.submit(
                run_stdio_bridge, self.path, stdin=io.BytesIO(client), stdout=output,
                max_frame_bytes=limit,
            )
            self._read_request(expected)
            self.assertTrue(self.input_closed.wait(5))
            self.sock.shutdown.assert_called_once_with(socket.SHUT_WR)
            self.assertFalse(select.select([self.peer], [], [], 0)[0])
            self.peer.sendall(replies)
            if flushes:
                self.assertTrue(flushed.wait(5))
                self.peer.close()
            self.assertEqual(result.result(timeout=5), status)
            self.assertEqual(flush.call_count, flushes)
        self.create.assert_called_once_with(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect.assert_called_once_with(str(self.path))
        return output.getvalue()

    def test_ndjson_notifications_and_pipelined_calls_drain_after_eof(self) -> None:
        requests = (
            b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
        )
        replies = (
            b'{"jsonrpc":"2.0","id":1,"result":{}}\n'
            b'{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}\n'
        )
        actual = self._exchange(requests.replace(b"\n", b"\r\n"), requests, replies, flushes=2)
        self.assertEqual(actual, replies)

    def test_mixed_frames_match_response_ids_and_count_utf8_bytes(self) -> None:
        first = b'{"jsonrpc":"2.0",\n"id":"1","method":"ping"}'
        second = b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
        notice = b'{"jsonrpc":"2.0","method":"notifications/initialized"}'
        headers = b"Content-Type: application/json\r\n"
        client = headers + _framed(first) + _framed(notice) + second
        expected = first.replace(b"\n", b" ") + b"\n" + notice + b"\n" + second
        result = '{"jsonrpc":"2.0","id":"1","result":"✓"}'.encode()
        error = b'{"jsonrpc":"2.0","id":1,"error":{"code":-32004,"message":"limit"}}\n'
        actual = self._exchange(client, expected, error + result + b"\n", flushes=2)
        self.assertEqual(actual, error + _framed(result))

    def test_large_content_length_body_and_reply_at_byte_limit(self) -> None:
        payload = b'{"id":42,"value":"' + b"x" * 150000 + b'"}'
        line = payload + b"\n"
        self.assertEqual(
            self._exchange(_framed(payload), line, line, limit=len(payload)), _framed(payload),
        )

    def test_fragmented_headers_short_socket_writes_and_split_replies(self) -> None:
        self.sock.send.side_effect = lambda chunk: self.endpoint.send(chunk[:2])
        request = b'{"jsonrpc":"2.0","id":5,"method":"ping"}'
        reply = b'{"jsonrpc":"2.0","id":5,"result":{}}'
        client = b"content-length: " + str(len(request)).encode() + b"\n\n" + request
        with patch("dg_sdk.mcp_bridge._CHUNK", 3):
            result = self._exchange(client, request + b"\n", reply + b"\r\n")
        self.assertEqual(result, _framed(reply))

    def test_ndjson_limit_excludes_delimiter(self) -> None:
        self.assertEqual(self._exchange(b"{}\r\n", b"{}\n", b"{}\n", limit=2), b"{}\n")

    def test_oversized_reply_is_never_written(self) -> None:
        actual = self._exchange(b"{}\n", b"{}\n", b"[12]\n", limit=3, status=1, flushes=0)
        self.assertEqual(actual, b"")

    def test_bad_client_frames_fail_without_forwarding(self) -> None:
        for invalid in (
            b"12345\n", b"12345", _framed(b"12345"),
            b"Content-Length: 5\r\n\r\n", b"Content-Length: -1\r\n\r\n",
            b"Content-Length: abc\n\n", b"Content-Length: 2\r\n",
            b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            b"Content-Length: 3\r\n\r\n{}", b"Content-Length: " + b"0" * 8192,
        ):
            with self.subTest(invalid=invalid[:50]):
                output = io.BytesIO()
                status = run_stdio_bridge(
                    self.path, stdin=io.BytesIO(invalid), stdout=output, max_frame_bytes=4,
                )
                self.assertNotEqual(status, 0)
                self.sock.send.assert_not_called()
                self.assertEqual(output.getvalue(), b"")

    def test_empty_stdin_exits_even_if_broker_remains_open(self) -> None:
        self.assertEqual(run_stdio_bridge(self.path, stdin=io.BytesIO(), stdout=io.BytesIO()), 0)
        self.sock.shutdown.assert_called_once_with(socket.SHUT_WR)
        self.sock.send.assert_not_called()

    def test_connection_refusal_and_invalid_limit_are_nonzero(self) -> None:
        self.assertNotEqual(run_stdio_bridge(self.path, max_frame_bytes=0), 0)
        self.create.assert_not_called()
        self.sock.connect.side_effect = ConnectionRefusedError
        self.assertNotEqual(bridge_main(["--socket", str(self.path)]), 0)
        self.sock.connect.assert_called_once_with(str(self.path))

    def test_cli_flushes_while_stdin_open_and_exits_on_broker_close(self) -> None:
        read_fd, write_fd = os.pipe()
        source = self.enterContext(os.fdopen(read_fd, "rb"))
        writer = self.enterContext(os.fdopen(write_fd, "wb", buffering=0))
        output = io.BytesIO()
        write = output.write
        flushed = threading.Event()
        request = b'{"jsonrpc":"2.0","method":"ping","id":7}'
        response = b'{"jsonrpc":"2.0","id":7,"result":{}}'
        with (
            patch("sys.stdin", buffer=source), patch("sys.stdout", buffer=output),
            patch.object(output, "write", side_effect=lambda data: write(data[:3])),
            patch.object(output, "flush", side_effect=flushed.set),
            ThreadPoolExecutor(1) as pool,
        ):
            result = pool.submit(bridge_main, ["--socket", str(self.path), "--max-frame-bytes", "64"])
            try:
                writer.write(_framed(request))
                self._read_request(request + b"\n")
                self.peer.sendall(response + b"\n")
                self.assertTrue(flushed.wait(5))
                self.assertEqual(output.getvalue(), _framed(response))
                self.peer.close()
                self.assertEqual(result.result(timeout=5), 0)
            finally:
                writer.close()

import json
import secrets
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import modular_eval_split as split
import test_modular_eval_worker as fixtures


class SplitTest(unittest.TestCase):
    def setUp(self):
        token = secrets.token_hex(32)

        def host(sim, out_dir, policy_dir, python, *, wall_s):
            return split.SplitHost(sim, out_dir, policy_dir, control_token=token, wall_s=wall_s)

        with patch.object(fixtures.worker, "Worker", side_effect=host):
            fixtures.WorkerTest.setUp(self)
        server = split.bridge._BridgeTCPServer(("127.0.0.1", 0), self.host)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.client = split.Coordinator(f"127.0.0.1:{server.server_address[1]}", token, sys.executable)
        self.files = dict(self.host._frozen_files)

    def test_dedicated_listener_keeps_activation_and_scoring_on_the_application_thread(self):
        app_thread = threading.get_ident()
        threads = []
        activate = self.host._activate_episode
        finish = self.host._finish

        def activate_on_thread(**kwargs):
            threads.append(("start", threading.get_ident()))
            return activate(**kwargs)

        def finish_on_thread(*args):
            threads.append(("finish", threading.get_ident()))
            return finish(*args)

        with split.SplitServer(self.host) as server, ThreadPoolExecutor(1) as pool, \
                patch.object(self.host, "_activate_episode", side_effect=activate_on_thread), \
                patch.object(self.host, "_finish", side_effect=finish_on_thread):
            client = split.Coordinator(f"127.0.0.1:{server.server_address[1]}",
                                       self.client._control_token, sys.executable)
            server.timeout = 2
            future = pool.submit(client.execute, self.job, "0", self.files)
            for _ in range(3):
                server.handle_request()
            receipt = future.result(timeout=5)
        self.assertEqual(threads, [("start", app_thread), ("finish", app_thread)])
        self.assertEqual(receipt.attempt.status, "policy_failure")
        self.assertEqual(self.sim.cold_reset.call_count, 1)

    def test_strict_single_rpc_round_trip_and_lost_receipt_recovery(self):
        with patch.object(split.bridge, "run_remote_episode", wraps=split.bridge.run_remote_episode) as run:
            rec = self.client.execute(self.job, "0", self.files)
        self.assertEqual(run.call_count, 1)
        self.assertIs(run.call_args.kwargs["require_namespace_strict"], True)
        self.assertEqual(run.call_args.kwargs["retries"], 1)
        self.assertEqual(self.client.recover(self.job), rec)
        self.operator.record(self.job, rec)
        self.assertEqual(self.operator.report()["overall"]["statuses"]["policy_failure"], 1)
        with self.assertRaises(split.WorkerError):
            self.client.execute(self.job, "0", self.files)
        self.assertEqual(self.sim.cold_reset.call_count, 1)
        self.assertIsNone(self.host._active)
        self.assertNotIn("private-diagnostic", json.dumps(asdict(rec)))

    def test_only_observation_gateway_reaches_sandbox(self):
        def give_up(proxy, max_wall_s):
            self.assertIsInstance(proxy, split.bridge.RemoteGatewayProxy)
            self.assertEqual(max_wall_s, 240)
            observed = proxy.read_observation()
            self.assertFalse(hasattr(observed, "scene_sha256"))
            self.assertFalse(hasattr(observed, "seed"))
            return proxy.give_up("infeasible")

        self.sandbox.run.side_effect = give_up
        self.assertEqual(self.client.versions(), self.job.versions)
        rec = self.client.execute(self.job, "0", self.files)
        self.assertEqual(rec.attempt.status, "ok")
        self.assertTrue(rec.attempt.scene_sha256)
        self.assertEqual(self.host.episodes_served, 1)

    def test_receipt_and_development_endpoints_reject_policy_ticket(self):
        bound = self.client._call("split_bind", job=asdict(self.job))
        for op in ("split_receipt", "split_versions", "render_episode", "frozen_eval_asset", "hello_v2"):
            reply = self.host.handle(dict(op=op, token=bound["ticket"], request_id=self.job.request_id),
                                     owner_id="other")
            self.assertEqual(reply, dict(ok=False, error_type="BoundaryViolationError"))
        self.sim.cold_reset.assert_not_called()

    def test_rejects_misbound_task_or_environment_before_policy(self):
        for job in (replace(self.job, partition="train"),
                    replace(self.job, versions=replace(self.job.versions, protocol_sha256="0" * 64))):
            with self.assertRaises(split.WorkerError):
                self.client.execute(job, "0", self.files)
        with self.assertRaises(split.WorkerError):
            self.client.execute(self.job, "1", self.files)
        with self.assertRaises(split.WorkerError):
            self.client.execute(self.job, "0", {})
        self.sandbox.run.assert_not_called()
        self.sim.cold_reset.assert_not_called()

    def test_invalid_asset_has_only_a_redacted_terminal_receipt(self):
        self.compiler.compile_episode.side_effect = split.InvalidAsset("fixture-private")
        rec = self.client.execute(self.job, "0", self.files)
        self.assertEqual(rec.attempt.status, "invalid_asset")
        self.assertNotIn("fixture-private", repr(rec))
        self.sandbox.run.assert_not_called()

    def test_no_receipt_for_unverified_isolation_or_rejected_scene(self):
        self.sandbox.last_isolation_report = replace(self.sandbox.last_isolation_report, network_isolated=False)
        with self.assertRaises(split.WorkerError):
            self.client.execute(self.job, "0", self.files)
        with self.assertRaises(split.WorkerError):
            self.client.recover(self.job)
        self.assertEqual(self.host.episodes_served, 0)

    def test_cancel_invalidates_only_pending_reservations(self):
        ticket = self.client._call("split_bind", job=asdict(self.job))["ticket"]
        self.client.cancel_unstarted(self.job)
        rec = self.client.execute(self.job, "0", self.files)
        with self.assertRaises(split.WorkerError):
            self.client.cancel_unstarted(self.job)
        reply = self.host.handle(dict(op="split_receipt", request_id=self.job.request_id, token=ticket),
                                 owner_id="stale")
        self.assertFalse(reply["ok"])
        self.assertEqual(self.client.recover(self.job), rec)

    def test_bad_scene_never_reaches_policy(self):
        self.compiler.compile_episode.return_value = replace(self.scene, seed_commitment="different")
        with self.assertRaises(split.WorkerError):
            self.client.execute(self.job, "0", self.files)
        self.sandbox.run.assert_not_called()
        self.assertFalse(self.host._episode_lock.locked())
        with self.assertRaises(split.WorkerError):
            self.client.recover(self.job)

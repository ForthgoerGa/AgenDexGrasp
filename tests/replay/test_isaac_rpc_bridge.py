import concurrent.futures
import io
import json
import shlex
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))
import cap_sandbox_train as train
import isaac_rpc_bridge as bridge
from dg_records import verify_bundle_manifest
from dg_sim import DeterministicCpuSimBackend


class DeadlineTests(unittest.TestCase):
    def test_maximum_lease_uses_exact_interval_on_a_recently_booted_host(self):
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host._state_lock = threading.Lock()
        host._active = dict(interactive=True, timer=None, lease_s=90.)
        for now in (216.007, 233.993):
            with self.subTest(now=now), patch.object(bridge.time, "monotonic", return_value=now), \
                    patch.object(bridge.threading, "Timer") as timer:
                self.assertEqual(host._renew(host._active, 300.), 300.)
                self.assertEqual(timer.call_args.args[0], 300.)
                self.assertEqual(host._active["deadline"], now + 300.)

    def test_renew_preserves_deadline_through_rounding(self):
        now, deadline = 67.35507564659852, 356.0670064399491
        self.assertLess(now + (deadline - now), deadline)
        host = bridge.WarmSimEpisodeHost.__new__(bridge.WarmSimEpisodeHost)
        host._state_lock = threading.Lock()
        host._active = dict(interactive=True, timer=None, deadline=deadline, lease_s=60)
        with patch.object(bridge.time, "monotonic", return_value=now), patch.object(bridge.threading, "Timer"):
            self.assertEqual(host._renew(host._active), deadline - now)
        self.assertEqual(host._active["deadline"], deadline)


class BridgeDiagnosticsTests(unittest.TestCase):
    def test_dev_link_telemetry_preserves_robot_columns_and_rejects_nonfinite_data(self):
        names = ("table", "left_thumb", "/World/Table", "/World/Table/top", "/World/Fixture/rail",
                 "/World/TargetSupport/pad", "right_palm", "/World/Object0/mesh", " ")
        forces = np.arange(2 * len(names) * 3, dtype=float).reshape(2, len(names), 3)
        record = SimpleNamespace(link_names=names, link_forces_n=forces)
        trace = bridge._dev_telemetry(record)
        self.assertEqual(trace["link_names"], ["left_thumb", "right_palm"])
        self.assertEqual(trace["link_forces_n"], bridge._encode_array(forces[:, [1, 6], :]))
        forces[0, 1, 0] = np.nan
        for values in (forces, forces[:, :-1], forces[:, :, :2], forces[0]):
            record.link_forces_n = values
            trace = bridge._dev_telemetry(record)
            self.assertNotIn("link_names", trace)
            self.assertNotIn("link_forces_n", trace)

    def test_geometry_reports_object_count_and_only_recognized_clutter_tiers(self):
        obj = dict(bbox_extents_m=(.04, .04, .025), hidden_props=dict(mass_kg=.1))
        scene = SimpleNamespace(objects=[obj] * 5, target_indices=(0,), task_metadata={"tier": "sparse"})
        for sealed in (True, False):
            geometry = bridge._target_geometry(scene, sealed=sealed)
            self.assertEqual((geometry["n_targets"], geometry["n_objects"], geometry["clutter_tier"]), (1, 5, "sparse"))
        scene.task_metadata["tier"] = "private"
        self.assertNotIn("clutter_tier", bridge._target_geometry(scene, sealed=True))

    def test_robot_force_metrics_and_arm_trace_survive_development_transport(self):
        record = SimpleNamespace(task_metadata=dict(arm_contact_n=[0., 150.]))
        self.assertEqual(bridge._dev_telemetry(record)["arm_contact_n"], bridge._encode_array([0., 150.]))
        row = dict(steps=1, success=False, failures=["excessive_robot_force"], termination="completed",
                   peak_robot_force_n=150., sustained_robot_force_n=120.)
        self.assertEqual(train.public_metrics(row), row)

    def test_sealed_renderer_error_redacts_stderr_and_asset_filename(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        host = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", root, "local")
        bundle = "a" * 32
        (root / bundle).mkdir()
        (root / f"{bundle}.render_meta.json").write_text("{}")
        error = "renderer stderr: synthetic_asset.urdf"
        with patch.object(bridge, "_run_renderer_subprocess", return_value=(False, error, "ValueError")):
            self.assertEqual(host._render_episode(dict(bundle_id=bundle))["error"], error)
            host.allow_sealed_test_eval = True
            self.assertEqual(host._render_episode(dict(bundle_id=bundle)),
                             dict(ok=False, error="render failed", error_type="RuntimeError"))


class IsaacRpcBridgeReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.token_file = self.tmp / "bridge.token"
        self.token_file.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")
        self.token = bridge.load_token(self.token_file)
        self.server_out = self.tmp / "server_bundles"
        self.trace_dir = self.tmp / "traces"
        self.host = bridge.WarmSimEpisodeHost(
            DeterministicCpuSimBackend(),
            "cpu",
            self.server_out,
            self.token,
        )
        self.server = bridge._BridgeTCPServer(("127.0.0.1", 0), self.host)
        self.port = self.server.server_address[1]
        self.endpoint = f"127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def test_split_plane_client_executes_sandboxed_policy_and_verifies_signed_bundle(self):
        files = train.snapshot(ROOT / "library", library=True)
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        command = shlex.join([
            sys.executable,
            "-I",
            "-B",
            str(EXP / "isaac_rpc_bridge.py"),
            "--client",
            "--endpoint",
            self.endpoint,
            "--token-file",
            str(self.token_file),
            "--trace-dir",
            str(self.trace_dir),
            "--retries",
            "2",
        ])
        args = train.argparse.Namespace(remote_eval_cmd=command, max_wall_s=30.0)
        row = train.evaluate(case, files, args=args, sim=None, key=b"local", output=self.tmp / "eval_out")
        self.assertTrue(row["success"])
        self.assertGreater(row["steps"], 0)
        self.assertEqual(self.host.episodes_served, 1)
        traces = list(self.trace_dir.glob("T5_xhand_dev_s0_*.json"))
        self.assertEqual(len(traces), 1)
        trace = json.loads(traces[0].read_text(encoding="utf-8"))
        self.assertEqual(trace["task"], "T5")
        self.assertGreater(trace["object_poses"]["shape"][0], 1)
        self.assertGreater(trace["q"]["shape"][0], 1)
        manifests = list(self.server_out.rglob("manifest.json"))
        self.assertEqual(len(manifests), 1)
        key = (self.server_out / ".signing-key").read_bytes()
        self.assertTrue(verify_bundle_manifest(manifests[0].parent, signing_key=key))
        self.assertFalse(verify_bundle_manifest(manifests[0].parent, signing_key=b"wrong-key"))

    def test_train_validation_returns_the_actual_remote_wall_limit(self):
        files = train.snapshot(ROOT / "library", library=True)
        case = train.Case("T5", "xhand", "cpu", 0, 3, True, fixture=True)
        self.host.episode_timeout_s = 271.
        result = bridge.run_remote_episode(case=case, files=files, endpoint=self.endpoint,
                                           token=self.token, policy_python=sys.executable)
        self.assertEqual(result["episode_wall_limit_s"], 271.)
        self.assertNotIn("episode_wall_limit_s", train.public_metrics(result))

    def test_compatibility_handshake_and_scoped_result_cache(self):
        def request(op, **kwargs):
            return self.host.handle(dict(op=op, token=self.token, **kwargs), owner_id="one")

        info = request("hello_v2")
        self.assertEqual(info["protocol_version"], "v2")
        self.assertEqual(info["task_budgets"], dict(T1=1080, T2=960, T3=3600, T4=960, T5=3600, T6=1320,
                                                     T7_in_box=3600, T7_in_cabinet=3600))
        ping = request("ping")
        for field in ("scene_recipe_digest", "physics_digest", "budget_digest", "observation_schema_digest"):
            self.assertRegex(info[field], r"^[0-9a-f]{64}$")
            self.assertEqual(ping[field], info[field])
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        req = dict(op="start_episode", request_id="same", case=vars(case))
        key = self.host._cache_key(req)
        self.host._cache_put(key, {"ok": True})
        self.assertEqual(request(**req)["cached_result"], {"ok": True})
        self.assertFalse(request("finish_episode", request_id="same")["ok"])
        self.assertIsNone(self.host._cache_get(self.host._cache_key(dict(req, include_trace=True))))
        self.assertIsNone(self.host._cache_get((key[0], "other", *key[2:])))

    def test_extend_lease_checks_token_owner_episode_and_caps_deadline(self):
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        start = self.host.handle(dict(op="start_episode", case=vars(case), interactive=True, token=self.token),
                                 owner_id="owner")
        self.addCleanup(self.host.release_owner, "owner")
        req = dict(op="extend_lease", token=self.token, episode_id=start["episode_id"], lease_s=500.)
        timer = self.host._active["timer"]
        for owner, args in (("other", {}), ("owner", {"episode_id": "other"}), ("owner", {"token": "bad"}),
                            ("owner", {"lease_s": -1})):
            self.assertFalse(self.host.handle(dict(req, **args), owner_id=owner)["ok"])
            self.assertIs(self.host._active["timer"], timer)
        self.assertEqual(self.host.handle(req, owner_id="owner")["idle_timeout_s"], 300.)
        self.assertEqual(self.host._active["timer"].interval, 300.)
        deadline = self.host._active["deadline"]
        with patch.object(self.host.sim, "last_max_penetration_tick", 7, create=True):
            reply = self.host.handle(dict(req, op="interactive_trace"), owner_id="owner")
        self.assertEqual(reply["metrics"]["max_penetration_tick"], 7)
        self.assertGreaterEqual(self.host._active["deadline"], deadline)
        with patch.object(self.host.sim, "_rig", create=True) as rig:
            rig.max_penetration_tick = 0
            metrics = {}
            self.host._add_penetration_tick(metrics)
            self.assertEqual(metrics["max_penetration_tick"], 0)

    def test_rejects_bad_token(self):
        with bridge._RpcConnection("127.0.0.1", self.port, "wrong-token-value-123456", 5.0) as conn:
            resp = conn.call({"op": "ping"})
            self.assertFalse(resp["ok"])
            self.assertEqual(resp["error_type"], "ReplayTokenError")

    def test_focal_train_reset_rejection_preserves_compiled_geometry_without_a_bundle(self):
        fixture = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        scene = train.TrainCompiler(fixture).compile_episode(
            train.TaskId.T5, fixture.partition, fixture.seed, train.TRACK, train.ExecutionMode.FROZEN_POLICY)
        first = scene.objects[scene.target_indices[0]]
        case = train.Case("T5", "xhand", "cpu", 0, 3, True, focal_asset_id=first["asset_id"])
        with patch.object(bridge.TrainCompiler, "compile_episode", return_value=scene), patch.object(
                self.host.sim, "cold_reset", side_effect=train.InvalidContractError("unstable settle shift")):
            result = bridge.run_remote_episode(case=case, files=train.snapshot(ROOT / "library", library=True),
                                               endpoint=self.endpoint, token=self.token, retries=1)
        self.assertEqual(result["status"], "invalid_asset")
        self.assertEqual(result["n_targets"], len(scene.target_indices))
        self.assertEqual(result["extents"], list(first["bbox_extents_m"]))
        self.assertNotIn("bundle_id", result)

    def test_malformed_target_geometry_preserves_start_episode_contract_error(self):
        case = train.Case("T5", "xhand", "cpu", 0, 3, True, focal_asset_id="box")
        scene = SimpleNamespace(target_indices=(0,), objects=())
        with patch.object(bridge.TrainCompiler, "compile_episode", return_value=scene), patch.object(
                self.host, "_activate_episode", side_effect=train.InvalidContractError("invalid scene")):
            reply = self.host.handle(dict(op="start_episode", case=vars(case), token=self.token), owner_id="one")
        self.assertEqual(reply, dict(ok=False, error="invalid scene", error_type="InvalidContractError"))

    def test_retries_after_initial_connect_failure_mid_episode_drop_and_lost_finish_reply(self):
        files = train.snapshot(ROOT / "library", library=True)
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        orig_enter = bridge._RpcConnection.__enter__
        orig_call = bridge._RpcConnection.call
        events = {"connect_fail": False, "mid": False, "finish": False}

        def flaky_enter(conn):
            if not events["connect_fail"]:
                events["connect_fail"] = True
                raise bridge.BridgeTransportError("injected initial connect failure")
            return orig_enter(conn)

        def flaky_call(conn, payload):
            op = payload.get("op")
            if op == "gateway_op" and not events["mid"]:
                events["mid"] = True
                raise bridge.BridgeTransportError("injected mid-episode disconnect")
            resp = orig_call(conn, payload)
            if op == "finish_episode" and not events["finish"]:
                events["finish"] = True
                raise bridge.BridgeTransportError("injected lost finish reply")
            return resp

        with patch.object(bridge._RpcConnection, "__enter__", flaky_enter), patch.object(
            bridge._RpcConnection, "call", flaky_call
        ), patch.object(bridge.time, "sleep", lambda _s: None):
            metrics = bridge.run_remote_episode(
                case=case,
                files=files,
                endpoint=self.endpoint,
                token=self.token,
                retries=5,
            )
        self.assertTrue(metrics["success"])
        self.assertTrue(all(events.values()))
        scene = train.TrainCompiler(case).compile_episode(
            train.TaskId.T5, case.partition, case.seed, train.TRACK, train.ExecutionMode.FROZEN_POLICY)
        self.assertEqual(metrics["n_targets"], len(scene.target_indices))
        self.assertEqual(metrics["span_m"], max(metrics["extents"]))
        self.assertEqual(metrics["mass_kg"], scene.objects[scene.target_indices[0]]["hidden_props"]["mass_kg"])
        self.assertEqual(metrics["min_target_z_m"], min(scene.objects[i]["bbox_extents_m"][2]
                                                        for i in scene.target_indices))
        self.assertEqual(self.host.episodes_served, 1)
        self.assertEqual(len(list(self.server_out.rglob("manifest.json"))), 1)

    def test_concurrent_clients_serialize_without_revoking_active_episode(self):
        files = train.snapshot(ROOT / "library", library=True)
        cases = [
            train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True),
            train.Case("T5", "xhand", "cpu", 1, 3, False, fixture=True),
        ]
        first_started = threading.Event()
        second_queued = threading.Event()
        waits = {"first": False, "second": False}
        orig_start = self.host._start_episode
        start_calls = 0
        start_lock = threading.Lock()

        def synced_start(req, owner_id):
            nonlocal start_calls
            with start_lock:
                start_calls += 1
                idx = start_calls
            if idx == 1:
                resp = orig_start(req, owner_id)
                first_started.set()
                waits["first"] = second_queued.wait(timeout=5.0)
                return resp
            waits["second"] = first_started.wait(timeout=5.0)
            second_queued.set()
            return orig_start(req, owner_id)

        with patch.object(self.host, "_start_episode", synced_start):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(
                        bridge.run_remote_episode,
                        case=case,
                        files=files,
                        endpoint=self.endpoint,
                        token=self.token,
                        retries=1,
                    )
                    for case in cases
                ]
                results = [f.result() for f in futures]
        self.assertTrue(waits["first"])
        self.assertTrue(waits["second"])
        self.assertEqual([r["success"] for r in results], [True, True])
        self.assertEqual(self.host.episodes_served, 2)

    def test_stalled_connection_times_out_and_releases_episode_lock(self):
        self.host.idle_timeout_s = 0.2
        files = train.snapshot(ROOT / "library", library=True)
        case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        with bridge._RpcConnection("127.0.0.1", self.port, self.token, 5.0) as stalled:
            resp = stalled.call({"op": "start_episode", "case": vars(case), "submission_id": "stall"})
            self.assertTrue(resp["ok"])
            self.host.idle_timeout_s = 30.0
            metrics = bridge.run_remote_episode(
                case=case,
                files=files,
                endpoint=self.endpoint,
                token=self.token,
                retries=1,
            )
            self.assertTrue(metrics["success"])
            self.assertEqual(self.host.episodes_served, 1)

    def test_parse_hand_endpoints_validates_and_routes_per_hand(self):
        self.assertEqual(bridge.parse_endpoint("127.0.0.1:18902"), ("127.0.0.1", 18902))
        self.assertEqual(bridge.parse_endpoint("[::1]:18902"), ("::1", 18902))
        for bad_ep in ("", ":18902", "127.0.0.1:0", "127.0.0.1:-1", "127.0.0.1:65536",
                       "127.0.0.1:abc", "[::1:18902", "127.0.0.1 :18902", ":::18902"):
            with self.assertRaises(ValueError):
                bridge.parse_endpoint(bad_ep)
        parsed = bridge.parse_hand_endpoints(["xhand=127.0.0.1:18902", "shadow=[::1]:18912"])
        self.assertEqual(parsed, {"xhand": "127.0.0.1:18902", "shadow": "[::1]:18912"})
        for bad in (
            ["xhand:18902"],
            ["allegro=127.0.0.1:18902"],
            ["xhand=127.0.0.1"],
            ["xhand=:18902"],
            ["xhand=127.0.0.1:0"],
            ["xhand=127.0.0.1:18902", "xhand=127.0.0.1:18903"],
        ):
            with self.assertRaises(ValueError):
                bridge.parse_hand_endpoints(bad)
        routed = []

        def fake_run(**kwargs):
            routed.append((kwargs["case"].hand, kwargs["endpoint"]))
            return dict(success=True, steps=1, failures=[], termination="completed")

        for hand, expected_ep in (("xhand", "127.0.0.1:18902"), ("shadow", "127.0.0.1:18912")):
            req = json.dumps({"case": train.case_wire_dict(train.Case("T3", hand, "cpu", 0, 3, False)), "files": {}})
            argv = [
                "isaac_rpc_bridge.py", "--client", "--token-file", str(self.token_file),
                "--endpoint", "127.0.0.1:18900",
                "--hand-endpoint", "xhand=127.0.0.1:18902",
                "--hand-endpoint", "shadow=127.0.0.1:18912",
            ]
            with patch.object(bridge, "run_remote_episode", fake_run), patch.object(sys, "argv", argv), \
                    patch.object(sys, "stdin", io.StringIO(req)), patch.object(sys, "stdout", io.StringIO()):
                bridge.main()
        self.assertEqual(routed, [("xhand", "127.0.0.1:18902"), ("shadow", "127.0.0.1:18912")])

    def test_dev_policy_error_records_sanitized_exception_breadcrumb_only_off_validation(self):
        files = dict(train.snapshot(ROOT / "library", library=True))
        files["entries/t5_multi.py"] = (
            "def run_episode(client):\n"
            "    raise ValueError('bad grasp width')\n"
        )
        dev_case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        dev_res = bridge.run_remote_episode(
            case=dev_case,
            files=files,
            endpoint=self.endpoint,
            token=self.token,
            retries=1,
        )
        self.assertEqual(dev_res["failures"], ["policy_error"])
        self.assertEqual(dev_res["policy_debug"][-1]["phase"], "policy_error")
        self.assertIn("bad grasp width", dev_res["policy_debug"][-1]["reason"])
        val_case = train.Case("T5", "xhand", "cpu", 0, 3, True, fixture=True)
        val_res = bridge.run_remote_episode(
            case=val_case,
            files=files,
            endpoint=self.endpoint,
            token=self.token,
            retries=1,
        )
        self.assertEqual(val_res["failures"], ["policy_error"])
        self.assertNotIn("policy_debug", val_res)

    def test_wedged_episode_lock_fails_fast_in_hello_and_start(self):
        self.assertTrue(self.host._episode_lock.acquire(blocking=False))
        self.host._lock_held_since = bridge.time.monotonic() - (self.host.max_lock_hold_s + 5.0)
        try:
            hello = self.host.handle({"op": "hello_v2", "token": self.token}, owner_id="probe")
            self.assertFalse(hello["ok"])
            self.assertIn("disconnected during wedged episode", hello["error"])
            case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
            started = self.host.handle(
                {"op": "start_episode", "token": self.token, "case": vars(case), "submission_id": "wedged"},
                owner_id="next",
            )
            self.assertFalse(started["ok"])
            self.assertIn("disconnected during wedged episode", started["error"])
        finally:
            self.host._release_episode_lock()


if __name__ == "__main__":
    unittest.main()

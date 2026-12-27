import io
import json
import os
import secrets
import socket
import sqlite3
import struct
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing, nullcontext, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import cap_sandbox_train as train
import eval_sharded as shards
import eval_suite
from cap_runtime import eval_funnel, rpc_pool, wiring
from dg_assets import AssetEntry
from dg_fleet_router import FleetRouter


def outcome(success=True):
    return dict(success=success, steps=1, failures=[] if success else ["no_lift"], termination="completed")


def report():
    return dict(eval_round=1, dev_successes=1, dev_n=1, val_successes=1, val_n=1, wilson_ci95=[.2, 1.],
                val_failure_counts={}, promoted=False, best_successes=1)


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for worker")
        time.sleep(.01)


class PhaseBWire(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = self.root / "workspace"
        self.case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        self.files = {"entries/__init__.py": "", "skills/__init__.py": "", "entries/t5_multi.py": "x = 1"}
        train.materialize(self.workspace, self.files)

    def development(self, *, case=None, lab_enabled=True, evaluate=None, **kwargs):
        dev = train.Development(case or self.case, list(range(8)), self.workspace,
                                evaluate or Mock(return_value=outcome()), self.root,
                                lab_enabled=lab_enabled, round_number=9, **kwargs)
        self.addCleanup(dev.close)
        return dev

    def test_feedback_dedup_reopen_and_matching_inbox(self):
        inbox = self.root / "feedback.jsonl"
        dev = self.development(incident_db=self.root / "db", feedback_inbox=inbox, mcp_rev="r1", sim_rev="s1")
        server = train.DevelopmentServer(Mock(), dev)
        args = dict(category="mcp_bug", title="broken trace", detail="empty", tool_name="dev_trace_read")
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="dev_report_feedback", arguments=args))

        def submit():
            return server.handle(request, "key")["result"]["structuredContent"]

        first, second = submit(), submit()
        self.assertEqual(first["ticket_id"], second["ticket_id"])
        self.assertEqual((second["ok"], second["occurrence_count"]), (True, 2))
        dev.incident_store.resolve(first["ticket_id"], fixed_in_rev="r1")
        self.assertTrue(submit()["reopened"])
        self.assertEqual(dev.runtime_status()["incident_stats"]["occurrences"], 3)
        self.assertEqual(inbox.read_bytes(), (dev.trace_dir / "mcp_feedback.jsonl").read_bytes())
        self.assertEqual(len(inbox.read_text().splitlines()), 3)
        ticket, rows = dev.incident_store.triage_context(first["ticket_id"])
        self.assertEqual(ticket["protocol_rev"], "v2")
        self.assertEqual(json.loads(rows[0]["provenance_json"]), dict(
            task="T5", hand="xhand", seed=0, round=9, mcp_rev="r1", sim_rev="s1", tool="dev_trace_read",
            error_class="", failure_stage="", protocol_rev="v2"))

    def test_capability_table_rejects_hidden_tools_and_sample_excludes_blind_folds(self):
        names = {"dev_runtime_status", "dev_sample_cases", "dev_job_status"}
        for enabled in (False, True):
            dev = self.development(lab_enabled=enabled, validation_seeds=[3, 4])
            server = train.DevelopmentServer(Mock(), dev)
            response = server.handle(dict(jsonrpc="2.0", id=1, method="tools/list"), "key")
            tools = {t["name"] for t in response["result"]["tools"]}
            self.assertEqual(tools & names, names if enabled else set())
            self.assertEqual(set(server._allowed_handlers()) & names, tools & names)
            if not enabled:
                for name in names:
                    with self.assertRaises(train.BoundaryViolationError):
                        server._dispatch(name, {})
        self.assertEqual(dev.sample_cases(4)["cases"], [dict(seed=i) for i in (0, 1, 2, 5)])
        real = self.development(case=replace(self.case, fixture=False), broad_dev_pool=True)
        assets = [AssetEntry(f"a{i}", group_id=f"g{i}", split_name="train") for i in range(200)]
        def targets(case):
            asset = assets[case.seed % len(assets)]
            return (dict(tier=eval_funnel._tier(asset.group_id), asset_id=asset.asset_id),)

        with patch.object(train, "pool", return_value=assets), patch.object(wiring, "targets", targets):
            samples = real.sample_cases(n=64)["cases"]
        self.assertTrue(all(row["asset_id"] == f"a{row['seed']}" for row in samples))
        self.assertEqual({row["fold"] for row in samples}, {0, 1, 2})
        self.assertTrue(all(train.compute_cap_train_fold(c["group_id"]) == c["fold"] for c in samples))

    def test_proxy_watcher_drains_inflight_and_notifies_same_client_once(self):
        link = self.root / "current"
        started, finish = threading.Event(), threading.Event()
        dev = self.development(mcp_proxy=True, release_current_link=link, mcp_rev="first")
        original = dev.sample_cases

        def slow():
            started.set()
            if not finish.wait(5):
                raise TimeoutError
            return original()

        dev.sample_cases = slow
        path = self.root / "dg.sock"
        proxy = dev.broker(Mock(), path, os.getpgrp, token=secrets.token_hex(16))
        self.addCleanup(proxy.close)
        self.addCleanup(finish.set)
        current = ["first"]
        with patch.object(os, "readlink", side_effect=lambda p: current[0]):
            self.assertEqual(proxy.start(), path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(5)
                sock.connect(str(path))
                with sock.makefile("rb") as stream:
                    def send(name):
                        sock.sendall(rpc_pool.encode_frame(dict(jsonrpc="2.0", id=1, method="tools/call",
                                                               params=dict(name=name, arguments={}))))

                    def receive():
                        return rpc_pool.read_frame(stream)["result"]["structuredContent"]

                    send("dev_sample_cases")
                    self.assertTrue(started.wait(2))
                    current[0] = "second"
                    wait_for(lambda: proxy._draining)
                    finish.set()
                    self.assertIn("cases", receive())
                    wait_for(lambda: proxy.status()["swap_count"] == 1)
                    send("dev_runtime_status")
                    status = receive()
                    self.assertEqual(status["mcp_rev"], "second")
                    self.assertEqual(status["loaded_code_rev"], "first")
                    self.assertEqual(status["target_release_rev"], "second")
                    self.assertFalse(status["code_reloaded"])
                    self.assertTrue(status["restart_required"])
                    self.assertEqual(status["_runtime_notice"]["mcp_rev"], "second")
                    send("dev_sample_cases")
                    self.assertNotIn("_runtime_notice", receive())
            proxy.close()
        self.assertFalse(path.exists())
        self.assertFalse(proxy.root.exists())

    def test_proxy_denies_wrong_or_unassigned_process_group(self):
        dev = self.development(mcp_proxy=True)
        forbidden = {os.getpgrp()}
        pid = os.getpid()
        while pid > 0:
            forbidden.add(pid)
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        unrelated = next(pid for pid in range(4194303, 1, -1) if pid not in forbidden)
        for group in (None, unrelated):
            proxy = dev.broker(Mock(), self.root / "dg.sock", lambda: group, token=secrets.token_hex(16))
            with closing(proxy), socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(2)
                sock.connect(str(proxy.start()))
                self.assertEqual(sock.recv(1), b"")

    def test_async_eval_frozen_snapshot_poll_and_supersession_survive_reopen(self):
        started, finish = threading.Event(), threading.Event()
        captures = []

        def evaluate(files, **kwargs):
            captures.append(files)
            started.set()
            finish.wait(4)
            return dict(report(), promoted=len(captures) == 1)

        dev = self.development(eval_callback=evaluate, incumbent_digest="old")
        self.addCleanup(finish.set)
        with dev._submit_lock:
            receipt = dev.eval_submit(wait_ms=0)
            self.assertTrue(started.wait(2))
        self.assertEqual(receipt["status"], "running")
        self.assertEqual(receipt["incumbent_digest"], "old")
        (self.workspace / "entries/t5_multi.py").write_text("x = 2")
        dev.incumbent_digest = "new"
        finish.set()
        job = receipt["job_id"]
        wait_for(lambda: dev.job_status(job)["status"] == "completed")
        self.assertEqual(captures, [self.files])
        self.assertTrue(dev.job_status(job)["superseded"])
        self.assertFalse(dev.job_status(job)["result"]["promoted"])
        self.assertEqual(dev.incumbent_digest, "new")
        self.assertEqual(dev.job_status(job)["result"]["policy_sha256"], train.digest(self.files))
        dev.close()
        reopened = self.development(eval_callback=evaluate, incumbent_digest="new")
        self.assertTrue(reopened.job_status(job)["superseded"])
        self.assertEqual(reopened.eval_submit(wait_ms=1000), reopened.eval_submit())
        for delay in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                reopened.eval_submit(wait_ms=delay)

    def test_async_replay_ledger_unlocks_bonus_once_after_six_seeds_in_three_strata(self):
        path = self.root / "exposure.sqlite"
        dev = self.development(eval_funnel=True, exposure_ledger=path, max_dev_replays=6,
                               eval_callback=Mock(return_value=report()))
        with self.assertRaisesRegex(train.BoundaryViolationError, "operator audit"):
            dev.eval_submit(scale="full_train", wait_ms=0)
        with self.assertRaises(train.BoundaryViolationError):
            dev.eval_submit(scale="full_val_fold")
        dev.eval_callback.assert_not_called()

        def targets(case):
            return (dict(tier="T0", asset_id=f"a{case.seed}", group_id=f"g{case.seed}", stratum=str(case.seed % 3)),)

        with patch.object(wiring, "targets", targets):
            self.assertEqual(len(dev.replay_batch([dict(seed=i) for i in range(5)], wait_ms=3000)["results"]), 5)
            self.assertEqual(dev.replay_limit, 6)
            dev.replay_batch([dict(seed=5)])
            self.assertEqual(dev.replay_limit, 14)
            dev.replay_batch([dict(seed=5)])
            self.assertEqual(dev.replay_limit, 14)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT count(*), count(distinct stratum) FROM exposures WHERE "
                                        "tier='T0' AND round_id='9' AND task='T5' AND outcome='success'").fetchone(),
                             (7, 3))

    def test_promotion_is_paired_against_active_and_only_coarse_decision_reaches_agent(self):
        out = self.root / "run"
        answers = []

        class Agent:
            last_meter = last_isolation_report = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                (dev.workspace / "skills/change.py").write_text("x = 1")
                answers.append(dev.eval_submit())
                return Mock(terminated_early=False)

        def evaluate(case, files, **kwargs):
            return outcome("skills/change.py" in files)

        def targets(case):
            return (dict(tier="T2" if case.validation else "T0", asset_id=f"private-{case.seed}",
                         group_id=f"group-{case.seed}", stratum="compact"),)

        argv = ["train", "--out", str(out), "--use-tier0-fixtures", "--max-rounds", "1", "--eval-funnel",
                "--agent-triggered-eval", "--seeds", "0", "--validation-seeds", *map(str, range(101, 109))]
        with patch.object(sys, "argv", argv), patch.object(train, "AgentPolicySandbox", Agent), \
                patch.object(train, "proxy_config", return_value=None), patch.object(train, "evaluate", evaluate), \
                patch.object(wiring, "targets", targets), redirect_stdout(io.StringIO()) as console:
            train.main()
        baseline, candidate = map(json.loads, (out / "history.jsonl").read_text().splitlines())
        decision = candidate["decision"]
        self.assertEqual(decision["incumbent_digest"], baseline["policy_sha256"])
        self.assertEqual((decision["verdict"], decision["valid_pairs"], decision["rescued"]), ("promoted", 8, 8))
        self.assertTrue({"p_mcnemar", "p_cluster", "wilson_ci95_incumbent", "wilson_ci95_candidate"} <= decision.keys())
        self.assertEqual(wiring.promotion(baseline, candidate, expected="")["verdict"], "superseded")
        operator = eval_funnel.coarse_dev_summary(decision)
        self.assertEqual(answers, [{k: v for k, v in operator.items() if k not in ("reason", "top_3_failures")}])
        self.assertNotIn("top_3_failures", answers[0])
        self.assertNotIn("reason", answers[0])
        self.assertNotIn("private-", json.dumps(answers))
        self.assertNotIn("private-", console.getvalue())
        self.assertEqual(json.loads(console.getvalue())["promotion"], answers[0])
        self.assertNotIn("val", train.compact_feedback(candidate))
        with closing(sqlite3.connect(out / "exposures.sqlite")) as db:
            self.assertEqual(db.execute("SELECT screens,gates,promotions FROM counts").fetchone(), (1, 1, 1))
            self.assertEqual(db.execute("SELECT count(*) FROM exposures WHERE tier='T2'").fetchone(), (16,))
        token = wiring.EXPECTED.set("different")
        try:
            self.assertEqual(wiring.promotion(baseline, candidate)["verdict"], "superseded")
        finally:
            wiring.EXPECTED.reset(token)

    def test_shard_router_excludes_train_backend_and_reuses_sealed_operation(self):
        path = self.root / "router.sock"
        calls = []
        backends = [dict(id=role, gpu_host=role, role_tag=role, host="127.0.0.1", port=i,
                         token=secrets.token_hex(16)) for i, role in enumerate(("train", "sealed"), 1)]

        def call(backend, payload, timeout_s):
            if payload["op"] == "hello_v2":
                return dict(ok=True)
            calls.append((backend.role, payload))
            return dict(ok=True, result=dict(outcome(), split="sealed-test"))

        with patch("dg_fleet_router.Backend.call", call):
            with self.assertRaises(ValueError):
                FleetRouter(path, dict(backends=backends))
            router = FleetRouter(path, dict(backends=backends[1:]), allowed_roles={"sealed"})
            thread = threading.Thread(target=router.serve_forever, daemon=True)
            thread.start()
            try:
                argv = ["--split", "sealed-test", "--allow-sealed-test", "--policy-dir", str(self.workspace),
                        "--out-dir", str(self.root / "results"), "--router-socket", str(path), "--engine", "isaac"]
                with patch.object(shards, "run") as run:
                    shards.main(argv)
                args = run.call_args.args[0]
                self.assertEqual(args.router_socket, path)
                asset = AssetEntry("synthetic", split_name="sealed-test", metadata=dict(schedule_index=0))
                args.plan_digest = "plan"
                worker = shards.EpisodeWorker(args, self.files, None)
                for _ in range(2):
                    self.assertTrue(worker(asset, "key")["success"])
                self.assertEqual([role for role, _ in calls], ["sealed"])
                self.assertEqual(calls[0][1]["op"], "frozen_eval_asset")
                self.assertEqual(router.history[train.digest(["plan", 0, args.hand])]["role"], "sealed")
                with self.assertRaises(train.BoundaryViolationError):
                    worker(replace(asset, split_name="train"), "bad")
            finally:
                router.shutdown()
                thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_train_shard_lease_pins_asset_and_operation_and_never_submits_to_sealed(self):
        path = self.root / "router.sock"
        calls = []

        def dispatch(req):
            calls.append(req)
            if req["op"] == "lease_open":
                return dict(ok=True, lease_id="one", backend_id="train", lease_token=secrets.token_hex(16))
            if req["op"] == "lease_call":
                return dict(ok=True, cached_result=dict(ok=True, metrics=outcome()))
            return dict(ok=True)

        server = rpc_pool.PrivateServer(path, dispatch, None)
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        asset = AssetEntry("synthetic", split_name="train", group_id="sample")
        folder = self.root / "full_val_fold"
        argv = ["--out-dir", str(folder), "--router-socket", str(path), "--engine", "isaac",
                "--task", "T5", "--fold", str(train.compute_cap_train_fold(asset.group_id))]
        with patch.object(shards, "run") as run:
            shards.main(argv)
        args = run.call_args.args[0]
        worker = shards.EpisodeWorker(args, self.files, None)
        with patch("isaac_rpc_bridge.policy_isolation_config", return_value=(None, True)):
            self.assertEqual(shards.run_shard(args, [asset], train.digest(self.files), worker), 1)
            self.assertEqual(shards.run_shard(args, [asset], train.digest(self.files), worker), 0)
        self.assertEqual([c["op"] for c in calls], ["lease_open", "lease_call", "lease_close"])
        self.assertEqual((calls[0]["role"], calls[0]["priority"]), ("train", "broad"))
        request = calls[1]["payload"]
        self.assertNotIn("token", request)
        self.assertEqual(request["case"]["focal_asset_id"], asset.asset_id)
        self.assertEqual(request["request_id"], train.digest([args.plan_digest, 0, args.hand]))
        self.assertEqual(shards.merge_shards(folder)["overall"]["successes"], 1)

    def test_training_resolver_and_render_socket_are_opt_in(self):
        path = self.root / "router.sock"
        argv = ["train", "--out", str(self.root / "run"), "--router-socket", str(path),
                "--render-socket", "render.sock", "--engine", "isaac"]
        with patch.object(sys, "argv", argv), patch.object(train, "train") as run:
            train.main()
            args = run.call_args.args[0]
            custom = Mock()
            train.main(endpoint_resolver=custom)
            self.assertIs(run.call_args.args[0].endpoint_resolver, custom)
        self.assertEqual(self.development(**wiring.development_options(args)).runtime_status()["render_socket"],
                         "render.sock")
        with patch.object(rpc_pool.RouterRpcClient, "lease_endpoint") as lease:
            with args.endpoint_resolver("xhand") as (endpoint, token):
                self.assertTrue(token)
                self.assertTrue(endpoint.startswith("127.0.0.1:"))
            self.assertEqual(lease.call_args.kwargs["role"], "train")
            self.assertEqual(lease.call_args.kwargs["priority"], "dev_replay")
            self.assertEqual(lease.call_args.kwargs["tenant"], "T5:run")

    def test_render_socket_uses_only_development_trace_with_inline_rtx_and_cpu_fallback(self):
        import base64
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (40, 120, 200)).save(buf, format="JPEG")
        jpg_bytes = buf.getvalue()

        path = self.root / "render.sock"
        trace = self.root / "trace.json"
        trace.write_text(json.dumps(dict(validation=False, seed=0, hand="xhand", task="T5")))
        dev = self.development(render_socket=path)
        directory = self.root / "run"
        directory.mkdir()
        dev.runs["r0001"] = (dict(run_id="r0001"), {}, {}, directory, trace, self.case)

        def render_ok(source, target, **kwargs):
            self.assertEqual(source, trace.absolute())
            self.assertEqual(kwargs["ticks"], [1])
            self.assertTrue(kwargs["storyboard_jpg"])
            target.write_bytes(b"synthetic video")
            target.with_suffix(".jpg").write_bytes(jpg_bytes)
            return dict(ok=True, ticks=[1])

        def cpu_stub(*args, **kwargs):
            return dict(image_b64="YQ==", mime_type="image/jpeg", width=32, height=24,
                        actual_mode=kwargs.get("mode", "fast_cpu"))

        with patch("cap_visual_debug.render_custom_camera", side_effect=cpu_stub) as cpu:
            dev_down = self.development(render_socket=self.root / "missing.sock")
            dev_down.runs["r0001"] = (dict(run_id="r0001"), {}, {}, directory, trace, self.case)
            fallback = dev_down.render_camera(run_id="r0001", mode="rtx", ticks=[1], video=False)
            self.assertEqual(fallback["actual_mode"], "fast_cpu")
            self.assertNotIn("video_path", fallback)
            self.assertEqual(cpu.call_count, 1)

            with patch("render_rtx_pool.RenderPoolClient.render", side_effect=OSError("down")):
                fallback_cached = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1], video=False)
                self.assertEqual(fallback_cached["actual_mode"], "fast_cpu")
            self.assertEqual(cpu.call_count, 1)

            with patch("render_rtx_pool.RenderPoolClient.render", side_effect=render_ok) as renderer:
                still = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1], video=False)
                self.assertEqual(still["actual_mode"], "rtx")
                self.assertEqual(still["camera_used"], "multiview")
                self.assertEqual(still["width"], 64)
                self.assertEqual(still["height"], 48)
                self.assertEqual(base64.b64decode(still["image_b64"]), jpg_bytes)
                self.assertNotIn("video_path", still)
                self.assertEqual(renderer.call_count, 1)

                with_video = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1], video=True)
                self.assertEqual(with_video["actual_mode"], "rtx")
                self.assertEqual(base64.b64decode(with_video["image_b64"]), jpg_bytes)
                self.assertEqual((self.workspace / with_video["video_path"]).read_bytes(), b"synthetic video")
                self.assertEqual(renderer.call_count, 2)

                sized = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1],
                                          camera={"width": 48, "height": 36}, video=False)
                self.assertEqual(sized["actual_mode"], "rtx")
                self.assertEqual((sized["width"], sized["height"]), (48, 36))
                self.assertEqual(renderer.call_count, 3)

                custom_cam = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1],
                                               camera={"eye": [1.0, 0.0, 1.0]})
                self.assertEqual(custom_cam["actual_mode"], "fast_cpu")
                overlay_cam = dev.render_camera(run_id="r0001", mode="rtx", ticks=[1], overlays=["contacts"])
                self.assertEqual(overlay_cam["actual_mode"], "fast_cpu")
                self.assertEqual(renderer.call_count, 3)

                trace.write_text(json.dumps(dict(validation=True, seed=0, hand="xhand", task="T5")))
                with self.assertRaises(ValueError):
                    dev.render_camera(run_id="r0001", mode="rtx", ticks=[1], video=False)
                self.assertEqual(renderer.call_count, 3)

    def test_feedback_redacts_both_files_without_incident_db(self):
        inbox = self.root / "inbox"
        dev = self.development(feedback_inbox=inbox)
        args = dict(category="mcp_bug", title="token=hidden", detail="Bearer hidden /" + "Users/example/file")
        server = train.DevelopmentServer(Mock(), dev)
        server.handle(dict(jsonrpc="2.0", method="tools/call", id=1,
                           params=dict(name="dev_report_feedback", arguments=args)), "key")
        self.assertNotIn("hidden", (dev.trace_dir / "mcp_calls.jsonl").read_text())
        self.assertEqual(inbox.read_bytes(), (dev.trace_dir / "mcp_feedback.jsonl").read_bytes())
        self.assertNotIn("hidden", inbox.read_text())
        self.assertNotIn("example", inbox.read_text())

    def test_funnel_profile_excludes_audit_assets_before_any_mesh_load(self):
        assets = [AssetEntry(f"a{i}", group_id=f"g{i}", split_name="train") for i in range(100)]
        held = [a for a in assets if train.compute_cap_train_fold(a.group_id) == 3]
        self.assertEqual({eval_funnel._tier(a.group_id) for a in held}, {"T2", "T3"})
        case = replace(self.case, fixture=False, funnel=True, validation=True, scale_profile="nominal")
        with patch.object(eval_suite, "_pool", return_value=(None, held)), patch.object(
                eval_suite, "_source_mesh", side_effect=FileNotFoundError) as load:
            with self.assertRaisesRegex(ValueError, "no eligible train meshes"):
                train.TrainCompiler(case).compile_episode(train.TaskId(case.task), "train", case.seed,
                                                          train.TRACK, train.CODING)
        self.assertCountEqual([call.args[0].asset_id for call in load.call_args_list],
                              [a.asset_id for a in held if eval_funnel._tier(a.group_id) == "T2"])

    def test_funnel_defaults_and_router_development_trace(self):
        argv = ["train", "--out", str(self.root), "--router-socket", "router.sock", "--eval-funnel"]
        with patch.object(sys, "argv", argv), patch.object(train, "train") as run:
            train.main()
            self.assertIsNone(run.call_args.args[0].endpoint_resolver)
            self.assertEqual(len(set(run.call_args.args[0].validation_seeds)), 16)
            argv.extend(["--engine", "isaac", "--require-namespace-strict"])
            train.main()
            args = run.call_args.args[0]
        case = replace(self.case, engine="isaac", fixture=False)
        with patch.object(wiring, "leased_bridge", return_value=nullcontext(("endpoint", "key"))), patch(
                "isaac_rpc_bridge.run_remote_episode", return_value=dict(outcome(), policy_debug=[dict(step=1)])) as run:
            for validation in (False, True):
                current = replace(case, validation=validation)
                out = self.root / str(validation)
                result = train.evaluate(current, self.files, args=args, sim=None, key=b"", output=out)
                self.assertEqual(run.call_args.kwargs["case"], current)
                self.assertEqual(run.call_args.kwargs["policy_python"], sys.executable)
                self.assertTrue(run.call_args.kwargs["require_namespace_strict"])
                self.assertEqual(run.call_args.kwargs["trace_dir"], None if validation else out)
                self.assertEqual("policy_debug" in result, not validation)
                self.assertEqual((out / "policy_debug.jsonl").exists(), not validation)

    def test_t1_rejection_blocks_confirmation_even_at_turn_end(self):
        out = self.root / "run"
        answers = []
        folds = []

        class Agent:
            last_meter = last_isolation_report = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                (dev.workspace / "skills/change.py").write_text("x = 1")
                answers.append(dev.eval_submit(scale="fast"))
                return Mock(terminated_early=False)

        def evaluate(case, files, **kwargs):
            changed = "skills/change.py" in files
            if changed and case.validation:
                folds.append(case.fold)
            return outcome(not changed or not case.validation)

        def targets(case):
            return (dict(tier="T2" if case.validation else "T0", asset_id=f"a{case.seed}",
                         group_id=f"g{case.seed}", stratum="compact"),)

        argv = ["train", "--out", str(out), "--use-tier0-fixtures", "--max-rounds", "1", "--eval-funnel",
                "--agent-triggered-eval", "--seeds", "0"]
        with patch.object(sys, "argv", argv), patch.object(train, "AgentPolicySandbox", Agent), patch.object(
                train, "proxy_config", return_value=None), patch.object(train, "evaluate", evaluate), patch.object(
                wiring, "targets", targets), redirect_stdout(io.StringIO()):
            train.main()
        self.assertEqual(answers, [dict(promoted=False, verdict="rejected", reason="t1_early_reject")])
        self.assertEqual(folds, [4] * 12)
        with closing(eval_funnel.ExposureLedger(out / "exposures.sqlite")) as ledger:
            self.assertEqual((ledger.t1_submissions, ledger.t2_submissions, ledger.t2_promotions), (1, 0, 0))

    def test_submission_wait_releases_snapshot_lock(self):
        acquired = threading.Event()

        def evaluate(files, **kwargs):
            with dev._submit_lock:
                acquired.set()
            return report()

        dev = self.development(eval_callback=evaluate)
        with patch.object(train, "snapshot", wraps=train.snapshot) as snap:
            def locked(root):
                self.assertTrue(dev._submit_lock._is_owned())
                return self.files
            snap.side_effect = locked
            self.assertEqual(dev.eval_submit(wait_ms=2000)["eval_round"], 1)
        self.assertTrue(acquired.is_set())

    def test_poll_during_finish_has_a_complete_progress_snapshot_until_commit(self):
        from concurrent.futures import Future

        jobs = wiring.Jobs(self.root / "poll.sqlite", "private-incumbent")
        self.addCleanup(jobs.close)
        tracker = jobs.get()
        save = tracker._save
        for stage in ("queued", "dev_replay", "t1_screen", "t2_confirm"):
            with self.subTest(stage=stage):
                future = Future()
                job_id = tracker.submit(future)["job_id"]
                if stage != "queued":
                    tracker.progress[job_id].begin(stage, 3, 1)
                before = jobs.poll(job_id)
                observations = []

                def poll_before_commit(row):
                    if row["status"] in ("completed", "failed"):
                        try:
                            observations.append(jobs.poll(job_id))
                        except Exception as exc:
                            observations.append(exc)
                    save(row)

                with patch.object(tracker, "_save", side_effect=poll_before_commit):
                    future.set_result({"promoted": False})
                self.assertEqual(len(observations), 1)
                during, = observations
                if isinstance(during, Exception):
                    raise during
                self.assertGreaterEqual(during["elapsed_s"], before["elapsed_s"])
                self.assertEqual(during, dict(before, elapsed_s=during["elapsed_s"]))
                self.assertEqual(set(during), {"job_id", "status", "result", "stage", "elapsed_s",
                                               "completed_cases", "total_cases"})
                self.assertIsNone(during["result"])
                self.assertEqual(during["stage"], stage)
                after = jobs.poll(job_id)
                self.assertEqual(after["status"], "completed")
                self.assertEqual(after["result"], {"promoted": False})
                self.assertNotIn("stage", after)
                self.assertNotIn(job_id, tracker.progress)

    def test_async_checkpoint_and_requeued_candidate_compare_against_new_incumbent(self):
        out = self.root / "run"
        first_started, release = threading.Event(), threading.Event()
        attempts, receipts = [], []

        class Agent:
            last_meter = last_isolation_report = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                edit = dev.workspace / "skills/change.py"
                edit.write_text("x = 1")
                first = dev.eval_submit(wait_ms=0)
                wait_for(first_started.is_set)
                edit.write_text("x = 2")
                stale = dev.eval_submit(wait_ms=0)
                release.set()
                for job in (first, stale):
                    wait_for(lambda: dev.job_status(job["job_id"])["status"] == "completed")
                    receipts.append(dev.job_status(job["job_id"]))
                receipts.append(dev.eval_submit(wait_ms=5000))
                return Mock(terminated_early=False)

        def evaluate(case, files, **kwargs):
            edit = files.get("skills/change.py")
            if edit == "x = 1" and not case.validation:
                first_started.set()
                self.assertTrue(release.wait(5))
            if case.validation:
                attempts.append(edit)
            return outcome(not case.validation or edit == "x = 2" or (edit == "x = 1" and case.seed == 10))

        argv = ["train", "--out", str(out), "--use-tier0-fixtures", "--max-rounds", "1",
                "--agent-triggered-eval", "--seeds", "0", "--validation-seeds", "10", "11"]
        with patch.object(sys, "argv", argv), patch.object(train, "AgentPolicySandbox", Agent), patch.object(
                train, "proxy_config", return_value=None), patch.object(train, "evaluate", evaluate), redirect_stdout(io.StringIO()):
            train.main()
        self.assertTrue(receipts[0]["result"]["promoted"])
        self.assertTrue(receipts[1]["superseded"])
        self.assertFalse(receipts[1]["result"]["promoted"])
        self.assertTrue(receipts[2]["promoted"])
        self.assertEqual(attempts, [None, None, "x = 1", "x = 1", "x = 2", "x = 2"])
        records = list(map(json.loads, (out / "history.jsonl").read_text().splitlines()))
        self.assertEqual(len(records), 3)
        self.assertEqual(records[-1]["active_policy_sha256"], receipts[2]["policy_sha256"])

    def test_peer_new_session_descendant_and_status_error(self):
        dev = self.development(mcp_proxy=True, mcp_rev="loaded")
        proxy = dev.broker(Mock(), self.root / "dg.sock", lambda: 17, token=secrets.token_hex(16))
        client = Mock()
        client.getsockopt.return_value = struct.pack("iII", 53, os.getuid(), 0)
        with patch.object(os, "getpgid", return_value=53), patch.object(os.path, "samefile", return_value=False), patch.object(
                Path, "read_text", return_value="53 (subprocess) S 17 53") as stat:
            self.assertTrue(proxy._allowed(client))
            stat.return_value = "53 (other) S 1 53"
            self.assertFalse(proxy._allowed(client))
        with patch.object(proxy.server, "handle", return_value=dict(error={})):
            self.assertTrue(proxy.dev_runtime_status()["isError"])
        proxy.target_release_rev = "next"
        self.assertEqual(proxy.code_status(), dict(loaded_code_rev="loaded", target_release_rev="next",
                                                   restart_required=True, code_reloaded=False))

    def test_worker_swap_after_rollback_keeps_actual_previous_worker(self):
        dev = self.development(mcp_proxy=True, mcp_rev="initial")
        proxy = dev.broker(Mock(), self.root / "dg.sock", os.getpgrp, token=secrets.token_hex(16))
        proxy.root = self.root
        dev.proxy = proxy
        started = {}

        def start(worker):
            started[worker.socket_path] = worker
            return worker.socket_path

        with patch.object(wiring.McpWorkerServer, "start", start), patch.object(
                proxy, "_rpc") as rpc, patch.object(wiring.McpWorkerServer, "close", autospec=True) as closed:
            rpc.side_effect = lambda path, token, request: dict(result=dict(
                ok=True, rev=started[path]._rev, schema_sha256=started[path]._schema))
            proxy._install("initial", initial=True)
            first = proxy.workers[0]
            proxy._install("second")
            second = proxy.workers[1]
            proxy.rollback()
            proxy._install("third")
            closed.assert_called_once_with(second)
            self.assertIn(first, proxy.workers)
            self.assertEqual(proxy.status()["previous_rev"], "initial")

    def test_relay_limits_connections_and_renews_explicit_extension(self):
        client, endpoint = Mock(), Mock()
        client.lease_endpoint.return_value = nullcontext(endpoint)
        endpoint.keepalive.return_value = dict(ok=True)
        endpoint.call.return_value = dict(ok=True)
        captured = []

        def start(server, address, handler):
            captured.append((server, handler))
            server.server_address = address

        with patch("socketserver.ThreadingTCPServer.__init__", start), patch(
                "socketserver.ThreadingTCPServer.serve_forever"), patch("socketserver.ThreadingTCPServer.shutdown"), patch(
                "socketserver.ThreadingTCPServer.server_close"), wiring.leased_bridge(client, "xhand", tenant="run") as (_, key):
            server, handler = captured[0]
            self.assertTrue(server.daemon_threads and server.allow_reuse_address)
            self.assertTrue(all(server.slots.acquire(False) for _ in range(4)))
            self.assertFalse(server.slots.acquire(False))
            relay = handler.__new__(handler)
            relay.request = Mock()
            payload = dict(op="extend_lease", lease_s=60)
            relay.rfile = io.BytesIO(rpc_pool.encode_frame(dict(payload, token=key)))
            relay.wfile = io.BytesIO()
            relay.handle()
            self.assertEqual([c.args[0] for c in relay.request.settimeout.call_args_list], [10., 360.])
            endpoint.keepalive.assert_called_once_with(lease_s=60)
            endpoint.call.assert_called_once_with(payload)

    def test_training_entrypoint_stays_below_size_limit(self):
        self.assertLess(Path(train.__file__).stat().st_size, 175000)

    def test_mcp_debug_head_tail_phase_filter_invalid_seed_skip_trace_hydration_and_compat_status(self):
        lines = [json.dumps(dict(event="candidate", phase="approach" if i < 10 else "lift", idx=i)) for i in range(600)]
        kept = train.debug_rows(lines)
        self.assertEqual(len(kept), 512)
        self.assertEqual(kept[0]["idx"], 0)
        self.assertEqual(kept[-1]["idx"], 599)

        import base64
        import zlib
        rich = [
            json.dumps(dict(
                event="candidate",
                phase="regrasp" if 20 <= i < 80 else "gather",
                idx=i,
                margins=dict(up_n=0.1234567, support_n=0.4567891, remaining_steps=3600 - i * 15),
            )).encode("utf-8") + b"\n"
            for i in range(180)
        ]
        packed = "DG_ZDBG:" + base64.b64encode(zlib.compress(b"".join(rich), 9)).decode("ascii")
        self.assertLessEqual(len(packed), 3980)
        unpacked = train.debug_rows([packed])
        self.assertEqual(len(unpacked), 180)
        self.assertEqual(sum(1 for r in unpacked if r["phase"] == "regrasp"), 60)

        def eval_case(case, files, *, output):
            output.mkdir(parents=True, exist_ok=True)
            if case.seed == 8:
                raise train.InvalidContractError("invalid settled drop: object 6 below floor")
            if case.seed == 9:
                return dict(
                    success=False,
                    steps=0,
                    termination="policy_error",
                    failures=["policy_error"],
                    policy_debug=[dict(event="candidate", phase="policy_error", accepted=False, reason="ValueError: boom")],
                )
            if case.seed == 15:
                return dict(
                    success=False,
                    steps=2556,
                    termination="budget_exhausted",
                    failures=["policy_error"],
                    policy_debug=[dict(event="candidate", phase="policy_error", accepted=False, reason="BudgetExceededError: budget_exhausted")],
                )
            trace_path = output / "trace.json"
            verts = [[-0.04, -0.02, -0.015], [0.04, 0.02, 0.015], [0.04, -0.02, 0.015], [-0.04, 0.02, -0.015]]
            trace_path.write_text(json.dumps(dict(
                validation=False,
                task=case.task,
                hand=case.hand,
                engine=case.engine,
                seed=case.seed,
                target_indices=[0],
                objects_meta=[dict(handle_id="obj_0", role="target", vertices_local_m=verts, mass_kg=0.25)],
                object_poses=[[[0.35, -0.1, 0.04, 1.0, 0.0, 0.0, 0.0]]],
            )))
            return dict(
                success=False,
                steps=12,
                termination="completed",
                failures=["no_lift"],
                trace_path=str(trace_path),
                policy_debug=[
                    dict(event="candidate", phase="approach", accepted=True, reason="clear"),
                    dict(event="candidate", phase="lift", accepted=False, reason="slip"),
                ],
            )

        dev = train.Development(
            replace(self.case, fixture=False),
            [0, 8, 9, 12, 15],
            self.workspace,
            eval_case,
            self.root / "dev_out",
            session_root=self.root / "sess",
            broad_dev_pool=True,
            lab_enabled=True,
            max_dev_replays=16,
        )
        self.addCleanup(dev.close)
        batch = dev.replay_batch([dict(seed=8), dict(seed=9), dict(seed=12), dict(seed=15)])["results"]
        self.assertEqual(batch[0]["error"], "InvalidContractError")
        self.assertEqual(dev.replays, 3)
        self.assertIn(8, dev.invalid_seeds)
        self.assertIn("ValueError: boom", batch[1]["error_detail"])
        self.assertIn("BudgetExceededError: budget_exhausted", batch[3]["error_detail"])
        run_id = batch[2]["run_id"]
        only_approach = dev.trace_read(run_id=run_id, fields=["policy_debug"], phase="approach")["policy_debug"]
        self.assertEqual([r["phase"] for r in only_approach], ["approach"])

        preview = dict(
            task=self.case.task,
            hand=self.case.hand,
            seed=12,
            scene_type="tabletop",
            pose_stage="control_host_catalog_bbox_preview",
            table_height_m=0.0,
            fixtures=[],
            embodiments=[dict(side="right", arm_dof=7, hand_dof=12, home_q=[0.0] * 19, palm_link="palm", fingertip_count=5)],
            public_rigs=[dict(side="right", arm_dof=7, hand_dof=12, palm_link="palm", fingertip_links=["t1"])],
            objects=[dict(handle_id="obj_0", role="target", bbox_extents_m=[0.06, 0.06, 0.06])],
        )
        with patch.dict(os.environ, AG_ROBOTS_ROOT="", DG_SOURCE_REV=""), patch.object(train.lab, "inspect_dev_scene", return_value=preview):
            inspected = dev.scene_inspector(seed=12, include_pc0=False)
        self.assertEqual(inspected["pose_stage"], "hydrated_from_dev_replay_trace")
        self.assertEqual(inspected["objects"][0]["mass_kg"], 0.25)
        self.assertAlmostEqual(inspected["objects"][0]["bbox_extents_m"][0], 0.08)

        stale_trace_path = Path(dev.runs[run_id][4])
        stale_payload = json.loads(stale_trace_path.read_text())
        stale_payload["scene_recipe_digest"] = "stale_recipe_digest"
        stale_trace_path.write_text(json.dumps(stale_payload))
        with patch.dict(os.environ, AG_ROBOTS_ROOT="", DG_SOURCE_REV=""), patch.object(train.lab, "inspect_dev_scene", return_value=preview):
            not_hydrated = dev.scene_inspector(seed=12, include_pc0=False)
        self.assertEqual(not_hydrated["pose_stage"], "control_host_catalog_bbox_preview")

        rel_root = self.root / "releases"
        for rev, pkg_body in (("rev_a", "X = 1\n"), ("rev_b", "X = 1\n"), ("rev_c", "X = 2\n")):
            for sub in ("packages", "trusted"):
                folder = rel_root / rev / sub
                folder.mkdir(parents=True)
                (folder / "mod.py").write_text(pkg_body)
        link = rel_root / "current"
        link.symlink_to(rel_root / "rev_b")
        wiring._tree_physics_digest.cache_clear()
        self.assertTrue(wiring._release_runtime_compatible(link, "rev_a", "rev_b"))
        self.assertFalse(wiring._release_runtime_compatible(link, "rev_a", "rev_c"))

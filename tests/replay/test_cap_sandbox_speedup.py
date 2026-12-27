import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import cap_sandbox_train as train


class ParallelDevelopment(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True, shared_entry=True)
        self.workspace = self.root / "workspace"
        self.entry = f"entries/{self.case.entry}.py"
        self.files = {"entries/__init__.py": "", "skills/__init__.py": "", self.entry: "v = 0"}
        train.materialize(self.workspace, self.files)

    def test_shared_modular_development_uses_each_rig_before_repeating_for_native_seeds(self):
        rigs = ("panda__bent_45deg__ability", "ur10e__straight_0deg__shadow", "z1__sharpa_wrist__xhand")
        for task, recipe, seeds in (("T3", None, [0, 1, 2, 3]), ("T5", "t5-pair-v1", [0, 3, 5, 8]),
                                    ("T7", None, [1, 4, 7, 10])):
            with self.subTest(task=task):
                case = train.Case(task, rigs[0], "cpu", seeds[0], 3, False, shared_entry=True,
                                  funnel=True, t5_recipe=recipe)
                dev = train.Development(case, seeds, self.workspace, self.fail, self.root, train_hands=rigs)
                self.addCleanup(dev.close)
                chosen = [dev._case(None, seed).hand for seed in seeds]
                self.assertCountEqual(chosen[:3], rigs)
                self.assertEqual(chosen[0], chosen[-1])
                self.assertEqual(dev._case(rigs[1], seeds[1]).hand, rigs[1])
                with self.assertRaises(ValueError):
                    dev._case("xhand", seeds[0])
                with self.assertRaises(ValueError):
                    dev._case(None, 99)
                with patch.object(dev, "replay_batch", return_value={"results": [{}]}) as batch:
                    dev.replay(seed=seeds[1])
                    item, = batch.call_args.args[0]
                    self.assertEqual(dev._case(item.get("hand"), item["seed"]).hand, chosen[1])

    def test_task_describe_selects_episode_independently_of_coding_session(self):
        dev = train.Development(self.case, [0, 2], self.workspace, self.fail, self.root)
        self.addCleanup(dev.close)
        session = Mock()
        server = train.DevelopmentServer(session, dev)
        req = dict(jsonrpc="2.0", id=1, method="tools/call",
                   params=dict(name="task_describe", arguments=dict(seed=2)))
        row = server.handle(req, "key")["result"]["structuredContent"]
        session.verify_token.assert_called_with("key")
        self.assertEqual(row["case"], dict(hand="xhand", seed=2))
        self.assertEqual(len(row["target_handles"]), 4)
        self.assertEqual(row["budget"]["max_wall_s"], 240.)
        self.assertEqual(row["mode"], train.ExecutionMode.FROZEN_POLICY.value)
        self.assertEqual(len(dev.describe_case()["target_handles"]), 2)
        with self.assertRaises(ValueError):
            dev.describe_case(seed=1)
        with self.assertRaises(ValueError):
            dev.describe_case(hand="shadow")

    def test_authenticated_batch_variants_overlap_and_return_in_request_order(self):
        barrier = threading.Barrier(4, timeout=5)
        released = threading.Event()

        def evaluate(case, files, *, output):
            output.mkdir(parents=True)
            barrier.wait()
            if case.seed == 0:
                released.set()
            else:
                self.assertTrue(released.wait(5))
            return dict(steps=case.seed, source=files[self.entry])

        dev = train.Development(self.case, [0, 1, 2], self.workspace, evaluate, self.root, eval_workers=6)
        train.materialize(self.workspace, {f"entries/{v}.py": f"v = {i}" for i, v in enumerate("ABCD")})
        session = Mock()
        server = train.DevelopmentServer(session, dev)
        req = dict(jsonrpc="2.0", id=1, method="tools/list")
        names = [t["name"] for t in server.handle(req, "key")["result"]["tools"]]
        self.assertIn("dev_replay_batch", names)
        cases = [dict(seed=s, variant=v) for s, v in zip([2, 1, 2, 0], "ABCD", strict=True)]
        req.update(method="tools/call", params=dict(name="dev_replay_batch", arguments=dict(cases=cases)))
        rows = server.handle(req, "key")["result"]["structuredContent"]["results"]
        session.verify_token.assert_called_with("key")
        self.assertEqual([r["steps"] for r in rows], [2, 1, 2, 0])
        self.assertEqual([r["source"] for r in rows], [f"v = {i}" for i in range(4)])
        self.assertEqual((dev.calls, dev.replays, dev.denied), (1, 4, 0))
        self.assertEqual(train.snapshot(self.workspace)[self.entry], "v = 0")
        self.assertEqual(len(set(json.loads(line)["policy_sha256"] for line in dev.replay_log.read_text().splitlines())), 4)

    def test_immutable_bundles_latest_alias_and_source_only_snapshot(self):
        def evaluate(case, files, *, output):
            output.mkdir(parents=True)
            path = output / "trace.json"
            path.write_text(json.dumps(dict(validation=False, task=case.task, seed=case.seed, hand=case.hand,
                                            q=[[0.0], [1.0]])))
            return dict(success=False, steps=1, termination="completed", failures=["no_lift"],
                        diagnostics=dict(failure_stage="lift", keyframes=[1]), trace_path=str(path),
                        policy_debug=[dict(stage="plan", value=files[self.entry])])

        dev = train.Development(self.case, [0], self.workspace, evaluate, self.root)
        first = dev.replay()
        self.assertEqual(first["run_id"], "r0001")
        self.assertTrue({"top_margins", "plan_funnel_summary", "failure_stage", "artifacts"} <= first.keys())
        bundle = self.workspace / first["bundle_relpath"]
        debug = bundle / "policy_debug.jsonl"
        self.assertEqual(json.loads(debug.read_text())["value"], "v = 0")
        (self.workspace / self.entry).write_text("v = 2")
        results = dev.replay_batch([dict(seed=0)] * 2)["results"]
        self.assertEqual([r["run_id"] for r in results], ["r0002", "r0003"])
        self.assertEqual(dev.inspect_failure(hand="xhand", seed=0)["run_id"], "r0003")
        dev.reset()
        self.assertEqual(dev.inspect_failure(run_id="r0001")["diagnostics"]["keyframes"], [1])
        self.assertEqual(json.loads(debug.read_text())["value"], "v = 0")
        for directory in ("debug_visuals", ".dev_checkpoints", "debug_runs"):
            train.materialize(self.workspace / directory, self.files)
        (self.workspace / "EXPERIMENT_LEDGER.json").write_text("[]")
        self.assertEqual(train.snapshot(self.workspace), {**self.files, self.entry: "v = 2"})

    def test_feedback_appends_matching_round_and_current_policy_to_trace_and_optional_inbox(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, lab_enabled=True,
                                train_hands=("xhand", "shadow"), round_number=12)
        server = train.DevelopmentServer(Mock(), dev)
        request = dict(jsonrpc="2.0", id=1, method="tools/list")
        tools = server.handle(request, "key")["result"]["tools"]
        schema = next(t["inputSchema"] for t in tools if t["name"] == "dev_report_feedback")
        self.assertEqual(schema["required"], ["category", "title", "detail"])
        self.assertEqual(schema["properties"]["severity"]["default"], "medium")
        inbox = self.root / "inbox.jsonl"
        trace = dev.trace_dir / "mcp_feedback.jsonl"
        args = dict(category="missing_observation", title="x" * 160, detail="a\n" * 600)
        (self.workspace / self.entry).write_text("v = 1")
        with patch.dict(os.environ, DG_MCP_FEEDBACK_INBOX=str(inbox)):
            request.update(method="tools/call", params=dict(name="dev_report_feedback", arguments=args))
            self.assertEqual(server.handle(request, "key")["result"]["structuredContent"], {"recorded": True})
            dev.report_feedback("mcp_bug", "ticks", "invalid range", "dev_trace_read", "high")
            for bad in (dict(category="other"), dict(severity="urgent"), dict(title="x" * 161),
                        dict(detail="x" * 1201), dict(tool_name=1)):
                with self.assertRaises(ValueError):
                    dev.report_feedback(**{**args, **bad})
        self.assertEqual(inbox.read_bytes(), trace.read_bytes())
        first, second = map(json.loads, inbox.read_text().splitlines())
        self.assertGreater(first.pop("timestamp_unix"), 0)
        self.assertEqual(first, dict(args, detail=" ".join(["a"] * 600), task="T5", hand=self.case.hand, train_hands=list(dev.train_hands),
                                     round=12, policy_sha256=train.digest(train.snapshot(self.workspace)),
                                     severity="medium", tool_name=None))
        self.assertEqual((second["tool_name"], second["severity"]), ("dev_trace_read", "high"))
        with patch.dict(os.environ, DG_MCP_FEEDBACK_INBOX=""):
            dev.report_feedback("sandbox_env", "imports", "missing dependency")
        self.assertEqual(len(trace.read_text().splitlines()), 3)
        self.assertEqual(len(inbox.read_text().splitlines()), 2)

    def test_lab_advertises_numeric_tick_arrays_for_trace_and_camera(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, lab_enabled=True)
        server = train.DevelopmentServer(Mock(), dev)
        request = dict(jsonrpc="2.0", id=1, method="tools/list")
        schemas = {t["name"]: t["inputSchema"]["properties"]
                   for t in server.handle(request, "key")["result"]["tools"]}
        for name in ("dev_trace_read", "dev_render_camera"):
            self.assertEqual(schemas[name]["ticks"]["items"], dict(type="integer", minimum=0))
        interval = schemas["dev_trace_read"]["tick_range"]
        self.assertEqual((interval["items"]["type"], interval["minItems"], interval["maxItems"]), ("integer", 2, 2))

    def test_forgiving_tick_inputs_keep_integer_validation(self):
        for value in ([0, 50], ["0", "50"], "[0, 50]", "0,50"):
            self.assertEqual(train._ticks(value), [0, 50])
        self.assertEqual(train._ticks(0), [0])
        self.assertEqual(train._ticks("50"), [50])
        for bad in ([False], "-1", "[0.5]", "null", "bad", True):
            with self.assertRaises(ValueError):
                train._ticks(bad)

    def test_lab_camera_interactive_joints_and_audit(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, lab_enabled=True)
        server = train.DevelopmentServer(Mock(), dev)

        def call(name, **args):
            request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=args))
            response = server.handle(request, "key")
            self.assertIn("result", response)
            return response["result"]["structuredContent"]

        opened = call("dev_env_open", seed=0)
        self.addCleanup(dev.manager.close_all)
        env_id = opened["env_id"]
        q = call("dev_env_observe", env_id=env_id)["observation"]["positions_rad"]
        call("dev_env_step", env_id=env_id, targets_rad=[q], duration_s=3 / opened["spec_summary"]["control_hz"])
        self.assertEqual(call("dev_env_render", env_id=env_id)["ticks"], [3])
        closed = call("dev_env_close", env_id=env_id)
        self.assertTrue((self.workspace / closed["trace_path"]).is_file())
        self.assertFalse(Path(closed["trace_path"]).is_absolute())
        rows = [json.loads(s) for s in (dev.trace_dir / "interactive_env.jsonl").read_text().splitlines()]
        self.assertEqual([r["action"] for r in rows], ["open", "observe", "step", "render", "close"])
        self.assertEqual(rows[2]["applied_tick"], 3)
        for target in ("env", "trajectory"):
            image = call("dev_render_camera", target=target, seed=0, q_traj=[q, q])
            self.assertEqual(image["target"], target)
            self.assertTrue((self.workspace / image["image_path"]).is_file())

    def test_env_mcp_omitted_id_and_actionable_limit_and_expiry(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, lab_enabled=True)
        server = train.DevelopmentServer(Mock(), dev)

        def call(name, **arguments):
            request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="dev_env_" + name,
                                                                               arguments=arguments))
            return server.handle(request, "key")["result"]["structuredContent"]

        opened = call("open", lease_s=1.)
        self.addCleanup(dev.manager.close_all)
        env_id = opened["env_id"]
        q = call("observe")["observation"]["positions_rad"]
        spec = opened["spec_summary"]
        low, high = spec["joint_limits_rad"][0]
        error = call("step", targets_rad=[q, [high + 1, *q[1:]]], duration_s=.1)
        expected = dict(tick=1, joint_index=0, joint_name=spec["joint_names"][0],
                        value_rad=high + 1, lower_rad=low, upper_rad=high)
        self.assertEqual({key: error[key] for key in expected}, expected)
        self.assertEqual(call("render")["env_id"], env_id)
        self.assertEqual(call("reset")["env_id"], env_id)
        dev.manager._active[env_id].deadline = 0.
        for action in ("observe", "render", "reset", "close"):
            self.assertEqual(call(action, env_id=env_id)["error"], "lease_expired")

    def test_broad_dev_seed_and_resumed_run_index(self):
        def evaluate(case, files, *, output):
            self.assertFalse(case.validation)
            self.assertEqual((case.fold, case.split), (3, "train"))
            return dict(success=False, steps=1, termination="completed", failures=["no_lift"])

        def create():
            return train.Development(self.case, [0], self.workspace, evaluate, self.root, session_root=self.root,
                                     broad_dev_pool=True, validation_seeds=[981])

        dev = create()
        for tool in (dev.trace_read, dev.explain_verdict):
            self.assertEqual(tool(hand="xhand", seed=990)["error"], "replay_required")
            self.assertEqual(tool(run_id="r9999")["available_runs"], [])
        for seed in (981, -1, True, 2.5):
            for tool in (dev.env_open, dev.scene_inspector, dev.replay):
                with self.assertRaises(ValueError):
                    tool(seed=seed)
        opened = dev.env_open(seed=990)
        self.addCleanup(dev.manager.close_all)
        self.assertEqual(opened["seed"], 990)
        dev.env_close()
        self.assertIn("public_rigs", dev.scene_inspector(seed=990, include_pc0=False))
        rid = dev.replay(seed=990)["run_id"]
        dev.save_runs()
        train.sync_workspace(self.workspace, self.files, [])
        resumed = create()
        self.assertEqual(resumed.explain_verdict(seed=990)["run_id"], rid)
        self.assertEqual(resumed.trace_read(run_id=rid, fields=["policy_debug"])["run_id"], rid)
        self.assertNotEqual(resumed.replay(seed=1001)["run_id"], rid)
        for residue in (1, 2):
            dev = train.Development(replace(self.case, task="T7", seed=residue), [residue], self.workspace,
                                    evaluate, self.root, broad_dev_pool=True)
            self.assertEqual(dev._case(None, 300 + residue).seed, 300 + residue)
            with self.assertRaises(ValueError):
                dev._case(None, 303 - residue)

    def test_shadow_coding_and_cotrain_inspector_use_the_installed_dual_rig(self):
        import environment
        from dg_contracts import KinematicJointSpec

        fixture = replace(self.case, task="T6")
        scene = train.compiler_for(fixture).compile_episode(train.TaskId("T6"), "tier0", 0, train.TRACK, train.CODING)
        xyz = (0., 0., 0.)
        joints = tuple(KinematicJointSpec(f"joint{i}", f"link{i}", f"link{i+1}", "fixed", xyz, xyz)
                       for i in range(35))
        spheres = (("link1", xyz, .01),) * 266
        bodies = tuple(replace(e, embodiment_id="shadow_" + e.side, palm_link="shadow_palm",
                               joint_names=tuple("shadow_" + n for n in e.joint_names),
                               kinematic_joints=joints, link_collision_spheres=spheres) for e in scene.embodiments)
        results = []

        def installation(root, hand, dual):
            self.assertEqual((root, dual), (self.root, True))
            return Mock(embodiments=bodies if hand == "shadow" else scene.embodiments,
                        homes=scene.initial_robot_q, digests=scene.embodiment_urdf_sha256s)

        class Agent:
            last_isolation_report = last_meter = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                results.extend([session.describe_task(), dev.scene_inspector(include_pc0=False),
                                dev.scene_inspector(hand="xhand", include_pc0=False)])
                return Mock(terminated_early=False)

        argv = ["train", "--out", str(self.root / "run"), "--remote-eval-cmd", "remote", "--task", "T6",
                "--train-hands", "shadow", "xhand", "--max-rounds", "1", "--seeds", "0"]
        row = dict(success=False, steps=1, failures=["no_lift"], termination="completed")
        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", return_value=row), \
                patch.object(train, "AgentPolicySandbox", Agent), patch.object(train, "proxy_config", return_value=None), \
                patch.dict(train.os.environ, AG_ROBOTS_ROOT=str(self.root)), \
                patch.object(environment, "installation", installation), \
                patch.object(train.lab, "inspect_dev_scene", side_effect=lambda case, **kw: dict(hand=case.hand)):
            train.main()
        spec, both, single = results
        self.assertEqual(spec.embodiments, bodies)
        self.assertTrue(all(name.startswith("shadow_") for name in spec.joint_names))
        self.assertEqual(set(both["by_hand"]), {"shadow", "xhand"})
        self.assertEqual(both["public_rigs"], [train.to_json_dict(e) for e in bodies])
        for summary in both["embodiments"]:
            self.assertEqual((summary["kinematic_joints_count"], summary["sphere_count"]), (35, 266))
        self.assertEqual(single["public_rigs"], both["by_hand"]["xhand"]["public_rigs"])

    def test_full_train_shards_are_disjoint_and_blind(self):
        import eval_sharded

        case = replace(self.case, fixture=False)
        args = train.argparse.Namespace(split="train", eval_workers=2, policy_python=None, seeds=[0],
                                        full_val_scope="base_models", full_train_scope="all_instances")

        def merge(output):
            fold = int(output.parent.name)
            return dict(split="train", fold=fold, scope=scope, policy_sha256=train.digest(self.files),
                        overall=dict(successes=1, scheduled=2, completed=2, valid_physical=2, infra_error=0), failure_counts=dict(no_lift=1),
                        aspect_bucket=dict(flat=dict(successes=1, completed=2)), mass_bucket={}, size_bucket={},
                        outcomes={"private": True})

        for scale, scope, folds in (("full_train", "all_instances", list(range(5))),
                                    ("full_val_fold", "base_models", [3])):
            with patch.object(train.subprocess, "run") as run, patch.object(eval_sharded, "merge_shards", merge):
                result = train._sharded_metrics(args, case, ["xhand"], self.files, scale, self.root / scale)
            self.assertEqual(result["val_n"], 2 * len(folds))
            self.assertNotIn("private", json.dumps(result))
            commands = [c.args[0] for c in run.call_args_list]
            self.assertEqual([int(c[c.index("--fold") + 1]) for c in commands], folds)
            for command in commands:
                self.assertIn("--parallel-shards", command)
                self.assertEqual(command[command.index("--split") + 1], "train")
                self.assertEqual(command[command.index("--scope") + 1], scope)
                self.assertNotIn("--allow-sealed-test", command)
        for seeds, expected in (([1, 4], [1, 4]), ([2], [2, 5]), ([0, 1, 2], [0, 1, 2, 4, 5])):
            args.seeds = seeds
            with patch.object(train.subprocess, "run") as run, patch.object(eval_sharded, "merge_shards", merge):
                result = train._sharded_metrics(args, replace(case, task="T7"), ["xhand"], self.files,
                                                "full_val_fold", self.root / f"variants-{seeds[0]}")
            commands = [c.args[0] for c in run.call_args_list]
            self.assertEqual([int(c[c.index("--seed") + 1]) for c in commands], expected)
            self.assertEqual(result["val_n"], 2 * len(expected))
            for command in commands:
                self.assertEqual(command[command.index("--t7-seed-modulus") + 1], "6")
        args.split = "sealed-test"
        with self.assertRaises(ValueError):
            train._sharded_metrics(args, case, ["xhand"], self.files, "full_train", self.root)

    def test_scale_schema_and_blind_reports_preserve_default_promotion(self):
        out = self.root / "run"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--agent-triggered-eval",
                "--broad-dev-pool", "--max-rounds", "1", "--seeds", "0", "--validation-seeds", "101", "102"]
        results = []
        test = self

        class Agent:
            last_isolation_report = last_meter = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                test.assertTrue(dev.broad_dev_pool)
                spec = train.tool_schema(dev.eval_submit)["properties"]["scale"]
                test.assertEqual(spec["default"], "default")
                test.assertEqual(spec["enum"], ["default", "fast", "standard", "broad", "full_val_fold", "full_train"])
                with test.assertRaises(ValueError):
                    dev.eval_submit(scale="sealed-test")
                (dev.workspace / "skills/edit.py").write_text("v = 1")
                for scale in ("fast", "standard", "broad"):
                    results.append(dev.eval_submit(scale=scale))
                return Mock(terminated_early=False)

        def evaluate(case, files, **kwargs):
            self.assertEqual((case.split, case.fold), ("train", 3))
            ok = "skills/edit.py" in files and case.scale_profile is None
            return dict(success=ok, steps=1, failures=[] if ok else ["no_lift"], termination="completed")

        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), \
                patch.object(train, "AgentPolicySandbox", Agent), patch.object(train, "proxy_config", return_value=None):
            train.main()
        self.assertEqual([r["val_n"] for r in results], [12, 32, 100])
        for row in results:
            self.assertTrue(row["promoted"])
            self.assertEqual(row["val_successes"], 0)
            self.assertEqual(sum(b["n"] for b in row["buckets"].values()), row["val_n"])
            self.assertNotIn("seed", json.dumps(row))
        records = (out / "history.jsonl").read_text().splitlines()
        self.assertEqual(len(records), 2)
        self.assertEqual(json.loads(records[1])["validation"]["n"], 2)
        config = self.root / "eval_config.json"
        for invalid in (dict(split="sealed-test"), dict(full_val_scope="sealed-test"), dict(fold=0)):
            config.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                train.reload_eval_config(train.argparse.Namespace(eval_config=config))

    def test_dev_policy_debug_is_captured_only_for_development(self):
        files = dict(self.files)
        files[self.entry] = (
            'def run_episode(client):\n'
            '    client.log_debug("start")\n'
            '    client.debug_candidate("reach", True)\n'
            '    return client.give_up("done")\n'
        )
        for validation in (False, True):
            sim = train.DeterministicCpuSimBackend()
            sim.last_max_penetration_tick = 0
            result = train.local_eval(train.replace(self.case, validation=validation), files,
                                      sim, self.root / str(validation), b"x" * 32, sys.executable)
            self.assertEqual(result["max_penetration_tick"], 0)
            if validation:
                self.assertNotIn("policy_debug", result)
            else:
                self.assertEqual([r["event"] for r in result["policy_debug"]], ["start", "candidate"])

    def test_checkpoint_diff_restore_and_exclusions(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root)
        saved = dev.checkpoint("save", "first", "original")
        self.assertEqual(saved["policy_sha256"], train.digest(self.files))
        self.assertEqual(dev.checkpoint()["checkpoints"], [dict(name="first", note="original")])
        (self.workspace / self.entry).unlink()
        (self.workspace / "skills/new.py").write_text("v = 2")
        diff = dev.checkpoint("diff", "first")
        self.assertEqual(diff["changed_files"], [self.entry, "skills/new.py"])
        self.assertIn("+v = 2", diff["diff"])
        dev.checkpoint("restore", "first")
        self.assertEqual(train.snapshot(self.workspace), self.files)
        with self.assertRaises(ValueError):
            dev.checkpoint("save", "../escape")

    def test_audit_includes_denied_failed_success_and_image_calls(self):
        import cap_visual_debug as visual

        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, lab_enabled=True)
        dev.manager = Mock()
        dev.manager.current_trace.return_value = {"q": [[0.0]]}
        server = train.DevelopmentServer(Mock(), dev)
        calls = [("dev_reset", {}), ("dev_replay", {"seed": 99}), ("bad", {}),
                 ("dev_env_render", {"env_id": "test"})]
        rendered = dict(image_b64="YWJj", mime_type="image/jpeg")
        with patch.object(visual, "render_custom_camera", return_value=rendered, create=True), \
                patch.object(visual, "mcp_image_content_block", return_value=dict(type="image", data="YWJj")):
            responses = [server.handle(dict(jsonrpc="2.0", id=i, method="tools/call",
                                             params=dict(name=name, arguments=args)), "key")
                         for i, (name, args) in enumerate(calls)]
        self.assertEqual(responses[-1]["result"]["content"][1]["type"], "image")
        rows = [json.loads(s) for s in (dev.trace_dir / "mcp_calls.jsonl").read_text().splitlines()]
        self.assertEqual([r["call_seq"] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r["tool"] for r in rows], [c[0] for c in calls])
        self.assertEqual([r["ok"] for r in rows], [True, False, False, True])
        self.assertTrue(rows[-1]["has_image"])
        self.assertEqual((self.workspace / rows[-1]["artifact_paths"][0]).read_bytes(), b"abc")
        self.assertEqual(json.loads((dev.trace_dir / "interactive_env.jsonl").read_text())["env_id"], "test")

    def test_eval_submit_blind_signed_promotion_cache_and_no_duplicate(self):
        out = self.root / "run"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--agent-triggered-eval",
                "--max-rounds", "1", "--seeds", "0", "--validation-seeds", "101", "102",
                "--zero-shot-hands", "shadow", "--eval-workers", "3"]
        seen, responses = [], []

        def evaluate(case, files, **kwargs):
            changed = "skills/edit.py" in files
            seen.append((changed, case.hand, case.seed))
            ok = changed and case.seed != 102
            return dict(success=ok, steps=1, failures=[] if ok else ["no_lift"], termination="completed",
                        trajectory="private-trajectory")

        class Agent:
            last_isolation_report = last_meter = last_stderr_tail = None

            def __init__(self, config):
                pass

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                server = train.DevelopmentServer(Mock(), dev)
                path = dev.workspace / "skills/edit.py"
                path.write_text("if arm.profile: pass")
                with self_test.assertRaises(ValueError):
                    dev.eval_submit()
                path.write_text("v = 1")
                dev.replay()
                request = dict(jsonrpc="2.0", id=1, method="tools/call",
                               params=dict(name="eval_submit", arguments=dict(note="test")))
                responses.append(server.handle(request, "key"))
                return Mock(terminated_early=False)

        self_test = self
        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), \
                patch.object(train, "AgentPolicySandbox", Agent), patch.object(train, "proxy_config", return_value=None):
            train.main()
        result = responses[0]["result"]["structuredContent"]
        self.assertEqual(set(result), set("eval_round policy_sha256 dev_successes dev_n val_successes val_n "
                                          "wilson_ci95 val_failure_counts promoted best_successes note scale buckets".split()))
        self.assertEqual((result["val_successes"], result["val_n"], result["val_failure_counts"]), (1, 2, {"no_lift": 1}))
        self.assertTrue(result["promoted"])
        for private in ("shadow", "zero_shot", "trajectory", "seed", "results"):
            self.assertNotIn(private, json.dumps(responses))
        self.assertEqual(seen.count((True, "xhand", 0)), 1)
        self.assertIn((True, "shadow", 102), seen)
        records = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["telemetry"]["dev_final_cached"], 1)
        self.assertEqual(records[1]["telemetry"]["dev_replay_calls"], 1)
        self.assertTrue({"llm_tokens_in", "llm_tokens_out", "llm_cost_usd", "llm_cost_known"}
                        <= records[1]["telemetry"].keys())
        signature = records[1].pop("signature")
        self.assertEqual(signature, train.hmac.new(train.signing_key(out), json.dumps(records[1], sort_keys=True).encode(),
                                                   train.hashlib.sha256).hexdigest())
        self.assertEqual(train.digest(train.snapshot(out / "best_policy")), result["policy_sha256"])
        trace = out / "round-000001/agent_trace"
        self.assertEqual(json.loads((trace / "eval_submits.jsonl").read_text()), result)
        for name in ("interactive_env", "mcp_calls", "dev_replays", "codex_stdout"):
            self.assertTrue((trace / f"{name}.jsonl").exists())

    def test_invalid_cases_reject_entire_batch_before_dispatch(self):
        evaluate = Mock()
        dev = train.Development(self.case, [0], self.workspace, evaluate, self.root, max_dev_replays=2)
        train.materialize(self.workspace, {"entries/A.py": "if arm.profile: pass"})
        for bad in (dict(seed=10), dict(seed=True), {}, dict(seed=0, hand="shadow"), dict(seed=0, split="test"),
                    dict(seed=0, variant="../A"), dict(seed=0, variant="missing"), dict(seed=0, variant="A")):
            with self.assertRaises(ValueError):
                dev.replay_batch([dict(seed=0), bad])
        for cases in ([], [dict(seed=0)] * 9, [dict(seed=0)] * 3):
            with self.assertRaises(ValueError):
                dev.replay_batch(cases)
        evaluate.assert_not_called()
        self.assertEqual(dev.replays, 0)

    def test_concurrent_single_calls_share_atomic_budget_with_batches(self):
        barrier = threading.Barrier(3, timeout=5)
        release = threading.Event()

        def evaluate(case, files, *, output):
            barrier.wait()
            release.wait(5)
            return dict(steps=case.seed)

        dev = train.Development(self.case, [0, 1], self.workspace, evaluate, self.root, max_dev_replays=3)
        with ThreadPoolExecutor(2) as pool:
            calls = [pool.submit(dev.replay, seed=i) for i in range(2)]
            barrier.wait()
            try:
                self.assertEqual(dev.inspect_failure(), {"in_progress": True})
                with self.assertRaisesRegex(ValueError, "budget"):
                    dev.replay_batch([dict(seed=0), dict(seed=1)])
            finally:
                release.set()
            self.assertEqual([c.result()["steps"] for c in calls], [0, 1])
        dev.evaluate = Mock(side_effect=RuntimeError("private"))
        failure = dev.replay_batch([dict(seed=0)])["results"][0]
        self.assertEqual((failure["error"], failure["run_id"]), ("RuntimeError", "r0003"))
        self.assertNotIn("private", json.dumps(failure))
        with self.assertRaisesRegex(ValueError, "budget"):
            dev.replay()
        self.assertEqual(sorted(json.loads(r)["call_index"] for r in dev.replay_log.read_text().splitlines()), [1, 2, 3])

    def test_expansion_rebaselines_promoted_policy_once_and_preserves_hidden_results(self):
        args = train.argparse.Namespace(
            task="T5", hand="xhand", engine="cpu", fold=3, split="train", seeds=[0],
            validation_seeds=[10], smoke_cpu=True, remote_eval_cmd=None, out=self.root / "run",
            resume=False, max_rounds=1, validate_every=1, zero_shot_hands=["shadow"])
        calls = []

        def code(args, case, files, evaluate_case, output, key, history):
            self.assertNotIn("shadow", json.dumps(history))
            files["skills/iteration.py"] = "v = 1" if not args.resume else "v = 2"
            return files, {}, {}

        def evaluate(case, files, **kwargs):
            version = files.get("skills/iteration.py")
            calls.append((case.hand, case.seed, version))
            ok = version == "v = 1" or case.seed in (0, 10)
            return dict(success=ok, steps=1, failures=[] if ok else ["no_lift"], termination="completed")

        with patch.object(train, "coding_round", code), patch.object(train, "evaluate", evaluate):
            train.train(args)
            history = args.out / "history.jsonl"
            old = history.read_bytes()
            calls.clear()
            args.resume, args.max_rounds, args.validation_seeds = True, 2, [10, 11, 12]
            train.train(args)
            self.assertTrue(history.read_bytes().startswith(old))
            self.assertEqual(calls[:6], [(h, s, "v = 1") for h in ("xhand", "shadow") for s in (10, 11, 12)])
            self.assertEqual(json.loads((args.out / "rebaseline.json").read_text())["validation"]["successes"], 3)
            self.assertFalse(json.loads(history.read_text().splitlines()[-1])["promoted"])
            calls.clear()
            train.train(args)
            self.assertEqual(calls, [])
            self.assertEqual(train.snapshot(args.out / "best_policy")["skills/iteration.py"], "v = 1")
            for invalid in ([10], [11, 10, 12], [10, 11, 13]):
                args.validation_seeds = invalid
                with self.assertRaises(ValueError):
                    train.train(args)

    def test_expanded_checkpoint_keeps_policy_errors_as_failures_without_promoting_errors(self):
        args = train.argparse.Namespace(
            task="T5", hand="xhand", engine="cpu", fold=3, split="train", seeds=[0],
            validation_seeds=[10], smoke_cpu=True, remote_eval_cmd=None, out=self.root / "run",
            resume=False, max_rounds=1, validate_every=1, zero_shot_hands=["shadow"])

        def evaluate(case, files, **kwargs):
            if case.seed == 11:
                return dict(success=False, steps=0, failures=["policy_error"], termination="policy_error")
            return dict(success=True, steps=1, failures=[], termination="completed")

        def code(args, case, files, evaluate_case, output, key, history):
            self.assertNotIn("shadow", json.dumps(history))
            files["skills/iteration.py"] = f"v = {history['round']}"
            return files, {}, {}

        with patch.object(train, "coding_round", code), patch.object(train, "evaluate", evaluate):
            train.train(args)
            args.resume, args.max_rounds, args.validation_seeds = True, 2, [10, 11]
            train.train(args)
            report = json.loads((args.out / "rebaseline.json").read_text())
            for group in (report["validation"], report["zero_shot_validation"]["shadow"]):
                self.assertEqual((group["successes"], group["n"]), (1, 2))
                self.assertEqual(group["results"][1]["failures"], ["policy_error"])
            candidate = json.loads((args.out / "history.jsonl").read_text().splitlines()[-1])
            self.assertFalse(candidate["promoted"])
            self.assertEqual(candidate["feedback"]["outcome"], "candidate execution failed")
            args.resume, args.out = False, self.root / "fresh"
            with self.assertRaisesRegex(RuntimeError, "initial policy failed"):
                train.train(args)

    def test_live_per_task_schedule_preserves_resume_order_and_group_budget(self):
        config = self.root / "eval_config.json"
        pools = dict(t6=[13, 529, 1534, 1616], t7_in_box=[275, 1616, 1745, 1787])
        config.write_text(json.dumps(dict(num_val_seeds=4, val_seed_pool=pools, eval_workers=8,
                                          max_dev_replays_single=24, max_dev_replays_cotrain=32)))
        args = train.argparse.Namespace(task="T6", fold=3, seeds=[41], eval_config=config)
        train.reload_eval_config(args)
        self.assertEqual(args.validation_seeds, pools["t6"])
        self.assertEqual((args.eval_workers, args.max_dev_replays), (8, 24))
        args.task, args.train_hands = "T7", ["xhand", "shadow"]
        train.reload_eval_config(args)
        self.assertEqual(args.validation_seeds, pools["t7_in_box"])
        self.assertEqual(args.max_dev_replays, 32)

    def test_causal_diagnostics_are_compact_on_replay_and_keyed_on_inspect(self):
        def evaluate(case, files, **kwargs):
            return dict(success=False, steps=8, failures=["no_lift"], termination="completed",
                        diagnostics=dict(failure_stage="lift", executed_action_ticks=8, first_failure_tick=2,
                                         raw_termination_hint="completed", keyframes=[case.seed]))

        dev = train.Development(self.case, [0, 1], self.workspace, evaluate, self.root)
        rows = dev.replay_batch([dict(seed=i) for i in (0, 1)])["results"]
        self.assertEqual(rows[0]["failure_stage"], "lift")
        self.assertNotIn("diagnostics", rows[0])
        self.assertEqual(rows[0]["keyframes"], [0])
        self.assertEqual(dev.inspect_failure(hand="xhand", seed=1)["diagnostics"]["keyframes"], [1])
        self.assertEqual(dev.replay(seed=0)["first_failure_tick"], 2)
        self.assertEqual(dev.inspect_failure()["diagnostics"], dev.last_diagnostics)
        self.assertEqual(dev.last_diagnostics["keyframes"], [0])
        self.assertNotIn("failure_stage", dev.verified_dev_cache[train.digest(self.files), "xhand", 0])
        dev.reset()
        self.assertEqual(dev.inspect_failure(seed=1), {})

    def test_session_rotation_rollback_and_verified_replay_reuse(self):
        @dataclass(frozen=True)
        class Config(train.AgentSandboxConfig):
            persistent_home: Path | None = None
            persistent_workspace: Path | None = None
            resume_thread_id: str | None = None

        configs, physical = [], []
        out = self.root / "run"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--persistent-session",
                "--session-rotate-every", "2", "--max-rounds", "5", "--seeds", "0", "1",
                "--validation-seeds", "107", "--zero-shot-hands", "shadow"]

        class Agent:
            last_isolation_report = last_meter = last_stderr_tail = None

            def __init__(self, config):
                configs.append(config)
                self.last_thread_id = config.resume_thread_id or f"thread-{len(configs)}"

            def run(self, session, mcp_broker_factory):
                dev = mcp_broker_factory.func.__self__
                if len(configs) == 4:
                    raise TimeoutError
                if (dev.workspace / "skills/stale.py").exists():
                    raise AssertionError("rollback did not restore the active policy")
                if len(configs) in (1, 3):
                    (dev.workspace / "skills/stale.py").write_text("v = 1")
                dev.replay(seed=0)
                return Mock(terminated_early=False)

        def evaluate(case, files, *, output, **kwargs):
            if "dev_final" in output.parts and "baseline" not in output.parts:
                physical.append(case.seed)
            return dict(success=True, steps=2, failures=[], termination="completed")

        with patch.object(sys, "argv", argv), patch.object(train, "AgentSandboxConfig", Config), \
                patch.object(train, "AgentPolicySandbox", Agent), patch.object(train, "evaluate", evaluate), \
                patch.object(train, "proxy_config", return_value=None):
            train.main()
        self.assertEqual([c.resume_thread_id for c in configs], [None, "thread-1", None, "thread-3", None])
        for config in configs:
            self.assertEqual(config.prompt_override,
                             "Improve policy success on T5. Lift and hold all designated objects simultaneously.")
        self.assertNotIn("shadow", configs[1].prompt_override)
        self.assertNotIn('"val":', configs[2].prompt_override)
        self.assertEqual(physical, [1] * 2)
        rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        self.assertTrue(rows[1]["dev_scoreboard"][0]["cached_from_dev_replay"])
        self.assertEqual(rows[1]["telemetry"]["dev_final_physical"], 1)
        self.assertFalse(rows[1]["promoted"])
        self.assertEqual(rows[4]["telemetry"]["resume_error"], "timeout")
        root = out / "agent_session" / "objective_v1"
        state = train.session_state(root)
        self.assertEqual((state["thread_id"], state["thread_rounds"]), ("thread-5", 1))
        self.assertEqual(rows[2]["feedback"]["outcome"], "unchanged_policy_skipped")
        self.assertNotIn("validation", rows[2])
        self.assertNotIn("zero_shot_validation", rows[2])
        self.assertEqual(rows[-1]["noop_streak"], 2)
        self.assertNotIn("note", state["ledger"][-1])
        self.assertEqual(len(state["ledger"]), 5)
        self.assertEqual(configs[-1].persistent_home, root / "codex_home")
        ledger = configs[-1].persistent_workspace / "EXPERIMENT_LEDGER.json"
        self.assertEqual(ledger.stat().st_mode & 0o222, 0)
        self.assertEqual(json.loads(ledger.read_text()), state["ledger"])
        self.assertEqual(train.snapshot(ledger.parent), train.snapshot(out / "best_policy"))

    def test_joint_validation_batch_overlaps_zero_shot_and_reloads_budget(self):
        out, config = self.root / "run", self.root / "eval_config.json"
        config.write_text(json.dumps(dict(eval_workers=2, val_seed_pool=[20, 21, 22])))
        barrier = threading.Barrier(2, timeout=5)
        seen = []
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--max-rounds", "2",
                "--num-val-seeds", "1", "--eval-config", str(config), "--zero-shot-hands", "shadow"]

        def evaluate(case, files, *, output, **kwargs):
            if case.validation and case.seed == 20:
                barrier.wait()
            ok = "skills/edit.py" in files
            return dict(success=ok, steps=2, failures=[] if ok else ["no_lift"], termination="completed")

        def code(args, case, files, evaluate_case, output, key, history):
            seen.append((args.validation_seeds, args.eval_workers, args.max_dev_replays))
            config.write_text(json.dumps(dict(num_val_seeds=3, eval_workers=4, max_dev_replays=9)))
            files["skills/edit.py"] = "v = 1"
            return files, {}, {}

        with patch.object(sys, "argv", argv), patch.object(train, "coding_round", code), \
                patch.object(train, "evaluate", evaluate):
            train.main()
        self.assertEqual(seen, [([20], 2, 0), ([20, 21, 22], 4, 9)])
        expanded = json.loads((out / "rebaseline.json").read_text())
        self.assertEqual(expanded["round"], 1)
        self.assertEqual(expanded["validation"]["successes"], 3)
        self.assertEqual(expanded["zero_shot_validation"]["shadow"]["n"], 3)
        self.assertFalse(json.loads((out / "history.jsonl").read_text().splitlines()[-1])["promoted"])

    def test_validation_seed_prefixes_and_subtypes(self):
        for task in ("T3", "T5", "T6", "T7", "T7_in_cabinet", "T7_in_box"):
            full = train.select_val_seeds(task, 50)
            self.assertEqual(len(set(full)), 50)
            for n in (12, 24):
                self.assertEqual(train.select_val_seeds(task, n), full[:n])
        self.assertEqual([s % 3 for s in train.select_val_seeds("T7", 5)], [1, 2, 1, 2, 1])
        pool = [10, 12, 14, 11, 13, 15]
        self.assertEqual(train.select_val_seeds("T6", 4, base_pool=pool), [10, 11, 12, 13])
        self.assertEqual(train.select_val_seeds("T7_in_box", 2, base_pool=pool), [14, 11])

    def test_replay_cache_excludes_errors_and_different_snapshots(self):
        success = dict(success=True, steps=1, failures=[], termination="completed")
        failed = dict(success=False, steps=1, failures=["policy_error"], termination="policy_error")
        evaluate = Mock(side_effect=[success, failed, dict(failed, steps=0), RuntimeError("private")])
        dev = train.Development(self.case, [0], self.workspace, evaluate, self.root)
        dev.replay()
        self.assertEqual(dev.verified_dev_cache[train.digest(self.files), "xhand", 0], success)
        (self.workspace / self.entry).write_text("v = 2")
        changed = train.digest(train.snapshot(self.workspace))
        for _ in range(3):
            dev.replay_batch([dict(seed=0)])
            self.assertNotIn((changed, "xhand", 0), dev.verified_dev_cache)

    def test_zero_success_regression_skips_both_validation_groups(self):
        out = self.root / "run"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--max-rounds", "1",
                "--seeds", "0", "1", "--validation-seeds", "10", "--zero-shot-hands", "shadow"]

        def evaluate(case, files, *, output, **kwargs):
            ok = "baseline" in output.parts
            if not ok:
                self.assertFalse(case.validation)
            return dict(success=ok, steps=2, failures=[] if ok else ["no_lift"], termination="completed")

        def code(args, case, files, evaluate_case, output, key, history):
            files["skills/edit.py"] = "v = 1"
            return files, {}, {}

        with patch.object(sys, "argv", argv), patch.object(train, "coding_round", code), \
                patch.object(train, "evaluate", evaluate):
            train.main()
        record = json.loads((out / "history.jsonl").read_text().splitlines()[-1])
        self.assertFalse(record["promoted"])
        self.assertNotIn("validation", record)
        self.assertNotIn("zero_shot_validation", record)

    def test_mcp_feedback_fixes_seed_errors_infra_refund_telemetry_and_lease(self):
        import isaac_rpc_bridge as bridge
        import cap_lab_bundle as bundle
        import numpy as np
        import subprocess as sp

        dev = train.Development(self.case, [0], self.workspace,
                                Mock(side_effect=sp.CalledProcessError(1, ["bridge"], stderr="/tmp/secret/fail: bad mesh")),
                                self.root, validation_seeds=[99], broad_dev_pool=False, max_dev_replays=2)
        with self.assertRaisesRegex(ValueError, "held-out validation fold"):
            dev._case("xhand", 99)
        with self.assertRaisesRegex(ValueError, "broad_dev_pool=False"):
            dev._case("xhand", 7)
        res = dev.replay_batch([dict(seed=0)])["results"][0]
        self.assertEqual(res["error"], "CalledProcessError")
        self.assertIn("bad mesh", res.get("error_detail", ""))
        self.assertNotIn("/tmp/secret", res.get("error_detail", ""))
        self.assertEqual(dev.replays, 0)

        fake_rec = type("Rec", (), {
            "task_metadata": {"commanded_q": np.array([[[0.0, 1.57079632679]]], dtype=np.float64)},
            "q": np.zeros((1, 1, 2), dtype=np.float64),
            "link_names": ("/World/Table", "/World/Fixture/roof", "right_hand_palm"),
            "link_forces_n": np.array([[[0.0, 0.0, 0.2], [0.0, 0.0, 3.0], [0.0, 0.0, 2.5]]], dtype=np.float64),
        })()
        tel = bridge._dev_telemetry(fake_rec)
        self.assertIn("f64_b64", tel["q_cmd"])
        self.assertAlmostEqual(float(bundle._array(tel["q_cmd"])[0, 0, 1]), 1.57079632679, places=11)
        self.assertAlmostEqual(float(bundle._array(tel["hand_upward_force_n"])[0, 0]), 2.5, places=5)
        self.assertAlmostEqual(float(bundle._array(tel["fixture_contact_n"])[0]), 3.0, places=5)
        self.assertAlmostEqual(float(bundle._array(tel["external_support_n"])[0]), 3.2, places=5)

    def test_internal_errors_preserve_rpc_code_and_redact_credentials(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root)
        server = train.DevelopmentServer(Mock(), dev)
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="dev_replay"))
        message = ("failed DG_TOKEN_VALUE='hidden one' PASSWD=hidden API_KEY: hidden "
                   'Bearer hidden+/== {"key": "hidden two", "MY_AUTH": "hidden three"}')
        for exc in (KeyError, RuntimeError):
            server.handlers["dev_replay"] = Mock(side_effect=exc(message))
            error = server.handle(request, "key")["error"]
            self.assertEqual((error["code"], error["message"]), (-32603, "Internal error"))
            self.assertEqual(error["data"]["type"], exc.__name__)
            self.assertIn("failed", error["data"]["error_detail"])
            self.assertNotIn("hidden", json.dumps(error))
        for reason in ("forced target does not fit the cabinet", "forced target does not fit the box",
                       "forced target is occluded", "could not place forced target"):
            self.assertEqual(train.invalid_asset_reason(reason, sealed=True), reason)
            self.assertEqual(train.invalid_asset_reason(reason + " extra", sealed=True), "invalid asset")

    def test_prepare_surfaces_exact_candidate_error_and_batch_bounds_stuck_case(self):
        dev = train.Development(self.case, [0, 1], self.workspace, Mock(), self.root, max_dev_replays=4)
        (self.workspace / "skills/bad_dispatch.py").write_text("if arm.profile == 'shadow':\n    pass\n")
        with self.assertRaisesRegex(ValueError, r"skills/bad_dispatch\.py introduces hand-specific dispatch"):
            dev.replay_batch([dict(seed=0)])
        server = train.DevelopmentServer(Mock(), dev)
        req = dict(jsonrpc="2.0", id=1, method="tools/call",
                   params=dict(name="dev_replay_batch", arguments=dict(cases=[dict(seed=0)])))
        err = server.handle(req, "key")["error"]
        self.assertEqual(err["code"], -32602)
        self.assertIn("skills/bad_dispatch.py introduces hand-specific dispatch", err["message"])
        (self.workspace / "skills/bad_dispatch.py").unlink()
        (self.workspace / "skills/geom.py").write_text(
            "def f(low_profile, swept_clearance_profile):\n"
            "    if low_profile and swept_clearance_profile(1) > 0:\n"
            "        return 1\n"
            "    return 0\n"
        )
        release = threading.Event()
        self.addCleanup(release.set)

        def evaluate(case, files, *, output):
            if case.seed == 1:
                release.wait(10.0)
            return dict(success=True, steps=case.seed + 1, failures=[], termination="completed")

        timed_dev = train.Development(self.case, [0, 1], self.workspace, evaluate, self.root / "timed",
                                      max_dev_replays=4, eval_workers=2, case_timeout_s=0.15)
        started = time.monotonic()
        rows = timed_dev.replay_batch([dict(seed=0), dict(seed=1)])["results"]
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertTrue(rows[0]["success"])
        self.assertEqual(rows[0]["steps"], 1)
        self.assertEqual(rows[1]["error"], "TimeoutExpired")
        self.assertIn("wall timeout", rows[1].get("error_detail", ""))
        self.assertEqual(timed_dev.replays, 1)
        self.assertEqual(timed_dev._in_progress, 0)
        release.set()
        time.sleep(0.05)
        self.assertEqual(timed_dev.replays, 1)
        self.assertEqual(timed_dev._in_progress, 0)

    def test_formal_round_replaces_partial_policy_dir_after_aborted_eval_submit(self):
        from types import SimpleNamespace
        out = self.root / "retry_formal"
        args = SimpleNamespace(
            task="T5", engine="cpu", hand="xhand", track="G1", split="train", fold=3,
            seeds=[0], validation_seeds=[1], train_hands=None, zero_shot_hands=[],
            shared_entry=True, out=out, resume=False, model="gpt-6.3-astra",
            auth_file=self.root / "auth.json", policy_python=None, max_rounds=1,
            max_wall_s=60.0, validate_every=1, val_tier=None, scale_profile=None,
            remote_eval_cmd=None, smoke_cpu=False, use_tier0_fixtures=False,
            require_namespace_strict=False, eval_workers=1, max_dev_replays=4,
            effort="high", persistent_session=False, session_rotate_every=8,
            eval_config=None, agent_triggered_eval=True, broad_dev_pool=False,
        )
        base_files = train.initial_policy_files(
            train.ROOT / "library", task="T5", shared_entry=True, zero_shot_hands=()
        )
        edited_files = dict(base_files)
        edited_files["skills/note.py"] = "VALUE = 1\n"
        eval_calls = {"dev_final": 0}

        def fake_evaluate(case, policy, *, output, **_kw):
            output.mkdir(parents=True, exist_ok=True)
            if "round-000001" in output.parts and "dev_final" in output.parts:
                eval_calls["dev_final"] += 1
                if eval_calls["dev_final"] == 1:
                    raise RuntimeError("transient RPC timeout during eval_submit")
            return dict(success=True, steps=10, failures=[], termination="completed")

        def fake_coding_round(_args, _case, _files, _eval_case, _output, _key, _ctx, *, eval_callback=None):
            assert eval_callback is not None
            with self.assertRaisesRegex(RuntimeError, "transient RPC timeout"):
                eval_callback(edited_files, note="first attempt", verified=(), last={}, usage={})
            return edited_files, dict(success=True, steps=10), dict(changed_files=["skills/note.py"])

        with patch.object(train, "simulator", return_value=None), \
             patch.object(train, "evaluate", side_effect=fake_evaluate), \
             patch.object(train, "coding_round", side_effect=fake_coding_round):
            train.train(args)

        history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
        self.assertEqual([row["round"] for row in history], [0, 1])
        self.assertEqual((out / "round-000001/policy/skills/note.py").read_text(), "VALUE = 1\n")

    def test_dispatch_enforces_advertised_capabilities_and_sanitizes_replay_errors(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root)
        server = train.DevelopmentServer(Mock(), dev)
        req = dict(jsonrpc="2.0", id=1, method="tools/list")
        self.assertNotIn("dev_checkpoint", [t["name"] for t in server.handle(req, "key")["result"]["tools"]])
        req.update(method="tools/call", params=dict(name="dev_checkpoint", arguments=dict(action="save", name="x")))
        self.assertIn("error", server.handle(req, "key"))
        self.assertEqual(dev.denied, 1)
        self.assertFalse(dev.checkpoints)
        for error in (ValueError, TypeError, KeyError, RuntimeError):
            dev.evaluate.side_effect = error("bad mesh /tmp/restricted/box token=secret-value")
            req["params"] = dict(name="dev_replay", arguments={})
            result = server.handle(req, "key")["error"]
            internal = error in (KeyError, RuntimeError)
            self.assertEqual(result["code"], -32603 if internal else -32602)
            self.assertIn("bad mesh", (result["data"] if internal else result)["error_detail"])
            self.assertNotIn("restricted", str(result))
            self.assertNotIn("secret-value", str(result))

    def test_timeout_during_bundling_records_once_without_waiting(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        dev = train.Development(self.case, [0], self.workspace, Mock(return_value=dict(steps=1)), self.root,
                                case_timeout_s=.1)

        def bundle(*args):
            entered.set()
            release.wait(4)
            return dict(run_id=args[0]), {}, None

        record = dev._record_run

        def save(*args, **kwargs):
            result = record(*args, **kwargs)
            if not kwargs.get("infra_error"):
                finished.set()
            return result

        with patch.object(dev, "_bundle", bundle), patch.object(dev, "_record_run", save):
            try:
                started = time.monotonic()
                row = dev.replay_batch([dict(seed=0)])["results"][0]
                self.assertTrue(entered.is_set())
                self.assertLess(time.monotonic() - started, 2)
                self.assertEqual(row["error"], "TimeoutExpired")
            finally:
                release.set()
            self.assertTrue(finished.wait(2))
        self.assertEqual((dev._in_progress, dev.replays), (0, 0))
        self.assertEqual(len(dev.replay_log.read_text().splitlines()), 1)
        self.assertEqual(dev.last, row)

    def test_sync_reconciles_stubs_markers_directories_and_symlinks(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "sentinel").touch()
        (self.workspace / self.entry).unlink()
        for key in (self.entry, "skills/py.typed", "skills/stale.pyi", "EXPERIMENT_LEDGER.json"):
            path = self.workspace / key
            path.mkdir()
            (path / "link").symlink_to(outside)
        (self.workspace / "entries/py.typed").touch()
        (self.workspace / "skills/live.pyi").write_text("stale")
        (self.workspace / "entries/stale.pyi").symlink_to(outside)
        files = {**self.files, "skills/live.pyi": "x: int", "skills/py.typed": ""}
        train.sync_workspace(self.workspace, files, [1])
        self.assertEqual(train.snapshot(self.workspace), files)
        self.assertEqual(json.loads((self.workspace / "EXPERIMENT_LEDGER.json").read_text()), [1])
        self.assertTrue((outside / "sentinel").exists())

    def test_failed_install_restores_previous_policy(self):
        replace_path = os.replace

        def install(source, target):
            if source.name == "new":
                raise OSError("install failed")
            replace_path(source, target)

        with patch.object(train.os, "replace", install), self.assertRaisesRegex(OSError, "install failed"):
            train._install_policy(self.workspace, {**self.files, self.entry: "changed"})
        self.assertEqual(train.snapshot(self.workspace), self.files)

    def test_in_place_sync_preserves_read_only_artifacts_and_trusted_checkpoints(self):
        dev = train.Development(self.case, [0], self.workspace, Mock(), self.root, session_root=self.root)
        dev.checkpoint("save", "before", "note")
        original = self.workspace.stat().st_ino
        for folder in ("debug_runs", "debug_visuals"):
            dev._publish(self.workspace / self.entry, folder, "artifact")
        (self.workspace / "skills/stale.py").write_text("v = 1")
        updated = {**self.files, self.entry: "v = 2"}
        train.sync_workspace(self.workspace, updated, [dict(round=1)])
        self.assertEqual(self.workspace.stat().st_ino, original)
        self.assertEqual(train.snapshot(self.workspace), updated)
        for name in ("debug_runs/artifact", "debug_visuals/artifact", ".dev_checkpoints/before/" + self.entry):
            item = self.workspace / name
            self.assertEqual((item.read_text(), item.stat().st_mode & 0o777, item.stat().st_nlink), ("v = 0", 0o444, 1))
        resumed = train.Development(self.case, [0], self.workspace, Mock(), self.root / "later", session_root=self.root)
        self.assertEqual(resumed.checkpoints, {"before": "note"})
        resumed.checkpoint("restore", "before")
        self.assertEqual(train.snapshot(self.workspace), self.files)
        (self.workspace / "skills").rename(self.workspace / "prior")
        (self.workspace / "skills").symlink_to(self.workspace / "prior", target_is_directory=True)
        with self.assertRaises(OSError):
            train.sync_workspace(self.workspace, updated, [])

    def test_visuals_are_rendered_lazily_and_cached_per_run(self):
        import cap_visual_debug as visual

        trace = self.root / "trace.json"
        trace.write_text(json.dumps(dict(task="T5", hand="xhand", seed=0, validation=False,
                                         objects_meta=[], object_poses=[])))
        dev = train.Development(self.case, [0], self.workspace, Mock(return_value=dict(trace_path=str(trace))),
                                self.root, lab_enabled=True)
        image = dict(image_b64="YWJj", mime_type="image/jpeg")
        with patch.object(visual, "render_dev_storyboard", return_value=image) as storyboard, \
                patch.object(visual, "render_custom_camera", return_value=image) as camera:
            run = dev.replay()["run_id"]
            directory = dev.runs[run][3]
            self.assertFalse((directory / "storyboard.jpg").exists())
            storyboard.assert_not_called()
            for _ in range(2):
                dev.render_visual(run_id=run)
                dev.render_camera(run_id=run)
            storyboard.assert_called_once()
            camera.assert_called_once()
            self.assertEqual((directory / "storyboard.jpg").read_bytes(), b"abc")

    def test_mid_turn_attempts_pair_with_incumbent_and_resume_rejects_tampering(self):
        out = self.root / "attempts"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--agent-triggered-eval",
                "--max-rounds", "2", "--seeds", "0", "--validation-seeds", "101", "102"]

        def evaluate(case, files, **kwargs):
            version = files.get("skills/version.py", "")
            success = bool(version and (case.seed != 102 or version == "v = 2"))
            return dict(success=success, steps=2, failures=[] if success else ["no_lift"], termination="completed")

        def code(args, case, files, evaluate_case, output, key, history, *, eval_callback):
            first = dict(files, **{"skills/version.py": "v = 1"})
            self.assertTrue(eval_callback(first, note="one", verified=[], last={}, usage={})["promoted"])
            return dict(first, **{"skills/version.py": "v = 2"}), {}, dict(tool_calls_total=5)

        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), patch.object(train, "coding_round", code):
            train.main()
            history = out / "history.jsonl"
            records = [json.loads(row) for row in history.read_text().splitlines()]
            self.assertEqual(records[2]["validation"]["paired"], train.compare_paired_runs([True, False], [True, True]))
            for idx in (1, 2):
                self.assertEqual(records[idx]["coding_turn_dir"], "round-000001")
                self.assertEqual(records[idx]["attempt_id"], idx)
                summary = json.loads((out / f"round-{idx:06d}/agent_trace/summary.json").read_text())
                self.assertEqual((summary["attempt_id"], summary["tool_calls_total"]), (idx, 5))
            signature = records[2].pop("signature")
            history.write_text("".join(json.dumps(row) + "\n" for row in records))
            argv.append("--resume")
            with self.assertRaisesRegex(ValueError, "missing history record signature"):
                train.main()
            records[2]["signature"] = signature
            records[1]["submission_note"] = "tampered"
            history.write_text("".join(json.dumps(row) + "\n" for row in records))
            with self.assertRaisesRegex(ValueError, "invalid history record signature"):
                train.main()

    def test_failed_shard_blocks_explicit_and_automatic_promotion(self):
        import eval_sharded

        out = self.root / "sharded"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--agent-triggered-eval",
                "--max-rounds", "1", "--seeds", "0", "--validation-seeds", "101"]

        def code(args, case, files, evaluate_case, output, key, history, *, eval_callback):
            files["skills/edit.py"] = "v = 1"
            report = dict(split="train", fold=3, scope=args.full_val_scope, policy_sha256=train.digest(files))
            with patch.object(train.subprocess, "run"), patch.object(eval_sharded, "merge_shards", return_value=report):
                for valid, errors in ((0, 0), (1, 1)):
                    report["overall"] = dict(valid_physical=valid, infra_error=errors, timeout=1)
                    with self.assertRaisesRegex(RuntimeError, "sharded diagnostic failed"):
                        eval_callback(files, note="", scale="full_val_fold", verified=[], last={}, usage={})
                for scale in ("default", "broad"):
                    with self.assertRaisesRegex(RuntimeError, "did not finish"):
                        eval_callback(files, note="", scale=scale, verified=[], last={}, usage={})
            return files, {}, {}

        def evaluate(case, files, **kwargs):
            return dict(success="skills/edit.py" in files, steps=2, failures=[], termination="completed")

        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), patch.object(train, "coding_round", code):
            train.main()
        self.assertFalse((out / "best_policy/skills/edit.py").exists())
        self.assertFalse(json.loads((out / "history.jsonl").read_text().splitlines()[-1])["promoted"])

    def test_failed_broad_evaluation_does_not_promote_on_turn_exit(self):
        out = self.root / "broad"
        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--agent-triggered-eval",
                "--max-rounds", "1", "--seeds", "0", "--validation-seeds", "101"]

        def evaluate(case, files, *, output, **kwargs):
            if "broad" in output.relative_to(out).parts:
                raise RuntimeError("broad evaluation unavailable")
            return dict(success="skills/edit.py" in files, steps=2, failures=[], termination="completed")

        def code(args, case, files, evaluate_case, output, key, history, *, eval_callback):
            files["skills/edit.py"] = "v = 1"
            with self.assertRaisesRegex(RuntimeError, "broad evaluation unavailable"):
                eval_callback(files, note="", scale="broad", verified=[], last={}, usage={})
            self.assertFalse((out / "best_policy/skills/edit.py").exists())
            return files, {}, {}

        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), patch.object(train, "coding_round", code):
            train.main()
        self.assertFalse((out / "best_policy/skills/edit.py").exists())
        self.assertFalse(json.loads((out / "history.jsonl").read_text().splitlines()[-1])["promoted"])

    def test_resumed_notice_delta_and_thread_survive_one_timeout_and_two_noops(self):
        @dataclass(frozen=True)
        class Config(train.AgentSandboxConfig):
            persistent_home: Path | None = None
            persistent_workspace: Path | None = None
            resume_thread_id: str | None = None

        out, notice = self.root / "delta", self.root / "notice"
        notice.write_text("notice-one")
        legacy = out / "agent_session"
        def initial_evaluation(*args, **kwargs):
            if not legacy.exists():
                train.save_session(legacy, dict(thread_id="legacy-thread", thread_rounds=1,
                                                ledger=[dict(note="old instructions", changed_files=["old.py"])]))
            return metrics

        argv = ["train", "--out", str(out), "--remote-eval-cmd", "remote", "--persistent-session",
                "--max-rounds", "4", "--seeds", "0", "--validation-seeds", "101", "--round-instructions", str(notice)]
        configs = []

        class Agent:
            last_isolation_report = last_meter = last_stderr_tail = None

            def __init__(self, config):
                configs.append(config)
                self.last_thread_id = config.resume_thread_id or f"thread-{len(configs)}"

            def run(self, session, mcp_broker_factory):
                if len(configs) == 2:
                    notice.write_text("notice-two")
                    raise TimeoutError
                return Mock(terminated_early=False)

        metrics = dict(success=True, steps=1, failures=[], termination="completed")
        with patch.object(sys, "argv", argv), patch.object(train, "AgentSandboxConfig", Config), \
                patch.object(train, "AgentPolicySandbox", Agent), patch.object(train, "evaluate", side_effect=initial_evaluation), \
                patch.object(train, "proxy_config", return_value=None):
            train.main()
        self.assertEqual([c.resume_thread_id for c in configs], [None, "thread-1", "thread-1", None])
        for config in configs:
            self.assertEqual(config.prompt_override,
                             "Improve policy success on T5. Lift and hold all designated objects simultaneously.")
        state = train.session_state(out / "agent_session" / "objective_v1")
        self.assertEqual(state["ledger"], [{"round": i} for i in range(1, 5)])
        self.assertNotIn("last_notice_sha256", state)

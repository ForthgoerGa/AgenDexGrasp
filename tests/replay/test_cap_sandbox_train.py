import json
import os
import pickle
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments/cap_sandbox_train.py"
sys.path.insert(0, str(SCRIPT.parent))
import cap_sandbox_train as train
from dg_records import verify_bundle_manifest


class SandboxTrainingReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.tmp / "run"
        self.case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)

    def _development(self, evaluate, **options):
        workspace = self.tmp / "workspace"
        if not workspace.exists():
            train.materialize(workspace, {"entries/__init__.py": "", "skills/__init__.py": "",
                                          "entries/t5_multi.py": "x = 1", "skills/extra.py": "y = 1"})
        dev = train.Development(self.case, [0, 1], workspace, evaluate, self.out, lab_enabled=True, **options)
        self.addCleanup(dev.close)
        return dev

    def test_checkpoint_overwrite_replaces_both_trees_and_persists_note(self):
        dev = self._development(self.fail, session_root=self.tmp)
        server = train.DevelopmentServer(Mock(), dev)
        tools = server.handle(dict(jsonrpc="2.0", id=1, method="tools/list"), "key")["result"]["tools"]
        schema = next(tool["inputSchema"] for tool in tools if tool["name"] == "dev_checkpoint")
        self.assertEqual(schema["properties"]["overwrite"], dict(type="boolean", default=True))
        first = dev.checkpoint("save", "trial", "first", overwrite=False)
        self.assertFalse(first["overwritten"])
        (dev.workspace / "skills/extra.py").unlink()
        entry = dev.workspace / "entries/t5_multi.py"
        entry.write_text("x = 2")
        with self.assertRaisesRegex(ValueError, "checkpoint 'trial' already exists; pass overwrite=True or choose a new name"):
            dev.checkpoint("save", "trial", overwrite=False)
        with self.assertRaisesRegex(ValueError, "boolean"):
            dev.checkpoint("save", "trial", overwrite="false")
        self.assertEqual(dev.checkpoint("diff", "trial")["changed_files"], ["entries/t5_multi.py", "skills/extra.py"])
        second = dev.checkpoint("save", "trial", "second")
        self.assertTrue(second["overwritten"])
        self.assertNotEqual(first["policy_sha256"], second["policy_sha256"])
        for tree in (self.tmp / "dev_checkpoints/trial", dev.workspace / second["path"]):
            self.assertEqual(train.snapshot(tree), train.snapshot(dev.workspace))
        entry.write_text("x = 3")
        reopened = self._development(self.fail, session_root=self.tmp)
        self.assertEqual(reopened.checkpoint()["checkpoints"], [dict(name="trial", note="second")])
        reopened.checkpoint("restore", "trial")
        self.assertEqual(entry.read_text(), "x = 2")

    def test_checkpoint_failed_metadata_replace_rolls_back_private_and_public_copies(self):
        dev = self._development(self.fail, session_root=self.tmp)
        original = train.snapshot(dev.workspace)
        result = dev.checkpoint("save", "savepoint", "old")
        (dev.workspace / "entries/t5_multi.py").write_text("x = 2")
        with patch.object(Path, "replace", side_effect=OSError("publish failed")), self.assertRaises(OSError):
            dev.checkpoint("save", "savepoint", "new")
        self.assertEqual(train.snapshot(dev.workspace / result["path"]), original)
        self.assertEqual(train.snapshot(self.tmp / "dev_checkpoints/savepoint"), original)
        self.assertEqual(dev.checkpoints, {"savepoint": "old"})
        self.assertEqual(json.loads((self.tmp / "checkpoints.json").read_text()), dev.checkpoints)

    def _wait_progress(self, dev, job, stage, completed, total):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            row = dev.job_status(job)
            if row["status"] != "running":
                self.fail("job completed before expected progress")
            self.assertEqual(set(row), {"job_id", "result", "status", "stage", "elapsed_s", "completed_cases", "total_cases"})
            self.assertIsNone(row["result"])
            self.assertIs(type(row["elapsed_s"]), float)
            self.assertIs(type(row["completed_cases"]), int)
            self.assertIs(type(row["total_cases"]), int)
            if (row["stage"], row["completed_cases"], row["total_cases"]) == (stage, completed, total):
                self.assertGreaterEqual(dev.job_status(job)["elapsed_s"], row["elapsed_s"])
                return
            time.sleep(.01)
        self.fail(f"missing progress for {stage}")

    def test_concurrent_replays_count_out_of_order_completions_and_keep_full_debug_log(self):
        release = threading.Event()
        def evaluate(case, files, *, output):
            if not case.seed:
                release.wait(10)
            output.mkdir(parents=True, exist_ok=True)
            rows = [dict(event="debug", i=i) for i in range(512)]
            (output / "policy_debug.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            return dict(success=True, steps=1, failures=[], termination="completed", policy_debug=rows[-12:])

        dev = self._development(evaluate)
        self.addCleanup(release.set)
        job = dev.replay_batch([dict(seed=0), dict(seed=1)], wait_ms=0)["job_id"]
        other = dev.replay_batch([dict(seed=0)], wait_ms=0)["job_id"]
        self._wait_progress(dev, job, "dev_replay", 1, 2)
        self._wait_progress(dev, other, "dev_replay", 0, 1)
        release.set()
        for job_id in (job, other):
            receipt = dev.jobs.get().poll(job_id, wait_ms=5000)
            self.assertEqual(receipt["status"], "completed")
            self.assertNotIn("stage", receipt)
            self.assertNotIn(job_id, dev.jobs.get().progress)
        rows = dev.trace_read(run_id="r0002", fields=["policy_debug"], max_rows=512)["policy_debug"]
        self.assertEqual([r["i"] for r in rows], list(range(512)))

    def test_eval_progress_is_aggregate_only_and_retries_count_once(self):
        gates = [threading.Event(), threading.Event()]
        attempts = []
        def evaluate(case, files, *, output):
            attempts.append(case.seed)
            if case.seed == 10 and attempts.count(10) == 1:
                return dict(infra_error=True)
            if case.seed in (11, 21):
                gates[case.seed // 10 - 1].wait(10)
            return dict(success=True, steps=1, failures=[], termination="completed", asset_id="private")

        args = types.SimpleNamespace(remote_eval_cmd="worker", eval_workers=2, validation_seeds=[20, 21], seeds=[0])
        ev = train.wiring.Evaluation(args, self.case, ("xhand",), (), evaluate, types.SimpleNamespace(path=None))
        def submit(files, **kwargs):
            ev.batch(self.out, files, scale_seeds=[10, 12, 11])
            ev.batch(self.out, files)
            return dict(verdict="inconclusive", promoted=False, seed=21, asset_id="private")

        dev = self._development(self.fail, eval_callback=submit, eval_funnel=True)
        for gate in gates:
            self.addCleanup(gate.set)
        job = dev.eval_submit(wait_ms=0)["job_id"]
        self._wait_progress(dev, job, "t1_screen", 1, 3)
        gates[0].set()
        self._wait_progress(dev, job, "t2_confirm", 1, 2)
        gates[1].set()
        receipt = dev.jobs.get().poll(job, wait_ms=5000)
        self.assertEqual(receipt["result"], dict(verdict="inconclusive", promoted=False))
        self.assertEqual(attempts.count(10), 2)

    def test_queue_progress_disappears_on_failure(self):
        tracker = train.wiring.rpc_pool.AsyncJobTracker(max_workers=1)
        self.addCleanup(tracker.close)
        release = threading.Event()
        self.addCleanup(release.set)
        tracker.submit(release.wait, 5)
        receipt = tracker.submit(self.fail, "private")
        self.assertEqual((receipt["stage"], receipt["total_cases"], receipt["completed_cases"]), ("queued", 0, 0))
        release.set()
        failed = tracker.poll(receipt["job_id"], wait_ms=5000)
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn("stage", failed)
        self.assertNotIn("private", json.dumps(failed))

    def test_rejects_sealed_split_and_non_development_seeds_before_evaluation(self):
        result = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), "--out", str(self.out),
                                 "--split", "sealed-test"], capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            train.replace(self.case, split="sealed-test")
        tools = train.Development(self.case, [0], self.tmp, self.fail, self.out)
        for handle in (tools.reset, tools.replay, tools.inspect_failure):
            with self.assertRaises(ValueError):
                handle(split="sealed-test")
        for seed in (True, 10, -1, "0"):
            with self.assertRaises(ValueError):
                tools.replay(seed=seed)

    def test_train_groups_disjoint_including_distractors(self):
        for task in ("T3", "T5", "T6", "T7"):
            groups = []
            for validation in (True, False):
                case = train.replace(self.case, validation=validation, task=task)
                scene = train.TrainCompiler(case).compile_episode(
                    train.TaskId(task), "tier0", 0, train.TRACK, train.CODING)
                groups.append({o["group_id"] for o in scene.objects})
            self.assertTrue(groups[0].isdisjoint(groups[1]))

    def test_refuses_linked_sources_and_filters_nested_or_private_metrics(self):
        files = train.snapshot(ROOT / "library", library=True)
        train.materialize(self.tmp, files)
        (self.tmp / "entries/linked.py").symlink_to(SCRIPT)
        with self.assertRaises(OSError):
            train.snapshot(self.tmp)
        with self.assertRaises(ValueError):
            train.materialize(self.tmp, {"entries/../../escaped.py": ""})
        raw = dict(success=False, failures=["no_lift"], steps=7, termination="private path",
                   metadata="private", min_lift_m=0.0)
        self.assertEqual(train.public_metrics(raw), dict(success=False, failures=["no_lift"], steps=7,
                                                        termination="terminated", min_lift_m=0.0))
        displacements = dict(max_forbidden_disp_m=.01, max_protected_disp_m=.02)
        self.assertEqual(train.public_metrics(raw | displacements), train.public_metrics(raw) | displacements)
        for change in (dict(failures=["private"]), dict(min_lift_m={"path": "private"})):
            with self.assertRaises(ValueError):
                train.public_metrics(raw | change)

    def test_asset_allowed_root_validates_parent_and_rejects_root_or_symlink(self):
        urdf_dir = self.tmp / "pool" / "filtered_urdf"
        urdf_dir.mkdir(parents=True)
        with patch.dict(train.os.environ, {}, clear=False):
            train.os.environ.pop("AG_ASSET_ALLOWED_ROOT", None)
            self.assertEqual(train.asset_allowed_root(urdf_dir), urdf_dir)
        with patch.dict(train.os.environ, {"AG_ASSET_ALLOWED_ROOT": str(self.tmp)}):
            self.assertEqual(train.asset_allowed_root(urdf_dir), self.tmp.resolve())
        with patch.dict(train.os.environ, {"AG_ASSET_ALLOWED_ROOT": "/"}):
            with self.assertRaises(train.BoundaryViolationError):
                train.asset_allowed_root(urdf_dir)
        link = self.tmp / "link_root"
        link.symlink_to(self.tmp)
        with patch.dict(train.os.environ, {"AG_ASSET_ALLOWED_ROOT": str(link)}):
            with self.assertRaises(train.BoundaryViolationError):
                train.asset_allowed_root(urdf_dir)

    def test_remote_worker_runs_frozen_snapshot_and_returns_public_values(self):
        command = shlex.join([sys.executable, "-I", "-B", str(SCRIPT), "--eval-worker",
                              "--out", str(self.tmp / "worker")])
        args = train.argparse.Namespace(remote_eval_cmd=command, max_wall_s=30)
        files = train.snapshot(ROOT / "library", library=True)
        row = train.evaluate(self.case, files, args=args, sim=None, key=b"local", output=self.out)
        self.assertTrue(row["success"])
        self.assertGreater(row["steps"], 0)
        self.assertNotIn("asset_id", row)

    def test_shared_policy_rejects_new_dispatch_and_accepts_geometry(self):
        for expr in ('a.profile == "shadow"', '"XHand" in name', 'getattr(a, "profile")',
                     'name.endswith("leap")', 'family == "unitree_dex3_1"',
                     'profile == "custom"', 'is_xhand', '"xarm7__bent_90deg__xhand" in rig_id'):
            edit = {"entries/main.py": f"if {expr}: pass"}
            self.assertTrue(train.candidate_error({}, edit, True), expr)
            self.assertFalse(train.candidate_error({}, edit, False), expr)
        for source in (
            "x = len(a.fingertip_links)",
            "if low_profile:\n    x = 1",
            "if swept_clearance_profile(a, b) > 0.01:\n    x = 1",
            "profile = swept_clearance_profile(a, b)\nif profile.min_clearance_m > 0.01:\n    x = 1",
            'stage = "stability_check"\nif reachability > 0.5:\n    x = 1',
        ):
            self.assertFalse(train.candidate_error({}, {"skills/main.py": source}, True), source)

    def test_remote_workers_preserve_hand_seed_order_and_replay_limit(self):
        argv = [str(SCRIPT), "--out", str(self.out), "--remote-eval-cmd", "remote",
                "--eval-workers", "4", "--effort", "medium", "--max-dev-replays", "1",
                "--train-hands", "xhand", "shadow", "--seeds", "3", "1",
                "--validation-seeds", "11", "10", "--max-rounds", "1"]
        barrier = threading.Barrier(4, timeout=10)

        def evaluate(case, files, *, output, **kwargs):
            output.mkdir(parents=True)
            barrier.wait()
            return dict(success=True, failures=[], termination="completed",
                        steps=case.seed + 100 * (case.hand == "shadow"), target_max_lift_m=.012)

        def code(args, case, files, evaluate_case, output, key, history):
            self.assertEqual((args.effort, args.eval_workers, args.max_dev_replays), ("medium", 4, 1))
            workspace = self.tmp / "policy"
            train.materialize(workspace, files)
            dev = train.Development(case, args.seeds, workspace, lambda *a, **kw: {}, output,
                                    max_dev_replays=args.max_dev_replays)
            dev.replay()
            with self.assertRaisesRegex(ValueError, "budget exhausted"):
                dev.replay()
            return files, {}, {}

        with patch.object(sys, "argv", argv), patch.object(train, "evaluate", evaluate), \
                patch.object(train, "coding_round", code):
            train.main()
        records = [json.loads(line) for line in (self.out / "history.jsonl").read_text().splitlines()]
        for record in records:
            self.assertEqual([r["steps"] for r in record["dev_scoreboard"]], [3, 1, 103, 101])
            self.assertEqual([r["steps"] for r in record["validation"]["results"]], [11, 10, 111, 110])
        self.assertEqual(train.compact_feedback(records[-1])["val"][-1], ["shadow", 10, True, 12, None, []])

    def test_rollback_after_untested_final_edit_and_resume(self):
        args = train.argparse.Namespace(
            task="T5", hand="xhand", engine="cpu", fold=3, split="train", seeds=[0, 1],
            validation_seeds=[10, 11], smoke_cpu=True, remote_eval_cmd=None, out=self.out,
            resume=False, max_rounds=2, validate_every=1)
        seen = []
        calls = []
        name = "skills/edit.py"

        def code(args, case, files, evaluate_case, output, key, history):
            seen.append((files.get(name), history))
            files[name] = f"iteration = {len(seen)}"
            return files, {}, {}

        def evaluate(case, files, **kwargs):
            iteration = files.get(name)
            calls.append((iteration, case.seed))
            ok = iteration == "iteration = 1" or (iteration == "iteration = 2" and not case.validation)
            return dict(success=ok, failures=[] if ok else ["no_lift"], termination="completed", steps=120)

        with patch.object(train, "coding_round", code), patch.object(train, "evaluate", evaluate):
            train.train(args)
            args.resume, args.max_rounds = True, 3
            train.train(args)
        self.assertEqual([key for key, _ in seen], [None, "iteration = 1", "iteration = 1"])
        self.assertEqual([seed for _, seed in calls], [0, 1, 10, 11] * 4)
        self.assertEqual(seen[-1][1]["recent"][-1]["outcome"], "candidate regressed")
        self.assertEqual((self.out / "best_policy" / name).read_text(), "iteration = 1")
        self.assertTrue(all(r["success"] for r in seen[-1][1]["dev_scoreboard"]))

    def test_cluster_thickens_collision_and_public_geometry_together(self):
        points = tuple((x, y, z) for x in (-.05, .05) for y in (-.05, .05) for z in (-.002, .002))
        item = dict(spawn_pose=(0., 0., 0., 1., 0., 0., 0.), vertices_local_m=points,
                    mesh_pieces=(points,), bbox_extents_m=(.1, .1, .004), asset_id="asset",
                    group_id="group", base_model_id="base", parent_id="", split_name="train",
                    hidden_props=dict(mass_kg=.1, fixed=False), diagonal_inertia_kg_m2=(.001, .001, .0019))
        for target in train._build_train_cluster([item, item], item)[:2]:
            self.assertAlmostEqual(target["bbox_extents_m"][2], .030)
            self.assertAlmostEqual(target["bbox_extents_m"][0], .040)
            self.assertEqual(target["vertices_local_m"], target["mesh_pieces"][0])
            self.assertAlmostEqual(target["spawn_pose"][2], .017)
            self.assertEqual(target["mass_kg"], target["hidden_props"]["mass_kg"])
        thin = dict(item, diagonal_inertia_kg_m2=(.001, .001, .002 + 5e-13))
        ixx, iyy, izz = train._build_train_cluster([thin, thin], item)[0]["diagonal_inertia_kg_m2"]
        self.assertGreaterEqual(ixx + iyy, izz)
        tri = train._build_train_cluster([item, item, item], item)[:3]
        xs = [t["spawn_pose"][0] for t in tri]
        ys = [t["spawn_pose"][1] for t in tri]
        self.assertLess(max(xs) - min(xs) + .035, .075)
        self.assertLess(max(ys) - min(ys) + .035, .075)

    def test_cluster_caps_tower_height_and_preserves_inertia_per_mass_at_both_limits(self):
        points = tuple((x, y, z) for x in (-.01, .01) for y in (-.01, .01) for z in (-.08, .08))
        item = dict(spawn_pose=(0., 0., 0., 1., 0., 0., 0.), vertices_local_m=points,
                    mesh_pieces=(points,), bbox_extents_m=(.02, .02, .16), asset_id="tower",
                    group_id="group", base_model_id="base", parent_id="", split_name="train",
                    hidden_props=dict(mass_kg=2., fixed=False), diagonal_inertia_kg_m2=(.004, .004, .0001))
        light = dict(item, hidden_props=dict(mass_kg=.02, fixed=False),
                     diagonal_inertia_kg_m2=(.00004, .00004, .000001))
        heavy, small, protected = train._build_train_cluster([item, light], item)
        for target, mass in ((heavy, .18), (small, .02)):
            self.assertEqual(target["mass_kg"], mass)
            self.assertEqual(target["hidden_props"]["mass_kg"], mass)
            self.assertEqual(target["vertices_local_m"], target["mesh_pieces"][0])
            self.assertAlmostEqual(target["bbox_extents_m"][0], .018)
            self.assertAlmostEqual(target["bbox_extents_m"][1], .018)
            self.assertAlmostEqual(target["bbox_extents_m"][2], .072)
            self.assertAlmostEqual(target["spawn_pose"][2], .038)
            self.assertAlmostEqual(target["diagonal_inertia_kg_m2"][0] / mass, .000025 * .81 + .001975 * .2025)
        self.assertEqual(protected["bbox_extents_m"], item["bbox_extents_m"])

    def test_uncapped_record_and_inactive_task_do_not_inherit_force_gate(self):
        for task, record in (("T5", types.SimpleNamespace(task_metadata={})), ("T8", None)):
            verdict = train.lab.explain_verdict(task=task, metrics=dict(sustained_robot_force_n=120.), record=record)
            self.assertNotIn("max_robot_force_n", {row["quantity"] for row in verdict["checks"]})

    def test_actual_codex_launch_stdin_for_fresh_and_resumed_sessions(self):
        for task, seed in (("T3", 0), ("T5", 0), ("T6", 0), ("T7", 1), ("T7", 2)):
            case = train.replace(self.case, task=task, seed=seed)
            scene = train.TrainCompiler(case).compile_episode(train.TaskId(task), case.partition, seed, train.TRACK, train.CODING)
            spec = train.TrackProjector().bind_episode(scene, seed)
            for thread in (None, "019540e3-1357-7890-abcd-000000000001"):
                with self.subTest(task=task, seed=seed, resume=bool(thread)):
                    base = Path(self.enterContext(tempfile.TemporaryDirectory()))
                    workspace, home = base / "workspace", base / "codex_home"
                    workspace.mkdir()
                    home.mkdir()
                    cfg = train.AgentSandboxConfig(
                        backend="codex", executable=sys.executable, model="fixture", is_eval=False,
                        allow_shell_in_coding=True, prompt_override=train.task_objective(case),
                        persistent_home=home, persistent_workspace=workspace, resume_thread_id=thread,
                        proxy_config=train.ProxyConfig("http://127.0.0.1:1", "unused"))
                    adapter = train.TrainingAdapter(cfg, workspace=workspace, smoke_entry=None)
                    plan = adapter.prepare_launch(spec, ephemeral_home=home, mcp_socket_path=base / "mcp.sock",
                                                  proxy_url="http://127.0.0.1:1", proxy_token="unused")
                    self.assertEqual("resume" in plan.argv, bool(thread))
                    self.assertEqual(plan.stdin_text, cfg.prompt_override)
                    self.assertLess(len(plan.stdin_text), 110)
                    self.assertNotRegex(plan.stdin_text, r"[/_]|T2|seed|wrist|IK|ledger|retry|replay")

    def test_short_round_prompt_is_only_the_objective_and_tools_are_self_describing(self):
        args = train.argparse.Namespace(remote_eval_cmd=None, seeds=[0], out=self.out, max_wall_s=180,
                                        eval_funnel=True, smoke_cpu=False, model="agent", auth_file=None)
        with patch.object(train, "proxy_config", return_value=None), patch.object(
                train, "AgentPolicySandbox", side_effect=RuntimeError("captured")) as sandbox:
            with self.assertRaisesRegex(RuntimeError, "captured"):
                train.coding_round(args, self.case, {}, self.fail, self.out, b"local", None, eval_callback=self.fail)
        prompt = sandbox.call_args.args[0].prompt_override
        for obsolete in ("1.2 rad/s", "Avoid arm/table", "+Z normal support", "dev_render_visual", "<15N"):
            self.assertNotIn(obsolete, prompt)
        self.assertEqual(prompt, "Improve policy success on T5. Lift and hold all designated objects simultaneously.")
        description = train.tool_schema(train.Development.eval_submit)["properties"]["scale"]["description"]
        self.assertIn("fast=12, standard=32, broad=100", description)

    def test_resume_restores_development_history_and_keeps_validation_private(self):
        args = train.argparse.Namespace(
            task="T5", hand="xhand", engine="cpu", fold=3, split="train", seeds=[0],
            validation_seeds=[10], smoke_cpu=True, remote_eval_cmd=None, out=self.out,
            resume=False, max_rounds=1, validate_every=2)
        row = dict(success=False, steps=0, failures=["empty_hold"], termination="gave_up")
        seen = []

        def code(args, case, files, evaluate_case, output, key, history):
            seen.append(history)
            return files, row, {}

        with patch.object(train, "coding_round", code), patch.object(train, "evaluate", return_value=row) as evaluate:
            train.train(args)
            args.resume = True
            args.max_rounds = 4
            train.train(args)
            self.assertEqual(seen[1]["dev_scoreboard"], [dict(row, hand="xhand", seed=0)])
            self.assertEqual(seen[1]["recent"][-1]["outcome"], "candidate did not improve")
            self.assertNotIn("validation", json.dumps(seen[1]))
            self.assertEqual(evaluate.call_count, 9)
            args.fold = 2
            with self.assertRaises(ValueError):
                train.train(args)

    def test_strict_coder_cannot_access_trusted_and_improved_edit_is_checkpointed(self):
        original = train.snapshot(ROOT / "library", library=True)
        broken = dict(original)
        entry = "entries/t5_multi.py"
        broken[entry] = "def run_episode(client):\n    return client.give_up('stopped')\n"
        smoke = train.SMOKE.replace("original = entry.read_text()", "original = " + repr(original[entry]))
        read = train.snapshot

        def seed(root, *, library=False):
            return broken if library else read(root)

        argv = [str(SCRIPT), "--smoke-cpu", "--task", "T5", "--out", str(self.out)]
        with patch.object(train, "snapshot", seed), patch.object(train, "SMOKE", smoke), patch.object(sys, "argv", argv):
            train.main()
        baseline, candidate = map(json.loads, (self.out / "history.jsonl").read_text().splitlines())
        self.assertEqual(baseline["validation"]["successes"], 0)
        self.assertEqual(candidate["validation"]["paired"]["rescued"], 1)
        self.assertEqual(candidate["best_successes"], 1)
        self.assertIn("SANDBOX_SMOKE", (self.out / "best_policy" / entry).read_text())
        self.assertTrue(candidate["telemetry"]["valid"])
        self.assertEqual(candidate["telemetry"]["dev_replay_calls"], 2)
        self.assertEqual(candidate["telemetry"]["changed_files"], [entry])
        self.assertIn("llm_cost_known", candidate["telemetry"])
        trace_dir = self.out / "round-000001" / "agent_trace"
        stdout_events = [json.loads(line) for line in (trace_dir / "codex_stdout.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(stdout_events), 1)
        self.assertEqual(stdout_events[0]["type"], "turn.completed")
        replay_rows = [json.loads(line) for line in (trace_dir / "dev_replays.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(replay_rows), 2)
        self.assertEqual(replay_rows[0]["metrics"]["termination"], "policy_error")
        self.assertTrue(replay_rows[1]["metrics"]["success"])
        self.assertEqual(train.snapshot(ROOT / "library", library=True), original)
        self.assertEqual(train.digest(train.snapshot(self.out / "best_policy")), candidate["policy_sha256"])
        key = (self.out / ".signing-key").read_bytes()
        manifests = list(self.out.rglob("manifest.json"))
        self.assertEqual(len(manifests), 13)
        for path in manifests:
            self.assertTrue(verify_bundle_manifest(path.parent, signing_key=key))
            self.assertFalse(verify_bundle_manifest(path.parent, signing_key=b"wrong"))
            report = json.loads((path.parent / "isolation.json").read_text())
            self.assertIn(report["tier"], ("namespace_strict", "landlock_restricted"))
            for feature in ("fs_confined", "os_enforced", "seccomp_enabled"):
                self.assertTrue(report[feature])
            if report["tier"] == "namespace_strict":
                self.assertTrue(report["pid_isolated"])
            if path.parent.name == "agent":
                cost = json.loads((path.parent / "cost.json").read_text())
                self.assertEqual(cost["tool_calls_denied"], 1)
                self.assertEqual(cost["tool_calls_total"], 5)
            elif report["tier"] == "namespace_strict":
                self.assertTrue(report["network_isolated"])

    def test_nonzero_token_telemetry_reconciles_dev_mcp_calls(self):
        original = train.snapshot(ROOT / "library", library=True)
        smoke = train.SMOKE.replace(
            '{"type":"turn.completed", "usage":{"input_tokens":0,"output_tokens":0}}',
            '{"type":"turn.completed", "usage":{"input_tokens":120,"output_tokens":30,"cached_input_tokens":40}}',
        )
        args = train.argparse.Namespace(
            task="T5", hand="xhand", engine="cpu", fold=3, split="train", seeds=[0],
            validation_seeds=[10], smoke_cpu=True, remote_eval_cmd=None, out=self.out,
            resume=False, max_rounds=1, validate_every=1, max_wall_s=30.0,
            model="gpt-6.3-astra", auth_file=self.tmp / "unused", policy_python=None,
            require_namespace_strict=False, use_tier0_fixtures=False,
        )
        self.out.mkdir(parents=True)
        key = train.signing_key(self.out)
        with patch.object(train, "SMOKE", smoke), patch.object(train, "ProxyConfig", lambda *a, **kw: None):
            _, _, telemetry = train.coding_round(
                args,
                self.case,
                original,
                lambda c, f, output: train.local_eval(c, f, train.DeterministicCpuSimBackend(), output, key, sys.executable),
                self.out / "round-000001",
                key,
                [],
            )
        self.assertTrue(telemetry["valid"])
        self.assertEqual(telemetry["validity_reason"], "ok")
        self.assertEqual(telemetry["llm_tokens_in"], 120)
        self.assertEqual(telemetry["llm_tokens_out"], 30)
        self.assertEqual(telemetry["llm_tokens_cached"], 40)
        self.assertEqual(telemetry["token_turns"], 1)
        self.assertFalse(telemetry["llm_cost_known"])

    def test_t2_functional_and_t4_tiny_cases_compile_and_evaluate(self):
        original = train.snapshot(ROOT / "library", library=True)
        self.out.mkdir(parents=True)
        key = train.signing_key(self.out)
        sim = train.DeterministicCpuSimBackend()
        for task, entry_name in (("T2", "t2_functional"), ("T4", "t4_tiny")):
            case = train.Case(task, "xhand", "cpu", 0, 3, False, fixture=True)
            self.assertEqual(case.entry, entry_name)
            files = dict(original)
            files[f"entries/{entry_name}.py"] = files["entries/t1_general.py"].replace("TaskId.T1", f"TaskId.{task}")
            metrics = train.local_eval(case, files, sim, self.out / task, key, sys.executable)
            self.assertIsInstance(metrics["success"], bool)
            self.assertNotEqual(metrics["termination"], "policy_error")
            self.assertGreater(metrics["steps"], 0)

    def test_mesh_pieces_prefer_root_frame_and_fall_back_to_link_frame(self):
        import scene

        root, link = ((.1, .2, .3),), ((0., 0., 0.),)
        pieces = [types.SimpleNamespace(vertices_link_m=link, **fields)
                  for fields in (dict(vertices_local_m=root), dict(vertices_local_m=()), {})]
        shape = types.SimpleNamespace(pieces=pieces, vertices_local_m=root, bbox_extents_m=(.1,) * 3)
        asset = types.SimpleNamespace(asset_id="box", metadata={}, base_model_id="box", parent_id="",
                                      group_id="group", split_name="train")
        target = self.tmp / "samples/box/object.urdf"
        target.parent.mkdir(parents=True)
        target.write_text('<robot><inertial><mass value=".1"/><origin xyz="0 0 0" rpy="0 0 0"/>'
                          '<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></robot>')
        with patch.object(train, "load_urdf_collision_geometry", return_value=shape):
            obj = train._prepare_train_mesh_obj({}, asset, target, self.tmp)
        self.assertEqual(obj["mesh_pieces"], (root, link, link))
        info = dict(asset_id="box", mass_kg=.1, pose_wxyz=(0., 0., 0., 1., 0., 0., 0.))
        with patch.object(scene, "load_urdf_collision_geometry", return_value=shape), \
                patch.object(scene, "manifest", return_value=dict(objects=dict(box=dict(info=info)))), \
                patch.object(scene, "training"), patch.object(scene, "lineage", return_value={}):
            self.assertEqual(scene._asset.__wrapped__(self.tmp / "robots", "box")["mesh_pieces"], (root, link, link))

    def test_ground_object_spawn_and_urdf_inertia_fix_off_origin_meshes(self):
        verts = (
            (-0.01, -0.02, 0.0),
            (0.05, 0.02, 0.0),
            (-0.01, -0.02, 0.08),
            (0.05, 0.02, 0.08),
        )
        obj = {
            "spawn_pose": (0.30, 0.00, 0.04, 2.0, 0.0, 0.0, 0.0),
            "bbox_extents_m": (0.06, 0.04, 0.08),
            "vertices_local_m": verts,
            "hidden_props": {"fixed": False},
        }
        grounded = train._ground_object_spawn(obj, center_xy=True)
        self.assertAlmostEqual(grounded["spawn_pose"][0], 0.28, places=6)
        self.assertAlmostEqual(grounded["spawn_pose"][1], 0.00, places=6)
        self.assertAlmostEqual(grounded["spawn_pose"][2], 0.0005, places=6)
        self.assertAlmostEqual(grounded["spawn_pose"][3], 1.0, places=6)
        regrounded = train._ground_object_spawn(
            dict(obj, spawn_pose=(0.30, 0.00, 0.0, 1.0, 0.0, 0.0, 0.0)),
            center_xy=False,
        )
        self.assertAlmostEqual(regrounded["spawn_pose"][2], 0.0005, places=6)
        for bad_pose in (
            (0.30, 0.00, 0.04, 0.0, 0.0, 0.0, 0.0),
            (0.30, 0.00, 0.04, float("nan"), 0.0, 0.0, 0.0),
        ):
            with self.assertRaises(ValueError):
                train._ground_object_spawn(dict(obj, spawn_pose=bad_pose), center_xy=False)
        urdf = self.tmp / "item.urdf"
        urdf.write_text(
            '<robot name="x"><link name="base"><inertial><mass value="0.5"/>'
            '<inertia ixx="0.001" iyy="0.002" izz="0.0025"/></inertial></link></robot>',
            encoding="utf-8",
        )
        self.assertEqual(train._urdf_inertia(urdf, 0.5, (0.06, 0.04, 0.08)), (0.001, 0.002, 0.0025))
        self.assertEqual(train._urdf_inertia(urdf, 0.25, (0.06, 0.04, 0.08)), (0.0005, 0.001, 0.00125))
        bad_tri = self.tmp / "bad_tri.urdf"
        bad_tri.write_text(
            '<robot name="x"><link name="base"><inertial><mass value="0.5"/>'
            '<inertia ixx="1.0" iyy="1.0" izz="5.0"/></inertial></link></robot>',
            encoding="utf-8",
        )
        bad_enc = self.tmp / "bad_enc.urdf"
        bad_enc.write_text('<?xml version="1.0" encoding="unknown-enc"?><robot name="x"/>', encoding="utf-8")
        expected_box = train._urdf_inertia(self.tmp / "missing.urdf", 0.5, (0.06, 0.04, 0.08))
        self.assertTrue(all(v > 0.0 for v in expected_box))
        self.assertEqual(train._urdf_inertia(bad_tri, 0.5, (0.06, 0.04, 0.08)), expected_box)
        self.assertEqual(train._urdf_inertia(bad_enc, 0.5, (0.06, 0.04, 0.08)), expected_box)

    def test_urdf_inertia_falls_back_for_invalid_mass_or_nonpositive_or_nonfinite_scaling(self):
        path = self.tmp / "scale.urdf"
        bounds = (.06, .04, .08)
        for source, mass in ((1., 0.), (1., -1.), (1., float("nan")), (1e-310, .5), (1e308, 1e-20)):
            with self.subTest(source=source, mass=mass):
                path.write_text(f'<robot><inertial><mass value="{source}"/>'
                                '<inertia ixx="1" iyy="1" izz="1"/></inertial></robot>')
                expected = train._urdf_inertia(self.tmp / "missing.urdf", mass, bounds)
                self.assertEqual(train._urdf_inertia(path, mass, bounds), expected)

    def _train_registry(self, compiler):
        registry = train.AssetRegistry()
        groups = (f"fixture{i}" for i in range(300)
                  if train.compute_cap_train_fold(f"fixture{i}") == 0)
        for asset in compiler.asset_registry.list_assets("train"):
            registry.register_asset(train.replace(asset, group_id=next(groups), parent_id="", base_model_id=asset.asset_id))
        return registry

    def test_workbench_train_scene_is_picklable_unversioned_and_preserves_t7_shelf_grounding(self):
        urdf = self.tmp / "obj.urdf"
        urdf.write_text(
            '<robot name="x"><link name="base"><inertial><mass value="0.25"/>'
            '<inertia ixx="0.001" iyy="0.001" izz="0.001"/></inertial>'
            '<collision><origin xyz="0 0 0.04"/><geometry><box size="0.04 0.04 0.08"/></geometry></collision>'
            '</link></robot>',
            encoding="utf-8",
        )
        base_compiler = train.compiler_for(train.Case("T7", "xhand", "cpu", 1, 3, False, fixture=True))
        for asset in list(base_compiler.asset_registry.list_assets("tier0")):
            patched = train.replace(
                asset,
                split_name="train",
                vertices_local_m=(
                    (-0.02, -0.02, 0.0),
                    (0.02, 0.02, 0.0),
                    (-0.02, -0.02, 0.08),
                    (0.02, 0.02, 0.08),
                ),
                bbox_extents_m=(0.04, 0.04, 0.08),
                metadata={**asset.metadata, "urdf_root": str(self.tmp), "urdf_relpath": "obj.urdf"},
            )
            base_compiler.asset_registry._assets[asset.asset_id] = patched
        raw_shelf = base_compiler.compile_episode(train.TaskId.T7, "train", 1, train.TRACK, train.CODING)
        fake_rig = types.SimpleNamespace(
            workbench_meshes={"Worktop": "stub"},
            embodiments=raw_shelf.embodiments,
            paths=(self.tmp / "xarm7_xhand_right.urdf",),
            digests=("0" * 64,),
            homes=raw_shelf.initial_robot_q,
        )
        fake_env = types.ModuleType("environment")
        fake_env.installation = lambda *_a, **_kw: fake_rig
        fake_spec = types.ModuleType("tabletop_spec")
        fake_spec.SPEC = {"physics": types.MappingProxyType({"static_friction": 0.85, "dynamic_friction": 0.75})}
        case = train.Case("T7", "xhand", "isaac", 1, 3, False, fixture=False)
        with patch.dict(os.environ, {"AG_ROBOTS_ROOT": str(self.tmp)}), patch.dict(
            sys.modules, {"environment": fake_env, "tabletop_spec": fake_spec}
        ), patch.object(train.wiring, "train_registry", return_value=self._train_registry(base_compiler)):
            wb_scene = train.TrainCompiler(case).compile_episode(
                train.TaskId.T7, "train", 1, train.TRACK, train.CODING
            )
        self.assertNotIn("environment_id", wb_scene.task_metadata)
        self.assertIsNone(getattr(wb_scene, "environment_id", None))
        self.assertEqual(wb_scene.physics, {"static_friction": 0.85, "dynamic_friction": 0.75})
        self.assertEqual(wb_scene.workbench_meshes, {"Worktop": "stub"})
        self.assertEqual(wb_scene.objects[0]["spawn_pose"][2], raw_shelf.objects[0]["spawn_pose"][2])
        mass_kg = base_compiler.asset_registry.get_asset(wb_scene.objects[0]["asset_id"]).mass_kg
        self.assertEqual(wb_scene.objects[0]["diagonal_inertia_kg_m2"], (0.001 * (mass_kg / .25),) * 3)
        restored = pickle.loads(pickle.dumps(train.replace(wb_scene, budget=wb_scene.budget)))
        self.assertEqual(restored.physics, wb_scene.physics)
        bound = train.TrackProjector().bind_episode(wb_scene, 1)
        self.assertEqual(bound.task_id, train.TaskId.T7)

    def test_t5_and_t6_workbench_builders_propagate_lineage_and_rescale_cleanly(self):
        urdf = self.tmp / "box.urdf"
        urdf.write_text(
            '<robot name="b"><link name="base"><inertial><mass value="0.25"/>'
            '<inertia ixx="0.001" iyy="0.001" izz="0.001"/></inertial>'
            '<collision><origin xyz="0.02 -0.01 0.04"/><geometry><box size="0.06 0.05 0.14"/></geometry></collision>'
            '</link></robot>',
            encoding="utf-8",
        )
        from dg_contracts import ObjectGeometryView
        from skills import detect_bimanual_mode

        for task_name, seeds in (("T5", (0, 1, 2, 3, 4)), ("T6", (0, 1))):
            for seed in seeds:
                with self.subTest(task=task_name, seed=seed):
                    base_compiler = train.compiler_for(train.Case(task_name, "xhand", "cpu", seed, 3, False, fixture=True))
                    for asset in list(base_compiler.asset_registry.list_assets("tier0")):
                        patched = train.replace(
                            asset,
                            split_name="train",
                            base_model_id=asset.asset_id,
                            parent_id="",
                            metadata={
                                **asset.metadata,
                                "source_base_model_id": f"src_base_{asset.asset_id}",
                                "source_parent_id": f"src_parent_{asset.asset_id}",
                                "urdf_root": str(self.tmp),
                                "urdf_relpath": "box.urdf",
                            },
                        )
                        base_compiler.asset_registry._assets[asset.asset_id] = patched
                    raw = base_compiler.compile_episode(train.TaskId(task_name), "train", seed, train.TRACK, train.CODING)
                    fake_rig = types.SimpleNamespace(
                        workbench_meshes={"Worktop": "stub"},
                        embodiments=raw.embodiments,
                        paths=tuple(self.tmp / f"r{i}.urdf" for i in range(len(raw.embodiments))),
                        digests=("0" * 64,) * len(raw.embodiments),
                        homes=raw.initial_robot_q,
                    )
                    fake_env = types.ModuleType("environment")
                    fake_env.installation = lambda *_a, **_kw: fake_rig
                    fake_spec = types.ModuleType("tabletop_spec")
                    fake_spec.SPEC = {
                        "work_surface_z_m": 0.0,
                        "settle_steps": 240,
                        "physics": types.MappingProxyType({"static_friction": 0.85, "dynamic_friction": 0.75}),
                    }
                    case = train.Case(task_name, "xhand", "isaac", seed, 3, False, fixture=False)
                    with patch.dict(os.environ, {"AG_ROBOTS_ROOT": str(self.tmp)}), patch.dict(
                        sys.modules, {"environment": fake_env, "tabletop_spec": fake_spec}
                    ), patch.object(train.wiring, "train_registry", return_value=self._train_registry(base_compiler)):
                        wb = train.TrainCompiler(case).compile_episode(
                            train.TaskId(task_name), "train", seed, train.TRACK, train.CODING
                        )
                    self.assertEqual(wb.task_metadata["settle_steps"], 240)
                    self.assertTrue(wb.task_metadata["settle_updates_spawn_poses"])
                    for item in wb.objects:
                        self.assertTrue(item["base_model_id"].startswith("src_base_"))
                        self.assertTrue(item["parent_id"].startswith("src_parent_"))
                    if task_name == "T6":
                        carrier = wb.objects[0]
                        self.assertGreaterEqual(carrier["bbox_extents_m"][1], 0.22)
                        self.assertLessEqual(carrier["bbox_extents_m"][2], carrier["bbox_extents_m"][1])
                        view = ObjectGeometryView("t0", vertices_local_m=carrier["vertices_local_m"],
                                                  bbox_extents_m=carrier["bbox_extents_m"])
                        expected_mode = "handles" if seed % 2 == 0 else "walls"
                        self.assertEqual(detect_bimanual_mode(view), expected_mode)

    def test_episode_diagnostics_handles_3d_record_q_exact_tip_tick_and_tracking_error(self):
        import numpy as np
        from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
        from dg_records import TrustedEpisodeRecord

        joints = (
            KinematicJointSpec("j1", "base", "palm", "revolute", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 1.0), (-3.14, 3.14), 3.14),
            KinematicJointSpec("tip_j", "palm", "tip", "fixed", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
        emb = EmbodimentPublicSpec(
            "arm", "right", Pose7D((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            ("j1",), ((-3.14, 3.14),), "palm", ("tip",), 1, 0, joints,
        )
        scene = types.SimpleNamespace(target_indices=(0,), embodiments=(emb,))
        q = np.zeros((5, 1, 1), dtype=float)
        q[2, 0, 0] = 0.0
        q[3, 0, 0] = 0.5
        poses = np.zeros((5, 1, 7), dtype=float)
        poses[:, 0, 3] = 1.0
        poses[:, 0, :3] = [0.2, 0.0, 0.1]
        poses[1, 0, :3] = [0.1, 0.0, 0.1]
        record = TrustedEpisodeRecord(
            episode_id="ep_diag", task_id=train.TaskId.T1, track=train.TRACK,
            mode=train.ExecutionMode.FROZEN_POLICY, split_name="train", split_digest="d",
            seed_commitment="s", asset_ids=("a",), family_ids=("f",), embodiment_ids=("arm",),
            urdf_sha256s=("0" * 64,), target_indices=(0,), forbidden_indices=(), protected_indices=(),
            table_height_m=0.0, hz=120.0, hold_s=1.0, q=q, object_poses=poses,
            link_forces_n=np.zeros((5, 1, 3)), link_names=("palm",),
            object_vertices_local=(np.zeros((1, 3)),), spawn_poses=poses[0],
            observations_sent=(),
            actions_applied=({"targets_rad": [[0.0], [0.0], [0.65], [0.0]]},),
            termination_reason="completed",
        )
        diag = train._episode_diagnostics(scene, record)
        self.assertEqual(diag["min_tip_tick"], 1)
        self.assertAlmostEqual(diag["min_tip_to_target_m"], 0.0, places=5)
        self.assertAlmostEqual(diag["max_joint_tracking_err_rad"], 0.15, places=5)
        self.assertAlmostEqual(diag["end_palm_z_m"], 0.1, places=5)

    def test_grouped_single_hand_zero_shot_isolation_and_cotrain_resume(self):
        self.assertEqual(train.Case("T3", "shadow", "cpu", 0, 3, False).entry, "shadow_cap")
        self.assertEqual(train.Case("T3", "shadow", "cpu", 0, 3, False, shared_entry=True).entry, "t3_clutter")
        self.assertEqual(train.Case("T7", "shadow", "cpu", 1, 3, False, shared_entry=True).entry, "t7_in_cabinet")
        self.assertEqual(train.Case("T7", "shadow", "cpu", 2, 3, False, shared_entry=True).entry, "t7_in_box")
        self.assertNotIn("shared_entry", train.case_wire_dict(train.Case("T3", "xhand", "cpu", 0, 3, False)))
        self.assertTrue(train.case_wire_dict(train.Case("T3", "xhand", "cpu", 0, 3, False, shared_entry=True))["shared_entry"])
        bad_cli = subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPT), "--out", str(self.tmp / "bad_tier0"),
             "--use-tier0-fixtures", "--zero-shot-hands", "shadow"],
            capture_output=True, timeout=10,
        )
        self.assertEqual(bad_cli.returncode, 2)

        files = train.snapshot(ROOT / "library", library=True)
        ws = self.tmp / "ws"
        train.materialize(ws, files)
        seen_hands: list[str] = []

        def fake_eval(case, _files, *, output):
            seen_hands.append(case.hand)
            return dict(success=case.hand == "xhand", steps=5, failures=[] if case.hand == "xhand" else ["no_lift"],
                        termination="completed")

        single_dev = train.Development(self.case, [0], ws, fake_eval, self.tmp / "dev_single", train_hands=("xhand",))
        with self.assertRaises(ValueError):
            single_dev.replay(seed=0, hand="shadow")
        self.assertTrue(single_dev.replay(seed=0, hand="xhand")["success"])

        cotrain_dev = train.Development(self.case, [0], ws, fake_eval, self.tmp / "dev_co",
                                        train_hands=("xhand", "shadow"))
        self.assertTrue(cotrain_dev.replay(seed=0, hand="xhand")["success"])
        self.assertFalse(cotrain_dev.replay(seed=0, hand="shadow")["success"])
        self.assertEqual(seen_hands, ["xhand", "xhand", "shadow"])
        log_rows = [json.loads(line) for line in (self.tmp / "dev_co/agent_trace/dev_replays.jsonl").read_text().splitlines()]
        self.assertEqual([r["hand"] for r in log_rows], ["xhand", "shadow"])

        single_out = self.tmp / "single_zs"
        args_single = train.argparse.Namespace(
            task="T3", hand="xhand", train_hands=None, zero_shot_hands=["shadow"], shared_entry=False,
            engine="cpu", fold=3, split="train", seeds=[0], validation_seeds=[10, 11],
            smoke_cpu=False, use_tier0_fixtures=False, remote_eval_cmd=None, out=single_out,
            resume=False, max_rounds=1, validate_every=1,
        )
        round_histories = []
        seen_workspace_keys = []
        eval_calls = []

        def fake_code(_args, _case, cur_files, _ev, _out, _key, history):
            round_histories.append(history)
            seen_workspace_keys.append(set(cur_files))
            return cur_files, dict(success=True, steps=4, failures=[], termination="completed"), {}

        def fake_train_eval(case, _files, *, args, sim, key, output):
            eval_calls.append((case.hand, case.seed, case.shared_entry))
            is_round1 = "round-000001" in str(output)
            ok = is_round1 and (case.hand == "xhand" or case.seed == 10)
            return dict(success=ok, steps=4, failures=[] if ok else ["no_lift"], termination="completed")

        with patch.object(train, "coding_round", fake_code), patch.object(train, "evaluate", fake_train_eval):
            train.train(args_single)
            lines = [json.loads(line) for line in (single_out / "history.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertNotIn("entries/shadow_cap.py", seen_workspace_keys[-1])
            self.assertFalse((single_out / "best_policy/entries/shadow_cap.py").exists())
            self.assertEqual(lines[0]["validation"]["successes"], 0)
            self.assertEqual(lines[0]["zero_shot_validation"]["shadow"]["successes"], 0)
            self.assertEqual(lines[1]["validation"]["successes"], 2)
            self.assertEqual(lines[1]["zero_shot_validation"]["shadow"]["successes"], 1)
            self.assertEqual(lines[1]["best_successes"], 2)
            self.assertTrue(all(shared for _, _, shared in eval_calls))
            args_single.resume = True
            args_single.max_rounds = 2
            train.train(args_single)
            self.assertNotIn("entries/shadow_cap.py", seen_workspace_keys[-1])
            self.assertNotIn("zero_shot_validation", json.dumps(round_histories[-1]))
            args_single.zero_shot_hands = []
            with self.assertRaises(ValueError):
                train.train(args_single)

        co_out = self.tmp / "cotrain"
        args_co = train.argparse.Namespace(
            task="T3", hand="xhand", train_hands=["xhand", "shadow"], zero_shot_hands=[], shared_entry=True,
            engine="cpu", fold=3, split="train", seeds=[0], validation_seeds=[10, 11],
            smoke_cpu=False, use_tier0_fixtures=False, remote_eval_cmd=None, out=co_out,
            resume=False, max_rounds=1, validate_every=1,
        )
        with patch.object(train, "coding_round", fake_code), patch.object(train, "evaluate", fake_train_eval):
            train.train(args_co)
            co_lines = [json.loads(line) for line in (co_out / "history.jsonl").read_text().splitlines()]
            self.assertEqual(co_lines[0]["validation"]["n"], 4)
            self.assertEqual(co_lines[1]["validation"]["successes"], 3)
            self.assertEqual(co_lines[1]["validation"]["by_hand"]["xhand"]["successes"], 2)
            self.assertEqual(co_lines[1]["validation"]["by_hand"]["shadow"]["successes"], 1)
            self.assertEqual(co_lines[1]["best_successes"], 3)
            args_co.resume = True
            args_co.max_rounds = 2
            train.train(args_co)
            self.assertEqual(len((co_out / "history.jsonl").read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()

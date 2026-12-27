import argparse
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import eval_sharded as ev
import fleet_sharded_launcher as fleet
import isaac_rpc_bridge as bridge
from dg_assets import AssetEntry, AssetRegistry, compute_cap_train_fold
from dg_contracts import BoundaryViolationError, ExecutionMode, InvalidContractError, TaskId
from dg_judge import compare_paired_runs, wilson_ci95


def options(out, *argv):
    parser = argparse.ArgumentParser()
    ev.add_options(parser)
    return parser.parse_args(["--out-dir", str(out), *argv],
                             namespace=argparse.Namespace(num_shards=1, shard_index=0))


def catalog():
    registry = AssetRegistry()
    for idx in range(100):
        base = f"base{idx}"
        group = f"family{idx}"
        registry.register_asset(AssetEntry(base, group_id=group, split_name="train"))
        registry.register_asset(AssetEntry(f"scaled{idx}", base_model_id=base, group_id=group, scale=2,
                                           is_rescaled=True, bbox_extents_m=(.02, .03, .12)))
    return registry


def synthetic_catalog(root):
    (root / "objects.csv").write_text("asset_id,base_model_id,group_id,split,urdf_relpath\n"
                                       "fixtureA,fixtureA,g1,train,box.urdf\nfixtureB,fixtureB,g2,test,box.urdf\n"
                                       "fixtureC,fixtureB,g2,test,box.urdf\n")
    (root / "train.txt").write_text("fixtureA\n")
    (root / "test.txt").write_text("fixtureB\nfixtureC\n")
    (root / "manifest.json").write_text('{"dataset":"xhand_v1"}')
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(root.iterdir()))
    (root / "SHA256SUMS").write_text(sums)
    spec = root / "spec.json"
    spec.write_text(json.dumps(dict(sha256sums_digest=hashlib.sha256(sums.encode()).hexdigest(),
                                    expected_counts=dict(test_instances=2, test_base_models=1, test_groups=1))))
    (root / "box.urdf").write_text('<robot name="box"><link name="object"><collision><geometry>'
                                   '<box size=".05 .04 .03"/></geometry></collision></link></robot>')
    return spec


class ScheduleTests(unittest.TestCase):
    def test_balanced_disjoint_complete(self):
        for n in (2, 17855):
            items = list(range(n))
            for count in (1, 7, 16, 160):
                parts = [ev.partition_shard(items, i, count) for i in range(count)]
                self.assertEqual(sorted(x for part in parts for x in part), items)
                self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)
                self.assertEqual(parts[0], items[::count])
        for i, count in ((-1, 2), (1, 1), (0, 0)):
            with self.assertRaises(ValueError):
                ev.partition_shard([], i, count)

    def test_sampler_reaches_both_partitions_and_every_variant(self):
        registry = catalog()
        all_ids = set()
        for validation in (False, True):
            def sample(**kwargs):
                return ev.select_broad_train_assets(registry, fold=3, validation=validation, seed=45, **kwargs)

            pool = sample(count=1000)
            self.assertEqual(sample(), sample())
            self.assertEqual(len(sample()), 8)
            self.assertTrue(all((compute_cap_train_fold(a.group_id) == 3) == validation for a in pool))
            self.assertEqual(sample(count=0), [])
            bases = sample(include_derived=False, count=1000)
            derived = sample(aspect="elongated", count=1000)
            self.assertTrue(all(not a.is_rescaled for a in bases))
            self.assertTrue(all(a.is_rescaled for a in derived))
            self.assertEqual(len(bases), len(derived))
            self.assertEqual(len(bases) + len(derived), len(pool))
            all_ids.update(a.asset_id for a in pool)
        self.assertEqual(len(all_ids), 200)

    def test_global_limit_stratification_and_base_models(self):
        registry = catalog()
        args = options("unused", "--scope", "all_instances")
        with patch.object(ev, "load_pinned_train_catalog", return_value=registry), patch.object(
                AssetRegistry, "load_xhand_v1_catalog", side_effect=AssertionError):
            all_items = ev.schedule(ev.load_registry(args), args)
        self.assertTrue(all(compute_cap_train_fold(a.group_id) == 3 for a in all_items))
        args.scope = "base_models"
        self.assertEqual(len(ev.schedule(registry, args)) * 2, len(all_items))
        args.scope = "stratified"
        ordered = ev.schedule(registry, args)
        self.assertCountEqual(ordered, all_items)
        args.limit = 7
        self.assertEqual(ev.schedule(registry, args), ordered[:7])

    def test_sealed_requires_both_permissions_before_any_io(self):
        with patch.object(ev, "load_registry") as load, patch.object(ev.cap, "snapshot") as snapshot:
            for flags in ([], ["--allow-sealed-test"], ["--policy-dir", "policy"]):
                with self.assertRaises(BoundaryViolationError):
                    ev.main(["--split", "sealed-test", *flags])
            load.assert_not_called()
            snapshot.assert_not_called()

    def test_synthetic_pinned_sealed_catalog_and_redaction(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        spec = synthetic_catalog(root)
        args = options(root / "run", "--split", "sealed-test", "--allow-sealed-test", "--policy-dir", str(root))
        stdout = io.StringIO()
        with patch.dict(os.environ, AG_XHAND_V1_ROOT=str(root)), patch.object(ev, "SPEC", spec), redirect_stdout(stdout):
            registry = ev.load_registry(args)
            self.assertEqual(len(ev.schedule(registry, args)), 1)
            args.scope = "all_instances"
            assets = ev.schedule(registry, args)
            self.assertEqual(len(assets), 2)
            ev.run_shard(args, assets, "frozen", lambda *_: dict(success=True))
            ev.merge_shards(args.out_dir)
            args.scope = "stratified"
            with self.assertRaises(BoundaryViolationError):
                ev.schedule(registry, args)
        self.assertFalse(stdout.getvalue())
        for path in args.out_dir.rglob("*"):
            if path.is_file():
                self.assertFalse("fixture" in path.read_text())


class SealedRpcTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ev, "SPEC", synthetic_catalog(self.root)))
        self.enterContext(patch.dict(os.environ, AG_XHAND_V1_ROOT=str(self.root),
                                     AG_XHAND_V1_URDF_ROOT=str(self.root), AG_ASSET_ALLOWED_ROOT=str(self.root)))
        self.policy = self.root / "policy"
        self.files = {"entries/__init__.py": "", "skills/__init__.py": "",
                      "entries/t1_general.py": 'def run_episode(client):\n    return client.give_up("gave_up")\n'}
        ev.cap.materialize(self.policy, self.files)
        self.token = "synthetic-evaluator-token"
        self.submission_id = ev.cap.digest(self.files)
        self.req = dict(op="frozen_eval_asset", token=self.token, task="T1", hand="xhand", engine="cpu",
                        split="sealed-test", asset_id="fixtureB", seed=7, submission_id=self.submission_id)
        self.split_req = dict(
            op="start_episode",
            token=self.token,
            split="sealed-test",
            mode=ExecutionMode.FROZEN_POLICY.value,
            interactive=False,
            submission_id=self.submission_id,
            case=dict(task="T1", hand="xhand", engine="cpu", seed=7, split="sealed-test", asset_id="fixtureB"),
        )

    def test_default_server_rejects_before_catalog_access(self):
        host = bridge.WarmSimEpisodeHost(Mock(), "cpu", self.root / "training", self.token)
        split_no_top = {k: v for k, v in self.split_req.items() if k != "split"}
        with patch.object(ev, "load_sealed_registry") as load:
            for req in (
                self.req,
                dict(self.req, op="start_episode"),
                dict(self.req, interactive=True),
                self.split_req,
                split_no_top,
            ):
                reply = host.handle(req, owner_id="test")
                self.assertFalse(reply["ok"])
                self.assertEqual(reply["error_type"], "BoundaryViolationError")
            load.assert_not_called()
            host.sim.cold_reset.assert_not_called()

    def test_evaluator_rejects_interactive_training_and_policy_changes(self):
        host = bridge.WarmSimEpisodeHost(Mock(), "cpu", self.root / "server", self.token,
                                         allow_sealed_test_eval=True, policy_dir=self.policy)
        for extra in (dict(interactive=True), dict(mode="interactive"), dict(token="training-token"),
                      dict(submission_id="changed"), dict(files={}), dict(op="start_episode"),
                      dict(split="train"), dict(asset_id="fixtureA")):
            reply = host.handle(self.req | extra, owner_id="test")
            self.assertFalse(reply["ok"])
            self.assertNotIn("fixture", json.dumps(reply))
        split_missing_mode = {k: v for k, v in self.split_req.items() if k != "mode"}
        for bad_req in (
            split_missing_mode,
            self.split_req | dict(interactive=True),
            self.split_req | dict(mode="interactive"),
            self.split_req | dict(mode=ExecutionMode.MULTI_TURN_CODING.value),
            self.split_req | dict(token="training-token"),
            self.split_req | dict(submission_id="changed"),
            self.split_req | dict(files={}),
            self.split_req | dict(split="train"),
            self.split_req | dict(case=self.split_req["case"] | dict(split="train")),
            self.split_req | dict(case=self.split_req["case"] | dict(asset_id="fixtureA")),
            self.split_req | dict(case=self.split_req["case"] | dict(asset_id="nonexistent")),
            dict(op="interactive_trace", token=self.token, episode_id="0" * 32),
            dict(op="finish_interactive", token=self.token, episode_id="0" * 32),
        ):
            reply = host.handle(bad_req, owner_id="test")
            self.assertFalse(reply["ok"])
            self.assertIn(reply["error_type"], ("BoundaryViolationError", "ReplayTokenError"))
            self.assertNotIn("fixture", json.dumps(reply))
        host.sim.cold_reset.assert_not_called()

    def test_sparse_t3_sealed_rpc_validates_tier_and_returns_scene_counts(self):
        files = dict(self.files)
        files[f"entries/{ev.ENTRIES['T3']}.py"] = files["entries/t1_general.py"]
        policy = self.root / "sparse_policy"
        ev.cap.materialize(policy, files)
        host = bridge.WarmSimEpisodeHost(ev.cap.DeterministicCpuSimBackend(), "cpu", self.root / "server",
                                         self.token, allow_sealed_test_eval=True, policy_dir=policy)
        submission = ev.cap.digest(files)
        for task, tier in (("T1", "dense"), ("T3", "invalid")):
            override = dict(task=task, clutter_tier=tier)
            for req in (self.req | override, self.split_req | dict(case=self.split_req["case"] | override)):
                reply = host.handle(req | dict(submission_id=submission), owner_id="test")
                self.assertFalse(reply["ok"])
                self.assertEqual(reply["error_type"], "BoundaryViolationError")
        server = self.enterContext(bridge._BridgeTCPServer(("127.0.0.1", 0), host))
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        token = self.root / "token"
        token.write_text(self.token)
        command = shlex.join([sys.executable, "-I", "-B", bridge.__file__, "--client", "--token-file", str(token),
                              "--endpoint", f"127.0.0.1:{server.server_address[1]}"])
        out = self.root / "sparse_run"
        ev.main(["--task", "T3", "--clutter-tier", "sparse", "--split", "sealed-test", "--allow-sealed-test",
                 "--policy-dir", str(policy), "--out-dir", str(out), "--remote-eval-cmd", command, "--limit", "1"])
        row, = ev._read(out / "shards/shard_0000.jsonl")
        self.assertEqual(row["status"], "ok", row)
        self.assertEqual(row["clutter_tier"], "sparse")
        self.assertTrue(4 <= row["n_objects"] <= 8)
        self.assertNotIn("fixture", json.dumps(row))
        self.assertNotIn("link_forces_n", row)

    def test_parallel_sealed_rpc_sandbox_and_redacted_trace(self):
        host = bridge.WarmSimEpisodeHost(ev.cap.DeterministicCpuSimBackend(), "cpu", self.root / "server",
                                         self.token, allow_sealed_test_eval=True, policy_dir=self.policy)
        server = self.enterContext(bridge._BridgeTCPServer(("127.0.0.1", 0), host))
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        token = self.root / "token"
        token.write_text(self.token)
        command = shlex.join([sys.executable, "-I", "-B", bridge.__file__, "--client", "--token-file", str(token),
                              "--endpoint", f"127.0.0.1:{server.server_address[1]}"])
        out = self.root / "run"
        argv = ["--split", "sealed-test", "--allow-sealed-test", "--policy-dir", str(self.policy),
                "--out-dir", str(out), "--remote-eval-cmd", command, "--num-shards", "2", "--parallel-shards",
                "--limit", "1000", "--scope", "all_instances", "--save-sample-traces", "2", "--seed", "7"]
        ev.main(argv)
        ev.main(argv)
        report = ev.merge_shards(out)
        self.assertEqual(report["completed"], 2, report["failure_counts"])
        self.assertEqual(host.episodes_served, 2)
        self.assertEqual(len(report["trace_paths"]), 1)
        trace = json.loads((out / report["trace_paths"][0]).read_text())
        self.assertEqual(trace["metrics"]["termination"], "gave_up")
        self.assertIn("object_poses", trace)
        bundle_id = trace["bundle_id"]
        self.assertRegex(bundle_id, r"^[0-9a-f]{32}$")
        self.assertTrue((self.root / "server" / bundle_id / "manifest.json").is_file())
        self.assertTrue((self.root / "server" / f"{bundle_id}.render_meta.json").is_file())
        shard_rows = [row for idx in range(2) for row in ev._read(out / "shards" / f"shard_{idx:04d}.jsonl")]
        self.assertEqual([row["seed"] for row in shard_rows], [7 * 10007, 7 * 10007 + 1])
        self.assertEqual(trace["seed"], next(row["seed"] for row in shard_rows if row["bundle_id"] == bundle_id))
        self.assertEqual(len(shard_rows), 2)
        self.assertIn(bundle_id, {row["bundle_id"] for row in shard_rows})
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42sealed_render"

        def fake_render(cmd, **_kwargs):
            Path(cmd[cmd.index("--out") + 1]).write_bytes(fake_mp4)
            return bridge.subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

        with bridge._RpcConnection("127.0.0.1", server.server_address[1], self.token, 10.0) as conn:
            with patch.object(bridge.subprocess, "run", side_effect=fake_render):
                rendered = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "mesh"})
        self.assertTrue(rendered["ok"], rendered)
        self.assertEqual(rendered["bundle_id"], bundle_id)
        self.assertEqual(rendered["sha256"], hashlib.sha256(fake_mp4).hexdigest())
        with bridge._RpcConnection("127.0.0.1", server.server_address[1], "wrong-evaluator-token-0000", 10.0) as conn:
            denied = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "mesh"})
        self.assertFalse(denied["ok"])
        self.assertEqual(denied["error_type"], "ReplayTokenError")
        for path in out.rglob("*"):
            if path.is_file():
                self.assertNotIn("fixtureB", path.read_text())
                self.assertNotIn("fixtureC", path.read_text())

    def test_split_plane_sealed_lifecycle_isolation_render_and_invalid_asset(self):
        step_policy = self.root / "step_policy"
        step_files = {
            "entries/__init__.py": "",
            "skills/__init__.py": "",
            "entries/t1_general.py": (
                "from dg_contracts import ActionChunk\n"
                "def run_episode(client):\n"
                "    spec = client.describe_task()\n"
                "    obs = client.read_observation()\n"
                "    client.submit_action(ActionChunk(\n"
                "        action_id='a0', obs_seq=obs.obs_seq, targets_rad=(obs.robot_joints[0].positions_rad,),\n"
                "        duration_s=1.0 / spec.control_hz, joint_names=spec.joint_names,\n"
                "    ))\n"
                "    return client.give_up('gave_up')\n"
            ),
        }
        ev.cap.materialize(step_policy, step_files)
        step_sid = ev.cap.digest(step_files)
        host = bridge.WarmSimEpisodeHost(ev.cap.DeterministicCpuSimBackend(), "cpu", self.root / "server",
                                         self.token, allow_sealed_test_eval=True, policy_dir=step_policy)
        server = self.enterContext(bridge._BridgeTCPServer(("127.0.0.1", 0), host))
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        endpoint = f"127.0.0.1:{server.server_address[1]}"
        case = ev.FrozenCase("T1", "xhand", "sealed-test", 7, "cpu")
        result = bridge.run_remote_episode(
            case=case,
            files=step_files,
            endpoint=endpoint,
            token=self.token,
            require_namespace_strict=True,
            asset_id="fixtureB",
            include_trace=True,
            retries=1,
        )
        self.assertEqual(result["split"], "sealed-test")
        self.assertEqual(result["termination"], "gave_up")
        self.assertGreaterEqual(result["steps"], 1)
        split_bid = result["bundle_id"]
        self.assertRegex(split_bid, r"^[0-9a-f]{32}$")
        self.assertTrue((self.root / "server" / f"{split_bid}.render_meta.json").is_file())
        with bridge._RpcConnection("127.0.0.1", server.server_address[1], self.token, 10.0) as conn:
            legacy = conn.call(self.req | dict(submission_id=step_sid, include_trace=True))
            self.assertTrue(legacy["ok"], legacy)
            legacy_bid = legacy["result"]["bundle_id"]
            self.assertRegex(legacy_bid, r"^[0-9a-f]{32}$")
            self.assertTrue((self.root / "server" / f"{legacy_bid}.render_meta.json").is_file())
            started = conn.call(self.split_req | dict(submission_id=step_sid))
            self.assertTrue(started["ok"], started)
            degraded = conn.call(dict(
                op="finish_episode",
                split="sealed-test",
                episode_id=started["episode_id"],
                isolation_report=dict(tier="dev_degraded", os_enforced=False),
            ))
            self.assertFalse(degraded["ok"])
            self.assertEqual(degraded["error_type"], "BoundaryViolationError")
        token = self.root / "token"
        token.write_text(self.token)
        command = shlex.join([sys.executable, "-I", "-B", bridge.__file__, "--client", "--token-file", str(token),
                              "--endpoint", endpoint])
        out = self.root / "invalid_run"
        argv = ["--split", "sealed-test", "--allow-sealed-test", "--policy-dir", str(step_policy),
                "--out-dir", str(out), "--remote-eval-cmd", command, "--limit", "1", "--seed", "7"]
        with patch.object(host.sim, "cold_reset", side_effect=InvalidContractError("object exceeds drop zone")):
            ev.main(argv)
        report = ev.merge_shards(out)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["error"], 0)
        self.assertEqual(report["failure_counts"], {"InvalidContractError": 1})
        self.assertEqual(report["invalid_reasons"], {"object exceeds drop zone": 1})
        invalid_rows = ev._read(out / "shards" / "invalid_assets_0000.jsonl")
        self.assertEqual(len(invalid_rows), 1)
        self.assertEqual(invalid_rows[0]["status"], "invalid_asset")

    def test_frozen_compiler_t6_sealed_test_handled_and_handle_free(self):
        registry = ev.load_sealed_registry()
        asset = registry.get_asset("fixtureB")
        for seed, expected_handled in ((0, True), (1, False)):
            with self.subTest(seed=seed, handled=expected_handled):
                case = ev.FrozenCase("T6", "xhand", "sealed-test", seed, "cpu")
                compiler = ev.FrozenCompiler(case, asset, {})
                scene = compiler.compile_episode(
                    TaskId.T6,
                    "sealed-test",
                    seed,
                    ev.cap.TRACK,
                    ExecutionMode.FROZEN_POLICY,
                )
                self.assertEqual(len(scene.objects), 1)
                obj = scene.objects[0]
                self.assertEqual(obj["asset_id"], "fixtureB")
                self.assertEqual(obj["split_name"], "sealed-test")
                self.assertEqual(bool(obj["grip_boxes"]), expected_handled)
        mesh = ev._mesh(asset)
        mesh["spawn_pose"] = (0.4, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0)
        with self.assertRaises(BoundaryViolationError):
            ev.cap._build_train_carrier(mesh, True)


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = options(self.root / "run", "--scope", "all_instances")
        group = next(f"g{i}" for i in range(100) if compute_cap_train_fold(f"g{i}") == 3)
        self.items = [AssetEntry(str(i), split_name="train", group_id=group, bbox_extents_m=dims, mass_kg=mass)
                      for i, (dims, mass) in enumerate([((.04, .04, .04), .04), ((.05, .05, .01), .1),
                                                       ((.10, .1, .1), .3), ((.15, .05, .05), .6),
                                                       ((.05, .05, .05), .2)])]
        self.shard = self.args.out_dir / "shards/shard_0000.jsonl"

    def test_t3_validation_override_is_pinned_and_height_buckets_include_the_boundary(self):
        args = options(self.args.out_dir, "--task", "T3", "--clutter-tier", "sparse")
        case = ev.remote_case(args, 0)
        self.assertEqual(ev.cap.case_wire_dict(case)["clutter_tier"], "sparse")
        self.assertNotIn("clutter_tier", ev.cap.case_wire_dict(ev.replace(case, clutter_tier=None)))
        for change in (dict(validation=False), dict(fixture=True), dict(task="T5"), dict(clutter_tier="unknown")):
            with self.assertRaisesRegex(ValueError, "clutter_tier requires T3 validation"):
                ev.replace(case, **change)
        with self.assertRaisesRegex(ValueError, "--clutter-tier requires --task T3"):
            ev.guard(options(self.root, "--task", "T5", "--clutter-tier", "dense"))
        ev.run_shard(args, self.items[:3], "t3", Mock(side_effect=[
            dict(success=True, min_target_z_m=.025, n_objects=4, clutter_tier="sparse"),
            dict(success=False, min_target_z_m=.0249), dict(status="timeout")]))
        report = ev.merge_shards(args.out_dir)
        self.assertEqual(report["clutter_tier"], "sparse")
        self.assertEqual(report["overall"]["scheduled"], 3)
        self.assertEqual(report["t3_clutter_tier"]["sparse"], report["overall"])
        self.assertEqual(report["t3_clutter_tier"]["sparse_h_ge_25mm"]["scheduled"], 2)
        self.assertEqual(report["settled_height_bucket"]["h_ge_25mm"]["successes"], 1)
        self.assertEqual(report["settled_height_bucket"]["h_lt_25mm"]["scheduled"], 1)
        self.assertTrue(ev._settled_height_ge_25mm(dict(extents=[0., 0., .025])))
        self.assertFalse(ev._settled_height_ge_25mm(dict(extents=[0., 0., .1], min_target_z_m=.02)))
        md = (args.out_dir / "report.md").read_text()
        self.assertIn("t3_clutter_tier | sparse_h_ge_25mm", md)
        self.assertIn("settled_height_bucket | h_ge_25mm", md)
        args.clutter_tier = "dense"
        with self.assertRaisesRegex(ValueError, "run plan changed"):
            ev.run_shard(args, self.items[:3], "t3", self.fail)

    def test_sparse_train_schedule_and_worker_compile_the_same_scene(self):
        args = options(self.root, "--task", "T3", "--clutter-tier", "sparse",
                       "--remote-eval-cmd", "route", "--remote-seeds", "7")
        registry = AssetRegistry().load_tier0_catalog()
        registry.register_asset(self.items[0])
        compiler = ev.TaskCompiler(registry)
        with patch.object(ev.cap, "compiler_for", return_value=compiler), patch.dict(os.environ, AG_ROBOTS_ROOT=""):
            asset, = ev.remote_schedule(args)
            case = ev.remote_case(args, 7)
            scene = ev.cap.TrainCompiler(case).compile_episode(
                TaskId.T3, "train", 7, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        self.assertEqual(asset.metadata["clutter_tier"], "sparse")
        self.assertEqual(scene.task_metadata["tier"], "sparse")
        self.assertEqual(asset.metadata["n_objects"], len(scene.objects))
        self.assertTrue(4 <= len(scene.objects) <= 8)

    def test_t3_tier_from_telemetry_precedes_seed_parity(self):
        self.args.task = "T3"
        ev.run_shard(self.args, self.items[:3], "t3", Mock(side_effect=[
            dict(success=True), dict(success=False), dict(success=False, clutter_tier="sparse")]))
        tiers = ev.merge_shards(self.args.out_dir)["t3_clutter_tier"]
        self.assertEqual([tiers[tier]["scheduled"] for tier in ("dense", "ultra", "sparse")], [1, 1, 1])

    def test_train_journal_uses_compiled_target_geometry_on_success_and_failed_reset(self):
        scene = Mock(target_indices=(1, 2), objects=[
            dict(bbox_extents_m=(.4, .4, .4)),
            dict(bbox_extents_m=(.015, .015, .12), hidden_props=dict(mass_kg=.07)),
            dict(bbox_extents_m=(.04, .03, .014), hidden_props=dict(mass_kg=.01)),
        ])
        geometry = bridge._target_geometry(scene, sealed=False)
        self.assertEqual(geometry["span_m"], .12)
        self.assertNotIn("span_m", bridge._target_geometry(scene, sealed=True))
        ev.run_shard(self.args, self.items[:2], "geometry", Mock(side_effect=[
            dict(geometry, success=True), dict(geometry, status="invalid_asset", failures=["InvalidContractError"])]))
        rows = ev._read(self.shard)
        self.assertEqual([row["status"] for row in rows], ["ok", "invalid_asset"])
        for row in rows:
            self.assertEqual(row["extents"], [.015, .015, .12])
            self.assertEqual(row["aspect_bucket"], "elongated")
            self.assertEqual((row["mass_kg"], row["span_m"]), (.07, .12))
            self.assertEqual(tuple(row[k] for k in ev.TARGET_GEOM_FIELDS), (2, .014, .014, .12, .04))

    def test_resume_after_interruption_and_torn_record_rejects_policy_drift(self):
        job = Mock(side_effect=[dict(success=True), KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            ev.run_shard(self.args, self.items, "one", job)
        with self.shard.open("ab") as stream:
            stream.write(b'{"item')
        resumed = Mock(return_value=dict(success=False, steps=5, failures=["lift"]))
        ev.run_shard(self.args, self.items, "one", resumed)
        ev.run_shard(self.args, self.items, "one", resumed)
        self.assertEqual(resumed.call_count, 4)
        self.assertEqual(len(ev._read(self.shard)), 5)
        self.assertEqual(ev.merge_shards(self.args.out_dir)["failure_counts"], {"lift": 4})
        with self.assertRaises(ValueError):
            ev.run_shard(self.args, self.items, "two", resumed)

    def test_fault_isolation_all_denominators_paired_cli_and_status(self):
        self.args.num_shards = 2
        for idx in range(2):
            self.args.shard_index = idx
            worker = Mock(side_effect=([ev.InvalidAsset(), RuntimeError(), dict(success=True)] if not idx
                                       else [TimeoutError(), dict(success=False, failures=["clearance"])]))
            ev.run_shard(self.args, self.items, "one", worker)
            if idx == 0:
                with self.assertRaises(ValueError):
                    ev.merge_shards(self.args.out_dir)
        out = self.args.out_dir
        self.assertEqual(fleet.status(out)["completed"], 5)
        self.assertEqual(len(ev._read(self.shard.with_name("invalid_assets_0000.jsonl"))), 1)
        ev.main(["--merge-shards", str(out)])
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["overall"]["wilson_ci95"], list(wilson_ci95(1, 5)))
        self.assertEqual(report["overall"]["scheduled"], 5)
        for stats in (report, report["overall"]):
            self.assertEqual((stats["completed"], stats["valid_physical"], stats["successes"]), (2, 2, 1))
            self.assertEqual((stats["rate_scheduled"], stats["rate_valid"]), (.2, .5))
            self.assertEqual(stats["wilson_ci95_valid"], list(wilson_ci95(1, 2)))
            self.assertEqual(stats["wilson_ci95_scheduled"], list(wilson_ci95(1, 5)))
            self.assertEqual([stats[k] for k in ("invalid_asset", "policy_failure", "timeout", "infra_error")],
                             [1, 0, 1, 1])
        self.assertEqual(report["completed"] + report["invalid"] + report["error"], 5)
        self.assertEqual(report["status_counts"], dict(ok=2, invalid_asset=1, timeout=1, error=1))
        self.assertEqual(set(report["aspect_bucket"]), {"compact", "elongated", "flat"})
        self.assertEqual(report["size_bucket"]["50-100mm"]["scheduled"], 3)
        self.assertEqual(report["size_bucket"]["50-100mm"]["completed"], 1)
        self.assertEqual(len(report["mass_bucket"]), 3)
        self.assertEqual(report["total_shards"], 2)
        self.assertGreater(report["episodes_per_hour"], 0)
        self.assertIn("Wilson", (out / "report.md").read_text())
        baseline = self.root / "baseline.json"
        baseline.write_text(json.dumps(dict(policy_sha256="two", outcomes={k: False for k in report["outcomes"]})))
        paired = ev.merge_shards(out, baseline)["paired"]
        self.assertEqual(paired, compare_paired_runs([False] * 5, list(report["outcomes"].values())))
        baseline.write_text('{"outcomes":{}}')
        with self.assertRaises(ValueError):
            ev.merge_shards(out, baseline)

    def test_matching_counts_do_not_hide_duplicate_or_missing_keys(self):
        ev.run_shard(self.args, self.items, "one", lambda *_: dict(success=True))
        lines = self.shard.read_text().splitlines(keepends=True)
        self.shard.write_text("".join(lines[1:] + lines[1:2]))
        with self.assertRaises(ValueError):
            ev.merge_shards(self.args.out_dir)
        with self.assertRaises(ValueError):
            ev.run_shard(self.args, self.items, "one", Mock())

    def test_frozen_mesh_mass_floor_preserves_inertia_per_mass(self):
        path = self.root / "light.urdf"
        path.write_text('<robot name="box"><link name="object"><inertial><mass value="0.01"/>'
                        '<inertia ixx="0.000003" iyy="0.000004" izz="0.000005"/></inertial>'
                        '<collision><geometry><box size=".05 .04 .03"/></geometry></collision></link></robot>')
        asset = ev.replace(self.items[0], mass_kg=.01, metadata=dict(urdf_root=str(self.root), urdf_relpath=path.name))
        compiler = ev.FrozenCompiler(ev.FrozenCase("T1", "xhand", "train", 1, "cpu"), asset, {})
        with patch.dict(os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)):
            scene = compiler.compile_episode(TaskId.T1, "train", 1, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        obj = scene.objects[scene.target_indices[0]]
        self.assertEqual(obj["mass_kg"], .02)
        self.assertEqual(obj["hidden_props"]["mass_kg"], .02)
        self.assertIs(obj["hidden_props"]["fixed"], False)
        self.assertEqual(obj["diagonal_inertia_kg_m2"], (.000006, .000008, .000010))
        blocker = scene.objects[scene.protected_indices[0]]
        self.assertIs(blocker["hidden_props"]["fixed"], True)
        self.assertEqual(blocker["hidden_props"]["mass_kg"], .02)

    def test_focal_companions_and_cluster_survive_unreadable_mesh(self):
        pool = list(catalog().list_assets("train"))
        primary = next(a for a in pool if compute_cap_train_fold(a.group_id) == 3 and not a.is_rescaled)
        options = dict(split_name="train", task="T5", episode_idx=4, fold=3)
        selected = ev.select_companion_assets(pool, primary, **options)
        self.assertEqual(selected, ev.select_companion_assets(pool[::-1], primary, **options))
        self.assertEqual(len({a.group_id for a in [primary, *selected]}), 16)
        self.assertTrue(all(compute_cap_train_fold(a.group_id) == 3 for a in selected))
        wrong = ev.replace(primary, split_name="tier0")
        for companions, known in (([wrong], {}), ([], {"bad": wrong})):
            with self.assertRaises(BoundaryViolationError):
                ev.FocalAssetPartition(primary, companions, known)
        self.assertEqual(ev.FocalAssetPartition(primary, [], {}).view.asset_ids[0], primary.asset_id)
        (self.root / "box.urdf").write_text('<robot name="box"><link name="object"><collision><geometry>'
                                           '<box size=".05 .04 .03"/></geometry></collision></link></robot>')
        for asset in pool:
            asset.metadata.update(urdf_root=str(self.root), urdf_relpath="box.urdf")
        selected[0].metadata.update(urdf_relpath="missing")
        case = ev.FrozenCase("T5", "xhand", "train", 2, "cpu")
        compiler = ev.FrozenCompiler(case, primary, {}, pool)
        with patch.object(ev, "_mesh", wraps=ev._mesh) as mesh, patch.dict(os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)):
            scene = compiler.compile_episode(TaskId.T5, "train", 2, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        self.assertEqual(mesh.call_count, 17)
        self.assertEqual(primary.asset_id, scene.objects[scene.target_indices[0]]["asset_id"])
        self.assertNotIn(selected[0].asset_id, {obj["asset_id"] for obj in scene.objects})
        self.assertEqual(len(scene.target_indices), 4)
        for i in scene.target_indices:
            self.assertAlmostEqual(max(scene.objects[i]["bbox_extents_m"][:2]), .032)
        self.assertEqual(scene.objects[scene.protected_indices[0]]["role"], "protected")

    def test_forced_target_api_and_subtype_schedule(self):
        class Compiler:
            def compile_episode(self, *args, forced_target_asset_id=None):
                return forced_target_asset_id

        self.assertEqual(ev.compile_with_forced_target(Compiler(), TaskId.T5, "train", 0, ev.cap.TRACK,
                                                       ExecutionMode.FROZEN_POLICY, "primary"), "primary")
        original = ev.TaskCompiler(ev._SingleAsset(self.items[0], {})).compile_episode(
            TaskId.T5, "train", 0, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        objects = list(original.objects)
        objects[-1] = dict(objects[-1], asset_id="primary")

        class LegacyCompiler:
            def compile_episode(self, *args):
                return ev.replace(original, objects=tuple(objects))

        scene = ev.compile_with_forced_target(LegacyCompiler(), TaskId.T5, "train", 0, ev.cap.TRACK,
                                              ExecutionMode.FROZEN_POLICY, "primary")
        self.assertEqual(scene.objects[scene.target_indices[0]]["asset_id"], "primary")
        self.assertEqual(scene.objects[scene.protected_indices[0]]["role"], "protected")
        for task, modulus, residues in (("T5", 5, range(5)), ("T6", 2, (0, 1)), ("T7", 3, (1, 2)),
                                        ("T7_in_cabinet", 3, (1,)), ("T7_in_box", 3, (2,))):
            seeds = [ev.balanced_episode_seed(18 if task == "T7" else 17, task, i) for i in range(10)]
            self.assertEqual(len(set(seeds)), 10)
            self.assertEqual([seed % modulus for seed in seeds], list(residues) * (10 // len(residues)))
        self.args.task, self.args.seed = "T7", 10
        self.assertEqual({ev._indexed_seed(self.args, i) % 3 for i in range(10)}, {1})
        with self.assertRaisesRegex(BoundaryViolationError, "unexpected asset fold"):
            ev.stratified_order(self.items, split_name="train", fold=2, task="T7")
        order = ev.stratified_order(self.items, split_name="train", fold=3, task="T7")
        self.assertEqual(order, ev.stratified_order(self.items[::-1], split_name="train", fold=3, task="T7"))
        self.assertEqual(len({ev.aspect_bucket(a.bbox_extents_m) for a in order[:4]}), 3)

    def test_t7_variants_alternate_by_family_and_pin_for_full_fold(self):
        for task, base, residue, cycle in (("T7_in_cabinet", 17, None, [1, 4]), ("T7_in_box", 1, None, [2, 5]),
                                           ("T7", 1, None, [1, 4]), ("T7", 2, None, [2, 5]),
                                           ("T7", 0, 4, [1, 4]), ("T7", 1, 5, [2, 5]),
                                           ("T7", 0, None, [1, 2, 4, 5])):
            seeds = [ev.balanced_episode_seed(base, task, i, residue=residue) for i in range(8)]
            self.assertEqual([s % 6 for s in seeds], cycle * (8 // len(cycle)))
            self.assertEqual(len(set(seeds)), 8)
        self.args.task, self.args.t7_seed_modulus = "T7", 6
        for seed in (0, 1, 2, 4, 5):
            self.args.seed = seed
            self.assertEqual([ev._indexed_seed(self.args, i) % 6 for i in range(4)], [seed] * 4)
            self.assertEqual(ev.balanced_episode_seed(0, "T7", 3, residue=seed, modulus=6) % 6, seed)

    def test_invalid_reasons_survive_local_and_remote_rows_without_paths(self):
        worker = Mock(side_effect=[InvalidContractError("cannot fit drop within bin /tmp/example/a\nhidden"),
                                   dict(status="invalid_asset", failures=["InvalidContractError"],
                                        error_reason="Cannot  fit drop within bin"),
                                   InvalidContractError("object 0 outside box"),
                                   InvalidContractError("below floor: " + "x" * 200),
                                   dict(success=False, failures=["no_lift"], error_reason="ignored")])
        ev.run_shard(self.args, self.items, "policy", worker)
        rows = ev._read(self.shard)
        self.assertEqual(rows[0]["error_reason"], "cannot fit drop within bin")
        self.assertEqual(len(rows[3]["error_reason"]), 160)
        self.assertNotIn("error_reason", rows[4])
        report = ev.merge_shards(self.args.out_dir)
        self.assertEqual(report["invalid_reasons"], {"cannot fit drop within bin": 2, "object 0 outside box": 1,
                                                     rows[3]["error_reason"]: 1})
        self.assertEqual(report["failure_counts"], {"InvalidContractError": 4, "no_lift": 1})
        for reason in ("unstable settle shift", "no assets fit the cabinet"):
            reply = bridge.WarmSimEpisodeHost._sealed_error(None, InvalidContractError(reason + " /tmp/mesh"), "denied")
            self.assertEqual((reply["error"], reply["error_type"]), ("invalid asset", "InvalidContractError"))
            with self.assertRaisesRegex(InvalidContractError, "^" + reason + "$"):
                bridge._raise_remote_error(reply)

    def test_policy_execution_errors_are_disjoint_from_physical_failures(self):
        outcomes = Mock(side_effect=[dict(success=False, termination="policy_error"),
                                     dict(success=False, failures=["no_lift"])])
        ev.run_shard(self.args, self.items[:2], "one", outcomes)
        stats = ev.merge_shards(self.args.out_dir)
        self.assertEqual((stats["scheduled"], stats["valid_physical"], stats["policy_failure"]), (2, 1, 1))

    def test_synthetic_collision_geometry_and_derived_target_identity(self):
        registry = catalog()
        asset = next(a for a in ev.schedule(registry, self.args) if a.is_rescaled)
        asset.metadata.update(urdf_root=str(self.root), urdf_relpath="fixture.urdf")
        path = self.root / "fixture.urdf"
        case = ev.FrozenCase("T1", "xhand", "train", 0, "cpu")
        compiler = ev.FrozenCompiler(case, asset, {asset.base_model_id: registry.get_asset(asset.base_model_id)})
        request = (TaskId.T1, "train", 0, ev.cap.TRACK, ExecutionMode.FROZEN_POLICY)
        with patch.dict(os.environ, AG_ASSET_ALLOWED_ROOT=str(self.root)):
            path.write_text("<broken")
            with self.assertRaises(ev.InvalidAsset):
                compiler.compile_episode(*request)
            path.write_text('<robot name="fixture"><link name="object"><collision><geometry>'
                            '<box size=".05 .04 .03"/></geometry></collision></link></robot>')
            scene = compiler.compile_episode(*request)
        self.assertEqual(scene.objects[0]["asset_id"], asset.asset_id)
        self.assertEqual(scene.objects[0]["bbox_extents_m"], (.05, .04, .03))

    def test_hard_deadline_disposes_worker(self):
        registry = catalog()
        self.args.timeout_s = .000001
        worker = ev.EpisodeWorker(self.args, {}, registry)
        try:
            with self.assertRaises(TimeoutError):
                worker(ev.schedule(registry, self.args)[0], "synthetic")
            self.assertIsNone(worker.process)
        finally:
            worker.close()


class FleetTests(unittest.TestCase):
    def test_parallel_rpc_uses_validation_targets_and_resume_skips_dispatch(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        argv = ["--task", "T3", "--engine", "isaac", "--out-dir", str(out), "--num-shards", "2",
                "--workers-per-shard", "2", "--remote-eval-cmd", "route", "--remote-seeds", "10", "11", "12", "13"]
        asset = ev.schedule(catalog(), options(out))[0]
        compiler = Mock()
        compiler.asset_registry.get_asset.return_value = asset
        target = dict(asset_id=asset.asset_id, bbox_extents_m=(.03, .04, .2), hidden_props=dict(mass_kg=.4))
        compiler.compile_episode.return_value = Mock(objects=[{}, target], target_indices=[1])
        barrier = threading.Barrier(4, timeout=10)

        def evaluate(case, files, **kwargs):
            self.assertTrue(case.validation and case.shared_entry)
            self.assertEqual(kwargs["args"].remote_eval_cmd, "route")
            barrier.wait()
            return dict(success=True, steps=case.seed)

        with patch.object(ev.wiring, "train_registry", return_value=catalog()), patch.object(
                ev.cap, "TrainCompiler", return_value=compiler) as factory, patch.object(
                ev.cap, "evaluate", side_effect=evaluate) as rpc, patch.object(fleet.subprocess, "call") as ssh:
            fleet.main(argv)
            ssh.assert_not_called()
            with redirect_stdout(io.StringIO()) as log:
                ev.main([*argv, "--shard-index", "0", "--resume"])
            self.assertEqual(json.loads(log.getvalue())["new_episodes"], 0)
            self.assertEqual(rpc.call_count, 4)
            self.assertTrue(factory.call_count >= 4)
            self.assertTrue(all(c.args[0].validation and c.args[0].focal_asset_id for c in factory.call_args_list))
            self.assertEqual(sorted(c.args[0].seed for c in rpc.call_args_list), [10, 11, 12, 13])
        report = ev.merge_shards(out)
        self.assertEqual(report["scope"], "cap_validation_seeds")
        self.assertEqual(report["aspect_bucket"]["elongated"]["successes"], 4)
        self.assertEqual(report["size_bucket"][">100mm"]["completed"], 4)
        self.assertGreater(report["elapsed_s"], 0)

    def test_t5_difficulty_tier_stratification_and_shard_geometry_fields(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = options(out, "--task", "T5", "--scope", "all_instances")
        group = next(f"g{i}" for i in range(100) if compute_cap_train_fold(f"g{i}") == 3)
        assets = [
            AssetEntry("std2", split_name="train", group_id=group, bbox_extents_m=(0.05, 0.04, 0.03), mass_kg=0.1,
                       metadata=dict(n_targets=2, min_target_z_m=0.03, min_target_extent_m=0.03,
                                     max_target_extent_m=0.05, min_target_max_extent_m=0.05)),
            AssetEntry("std3", split_name="train", group_id=group, bbox_extents_m=(0.04, 0.035, 0.020), mass_kg=0.1,
                       metadata=dict(n_targets=3, min_target_z_m=0.020, min_target_extent_m=0.020,
                                     max_target_extent_m=0.04, min_target_max_extent_m=0.035)),
            AssetEntry("flat2", split_name="train", group_id=group, bbox_extents_m=(0.06, 0.06, 0.015), mass_kg=0.1,
                       metadata=dict(n_targets=2, min_target_z_m=0.015, min_target_extent_m=0.015,
                                     max_target_extent_m=0.06, min_target_max_extent_m=0.06)),
            AssetEntry("micro2", split_name="train", group_id=group, bbox_extents_m=(0.03, 0.03, 0.025), mass_kg=0.05,
                       metadata=dict(n_targets=2, min_target_z_m=0.025, min_target_extent_m=0.025,
                                     max_target_extent_m=0.08, min_target_max_extent_m=0.030)),
            AssetEntry("four", split_name="train", group_id=group, bbox_extents_m=(0.06, 0.06, 0.06), mass_kg=0.2,
                       metadata=dict(n_targets=4, min_target_z_m=0.06, min_target_extent_m=0.06,
                                     max_target_extent_m=0.06, min_target_max_extent_m=0.06)),
        ]
        outcomes = {"std2": True, "std3": False, "flat2": False, "micro2": True, "four": False}
        ev.run_shard(args, assets, "frozen-t5", lambda asset, _: dict(success=outcomes[asset.asset_id]))
        rows = ev._read(out / "shards/shard_0000.jsonl")
        for row in rows:
            for field_name in ("n_targets", "min_target_z_m", "min_target_extent_m", "max_target_extent_m"):
                self.assertIn(field_name, row)
        report = ev.merge_shards(out)
        tiers = report["t5_difficulty_tier"]
        self.assertEqual(tiers[ev.T5_TIER_A]["successes"], 1)
        self.assertEqual(tiers[ev.T5_TIER_A]["completed"], 2)
        self.assertEqual(tiers[ev.T5_TIER_A]["wilson_ci95"], list(wilson_ci95(1, 2)))
        self.assertEqual(tiers[ev.T5_TIER_B]["successes"], 1)
        self.assertEqual(tiers[ev.T5_TIER_B]["completed"], 3)
        self.assertEqual(tiers[ev.T5_TIER_B]["wilson_ci95"], list(wilson_ci95(1, 3)))
        md = (out / "report.md").read_text()
        self.assertIn(ev.T5_TIER_A, md)
        self.assertIn(ev.T5_TIER_B, md)
        self.assertIn("t5_cardinality | n=2_h_ge_25mm", md)
        cardinality = report["t5_cardinality"]
        self.assertEqual([cardinality[f"n={n}"]["scheduled"] for n in range(2, 7)], [3, 1, 1, 0, 0])
        self.assertEqual(cardinality["n=2_h_ge_25mm"]["successes"], 2)
        self.assertEqual(cardinality["n=3_h_ge_25mm"]["scheduled"], 0)
        self.assertEqual(report["settled_height_bucket"]["h_ge_25mm"]["scheduled"], 3)
        self.assertEqual(report["settled_height_bucket"]["h_lt_25mm"]["scheduled"], 2)

    def test_remote_rejects_unauthorized_sealed_duplicate_seeds_and_zero_workers_before_dispatch(self):
        argv = ["--task", "T3", "--remote-eval-cmd", "route"]
        with patch.object(ev.cap, "snapshot") as snapshot:
            with self.assertRaises(BoundaryViolationError):
                ev.main([*argv, "--split", "sealed-test", "--policy-dir", "unused"])
            with self.assertRaises(ValueError):
                ev.main([*argv, "--split", "sealed-test", "--allow-sealed-test", "--policy-dir", "unused",
                         "--remote-seeds", "1"])
            for flags in (["--remote-seeds", "3", "3"], ["--workers-per-shard", "0"]):
                with self.assertRaises(ValueError):
                    ev.main([*argv, *flags])
            snapshot.assert_not_called()

    def test_dry_run_full_plan_and_single_device_probe(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hosts = root / "hosts"
        hosts.write_text("\n".join(f"node{i // 8}:{i % 8}" for i in range(40)))
        argv = ["--hosts-file", str(hosts), "--workers-per-gpu", "3", "--shared-tmp-root", str(root),
                "--policy-python", "/opt/policy/bin/python", "--dry-run"]
        with patch.object(fleet.subprocess, "call") as call, redirect_stdout(io.StringIO()) as output:
            fleet.main(argv)
            call.assert_not_called()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["num_shards"], 120)
        self.assertEqual([w["shard_index"] for w in plan["workers"]], list(range(120)))
        ssh = plan["workers"][7]["command"]
        self.assertEqual(ssh[:-2], ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o",
                                   "ClearAllForwardings=yes", "-o", "SendEnv=-*", "-o", "StrictHostKeyChecking=yes",
                                   "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", "-o",
                                   "ConnectTimeout=15", "--"])
        cmd = ssh[-1]
        self.assertNotIn("USER", cmd)
        for guard in ('uid="$(id -u)"', 'base=/var/tmp', 'base="$tmp"', 'root="$base/dg-gpu-cache-${uid}"',
                      '[ ! -L "$root" ]', '[ -d "$root" ]', '[ -O "$root" ]', 'mktemp -d', 'gpu-2/w-train-7'):
            self.assertIn(guard, cmd)
        with redirect_stdout(io.StringIO()) as port_output:
            fleet.main([*argv, "--cache-port-base", "18900", "--task", "T3", "--clutter-tier", "sparse"])
        workers = json.loads(port_output.getvalue())["workers"]
        for idx in (6, 7, 8):
            self.assertIn(f"gpu-2/w-{18900 + idx}", workers[idx]["command"][-1])
            self.assertIn("--clutter-tier sparse", workers[idx]["command"][-1])
        for key, name in (("OMNI_KIT_CACHE_ROOT", "kit"), ("CUDA_CACHE_PATH", "cuda"), ("XDG_CACHE_HOME", "xdg")):
            self.assertIn(f'{key}="$cache/{name}"', cmd)
        self.assertLess(cmd.index('mkdir -p "$cache/kit"'), cmd.index("exec "))
        self.assertIn("CUDA_VISIBLE_DEVICES=2", cmd)
        self.assertIn("DG_ISAAC_ACTIVE_GPU=2", cmd)
        self.assertIn("--shard-index 7 --num-shards 120", cmd)
        self.assertIn(f"TMPDIR={root}/run/runtime/0007", cmd)
        self.assertIn("overlay", cmd)
        subprocess.run(["sh", "-n", "-c", cmd], check=True)
        with redirect_stdout(io.StringIO()) as output:
            fleet.main([*argv, "--probe-multiworker"])
        probe = json.loads(output.getvalue())
        self.assertEqual(probe["num_shards"], 3)
        self.assertTrue(all("--limit 6" in w["command"][-1] for w in probe["workers"]))
        self.assertFalse((root / "run").exists())

    def test_duplicate_and_unsafe_slots_rejected(self):
        for slots in (["node:1", "node:1"], ["node;bad:0"], ["-o:1"]):
            with self.assertRaises(ValueError):
                fleet.main(["--dry-run", "--gpu-slots=" + ",".join(slots)])


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dg_assets import AssetRegistry
from dg_contracts import (
    ActionChunk,
    BoundaryViolationError,
    ExecutionMode,
    ObservationTrack,
    ReplayTokenError,
    StaleObservationError,
    TaskId,
    to_json_dict,
)
from dg_gateway import GatewaySession, McpJsonRpcServer
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector, verify_sentinel_invariance
from dg_records import AuditTrail
from dg_runner import EpisodeRunner, SubprocessPolicySandbox
from dg_sim import DeterministicCpuSimBackend
from dg_tasks import TaskCompiler

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_ROOTS = (
    str(REPO_ROOT / "packages/dg_contracts/src"),
    str(REPO_ROOT / "packages/dg_sdk/src"),
    str(REPO_ROOT / "packages/dg_primitives/src"),
    str(REPO_ROOT / "library/skills/src"),
    str(REPO_ROOT / "library/entries/src"),
)


class ExposureAndSandboxTests(unittest.TestCase):
    def setUp(self):
        self.reg = AssetRegistry().load_tier0_catalog()
        self.compiler = TaskCompiler(self.reg)

    def test_subprocess_sandbox_blocks_trusted_imports_and_repo_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            malicious_pkg = Path(tmp) / "entries"
            malicious_pkg.mkdir(parents=True)
            (malicious_pkg / "__init__.py").write_text("", encoding="utf-8")
            (malicious_pkg / "malicious.py").write_text(
                "from pathlib import Path\n"
                "from dg_sdk import PolicyClient\n"
                "def probe_trusted(client: PolicyClient):\n"
                "    import importlib\n"
                "    for mod in ('dg_judge', 'dg_sim', 'dg_assets', 'dg_records'):\n"
                "        try:\n"
                "            importlib.import_module(mod)\n"
                "        except ModuleNotFoundError:\n"
                "            continue\n"
                "        raise AssertionError(f'imported {mod}')\n"
                "    if Path('governance/boundaries.toml').exists():\n"
                "        raise AssertionError('repo cwd leaked')\n"
                "    return client.give_up('isolation_verified')\n",
                encoding="utf-8",
            )
            roots = (str(tmp), *PUBLIC_ROOTS[:3], str(REPO_ROOT / "library/skills/src"))
            runner = EpisodeRunner(
                self.compiler,
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
            )
            sandbox = SubprocessPolicySandbox(roots, "entries.malicious:probe_trusted", timeout_s=10.0)
            result = runner.run_episode(
                TaskId.T1,
                "tier0",
                0,
                ObservationTrack.G1,
                ExecutionMode.FROZEN_POLICY,
                sandbox=sandbox,
            )
            self.assertTrue(result.summary.terminated_early)
            self.assertEqual(result.summary.reason, "isolation_verified")
            self.assertFalse(result.verdict.success)

    def test_sentinel_invariance_and_track_leak_guards(self):
        scene_a = self.compiler.compile_episode(
            TaskId.T1, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
        )
        mutated_objects = []
        for idx, obj in enumerate(scene_a.objects):
            clone = dict(obj)
            clone["asset_id"] = f"sentinel_asset_{idx}"
            clone["family_id"] = f"sentinel_fam_{idx}"
            clone["split_name"] = "sealed-test"
            clone["hidden_props"] = {
                "mass_kg": 99.5,
                "friction": 0.01,
                "com_x_m": 0.42,
                "com_y_m": -0.31,
                "com_z_m": 0.19,
                "license_tier": "private_prior",
                "fixed": False,
            }
            mutated_objects.append(clone)
        scene_b = replace(scene_a, split_name="sealed-test", objects=tuple(mutated_objects))
        sim = DeterministicCpuSimBackend()
        snap_a = sim.cold_reset(scene_a)
        self.assertTrue(verify_sentinel_invariance(scene_a, scene_b, snap_a, seed=7))

        for track in (ObservationTrack.G0, ObservationTrack.G1, ObservationTrack.V_M, ObservationTrack.V_L):
            sc = self.compiler.compile_episode(
                TaskId.T1, "tier0", 0, track, ExecutionMode.FROZEN_POLICY
            )
            snap = sim.cold_reset(sc)
            proj = TrackProjector()
            proj.bind_episode(sc, seed=7)
            frame0 = proj.project(sc, snap, 0, sc.budget)
            frame1 = proj.project(sc, snap, 1, sc.budget)
            payload0 = json.dumps(to_json_dict(frame0))
            self.assertNotIn("mass_kg", payload0)
            self.assertNotIn("friction", payload0)
            self.assertNotIn("tier0_cube_01", payload0)
            self.assertNotIn("grp_tier0_cube", payload0)
            if track == ObservationTrack.G0:
                self.assertIsNotNone(frame0.objects[0].pose_world)
                self.assertIsNone(frame1.objects[0].pose_world)
            elif track in (ObservationTrack.V_M, ObservationTrack.V_L):
                self.assertTrue(all(o.pose_world is None and o.vertices_local_m is None for o in frame0.objects))
                if track == ObservationTrack.V_L:
                    self.assertTrue(all(s.target_mask_handle is None for s in frame0.sensors))

    def test_gateway_token_replay_staleness_and_mcp_eval_vs_dev(self):
        scene = self.compiler.compile_episode(
            TaskId.T1, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY
        )
        sim = DeterministicCpuSimBackend()
        sim.cold_reset(scene)
        proj = TrackProjector()
        spec = proj.bind_episode(scene, seed=0)
        audit = AuditTrail("camp", "sub", scene.episode_id)
        widths = [len(e.joint_names) for e in scene.embodiments]

        def read_obs(seq, rem):
            return proj.project(scene, sim.get_state(), seq, rem)

        def apply_act(chunk, steps):
            from dg_contracts import ActionReceipt

            for row in chunk.targets_rad:
                offset = 0
                targets = []
                for w in widths:
                    targets.append(row[offset : offset + w])
                    offset += w
                snap = sim.step(tuple(targets), steps if len(chunk.targets_rad) == 1 else 1)
            return ActionReceipt(chunk.action_id, True, snap.tick, "accepted")

        session = GatewaySession(spec, "ep-token-1", read_obs, apply_act, lambda r: None, hz=scene.hz)
        mcp_eval = McpJsonRpcServer(session, is_dev=False)
        tools_res = mcp_eval.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, token="ep-token-1")
        tool_names = [t["name"] for t in tools_res["result"]["tools"]]
        self.assertEqual(tool_names, ["task.describe", "observation.read", "action.submit", "episode.give_up"])

        dev_res = mcp_eval.handle(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "dev.reset", "arguments": {}}},
            token="ep-token-1",
        )
        self.assertEqual(dev_res["error"]["code"], -32003)

        bad_tok = mcp_eval.handle(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "observation.read", "arguments": {}}},
            token="wrong-token",
        )
        self.assertEqual(bad_tok["error"]["code"], -32001)

        obs0 = session.read_observation()
        obs0_again = session.read_observation()
        self.assertEqual(obs0.obs_seq, obs0_again.obs_seq)
        self.assertEqual(obs0.sim_time_s, obs0_again.sim_time_s)

        q0 = scene.initial_robot_q[0]
        chunk_stale = ActionChunk("a_stale", 5, (q0,), 0.1, ("right",), spec.joint_names)
        with self.assertRaises(StaleObservationError):
            session.submit_action(chunk_stale)

        chunk_ok = ActionChunk("a0", obs0.obs_seq, (q0,), 0.1, ("right",), spec.joint_names)
        r1 = session.submit_action(chunk_ok)
        r2 = session.submit_action(chunk_ok)
        self.assertEqual(r1, r2)

        chunk_mutated = ActionChunk("a0", obs0.obs_seq, (tuple(v + 0.01 for v in q0),), 0.1, ("right",), spec.joint_names)
        with self.assertRaises(BoundaryViolationError):
            session.submit_action(chunk_mutated)

        session.revoke()
        with self.assertRaises(ReplayTokenError):
            session.read_observation()

        dev_session = GatewaySession(spec, "dev-tok", read_obs, apply_act, lambda r: None, hz=scene.hz)
        mcp_dev = McpJsonRpcServer(dev_session, is_dev=True, dev_tools={"dev.reset": lambda: {"reset": True}})
        ok_dev = mcp_dev.handle(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "dev.reset", "arguments": {}}},
            token="dev-tok",
        )
        self.assertEqual(ok_dev["result"]["structuredContent"], {"reset": True})
        self.assertIsNotNone(audit)

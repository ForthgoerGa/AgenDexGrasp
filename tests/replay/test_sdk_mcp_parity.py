import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from dg_assets import AssetRegistry
from dg_contracts import (
    ActionChunk,
    ActionReceipt,
    BoundaryViolationError,
    EpisodeVerdictSummary,
    ExecutionMode,
    GatewayEndpoint,
    ObservationFrame,
    ObservationTrack,
    TaskId,
    TaskPublicSpec,
    action_receipt_from_dict,
    observation_from_dict,
    task_spec_from_dict,
    to_json_dict,
    verdict_summary_from_dict,
)
from dg_gateway import GatewaySession, McpJsonRpcServer
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector
from dg_records import TrustedEpisodeRecord
from dg_runner import EpisodeRunner, SubprocessPolicySandbox
from dg_sdk import PolicyClient
from dg_sim import DeterministicCpuSimBackend, compute_palm_pose
from dg_tasks import TaskCompiler
from entries import (
    run_episode as run_t1_entry,
    run_t3_clutter as run_t3_entry,
    run_t5_multi as run_t5_entry,
    run_t6_bimanual as run_t6_entry,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_ROOTS = (
    str(REPO_ROOT / "packages/dg_contracts/src"),
    str(REPO_ROOT / "packages/dg_sdk/src"),
    str(REPO_ROOT / "packages/dg_primitives/src"),
    str(REPO_ROOT / "library/skills/src"),
    str(REPO_ROOT / "library/entries/src"),
)


class _FaultInjectingCompiler:
    def __init__(self, inner: TaskCompiler, fault: str) -> None:
        self._inner = inner
        self._fault = fault

    def compile_episode(self, task_id, split_name, seed, track, mode):
        scene = self._inner.compile_episode(task_id, split_name, seed, track, mode)
        meta = dict(scene.task_metadata)
        meta["fault_injection"] = {self._fault: True}
        return replace(scene, task_metadata=meta)


class _McpEndpointAdapter(GatewayEndpoint):
    def __init__(self, server: McpJsonRpcServer, token: str) -> None:
        self._server = server
        self._token = token
        self._req_id = 0

    def _call(self, tool_name: str, arguments: dict) -> dict:
        self._req_id += 1
        resp = self._server.handle(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            },
            token=self._token,
        )
        if "error" in resp:
            raise BoundaryViolationError(resp["error"]["message"])
        return resp["result"]["structuredContent"]

    def describe_task(self) -> TaskPublicSpec:
        return task_spec_from_dict(self._call("task.describe", {}))

    def read_observation(self) -> ObservationFrame:
        return observation_from_dict(self._call("observation.read", {}))

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        return action_receipt_from_dict(self._call("action.submit", {"chunk": to_json_dict(chunk)}))

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        return verdict_summary_from_dict(self._call("episode.give_up", {"reason": reason}))


class SdkMcpParityTests(unittest.TestCase):
    def setUp(self):
        self.reg = AssetRegistry().load_tier0_catalog()
        self.compiler = TaskCompiler(self.reg)

    def test_cpu_palm_fixture_impact_reaches_offline_judge(self):
        scene = self.compiler.compile_episode(TaskId.T1, "tier0", 0, ObservationTrack.G1, ExecutionMode.FROZEN_POLICY)
        emb = scene.embodiments[0]
        palm = compute_palm_pose(emb.base_pose_world, scene.initial_robot_q[0][:emb.arm_dof])
        scene.task_metadata["confined_fixtures"] = [
            dict(name="wall", center_m=palm.xyz_m, size_m=[.02, .04, .04]),
        ]
        backend = DeterministicCpuSimBackend()
        backend.cold_reset(scene)
        backend.step(scene.initial_robot_q, 2)
        record = backend.export_record(scene, (), (), "done")
        verdict = EpisodeJudge().evaluate(record)
        self.assertEqual(verdict.failed_checks, ("empty_hold",))
        self.assertAlmostEqual(verdict.metrics["peak_robot_force_n"], 100.)
        self.assertAlmostEqual(verdict.metrics["sustained_robot_force_n"], 100.)
        self.assertAlmostEqual(verdict.metrics["peak_hand_impact_n"], 100.)
        self.assertAlmostEqual(verdict.metrics["peak_hand_crush_n"], 100.)
        self.assertAlmostEqual(verdict.metrics["peak_hand_impact_impulse_ns"], 200. / scene.hz)
        self.assertIs(verdict.metrics["arm_contact_supported"], False)
        self.assertIs(verdict.metrics["robot_table_contact_supported"], False)
        self.assertNotIn("peak_arm_contact_n", verdict.metrics)
        self.assertNotIn("peak_table_contact_n", verdict.metrics)

    def test_end_to_end_t1_t3_t5_t6_sandbox_and_offline_parity(self):
        judge = EpisodeJudge()
        runner = EpisodeRunner(
            self.compiler,
            DeterministicCpuSimBackend(),
            TrackProjector(),
            judge,
            GatewaySession,
        )
        cases = (
            (TaskId.T1, "entries.t1_general:run_episode", ObservationTrack.G1, 0),
            (TaskId.T1, "entries.t1_general:run_episode", ObservationTrack.G1, 1),
            (TaskId.T1, "entries.t1_general:run_episode", ObservationTrack.G0, 0),
            (TaskId.T3, "entries.t3_clutter:run_episode", ObservationTrack.G1, 0),
            (TaskId.T3, "entries.t3_clutter:run_episode", ObservationTrack.G1, 1),
            (TaskId.T3, "entries.t3_clutter:run_episode", ObservationTrack.G0, 0),
            (TaskId.T5, "entries.t5_multi:run_episode", ObservationTrack.G1, 0),
            (TaskId.T5, "entries.t5_multi:run_episode", ObservationTrack.G1, 1),
            (TaskId.T5, "entries.t5_multi:run_episode", ObservationTrack.G0, 0),
            (TaskId.T6, "entries.t6_bimanual:run_episode", ObservationTrack.G1, 0),
            (TaskId.T6, "entries.t6_bimanual:run_episode", ObservationTrack.G1, 1),
            (TaskId.T6, "entries.t6_bimanual:run_episode", ObservationTrack.G0, 0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for task_id, entrypoint, track, seed in cases:
                with self.subTest(task=task_id.value, track=track.value, seed=seed):
                    bundle_dir = Path(tmp) / f"{task_id.value}_{track.value}_{seed}"
                    sandbox = SubprocessPolicySandbox(PUBLIC_ROOTS, entrypoint, timeout_s=15.0)
                    result = runner.run_episode(
                        task_id,
                        "tier0",
                        seed,
                        track,
                        ExecutionMode.FROZEN_POLICY,
                        sandbox=sandbox,
                        bundle_dir=bundle_dir,
                    )
                    self.assertTrue(result.verdict.success, f"{task_id} {track} seed={seed}: {result.verdict}")
                    self.assertGreater(result.verdict.metrics["min_lift_m"], 0.10)
                    self.assertGreater(result.verdict.metrics["min_clearance_m"], 0.10)
                    self.assertLessEqual(result.verdict.metrics["max_penetration_m"], 0.002)
                    reloaded = TrustedEpisodeRecord.load_bundle(bundle_dir)
                    self.assertEqual(judge.evaluate(reloaded), result.verdict)

    def test_fault_injected_t1_hold_failures_and_penetration_telemetry(self):
        expected = {
            "drop_on_hold": "lost_contact",
            "table_prop_only": "no_lift",
            "penetration_spike": None,
        }
        for fault, reason in expected.items():
            with self.subTest(fault=fault):
                runner = EpisodeRunner(
                    _FaultInjectingCompiler(self.compiler, fault),
                    DeterministicCpuSimBackend(),
                    TrackProjector(),
                    EpisodeJudge(),
                    GatewaySession,
                )
                sandbox = SubprocessPolicySandbox(
                    PUBLIC_ROOTS, "entries.t1_general:run_episode", timeout_s=10.0
                )
                result = runner.run_episode(
                    TaskId.T1,
                    "tier0",
                    0,
                    ObservationTrack.G1,
                    ExecutionMode.FROZEN_POLICY,
                    sandbox=sandbox,
                )
                if reason is None:
                    self.assertTrue(result.verdict.success, result.verdict)
                    self.assertGreater(result.verdict.metrics["max_penetration_m"], .002)
                else:
                    self.assertFalse(result.verdict.success)
                    self.assertIn(reason, result.verdict.failed_checks)

    def test_sdk_and_mcp_jsonrpc_produce_identical_trajectories_and_verdicts(self):
        parity_entries = (
            (TaskId.T1, run_t1_entry, 0),
            (TaskId.T1, run_t1_entry, 1),
            (TaskId.T3, run_t3_entry, 0),
            (TaskId.T5, run_t5_entry, 0),
            (TaskId.T6, run_t6_entry, 0),
        )
        for task_id, entry_fn, seed in parity_entries:
            with self.subTest(task=task_id.value, seed=seed):
                sdk_runner = EpisodeRunner(
                    self.compiler,
                    DeterministicCpuSimBackend(),
                    TrackProjector(),
                    EpisodeJudge(),
                    GatewaySession,
                )
                sdk_res = sdk_runner.run_episode(
                    task_id,
                    "tier0",
                    seed,
                    ObservationTrack.G1,
                    ExecutionMode.FROZEN_POLICY,
                    policy_fn=lambda session, fn=entry_fn: fn(PolicyClient(session)),
                )

                mcp_token = f"fixed-parity-token-{task_id.value}-{seed}"

                def mcp_gateway_factory(*, task_spec, token, read_obs_fn, apply_action_fn, terminate_fn, hz):
                    return GatewaySession(
                        task_spec,
                        mcp_token,
                        read_obs_fn,
                        apply_action_fn,
                        terminate_fn,
                        hz=hz,
                    )

                mcp_runner = EpisodeRunner(
                    self.compiler,
                    DeterministicCpuSimBackend(),
                    TrackProjector(),
                    EpisodeJudge(),
                    mcp_gateway_factory,
                )
                mcp_res = mcp_runner.run_episode(
                    task_id,
                    "tier0",
                    seed,
                    ObservationTrack.G1,
                    ExecutionMode.FROZEN_POLICY,
                    policy_fn=lambda session, fn=entry_fn, tok=mcp_token: fn(
                        PolicyClient(_McpEndpointAdapter(McpJsonRpcServer(session, is_dev=False), tok))
                    ),
                )

                self.assertTrue(sdk_res.verdict.success, f"{task_id} seed={seed}: {sdk_res.verdict}")
                self.assertEqual(sdk_res.summary, mcp_res.summary)
                self.assertEqual(sdk_res.verdict, mcp_res.verdict)
                self.assertTrue(np.array_equal(sdk_res.record.q, mcp_res.record.q))
                self.assertTrue(np.array_equal(sdk_res.record.object_poses, mcp_res.record.object_poses))
                self.assertTrue(np.array_equal(sdk_res.record.link_forces_n, mcp_res.record.link_forces_n))

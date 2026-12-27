import ast
import ctypes
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from dg_contracts import (
    ActionChunk, BoundaryViolationError, BudgetExceededError, EmbodimentPublicSpec, EpisodeVerdictSummary,
    ExecutionBudget, ExecutionMode, ObservationFrame, ObservationTrack, Pose7D, TaskId,
    TaskPublicSpec, to_json_dict,
)
from dg_records import (
    AuditTrail, CompiledSceneSpec, JudgeVerdict, SimStateSnapshot, TrustedEpisodeRecord,
)
from dg_records import (
    IsolationReport, IsolationTier, MeteringProvenance, TokenUsageRecord,
    load_cost_record, verify_bundle_manifest,
)
import dg_runner
from dg_runner._launcher import _Program, _seccomp
from dg_runner.adapters import _rss_bytes
from dg_runner.isolation import RunningPolicy, _runtime_paths, launch_policy
from dg_runner import (
    AgentPolicySandbox, AgentSandboxConfig, AgyAgentAdapter, ClaudeAgentAdapter, CodexAgentAdapter,
    EpisodeMeter, EpisodeRunner, IsolationConfig, ProxyConfig, SubprocessPolicySandbox, TrustedLlmProxy,
    build_bwrap_argv, probe_isolation_capabilities, select_isolation_plan,
)


ROOT = Path(__file__).resolve().parents[3]
ARGS = (TaskId.T6, "dev", 42, ObservationTrack.G0, ExecutionMode.FROZEN_POLICY)
POSE = Pose7D((0.3, 0., 0.04), (1., 0., 0., 0.))
BUDGET = ExecutionBudget(20, 8, 5.)
LIMITS = ((-1., 1.),) * 3


class Compiler:
    def compile_episode(self, task_id, split_name, seed, track, mode):
        arms = tuple(EmbodimentPublicSpec(side, side, POSE, names, LIMITS[:len(names)],
                                           "palm", (), len(names), 0)
                     for side, names in (("left", ("a",)), ("right", ("b", "c"))))
        return CompiledSceneSpec("episode", task_id, track, mode, split_name, "digest", "seed",
                                 10., 0.1, 20, 0., arms, ("x", "y"), ((0.,), (0., 0.)),
                                 ({},), (0,), (), (), BUDGET)


class Projector:
    def bind_episode(self, scene, seed):
        return TaskPublicSpec(scene.task_id, "public", ("target",), (), (), ("left", "right"),
                              ("a", "b", "c"), LIMITS, 10., scene.track, scene.mode, BUDGET,
                              scene.embodiments)

    def project(self, scene, snapshot, obs_seq, remaining_budget):
        return ObservationFrame(obs_seq, snapshot.sim_time_s, scene.track, "sim", True,
                                {}, (), (), (), remaining_budget)


class Sim:
    def cold_reset(self, scene):
        self.calls = []
        self.state = SimStateSnapshot(0, 0., scene.initial_robot_q, (), (), (POSE,), (), ())
        return self.state

    def step(self, target_q, steps):
        self.calls.append((target_q, steps))
        tick = self.state.tick + steps
        self.state = replace(self.state, tick=tick, sim_time_s=tick / 10, q_robots=target_q)
        return self.state

    def get_state(self):
        return self.state

    def export_record(self, scene, observations_sent, actions_applied, termination_reason, events=()):
        n = self.state.tick + 1
        return TrustedEpisodeRecord(
            scene.episode_id, scene.task_id, scene.track, scene.mode, scene.split_name,
            scene.split_digest, scene.seed_commitment, ("obj",), ("family",), ("left", "right"),
            scene.embodiment_urdf_sha256s, (0,), (), (), 0., 10., 0.1,
            np.zeros((n, 2, 2)), np.tile(POSE.to_tuple(), (n, 1, 1)), np.zeros((n, 0, 3)), (),
            (np.zeros((1, 3)),), np.array([POSE.to_tuple()]), observations_sent, actions_applied,
            termination_reason, events=events,
        )


class Judge:
    def __init__(self):
        self.seen = []

    def evaluate(self, record):
        self.seen.append(record)
        return JudgeVerdict(False, "no_contact", ("no_contact",), {"frames": len(record.q)})


class Gateway:
    def __init__(self, task_spec, token, read_obs_fn, apply_action_fn, terminate_fn, hz):
        self.spec = task_spec
        self.token = token
        self.read = read_obs_fn
        self.apply = apply_action_fn
        self.terminate = terminate_fn
        self.hz = hz
        self.obs = []
        self.actions = []
        self.reason = "completed"
        self.tokens = []

    def record_token_usage(self, tokens):
        self.tokens.append(tokens)

    def describe_task(self):
        return self.spec

    def read_observation(self):
        frame = self.read(len(self.actions), self.spec.budget)
        self.obs.append(to_json_dict(frame))
        return frame

    def submit_action(self, chunk):
        if chunk.obs_seq != len(self.actions):
            raise BoundaryViolationError("bad sequence")
        self.actions.append(to_json_dict(chunk))
        return self.apply(chunk, max(1, round(chunk.duration_s * self.hz)))

    def give_up(self, reason):
        self.reason = reason
        self.terminate(reason)
        self.revoke()
        return EpisodeVerdictSummary("public", TaskId.T6, False, reason, True, 0)

    def revoke(self):
        self.token = None

    def export_audit(self):
        return tuple(self.obs), tuple(self.actions), self.reason


def policy(client):
    frame = client.read_observation()
    client.submit_action(ActionChunk("a", frame.obs_seq, ((0., 1., 0.), (1., 0., 1.)), 0.2,
                                     ("left", "right")))
    client.submit_action(ActionChunk("b", 1, ((1., 1., 1.),), 0.3, ("left", "right")))
    return EpisodeVerdictSummary("public", TaskId.T6, True, "pending", False, 5)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.sim = Sim()
        self.judge = Judge()
        self.runner = EpisodeRunner(Compiler(), self.sim, Projector(), self.judge, self.make_gateway)

    def make_gateway(self, **kwargs):
        self.gateway = Gateway(**kwargs)
        return self.gateway

    def sandbox(self, source, timeout=4.):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        entries = Path(tmp.name) / "entries"
        entries.mkdir()
        (entries / "__init__.py").touch()
        (entries / "fixture.py").write_text(source)
        roots = [ROOT / "packages/dg_contracts/src", ROOT / "packages/dg_sdk/src", tmp.name]
        return SubprocessPolicySandbox(roots, "entries.fixture:run", timeout_s=timeout)

    def test_lifecycle_and_offline_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.runner.run_episode(*ARGS, policy_fn=policy, bundle_dir=directory)
        self.assertIsNone(self.gateway.token)
        self.assertEqual(self.sim.calls, [(((0.,), (1., 0.)), 1), (((1.,), (0., 1.)), 1),
                                          (((1.,), (1., 1.)), 3)])
        self.assertEqual(result.cost_record.sim_steps, 5)
        self.assertTrue(result.summary.success)
        self.assertFalse(result.verdict.success)
        self.assertEqual(len(self.judge.seen), 2)
        self.assertIsNot(self.judge.seen[0], self.judge.seen[1])
        self.assertEqual(len(result.record.observations_sent), 1)
        self.assertEqual(len(result.record.actions_applied), 2)
        self.assertEqual([e.kind for e in result.record.events],
                         ["lifecycle", "reset", "observation", "action", "action", "termination"])
        self.assertTrue(AuditTrail.verify_chain(self.judge.seen[1].events))

    def test_sim_termination_interrupts_chunk(self):
        class EarlyStop(Sim):
            def step(self, target_q, steps):
                self.state = replace(super().step(target_q, steps), terminated=True, termination_reason="stop")
                return self.state

        def short_policy(client):
            receipt = client.submit_action(ActionChunk("a", 0, ((0., 0., 0.),) * 4, 0.4,
                                                       ("left", "right")))
            self.assertIsNone(client.token)
            return EpisodeVerdictSummary("public", TaskId.T6, False, receipt.reason, True, receipt.applied_tick)

        runner = EpisodeRunner(Compiler(), EarlyStop(), Projector(), Judge(), self.make_gateway)
        result = runner.run_episode(*ARGS, policy_fn=short_policy)
        self.assertEqual(result.record.termination_reason, "stop")
        self.assertEqual(result.cost_record.sim_steps, 1)

    def test_parity_mismatch(self):
        class ChangingJudge(Judge):
            def evaluate(self, record):
                return replace(super().evaluate(record), metrics={"calls": len(self.seen)})

        runner = EpisodeRunner(Compiler(), self.sim, Projector(), ChangingJudge(), self.make_gateway)
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "parity"):
            runner.run_episode(*ARGS, policy_fn=policy, bundle_dir=directory)

    def test_revoke_on_policy_error(self):
        def fail(client):
            raise RuntimeError("failed policy")
        with self.assertRaisesRegex(RuntimeError, "failed policy"):
            self.runner.run_episode(*ARGS, policy_fn=fail)
        self.assertIsNone(self.gateway.token)

    def test_failure_reason_is_preserved_in_summary_record_and_validity(self):
        for error, reason in ((BudgetExceededError(""), "token_budget_exhausted"),
                              (BudgetExceededError("tool_limit"), "tool_limit"),
                              (TimeoutError(), "timeout"), (MemoryError(), "memory_exceeded")):
            def fail(session):
                raise error

            with self.subTest(reason=reason):
                result = self.runner.run_episode(*ARGS, policy_fn=fail, raise_on_policy_error=False)
                self.assertEqual(result.summary.reason, reason)
                self.assertEqual(result.record.termination_reason, reason)
                self.assertEqual(result.validity.reason, reason)
                self.assertEqual(result.record.events[-1].payload["reason"], reason)

    def test_sim_tick_and_audit_chain_are_serialized_for_concurrent_events(self):
        active = threading.Lock()
        original = self.sim.get_state

        def get_state():
            if not active.acquire(blocking=False):
                raise AssertionError("concurrent state read")
            try:
                time.sleep(.002)
                return original()
            finally:
                active.release()

        class Concurrent:
            def run(self, session, *, max_wall_s, audit_sink):
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(lambda n: audit_sink("agent_behavior", {"n": n}), range(20)))
                return session.give_up("done")

        with patch.object(self.sim, "get_state", get_state):
            result = self.runner.run_episode(*ARGS, sandbox=Concurrent())
        self.assertEqual(len(result.record.events), 24)
        self.assertTrue(AuditTrail.verify_chain(result.record.events))

    def test_subprocess_wire_and_public_imports(self):
        worker = self.sandbox("""
import os
from dg_contracts import ActionChunk, BoundaryViolationError

def run(client):
    assert not os.listdir(".")
    assert "HOME" not in os.environ
    try:
        import dg_judge
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("judge visible")
    try:
        import dg_sim
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("sim visible")
    try:
        import dg_records
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("records visible")
    spec = client.describe_task()
    obs = client.read_observation()
    try:
        client.submit_action(ActionChunk("bad", 10, ((0., 0., 0.),), 0.1, spec.robot_names))
    except BoundaryViolationError as exc:
        assert "bad sequence" in str(exc)
    else:
        raise AssertionError("expected gateway error")
    receipt = client.submit_action(ActionChunk("a", obs.obs_seq, ((1., 0., 1.),), 0.2, spec.robot_names))
    assert receipt.applied_tick == 2
    return client.give_up("fixture complete")
""")
        result = self.runner.run_episode(*ARGS, sandbox=worker)
        self.assertEqual(result.record.termination_reason, "fixture complete")
        self.assertEqual(result.cost_record.sim_steps, 2)
        self.assertIsNone(self.gateway.token)

    def test_subprocess_failure(self):
        worker = self.sandbox('def run(client): raise ValueError("fixture failure")')
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            self.runner.run_episode(*ARGS, sandbox=worker)
        self.assertIsNone(self.gateway.token)

    def test_subprocess_timeout(self):
        worker = self.sandbox("import time\ndef run(client): time.sleep(10)", 0.3)
        with self.assertRaises(TimeoutError):
            self.runner.run_episode(*ARGS, sandbox=worker)
        self.assertIsNone(self.gateway.token)

    def test_subprocess_rejects_trusted_root_and_engine_imports(self):
        with self.assertRaises(BoundaryViolationError):
            SubprocessPolicySandbox([ROOT / "trusted/dg_judge/src"], "entries.t1_general:run_episode")
        worker = self.sandbox(
            "def run(client):\n"
            "    import importlib.util\n"
            "    for mod in ('omni', 'pxr', 'dg_judge', 'trusted', 'mujoco', 'newton', 'mujoco_warp',"
            " 'checks', 'governance', 'tests'):\n"
            "        try:\n"
            "            importlib.util.find_spec(mod)\n"
            "        except ModuleNotFoundError:\n"
            "            continue\n"
            "        raise AssertionError(f'unblocked {mod}')\n"
            "    return client.give_up('blocked_verified')\n"
        )
        result = self.runner.run_episode(*ARGS, sandbox=worker)
        self.assertEqual(result.summary.reason, "blocked_verified")

    def test_subprocess_preserves_single_tool_call_budget(self):
        class OneCallGateway(Gateway):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.describe_calls = 0

            def describe_task(self):
                self.describe_calls += 1
                if self.describe_calls > 1:
                    raise BoundaryViolationError("tool call limit")
                return super().describe_task()

        gateways = []

        def make_one_call_gateway(**kwargs):
            gw = OneCallGateway(**kwargs)
            gateways.append(gw)
            return gw

        runner = EpisodeRunner(Compiler(), self.sim, Projector(), Judge(), make_one_call_gateway)
        worker = self.sandbox(
            "def run(client):\n"
            "    _ = client.describe_task()\n"
            "    return client.give_up('single_call_ok')\n"
        )
        result = runner.run_episode(*ARGS, sandbox=worker)
        self.assertEqual(result.summary.reason, "single_call_ok")
        self.assertEqual(gateways[0].describe_calls, 1)

    def test_failure_is_signed_exported_and_reraised_after_judgment(self):
        key = b"a" * 32
        runner = EpisodeRunner(Compiler(), self.sim, Projector(), self.judge, self.make_gateway, signing_key=key)
        error = RuntimeError("policy crash")

        def fail(session):
            session.read_observation()
            raise error

        for propagate in (True, False):
            with self.subTest(propagate=propagate), tempfile.TemporaryDirectory() as directory:
                if propagate:
                    with self.assertRaises(RuntimeError) as raised:
                        runner.run_episode(*ARGS, policy_fn=fail, bundle_dir=directory)
                    self.assertIs(raised.exception, error)
                else:
                    result = runner.run_episode(*ARGS, policy_fn=fail, bundle_dir=directory, raise_on_policy_error=False)
                    self.assertFalse(result.validity.valid)
                    self.assertEqual(result.attempt_id, load_cost_record(directory).attempt_id)
                    self.assertFalse(result.summary.success)
                self.assertIsNone(self.gateway.token)
                self.assertTrue(verify_bundle_manifest(directory, signing_key=key))
                self.assertFalse(verify_bundle_manifest(directory, signing_key=b"b" * 32))
                record = TrustedEpisodeRecord.load_bundle(directory)
                self.assertEqual([event.kind for event in record.events],
                                 ["lifecycle", "reset", "observation", "sandbox_violation", "termination"])
                self.assertEqual(record.events[0].payload["attempt_id"], load_cost_record(directory).attempt_id)
                self.assertTrue(AuditTrail.verify_chain(record.events))
        self.assertEqual(len(self.judge.seen), 4)
        self.assertNotEqual(self.judge.seen[0].events[0].payload, self.judge.seen[2].events[0].payload)

    def test_five_budget_limits_audit_sink_and_denials(self):
        class LimitedCompiler(Compiler):
            def compile_episode(self, *args):
                return replace(super().compile_episode(*args), max_steps=9, budget=ExecutionBudget(15, 6, 4., 100, 3))

        class LimitedProjector(Projector):
            def bind_episode(self, scene, seed):
                return replace(super().bind_episode(scene, seed), budget=ExecutionBudget(20, 5, 2., 30, 0))

        class AuditedGateway(Gateway):
            def __init__(self, *, audit_sink, **kwargs):
                super().__init__(**kwargs)
                audit_sink("tool_denied", {"tool": "invalid"})

            def tool_call_counts(self):
                return {"total": 3, "denied": 1}

        def limited(session):
            self.assertEqual(session.spec.budget, ExecutionBudget(9, 5, 2., 30, 3))
            return session.give_up("done")

        runner = EpisodeRunner(LimitedCompiler(), self.sim, LimitedProjector(), Judge(), AuditedGateway)
        result = runner.run_episode(*ARGS, policy_fn=limited)
        self.assertEqual(result.record.events[2].kind, "tool_denied")
        self.assertEqual((result.cost_record.tool_calls_total, result.cost_record.tool_calls_denied), (3, 1))

    def test_landlock_worker_denies_private_file_and_udp_and_bounds_diagnostics(self):
        report = probe_isolation_capabilities()
        self.assertTrue(report.capabilities["landlock_canary"])
        self.assertTrue(report.seccomp_enabled)
        report = replace(report, tier=IsolationTier.LANDLOCK_RESTRICTED, network_isolated=False, pid_isolated=False)
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "private"
            secret.write_text("private")
            worker = self.sandbox(f"""
import os, socket, sys
def run(client):
    sys.stderr.write('a' * 10000 + 'tail')
    for operation in [lambda: open({str(secret)!r}), lambda: open('/proc/1/status'),
                      lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM),
                      lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM),
                      lambda: socket.create_connection(('127.0.0.1', 9))]:
        try:
            operation()
        except PermissionError:
            continue
        raise AssertionError('missing restriction')
    return client.give_up("confined")
""")
            with patch("dg_runner.sandbox.probe_isolation_capabilities", return_value=report):
                result = self.runner.run_episode(*ARGS, sandbox=worker)
            self.assertEqual(result.summary.reason, "confined")
            self.assertEqual(len(worker.last_stderr_tail), 4096)
            self.assertTrue(worker.last_stderr_tail.endswith("tail"))

    def test_worker_uses_peek_budget_without_describing_task(self):
        class Session:
            def peek_budget(self):
                return BUDGET

            def describe_task(self):
                raise AssertionError("unexpected describe")

            def give_up(self, reason):
                return EpisodeVerdictSummary("public", TaskId.T6, False, reason, True, 0)

        worker = self.sandbox('def run(client): return client.give_up("done")')
        self.assertEqual(worker.run(Session()).reason, "done")


class IsolationTests(unittest.TestCase):
    def test_exports_match_stub(self):
        tree = ast.parse(Path(dg_runner.__file__).with_name("public.pyi").read_text())
        names = {item.name for item in tree.body if isinstance(item, (ast.ClassDef, ast.FunctionDef))}
        self.assertEqual(names, set(dg_runner.__all__))
        for name in names:
            self.assertTrue(hasattr(dg_runner, name))

    def test_refusal_and_explicit_development_only_degradation(self):
        report = IsolationReport(IsolationTier.DEV_DEGRADED, False, False, False, False, False, 0, False)
        config = IsolationConfig(allow_degraded_dev=True)
        with self.assertRaises(BoundaryViolationError):
            select_isolation_plan(config, report)
        with self.assertRaises(BoundaryViolationError):
            select_isolation_plan(IsolationConfig(), report, is_eval=False)
        self.assertEqual(select_isolation_plan(config, report, is_eval=False), report)
        restricted = replace(report, tier=IsolationTier.LANDLOCK_RESTRICTED, fs_confined=True,
                             os_enforced=True, seccomp_enabled=True, landlock_abi=8)
        for stricter in (IsolationConfig(require_network_isolation=True),
                         IsolationConfig(min_tier=IsolationTier.NAMESPACE_STRICT)):
            with self.assertRaises(BoundaryViolationError):
                select_isolation_plan(stricter, restricted)

    def test_compiled_seccomp_filter_denies_privileged_calls_and_allows_session_changes(self):
        denied = set()

        class Filter:
            def prctl(self, option, mode, pointer, arg4, arg5):
                program = ctypes.cast(pointer, ctypes.POINTER(_Program)).contents
                instructions = program.filter[:program.length]
                for branch, result in zip(instructions, instructions[1:]):
                    if (branch.code, branch.jt, branch.jf) == (0x15, 0, 1) and result.k == 0x50001:
                        denied.add(branch.k)
                return 0

        _seccomp(Filter(), False)
        self.assertTrue({155, 161, 176, 298, 304, 320, 438} <= denied)
        self.assertFalse({109, 112} & denied)

    def test_host_session_cleanup_does_not_wait_for_inherited_stderr(self):
        report = replace(probe_isolation_capabilities(), tier=IsolationTier.LANDLOCK_RESTRICTED,
                         pid_isolated=False, network_isolated=False)
        command = [sys.executable, "-I", "-B", "-c",
                   "import subprocess,sys; subprocess.Popen([sys.executable,'-I','-B','-c','import sys; sys.stdin.read()'],"
                   "start_new_session=True,stdout=subprocess.DEVNULL); sys.stderr.write('done')"]
        with tempfile.TemporaryDirectory() as directory:
            with launch_policy(command, Path(directory), {}, _runtime_paths(sys.executable), [directory],
                               IsolationConfig(), report) as child:
                self.assertEqual(child.proc.wait(timeout=3), 0)
                started = time.monotonic()
                timer = threading.Timer(2, child.proc.stdin.close)
                timer.start()
            timer.cancel()
            timer.join()
            self.assertLess(time.monotonic() - started, 1)
            self.assertTrue(child.stderr_tail.endswith("done"))

    def test_seccomp_allows_child_sessions_and_only_ipv4_tcp_streams(self):
        report = replace(probe_isolation_capabilities(), tier=IsolationTier.LANDLOCK_RESTRICTED,
                         pid_isolated=False, network_isolated=False)
        code = """
import errno, os, resource, socket, subprocess, sys
assert resource.getrlimit(resource.RLIMIT_CPU)[0] == int(sys.argv[1])
for protocol in (0, socket.IPPROTO_TCP):
    socket.socket(socket.AF_INET, socket.SOCK_STREAM, protocol).close()
for protocol in (132, 262):
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM, protocol)
    except OSError as exc:
        assert exc.errno == errno.EPERM
    else:
        raise AssertionError("protocol allowed")
subprocess.run([sys.executable, "-I", "-B", "-c", "import os; os.setpgid(0,0)"], check=True)
child = subprocess.Popen([sys.executable, "-I", "-B", "-c", "import os,sys; os.setsid(); print(os.getpid(),flush=True); sys.stdin.read()"])
child.wait()
"""
        import resource

        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, "-I", "-B", "-c", code, str(resource.getrlimit(resource.RLIMIT_CPU)[0])]
            for limit in (None, 0, -1):
                with self.subTest(limit=limit), launch_policy(
                    command, Path(directory), {}, _runtime_paths(sys.executable), [directory],
                    IsolationConfig(block_udp=True, cpu_seconds=limit), report, restrict_tcp=True
                ) as child:
                    pid = child.proc.stdout.readline()
                    self.assertTrue(pid, child.stderr_tail)
                    self.assertEqual(child.child_pid, child.proc.pid)
                    self.assertIsNone(child.pid_ns_inode())
                    self.assertTrue(child.owns_pid(int(pid)))
                    self.assertFalse(child.owns_pid(os.getpid()))
                    self.assertGreater(_rss_bytes(child), 0)
                    child.proc.stdin.close()
                    self.assertEqual(child.proc.wait(timeout=3), 0, child.stderr_tail)

    def test_namespace_landlock_child_proc_tmp_and_exact_pid(self):
        report = probe_isolation_capabilities()
        script = """
import os, sys, tempfile
assert open('/proc/self/status').read()
with tempfile.TemporaryFile(dir='/tmp') as file:
    file.write(b'private')
assert open('/dev/zero', 'rb').read(1) == bytes(1)
with open('/dev/full', 'wb'):
    pass
print('ready', flush=True)
sys.stdin.read()
"""
        command = [sys.executable, "-I", "-B", "-c",
                   "import subprocess,sys; subprocess.run([sys.executable,'-I','-B','-c',sys.argv[1]], "
                   "start_new_session=True, check=True)", script]
        if report.tier != IsolationTier.NAMESPACE_STRICT:
            with self.assertRaises(BoundaryViolationError):
                select_isolation_plan(IsolationConfig(min_tier=IsolationTier.NAMESPACE_STRICT), report)
            self.assertIn("--unshare-pid", build_bwrap_argv(argv=command, cwd="/", ro_paths=[], rw_paths=[],
                                                         unshare_net=False))
            return
        report = replace(report, network_isolated=False)
        with tempfile.TemporaryDirectory() as directory, launch_policy(
            command, Path(directory), {}, [], [directory], IsolationConfig(block_udp=True), report, restrict_tcp=True
        ) as child:
            self.assertNotEqual(child.child_pid, child.proc.pid)
            self.assertIsNotNone(child.pid_ns_inode())
            self.assertTrue(child.owns_pid(child.child_pid))
            self.assertFalse(child.owns_pid(os.getpid()))
            self.assertEqual(child.proc.stdout.readline(), b"ready\n", child.stderr_tail)
            self.assertGreater(_rss_bytes(child), 0)
            child.kill()
            self.assertNotEqual(child.proc.wait(timeout=3), 0)

    def test_inaccessible_proc_fails_closed_and_kill_tolerates_permission_errors(self):
        with subprocess.Popen([sys.executable, "-I", "-B", "-c", "pass"]) as proc:
            proc.wait()
            child = RunningPolicy(proc, proc.pid, True)
            with patch("os.stat", side_effect=PermissionError):
                self.assertFalse(child.owns_pid(os.getpid()))
                self.assertEqual(_rss_bytes(child), 0)
            with patch("os.kill", side_effect=PermissionError) as kill, patch(
                    "os.killpg", side_effect=PermissionError) as killpg:
                child.kill()
            kill.assert_called_once()
            killpg.assert_called_once()

    def test_minimal_bwrap_mounts(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_bwrap_argv(argv=["/bin/true"], cwd=tmp, ro_paths=["/nonexistent"], rw_paths=[tmp],
                                    unshare_net=True)
            self.assertNotIn("/", args)
            self.assertNotIn("/etc/resolv.conf", args)
            self.assertNotIn("/nonexistent", args)
            self.assertIn("--unshare-net", args)
            self.assertEqual(args[args.index("--bind") + 1:][:2], [tmp, tmp])


class MeterTests(unittest.TestCase):
    def test_codex_cumulative_thread_resets_and_explicit_per_turn(self):
        meter = EpisodeMeter("codex", "m", pricing_per_1m={"m": (1., 5., .5)})
        meter.parse_codex_jsonl_line('{"type":"thread.started","thread_id":"a"}')
        for n in (1, 2, 2, 1):
            meter.parse_codex_jsonl_line(json.dumps({"type": "turn.completed", "cumulative": True, "usage": {
                "input_tokens": 10*n, "cached_input_tokens": n, "output_tokens": 4*n, "reasoning_tokens": 2*n}}))
        self.assertEqual(meter.total_tokens, 42)
        meter.parse_codex_jsonl_line('{"type":"turn.completed","cumulative":false,"usage":{"input_tokens":11}}')
        cost = meter.build_cost_record()
        self.assertEqual(cost.llm_tokens_in, 41)
        self.assertEqual(cost.llm_tokens_cached, 3)
        self.assertEqual(cost.llm_tokens_reasoning, 6)
        self.assertAlmostEqual(cost.llm_cost_usd, (38 + 60 + 1.5) / 1e6)
        self.assertTrue(cost.llm_cost_known)

    def test_codex_growing_context_is_per_turn_and_null_counters_are_zero(self):
        meter = EpisodeMeter()
        meter.parse_codex_jsonl_line('{"type":"thread.started","thread_id":"t"}')
        for n in (10, 20):
            meter.parse_codex_jsonl_line(json.dumps({"type": "turn.completed", "thread_id": "t",
                "usage": {"input_tokens": n, "output_tokens": 3, "cached_input_tokens": None}}))
        self.assertEqual(meter.total_tokens, 36)
        self.assertEqual(meter.turns[-1].cached_read_tokens, 0)

    def test_malformed_cli_events_do_not_interrupt_metering(self):
        for adapter in (AgyAgentAdapter(), ClaudeAgentAdapter(), CodexAgentAdapter()):
            for line in ('{"type":"turn.completed","usage":{"output_tokens":NaN}}',
                         '{"type":"turn.completed","usage":{"input_tokens":Infinity}}',
                         '{"type":"turn.completed","usage":{"input_tokens":-10}}',
                         '{"type":"item.completed","item":["bad"]}',
                         '{"type":"assistant","message":1}',
                         '{"type":"assistant","message":{"content":12,"usage":"bad"}}',
                         '{"type":"step_update","step_update":{"step_update":1}}',
                         '{"type":"step_update","usage":{"input_tokens_details":42}}'):
                adapter.parse_stdout_line(line)
            self.assertFalse(adapter.meter.turns)

    def test_claude_final_usage_updates_one_message_and_reconciles_denied_tool(self):
        meter = EpisodeMeter("claude")
        for n in (1, 7, 3):
            meter.parse_claude_stream_line(json.dumps({"type": "assistant", "message": {
                "id": "msg", "usage": {"input_tokens": 5, "output_tokens": n},
                "content": [{"type": "tool_use", "id": "x", "name": "mcp__dg_eval__task"}]}}))
        self.assertEqual(len(meter.turns), 1)
        self.assertEqual(meter.turns[0].output_tokens, 7)
        self.assertEqual(meter.total_tokens, 12)
        self.assertEqual(meter.reconcile({"total": 0, "denied": 1}), (0, ()))

    def test_agy_nested_steps_and_claude_message_ids_and_result(self):
        meter = EpisodeMeter()
        usage = {"input_tokens": 10, "output_tokens": 2, "thinking_tokens": 1, "cache_read_tokens": 3}
        for step in ({"usage": usage}, {"step_update": {"usage": usage}}):
            meter.parse_agy_stream_line(json.dumps({"type": "step_update", "step_update": step}))
        meter.parse_agy_stream_line(json.dumps({"event": "result", "result": {"usage": {k: 2*v for k,v in usage.items()}}}))
        self.assertEqual(meter.total_tokens, 24)
        self.assertEqual(meter.turns[0].reasoning_tokens, 1)
        self.assertFalse(meter.build_cost_record().llm_cost_known)
        meter = EpisodeMeter()
        for _ in range(2):
            meter.parse_claude_stream_line(json.dumps({"type": "assistant", "message": {
                "id": "a", "usage": {"input_tokens": 4, "output_tokens": 2},
                "content": [{"type": "tool_use", "id": "t", "name": "mcp__dg_eval__task"}]}}))
        meter.parse_claude_stream_line('{"type":"result","usage":{"input_tokens":6,"output_tokens":4}}')
        self.assertEqual(meter.total_tokens, 10)
        self.assertEqual(meter.reconcile({"total": 1}), (0, ()))
        self.assertIn("tool_call_discrepancy", meter.reconcile({"total": 2})[1])

    def test_proxy_authoritative_and_suppression_anomalies(self):
        self.assertEqual(EpisodeMeter().reconcile({"total": 1})[1], ("missing_cli_usage",))
        meter = EpisodeMeter(provenance=MeteringProvenance.RECONCILED)
        meter.record_usage(TokenUsageRecord(1, "codex", "m", 81, 19, provenance=MeteringProvenance.TRUSTED_PROXY))
        meter.parse_codex_jsonl_line('{"type":"turn.completed","usage":{"input_tokens":10}}')
        self.assertEqual(meter.reconcile({}), (90, ("token_discrepancy",)))
        self.assertEqual(meter.total_tokens, 100)
        self.assertFalse(meter.build_validity().valid)


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.status = 200
        self.requests = []
        self.records = []
        self.exceeded = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.response = b'{"model":"m","usage":{"input_tokens":3,"output_tokens":5}}'
        owner = self

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append((self.path, self.headers, data))
                owner.entered.set()
                owner.release.wait(3.)
                self.send_response(owner.status)
                sse = owner.response.startswith(b"data:")
                self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
                self.end_headers()
                try:
                    self.wfile.write(owner.response)
                except BrokenPipeError:
                    return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        self.config = ProxyConfig(f"http://127.0.0.1:{server.server_port}", "fake-upstream",
                                  max_tokens=80, pricing_per_1m={"m": (1, 3, .5)})

    def start_proxy(self, provider="openai"):
        self.proxy = TrustedLlmProxy(replace(self.config, provider=provider), self.records.append, self.exceeded.append)
        self.addCleanup(self.proxy.close)
        self.proxy.start()

    def request(self, path="/v1/responses", headers=None, body=b'{"model":"m","max_output_tokens":200}'):
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=4)
        try:
            if headers is None:
                headers = {"Authorization": "Bearer " + self.proxy.ephemeral_token}
            conn.request("POST", path, body, headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_auth_concurrent_reservation_clamp_and_actual_settlement(self):
        self.start_proxy()
        self.assertEqual(self.request(headers={"Authorization": "Bearer fake-upstream"})[0], 401)
        self.assertFalse(self.requests)
        self.release.clear()
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.request)
            self.assertTrue(self.entered.wait(2.))
            try:
                self.assertEqual(self.request()[0], 429)
            finally:
                self.release.set()
            self.assertEqual(first.result(), (200, self.response))
        self.assertEqual(self.requests[0][1]["Authorization"], "Bearer fake-upstream")
        self.assertEqual(self.requests[0][2]["max_output_tokens"], 71)
        self.assertEqual(self.exceeded, [])
        self.assertEqual(self.request()[0], 200)
        self.assertEqual(self.requests[1][2]["max_output_tokens"], 63)
        self.assertAlmostEqual(self.records[0].cost_usd, 18e-6)

    def test_upstream_error_releases_full_reservation_without_charging(self):
        self.start_proxy()
        self.status = 500
        self.assertEqual(self.request()[0], 500)
        self.assertEqual(self.records, [])
        self.assertEqual(self.exceeded, [])
        self.status = 200
        self.assertEqual(self.request()[0], 200)
        self.assertEqual(self.requests[1][2]["max_output_tokens"], 71)
        self.assertEqual(len(self.records), 1)

    def test_multiline_sse_incomplete_response_and_null_openai_options(self):
        self.config = replace(self.config, upstream_base_url=self.config.upstream_base_url + "/api/v1/")
        self.start_proxy()
        self.response = (b'data: {"type":"response.incomplete",\r\n'
                         b'data: "response":{"usage":{"input_tokens":5,\r\n'
                         b'data: "output_tokens":2}}}\r\n\r\n')
        headers = {"Authorization": "Bearer " + self.proxy.ephemeral_token,
                   "OpenAI-Beta": "v2", "anthropic-beta": "feature"}
        self.assertEqual(self.request(headers=headers, body=b'{"max_output_tokens":null}'), (200, self.response))
        path, upstream, body = self.requests[0]
        self.assertEqual(path, "/api/v1/responses")
        self.assertEqual(upstream["openai-beta"], "v2")
        self.assertEqual(upstream["anthropic-beta"], "feature")
        self.assertGreater(body["max_output_tokens"], 0)
        self.assertTrue(self.records[0].complete)
        self.assertEqual(self.records[0].output_tokens, 2)
        self.assertEqual(self.request("/v1/chat/completions", body=(
            b'{"stream":true,"n":null,"stream_options":null,"max_tokens":null,"max_completion_tokens":null}'
        ))[0], 200)
        forwarded = self.requests[1][2]
        self.assertTrue(forwarded["stream_options"]["include_usage"])
        self.assertNotIn("max_completion_tokens", forwarded)
        self.assertNotIn("n", forwarded)
        self.assertGreater(forwarded["max_tokens"], 0)

    def test_gemini_header_array_and_partial_sse_settlement(self):
        self.start_proxy("gemini")
        headers = {"x-goog-api-key": self.proxy.ephemeral_token}
        path = "/v1beta/models/m:streamGenerateContent"
        self.response = (b'[null,{"usageMetadata":{"promptTokenCount":6}},'
                         b'{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"candidatesTokenCount":9}}]')
        self.assertEqual(self.request(path, headers, b'{"generationConfig":null}'), (200, self.response))
        self.assertEqual(self.requests[0][1]["x-goog-api-key"], "fake-upstream")
        self.assertGreater(self.requests[0][2]["generationConfig"]["maxOutputTokens"], 0)
        self.assertEqual((self.records[0].input_tokens, self.records[0].output_tokens), (6, 9))
        self.assertTrue(self.records[0].complete)
        self.response = b'data: {"usageMetadata":{"promptTokenCount":3}}\n\n'
        self.assertEqual(self.request(path + "?alt=sse", headers, b"{}")[0], 200)
        self.assertFalse(self.records[1].complete)
        self.assertEqual(self.exceeded, ["token_budget_exhausted"])

    def test_proxy_shutdown_settles_inflight_handler_once(self):
        self.start_proxy()
        self.release.clear()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.request)
            try:
                self.assertTrue(self.entered.wait(2))
                self.proxy.close()
                self.assertFalse(self.proxy._pending)
                self.assertFalse(self.proxy._connections)
                self.assertEqual(len(self.records), 1)
                self.assertFalse(self.records[0].complete)
            finally:
                self.release.set()
            with self.assertRaises((OSError, http.client.HTTPException)):
                future.result()
        self.assertEqual(len(self.records), 1)

    def test_partial_stream_retains_reservation(self):
        self.start_proxy()
        self.response = b'data: {"usage":{"input_tokens":1}}\n\n'
        self.assertEqual(self.request()[0], 200)
        self.assertFalse(self.records[0].complete)
        self.assertEqual(self.request()[0], 429)

    def test_chat_and_responses_stream_usage(self):
        self.start_proxy()
        self.response = (b'data: {"usage":{"prompt_tokens":9,"completion_tokens":6,'
                         b'"prompt_tokens_details":{"cached_tokens":3},'
                         b'"completion_tokens_details":{"reasoning_tokens":2}}}\n\ndata: [DONE]\n\n')
        self.request("/v1/chat/completions", body=b'{"stream":true,"max_completion_tokens":90}')
        self.assertTrue(self.requests[0][2]["stream_options"]["include_usage"])
        self.assertEqual((self.records[0].cached_read_tokens, self.records[0].reasoning_tokens), (3, 2))
        self.response = (b'data: {"type":"response.completed","response":{"id":"r",'
                         b'"usage":{"input_tokens":3,"output_tokens":1}}}\n\n')
        self.request()
        self.assertEqual(self.records[-1].provider_request_id, "r")
        self.assertTrue(self.records[-1].complete)

    def test_anthropic_stream_and_gemini_query_credentials(self):
        self.start_proxy("anthropic")
        self.response = (b'data: {"type":"message_start","message":{"usage":{"input_tokens":5,'
                         b'"cache_read_input_tokens":4,"cache_creation_input_tokens":3}}}\n\n'
                         b'data: {"type":"message_delta","usage":{"output_tokens":7}}\n\n'
                         b'data: {"type":"message_stop"}\n\n')
        self.request("/v1/messages", headers={"x-api-key": self.proxy.ephemeral_token}, body=b'{"max_tokens":50}')
        record = self.records[-1]
        self.assertEqual((record.input_tokens, record.output_tokens, record.cached_read_tokens,
                          record.cache_write_tokens), (12, 7, 4, 3))
        self.assertEqual(self.requests[0][1]["x-api-key"], "fake-upstream")
        self.start_proxy("gemini")
        self.response = (b'{"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":3,'
                         b'"thoughtsTokenCount":2,"cachedContentTokenCount":1}}')
        self.request("/v1beta/models/m:generateContent?key=" + self.proxy.ephemeral_token, headers={}, body=b'{}')
        self.assertEqual(self.requests[1][0], "/v1beta/models/m:generateContent")
        self.assertEqual(self.requests[1][1]["x-goog-api-key"], "fake-upstream")
        self.assertEqual(self.records[-1].output_tokens, 5)
        self.assertEqual(self.records[-1].reasoning_tokens, 2)


class Broker:
    def __init__(self, session, socket_path, allowed_pgid_fn):
        self.session = session
        self.socket_path = socket_path
        self.allowed = allowed_pgid_fn
        self.closed = False

    def start(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(str(self.socket_path))
        self.sock.listen()
        self.sock.settimeout(.05)
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()
        return self.socket_path

    def serve(self):
        while not self.closed:
            try:
                conn, _ = self.sock.accept()
            except TimeoutError:
                continue
            with conn:
                pid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]
                conn.sendall(b"yes" if os.getpgid(pid) == self.allowed() else b"no")

    def close(self):
        self.closed = True
        self.thread.join()
        self.sock.close()


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = Projector().bind_episode(Compiler().compile_episode(*ARGS), 42)
        self.exe = self.root / "agent"
        self.runner = EpisodeRunner(Compiler(), Sim(), Projector(), Judge(), Gateway, mcp_broker_factory=self.broker)

    def broker(self, *args):
        self.instance = Broker(*args)
        return self.instance

    def test_isolated_configs_credentials_and_cli_flags(self):
        auth = self.root / "source"
        auth.write_text("fake-login")
        (self.root / "secret").write_text("private")
        for cls in (CodexAgentAdapter, AgyAgentAdapter, ClaudeAgentAdapter):
            name = cls.backend_kind
            cfg = AgentSandboxConfig(name, executable=sys.executable, model="m", effort="high",
                                     auth_source_file=auth, prompt_override="task")
            for proxy in (True, False):
                home = self.root / (name + str(proxy))
                plan = cls(cfg).prepare_launch(self.spec, ephemeral_home=home, workspace_dir=self.root / "work",
                                               mcp_socket_path=self.root / "broker",
                                               proxy_url="http://127.0.0.1:99" if proxy else None,
                                               proxy_token="fake-ephemeral")
                self.assertEqual(plan.env["HOME"], str(home))
                self.assertIn(self.root / "broker", plan.rw_paths)
                self.assertNotIn(self.root / "broker", plan.ro_paths)
                self.assertNotIn(self.root, plan.rw_paths)
                self.assertFalse(plan.apply_rlimit_as)
                self.assertNotIn("secret", [p.name for p in home.rglob("*")])
                self.assertEqual(sum(p.read_text() == "fake-login" for p in home.rglob("*") if p.is_file()),
                                 int(not proxy))
                if name == "codex":
                    servers = tomllib.loads((home / "config.toml").read_text())["mcp_servers"]
                    self.assertNotIn("--ignore-user-config", plan.argv)
                    self.assertIn("read-only", plan.argv)
                    self.assertEqual(plan.stdin_text, "task")
                else:
                    servers = json.loads(next(home.rglob("mcp_config.json")).read_text())["mcpServers"]
                    if name == "agy":
                        self.assertTrue(json.loads((home / "settings.json").read_text())["permissions"]["deny"])
                    else:
                        self.assertEqual("--bare" in plan.argv, proxy)
                        self.assertIn("--strict-mcp-config", plan.argv)
                self.assertEqual(set(servers), {"dg_eval"})
                self.assertEqual(servers["dg_eval"]["args"][:4], ["-I", "-B", "-m", "dg_sdk.mcp_bridge"])

    def sandbox(self, code, **kwargs):
        self.exe.write_text("#!/usr/bin/python3\n" + code)
        self.exe.chmod(0o700)
        return AgentPolicySandbox(AgentSandboxConfig("codex", executable=str(self.exe), **kwargs))

    def test_cli_flags_use_outer_isolation_and_coding_mode(self):
        auth = self.root / "jetski_state.pbtxt"
        auth.write_text("fixture")
        for adapter_type in (AgyAgentAdapter, CodexAgentAdapter, ClaudeAgentAdapter):
            cfg = AgentSandboxConfig(adapter_type.backend_kind, executable=sys.executable,
                                     auth_source_file=auth, timeout_s=.1)
            for coding in (True, False):
                for outer in (True, False):
                    adapter = adapter_type(cfg)
                    adapter._outer_isolated = outer
                    home = self.root / f"{cfg.backend}-{coding}-{outer}"
                    spec = replace(self.spec, mode=ExecutionMode.SINGLE_TURN_CODING) if coding else self.spec
                    args = adapter.prepare_launch(spec, ephemeral_home=home, workspace_dir=self.root / "work",
                                                  mcp_socket_path=self.root / "broker").argv
                    if cfg.backend == "agy":
                        self.assertEqual("--sandbox" in args, not outer)
                        self.assertEqual(args[args.index("--print-timeout") + 1], "1s")
                        self.assertEqual((home / ".gemini/antigravity-cli" / auth.name).read_text(), "fixture")
                    elif cfg.backend == "codex":
                        self.assertEqual("-s" in args, not outer)
                        self.assertEqual("--dangerously-bypass-approvals-and-sandbox" in args, outer)
                        self.assertIn('approval_policy="never"', args)
                        if not outer:
                            self.assertIn("workspace-write" if coding else "read-only", args)
                    else:
                        self.assertEqual("--tools" in args, not coding)
                        self.assertEqual(args[args.index("--allowedTools") + 1], "mcp__dg_eval__*")

    def test_standalone_bridge_imports_public_root(self):
        package = self.root / "src" / "dg_sdk"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "mcp_bridge.py").write_text("print('public')\n")
        cfg = AgentSandboxConfig("codex", executable=sys.executable, public_src_roots=(str(package.parent),))
        home = self.root / "home"
        CodexAgentAdapter(cfg).prepare_launch(self.spec, ephemeral_home=home, workspace_dir=self.root / "work",
                                              mcp_socket_path=self.root / "broker")
        bridge = tomllib.loads((home / "config.toml").read_text())["mcp_servers"]["dg_eval"]
        output = subprocess.check_output([bridge["command"], *bridge["args"]], env=bridge["env"], timeout=3)
        self.assertEqual(output.strip(), b"public")

    def test_error_survives_event_eviction_and_last_message_rejects_nonregular_files(self):
        for operation in ("os.mkfifo(path)", "os.symlink('/dev/zero', path)", "os.mkdir(path)"):
            agent = self.sandbox("""
import os, sys, resource
assert "--dangerously-bypass-approvals-and-sandbox" in sys.argv
assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] >= 4096
assert resource.getrlimit(resource.RLIMIT_CPU)[0] >= 40
path = os.path.join(os.environ['HOME'], 'last_message.txt')
""" + operation + """
print('{"type":"error"}')
for i in range(40):
    print('{"type":"ok"}')
""")
            result = self.runner.run_episode(*ARGS, sandbox=agent)
            self.assertEqual(result.summary.reason, "agent_failed")
            self.assertFalse(result.summary.metrics["has_last_message"])

    def test_claude_usage_updates_report_only_deltas_to_gateway(self):
        class SplitGateway(Gateway):
            def record_token_usage(self, incoming, outgoing):
                self.tokens.append((incoming, outgoing))

        self.sandbox("""
import json
for n in (1, 5, 3):
    print(json.dumps({"type":"assistant", "message":{"id":"x","usage":{"input_tokens":2,"output_tokens":n}}}))
""")
        agent = AgentPolicySandbox(AgentSandboxConfig("claude", executable=str(self.exe)))
        session = SplitGateway(self.spec, "session", None, None, None, 10)
        agent.run(session, mcp_broker_factory=self.broker)
        self.assertEqual(session.tokens, [(2, 1), (0, 4)])
        self.assertEqual(agent.last_meter.total_tokens, 7)

    def test_gateway_budget_exception_revokes_before_agent_finishes(self):
        class RejectingGateway(Gateway):
            def record_token_usage(self, tokens):
                raise BudgetExceededError("token_budget_exhausted")

        agent = self.sandbox("""
import time
print('{"type":"turn.completed","usage":{"input_tokens":4}}', flush=True)
time.sleep(8)
""")
        session = RejectingGateway(self.spec, "session", None, None, None, 10)
        with self.assertRaisesRegex(BudgetExceededError, "token_budget_exhausted"):
            agent.run(session, mcp_broker_factory=self.broker)
        self.assertIsNone(session.token)
        self.assertEqual(agent.last_validity.reason, "token_budget_exhausted")

    def test_nonzero_exit_reports_agent_failure(self):
        agent = self.sandbox("raise SystemExit(1)")
        result = self.runner.run_episode(*ARGS, sandbox=agent, raise_on_policy_error=False)
        self.assertEqual(agent.last_validity.reason, "agent_failed")
        self.assertEqual(result.summary.reason, "agent_failed")
        self.assertEqual(result.validity.reason, "agent_failed")

    def test_proxy_budget_denial_revokes_session_even_on_nonzero_exit(self):
        agent = self.sandbox("""
import http.client, os, sys, tomllib, urllib.parse
from pathlib import Path
sys.stdin.read()
config = tomllib.loads((Path(os.environ["HOME"]) / "config.toml").read_text())
url = urllib.parse.urlsplit(config["model_providers"]["dg_proxy"]["base_url"])
conn = http.client.HTTPConnection(url.hostname, url.port)
conn.request("POST", "/v1/responses", "{}", {"Authorization":"Bearer " + os.environ["OPENAI_API_KEY"]})
assert conn.getresponse().status == 429
sys.exit(2)
""", proxy_config=ProxyConfig("http://127.0.0.1:9", "fake", max_tokens=1))
        session = Gateway(self.spec, "session", None, None, None, 10)
        with self.assertRaisesRegex(BudgetExceededError, "token_budget_exhausted"):
            agent.run(session, mcp_broker_factory=self.broker)
        self.assertIsNone(session.token)
        self.assertEqual(agent.last_validity.reason, "token_budget_exhausted")

    def test_real_child_connects_to_injected_broker_and_exports_usage(self):
        agent = self.sandbox("""
import os, socket, sys, tomllib
from pathlib import Path
home = Path(os.environ["HOME"])
bridge = tomllib.loads((home / "config.toml").read_text())["mcp_servers"]["dg_eval"]
assert sys.stdin.read()
with socket.socket(socket.AF_UNIX) as sock:
    sock.connect(bridge["args"][-1])
    assert sock.recv(3) == b"yes"
sys.stderr.write("a" * 6000 + "done")
print('{"type":"turn.completed","usage":{"input_tokens":8,"output_tokens":3}}')
""")
        result = self.runner.run_episode(*ARGS, sandbox=agent)
        self.assertEqual(self.instance.session.tokens, [11])
        self.assertIsNone(self.instance.allowed())
        self.assertEqual(result.cost_record.llm_tokens_in, 8)
        self.assertEqual(result.cost_record.llm_tokens_out, 3)
        self.assertTrue(result.validity.valid)
        self.assertEqual(len(agent.last_stderr_tail), 4096)
        self.assertTrue(agent.last_stderr_tail.endswith("done"))
        self.assertTrue(self.instance.closed)
        self.assertFalse(self.instance.socket_path.parent.exists())

    def test_wall_and_memory_limits_close_broker(self):
        for options, error in (({"timeout_s": .5}, TimeoutError), ({"memory_bytes": 1024}, MemoryError)):
            agent = self.sandbox("import time\ntime.sleep(8)", **options)
            with self.assertRaises(error):
                self.runner.run_episode(*ARGS, sandbox=agent)
            self.assertFalse(agent.last_validity.valid)
            self.assertEqual(agent.last_validity.reason, "timeout" if error is TimeoutError else "memory_exceeded")
            self.assertTrue(self.instance.closed)
            self.assertFalse(self.instance.socket_path.parent.exists())

    def test_proxy_agent_connects_to_allowed_port_and_reconciles(self):
        class Echo(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200 if self.headers.get("Authorization") == "Bearer upstream-test" else 401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"usage":{"input_tokens":4,"output_tokens":2}}')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.05,), daemon=True).start()
        config = ProxyConfig(f"http://127.0.0.1:{server.server_port}", "upstream-test",
                             max_tokens=60, pricing_per_1m={"m": (1., 3., 1.)})
        agent = self.sandbox("""
import http.client, os, socket, sys, tomllib, urllib.parse
from pathlib import Path
sys.stdin.read()
config = tomllib.loads((Path(os.environ["HOME"]) / "config.toml").read_text())
base = urllib.parse.urlsplit(config["model_providers"]["dg_proxy"]["base_url"])
key = os.environ["OPENAI_API_KEY"]
assert key != "upstream-test"
try:
    socket.create_connection(("127.0.0.1", 9))
except PermissionError:
    pass
else:
    raise AssertionError
conn = http.client.HTTPConnection(base.hostname, base.port)
conn.request("POST", "/v1/responses", '{"model":"m"}', {"Authorization": "Bearer " + key})
response = conn.getresponse()
assert response.status == 200
response.read()
print('{"type":"turn.completed","usage":{"input_tokens":4,"output_tokens":2}}')
""", proxy_config=config)
        result = self.runner.run_episode(*ARGS, sandbox=agent)
        self.assertEqual(result.cost_record.llm_tokens_in, 4)
        self.assertAlmostEqual(result.cost_record.llm_cost_usd, 10e-6)
        self.assertEqual(result.cost_record.metering_provenance, "reconciled")
        self.assertTrue(result.validity.valid)
        self.assertFalse(result.isolation_report.network_isolated)
        self.assertEqual(len(agent.last_meter.turns), 2)
        self.assertEqual(self.instance.session.tokens, [6])

    def test_turn_over_budget_kills_agent_and_records_tokens(self):
        class CompilerWithTokens(Compiler):
            def compile_episode(self, *args):
                return replace(super().compile_episode(*args), budget=replace(BUDGET, max_tokens=10))

        agent = self.sandbox("""
import time
print('{"type":"turn.completed","usage":{"input_tokens":9,"output_tokens":2}}', flush=True)
time.sleep(8)
""")
        runner = EpisodeRunner(CompilerWithTokens(), Sim(), Projector(), Judge(), Gateway, mcp_broker_factory=self.broker)
        result = runner.run_episode(*ARGS, sandbox=agent, raise_on_policy_error=False)
        self.assertEqual(result.validity.reason, "token_budget_exhausted")
        self.assertEqual(result.summary.reason, "token_budget_exhausted")
        self.assertEqual(agent.last_validity.reason, "token_budget_exhausted")
        self.assertEqual(result.cost_record.llm_tokens_in, 9)
        self.assertIn("token_budget_exceeded", result.validity.anomalies)
        self.assertLess(result.cost_record.wall_clock_s, 4.)
        self.assertTrue(self.instance.closed)

    def test_bridge_resolves_public_sources_under_isolated_python(self):
        package = self.root / "src" / "dg_sdk"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "mcp_bridge.py").write_text("import sys\nassert sys.flags.isolated\nprint('fixture')\n")
        agent = self.sandbox("""
import os, subprocess, sys, tomllib
from pathlib import Path
sys.stdin.read()
bridge = tomllib.loads((Path(os.environ["HOME"]) / "config.toml").read_text())["mcp_servers"]["dg_eval"]
assert subprocess.check_output([bridge["command"], *bridge["args"]], env=bridge["env"]).strip() == b"fixture"
""", public_src_roots=(str(package.parent),))
        result = self.runner.run_episode(*ARGS, sandbox=agent, raise_on_policy_error=False)
        self.assertTrue(result.validity.valid, agent.last_stderr_tail)

    def test_wrapper_script_unwraps_to_elf_binary(self):
        real = self.root / ".local" / "lib" / "custom-cli" / "bin" / "agy"
        real.parent.mkdir(parents=True)
        real.write_bytes(b"\x7fELF\x02\x01\x01\x00")
        real.chmod(0o755)
        py_wrapper = self.root / "py_agy"
        py_wrapper.write_text(
            f'#!/usr/bin/python3 -I\nimport os\nroot = os.path.expanduser("{real.parent.parent}")\n'
            'os.execv(root + "/bin/agy", ["agy"])\n',
            encoding="utf-8",
        )
        py_wrapper.chmod(0o755)
        sh_wrapper = self.root / "sh_agy"
        sh_wrapper.write_text(f'#!/bin/sh\nexec "{real}" "$@"\n', encoding="utf-8")
        sh_wrapper.chmod(0o755)
        for wrapper in (py_wrapper, sh_wrapper):
            with patch("dg_runner.adapters.shutil.which", return_value=str(wrapper)):
                plan = AgyAgentAdapter(AgentSandboxConfig("agy")).prepare_launch(
                    self.spec, ephemeral_home=self.root / ("h_" + wrapper.name),
                    workspace_dir=self.root / "work", mcp_socket_path=self.root / "broker",
                )
            self.assertEqual(plan.argv[0], str(real.resolve()))

    def test_host_proxy_and_ca_env_forwarding_rules(self):
        private_ca = self.root / "private.pem"
        private_ca.write_text("secret", encoding="utf-8")
        fake_env = {
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "HTTP_PROXY": "http://user:pass@127.0.0.1:7890",
            "NO_PROXY": "127.0.0.1,localhost",
            "SSL_CERT_FILE": str(private_ca),
        }
        cfg = AgentSandboxConfig("codex", executable=sys.executable)
        with patch.dict(os.environ, fake_env, clear=False):
            direct = CodexAgentAdapter(cfg).prepare_launch(
                self.spec, ephemeral_home=self.root / "h_direct",
                workspace_dir=self.root / "work", mcp_socket_path=self.root / "broker",
            )
            proxied = CodexAgentAdapter(cfg).prepare_launch(
                self.spec, ephemeral_home=self.root / "h_proxy",
                workspace_dir=self.root / "work", mcp_socket_path=self.root / "broker",
                proxy_url="http://127.0.0.1:9999", proxy_token="tok",
            )
            isolated = CodexAgentAdapter(
                replace(cfg, isolation=IsolationConfig(require_network_isolation=True))
            ).prepare_launch(
                self.spec, ephemeral_home=self.root / "h_net",
                workspace_dir=self.root / "work", mcp_socket_path=self.root / "broker",
            )
        self.assertEqual(direct.env.get("HTTPS_PROXY"), "http://127.0.0.1:7890")
        self.assertEqual(direct.env.get("NO_PROXY"), "127.0.0.1,localhost")
        self.assertNotIn("HTTP_PROXY", direct.env)
        self.assertNotIn("SSL_CERT_FILE", direct.env)
        self.assertNotIn("HTTPS_PROXY", proxied.env)
        self.assertNotIn("NO_PROXY", proxied.env)
        self.assertNotIn("HTTPS_PROXY", isolated.env)
        self.assertNotIn("NO_PROXY", isolated.env)

    def test_codex_inherits_allowlisted_host_model_provider_only_in_direct_mode(self):
        host_home = self.root / "host_codex"
        host_home.mkdir()
        auth = host_home / "auth.json"
        auth.write_text('{"token":"x"}', encoding="utf-8")
        (host_home / "config.toml").write_text(
            'model_provider = "relay"\n'
            '[model_providers.relay]\n'
            'name = "relay"\n'
            'base_url = "https://relay.example.test/v1"\n'
            'wire_api = "responses"\n'
            'requires_openai_auth = true\n'
            'secret_token = "must-not-copy"\n'
            '[mcp_servers.host_only]\n'
            'command = "/bin/true"\n',
            encoding="utf-8",
        )
        cfg = AgentSandboxConfig("codex", executable=sys.executable, auth_source_file=auth)
        direct_home = self.root / "direct_codex_home"
        CodexAgentAdapter(cfg).prepare_launch(
            self.spec, ephemeral_home=direct_home, workspace_dir=self.root / "work",
            mcp_socket_path=self.root / "broker",
        )
        direct_cfg = tomllib.loads((direct_home / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(direct_cfg["model_provider"], "relay")
        self.assertEqual(direct_cfg["model_providers"]["relay"]["base_url"], "https://relay.example.test/v1")
        self.assertNotIn("secret_token", direct_cfg["model_providers"]["relay"])
        self.assertEqual(set(direct_cfg["mcp_servers"]), {"dg_eval"})

        proxy_home = self.root / "proxy_codex_home"
        CodexAgentAdapter(cfg).prepare_launch(
            self.spec, ephemeral_home=proxy_home, workspace_dir=self.root / "work",
            mcp_socket_path=self.root / "broker", proxy_url="http://127.0.0.1:8888", proxy_token="ephem",
        )
        proxy_cfg = tomllib.loads((proxy_home / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(proxy_cfg["model_provider"], "dg_proxy")
        self.assertNotIn("relay", proxy_cfg["model_providers"])

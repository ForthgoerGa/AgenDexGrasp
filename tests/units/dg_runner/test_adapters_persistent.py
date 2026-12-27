import json
import sys
import tempfile
import time
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from dg_contracts import (
    BoundaryViolationError, ExecutionBudget, ExecutionMode, ObservationTrack, TaskId, TaskPublicSpec,
)
from dg_runner import AgentPolicySandbox, AgentSandboxConfig, CodexAgentAdapter
from dg_runner.adapters import _bridge_environment


ROOT = Path(__file__).resolve().parents[3]
SPEC = TaskPublicSpec(TaskId.T6, "episode", ("target",), (), (), ("robot",), ("joint",), ((-1., 1.),),
                      10., ObservationTrack.G0, ExecutionMode.MULTI_TURN_CODING, ExecutionBudget(20, 8, 10.))


class PersistentAdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "home"
        self.workspace = self.root / "workspace"

    def plan(self, config):
        return CodexAgentAdapter(config).prepare_launch(
            SPEC, ephemeral_home=self.home, workspace_dir=self.workspace, mcp_socket_path=self.root / "socket")

    def test_eval_rejects_each_persistence_option(self):
        for key, value in (("persistent_home", self.home), ("resume_thread_id", "thread"),
                           ("persistent_workspace", self.workspace)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                AgentSandboxConfig("codex", **{key: value})

    def test_only_coding_bridge_inherits_site_packages_and_leads_path(self):
        public = self.root / "public"
        public.mkdir()
        for evaluation in (False, True):
            config = AgentSandboxConfig("codex", executable=sys.executable, is_eval=evaluation,
                                        public_src_roots=(str(public),))
            config = _bridge_environment(self.root / str(evaluation), config, time.monotonic() + 10)
            plan = self.plan(config)
            prefix = Path(config.python_executable).parent.parent
            self.assertIn("include-system-site-packages = " + str(not evaluation).lower(),
                          (prefix / "pyvenv.cfg").read_text())
            self.assertEqual(plan.env["SHELL"], "/bin/sh")
            self.assertEqual(plan.env["PATH"].split(":")[0] == str(prefix / "bin"), not evaluation)
            self.assertIn("--ephemeral", plan.argv)
            if not evaluation:
                self.assertIn(prefix, plan.ro_paths)
                self.assertIn(Path(config.python_executable).resolve().parent.parent, plan.ro_paths)

    def test_private_roots_rejected_before_launch(self):
        for name in ("trusted", "assets", "governance", "checks", "library"):
            with self.subTest(name=name), self.assertRaises(BoundaryViolationError):
                self.plan(AgentSandboxConfig("codex", executable=sys.executable, is_eval=False,
                                             public_src_roots=(str(ROOT / name),)))

    def test_resume_reuses_state_refreshes_bridge_and_clears_stale_results(self):
        executable = self.root / "agent"
        executable.write_text("""#!/usr/bin/python3
import json, os, sys
from pathlib import Path
sys.stdin.read()
home = Path(os.environ["CODEX_HOME"])
Path("argv").write_text(json.dumps(sys.argv[1:]))
if "resume" not in sys.argv:
    (home / "last_message.txt").write_text("first")
    print(json.dumps({"type": "thread.started", "thread_id": "thread-1"}))
    for _ in range(40):
        print(json.dumps({"type": "turn.started"}))
""")
        executable.chmod(0o700)
        config = AgentSandboxConfig("codex", executable=str(executable), model="model", effort="high",
                                    is_eval=False, persistent_home=self.home, persistent_workspace=self.workspace,
                                    public_src_roots=(str(ROOT / "packages/dg_contracts/src"),))
        agent = AgentPolicySandbox(config)

        def run():
            def broker(session, path, allowed):
                return SimpleNamespace(start=lambda: path, close=lambda: None)

            summary = agent.run(SimpleNamespace(spec=SPEC), mcp_broker_factory=broker)
            bridge = tomllib.loads((self.home / "config.toml").read_text())["mcp_servers"]["dg_eval"]
            self.assertFalse(Path(bridge["command"]).exists())
            args = json.loads((self.workspace / "argv").read_text())
            self.assertNotIn("--ephemeral", args)
            self.assertEqual(args[-1], "-")
            return args, bridge, summary.metrics["has_last_message"]

        first, old, has_message = run()
        self.assertTrue(has_message)
        self.assertNotIn("resume", first)
        self.assertEqual(agent.last_thread_id, "thread-1")
        self.assertEqual(self.home.stat().st_mode & 0o777, 0o700)
        agent.config = replace(config, resume_thread_id=agent.last_thread_id)
        args, new, has_message = run()
        self.assertFalse(has_message)
        self.assertIsNone(agent.last_thread_id)
        self.assertNotEqual(old["command"], new["command"])
        self.assertNotEqual(old["args"][-1], new["args"][-1])
        self.assertLess(args.index("-C"), args.index("resume"))
        self.assertIn("--json", args)
        self.assertIn('approval_policy="never"', args)
        self.assertIn('model_reasoning_effort="high"', args)
        self.assertEqual(args[-4:], ["-o", str(self.home / "last_message.txt"), "thread-1", "-"])

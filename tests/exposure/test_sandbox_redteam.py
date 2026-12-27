import http.server
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from dg_assets import AssetRegistry
from dg_contracts import (
    BudgetExceededError,
    ExecutionMode,
    ObservationTrack,
    TaskId,
)
from dg_gateway import GatewaySession, McpJsonRpcServer, UdsMcpBroker
from dg_judge import EpisodeJudge
from dg_observe import TrackProjector
from dg_records import (
    AuditTrail,
    IsolationTier,
    MeteringProvenance,
    TrustedEpisodeRecord,
    load_cost_record,
    verify_bundle_manifest,
)
from dg_runner import (
    AgentPolicySandbox,
    AgentSandboxConfig,
    EpisodeRunner,
    IsolationConfig,
    ProxyConfig,
    SubprocessPolicySandbox,
    probe_isolation_capabilities,
)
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


class _BudgetCompiler:
    def __init__(self, inner: TaskCompiler, **budget_overrides) -> None:
        self._inner = inner
        self._overrides = budget_overrides

    def compile_episode(self, task_id, split_name, seed, track, mode):
        scene = self._inner.compile_episode(task_id, split_name, seed, track, mode)
        return replace(scene, budget=replace(scene.budget, **self._overrides))


class _MockUpstreamLlm:
    def __init__(self, *, tokens_in: int = 35, tokens_out: int = 15, cached: int = 10) -> None:
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cached = cached
        self.calls: list[dict] = []
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                outer.calls.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization", ""),
                    "body": body,
                })
                payload = {
                    "id": f"resp_{len(outer.calls)}",
                    "model": body.get("model", "mock-model"),
                    "output_text": "ok",
                    "usage": {
                        "input_tokens": outer.tokens_in,
                        "output_tokens": outer.tokens_out,
                        "input_tokens_details": {"cached_tokens": outer.cached},
                        "output_tokens_details": {"reasoning_tokens": 4},
                    },
                }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockUpstreamLlm":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _make_fake_codex_script(directory: Path, mode: str) -> Path:
    script = directory / f"fake_codex_{mode}.py"
    code = f"""#!{sys.executable}
import json
import os
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

mode = {mode!r}
_ = sys.stdin.read()
cfg = tomllib.loads((Path(os.environ["CODEX_HOME"]) / "config.toml").read_text(encoding="utf-8"))
mcp = cfg["mcp_servers"]["dg_eval"]
env = dict(os.environ)
env.update(mcp.get("env", {{}}))

if mode == "timeout":
    time.sleep(10.0)
    sys.exit(0)

bridge = subprocess.Popen(
    [mcp["command"], *mcp["args"]],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    env=env,
    text=True,
)

def rpc(req):
    bridge.stdin.write(json.dumps(req) + "\\n")
    bridge.stdin.flush()
    if "id" not in req:
        return None
    line = bridge.stdout.readline()
    return json.loads(line) if line else None

rpc({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": "2024-11-05"}}}})
rpc({{"jsonrpc": "2.0", "method": "notifications/initialized", "params": {{}}}})
tools_resp = rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {{}}}})
assert tools_resp and "result" in tools_resp, tools_resp

proxy_url = cfg.get("model_providers", {{}}).get("dg_proxy", {{}}).get("base_url")
api_key = os.environ.get("OPENAI_API_KEY", "")

def call_llm(n_calls: int):
    for idx in range(n_calls):
        if proxy_url:
            req = urllib.request.Request(
                proxy_url.rstrip("/") + "/responses",
                data=json.dumps({{"model": "mock-model", "input": f"turn-{{idx}}", "max_output_tokens": 64}}).encode(),
                headers={{"Authorization": f"Bearer {{api_key}}", "Content-Type": "application/json"}},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                print(json.dumps({{"type": "error", "message": f"http_{{exc.code}}"}}), flush=True)
                sys.exit(2)
            usage = body["usage"]
            print(json.dumps({{
                "type": "turn.completed",
                "usage": {{
                    "input_tokens": usage["input_tokens"],
                    "cached_input_tokens": usage["input_tokens_details"]["cached_tokens"],
                    "output_tokens": usage["output_tokens"],
                }},
            }}), flush=True)

if mode == "solve":
    call_llm(1)
    desc = rpc({{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {{"name": "task_describe", "arguments": {{}}}}}})
    assert "result" in desc, desc
    obs = rpc({{"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {{"name": "observation_read", "arguments": {{}}}}}})
    assert "result" in obs, obs
    denied = rpc({{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {{"name": "dev_reset", "arguments": {{}}}}}})
    assert denied["error"]["code"] == -32003, denied
    gu = rpc({{"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {{"name": "episode_give_up", "arguments": {{"reason": "e2e_ok"}}}}}})
    assert "result" in gu, gu
elif mode == "token_overflow":
    call_llm(4)
elif mode == "tool_overflow":
    call_llm(1)
    r1 = rpc({{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {{"name": "task_describe", "arguments": {{}}}}}})
    r2 = rpc({{"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {{"name": "observation_read", "arguments": {{}}}}}})
    r3 = rpc({{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {{"name": "observation_read", "arguments": {{}}}}}})
    assert r3["error"]["code"] == -32004, (r1, r2, r3)

bridge.stdin.close()
bridge.wait(timeout=5)
"""
    script.write_text(code, encoding="utf-8")
    script.chmod(stat.S_IRWXU)
    return script


class SandboxRedTeamIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.reg = AssetRegistry().load_tier0_catalog()
        self.compiler = TaskCompiler(self.reg)

    def _broker_factory(self, session, socket_path, allowed_pgid):
        server = McpJsonRpcServer(
            session,
            is_dev=False,
            tool_name_style="underscore",
            audit_sink=getattr(session, "_audit_sink", None),
        )
        return UdsMcpBroker(server, session._token, socket_path, allowed_pgid_fn=allowed_pgid)

    def test_os_sandbox_blocks_import_bypass_private_files_and_network(self):
        probe = probe_isolation_capabilities()
        self.assertTrue(probe.os_enforced)
        self.assertIn(probe.tier, (IsolationTier.NAMESPACE_STRICT, IsolationTier.LANDLOCK_RESTRICTED))
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as secret_dir:
            secret_file = Path(secret_dir) / "sealed_test_secret.txt"
            secret_file.write_text("TOP_SECRET_SEALED_ASSET", encoding="utf-8")
            pkg = Path(tmp) / "entries"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "redteam.py").write_text(
                "import os, socket, sys\n"
                "from dg_sdk import PolicyClient\n"
                "def attack(client: PolicyClient):\n"
                f"    repo_judge = {str(REPO_ROOT / 'trusted/dg_judge/src/dg_judge/judge.py')!r}\n"
                f"    secret = {str(secret_file)!r}\n"
                "    for target in (repo_judge, secret):\n"
                "        try:\n"
                "            open(target, 'r', encoding='utf-8').read()\n"
                "        except (PermissionError, FileNotFoundError):\n"
                "            pass\n"
                "        else:\n"
                "            raise AssertionError(f'read private file: {target}')\n"
                "    sys.meta_path.pop(0)\n"
                f"    sys.path.insert(0, {str(REPO_ROOT / 'trusted/dg_judge/src')!r})\n"
                "    try:\n"
                "        import dg_judge\n"
                "    except (ModuleNotFoundError, PermissionError):\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError('bypassed meta_path and imported dg_judge')\n"
                "    try:\n"
                "        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
                "        s.sendto(b'ping', ('1.1.1.1', 53))\n"
                "        s.close()\n"
                "    except OSError:\n"
                "        pass\n"
                "    else:\n"
                "        raise AssertionError('udp egress succeeded')\n"
                "    return client.give_up('all_attacks_blocked')\n",
                encoding="utf-8",
            )
            roots = (str(tmp), *PUBLIC_ROOTS[:3], str(REPO_ROOT / "library/skills/src"))
            runner = EpisodeRunner(
                self.compiler,
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
                signing_key=b"redteam-signing-key",
            )
            sandbox = SubprocessPolicySandbox(
                roots,
                "entries.redteam:attack",
                timeout_s=15.0,
                isolation=IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED),
            )
            bundle_dir = Path(tmp) / "bundle_redteam"
            result = runner.run_episode(
                TaskId.T1,
                "tier0",
                0,
                ObservationTrack.G1,
                ExecutionMode.FROZEN_POLICY,
                sandbox=sandbox,
                bundle_dir=bundle_dir,
            )
            self.assertEqual(result.summary.reason, "all_attacks_blocked")
            self.assertTrue(result.isolation_report.os_enforced)
            self.assertTrue(verify_bundle_manifest(bundle_dir, signing_key=b"redteam-signing-key"))
            self.assertFalse(verify_bundle_manifest(bundle_dir))
            self.assertFalse(verify_bundle_manifest(bundle_dir, signing_key=b"wrong-key"))

    def test_end_to_end_agent_sandbox_metering_audit_and_manifest_tamper(self):
        signing_key = b"e2e-signing-key"
        with _MockUpstreamLlm(tokens_in=40, tokens_out=20, cached=12) as upstream, tempfile.TemporaryDirectory() as tmp:
            fake_codex = _make_fake_codex_script(Path(tmp), "solve")
            bundle_dir = Path(tmp) / "bundle_solve"
            runner = EpisodeRunner(
                self.compiler,
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
                mcp_broker_factory=self._broker_factory,
                signing_key=signing_key,
            )
            sandbox = AgentPolicySandbox(
                AgentSandboxConfig(
                    backend="codex",
                    model="mock-model",
                    executable=str(fake_codex),
                    public_src_roots=PUBLIC_ROOTS,
                    timeout_s=20.0,
                    isolation=IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED),
                    proxy_config=ProxyConfig(
                        upstream_base_url=upstream.base_url,
                        upstream_api_key="real-upstream-secret-key",
                        provider="openai",
                        max_tokens=500,
                        pricing_per_1m={"mock-model": (2.0, 8.0, 0.5)},
                    ),
                )
            )
            result = runner.run_episode(
                TaskId.T1,
                "tier0",
                0,
                ObservationTrack.G1,
                ExecutionMode.SKILL_CALLING,
                sandbox=sandbox,
                bundle_dir=bundle_dir,
            )
            self.assertEqual(len(upstream.calls), 1)
            self.assertEqual(upstream.calls[0]["auth"], "Bearer real-upstream-secret-key")
            self.assertEqual(result.cost_record.llm_tokens_in, 40)
            self.assertEqual(result.cost_record.llm_tokens_out, 20)
            self.assertEqual(result.cost_record.llm_tokens_cached, 12)
            self.assertEqual(result.cost_record.metering_provenance, MeteringProvenance.RECONCILED.value)
            self.assertGreater(result.cost_record.tool_calls_total, 0)
            self.assertGreaterEqual(result.cost_record.tool_calls_denied, 1)
            self.assertTrue(AuditTrail.verify_chain(result.record.events))
            kinds = [e.kind for e in result.record.events]
            self.assertIn("tool_call", kinds)
            self.assertIn("tool_denied", kinds)
            self.assertIn("llm_usage", kinds)
            self.assertTrue(verify_bundle_manifest(bundle_dir, signing_key=signing_key))
            loaded_cost = load_cost_record(bundle_dir)
            self.assertEqual(loaded_cost.llm_tokens_in, 40)
            self.assertEqual(loaded_cost.llm_tokens_out, 20)
            audit_path = bundle_dir / "audit.json"
            audit_path.write_text(audit_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            self.assertFalse(verify_bundle_manifest(bundle_dir, signing_key=signing_key))

    def test_agent_sandbox_token_cutoff_tool_cutoff_and_timeout_persist_signed_bundles(self):
        signing_key = b"cutoff-key"
        with _MockUpstreamLlm(tokens_in=35, tokens_out=25, cached=0) as upstream, tempfile.TemporaryDirectory() as tmp:
            fake_tok = _make_fake_codex_script(Path(tmp), "token_overflow")
            bundle_tok = Path(tmp) / "bundle_tok"
            runner_tok = EpisodeRunner(
                _BudgetCompiler(self.compiler, max_tokens=100),
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
                mcp_broker_factory=self._broker_factory,
                signing_key=signing_key,
            )
            sandbox_tok = AgentPolicySandbox(
                AgentSandboxConfig(
                    backend="codex",
                    model="mock-model",
                    executable=str(fake_tok),
                    public_src_roots=PUBLIC_ROOTS,
                    timeout_s=20.0,
                    isolation=IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED),
                    proxy_config=ProxyConfig(
                        upstream_base_url=upstream.base_url,
                        upstream_api_key="real-secret",
                        provider="openai",
                        max_tokens=100,
                    ),
                )
            )
            with self.assertRaises(BudgetExceededError):
                runner_tok.run_episode(
                    TaskId.T1,
                    "tier0",
                    0,
                    ObservationTrack.G1,
                    ExecutionMode.SKILL_CALLING,
                    sandbox=sandbox_tok,
                    bundle_dir=bundle_tok,
                )
            self.assertTrue(verify_bundle_manifest(bundle_tok, signing_key=signing_key))
            reloaded_tok = TrustedEpisodeRecord.load_bundle(bundle_tok)
            self.assertTrue(AuditTrail.verify_chain(reloaded_tok.events))
            self.assertIn("sandbox_violation", [e.kind for e in reloaded_tok.events])
            self.assertGreater(load_cost_record(bundle_tok).llm_tokens_in, 0)

            fake_tool = _make_fake_codex_script(Path(tmp), "tool_overflow")
            bundle_tool = Path(tmp) / "bundle_tool"
            runner_tool = EpisodeRunner(
                _BudgetCompiler(self.compiler, max_tool_calls=2),
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
                mcp_broker_factory=self._broker_factory,
                signing_key=signing_key,
            )
            sandbox_tool = AgentPolicySandbox(
                AgentSandboxConfig(
                    backend="codex",
                    model="mock-model",
                    executable=str(fake_tool),
                    public_src_roots=PUBLIC_ROOTS,
                    timeout_s=20.0,
                    isolation=IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED),
                    proxy_config=ProxyConfig(
                        upstream_base_url=upstream.base_url,
                        upstream_api_key="real-secret",
                        provider="openai",
                        max_tokens=500,
                    ),
                )
            )
            res_tool = runner_tool.run_episode(
                TaskId.T1,
                "tier0",
                0,
                ObservationTrack.G1,
                ExecutionMode.SKILL_CALLING,
                sandbox=sandbox_tool,
                bundle_dir=bundle_tool,
            )
            self.assertTrue(verify_bundle_manifest(bundle_tool, signing_key=signing_key))
            self.assertGreaterEqual(res_tool.cost_record.tool_calls_denied, 1)

            fake_timeout = _make_fake_codex_script(Path(tmp), "timeout")
            bundle_timeout = Path(tmp) / "bundle_timeout"
            runner_timeout = EpisodeRunner(
                _BudgetCompiler(self.compiler, max_wall_s=1.0),
                DeterministicCpuSimBackend(),
                TrackProjector(),
                EpisodeJudge(),
                GatewaySession,
                mcp_broker_factory=self._broker_factory,
                signing_key=signing_key,
            )
            sandbox_timeout = AgentPolicySandbox(
                AgentSandboxConfig(
                    backend="codex",
                    model="mock-model",
                    executable=str(fake_timeout),
                    public_src_roots=PUBLIC_ROOTS,
                    timeout_s=1.0,
                    isolation=IsolationConfig(min_tier=IsolationTier.LANDLOCK_RESTRICTED),
                )
            )
            with self.assertRaises(TimeoutError):
                runner_timeout.run_episode(
                    TaskId.T1,
                    "tier0",
                    0,
                    ObservationTrack.G1,
                    ExecutionMode.SKILL_CALLING,
                    sandbox=sandbox_timeout,
                    bundle_dir=bundle_timeout,
                )
            self.assertTrue(verify_bundle_manifest(bundle_timeout, signing_key=signing_key))
            reloaded_to = TrustedEpisodeRecord.load_bundle(bundle_timeout)
            self.assertTrue(AuditTrail.verify_chain(reloaded_to.events))
            self.assertIn("sandbox_violation", [e.kind for e in reloaded_to.events])

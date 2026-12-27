import inspect
import json
import math
import os
import re
import selectors
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections import deque
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from dg_contracts import (
    BoundaryViolationError, BudgetExceededError, EpisodeVerdictSummary, ExecutionMode, TaskPublicSpec,
    to_json_dict,
)
from dg_records import (
    AttemptValidity, IsolationReport, MeteringProvenance, TokenUsageRecord,
    TrustedGatewaySession, TrustedMcpBroker,
)

from .isolation import (
    IsolationConfig, RunningPolicy, _public_roots, _runtime_paths, launch_policy, probe_isolation_capabilities,
    select_isolation_plan,
)
from .meter import EpisodeMeter, _load_event
from .proxy import ProxyConfig, TrustedLlmProxy


@dataclass(frozen=True)
class NormalizedAgentEvent:
    kind: str
    summary: str
    tool_name: str = ""
    ok: bool = True
    usage: TokenUsageRecord | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentLaunchPlan:
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    ro_paths: tuple[Path, ...]
    rw_paths: tuple[Path, ...]
    unshare_net: bool
    apply_rlimit_as: bool
    metering_provenance: MeteringProvenance
    stdin_text: str = ""


@dataclass(frozen=True)
class AgentSandboxConfig:
    backend: str
    model: str = ""
    effort: str = ""
    executable: str | None = None
    python_executable: str | None = None
    public_src_roots: tuple[str, ...] = ()
    timeout_s: float = 120.0
    memory_bytes: int = 2 << 30
    isolation: IsolationConfig = field(default_factory=IsolationConfig)
    proxy_config: ProxyConfig | None = None
    auth_source_file: str | Path | None = None
    is_eval: bool = True
    allow_shell_in_coding: bool = True
    prompt_override: str | None = None
    persistent_home: Path | None = None
    resume_thread_id: str | None = None
    persistent_workspace: Path | None = None

    def __post_init__(self) -> None:
        persistence = (self.persistent_home, self.resume_thread_id, self.persistent_workspace)
        if self.is_eval and any(value is not None for value in persistence):
            raise ValueError("persistent sessions are forbidden during evaluation")
        thread = self.resume_thread_id
        if thread is not None and (not thread.strip() or thread.startswith("-")):
            raise ValueError("invalid resume thread ID")


class PolicyAgentAdapter(Protocol):
    backend_kind: str

    def prepare_launch(self, task_spec: TaskPublicSpec, *, ephemeral_home: Path, workspace_dir: Path,
                       mcp_socket_path: Path, proxy_url: str | None = None, proxy_token: str = "",
                       max_wall_s: float | None = None) -> AgentLaunchPlan: ...

    def parse_stdout_line(self, line: str) -> tuple[NormalizedAgentEvent, ...]: ...

    def build_summary(self, task_spec: TaskPublicSpec, events: Iterable[NormalizedAgentEvent],
                      exit_code: int, last_message: str) -> EpisodeVerdictSummary: ...


def _write(path: Path, data: dict | str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf8")
    path.chmod(0o600)


def _bridge_environment(base: Path, config: AgentSandboxConfig, deadline: float) -> AgentSandboxConfig:
    if not config.public_src_roots:
        return config
    roots = list(map(str, _public_roots(config.public_src_roots)))
    prefix = base / "bridge"
    python = config.python_executable or sys.executable
    options = [] if config.is_eval else ["--system-site-packages"]
    subprocess.run([python, "-I", "-B", "-m", "venv", "--without-pip", "--symlinks", *options, str(prefix)],
                   check=True, env={"PATH": "/usr/bin:/bin"}, capture_output=True,
                   timeout=max(.01, deadline - time.monotonic()))
    site, = (prefix / "lib").glob("python*/site-packages")
    _write(site / "dg_public.pth", "\n".join(roots) + "\n")
    return replace(config, python_executable=str(prefix / "bin" / "python"))


def _check_coding_path(path: Path) -> None:
    root = Path(__file__).resolve().parents[4]
    resolved = path.resolve()
    private = ("trusted", "assets", "governance", "checks", "library")
    if root.is_relative_to(resolved) or any(resolved.is_relative_to(root / name) for name in private):
        raise BoundaryViolationError("private repository path in coding sandbox")


_PROXY_URL_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_NO_PROXY_VARS = ("NO_PROXY", "no_proxy")
_CA_PATH_VARS = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
_TRUSTED_CA_ROOTS = (Path("/etc"), Path("/usr"), Path("/var/lib/ca-certificates"))
_EXPANDUSER_RE = re.compile(r"""expanduser\(\s*["']([^"']+)["']\s*\)""")


def _is_elf_executable(path: Path) -> bool:
    try:
        if not path.is_file() or not os.access(path, os.X_OK):
            return False
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _unwrap_script_binary(binary: Path, backend_kind: str) -> Path:
    try:
        if binary.stat().st_size > 16384:
            return binary
        raw = binary.read_bytes()
    except OSError:
        return binary
    if not raw.startswith(b"#!"):
        return binary
    text = raw.decode("utf-8", errors="ignore")
    home = str(Path.home())
    candidates: list[Path] = []
    for base in _EXPANDUSER_RE.findall(text):
        root = Path(os.path.expanduser(base))
        candidates.extend((root / "bin" / backend_kind, root / backend_kind))
    pattern = re.compile(rf"""["']?((?:~|\$\{{?HOME\}}?|/)[^\s"']+/{re.escape(backend_kind)})["']?""")
    for match in pattern.findall(text):
        expanded = match.replace("${HOME}", home).replace("$HOME", home)
        candidates.append(Path(os.path.expanduser(expanded)))
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved != binary and _is_elf_executable(resolved):
            return resolved
    return binary


def _host_network_env() -> tuple[dict[str, str], tuple[Path, ...]]:
    forwarded: dict[str, str] = {}
    extra_ro: list[Path] = []
    for key in _PROXY_URL_VARS:
        value = os.environ.get(key, "").strip()
        if not value or any(ch in value for ch in ("\r", "\n")):
            continue
        try:
            parsed = urlsplit(value)
        except ValueError:
            continue
        if (parsed.scheme in ("http", "https", "socks5", "socks5h") and parsed.hostname
                and parsed.username is None and parsed.password is None):
            forwarded[key] = value
    for key in _NO_PROXY_VARS:
        value = os.environ.get(key, "").strip()
        if value and value.isascii() and not any(ch in value for ch in ("\r", "\n")):
            forwarded[key] = value
    for key in _CA_PATH_VARS:
        value = os.environ.get(key, "").strip()
        if not value:
            continue
        try:
            resolved = Path(value).resolve(strict=True)
        except OSError:
            continue
        if (resolved.is_file() or resolved.is_dir()) and any(
                resolved.is_relative_to(root) for root in _TRUSTED_CA_ROOTS):
            forwarded[key] = str(resolved)
            extra_ro.append(resolved)
    return forwarded, tuple(extra_ro)


def _resolve_binary(backend_kind: str, executable: str | None) -> tuple[Path, tuple[Path, ...]]:
    exe = executable or shutil.which(backend_kind)
    if not exe:
        raise FileNotFoundError(backend_kind)
    binary = Path(shutil.which(exe) or exe).resolve(strict=True)
    if executable is None:
        binary = _unwrap_script_binary(binary, backend_kind)
    extras: list[Path] = []
    if backend_kind == "codex":
        for helper in ("codex-code-mode-host", "codex-exec-server"):
            sibling = binary.parent / helper
            if sibling.is_file():
                extras.append(sibling.resolve(strict=True))
    return binary, tuple(extras)


class _Adapter:
    backend_kind: str

    def __init__(self, config: AgentSandboxConfig | None = None, *, meter: EpisodeMeter | None = None):
        self.config = config or AgentSandboxConfig(self.backend_kind)
        self._outer_isolated = False
        self._bridge_isolated = False
        self.last_thread_id: str | None = None
        self.meter = meter or EpisodeMeter(self.backend_kind, self.config.model)

    def prepare_launch(self, task_spec: TaskPublicSpec, *, ephemeral_home: Path, workspace_dir: Path,
                       mcp_socket_path: Path, proxy_url: str | None = None, proxy_token: str = "",
                       max_wall_s: float | None = None) -> AgentLaunchPlan:
        cfg = self.config
        home = ephemeral_home
        if not cfg.is_eval:
            for path in (home, workspace_dir):
                _check_coding_path(path)
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        workspace_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        binary, extra_binaries = _resolve_binary(self.backend_kind, cfg.executable)
        python = cfg.python_executable or sys.executable
        roots = _public_roots(cfg.public_src_roots)
        python_flag = "-I" if not roots or self._bridge_isolated else "-P"
        bridge = {"command": python, "args": [python_flag, "-B", "-m", "dg_sdk.mcp_bridge",
                                               "--socket", str(mcp_socket_path)],
                  "env": {"PYTHONPATH": os.pathsep.join(map(str, roots))}}
        env = {"HOME": str(home), "SHELL": "/bin/sh", "PATH": "/usr/bin:/bin", "XDG_CONFIG_HOME": str(home / ".config"),
               "TMPDIR": str(home / "tmp"), "LANG": "C.UTF-8"}
        if not cfg.is_eval:
            env["PATH"] = str(Path(python).parent) + os.pathsep + env["PATH"]
        extra_ca_paths: tuple[Path, ...] = ()
        if not proxy_url and not cfg.isolation.require_network_isolation:
            net_env, extra_ca_paths = _host_network_env()
            env.update(net_env)
        (home / "tmp").mkdir(exist_ok=True)
        coding = cfg.allow_shell_in_coding and task_spec.mode in (
            ExecutionMode.SINGLE_TURN_CODING, ExecutionMode.MULTI_TURN_CODING)
        prompt = cfg.prompt_override if cfg.prompt_override is not None else (
            "Use the dg_eval tools to perform this task. " + json.dumps(to_json_dict(task_spec)))
        wall = min(cfg.timeout_s, task_spec.budget.max_wall_s, max_wall_s if max_wall_s is not None else math.inf)
        argv, auth_path = self._configure(home, workspace_dir, env, bridge, prompt, coding, wall, proxy_url, proxy_token)
        if not proxy_url and cfg.auth_source_file:
            source = Path(cfg.auth_source_file)
            if source.is_symlink() or not source.is_file():
                raise BoundaryViolationError("expected a single regular auth file")
            auth_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if source.absolute() != auth_path.absolute():
                if cfg.persistent_home is not None:
                    auth_path.unlink(missing_ok=True)
                shutil.copyfile(source, auth_path)
                auth_path.chmod(0o600)
        runtime = list(map(Path, _runtime_paths(python)))
        if not cfg.is_eval:
            interpreter = Path(python)
            prefix = interpreter.parent.parent
            base_bin = interpreter.resolve().parent
            if (prefix / "pyvenv.cfg").is_file() and base_bin.name == "bin":
                runtime = [prefix, base_bin.parent]
            elif base_bin.name == "bin":
                runtime.append(interpreter.parent / "python3")
            for path in (*runtime, *roots):
                _check_coding_path(path)
        readonly = [binary, *extra_binaries, *extra_ca_paths, *runtime, *roots]
        writable = [home, mcp_socket_path]
        (writable if coding else readonly).append(workspace_dir)
        provenance = MeteringProvenance.RECONCILED if proxy_url else MeteringProvenance.CLI_STREAM
        return AgentLaunchPlan((str(binary), *argv), workspace_dir, env, tuple(readonly), tuple(writable),
                               cfg.isolation.require_network_isolation, False, provenance,
                               prompt if self.backend_kind == "codex" else "")

    def _options(self) -> list[str]:
        return [value for key, arg in (("--model", self.config.model), ("--effort", self.config.effort))
                if arg for value in (key, arg)]

    def parse_stdout_line(self, line: str) -> tuple[NormalizedAgentEvent, ...]:
        raw = _load_event(line)
        if raw is None:
            return ()
        if self.backend_kind == "codex" and raw.get("type") == "thread.started":
            thread_id = raw.get("thread_id")
            if isinstance(thread_id, str) and thread_id.strip() and not thread_id.startswith("-"):
                self.last_thread_id = thread_id
        parse = {"codex": self.meter.parse_codex_jsonl_line, "agy": self.meter.parse_agy_stream_line,
                 "claude": self.meter.parse_claude_stream_line}[self.backend_kind]
        usage = parse(line)
        event_name = raw.get("event")
        if self.backend_kind == "agy" and isinstance(event_name, str):
            payload = raw.get(event_name)
            if isinstance(payload, dict):
                if event_name == "result":
                    status = str(payload.get("status", "SUCCESS"))
                    text = payload.get("response") or payload.get("error") or status
                    ok = status == "SUCCESS"
                    return (NormalizedAgentEvent("result", str(text)[:2048], "", ok, usage, raw),)
                kind = str(payload.get("step_type") or event_name)
                text = payload.get("text_delta") or payload.get("text") or kind
                tool = payload.get("tool_name") or payload.get("name") or ""
                ok = str(payload.get("state", "")).upper() != "ERROR"
                return (NormalizedAgentEvent(kind, str(text)[:2048], str(tool), ok, usage, raw),)
        item = raw.get("item") or raw.get("message") or raw
        if not isinstance(item, dict):
            item = raw
        kind = str(item.get("type") or raw.get("type", "event"))
        text = item.get("text") or raw.get("result") or kind
        tool = item.get("tool") or item.get("tool_name") or item.get("name") or ""
        ok = not raw.get("is_error") and kind not in ("error", "turn.failed")
        return (NormalizedAgentEvent(kind, str(text)[:2048], str(tool), ok, usage, raw),)

    def build_summary(self, task_spec: TaskPublicSpec, events: Iterable[NormalizedAgentEvent],
                      exit_code: int, last_message: str) -> EpisodeVerdictSummary:
        failed = bool(exit_code) or any(not event.ok for event in events)
        reason = "agent_failed" if failed else "pending_judgment"
        return EpisodeVerdictSummary(task_spec.episode_handle, task_spec.task_id, False, reason, failed, 0,
                                     {"exit_code": exit_code, "has_last_message": bool(last_message)})


_CODEX_PROVIDER_KEYS = (
    "name", "base_url", "wire_api", "requires_openai_auth", "supports_websockets",
    "request_max_retries", "stream_max_retries", "stream_idle_timeout_ms", "query_params",
)


def _toml_scalar(value: Any) -> str | None:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and not any(ch in value for ch in ("\r", "\n")):
        return json.dumps(value)
    return None


def _host_codex_provider_lines(auth_source_file: str | Path | None) -> list[str]:
    if not auth_source_file:
        return []
    config_path = Path(auth_source_file).parent / "config.toml"
    try:
        if config_path.is_symlink() or not config_path.is_file() or config_path.stat().st_size > 262144:
            return []
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    provider = raw.get("model_provider")
    providers = raw.get("model_providers")
    if not isinstance(provider, str) or not provider.strip() or not isinstance(providers, dict):
        return []
    section = providers.get(provider)
    if not isinstance(section, dict):
        return []
    base_url = section.get("base_url")
    if base_url is not None:
        if not isinstance(base_url, str):
            return []
        try:
            parsed = urlsplit(base_url)
        except ValueError:
            return []
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None):
            return []
    lines = [f"model_provider = {json.dumps(provider)}", f"[model_providers.{json.dumps(provider)}]"]
    nested: list[str] = []
    for key in _CODEX_PROVIDER_KEYS:
        if key not in section:
            continue
        value = section[key]
        if key == "query_params":
            if isinstance(value, dict):
                pairs = []
                for k, v in value.items():
                    rendered = _toml_scalar(v)
                    if isinstance(k, str) and k and rendered is not None:
                        pairs.append(f"{json.dumps(k)} = {rendered}")
                if pairs:
                    nested.append(f"[model_providers.{json.dumps(provider)}.query_params]")
                    nested.extend(pairs)
            continue
        rendered = _toml_scalar(value)
        if rendered is not None:
            lines.append(f"{key} = {rendered}")
    return [*lines, *nested] if len(lines) > 2 else []


class CodexAgentAdapter(_Adapter):
    backend_kind = "codex"

    def _configure(self, home, workspace, env, bridge, prompt, coding, wall, proxy_url, token):
        env["CODEX_HOME"] = str(home)
        lines = ['web_search = "disabled"'] if self.config.is_eval else []
        if proxy_url:
            env["OPENAI_API_KEY"] = token
            lines.extend(['model_provider = "dg_proxy"', "[model_providers.dg_proxy]", 'name = "dg_proxy"',
                          "base_url = " + json.dumps(proxy_url.rstrip("/") + "/v1"),
                          'env_key = "OPENAI_API_KEY"', 'wire_api = "responses"'])
        elif not self.config.isolation.require_network_isolation:
            lines.extend(_host_codex_provider_lines(self.config.auth_source_file))
        lines.extend(["[mcp_servers.dg_eval]", "command = " + json.dumps(bridge["command"]),
                      "args = " + json.dumps(bridge["args"]), "[mcp_servers.dg_eval.env]",
                      "PYTHONPATH = " + json.dumps(bridge["env"]["PYTHONPATH"])])
        persistent = self.config.persistent_home is not None
        if persistent:
            (home / "config.toml").unlink(missing_ok=True)
            (home / "last_message.txt").unlink(missing_ok=True)
        _write(home / "config.toml", "\n".join(lines) + "\n")
        sandbox = (["--dangerously-bypass-approvals-and-sandbox"] if self._outer_isolated
                   else ["-s", "workspace-write" if coding else "read-only"])
        thread = self.config.resume_thread_id if persistent else None
        args = ["exec", "-C", str(workspace), *sandbox]
        if thread:
            args.append("resume")
        if not persistent:
            args.append("--ephemeral")
        args.extend(["--ignore-rules", "--skip-git-repo-check", "--json", "-c", 'approval_policy="never"'])
        if self.config.model:
            args.extend(["-m", self.config.model])
        if self.config.effort:
            args.extend(["-c", "model_reasoning_effort=" + json.dumps(self.config.effort)])
        args.extend(["-o", str(home / "last_message.txt")])
        if thread:
            args.append(thread)
        return [*args, "-"], home / "auth.json"


class AgyAgentAdapter(_Adapter):
    backend_kind = "agy"

    def _configure(self, home, workspace, env, bridge, prompt, coding, wall, proxy_url, token):
        folder = home / ".gemini" / "antigravity-cli"
        config_dir = home / ".gemini" / "config"
        mcp_doc = {"mcpServers": {"dg_eval": bridge}}
        _write(folder / "mcp_config.json", mcp_doc)
        _write(config_dir / "mcp_config.json", mcp_doc)
        _write(config_dir / ".migrated", "1\n")
        permissions = {"allow": ["mcp__dg_eval__*", "dg_eval", "call_mcp_tool(*)"],
                       "deny": [] if coding else ["command(*)", "Bash", "Write", "Edit", "run_command",
                                                  "write_to_file", "replace_file_content",
                                                  "multi_replace_file_content"]}
        settings = home / "settings.json"
        _write(settings, {"permissions": permissions})
        if proxy_url:
            env.update(GEMINI_API_KEY=token, GOOGLE_GEMINI_BASE_URL=proxy_url)
        sandbox = [] if self._outer_isolated else ["--sandbox"]
        args = [*sandbox, "--disable-slash-commands", "--output-format", "stream-json", "--print-timeout",
                f"{max(1, math.ceil(wall))}s", "--settings", str(settings), *self._options(), "-p", prompt]
        return args, folder / Path(self.config.auth_source_file or "antigravity-oauth-token").name


class ClaudeAgentAdapter(_Adapter):
    backend_kind = "claude"

    def _configure(self, home, workspace, env, bridge, prompt, coding, wall, proxy_url, token):
        mcp = home / "mcp_config.json"
        _write(mcp, {"mcpServers": {"dg_eval": bridge}})
        args = ["-p"]
        if proxy_url:
            args.append("--bare")
            env.update(ANTHROPIC_BASE_URL=proxy_url, ANTHROPIC_API_KEY=token)
        args.extend(["--verbose", "--output-format", "stream-json", "--strict-mcp-config", "--mcp-config",
                     str(mcp)])
        if not coding:
            args.extend(["--tools", ""])
        args.extend(["--permission-mode", "dontAsk", "--allowedTools", "mcp__dg_eval__*",
                     *self._options(), "--", prompt])
        return args, home / ".claude" / ".credentials.json"


def _rss_bytes(child: RunningPolicy) -> int:
    rss = 0
    try:
        namespace = child.pid_ns_inode()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                if namespace is None:
                    if not child.owns_pid(int(entry.name)):
                        continue
                else:
                    st = (entry / "ns/pid").stat()
                    if (st.st_dev, st.st_ino) != namespace:
                        continue
                rss += int((entry / "statm").read_bytes().split()[1])
            except (OSError, ValueError, IndexError):
                continue
    except (OSError, ValueError):
        return 0
    return rss * os.sysconf("SC_PAGE_SIZE")


def _last_message(path: Path) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                return os.read(fd, 4096).decode(errors="replace")
        finally:
            os.close(fd)
    except OSError:
        pass
    return ""


def _monitor(child: RunningPolicy, adapter: PolicyAgentAdapter, plan: AgentLaunchPlan, meter: EpisodeMeter,
             deadline: float, memory: int, tokens: int, exhausted: threading.Event,
             audit_sink: Callable | None,
             on_usage: Callable[[TokenUsageRecord], None]) -> tuple[int, list[NormalizedAgentEvent]]:
    proc = child.proc
    events = deque(maxlen=32)
    had_error = False
    pending = memoryview(plan.stdin_text.encode())
    buffer = bytearray()
    next_sample = 0.

    def consume(line: bytes) -> None:
        nonlocal had_error
        for event in adapter.parse_stdout_line(line.decode(errors="replace")):
            had_error |= not event.ok
            if event.usage and meter.provenance == MeteringProvenance.CLI_STREAM:
                on_usage(event.usage)
            events.append(replace(event, raw={}))
            if audit_sink and (event.tool_name or not event.ok):
                audit_sink("agent_behavior", {"kind": event.kind[:128], "tool": event.tool_name[:128], "ok": event.ok})
            if exhausted.is_set() or tokens and meter.total_tokens > tokens:
                raise BudgetExceededError("token_budget_exhausted")

    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        if pending:
            selector.register(proc.stdin, selectors.EVENT_WRITE)
        else:
            proc.stdin.close()
        while selector.get_map() or proc.poll() is None:
            now = time.monotonic()
            if exhausted.is_set():
                raise BudgetExceededError("token_budget_exhausted")
            if now >= deadline:
                raise TimeoutError("agent wall time exceeded")
            if not plan.apply_rlimit_as and memory and now >= next_sample:
                if _rss_bytes(child) > memory:
                    raise MemoryError("agent memory limit exceeded")
                next_sample = now + .02
            for key, mask in selector.select(min(.02, deadline - now)):
                if mask == selectors.EVENT_WRITE:
                    try:
                        pending = pending[os.write(key.fd, pending[:4096]):]
                    except BrokenPipeError:
                        pending = pending[:0]
                    if not pending:
                        selector.unregister(proc.stdin)
                        proc.stdin.close()
                    continue
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(proc.stdout)
                    if buffer:
                        consume(bytes(buffer))
                    continue
                buffer.extend(chunk)
                if len(buffer) > 4 << 20:
                    raise BoundaryViolationError("agent stream line too long")
                while (end := buffer.find(b"\n")) >= 0:
                    consume(bytes(buffer[:end]))
                    del buffer[:end + 1]
    if had_error and all(event.ok for event in events):
        events.append(NormalizedAgentEvent("error", "agent_failed", ok=False))
    return proc.wait(), list(events)


class AgentPolicySandbox:
    def __init__(self, config: AgentSandboxConfig):
        self.config = config
        self._adapter = {"codex": CodexAgentAdapter, "agy": AgyAgentAdapter, "claude": ClaudeAgentAdapter}[config.backend]
        self.last_thread_id: str | None = None
        self.last_meter: EpisodeMeter | None = None
        self.last_isolation_report: IsolationReport | None = None
        self.last_validity: AttemptValidity | None = None
        self.last_stderr_tail = ""

    def run(self, session: TrustedGatewaySession, *, max_wall_s: float | None = None,
            mcp_broker_factory: Callable[..., TrustedMcpBroker] | None = None,
            audit_sink: Callable | None = None) -> EpisodeVerdictSummary:
        cfg = self.config
        self.last_stderr_tail = ""
        self.last_thread_id = None
        self.last_validity = self.last_isolation_report = self.last_meter = None
        start = time.monotonic()
        report = select_isolation_plan(cfg.isolation, probe_isolation_capabilities(), is_eval=cfg.is_eval)
        if cfg.proxy_config and cfg.isolation.require_network_isolation:
            raise BoundaryViolationError("loopback proxy unavailable in a separate network namespace")
        if mcp_broker_factory is None:
            raise BoundaryViolationError("MCP broker factory required")
        spec = getattr(session, "_spec", None) or getattr(session, "spec", None) or session.describe_task()
        wall = min(cfg.timeout_s, spec.budget.max_wall_s, math.inf if max_wall_s is None else max_wall_s)
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError("invalid wall time")
        proxy_cfg = cfg.proxy_config
        limits = (spec.budget.max_tokens, proxy_cfg.max_tokens if proxy_cfg else 0)
        tokens = min((n for n in limits if n), default=0)
        provenance = MeteringProvenance.RECONCILED if proxy_cfg else MeteringProvenance.CLI_STREAM
        meter = EpisodeMeter(cfg.backend, cfg.model, provenance, proxy_cfg.pricing_per_1m if proxy_cfg else None,
                             max_tokens=tokens)
        self.last_meter = meter
        child = None
        ready = threading.Event()
        exhausted = threading.Event()
        failure = "agent_failed"

        def allowed_pgid() -> int | None:
            ready.wait(timeout=min(.1, wall))
            return child.child_pid if child and child.proc.poll() is None else None

        def on_budget_exceeded(reason: str) -> None:
            if not exhausted.is_set():
                exhausted.set()
                session.revoke()

        record = getattr(session, "record_token_usage", None)
        split_counts = False
        if record is not None:
            try:
                inspect.signature(record).bind(0)
            except TypeError:
                split_counts = True
        reported: dict[int, tuple[int, int]] = {}
        usage_lock = threading.Lock()

        def record_usage(turn: TokenUsageRecord) -> None:
            with usage_lock:
                if record is not None:
                    previous_in, previous_out = reported.get(turn.turn_id, (0, 0))
                    incoming = turn.input_tokens - previous_in
                    outgoing = turn.output_tokens - previous_out
                    reported[turn.turn_id] = turn.input_tokens, turn.output_tokens
                    try:
                        if split_counts:
                            record(incoming, outgoing)
                        else:
                            record(incoming + outgoing)
                    except BudgetExceededError:
                        on_budget_exceeded("token_budget_exhausted")
                if tokens and meter.total_tokens > tokens:
                    on_budget_exceeded("token_budget_exhausted")

        def proxy_usage(turn: TokenUsageRecord) -> None:
            record_usage(meter.record_usage(turn))

        try:
            with ExitStack() as stack:
                base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                adapter = self._adapter(_bridge_environment(base, cfg, start + wall), meter=meter)
                adapter._outer_isolated = report.os_enforced and report.fs_confined
                adapter._bridge_isolated = True
                socket_path = base / "dg.sock"
                broker = mcp_broker_factory(session, socket_path, allowed_pgid)
                stack.callback(broker.close)
                socket_path = broker.start()
                cpu = cfg.isolation.cpu_seconds
                isolation = replace(cfg.isolation, apply_rlimit_as=False, memory_bytes=cfg.memory_bytes,
                                    cpu_seconds=max(cpu, math.ceil(wall) * 8) if cpu and cpu > 0 else cpu,
                                    max_nofile=max(cfg.isolation.max_nofile, 4096))
                url = None
                token = ""
                if proxy_cfg:
                    if not report.capabilities.get("landlock_canary") or report.landlock_abi < 4 or not report.seccomp_enabled:
                        raise BoundaryViolationError("proxy requires TCP and UDP confinement")
                    proxy = TrustedLlmProxy(replace(proxy_cfg, max_tokens=tokens), proxy_usage, on_budget_exceeded)
                    stack.callback(proxy.close)
                    url = proxy.start()
                    token = proxy.ephemeral_token
                    isolation = replace(isolation, allowed_tcp_ports=(proxy.port,), block_udp=True)
                home = (cfg.persistent_home or base / "home").absolute()
                workspace = (cfg.persistent_workspace or base / "workspace").absolute()
                plan = adapter.prepare_launch(spec, ephemeral_home=home, workspace_dir=workspace,
                                              mcp_socket_path=socket_path, proxy_url=url, proxy_token=token,
                                              max_wall_s=wall)
                report = replace(report, network_isolated=plan.unshare_net)
                self.last_isolation_report = report
                with launch_policy(list(plan.argv), plan.cwd, plan.env, plan.ro_paths, plan.rw_paths, isolation,
                                   report, restrict_tcp=bool(proxy_cfg or isolation.allowed_tcp_ports)) as child:
                    ready.set()
                    try:
                        code, events = _monitor(child, adapter, plan, meter, start + wall, cfg.memory_bytes,
                                                tokens, exhausted, audit_sink, record_usage)
                    finally:
                        self.last_thread_id = adapter.last_thread_id
                last_message = _last_message(home / "last_message.txt") if cfg.backend == "codex" else ""
            if exhausted.is_set() or tokens and meter.total_tokens > tokens:
                raise BudgetExceededError("token_budget_exhausted")
            if code:
                raise RuntimeError(f"agent exited with status {code}")
            summary = adapter.build_summary(spec, events, code, last_message)
            failure = "" if not summary.terminated_early else summary.reason
            return summary
        except BudgetExceededError as exc:
            failure = str(exc) or "token_budget_exhausted"
            on_budget_exceeded(failure)
            raise
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            failure = "timeout"
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError("agent wall time exceeded") from exc
            raise
        except MemoryError:
            failure = "memory_exceeded"
            raise
        finally:
            ready.set()
            if child:
                self.last_stderr_tail = child.stderr_tail
            counts = session.tool_call_counts() if hasattr(session, "tool_call_counts") else {}
            self.last_validity = meter.build_validity(isolation_tier=report.tier, gateway_tool_counts=counts,
                                                      reason=failure)
            if audit_sink:
                for turn in meter.turns:
                    audit_sink("llm_usage", {"turn_id": turn.turn_id, "provenance": turn.provenance.value,
                                             "input_tokens": turn.input_tokens, "output_tokens": turn.output_tokens})

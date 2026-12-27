import json
import math
import os
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

from dg_contracts import (
    EpisodeVerdictSummary, GatewayEndpoint, UnauthorizedToolError,
    action_chunk_from_dict, to_json_dict, verdict_summary_from_dict,
)
from dg_records import IsolationReport

from .isolation import (
    IsolationConfig, _public_roots, _runtime_paths, launch_policy, probe_isolation_capabilities, select_isolation_plan,
)

_BLOCKED_MODULES = (
    "trusted",
    "dg_records",
    "dg_assets",
    "dg_tasks",
    "dg_sim",
    "dg_observe",
    "dg_judge",
    "dg_gateway",
    "dg_runner",
    "omni",
    "pxr",
    "isaacsim",
    "isaaclab",
    "carb",
    "warp",
    "newton",
    "mujoco",
    "mujoco_warp",
    "checks",
    "governance",
    "tests",
)
_BOOT = (
    "import importlib.abc, pathlib, sys\n"
    "blocked = set(sys.argv[3].split(','))\n"
    "class _Deny(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, fullname, path=None, target=None):\n"
    "        if fullname.split('.')[0] in blocked:\n"
    "            raise ModuleNotFoundError(f'blocked in sandbox: {fullname}')\n"
    "        return None\n"
    "sys.path[:] = [p for p in sys.argv[1].split(':') if p] + "
    "[p for p in sys.path if 'trusted' not in pathlib.Path(p).parts]\n"
    "sys.meta_path.insert(0, _Deny())\n"
    "from dg_sdk.sandbox_worker import main\n"
    "sys.exit(main(['--entrypoint', sys.argv[2]]))"
)
_MAX_LINE = 1 << 20


def _reply(session, request):
    op = request.get("op")
    try:
        if op == "describe_task":
            value = session.describe_task()
        elif op == "read_observation":
            value = session.read_observation()
        elif op == "submit_action":
            value = session.submit_action(action_chunk_from_dict(request["chunk"]))
        elif op == "give_up":
            if not isinstance(request["reason"], str):
                raise ValueError("invalid reason")
            value = session.give_up(request["reason"])
        else:
            raise UnauthorizedToolError("unknown operation")
        return {"op": op, "ok": True, "result": to_json_dict(value)}
    except Exception as exc:
        return {"op": op, "ok": False, "error": str(exc), "error_type": type(exc).__name__}


def _exchange(proc, session):
    while True:
        line = proc.stdout.readline(_MAX_LINE + 1)
        if not line or len(line) > _MAX_LINE or not line.endswith(b"\n"):
            raise RuntimeError("worker missing response or message too large")
        request = json.loads(line)
        if not isinstance(request, dict):
            raise RuntimeError("invalid worker message")
        if request.get("op") == "worker_done":
            if request.get("ok") is not True:
                raise RuntimeError(request.get("error", "policy failed"))
            return verdict_summary_from_dict(request["summary"])
        reply = json.dumps(_reply(session, request), allow_nan=False)
        proc.stdin.write((reply + "\n").encode())
        proc.stdin.flush()


class SubprocessPolicySandbox:
    def __init__(self, public_src_roots, entrypoint: str, timeout_s=30.0, memory_bytes=1 << 30,
                 python_executable: str | Path | None = None, *,
                 isolation: IsolationConfig | None = None, is_eval: bool = True):
        self._config = isolation or IsolationConfig(memory_bytes=memory_bytes, cpu_seconds=math.ceil(timeout_s) + 1)
        self._is_eval = is_eval
        self.last_isolation_report: IsolationReport | None = None
        self.last_stderr_tail = ""
        self._roots = tuple(map(str, _public_roots(public_src_roots)))
        self._entrypoint = entrypoint
        self._timeout = timeout_s
        self._memory = memory_bytes
        self._python = str(python_executable) if python_executable is not None else (
            os.environ.get("DG_POLICY_PYTHON") or sys.executable
        )

    def run(
        self,
        session: GatewayEndpoint,
        *,
        max_wall_s: float | None = None,
    ) -> EpisodeVerdictSummary:
        budget_wall_s = max_wall_s
        self.last_stderr_tail = ""
        self.last_isolation_report = None
        if budget_wall_s is None and hasattr(session, "peek_budget"):
            budget_wall_s = session.peek_budget().max_wall_s
        if budget_wall_s is None:
            spec = getattr(session, "_spec", None)
            if spec is not None and getattr(spec, "budget", None) is not None:
                budget_wall_s = spec.budget.max_wall_s
            else:
                budget_wall_s = session.describe_task().budget.max_wall_s
        timeout = min(self._timeout, budget_wall_s)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid timeout")
        command = [
            self._python, "-I", "-B", "-c", _BOOT,
            ":".join(self._roots), self._entrypoint, ",".join(_BLOCKED_MODULES),
        ]
        limits = [limit for limit in (self._memory, self._config.memory_bytes) if limit is not None]
        cpu = self._config.cpu_seconds
        config = replace(self._config, memory_bytes=min(limits, default=None),
                         cpu_seconds=min(cpu, math.ceil(timeout) + 1) if cpu is not None else None)
        report = select_isolation_plan(config, probe_isolation_capabilities(), is_eval=self._is_eval)
        if not report.network_isolated and report.seccomp_enabled:
            config = replace(config, block_udp=True)
        self.last_isolation_report = report
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        ro = (*self._roots, *_runtime_paths(self._python))
        with tempfile.TemporaryDirectory() as directory:
            worker = None
            try:
                with launch_policy(command, Path(directory), env, ro, [directory], config, report,
                                   restrict_tcp=report.landlock_abi >= 4 and report.os_enforced) as worker:
                    expired = threading.Event()

                    def expire():
                        expired.set()
                        worker.kill()

                    timer = threading.Timer(timeout, expire)
                    timer.start()
                    try:
                        summary = _exchange(worker.proc, session)
                        worker.proc.stdin.close()
                        if worker.proc.wait() != 0:
                            raise RuntimeError("worker exited unsuccessfully")
                        return summary
                    finally:
                        timer.cancel()
                        timer.join()
                        if expired.is_set():
                            raise TimeoutError("policy wall time exceeded")
            finally:
                if worker is not None:
                    self.last_stderr_tail = worker.stderr_tail

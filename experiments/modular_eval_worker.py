"""Single-attempt worker for a dedicated, trusted modular evaluation process."""

import hashlib
import math
import secrets
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import isaac_rpc_bridge as bridge
import modular_eval_operator as operator
from cap_scene_shared import t5_options
from dg_contracts import ExecutionMode
from dg_sim import IsaacPhysxBackend
from eval_sharded import FrozenCase
from modular_eval import LIMIT, digest


class WorkerError(RuntimeError):
    """A quarantined dispatch. No policy or scene diagnostics leave this process."""


def _source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Worker(bridge.WarmSimEpisodeHost):
    """Own a warm simulator in the evaluator. Do not expose a bridge listener."""

    def __init__(self, sim: IsaacPhysxBackend, out_dir: Path, policy_dir: Path,
                 policy_python: str, *, wall_s: float):
        if (not isinstance(sim, IsaacPhysxBackend) or not policy_python
                or type(wall_s) not in (float, int) or not math.isfinite(wall_s) or wall_s <= 0):
            raise ValueError("invalid evaluation configuration")
        super().__init__(sim, "isaac", out_dir, secrets.token_hex(32), episode_timeout_s=wall_s,
                         allow_sealed_test_eval=True, policy_dir=policy_dir, policy_python=policy_python)
        self._serial = threading.Lock()
        self._issued: set[str] = set()
        self._activating = False

    def handle(self, req: dict[str, Any], *, owner_id: str) -> dict[str, Any]:
        return {"ok": False, "error_type": "BoundaryViolationError"}

    def _activate_episode(self, **kwargs: Any) -> dict:
        self._activating = True
        return super()._activate_episode(**kwargs)

    def versions(self) -> operator.Versions:
        info = bridge.compute_server_compatibility_info()
        isaac = bridge.isaac_version()
        policy = bridge.digest(self._frozen_files)
        if (not self.allow_sealed_test_eval or self.engine != "isaac" or policy != self._submission_id
                or not isaac or isaac == "unknown" or info["source_rev"] in ("", "unknown")):
            raise WorkerError("unverified evaluation environment")
        simulator = digest(dict(engine=self.engine, isaac=isaac, physics=info["physics_digest"],
                                revision=info["source_rev"]))
        protocol = digest(dict(compatibility=info, wall_s=self.episode_timeout_s,
                               bridge=_source_digest(Path(bridge.__file__)),
                               worker=_source_digest(Path(__file__)),
                               operator=_source_digest(Path(operator.__file__))))
        return operator.Versions(policy, simulator, protocol)

    def execute(self, job: operator.Job, asset_id: str) -> operator.Receipt:
        try:
            with self._serial:
                return self._execute(job, asset_id)
        except Exception:
            pass
        raise WorkerError("evaluation rejected")

    def _execute(self, job: operator.Job, asset_id: str) -> operator.Receipt:
        row = job.row
        if (job.partition != "sealed-test" or type(job.number) is not int or not 1 <= job.number <= LIMIT
                or not asset_id or hashlib.sha256(asset_id.encode()).hexdigest() != job.target_sha256
                or job.request_id in self._issued or self._active is not None):
            raise WorkerError("invalid dispatch")
        versions = self.versions()
        if versions != job.versions:
            raise WorkerError("version mismatch")
        case = FrozenCase(row.task.split("_")[0], row.rig, job.partition, row.seed, self.engine,
                          **t5_options(row))
        owner = secrets.token_hex(16)
        request = dict(request_id=job.request_id, token=self.token, split=job.partition)
        self._issued.add(job.request_id)
        self._activating = False
        try:
            start = super().handle(dict(
                request, op="start_episode", interactive=False, include_trace=False,
                mode=ExecutionMode.FROZEN_POLICY.value, submission_id=versions.policy_sha256,
                case=dict(task=case.task, hand=case.hand, engine=case.engine, seed=case.seed,
                          split=case.partition, asset_id=asset_id, **t5_options(row))), owner_id=owner)
            if start.get("ok") is False and not self._activating and start.get("error_type") in (
                    "InvalidAsset", "InvalidContractError"):
                if self.versions() != versions:
                    raise WorkerError("environment changed")
                return operator.receipt(job, versions, case, asset_id, dict(
                    request_id=job.request_id, ok=True, result=dict(split=job.partition, status="invalid_asset")))
            if start.get("ok") is not True or not self._activating or "cached_result" in start:
                raise WorkerError("activation failed")
            eid = start["episode_id"]
            active = self._get_active(owner, eid)
            if (not active or not active["sealed"] or active["interactive"] or active["include_trace"]
                    or active["case"] != case or active["cache_key"][0] != job.request_id):
                raise WorkerError("activation mismatch")
            scene = active["scene"]
            wall = start["max_wall_s"]
            budget = active["session"].describe_task().budget
            steps = self.compatibility["task_budgets"][row.task]
            if (wall != self.episode_timeout_s or scene.budget.max_wall_s != wall
                    or budget.max_wall_s != wall or scene.max_steps != steps
                    or budget.max_steps != steps or scene.budget.max_steps != steps
                    or scene.task_metadata["isaac_version"] != bridge.isaac_version()):
                raise WorkerError("runtime mismatch")
            initial = operator._prove(job, scene, asset_id)
            finish = self._policy(active["session"], case, wall)
            if self._get_active(owner, eid) is not active:
                raise WorkerError("activation lost")
            reply = super().handle(dict(request, op="finish_episode", episode_id=eid, **finish),
                                   owner_id=owner)
            if (reply.get("ok") is not True or reply.get("split") != job.partition
                    or reply.get("bundle_id") != eid or self.versions() != versions):
                raise WorkerError("finish mismatch")
            metrics = reply["metrics"]
            if type(metrics["steps"]) is not int or not 0 <= metrics["steps"] <= steps:
                raise WorkerError("invalid step count")
            result = {k: metrics[k] for k in ("success", "steps", "termination", "failures")}
            result.update(split=reply["split"], bundle_id=reply["bundle_id"])
            rec = operator.receipt(job, versions, active["case"], asset_id,
                                   dict(request_id=job.request_id, ok=True, result=result),
                                   scene=scene, episode_id=eid)
            if rec.attempt.scene_sha256 != initial or (finish["failed"] and rec.attempt.status != "policy_failure"):
                raise WorkerError("inconsistent receipt")
            return rec
        finally:
            self.release_owner(owner)

    def _policy(self, session: Any, case: FrozenCase, wall_s: float) -> dict:
        isolation, strict = bridge.policy_isolation_config(True)
        if not strict:
            raise WorkerError("strict isolation required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge.materialize(root, self._frozen_files)
            sandbox = bridge.SubprocessPolicySandbox(
                (*bridge.PACKAGES, root), bridge.policy_entrypoint(root, case),
                python_executable=self._policy_python, timeout_s=wall_s, isolation=isolation)
            failure = summary = ""
            try:
                summary = sandbox.run(session, max_wall_s=wall_s).reason
            except bridge.BudgetExceededError:
                failure = "budget_exhausted"
            except TimeoutError:
                failure = "timeout"
            except MemoryError:
                failure = "memory_exceeded"
            except (RuntimeError, ValueError, TypeError):
                failure = "policy_error"
            report = sandbox.last_isolation_report
            bridge.verify_isolation_report(report, True)
            return dict(failed=bool(failure), failure_reason=failure, summary_reason=summary,
                        isolation_report=dict(asdict(report), tier=report.tier.value))

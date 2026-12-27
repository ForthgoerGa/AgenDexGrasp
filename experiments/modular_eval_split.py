"""Dedicated GPU host and strict coordinator for one modular evaluation attempt."""

import hashlib
import secrets
import socketserver
import threading
from dataclasses import asdict, replace
from pathlib import Path

import isaac_rpc_bridge as bridge
import modular_eval_operator as operator
from cap_scene_shared import t5_options
from dg_sim import IsaacPhysxBackend
from eval_sharded import FrozenCase, InvalidAsset
from modular_eval import LIMIT, Attempt, Episode, digest
from modular_eval_worker import Worker, WorkerError


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _check(job: operator.Job) -> None:
    if (job.partition != "sealed-test" or type(job.number) is not int or not 1 <= job.number <= LIMIT
            or type(job.row.seed) is not int or job.row.seed < 0):
        raise WorkerError("invalid job")


def _case(job: operator.Job) -> FrozenCase:
    return FrozenCase(job.row.task.split("_")[0], job.row.rig, job.partition, job.row.seed, "isaac",
                      **t5_options(job.row))


def _decode_job(data: dict) -> operator.Job:
    return operator.Job(**dict(data, row=Episode(**data["row"]), versions=operator.Versions(**data["versions"]),
                               urdfs=tuple(data["urdfs"])))


class SplitHost(Worker):
    """Serve only coordinator reservations and their single bridge connection."""

    def __init__(self, sim: IsaacPhysxBackend, out_dir: Path, policy_dir: Path, *,
                 control_token: str, wall_s: float):
        if not control_token.isascii() or len(control_token) < 32:
            raise ValueError("dedicated coordinator token required")
        super().__init__(sim, out_dir, policy_dir, "disabled", wall_s=wall_s)
        self._control_token = control_token
        self._gate = threading.RLock()
        self._job: operator.Job | None = None
        self._owner: str | None = None
        self._proof: str | None = None
        self._receipts: dict[str, operator.Receipt] = {}
        self.idle_timeout_s = max(self.idle_timeout_s, wall_s + 30.)

    def versions(self) -> operator.Versions:
        versions = super().versions()
        return replace(versions, protocol_sha256=digest([versions.protocol_sha256,
                                                        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]))

    def execute(self, job: operator.Job, asset_id: str) -> operator.Receipt:
        raise WorkerError("remote policy execution required")

    def _clear(self) -> None:
        self._job = None
        self._owner = None
        self._proof = None
        self.token = secrets.token_hex(32)

    def release_owner(self, owner_id: str, expired: threading.Timer | None = None) -> None:
        with self._gate:
            super().release_owner(owner_id, expired)
            if self._owner == owner_id and self._active is None:
                self._clear()

    def _control(self, req: dict) -> dict:
        if req["op"] == "split_versions":
            return dict(ok=True, versions=asdict(self.versions()))
        if req["op"] == "split_receipt":
            rec = self._receipts[req["request_id"]]
            return dict(ok=True, receipt=asdict(rec))
        if req["op"] == "split_cancel":
            if (self._job is None or self._owner is not None or self._active is not None
                    or req["request_id"] != self._job.request_id):
                raise WorkerError("cannot cancel")
            self._issued.remove(self._job.request_id)
            self._clear()
            return dict(ok=True)
        if req["op"] != "split_bind" or self._job is not None or self._active is not None:
            raise WorkerError("unavailable")
        job = _decode_job(req["job"])
        _check(job)
        if job.versions != self.versions() or job.request_id in self._issued:
            raise WorkerError("stale binding")
        self._issued.add(job.request_id)
        self._job = job
        self.token = secrets.token_hex(32)
        return dict(ok=True, ticket=self.token, request_id=job.request_id)

    def handle(self, req: dict, *, owner_id: str) -> dict:
        rejected = dict(ok=False, error_type="BoundaryViolationError")
        with self._gate:
            token = req.get("token")
            if not isinstance(token, str) or not token.isascii():
                return rejected
            if secrets.compare_digest(token, self._control_token):
                try:
                    return self._control(req)
                except Exception:
                    return rejected
            job = self._job
            if job is None or not secrets.compare_digest(token, self.token):
                return rejected
            try:
                if self._owner is None and req.get("op") == "start_episode":
                    return self._start(job, req, owner_id)
                if self._owner != owner_id or not self._get_active(owner_id, req.get("episode_id")):
                    return rejected
                if req.get("op") == "gateway_op":
                    return bridge.WarmSimEpisodeHost.handle(self, req, owner_id=owner_id)
                if req.get("op") == "finish_episode":
                    return self._finish(job, req, owner_id)
            except Exception:
                if self._owner in (None, owner_id):
                    self.release_owner(owner_id)
                    self._clear()
            return rejected

    def _start(self, job: operator.Job, req: dict, owner: str) -> dict:
        case = _case(job)
        raw = req["case"]
        asset = raw["asset_id"]
        if (not req.get("request_id") or _hash(asset) != job.target_sha256
                or raw != dict(task=case.task, hand=case.hand, seed=case.seed, asset_id=asset,
                               engine="isaac", split=case.partition, **t5_options(case))
                or req.get("include_trace") is not False or job.versions != self.versions()):
            raise WorkerError("case mismatch")
        self._activating = False
        start = bridge.WarmSimEpisodeHost.handle(self, req, owner_id=owner)
        if start.get("ok") is False and not self._activating and start.get("error_type") in (
                "InvalidAsset", "InvalidContractError"):
            self._receipts[job.request_id] = operator.receipt(
                job, self.versions(), case, asset, dict(request_id=job.request_id, ok=True,
                                                       result=dict(split=job.partition, status="invalid_asset")))
            self._clear()
            return dict(ok=False, error_type="InvalidAsset")
        active = self._get_active(owner, start.get("episode_id"))
        if (not active or not self._activating or active["case"] != case or not active["sealed"]
                or active["interactive"] or active["include_trace"] or active["cache_key"][0] != req["request_id"]):
            raise WorkerError("activation mismatch")
        scene = active["scene"]
        budget = active["session"].describe_task().budget
        steps = self.compatibility["task_budgets"][job.row.task]
        if (start["max_wall_s"] != self.episode_timeout_s or scene.budget.max_wall_s != self.episode_timeout_s
                or budget.max_wall_s != self.episode_timeout_s or scene.budget.max_steps != steps
                or scene.max_steps != steps or budget.max_steps != steps
                or scene.task_metadata["isaac_version"] != bridge.isaac_version()):
            raise WorkerError("budget or simulator mismatch")
        self._proof = operator._prove(job, scene, asset)
        self._owner = owner
        return start

    def _finish(self, job: operator.Job, req: dict, owner: str) -> dict:
        active = self._get_active(owner, req["episode_id"])
        report = req["isolation_report"]
        if (req["request_id"] != active["cache_key"][0] or req["split"] != job.partition
                or report.get("tier") != "namespace_strict"
                or any(report.get(k) is not True for k in ("os_enforced", "fs_confined", "network_isolated",
                                                          "pid_isolated", "seccomp_enabled"))):
            raise WorkerError("invalid finish")
        proof = self._proof
        reply = bridge.WarmSimEpisodeHost.handle(self, req, owner_id=owner)
        if reply.get("ok") is not True or reply["split"] != job.partition:
            raise WorkerError("finish rejected")
        metrics = reply["metrics"]
        if not 0 <= metrics["steps"] <= active["scene"].max_steps:
            raise WorkerError("step budget exceeded")
        result = {k: metrics[k] for k in ("success", "failures", "steps", "termination")}
        result.update(bundle_id=reply["bundle_id"], split=reply["split"])
        asset = active["scene"].objects[active["scene"].target_indices[0]]["asset_id"]
        rec = operator.receipt(job, self.versions(), active["case"], asset,
                               dict(request_id=job.request_id, ok=True, result=result),
                               scene=active["scene"], episode_id=active["episode_id"])
        if rec.attempt.scene_sha256 != proof or (req["failed"] and rec.attempt.status != "policy_failure"):
            raise WorkerError("proof mismatch")
        self._receipts[job.request_id] = rec
        return dict(ok=True, split=job.partition, bundle_id=reply["bundle_id"],
                    metrics={k: result[k] for k in ("success", "failures", "steps", "termination")})


class SplitServer(socketserver.TCPServer):
    """Run the dedicated evaluation channel on the thread that owns the simulator."""

    allow_reuse_address = True

    def __init__(self, host: SplitHost, port: int = 0):
        self.episode_host = host
        self._sim_thread = threading.current_thread()
        super().__init__(("127.0.0.1", port), bridge._BridgeHandler)

    def process_request(self, request, client_address):
        if threading.current_thread() is not self._sim_thread:
            raise RuntimeError("the simulation thread must process evaluation requests")
        super().process_request(request, client_address)


class Coordinator:
    """Use a dedicated private evaluation endpoint from the strict policy host."""

    def __init__(self, endpoint: str, control_token: str, policy_python: str):
        if not policy_python:
            raise ValueError("isolated interpreter required")
        self._endpoint = endpoint
        self._control_token = control_token
        self._python = policy_python

    def _call(self, op: str, **fields: object) -> dict:
        with bridge._RpcConnection(*bridge.parse_endpoint(self._endpoint), self._control_token, 60.) as conn:
            reply = conn.call(dict(op=op, **fields))
        if reply.get("ok") is not True:
            raise WorkerError("coordinator request rejected")
        return reply

    def versions(self) -> operator.Versions:
        return operator.Versions(**self._call("split_versions")["versions"])

    def cancel_unstarted(self, job: operator.Job) -> None:
        """Invalidate an unused ticket. An activated dispatch can never be cancelled here."""
        self._call("split_cancel", request_id=job.request_id)

    def recover(self, job: operator.Job) -> operator.Receipt:
        data = self._call("split_receipt", request_id=job.request_id)["receipt"]
        rec = operator.Receipt(**dict(data, versions=operator.Versions(**data["versions"]),
                                      attempt=Attempt(**data["attempt"])))
        if (rec.request_id != job.request_id or rec.versions != job.versions
                or rec.attempt.key != job.row.key or rec.attempt.number != job.number):
            raise WorkerError("wrong receipt")
        return rec

    def execute(self, job: operator.Job, asset_id: str, files: dict[str, str]) -> operator.Receipt:
        try:
            _check(job)
            files = dict(files)
            if _hash(asset_id) != job.target_sha256 or bridge.digest(files) != job.versions.policy_sha256:
                raise WorkerError("dispatch mismatch")
            bound = self._call("split_bind", job=asdict(job))
            if bound["request_id"] != job.request_id:
                raise WorkerError("reservation mismatch")
            try:
                result = bridge.run_remote_episode(
                    case=_case(job), asset_id=asset_id, files=files, endpoint=self._endpoint,
                    token=bound["ticket"], policy_python=self._python, require_namespace_strict=True,
                    retries=1, include_trace=False)
            except InvalidAsset:
                rec = self.recover(job)
                if rec.attempt.status == "invalid_asset":
                    return rec
                raise
            rec = self.recover(job)
            if (rec.bundle != _hash(result["bundle_id"]) or rec.attempt.success is not result["success"]
                    or result["split"] != job.partition):
                raise WorkerError("unmatched remote verdict")
            return rec
        except Exception:
            pass
        raise WorkerError("dispatch unresolved")

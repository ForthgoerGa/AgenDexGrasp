import inspect
import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from dg_contracts import (
    ActionReceipt, BoundaryViolationError, BudgetExceededError, EpisodeVerdictSummary, ExecutionMode,
    ObservationTrack, TaskId, observation_receipt, to_json_dict,
)
from dg_records import (
    AttemptValidity, AuditTrail, CostRecord, IsolationReport, IsolationTier, JudgeVerdict,
    MeteringProvenance, TrustedEpisodeRecord, TrustedJudge, save_telemetry_bundle,
    TrustedProjector, TrustedSimBackend, TrustedTaskCompiler,
)

from .meter import EpisodeMeter


def _accepts(function, name: str) -> bool:
    try:
        parameter = inspect.signature(function).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def _optional_limit(first: int, second: int) -> int:
    return min(first, second) if first and second else first or second


@dataclass(frozen=True)
class EpisodeRunResult:
    summary: EpisodeVerdictSummary
    verdict: JudgeVerdict
    record: TrustedEpisodeRecord
    cost_record: CostRecord
    attempt_id: str = ""
    isolation_report: IsolationReport | None = None
    validity: AttemptValidity | None = None


class EpisodeRunner:
    def __init__(self, compiler: TrustedTaskCompiler, sim: TrustedSimBackend, projector: TrustedProjector,
                 judge: TrustedJudge, gateway_factory, *, campaign_id="local", submission_id="policy",
                 mcp_broker_factory=None, signing_key: bytes | None = None, cloud_receipts: bool = False):
        self._mcp_broker_factory = mcp_broker_factory
        self._cloud_receipts = cloud_receipts
        self._signing_key = signing_key
        self._compiler = compiler
        self._sim = sim
        self._projector = projector
        self._judge = judge
        self._gateway_factory = gateway_factory
        self._campaign = campaign_id
        self._submission = submission_id

    def run_episode(self, task_id: TaskId, split_name: str, seed: int, track: ObservationTrack,
                    mode: ExecutionMode, *, policy_fn=None, sandbox=None, bundle_dir=None,
                    raise_on_policy_error: bool = True) -> EpisodeRunResult:
        if (policy_fn is None) == (sandbox is None):
            raise ValueError("provide exactly one policy or sandbox")
        started = time.monotonic()
        attempt_id = f"att_{secrets.token_hex(8)}"
        scene = self._compiler.compile_episode(task_id, split_name, seed, track, mode)
        initial = self._sim.cold_reset(scene)
        spec = self._projector.bind_episode(scene, seed)
        budget = replace(spec.budget, max_steps=min(scene.max_steps, scene.budget.max_steps, spec.budget.max_steps),
                         max_actions=min(scene.budget.max_actions, spec.budget.max_actions),
                         max_wall_s=min(scene.budget.max_wall_s, spec.budget.max_wall_s),
                         max_tokens=_optional_limit(scene.budget.max_tokens, spec.budget.max_tokens),
                         max_tool_calls=_optional_limit(scene.budget.max_tool_calls, spec.budget.max_tool_calls))
        spec = replace(spec, budget=budget)
        audit = AuditTrail(self._campaign, self._submission, scene.episode_id)
        audit.append(initial.tick, "lifecycle", {"phase": "start", "attempt_id": attempt_id})
        audit.append(initial.tick, "reset", {})

        audit_lock = threading.Lock()

        def audit_sink(kind: str, payload: dict[str, Any]) -> None:
            with audit_lock:
                audit.append(self._sim.get_state().tick, kind, payload)

        widths = [len(emb.joint_names) for emb in scene.embodiments]
        if sum(widths) != len(spec.joint_names):
            raise BoundaryViolationError("projected joint count mismatch")

        def read_obs_fn(seq, remaining):
            state = self._sim.get_state()
            frame = self._projector.project(scene, state, seq, remaining)
            audit_sink("observation", observation_receipt(frame) if self._cloud_receipts else to_json_dict(frame))
            return frame

        def apply_action_fn(chunk, steps):
            for row in chunk.targets_rad:
                offset = 0
                targets = []
                for width in widths:
                    targets.append(row[offset:offset + width])
                    offset += width
                state = self._sim.step(tuple(targets), steps if len(chunk.targets_rad) == 1 else 1)
                if state.terminated:
                    session.revoke()
                    break
            audit_sink("action", to_json_dict(chunk))
            return ActionReceipt(chunk.action_id, True, state.tick, state.termination_reason or "accepted")

        def terminate_fn(reason):
            audit_sink("give_up", {"reason": reason})

        gateway_options = {"audit_sink": audit_sink} if _accepts(self._gateway_factory, "audit_sink") else {}
        if self._cloud_receipts:
            gateway_options["cloud_receipts"] = True
        session = self._gateway_factory(task_spec=spec, token=secrets.token_urlsafe(32),
                                        read_obs_fn=read_obs_fn, apply_action_fn=apply_action_fn,
                                        terminate_fn=terminate_fn, hz=scene.hz, **gateway_options)
        failure = None
        try:
            if sandbox is None:
                summary = policy_fn(session)
            else:
                options = {"max_wall_s": budget.max_wall_s}
                if _accepts(sandbox.run, "mcp_broker_factory") and self._mcp_broker_factory is not None:
                    options["mcp_broker_factory"] = self._mcp_broker_factory
                if _accepts(sandbox.run, "audit_sink"):
                    options["audit_sink"] = audit_sink
                summary = sandbox.run(session, **options)
            if not isinstance(summary, EpisodeVerdictSummary):
                raise TypeError("policy must return EpisodeVerdictSummary")
        except BaseException as exc:
            failure = exc
            audit_sink("sandbox_violation", {"error_type": type(exc).__name__, "attempt_id": attempt_id})
            if isinstance(exc, BudgetExceededError):
                failure_reason = str(exc) or "token_budget_exhausted"
            elif isinstance(exc, TimeoutError):
                failure_reason = "timeout"
            elif isinstance(exc, MemoryError):
                failure_reason = "memory_exceeded"
            else:
                prior = getattr(sandbox, "last_validity", None)
                failure_reason = "agent_failed" if prior and prior.reason == "agent_failed" else "policy_error"
            summary = EpisodeVerdictSummary(spec.episode_handle, task_id, False, failure_reason, True,
                                            self._sim.get_state().tick - initial.tick)
        finally:
            session.revoke()

        observations, actions, reason = session.export_audit()
        final = self._sim.get_state()
        if failure is not None:
            reason = summary.reason
        elif final.terminated:
            reason = final.termination_reason or "terminated"
        meter = getattr(sandbox, "last_meter", None) or EpisodeMeter(provenance=MeteringProvenance.NONE)
        counts = dict(session.tool_call_counts()) if hasattr(session, "tool_call_counts") else {}
        audit_denied = sum(1 for ev in audit.events if ev.kind == "tool_denied")
        if audit_denied > int(counts.get("denied", 0)):
            counts["denied"] = audit_denied
        report = getattr(sandbox, "last_isolation_report", None)
        if report is None:
            tier = IsolationTier.REFUSED if sandbox is not None and failure else IsolationTier.DEV_DEGRADED
            report = IsolationReport(tier, False, False, False, False, False, 0, False)
        prior = getattr(sandbox, "last_validity", None)
        invalid = prior.reason if prior and not prior.valid else ""
        validity = meter.build_validity(attempt_id=attempt_id, isolation_tier=report.tier,
                                        gateway_tool_counts=counts, reason=reason if failure is not None else invalid)
        audit.append(final.tick, "termination", {"reason": reason, "attempt_id": attempt_id})
        record = self._sim.export_record(scene, observations, actions, reason, audit.events)
        verdict = self._judge.evaluate(record)
        cost = meter.build_cost_record(attempt_id=attempt_id, sim_steps=final.tick - initial.tick,
                                       wall_clock_s=time.monotonic() - started, isolation_tier=report.tier,
                                       gateway_tool_counts=counts)
        if bundle_dir is not None:
            record.save_bundle(bundle_dir)
            save_telemetry_bundle(bundle_dir, attempt_id=attempt_id, cost_record=cost, isolation_report=report,
                                  validity=validity, token_turns=meter.turns, signing_key=self._signing_key)
            offline = self._judge.evaluate(TrustedEpisodeRecord.load_bundle(bundle_dir))
            if offline != verdict:
                if failure is None:
                    raise RuntimeError("offline judge parity mismatch")
                failure.add_note("offline judge parity mismatch")
        if failure is not None and (raise_on_policy_error or not isinstance(failure, Exception)):
            raise failure
        return EpisodeRunResult(summary, verdict, record, cost, attempt_id, report, validity)

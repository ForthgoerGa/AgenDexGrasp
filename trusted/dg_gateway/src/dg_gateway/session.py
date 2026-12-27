import math
import secrets
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
from typing import Any, Never

from dg_contracts import (
    ActionChunk, ActionReceipt, BoundaryViolationError, BudgetExceededError,
    EpisodeVerdictSummary, ExecutionBudget, InvalidContractError, ObservationFrame,
    ReplayTokenError, StaleObservationError, TaskPublicSpec, observation_receipt, to_json_dict,
)


class _ExhaustedBudget(ExecutionBudget):
    def __post_init__(self) -> None:
        # INVARIANT: A remaining quantity can reach zero even when its initial limit must be positive.
        if min(self.max_steps, self.max_actions, self.max_wall_s, self.max_tokens, self.max_tool_calls) < 0:
            raise InvalidContractError("negative remaining budget")


class GatewaySession:
    def __init__(self, task_spec: TaskPublicSpec, token: str,
                 read_obs_fn: Callable[[int, ExecutionBudget], ObservationFrame],
                 apply_action_fn: Callable[[ActionChunk, int], ActionReceipt],
                 terminate_fn: Callable[[str], None], *, clock: Callable[[], float] = time.monotonic,
                 hz: float | None = None, audit_sink: Callable[[str, dict[str, Any]], None] | None = None,
                 cloud_receipts: bool = False):
        if not isinstance(token, str) or not token or not token.isascii():
            raise ReplayTokenError("invalid episode token")
        hz_val = task_spec.control_hz if hz is None else hz
        if isinstance(hz_val, bool) or not isinstance(hz_val, (int, float)) or not math.isfinite(hz_val) or hz_val <= 0:
            raise InvalidContractError("hz must be a finite positive number")
        self._cloud_receipts = cloud_receipts
        self._spec = task_spec
        self._read = read_obs_fn
        self._apply = apply_action_fn
        self._terminate = terminate_fn
        self._audit_sink = audit_sink
        self._token: str | None = token
        self._hz = float(hz_val)
        self._lock = RLock()
        self._clock = clock
        self._deadline = clock() + task_spec.budget.max_wall_s
        self._steps = 0
        self._tool_calls = 0
        self._denied_calls = 0
        self._by_tool: Counter[str] = Counter()
        self._tokens: Counter[str] = Counter()
        self._seq = 0
        self._frame: ObservationFrame | None = None
        self._observations: list[dict[str, Any]] = []
        self._actions: list[dict[str, Any]] = []
        self._receipts: dict[str, tuple[ActionChunk, ActionReceipt]] = {}
        self._reason = ""

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "tool_denied":
            self._denied_calls += 1
        if self._audit_sink is not None:
            self._audit_sink(kind, payload)

    def verify_token(self, token: str) -> None:
        with self._lock:
            expected = self._active_token("verify_token")
            if not isinstance(token, str) or not token.isascii() or not secrets.compare_digest(token, expected):
                self._emit("tool_denied", {"tool": "verify_token", "reason": "invalid episode token"})
                raise ReplayTokenError("invalid episode token")

    def _active_token(self, tool: str) -> str:
        if self._token is None:
            self._emit("tool_denied", {"tool": tool, "reason": "revoked episode token"})
            raise ReplayTokenError("revoked episode token")
        return self._token

    def revoke(self) -> None:
        with self._lock:
            self._token = None

    def current_obs_seq(self) -> int:
        with self._lock:
            return self._seq

    def tool_call_counts(self) -> dict[str, Any]:
        with self._lock:
            return {"total": self._tool_calls, "denied": self._denied_calls, "by_tool": dict(self._by_tool)}

    def _exhaust(self, reason: str, **details: Any) -> Never:
        self._reason = reason
        try:
            self._emit("tool_denied", {"reason": reason, **details})
        finally:
            self.revoke()
        raise BudgetExceededError(reason)

    def record_token_usage(self, tokens_in: int, tokens_out: int, *, tokens_cached: int = 0,
                           tokens_cache_write: int = 0, tokens_reasoning: int = 0) -> int:
        usage = dict(tokens_in=tokens_in, tokens_out=tokens_out, tokens_cached=tokens_cached,
                     tokens_cache_write=tokens_cache_write, tokens_reasoning=tokens_reasoning)
        if any(type(count) is not int or count < 0 for count in usage.values()):
            raise InvalidContractError("token counts must be non-negative integers")
        with self._lock:
            self._tokens.update(usage)
            total = self._tokens["tokens_in"] + self._tokens["tokens_out"]
            limit = self._spec.budget.max_tokens
            if limit > 0 and total > limit:
                self._exhaust("token_budget_exhausted", tokens_used=total, max_tokens=limit)
            return total

    def peek_budget(self) -> ExecutionBudget:
        with self._lock:
            return self._remaining(self._deadline - self._clock())

    def _remaining(self, wall_s: float) -> ExecutionBudget:
        budget = self._spec.budget
        steps = budget.max_steps - self._steps
        actions = budget.max_actions - len(self._actions)
        tokens = budget.max_tokens - self._tokens["tokens_in"] - self._tokens["tokens_out"]
        calls = budget.max_tool_calls - self._tool_calls
        snapshot = ExecutionBudget if min(steps, actions, wall_s) > 0 else _ExhaustedBudget
        return snapshot(steps, actions, max(0., wall_s), max(0, tokens), max(0, calls))

    @contextmanager
    def _tool(self, name: str, **details: Any) -> Iterator[tuple[dict[str, Any], float]]:
        with self._lock:
            self._active_token(name)
            event = {"tool": name, **details}
            budget = self._spec.budget
            wall_s = self._deadline - self._clock()
            if name != "episode.give_up":
                if wall_s <= 0:
                    self._exhaust("budget_exhausted", tool=name, limit="max_wall_s")
                if budget.max_tool_calls and self._tool_calls >= budget.max_tool_calls:
                    self._exhaust("budget_exhausted", tool=name, limit="max_tool_calls")
            new_action = name == "action.submit" and details["action_id"] not in self._receipts
            if new_action or name == "observation.read":
                if self._steps >= budget.max_steps:
                    self._exhaust("budget_exhausted", tool=name, limit="max_steps")
                if len(self._actions) >= budget.max_actions:
                    self._exhaust("budget_exhausted", tool=name, limit="max_actions")
            self._tool_calls += 1
            self._by_tool[name] += 1
            try:
                yield event, wall_s
            except Exception as exc:
                reason = str(exc) if isinstance(exc, BoundaryViolationError) else type(exc).__name__
                self._emit("tool_denied", {**event, "reason": reason})
                raise
            self._emit("tool_call", event)

    def describe_task(self) -> TaskPublicSpec:
        with self._tool("task.describe"):
            return self._spec

    def read_observation(self) -> ObservationFrame:
        with self._tool("observation.read") as (event, wall_s):
            event.update(cached=self._frame is not None, obs_seq=self._seq)
            if self._frame is None:
                frame = self._read(self._seq, self._remaining(wall_s))
                if frame.obs_seq != self._seq:
                    raise BoundaryViolationError("projector returned incorrect sequence")
                self._observations.append(observation_receipt(frame) if self._cloud_receipts else to_json_dict(frame))
                self._frame = frame
            return deepcopy(self._frame)

    def _validate_targets(self, chunk: ActionChunk) -> None:
        spec = self._spec
        if tuple(chunk.robot_ids) != spec.robot_names:
            raise BoundaryViolationError("robot order mismatch")
        if chunk.joint_names and tuple(chunk.joint_names) != spec.joint_names:
            raise BoundaryViolationError("joint order mismatch")
        for row in chunk.targets_rad:
            if len(row) != len(spec.joint_names):
                raise BoundaryViolationError("joint count mismatch")
            for target, (low, high) in zip(row, spec.joint_limits_rad, strict=True):
                if not low <= target <= high:
                    raise BoundaryViolationError("joint target outside limits")

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        with self._tool("action.submit", action_id=chunk.action_id, obs_seq=chunk.obs_seq) as (event, _):
            if chunk.action_id in self._receipts:
                cached, receipt = self._receipts[chunk.action_id]
                if cached != chunk:
                    raise BoundaryViolationError("action id reused with different payload")
                event.update(accepted=receipt.accepted, idempotent_hit=True)
                return receipt
            if chunk.obs_seq != self._seq:
                raise StaleObservationError("incorrect observation sequence")
            self._validate_targets(chunk)
            steps = len(chunk.targets_rad)
            if steps == 1:
                duration = chunk.duration_s * self._hz
                if not math.isfinite(duration):
                    raise BudgetExceededError("nonfinite action duration")
                steps = max(1, round(duration))
            if steps > self._spec.budget.max_steps - self._steps:
                raise BudgetExceededError("action exceeds remaining steps")
            payload = to_json_dict(chunk)
            try:
                receipt = self._apply(chunk, steps)
                if receipt.action_id != chunk.action_id:
                    raise BoundaryViolationError("action receipt mismatch")
            except Exception:
                self.revoke()
                raise
            self._receipts[chunk.action_id] = (deepcopy(chunk), receipt)
            if receipt.accepted:
                self._actions.append(payload)
                self._steps += steps
                self._seq += 1
                self._frame = None
            event.update(accepted=receipt.accepted, idempotent_hit=False, steps=steps if receipt.accepted else 0)
            return receipt

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        with self._tool("episode.give_up") as (event, _):
            self._reason = reason or "give_up"
            event["reason"] = self._reason
            self.revoke()
            self._terminate(self._reason)
            return EpisodeVerdictSummary(self._spec.episode_handle, self._spec.task_id,
                                         False, self._reason, True, self._steps)

    def export_audit(self) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], str]:
        with self._lock:
            return deepcopy((tuple(self._observations), tuple(self._actions), self._reason or "completed"))

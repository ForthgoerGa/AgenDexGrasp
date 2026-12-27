import json
import math
import threading
from dataclasses import replace
from typing import Any

from dg_records import (
    AttemptValidity, CostRecord, EnforcementMode, IsolationTier, MeteringProvenance, TokenUsageRecord,
)


Pricing = dict[str, tuple[float, float, float]]
_CLI = MeteringProvenance.CLI_STREAM
_PROXY = MeteringProvenance.TRUSTED_PROXY
_COUNTS = ("input_tokens", "output_tokens", "cached_read_tokens", "cache_write_tokens", "reasoning_tokens")


def _invalid_constant(value: str) -> None:
    raise ValueError("invalid JSON number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("invalid JSON number")
    return number


def _load_event(line: str) -> dict | None:
    try:
        event = json.loads(line, parse_constant=_invalid_constant, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return None
    return event if isinstance(event, dict) else None


def _number(data: dict, *names: str) -> int:
    if not isinstance(data, dict):
        return 0
    for name in names:
        if name in data:
            value = data[name]
            if value is None:
                return 0
            if type(value) is not int or not 0 <= value < 1 << 63:
                raise ValueError("invalid usage counter")
            return value
    return 0


def usage_record(usage: dict, backend: str, model: str, *, provenance: MeteringProvenance,
                 enforcement: EnforcementMode) -> TokenUsageRecord:
    inputs = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    outputs = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached = _number(usage, "cached_input_tokens", "cache_read_input_tokens", "cache_read_tokens",
                     "cached_tokens", "cachedContentTokenCount") or _number(inputs, "cached_tokens")
    write = _number(usage, "cache_creation_input_tokens", "cache_write_input_tokens", "cache_write_tokens")
    reasoning = _number(usage, "reasoning_tokens", "reasoning_output_tokens", "thinking_tokens",
                        "thoughtsTokenCount") or _number(outputs, "reasoning_tokens")
    incoming = _number(usage, "input_tokens", "prompt_tokens", "promptTokenCount")
    outgoing = _number(usage, "output_tokens", "completion_tokens", "candidatesTokenCount")
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        incoming += cached + write
    if "thoughtsTokenCount" in usage:
        outgoing += reasoning
    if "totalTokenCount" in usage:
        outgoing = max(outgoing, _number(usage, "totalTokenCount") - incoming)
    return TokenUsageRecord(0, backend, model, incoming, outgoing, cached, write, reasoning,
                            provenance=provenance, enforcement=enforcement, raw_usage=dict(usage))


def priced(record: TokenUsageRecord, pricing: Pricing) -> TokenUsageRecord:
    if record.cost_usd is not None or record.model not in pricing:
        return record
    incoming, outgoing, cached = pricing[record.model]
    cost = (incoming * max(0, record.input_tokens - record.cached_read_tokens)
            + outgoing * record.output_tokens + cached * record.cached_read_tokens)
    return replace(record, cost_usd=cost / 1_000_000)


def _total(records: tuple[TokenUsageRecord, ...]) -> int:
    return sum(r.input_tokens + r.output_tokens for r in records)


class EpisodeMeter:
    def __init__(self, backend: str = "", model: str = "", provenance: MeteringProvenance = _CLI,
                 pricing_per_1m: Pricing | None = None, *, max_tokens: int = 0):
        self.backend = backend
        self.model = model
        self.provenance = MeteringProvenance(provenance)
        self._prices = pricing_per_1m or {}
        self._limit = max_tokens
        self._turns: list[TokenUsageRecord] = []
        self._lock = threading.Lock()
        self._seen: set[tuple[str, str]] = set()
        self._mcp_calls = 0
        self._messages: dict[str, int] = {}
        self._thread = ""
        self._previous: dict[str, TokenUsageRecord] = {}

    @property
    def turns(self) -> tuple[TokenUsageRecord, ...]:
        with self._lock:
            return tuple(self._turns)

    @property
    def authoritative_turns(self) -> tuple[TokenUsageRecord, ...]:
        source = _PROXY if self.provenance == MeteringProvenance.RECONCILED else self.provenance
        return tuple(r for r in self.turns if r.provenance == source)

    @property
    def total_tokens(self) -> int:
        return _total(self.authoritative_turns)

    def record_usage(self, usage: TokenUsageRecord) -> TokenUsageRecord:
        with self._lock:
            turn = priced(replace(usage, turn_id=len(self._turns) + 1), self._prices)
            self._turns.append(turn)
            return turn

    def _unique(self, kind: str, identifier: str) -> bool:
        if not identifier or not isinstance(identifier, (str, int)):
            return True
        key = (kind, identifier)
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def _tool(self, item: dict) -> None:
        if not isinstance(item, dict):
            return
        name = str(item.get("name") or item.get("tool") or item.get("tool_name") or "")
        if (item.get("type") == "mcp_tool_call" or item.get("server") == "dg_eval"
                or name.startswith(("mcp__", "dg_eval"))):
            if self._unique("tool", item.get("id") or item.get("tool_call_id")):
                self._mcp_calls += 1

    def _parse(self, line: str, backend: str) -> TokenUsageRecord | None:
        event = _load_event(line)
        if event is None:
            return None
        kind = event.get("type", "")
        data = event
        cumulative = False
        if backend == "codex":
            if kind == "thread.started" and isinstance(event.get("thread_id"), str):
                self._thread = event.get("thread_id", "")
            if kind == "item.completed":
                self._tool(event.get("item") or {})
            if kind != "turn.completed":
                return None
            cumulative = event.get("cumulative", False)
        elif backend == "agy":
            if kind == "step_update" or "step_update" in event:
                data = event.get("step_update", event)
                if not isinstance(data, dict):
                    return None
                data = data.get("step_update", data)
                if not isinstance(data, dict):
                    return None
                self._tool(data.get("tool_call") or data)
            elif kind == "result" or "result" in event:
                if isinstance(event.get("result"), dict):
                    data = event["result"]
                cumulative = True
            else:
                self._tool(event)
                return None
        elif kind == "assistant":
            data = event.get("message") or {}
            if not isinstance(data, dict):
                return None
            content = data.get("content")
            for block in content if isinstance(content, list) else ():
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    self._tool(block)
            if not data.get("usage"):
                return None
        elif kind == "result":
            cumulative = True
        else:
            return None
        usage = data.get("usage") or event.get("usage")
        if not isinstance(usage, dict) or not usage:
            return None
        model = data.get("model") or event.get("model") or self.model
        if not isinstance(model, str):
            return None
        try:
            record = usage_record(usage, backend, model, provenance=_CLI, enforcement=EnforcementMode.TURN_SOFT)
        except ValueError:
            return None
        if backend == "codex":
            thread = event.get("thread_id") or self._thread
            if not isinstance(thread, str) or not self._unique("turn", event.get("turn_id")):
                return None
            previous = self._previous.get(thread)
            self._previous[thread] = record
            if usage.get("cumulative", cumulative) is True and previous is not None:
                if record.input_tokens >= previous.input_tokens and record.output_tokens >= previous.output_tokens:
                    record = replace(record, **{k: max(0, getattr(record, k) - getattr(previous, k)) for k in _COUNTS})
        elif cumulative:
            prior = [r for r in self.turns if r.provenance == _CLI]
            record = replace(record, **{k: max(0, getattr(record, k) - sum(getattr(r, k) for r in prior))
                                        for k in _COUNTS})
        if not any(getattr(record, k) for k in _COUNTS):
            return None
        if backend == "claude" and kind == "assistant" and isinstance(data.get("id"), str) and data["id"]:
            return self._update_message(data["id"], record)
        return self.record_usage(record)

    def _update_message(self, identifier: str, record: TokenUsageRecord) -> TokenUsageRecord | None:
        with self._lock:
            index = self._messages.get(identifier)
            if index is None:
                index = len(self._turns)
                self._messages[identifier] = index
                turn = priced(replace(record, turn_id=index + 1), self._prices)
                self._turns.append(turn)
                return turn
            prior = self._turns[index]
            counts = {k: max(getattr(record, k), getattr(prior, k)) for k in _COUNTS}
            if all(counts[k] == getattr(prior, k) for k in _COUNTS):
                return None
            turn = priced(replace(record, turn_id=prior.turn_id, **counts), self._prices)
            self._turns[index] = turn
            return turn

    def parse_codex_jsonl_line(self, line: str) -> TokenUsageRecord | None:
        return self._parse(line, "codex")

    def parse_agy_stream_line(self, line: str) -> TokenUsageRecord | None:
        return self._parse(line, "agy")

    def parse_claude_stream_line(self, line: str) -> TokenUsageRecord | None:
        return self._parse(line, "claude")

    def reconcile(self, gateway_tool_counts: dict[str, Any]) -> tuple[int, tuple[str, ...]]:
        cli = _total(tuple(r for r in self.turns if r.provenance == _CLI))
        proxy = _total(tuple(r for r in self.turns if r.provenance == _PROXY))
        discrepancy = 0
        anomalies = []
        calls = gateway_tool_counts.get("total", 0)
        if self.provenance == MeteringProvenance.RECONCILED:
            discrepancy = abs(proxy - cli)
            if discrepancy > max(16, int(0.01 * proxy)):
                anomalies.append("token_discrepancy")
        if self.provenance == _CLI and calls and not cli:
            anomalies.append("missing_cli_usage")
        if self._mcp_calls and not calls <= self._mcp_calls <= calls + gateway_tool_counts.get("denied", 0):
            anomalies.append("tool_call_discrepancy")
        if any(not r.complete for r in self.authoritative_turns):
            anomalies.append("incomplete_usage")
        if self._limit and self.total_tokens > self._limit:
            anomalies.append("token_budget_exceeded")
        return discrepancy, tuple(anomalies)

    def build_cost_record(self, *, attempt_id: str = "", sim_steps: int = 0, wall_clock_s: float = 0.,
                          isolation_tier: IsolationTier = IsolationTier.DEV_DEGRADED,
                          gateway_tool_counts: dict[str, Any] | None = None) -> CostRecord:
        counts = gateway_tool_counts or {}
        records = self.authoritative_turns
        totals = {k: sum(getattr(r, k) for r in records) for k in _COUNTS}
        enforcement = records[-1].enforcement if records else EnforcementMode.NONE
        return CostRecord(simulator_episodes=1, sim_steps=sim_steps, gpu_hours=0., gpu_model="",
                          llm_tokens_in=totals["input_tokens"], llm_tokens_out=totals["output_tokens"],
                          llm_tokens_cached=totals["cached_read_tokens"], llm_tokens_reasoning=totals["reasoning_tokens"],
                          llm_tokens_cache_write=totals["cache_write_tokens"],
                          llm_cost_usd=sum(r.cost_usd or 0. for r in records),
                          llm_cost_known=all(r.cost_usd is not None for r in records if r.input_tokens or r.output_tokens),
                          wall_clock_s=wall_clock_s, human_interventions=0, human_minutes=0.,
                          isolation_tier=isolation_tier.value, attempt_id=attempt_id,
                          metering_provenance=self.provenance.value, enforcement_mode=enforcement.value,
                          tool_calls_total=counts.get("total", 0), tool_calls_denied=counts.get("denied", 0),
                          token_discrepancy=self.reconcile(counts)[0])

    def build_validity(self, *, attempt_id: str = "", isolation_tier: IsolationTier = IsolationTier.DEV_DEGRADED,
                       gateway_tool_counts: dict[str, Any] | None = None, reason: str = "") -> AttemptValidity:
        anomalies = self.reconcile(gateway_tool_counts or {})[1]
        if isolation_tier == IsolationTier.REFUSED:
            reason = reason or "isolation_refused"
        return AttemptValidity(attempt_id, not reason and not anomalies, reason or (anomalies[0] if anomalies else "ok"),
                               isolation_tier, self.provenance, anomalies)

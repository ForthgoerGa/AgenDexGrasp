import copy
import hashlib
import json
from dataclasses import dataclass
from threading import RLock
from typing import Any

from dg_contracts import InvalidContractError

GENESIS_DIGEST = "0" * 64
AUDIT_EVENT_KINDS: frozenset[str] = frozenset({
    "reset",
    "observation",
    "action",
    "give_up",
    "termination",
    "tool_call",
    "tool_denied",
    "llm_usage",
    "agent_behavior",
    "sandbox_violation",
    "lifecycle",
})


def compute_event_digest(
    campaign_id: str,
    submission_id: str,
    episode_id: str,
    tick: int,
    event_seq: int,
    kind: str,
    payload: dict[str, Any],
    prev_digest: str,
) -> str:
    body = {
        "campaign_id": campaign_id,
        "submission_id": submission_id,
        "episode_id": episode_id,
        "tick": tick,
        "event_seq": event_seq,
        "kind": kind,
        "payload": payload,
        "prev_digest": prev_digest,
    }
    try:
        encoded = json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("utf-8")
    except ValueError as exc:
        raise InvalidContractError("invalid JSON in audit event") from exc
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class AuditEvent:
    campaign_id: str
    submission_id: str
    episode_id: str
    tick: int
    event_seq: int
    kind: str
    payload: dict[str, Any]
    prev_digest: str
    digest: str

    def __post_init__(self) -> None:
        if not self.campaign_id or not self.submission_id or not self.episode_id or not self.kind:
            raise InvalidContractError("audit identifiers and kind must be non-empty")
        if self.tick < 0 or self.event_seq < 0:
            raise InvalidContractError("tick and event_seq must be non-negative")
        expected = compute_event_digest(
            self.campaign_id,
            self.submission_id,
            self.episode_id,
            self.tick,
            self.event_seq,
            self.kind,
            self.payload,
            self.prev_digest,
        )
        if self.digest != expected:
            raise InvalidContractError("audit event digest mismatch")


class AuditTrail:
    def __init__(self, campaign_id: str, submission_id: str, episode_id: str) -> None:
        if not campaign_id or not submission_id or not episode_id:
            raise InvalidContractError("audit trail identifiers must be non-empty")
        self.campaign_id = campaign_id
        self.submission_id = submission_id
        self.episode_id = episode_id
        self._lock = RLock()
        self._events: list[AuditEvent] = []

    def append(self, tick: int, kind: str, payload: dict[str, Any]) -> AuditEvent:
        with self._lock:
            prev = self._events[-1].digest if self._events else GENESIS_DIGEST
            last_tick = self._events[-1].tick if self._events else 0
            if tick < last_tick:
                raise InvalidContractError(f"non-monotonic event tick {tick} < {last_tick}")
            event_seq = len(self._events)
            payload = copy.deepcopy(payload)
            digest = compute_event_digest(
                self.campaign_id,
                self.submission_id,
                self.episode_id,
                tick,
                event_seq,
                kind,
                payload,
                prev,
            )
            event = AuditEvent(
                campaign_id=self.campaign_id,
                submission_id=self.submission_id,
                episode_id=self.episode_id,
                tick=tick,
                event_seq=event_seq,
                kind=kind,
                payload=payload,
                prev_digest=prev,
                digest=digest,
            )
            self._events.append(event)
            return event

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @staticmethod
    def verify_chain(events: tuple[AuditEvent, ...]) -> bool:
        expected_prev = GENESIS_DIGEST
        last_tick = 0
        for expected_seq, event in enumerate(events):
            if event.event_seq != expected_seq:
                return False
            if event.tick < last_tick:
                return False
            if event.prev_digest != expected_prev:
                return False
            recomputed = compute_event_digest(
                event.campaign_id,
                event.submission_id,
                event.episode_id,
                event.tick,
                event.event_seq,
                event.kind,
                event.payload,
                event.prev_digest,
            )
            if event.digest != recomputed:
                return False
            expected_prev = event.digest
            last_tick = event.tick
        return True

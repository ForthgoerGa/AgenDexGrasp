import math
from dataclasses import dataclass

from dg_contracts import BoundaryViolationError, InvalidContractError, ObservationTrack

from .episode import TrustedEpisodeRecord
from .interfaces import IsolationTier, _validate_counts


@dataclass(frozen=True)
class CostRecord:
    simulator_episodes: int
    sim_steps: int
    gpu_hours: float
    gpu_model: str
    llm_tokens_in: int
    llm_tokens_out: int
    llm_tokens_cached: int
    llm_cost_usd: float
    wall_clock_s: float
    human_interventions: int
    human_minutes: float
    marginal_cost_to_threshold: float | None = None
    prior_task_regression_delta: float | None = None
    train_eligible: bool = False
    license_tiers: tuple[str, ...] = ()
    llm_tokens_reasoning: int = 0
    llm_tokens_cache_write: int = 0
    llm_cost_known: bool = True
    metering_provenance: str = "none"
    enforcement_mode: str = "none"
    isolation_tier: str = "dev_degraded"
    attempt_id: str = ""
    tool_calls_total: int = 0
    tool_calls_denied: int = 0
    token_discrepancy: int = 0

    def __post_init__(self) -> None:
        if self.simulator_episodes < 0 or self.sim_steps < 0 or self.human_interventions < 0:
            raise InvalidContractError("counts must be non-negative")
        if self.llm_tokens_in < 0 or self.llm_tokens_out < 0 or self.llm_tokens_cached < 0:
            raise InvalidContractError("token counts must be non-negative")
        _validate_counts(
            llm_tokens_reasoning=self.llm_tokens_reasoning,
            llm_tokens_cache_write=self.llm_tokens_cache_write,
            tool_calls_total=self.tool_calls_total,
            tool_calls_denied=self.tool_calls_denied,
            token_discrepancy=self.token_discrepancy,
        )
        for val, label in (
            (self.gpu_hours, "gpu_hours"),
            (self.llm_cost_usd, "llm_cost_usd"),
            (self.wall_clock_s, "wall_clock_s"),
            (self.human_minutes, "human_minutes"),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise InvalidContractError(f"invalid {label}: {val}")


class CostLedger:
    def __init__(self) -> None:
        self._entries: list[CostRecord] = []

    def record(self, entry: CostRecord) -> None:
        self._entries.append(entry)

    @property
    def entries(self) -> tuple[CostRecord, ...]:
        return tuple(self._entries)

    def summarize(self) -> dict[str, float | int]:
        return {
            "simulator_episodes": sum(e.simulator_episodes for e in self._entries),
            "sim_steps": sum(e.sim_steps for e in self._entries),
            "gpu_hours": float(sum(e.gpu_hours for e in self._entries)),
            "llm_tokens_in": sum(e.llm_tokens_in for e in self._entries),
            "llm_tokens_out": sum(e.llm_tokens_out for e in self._entries),
            "llm_tokens_cached": sum(e.llm_tokens_cached for e in self._entries),
            "llm_tokens_reasoning": sum(e.llm_tokens_reasoning for e in self._entries),
            "llm_tokens_cache_write": sum(e.llm_tokens_cache_write for e in self._entries),
            "llm_cost_usd": float(sum(e.llm_cost_usd for e in self._entries)),
            "llm_cost_all_known": all(e.llm_cost_known for e in self._entries),
            "tool_calls_total": sum(e.tool_calls_total for e in self._entries),
            "tool_calls_denied": sum(e.tool_calls_denied for e in self._entries),
            "wall_clock_s": float(sum(e.wall_clock_s for e in self._entries)),
            "human_interventions": sum(e.human_interventions for e in self._entries),
            "human_minutes": float(sum(e.human_minutes for e in self._entries)),
        }


class TrainingExportGate:
    PRIVILEGED_TRACKS = {ObservationTrack.G0, ObservationTrack.G1, ObservationTrack.ORACLE_CLOUD}
    ALLOWED_SPLITS = {"train", "tier0"}

    @classmethod
    def authorize_export(
        cls,
        record: TrustedEpisodeRecord,
        cost_record: CostRecord,
        approved_license_tiers: set[str],
        allow_privileged: bool = False,
    ) -> dict[str, object]:
        if not cost_record.train_eligible:
            raise BoundaryViolationError("trace is marked train_eligible=False")
        if cost_record.isolation_tier == IsolationTier.REFUSED.value:
            raise BoundaryViolationError("refused isolation cannot enter training export")
        if record.split_name not in cls.ALLOWED_SPLITS:
            raise BoundaryViolationError(f"split {record.split_name} forbidden from training export")
        if not cost_record.license_tiers or not set(cost_record.license_tiers).issubset(approved_license_tiers):
            raise BoundaryViolationError("unapproved license tier in training export")
        if record.track in cls.PRIVILEGED_TRACKS and not allow_privileged:
            raise BoundaryViolationError(f"privileged track {record.track.value} cannot enter visual training export")
        return {
            "episode_id": record.episode_id,
            "task_id": record.task_id.value,
            "split_name": record.split_name,
            "split_digest": record.split_digest,
            "track": record.track.value,
            "license_tiers": list(cost_record.license_tiers),
            "privileged_distillation_only": record.track in cls.PRIVILEGED_TRACKS,
        }

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from dg_contracts import (
    ActionChunk,
    ActionReceipt,
    EmbodimentPublicSpec,
    EpisodeVerdictSummary,
    ExecutionBudget,
    ExecutionMode,
    InvalidContractError,
    ObservationFrame,
    ObservationTrack,
    Pose7D,
    SensorFrameView,
    TaskId,
    TaskPublicSpec,
)

from .audit import AuditEvent
from .episode import TrustedEpisodeRecord


class IsolationTier(str, Enum):
    NAMESPACE_STRICT = "namespace_strict"
    LANDLOCK_RESTRICTED = "landlock_restricted"
    DEV_DEGRADED = "dev_degraded"
    REFUSED = "refused"


class MeteringProvenance(str, Enum):
    TRUSTED_PROXY = "trusted_proxy"
    CLI_STREAM = "cli_stream"
    RECONCILED = "reconciled"
    NONE = "none"


class EnforcementMode(str, Enum):
    HARD_CAP = "hard_cap"
    TURN_SOFT = "turn_soft"
    NONE = "none"


@dataclass(frozen=True)
class IsolationReport:
    tier: IsolationTier
    os_enforced: bool
    fs_confined: bool
    network_isolated: bool
    pid_isolated: bool
    seccomp_enabled: bool
    landlock_abi: int
    cgroup_enforced: bool
    capabilities: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AttemptValidity:
    attempt_id: str
    valid: bool
    reason: str
    isolation_tier: IsolationTier
    metering_provenance: MeteringProvenance
    anomalies: tuple[str, ...] = ()


def _validate_counts(**counts: int) -> None:
    for name, value in counts.items():
        if type(value) is not int or value < 0:
            raise InvalidContractError(f"{name} must be a non-negative integer")


def _validate_measurement(name: str, value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise InvalidContractError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class TokenUsageRecord:
    turn_id: int
    backend: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0
    provenance: MeteringProvenance = MeteringProvenance.NONE
    enforcement: EnforcementMode = EnforcementMode.NONE
    complete: bool = True
    provider_request_id: str = ""
    raw_usage: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise InvalidContractError("backend must be non-empty")
        _validate_counts(
            turn_id=self.turn_id,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_read_tokens=self.cached_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens,
        )
        _validate_measurement("latency_ms", self.latency_ms)
        if self.cost_usd is not None:
            _validate_measurement("cost_usd", self.cost_usd)


@runtime_checkable
class TrustedMcpServer(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any], token: str) -> Any: ...

    def handle(self, request: dict[str, Any], token: str | None = None) -> dict[str, Any] | None: ...


@runtime_checkable
class TrustedMcpBroker(Protocol):
    @property
    def socket_path(self) -> Path: ...

    def start(self) -> Path: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class CompiledSceneSpec:
    episode_id: str
    task_id: TaskId
    track: ObservationTrack
    mode: ExecutionMode
    split_name: str
    split_digest: str
    seed_commitment: str
    hz: float
    hold_s: float
    max_steps: int
    table_height_m: float
    embodiments: tuple[EmbodimentPublicSpec, ...]
    embodiment_urdf_sha256s: tuple[str, ...]
    initial_robot_q: tuple[tuple[float, ...], ...]
    objects: tuple[dict[str, Any], ...]
    target_indices: tuple[int, ...]
    forbidden_indices: tuple[int, ...]
    protected_indices: tuple[int, ...]
    budget: ExecutionBudget
    instruction: str = ""
    task_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimStateSnapshot:
    tick: int
    sim_time_s: float
    q_robots: tuple[tuple[float, ...], ...]
    qd_robots: tuple[tuple[float, ...], ...]
    tau_robots: tuple[tuple[float, ...], ...]
    object_poses: tuple[Pose7D, ...]
    link_forces_n: tuple[tuple[float, float, float], ...]
    link_names: tuple[str, ...]
    sensor_frames: tuple[SensorFrameView, ...] = ()
    penetration_m: float = 0.0
    terminated: bool = False
    termination_reason: str = ""
    hand_upward_force_n: tuple[float, ...] = ()
    hand_net_force_n: tuple[float, ...] = ()
    hand_contact_targets: tuple[tuple[int, ...], ...] = ()
    linear_velocity_m_s: tuple[tuple[float, float, float], ...] = ()
    external_support_n: tuple[float, ...] = ()
    fixture_contact_n: tuple[float, ...] = ()


@dataclass(frozen=True)
class JudgeVerdict:
    success: bool
    reason: str
    failed_checks: tuple[str, ...]
    metrics: dict[str, float | int | bool | str]
    judge_version: str = "1.0.0"


@runtime_checkable
class TrustedTaskCompiler(Protocol):
    def compile_episode(
        self,
        task_id: TaskId,
        split_name: str,
        seed: int,
        track: ObservationTrack,
        mode: ExecutionMode,
    ) -> CompiledSceneSpec: ...


@runtime_checkable
class TrustedSimBackend(Protocol):
    def cold_reset(self, scene: CompiledSceneSpec) -> SimStateSnapshot: ...

    def step(self, target_q: tuple[tuple[float, ...], ...], steps: int) -> SimStateSnapshot: ...

    def get_state(self) -> SimStateSnapshot: ...

    def export_record(
        self,
        scene: CompiledSceneSpec,
        observations_sent: tuple[dict[str, Any], ...],
        actions_applied: tuple[dict[str, Any], ...],
        termination_reason: str,
        events: tuple[AuditEvent, ...] = (),
    ) -> TrustedEpisodeRecord: ...


@runtime_checkable
class TrustedProjector(Protocol):
    def bind_episode(self, scene: CompiledSceneSpec, seed: int) -> TaskPublicSpec: ...

    def project(
        self,
        scene: CompiledSceneSpec,
        snapshot: SimStateSnapshot,
        obs_seq: int,
        remaining_budget: ExecutionBudget,
    ) -> ObservationFrame: ...


@runtime_checkable
class TrustedJudge(Protocol):
    def evaluate(self, record: TrustedEpisodeRecord) -> JudgeVerdict: ...


@runtime_checkable
class TrustedGatewaySession(Protocol):
    def describe_task(self) -> TaskPublicSpec: ...

    def read_observation(self) -> ObservationFrame: ...

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt: ...

    def give_up(self, reason: str) -> EpisodeVerdictSummary: ...

    def revoke(self) -> None: ...

    def export_audit(
        self,
    ) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...], str]: ...

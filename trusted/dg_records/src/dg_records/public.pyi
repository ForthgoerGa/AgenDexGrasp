from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from dg_contracts import (
    ActionChunk,
    ActionReceipt,
    EmbodimentPublicSpec,
    EpisodeVerdictSummary,
    ExecutionBudget,
    ExecutionMode,
    ObservationFrame,
    ObservationTrack,
    Pose7D,
    SensorFrameView,
    TaskId,
    TaskPublicSpec,
)

AUDIT_EVENT_KINDS: frozenset[str]
GENESIS_DIGEST: str


def compute_event_digest(
    campaign_id: str,
    submission_id: str,
    episode_id: str,
    tick: int,
    event_seq: int,
    kind: str,
    payload: dict[str, Any],
    prev_digest: str,
) -> str: ...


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


class AuditTrail:
    def __init__(self, campaign_id: str, submission_id: str, episode_id: str) -> None: ...
    def append(self, tick: int, kind: str, payload: dict[str, Any]) -> AuditEvent: ...
    @property
    def events(self) -> tuple[AuditEvent, ...]: ...
    @staticmethod
    def verify_chain(events: tuple[AuditEvent, ...]) -> bool: ...


@dataclass
class TrustedEpisodeRecord:
    episode_id: str
    task_id: TaskId
    track: ObservationTrack
    mode: ExecutionMode
    split_name: str
    split_digest: str
    seed_commitment: str
    asset_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    embodiment_ids: tuple[str, ...]
    urdf_sha256s: tuple[str, ...]
    target_indices: tuple[int, ...]
    forbidden_indices: tuple[int, ...]
    protected_indices: tuple[int, ...]
    table_height_m: float
    hz: float
    hold_s: float
    q: np.ndarray
    object_poses: np.ndarray
    link_forces_n: np.ndarray
    link_names: tuple[str, ...]
    object_vertices_local: tuple[np.ndarray, ...]
    spawn_poses: np.ndarray
    observations_sent: tuple[dict[str, Any], ...]
    actions_applied: tuple[dict[str, Any], ...]
    termination_reason: str
    object_pair_contacts: tuple[tuple[int, int], ...] = ()
    max_penetration_m: float = 0.0
    hidden_object_props: tuple[dict[str, float | str], ...] = ()
    robot_base_poses: tuple[Pose7D, ...] = ()
    robot_joint_names: tuple[tuple[str, ...], ...] = ()
    object_names: tuple[str, ...] = ()
    task_metadata: dict[str, Any] = field(default_factory=dict)
    events: tuple[AuditEvent, ...] = ()

    def validate(self) -> None: ...
    def save_bundle(self, directory: Path | str) -> Path: ...
    @classmethod
    def load_bundle(cls, directory: Path | str) -> "TrustedEpisodeRecord": ...
    @classmethod
    def load_legacy_pilot_bundle(cls, directory: Path | str) -> "TrustedEpisodeRecord": ...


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


class CostLedger:
    def record(self, entry: CostRecord) -> None: ...
    @property
    def entries(self) -> tuple[CostRecord, ...]: ...
    def summarize(self) -> dict[str, float | int]: ...


class TrainingExportGate:
    @classmethod
    def authorize_export(
        cls,
        record: TrustedEpisodeRecord,
        cost_record: CostRecord,
        approved_license_tiers: set[str],
        allow_privileged: bool = False,
    ) -> dict[str, object]: ...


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


def save_telemetry_bundle(
    directory: Path | str,
    *,
    attempt_id: str,
    cost_record: CostRecord,
    isolation_report: IsolationReport,
    validity: AttemptValidity,
    token_turns: tuple[TokenUsageRecord, ...] = (),
    signing_key: bytes | None = None,
) -> dict[str, Any]: ...


def verify_bundle_manifest(directory: Path | str, *, signing_key: bytes | None = None) -> bool: ...


def load_cost_record(directory: Path | str) -> CostRecord: ...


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

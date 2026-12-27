from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class BoundaryViolationError(Exception): ...
class BudgetExceededError(BoundaryViolationError): ...
class StaleObservationError(BoundaryViolationError): ...
class ReplayTokenError(BoundaryViolationError): ...
class UnauthorizedToolError(BoundaryViolationError): ...
class InvalidContractError(ValueError): ...


class ObservationTrack(str, Enum):
    PC0 = "PC0"
    ORACLE_CLOUD = "ORACLE_CLOUD"
    G0 = "G0"
    G1 = "G1"
    V_M = "V_M"
    V_L = "V_L"
    REAL = "REAL"


class ExecutionMode(str, Enum):
    FROZEN_POLICY = "frozen_policy"
    SKILL_CALLING = "skill_calling"
    SINGLE_TURN_CODING = "single_turn_coding"
    MULTI_TURN_CODING = "multi_turn_coding"
    DIRECT_ACTION = "direct_action"


class TaskId(str, Enum):
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"
    T5 = "T5"
    T6 = "T6"
    T7 = "T7"
    T8 = "T8"
    T9 = "T9"


@dataclass(frozen=True)
class Pose7D:
    xyz_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]

    def to_tuple(self) -> tuple[float, ...]: ...
    @classmethod
    def from_sequence(cls, seq: tuple[float, ...] | list[float]) -> "Pose7D": ...


@dataclass(frozen=True)
class JointState:
    robot_id: str
    joint_names: tuple[str, ...]
    positions_rad: tuple[float, ...]
    velocities_rad_s: tuple[float, ...] | None = None
    efforts_nm: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ObjectGeometryView:
    handle_id: str
    vertices_local_m: tuple[tuple[float, float, float], ...] | None = None
    pose_world: Pose7D | None = None
    role: str = "object"
    bbox_extents_m: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class SensorFrameView:
    camera_id: str
    shape: tuple[int, int, int]
    digest: str
    depth_available: bool = False
    target_mask_handle: str | None = None
    instruction: str | None = None
    tactile_summary: dict[str, float] | None = None
    target_xyz_f32le: bytes = b""
    environment_xyz_f32le: bytes = b""
    hand_upward_force_n: dict[str, float] = field(default_factory=dict)
    hand_net_force_n: dict[str, float] = field(default_factory=dict)
    hand_contact_targets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    mass_kg: dict[str, float] = field(default_factory=dict)
    linear_velocity_m_s: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    external_support_n: dict[str, float] = field(default_factory=dict)
    fixture_contact_n: dict[str, float] = field(default_factory=dict)
    link_contact_forces_n: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    @property
    def target_points_world_m(self) -> tuple[tuple[float, float, float], ...]: ...

    @property
    def environment_points_world_m(self) -> tuple[tuple[float, float, float], ...]: ...


@dataclass(frozen=True)
class ExecutionBudget:
    max_steps: int
    max_actions: int
    max_wall_s: float
    max_tokens: int = 0
    max_tool_calls: int = 0


@dataclass(frozen=True)
class ObservationFrame:
    obs_seq: int
    sim_time_s: float
    track: ObservationTrack
    source: str
    valid: bool
    uncertainty: dict[str, float]
    robot_joints: tuple[JointState, ...]
    objects: tuple[ObjectGeometryView, ...]
    sensors: tuple[SensorFrameView, ...]
    remaining_budget: ExecutionBudget


@dataclass(frozen=True)
class ActionChunk:
    action_id: str
    obs_seq: int
    targets_rad: tuple[tuple[float, ...], ...]
    duration_s: float
    robot_ids: tuple[str, ...] = ("right",)
    joint_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    accepted: bool
    applied_tick: int
    reason: str


@dataclass(frozen=True)
class KinematicJointSpec:
    name: str
    parent: str
    child: str
    joint_type: str
    origin_xyz_m: tuple[float, float, float]
    origin_rpy_rad: tuple[float, float, float]
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    limits_rad: tuple[float, float] | None = None
    velocity_limit_rad_s: float | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset_rad: float = 0.0


@dataclass(frozen=True)
class EmbodimentPublicSpec:
    embodiment_id: str
    side: str
    base_pose_world: Pose7D
    joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    palm_link: str
    fingertip_links: tuple[str, ...]
    arm_dof: int
    hand_dof: int
    kinematic_joints: tuple[KinematicJointSpec, ...] = ()
    link_collision_spheres: tuple[tuple[str, tuple[float, float, float], float], ...] = ()


@dataclass(frozen=True)
class TaskPublicSpec:
    task_id: TaskId
    episode_handle: str
    target_handles: tuple[str, ...]
    forbidden_handles: tuple[str, ...]
    protected_handles: tuple[str, ...]
    robot_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    control_hz: float
    track: ObservationTrack
    mode: ExecutionMode
    budget: ExecutionBudget
    embodiments: tuple[EmbodimentPublicSpec, ...] = ()
    instruction: str = ""
    table_height_m: float = 0.0
    fixtures: tuple[ObjectGeometryView, ...] = ()
    extraction_aabb_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    extraction_min_z_m: float | None = None


@dataclass(frozen=True)
class EpisodeVerdictSummary:
    episode_handle: str
    task_id: TaskId
    success: bool
    reason: str
    terminated_early: bool
    steps_executed: int
    metrics: dict[str, float | int | bool | str] = field(default_factory=dict)


@runtime_checkable
class GatewayEndpoint(Protocol):
    def describe_task(self) -> TaskPublicSpec: ...
    def read_observation(self) -> ObservationFrame: ...
    def submit_action(self, chunk: ActionChunk) -> ActionReceipt: ...
    def give_up(self, reason: str) -> EpisodeVerdictSummary: ...


def observation_receipt(frame: ObservationFrame) -> dict[str, Any]: ...
def to_json_dict(value: Any) -> Any: ...
def pose_from_dict(data: dict[str, Any]) -> Pose7D: ...
def joint_state_from_dict(data: dict[str, Any]) -> JointState: ...
def kinematic_joint_from_dict(data: dict[str, Any]) -> KinematicJointSpec: ...
def object_view_from_dict(data: dict[str, Any]) -> ObjectGeometryView: ...
def sensor_view_from_dict(data: dict[str, Any]) -> SensorFrameView: ...
def budget_from_dict(data: dict[str, Any]) -> ExecutionBudget: ...
def observation_from_dict(data: dict[str, Any]) -> ObservationFrame: ...
def action_chunk_from_dict(data: dict[str, Any]) -> ActionChunk: ...
def action_receipt_from_dict(data: dict[str, Any]) -> ActionReceipt: ...
def embodiment_from_dict(data: dict[str, Any]) -> EmbodimentPublicSpec: ...
def task_spec_from_dict(data: dict[str, Any]) -> TaskPublicSpec: ...
def verdict_summary_from_dict(data: dict[str, Any]) -> EpisodeVerdictSummary: ...

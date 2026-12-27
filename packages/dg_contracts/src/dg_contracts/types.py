import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from .errors import InvalidContractError


def _require_finite(value: float, label: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise InvalidContractError(f"non-finite {label}: {value}")
    return val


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

    def __post_init__(self) -> None:
        if len(self.xyz_m) != 3:
            raise InvalidContractError("xyz_m must have 3 elements")
        if len(self.quat_wxyz) != 4:
            raise InvalidContractError("quat_wxyz must have 4 elements")
        xyz = tuple(_require_finite(v, "xyz_m") for v in self.xyz_m)
        quat = tuple(_require_finite(v, "quat_wxyz") for v in self.quat_wxyz)
        norm = math.sqrt(sum(q * q for q in quat))
        if abs(norm - 1.0) > 1e-3:
            raise InvalidContractError(f"quaternion norm must be ~1.0, got {norm}")
        object.__setattr__(self, "xyz_m", xyz)
        object.__setattr__(self, "quat_wxyz", quat)

    def to_tuple(self) -> tuple[float, ...]:
        return (*self.xyz_m, *self.quat_wxyz)

    @classmethod
    def from_sequence(cls, seq: tuple[float, ...] | list[float]) -> "Pose7D":
        if len(seq) != 7:
            raise InvalidContractError(f"expected 7 elements for Pose7D, got {len(seq)}")
        return cls(
            xyz_m=(float(seq[0]), float(seq[1]), float(seq[2])),
            quat_wxyz=(float(seq[3]), float(seq[4]), float(seq[5]), float(seq[6])),
        )


@dataclass(frozen=True)
class JointState:
    robot_id: str
    joint_names: tuple[str, ...]
    positions_rad: tuple[float, ...]
    velocities_rad_s: tuple[float, ...] | None = None
    efforts_nm: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.robot_id:
            raise InvalidContractError("robot_id must be non-empty")
        n = len(self.joint_names)
        if n == 0 or len(set(self.joint_names)) != n:
            raise InvalidContractError("joint_names must be non-empty and unique")
        if len(self.positions_rad) != n:
            raise InvalidContractError("positions_rad length mismatch")
        pos = tuple(_require_finite(v, "positions_rad") for v in self.positions_rad)
        object.__setattr__(self, "positions_rad", pos)
        if self.velocities_rad_s is not None:
            if len(self.velocities_rad_s) != n:
                raise InvalidContractError("velocities_rad_s length mismatch")
            vel = tuple(_require_finite(v, "velocities_rad_s") for v in self.velocities_rad_s)
            object.__setattr__(self, "velocities_rad_s", vel)
        if self.efforts_nm is not None:
            if len(self.efforts_nm) != n:
                raise InvalidContractError("efforts_nm length mismatch")
            eff = tuple(_require_finite(v, "efforts_nm") for v in self.efforts_nm)
            object.__setattr__(self, "efforts_nm", eff)


@dataclass(frozen=True)
class ObjectGeometryView:
    handle_id: str
    vertices_local_m: tuple[tuple[float, float, float], ...] | None = None
    pose_world: Pose7D | None = None
    role: str = "object"
    bbox_extents_m: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.handle_id:
            raise InvalidContractError("handle_id must be non-empty")
        if self.vertices_local_m is not None:
            pts = tuple(
                tuple(_require_finite(c, "vertices_local_m") for c in pt)
                for pt in self.vertices_local_m
            )
            if not pts or any(len(pt) != 3 for pt in pts):
                raise InvalidContractError("vertices_local_m must be non-empty Nx3")
            object.__setattr__(self, "vertices_local_m", pts)
        if self.bbox_extents_m is not None:
            if len(self.bbox_extents_m) != 3:
                raise InvalidContractError("bbox_extents_m must have 3 elements")
            ext = tuple(_require_finite(v, "bbox_extents_m") for v in self.bbox_extents_m)
            if any(v <= 0.0 for v in ext):
                raise InvalidContractError("bbox_extents_m must be positive")
            object.__setattr__(self, "bbox_extents_m", ext)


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

    def __post_init__(self) -> None:
        for values in (self.hand_upward_force_n, self.hand_net_force_n, self.mass_kg,
                       self.external_support_n, self.fixture_contact_n):
            for value in values.values():
                _require_finite(value, "oracle measurement")
        for velocity in self.linear_velocity_m_s.values():
            if len(velocity) != 3 or not all(math.isfinite(v) for v in velocity):
                raise InvalidContractError("expected finite world velocity triple")
        forces: dict[str, tuple[float, float, float]] = {}
        if not isinstance(self.link_contact_forces_n, dict):
            raise InvalidContractError("expected a link force dictionary")
        for name, vec in self.link_contact_forces_n.items():
            if not isinstance(name, str) or not name:
                raise InvalidContractError("expected a non-empty link name")
            if (not isinstance(vec, Sequence) or isinstance(vec, (str, bytes, bytearray))
                    or len(vec) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vec)):
                raise InvalidContractError("expected a numeric link force triple")
            try:
                force = (float(vec[0]), float(vec[1]), float(vec[2]))
            except OverflowError as exc:
                raise InvalidContractError("link force exceeds float range") from exc
            if not all(math.isfinite(v) for v in force):
                raise InvalidContractError("expected finite link forces")
            forces[str(name)] = force
        object.__setattr__(self, "link_contact_forces_n", forces)
        for cloud in (self.target_xyz_f32le, self.environment_xyz_f32le):
            if not isinstance(cloud, bytes) or len(cloud) % 12:
                raise InvalidContractError("expected packed XYZ float32 triples")
        if not self.camera_id or not self.digest:
            raise InvalidContractError("camera_id and digest must be non-empty")
        if len(self.shape) != 3 or any(d <= 0 for d in self.shape):
            raise InvalidContractError("shape must be positive (H, W, C)")
        if self.tactile_summary is not None:
            cleaned = {k: _require_finite(v, f"tactile[{k}]") for k, v in self.tactile_summary.items()}
            object.__setattr__(self, "tactile_summary", cleaned)

    @property
    def target_points_world_m(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(struct.iter_unpack("<fff", self.target_xyz_f32le))

    @property
    def environment_points_world_m(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(struct.iter_unpack("<fff", self.environment_xyz_f32le))


@dataclass(frozen=True)
class ExecutionBudget:
    max_steps: int
    max_actions: int
    max_wall_s: float
    max_tokens: int = 0
    max_tool_calls: int = 0

    def __post_init__(self) -> None:
        if self.max_steps <= 0 or self.max_actions <= 0:
            raise InvalidContractError("max_steps and max_actions must be positive")
        _require_finite(self.max_wall_s, "max_wall_s")
        if self.max_wall_s <= 0.0:
            raise InvalidContractError("max_wall_s must be positive")
        if self.max_tokens < 0 or self.max_tool_calls < 0:
            raise InvalidContractError("max_tokens and max_tool_calls must be non-negative")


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

    def __post_init__(self) -> None:
        if self.obs_seq < 0:
            raise InvalidContractError("obs_seq must be non-negative")
        t = _require_finite(self.sim_time_s, "sim_time_s")
        if t < 0.0:
            raise InvalidContractError("sim_time_s must be non-negative")
        if not self.source:
            raise InvalidContractError("source must be non-empty")
        unc = {k: _require_finite(v, f"uncertainty[{k}]") for k, v in self.uncertainty.items()}
        object.__setattr__(self, "sim_time_s", t)
        object.__setattr__(self, "uncertainty", unc)


@dataclass(frozen=True)
class ActionChunk:
    action_id: str
    obs_seq: int
    targets_rad: tuple[tuple[float, ...], ...]
    duration_s: float
    robot_ids: tuple[str, ...] = ("right",)
    joint_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.action_id:
            raise InvalidContractError("action_id must be non-empty")
        if not self.robot_ids or any(not r for r in self.robot_ids):
            raise InvalidContractError("robot_ids must be non-empty")
        if self.obs_seq < 0:
            raise InvalidContractError("obs_seq must be non-negative")
        dur = _require_finite(self.duration_s, "duration_s")
        if dur <= 0.0:
            raise InvalidContractError("duration_s must be positive")
        if not self.targets_rad:
            raise InvalidContractError("targets_rad must be non-empty")
        width = len(self.targets_rad[0])
        if width == 0:
            raise InvalidContractError("targets_rad rows must be non-empty")
        normalized = []
        for row in self.targets_rad:
            if len(row) != width:
                raise InvalidContractError("targets_rad rows must share identical dimension")
            normalized.append(tuple(_require_finite(v, "targets_rad") for v in row))
        if self.joint_names and len(self.joint_names) != width:
            raise InvalidContractError("joint_names length must match targets_rad width")
        object.__setattr__(self, "duration_s", dur)
        object.__setattr__(self, "targets_rad", tuple(normalized))


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    accepted: bool
    applied_tick: int
    reason: str

    def __post_init__(self) -> None:
        if not self.action_id:
            raise InvalidContractError("action_id must be non-empty")
        if self.applied_tick < 0:
            raise InvalidContractError("applied_tick must be non-negative")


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

    def __post_init__(self) -> None:
        if not self.name or not self.parent or not self.child:
            raise InvalidContractError("kinematic joint name, parent, and child must be non-empty")
        if self.joint_type not in {"fixed", "revolute", "continuous", "prismatic"}:
            raise InvalidContractError(f"invalid joint_type: {self.joint_type}")
        if len(self.origin_xyz_m) != 3 or len(self.origin_rpy_rad) != 3 or len(self.axis) != 3:
            raise InvalidContractError("kinematic joint vectors must have 3 elements")
        xyz = tuple(_require_finite(v, "origin_xyz_m") for v in self.origin_xyz_m)
        rpy = tuple(_require_finite(v, "origin_rpy_rad") for v in self.origin_rpy_rad)
        axis = tuple(_require_finite(v, "axis") for v in self.axis)
        if self.joint_type != "fixed" and math.sqrt(sum(v * v for v in axis)) < 1e-8:
            raise InvalidContractError("non-fixed kinematic joint requires nonzero axis")
        limits = None
        if self.limits_rad is not None:
            if len(self.limits_rad) != 2:
                raise InvalidContractError("limits_rad must have 2 elements")
            lo = _require_finite(self.limits_rad[0], "limits_rad_lo")
            hi = _require_finite(self.limits_rad[1], "limits_rad_hi")
            if lo > hi:
                raise InvalidContractError(f"inverted joint limit: {(lo, hi)}")
            limits = (lo, hi)
        vel = None
        if self.velocity_limit_rad_s is not None:
            vel = _require_finite(self.velocity_limit_rad_s, "velocity_limit_rad_s")
            if vel <= 0.0:
                raise InvalidContractError("velocity_limit_rad_s must be positive")
        mult = _require_finite(self.mimic_multiplier, "mimic_multiplier")
        off = _require_finite(self.mimic_offset_rad, "mimic_offset_rad")
        if self.mimic_joint is not None and not self.mimic_joint:
            raise InvalidContractError("mimic_joint must be non-empty when set")
        object.__setattr__(self, "origin_xyz_m", xyz)
        object.__setattr__(self, "origin_rpy_rad", rpy)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "limits_rad", limits)
        object.__setattr__(self, "velocity_limit_rad_s", vel)
        object.__setattr__(self, "mimic_multiplier", mult)
        object.__setattr__(self, "mimic_offset_rad", off)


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

    def __post_init__(self) -> None:
        if not self.embodiment_id or not self.palm_link:
            raise InvalidContractError("embodiment_id and palm_link must be non-empty")
        if self.side not in {"left", "right", "single"}:
            raise InvalidContractError(f"invalid side: {self.side}")
        if self.arm_dof < 0 or self.hand_dof < 0:
            raise InvalidContractError("arm_dof and hand_dof must be non-negative")
        n = len(self.joint_names)
        if n == 0 or n != self.arm_dof + self.hand_dof:
            raise InvalidContractError("joint count must equal arm_dof + hand_dof")
        if len(self.joint_limits_rad) != n:
            raise InvalidContractError("joint_limits_rad length mismatch")
        for lo, hi in self.joint_limits_rad:
            _require_finite(lo, "joint_limit_lo")
            _require_finite(hi, "joint_limit_hi")
            if lo > hi:
                raise InvalidContractError(f"inverted joint limit: {(lo, hi)}")
        cleaned_spheres = []
        for sphere in self.link_collision_spheres:
            if isinstance(sphere, dict):
                link_name = sphere["link"]
                center = sphere["center_m"] if "center_m" in sphere else sphere["center"]
                radius = sphere["radius_m"] if "radius_m" in sphere else sphere["radius"]
            elif hasattr(sphere, "link"):
                link_name = sphere.link
                center = sphere.center_m if hasattr(sphere, "center_m") else sphere.center
                radius = sphere.radius_m if hasattr(sphere, "radius_m") else sphere.radius
            else:
                link_name, center, radius = sphere
            if not link_name:
                raise InvalidContractError("link_collision_spheres link name must be non-empty")
            if len(center) != 3:
                raise InvalidContractError("link_collision_sphere center must have length 3")
            c = tuple(_require_finite(v, "link_collision_sphere_center_m") for v in center)
            r = _require_finite(radius, "link_collision_sphere_radius_m")
            if r <= 0.0:
                raise InvalidContractError("link_collision_sphere radius must be positive")
            cleaned_spheres.append((str(link_name), c, r))
        object.__setattr__(self, "link_collision_spheres", tuple(cleaned_spheres))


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

    def __post_init__(self) -> None:
        if not self.episode_handle:
            raise InvalidContractError("episode_handle must be non-empty")
        if not self.target_handles:
            raise InvalidContractError("target_handles must be non-empty")
        if not self.robot_names:
            raise InvalidContractError("robot_names must be non-empty")
        if len(self.joint_names) != len(self.joint_limits_rad) or not self.joint_names:
            raise InvalidContractError("joint_names and joint_limits_rad must be non-empty and aligned")
        hz = _require_finite(self.control_hz, "control_hz")
        if hz <= 0.0:
            raise InvalidContractError("control_hz must be positive")
        th = _require_finite(self.table_height_m, "table_height_m")
        aabb = None
        if self.extraction_aabb_m is not None:
            if len(self.extraction_aabb_m) != 2 or len(self.extraction_aabb_m[0]) != 3 or len(self.extraction_aabb_m[1]) != 3:
                raise InvalidContractError("extraction_aabb_m must be a 2x3 pair of bounds")
            lo = tuple(_require_finite(v, "extraction_aabb_lo") for v in self.extraction_aabb_m[0])
            hi = tuple(_require_finite(v, "extraction_aabb_hi") for v in self.extraction_aabb_m[1])
            if any(a >= b for a, b in zip(lo, hi, strict=True)):
                raise InvalidContractError("extraction_aabb_m lower bound must be strictly below upper bound")
            aabb = (lo, hi)
        min_z = None
        if self.extraction_min_z_m is not None:
            min_z = _require_finite(self.extraction_min_z_m, "extraction_min_z_m")
        object.__setattr__(self, "control_hz", hz)
        object.__setattr__(self, "table_height_m", th)
        object.__setattr__(self, "extraction_aabb_m", aabb)
        object.__setattr__(self, "extraction_min_z_m", min_z)


@dataclass(frozen=True)
class EpisodeVerdictSummary:
    episode_handle: str
    task_id: TaskId
    success: bool
    reason: str
    terminated_early: bool
    steps_executed: int
    metrics: dict[str, float | int | bool | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.episode_handle or not self.reason:
            raise InvalidContractError("episode_handle and reason must be non-empty")
        if self.steps_executed < 0:
            raise InvalidContractError("steps_executed must be non-negative")

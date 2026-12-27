from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from numpy import ndarray
from numpy.typing import ArrayLike

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, ObjectGeometryView, Pose7D

Vec3 = tuple[float, float, float]
BasePose = Pose7D | ArrayLike | None


def normalize_quat_wxyz(quat: ArrayLike) -> ndarray: ...
def quat_wxyz_to_matrix(quat: ArrayLike) -> ndarray: ...
def matrix_to_quat_wxyz(rotation: ArrayLike) -> ndarray: ...
def euler_xyz_to_matrix(roll: float | ArrayLike, pitch: float | None = None,
                        yaw: float | None = None) -> ndarray: ...
def pose7d_to_matrix(pose: Pose7D | ArrayLike) -> ndarray: ...
def matrix_to_pose7d(matrix: ArrayLike) -> Pose7D: ...
def transform_points(points: ArrayLike, transform: Pose7D | ArrayLike) -> ndarray: ...
def point_cloud_extents(points: ArrayLike) -> ndarray: ...
def compute_bounds(points: ArrayLike | ObjectGeometryView) -> tuple[ndarray, ndarray]: ...
def chord_depth_flatness(points: ArrayLike) -> tuple[float, float, float]: ...
def corridor_clearance_m(start_m: ArrayLike, end_m: ArrayLike,
                         blockers: Iterable[ObjectGeometryView], radius_m: float = 0.) -> float: ...
def top_clearance_blocked(target: ObjectGeometryView, blockers: Iterable[ObjectGeometryView],
                          clearance_m: float = .20, radius_m: float = .04) -> bool: ...


@dataclass(frozen=True)
class UrdfArmHandChain:
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    origins: tuple[Vec3, ...]
    axes: tuple[Vec3, ...]
    palm_offset: Vec3 = ...
    base_pose: Pose7D = ...
    origin_rpys: tuple[Vec3, ...] = ...
    palm_rpy: Vec3 = ...
    @property
    def joint_names(self) -> tuple[str, ...]: ...
    @property
    def arm_dof(self) -> int: ...
    @property
    def hand_dof(self) -> int: ...
    @classmethod
    def from_urdf_xml(cls, xml_text: str) -> "UrdfArmHandChain": ...


def default_xarm7_xhand_chain(side: Literal["left", "right"] = "right") -> UrdfArmHandChain: ...
def forward_kinematics(chain: UrdfArmHandChain, q_arm: ArrayLike,
                       base_pose: BasePose = None) -> tuple[ndarray, ndarray]: ...
def inverse_kinematics(chain: UrdfArmHandChain, q_init: ArrayLike, target_pos_m: ArrayLike,
                       target_rot: ArrayLike, base_pose: BasePose = None,
                       max_iters: int = 64, damping: float = .05,
                       joint_limits_rad: ArrayLike | None = None, limit_margin_rad: float = 0.) -> ndarray: ...
def phase_ramp(steps: int) -> ndarray: ...
def linear_joint_trajectory(start: ArrayLike, end: ArrayLike, steps: int) -> ndarray: ...
def grasp_approach_basis(yaw_rad: float, pitch_deg: float) -> tuple[ndarray, ndarray, ndarray]: ...
def smoothstep_quintic(steps: int) -> ndarray: ...
def xhand_self_collision_filtered_pairs(link_names: Sequence[str]) -> tuple[tuple[str, str], ...]: ...


class UrdfKinematicTree:
    link_names: tuple[str, ...]
    root_link: str
    leaf_links: tuple[str, ...]
    active_joint_names: tuple[str, ...]
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    palm_link: str
    joint_velocity_limits_rad_s: tuple[float | None, ...]
    @classmethod
    def from_urdf_xml(cls, xml_text: str, *, palm_link: str | None = None) -> "UrdfKinematicTree": ...
    @classmethod
    def from_urdf_path(cls, urdf_path: str | Path, *, palm_link: str | None = None) -> "UrdfKinematicTree": ...
    @classmethod
    def from_kinematic_joints(cls, kinematic_joints: Sequence[KinematicJointSpec], *,
                              palm_link: str | None = None,
                              arm_joint_names: Sequence[str] = ()) -> "UrdfKinematicTree": ...
    def link_transforms(self, q_active: ArrayLike, base_pose: BasePose = None) -> dict[str, ndarray]: ...
    def arm_hand_chain(self, base_pose: BasePose = None) -> UrdfArmHandChain: ...


def kinematic_tree_from_embodiment(embodiment: EmbodimentPublicSpec) -> UrdfKinematicTree: ...
def arm_hand_chain_from_embodiment(embodiment: EmbodimentPublicSpec) -> UrdfArmHandChain: ...
def hand_kinematic_frame(tree: UrdfKinematicTree, palm_link: str, fingertip_links: Sequence[str],
                         q_open: ArrayLike | None = None,
                         q_closed: ArrayLike | None = None) -> dict[str, Any]: ...
def hand_collision_spheres(tree: UrdfKinematicTree, q_hand: ArrayLike, *, palm_link: str,
                           palm_frame: Pose7D | ArrayLike | None = None,
                           finger_radius_m: float = .010,
                           palm_radius_m: float = .028) -> tuple[ndarray, ndarray]: ...


def screen_six_yaw_reachability(tree: UrdfKinematicTree, sample_points_world_m: ArrayLike,
                                palm_height_m: float = .146,
                                joint_limits_rad: ArrayLike | None = None) -> dict[str, Any]: ...
def xhand_collision_spheres(hand_q_rad: ArrayLike,
                            palm_frame: Pose7D | ArrayLike | None = None) -> tuple[ndarray, ndarray]: ...
def solve_independent_dls_ik(chain: UrdfArmHandChain, q_init: ArrayLike, target_pos_m: ArrayLike,
                             target_rot: ArrayLike, base_pose: BasePose = None, max_iters: int = 28,
                             damping: float = .001, step_limit_rad: float = .22,
                             joint_limits_rad: ArrayLike | None = None, limit_margin_rad: float = .015,
                             tol: float = 8e-5) -> ndarray: ...


@dataclass(frozen=True)
class TrajectoryDryRunReport:
    ok: bool
    violations: tuple[str, ...]
    max_arm_vel_rad_s: float
    max_arm_accel_rad_s2: float
    max_arm_jerk_rad_s3: float
    max_hand_vel_rad_s: float
    min_joint_margin_rad: float
    min_table_clearance_m: float
    min_fixture_clearance_m: float
    min_tip_to_target_m: float
    worst_tick: int


def check_pose_clearance(
    embodiment: EmbodimentPublicSpec, q: ArrayLike, *, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (), target_centers_m: ArrayLike = (),
) -> dict[str, float]: ...
def verify_waypoints_kinematics(
    embodiment: EmbodimentPublicSpec, q_trajectory: ArrayLike, *, dt_s: float = 1.0 / 120.0,
    table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    target_centers_m: ArrayLike = (), arm_vel_limit_rad_s: float = 8.0,
    arm_accel_limit_rad_s2: float = 120.0, arm_jerk_limit_rad_s3: float = 5000.0,
    hand_vel_limit_rad_s: float = 20.0, clearance_margin_m: float = 0.0, sample_stride: int = 4,
) -> TrajectoryDryRunReport: ...


@dataclass(frozen=True)
class SweptClearanceReport:
    min_clearance_m: float
    worst_tick: int
    worst_link: str
    worst_obstacle: str
    witness_robot_m: tuple[float, float, float]
    witness_obstacle_m: tuple[float, float, float]
    separation_normal: tuple[float, float, float]
    per_tick_min_m: tuple[float, ...]


def swept_clearance_profile(
    embodiment: EmbodimentPublicSpec, q_trajectory: ArrayLike, *, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (), obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    carried_hull_local_m: ArrayLike = (), sample_stride: int = 2,
) -> SweptClearanceReport: ...
def batch_grasp_sweep(
    embodiment: EmbodimentPublicSpec, q_candidates: ArrayLike, *, target_pose_world: Pose7D | ArrayLike,
    target_extents_m: ArrayLike, table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
) -> list[dict]: ...


def estimate_point_cloud_normals(
    points_m: ArrayLike, *, k: int = 12, outward_center_m: ArrayLike | None = None,
) -> ndarray: ...
def query_point_cloud_sdf(
    query_points_m: ArrayLike, surface_points_m: ArrayLike, *, surface_normals: ArrayLike | None = None,
) -> tuple[ndarray, ndarray, ndarray]: ...
def sample_antipodal_grasp_candidates(
    points_world_m: ArrayLike, *, max_aperture_m: float = 0.12, min_aperture_m: float = 0.006,
    table_height_m: float = 0.0, min_table_clearance_m: float = 0.003,
    friction_mu: float = 0.6, max_candidates: int = 24,
) -> list[dict[str, Any]]: ...
def solve_collision_avoiding_ik(
    embodiment: EmbodimentPublicSpec, q_init: ArrayLike, target_pos_m: ArrayLike, target_rot: ArrayLike,
    *, q_hand: ArrayLike | None = None, table_height_m: float = 0.0,
    fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    safety_margin_m: float = 0.015, obstacle_weight: float = 1.5, nullspace_weight: float = 0.15,
    max_iters: int = 48, damping: float = 0.02, step_limit_rad: float = 0.18,
    limit_margin_rad: float = 0.01, tol: float = 1e-4,
) -> tuple[ndarray, dict[str, float]]: ...
def plan_collision_free_joint_path(
    embodiment: EmbodimentPublicSpec, q_start: ArrayLike, q_goal: ArrayLike, *,
    table_height_m: float = 0.0, fixtures: Iterable[ObjectGeometryView] = (),
    obstacle_boxes: Iterable[ObjectGeometryView | ArrayLike | dict] = (),
    carried_hull_local_m: ArrayLike = (), min_clearance_m: float = 0.004,
    steps: int = 64, max_samples: int = 96, seed: int = 0,
) -> tuple[ndarray, SweptClearanceReport]: ...
def solve_surface_compensated_closure(
    embodiment: EmbodimentPublicSpec, q_arm_open: ArrayLike, q_hand_open: ArrayLike,
    q_hand_closed: ArrayLike, *, support_height_m: float = 0.0, min_tip_clearance_m: float = 0.0025,
    knots: int = 7, steps: int = 48,
) -> ndarray: ...


def is_thumb_link(name: str) -> bool: ...
def trajectory_link_frames(emb: EmbodimentPublicSpec, tree: UrdfKinematicTree, q: ndarray) -> dict[str, ndarray]: ...

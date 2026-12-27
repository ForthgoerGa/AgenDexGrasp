from dataclasses import dataclass
from typing import Callable

from numpy import ndarray

from ._motion import Arm
from dg_contracts import EmbodimentPublicSpec, ActionChunk, ObjectGeometryView, ObservationFrame, Pose7D, TaskPublicSpec

Planner = Callable[..., tuple[ActionChunk, ...]]


@dataclass(frozen=True)
class SkillSpec:
    name: str
    planner: Planner


class SkillRegistry:
    def __init__(self) -> None: ...
    def register(self, spec: SkillSpec) -> None: ...
    def resolve(self, name: str) -> SkillSpec: ...


def plan_general_grasp(spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
                       blockers: tuple[ObjectGeometryView, ...]) -> tuple[ActionChunk, ...]: ...
def plan_clutter_grasp(spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
                       distractors: tuple[ObjectGeometryView, ...]) -> tuple[ActionChunk, ...]: ...
def plan_confined_grasp(spec: TaskPublicSpec, obs: ObservationFrame, target: ObjectGeometryView,
                        blockers: tuple[ObjectGeometryView, ...]) -> tuple[ActionChunk, ...]: ...
def plan_multi_grasp(spec: TaskPublicSpec, obs: ObservationFrame, targets: tuple[ObjectGeometryView, ...],
                     distractors: tuple[ObjectGeometryView, ...] = ()) -> tuple[ActionChunk, ...]: ...
def detect_bimanual_mode(target: ObjectGeometryView) -> str: ...
def plan_bimanual_grasp(spec: TaskPublicSpec, obs: ObservationFrame,
                        target: ObjectGeometryView) -> tuple[ActionChunk, ...]: ...
def apply_bimanual_catch_up(spec: TaskPublicSpec, obs: ObservationFrame, initial_z_m: float,
                            hold_chunk: ActionChunk) -> ActionChunk: ...
def apply_bimanual_pitch_follow(spec: TaskPublicSpec, obs: ObservationFrame, initial_pose: Pose7D,
                                hold_chunk: ActionChunk) -> ActionChunk: ...
def default_skill_registry() -> SkillRegistry: ...


def arms_for(spec: TaskPublicSpec, obs: ObservationFrame, count: int = 1) -> tuple[Arm, ...]: ...
def default_hand_closure(body: EmbodimentPublicSpec) -> ndarray: ...
def palmar_grasp_basis(yaw_rad: float, tilt_deg: float = 22.0) -> ndarray: ...


@dataclass(frozen=True, slots=True)
class CloudFrame:
    tick: int
    targets_m: tuple[ndarray, ...]
    environment_m: ndarray
    q_rad: ndarray


class CloudAttempt:
    def __init__(self, task: str, bodies: tuple[EmbodimentPublicSpec, ...],
                 controller: Callable[[CloudFrame], ndarray], *, simulated: bool = False,
                 max_ticks: int = 480) -> None: ...
    @property
    def finished(self) -> bool: ...
    def step(self, tick: int, object_xyz_m: ndarray | tuple[ndarray, ...],
             environment_xyz_m: ndarray, q_rad: ndarray) -> ndarray: ...


def make_cloud_attempt(task: str, hand: str, bodies: tuple[EmbodimentPublicSpec, ...],
                       *, simulated: bool = False, max_ticks: int = 480) -> CloudAttempt: ...


def make_cloud_candidate(task: str, hand: str, bodies: tuple[EmbodimentPublicSpec, ...],
                         *, simulated: bool = False, max_ticks: int = 480) -> CloudAttempt: ...

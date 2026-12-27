from dataclasses import dataclass
from typing import Callable

from dg_contracts import ActionChunk

Planner = Callable[..., tuple[ActionChunk, ...]]


@dataclass(frozen=True)
class SkillSpec:
    name: str
    planner: Planner


class SkillRegistry:
    def __init__(self):
        self._skills: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        if not spec.name or not callable(spec.planner) or spec.name in self._skills:
            raise ValueError("invalid or duplicate skill")
        self._skills[spec.name] = spec

    def resolve(self, name: str) -> SkillSpec:
        return self._skills[name]


def default_skill_registry() -> SkillRegistry:
    from .bimanual_grasp import plan_bimanual_grasp
    from .clutter_grasp import plan_clutter_grasp
    from .confined_grasp import plan_confined_grasp
    from .general_grasp import plan_general_grasp
    from .multi_grasp import plan_multi_grasp

    registry = SkillRegistry()
    for name, planner in (("general", plan_general_grasp), ("clutter", plan_clutter_grasp),
                          ("confined", plan_confined_grasp),
                          ("multi", plan_multi_grasp), ("bimanual", plan_bimanual_grasp)):
        registry.register(SkillSpec(name, planner))
    return registry

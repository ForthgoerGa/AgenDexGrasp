from dg_contracts import ExecutionBudget, ObservationFrame, TaskPublicSpec
from dg_records import CompiledSceneSpec, SimStateSnapshot


class TrackProjector:
    include_tactile_on_real: bool

    def __init__(self, include_tactile_on_real: bool = True) -> None: ...
    def bind_episode(self, scene: CompiledSceneSpec, seed: int) -> TaskPublicSpec: ...
    def project(
        self,
        scene: CompiledSceneSpec,
        snapshot: SimStateSnapshot,
        obs_seq: int,
        remaining_budget: ExecutionBudget,
    ) -> ObservationFrame: ...


def verify_sentinel_invariance(
    scene_a: CompiledSceneSpec,
    scene_b: CompiledSceneSpec,
    snapshot: SimStateSnapshot,
    *,
    seed: int = 0,
    obs_seq: int = 0,
    remaining_budget: ExecutionBudget | None = None,
) -> bool: ...

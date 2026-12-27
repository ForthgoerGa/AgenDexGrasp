from collections.abc import Iterable
from copy import deepcopy

from dg_contracts import (
    ActionChunk, ActionReceipt, BoundaryViolationError, BudgetExceededError,
    EpisodeVerdictSummary, GatewayEndpoint, ObservationFrame, ReplayTokenError,
    StaleObservationError, TaskPublicSpec,
)


class ReplayGatewayDouble(GatewayEndpoint):
    def __init__(self, spec: TaskPublicSpec, observations: Iterable[ObservationFrame]):
        self._spec = spec
        self._frames = deepcopy(tuple(observations))
        if not self._frames:
            raise ValueError("replay requires an observation")
        self._actions: list[ActionChunk] = []
        self._tick = 0
        self._seq = None
        self._closed = False

    @property
    def actions(self) -> tuple[ActionChunk, ...]:
        return tuple(self._actions)

    def _require_open(self) -> None:
        if self._closed:
            raise BoundaryViolationError("episode ended")

    def describe_task(self) -> TaskPublicSpec:
        self._require_open()
        return self._spec

    def read_observation(self) -> ObservationFrame:
        self._require_open()
        frame = self._frames[min(len(self._actions), len(self._frames) - 1)]
        self._seq = frame.obs_seq
        return deepcopy(frame)

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        self._require_open()
        if any(a.action_id == chunk.action_id for a in self._actions):
            raise ReplayTokenError(chunk.action_id)
        if chunk.obs_seq != self._seq:
            raise StaleObservationError(str(chunk.obs_seq))
        tick = self._tick + len(chunk.targets_rad)
        budget = self._spec.budget
        if len(self._actions) >= budget.max_actions or tick > budget.max_steps:
            raise BudgetExceededError("replay budget exhausted")
        self._actions.append(chunk)
        self._tick = tick
        self._seq = None
        return ActionReceipt(chunk.action_id, True, tick, "accepted")

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        self._require_open()
        summary = EpisodeVerdictSummary(
            self._spec.episode_handle, self._spec.task_id, False, reason, True, self._tick
        )
        self._closed = True
        return summary

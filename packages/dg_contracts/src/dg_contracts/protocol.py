from typing import Protocol, runtime_checkable

from .types import (
    ActionChunk,
    ActionReceipt,
    EpisodeVerdictSummary,
    ObservationFrame,
    TaskPublicSpec,
)


@runtime_checkable
class GatewayEndpoint(Protocol):
    def describe_task(self) -> TaskPublicSpec: ...

    def read_observation(self) -> ObservationFrame: ...

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt: ...

    def give_up(self, reason: str) -> EpisodeVerdictSummary: ...

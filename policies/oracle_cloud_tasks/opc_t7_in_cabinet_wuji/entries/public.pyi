from collections.abc import Mapping
from dataclasses import dataclass

from dg_contracts import EpisodeVerdictSummary, TaskId
from dg_sdk import PolicyClient


@dataclass(frozen=True)
class FrozenEntrySpec:
    name: str
    task_id: TaskId
    entrypoint: str


ENTRY_REGISTRY: Mapping[str, FrozenEntrySpec]


def resolve_entry(name: str) -> FrozenEntrySpec: ...
def run_episode(client: PolicyClient) -> EpisodeVerdictSummary: ...
def run_t3_clutter(client: PolicyClient) -> EpisodeVerdictSummary: ...
def run_t5_multi(client: PolicyClient) -> EpisodeVerdictSummary: ...
def run_t6_bimanual(client: PolicyClient) -> EpisodeVerdictSummary: ...

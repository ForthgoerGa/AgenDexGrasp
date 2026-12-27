from dataclasses import dataclass
from types import MappingProxyType

from dg_contracts import TaskId


@dataclass(frozen=True)
class FrozenEntrySpec:
    name: str
    task_id: TaskId
    entrypoint: str


ENTRY_REGISTRY = MappingProxyType(
    {
        "t5_multi": FrozenEntrySpec("t5_multi", TaskId.T5, "entries.t5_multi:run_episode"),
    }
)


def resolve_entry(name: str) -> FrozenEntrySpec:
    return ENTRY_REGISTRY[name]

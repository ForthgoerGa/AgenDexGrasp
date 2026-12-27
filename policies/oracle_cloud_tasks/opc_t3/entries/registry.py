from dataclasses import dataclass
from types import MappingProxyType

from dg_contracts import TaskId


@dataclass(frozen=True)
class FrozenEntrySpec:
    name: str
    task_id: TaskId
    entrypoint: str


ENTRY_REGISTRY = MappingProxyType({
    "t1_general": FrozenEntrySpec("t1_general", TaskId.T1, "entries.t1_general:run_episode"),
    "t3_clutter": FrozenEntrySpec("t3_clutter", TaskId.T3, "entries.t3_clutter:run_episode"),
    "t5_multi": FrozenEntrySpec("t5_multi", TaskId.T5, "entries.t5_multi:run_episode"),
    "t6_bimanual": FrozenEntrySpec("t6_bimanual", TaskId.T6, "entries.t6_bimanual:run_episode")
})


def resolve_entry(name: str) -> FrozenEntrySpec:
    return ENTRY_REGISTRY[name]

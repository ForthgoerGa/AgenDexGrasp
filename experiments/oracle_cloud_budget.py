"""Task horizons for live cloud training and legacy four-second reports."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tomllib


_ROOT = Path(__file__).resolve().parents[1] / "protocols/public"
_LEGACY = (_ROOT / "oracle_cloud_v1.toml").read_bytes()
_ACTIVE = (_ROOT / "oracle_cloud_v2.toml").read_bytes()
LEGACY_PROTOCOL = hashlib.sha256(_LEGACY).hexdigest()
PROTOCOL = hashlib.sha256(_ACTIVE).hexdigest()
_RULES = tomllib.loads(_ACTIVE.decode())


@dataclass(frozen=True)
class CloudBudget:
    max_ticks: int
    wall_s: float
    min_ticks: int = _RULES["min_completed_tick"]

    @property
    def gateway_limit(self) -> int:
        # INVARIANT: The last observation needs a nonempty budget after the last action.
        return self.max_ticks + _RULES["gateway_reserve"]

    def completed(self, tick: int) -> bool:
        return type(tick) is int and self.min_ticks <= tick <= self.max_ticks


def cloud_budget(task: str, protocol: str = PROTOCOL) -> CloudBudget:
    name = "T7_in_box" if task == "T7" else task
    if name not in _RULES["max_ticks"]:
        raise ValueError("unsupported cloud task")
    if protocol == LEGACY_PROTOCOL:
        return CloudBudget(480, 240.)
    if protocol != PROTOCOL:
        raise ValueError("unknown cloud protocol")
    return CloudBudget(_RULES["max_ticks"][name], float(_RULES["wall_s"][name]))

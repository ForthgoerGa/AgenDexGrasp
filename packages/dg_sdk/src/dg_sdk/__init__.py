from collections.abc import Callable
from typing import TYPE_CHECKING

from .client import PolicyClient
from .replay_double import ReplayGatewayDouble

if TYPE_CHECKING:
    from .mcp_bridge import run_stdio_bridge

__all__ = ["PolicyClient", "ReplayGatewayDouble", "run_stdio_bridge"]


def __getattr__(name: str) -> Callable[..., int]:
    if name == "run_stdio_bridge":
        from .mcp_bridge import run_stdio_bridge

        return run_stdio_bridge
    raise AttributeError(name)

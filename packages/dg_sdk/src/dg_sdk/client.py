import json
import math
import os
from typing import Any

from dg_contracts import (
    ActionChunk, ActionReceipt, EpisodeVerdictSummary, GatewayEndpoint, SensorFrameView,
    ObservationFrame, TaskPublicSpec,
)


def _debug_value(value: Any) -> Any:
    if isinstance(value, str):
        return value[:120]
    if isinstance(value, dict):
        return {str(k)[:120]: _debug_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_debug_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class PolicyClient:
    __slots__ = ("_endpoint", "_debug_log")

    def __init__(self, endpoint: GatewayEndpoint):
        self._endpoint = endpoint
        self._debug_log = os.environ.get("DG_DEV_DEBUG_LOG")

    def log_debug(self, event: str, **fields: Any) -> None:
        if not self._debug_log:
            return
        try:
            import fcntl

            row = _debug_value(dict(event=event, **fields))
            line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
            if self._debug_log == "/dev/stderr":
                if len(line) <= 4096:
                    os.write(2, line)
                return
            with open(self._debug_log, "a+b") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0)
                data = stream.read(65537)
                if len(data) + len(line) <= 65536 and data.count(b"\n") < 512:
                    stream.write(line)
                    stream.flush()
        except (ImportError, OSError, TypeError, ValueError, RecursionError):
            return

    def debug_candidate(self, phase: str, accepted: bool, reason: str = "",
                        margins: dict[str, float] | None = None, candidate: int | None = None) -> None:
        if not self._debug_log:
            return
        self.log_debug("candidate", phase=phase, accepted=accepted, reason=reason,
                       margins=margins or {}, candidate=candidate)

    def describe_task(self) -> TaskPublicSpec:
        return self._endpoint.describe_task()

    def read_observation(self) -> ObservationFrame:
        return self._endpoint.read_observation()

    @staticmethod
    def oracle_physics(frame: ObservationFrame) -> SensorFrameView | None:
        return next((s for s in frame.sensors if s.camera_id == "g1_physics"), None)

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        return self._endpoint.submit_action(chunk)

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        return self._endpoint.give_up(reason)

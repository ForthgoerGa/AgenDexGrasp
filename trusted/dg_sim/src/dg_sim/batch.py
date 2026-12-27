"""Run simulators in separate processes and return batch results in slot order."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from multiprocessing import get_context
from multiprocessing.connection import Connection
from threading import Lock
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

from dg_contracts import BoundaryViolationError, InvalidContractError
from dg_records import (
    AuditEvent,
    CompiledSceneSpec,
    SimStateSnapshot,
    TrustedEpisodeRecord,
    TrustedSimBackend,
)

from .cpu_backend import DeterministicCpuSimBackend
from .isaac_driver import IsaacPhysxBackend, launch_headless_app

_Target = tuple[tuple[float, ...], ...]
_States = tuple[SimStateSnapshot, ...]


@runtime_checkable
class BatchSimBackend(Protocol):
    def reset_batch(self, scenes: Sequence[CompiledSceneSpec]) -> _States: ...
    def step_batch(self, targets: Sequence[_Target], steps: int) -> _States: ...
    def get_states(self) -> _States: ...
    def slot(self, index: int) -> TrustedSimBackend: ...
    def close(self) -> None: ...


def _isaac(resources: ExitStack) -> TrustedSimBackend:
    app = resources.enter_context(closing(launch_headless_app()))
    return resources.enter_context(closing(IsaacPhysxBackend(app=app)))


_FACTORIES: dict[str, Callable[[ExitStack], TrustedSimBackend]] = {
    "cpu": lambda resources: DeterministicCpuSimBackend(),
    "isaac": _isaac,
}


def _serve(channel: Connection, engine: str) -> None:
    with channel, ExitStack() as resources:
        try:
            backend = _FACTORIES[engine](resources)
        except Exception as exc:
            channel.send(("error", f"{type(exc).__name__}: {exc}"))
            return
        methods = {
            "cold_reset": backend.cold_reset,
            "step": backend.step,
            "get_state": backend.get_state,
            "export_record": backend.export_record,
        }
        channel.send(("ok", None))
        while True:
            try:
                method, args = channel.recv()
            except EOFError:
                return
            try:
                result = methods[method](*args)
                if method == "export_record":
                    result = result, getattr(backend, "last_max_penetration_tick", None)
            except BoundaryViolationError as exc:
                channel.send(("boundary", str(exc)))
            except InvalidContractError as exc:
                channel.send(("invalid", str(exc)))
            except ValueError as exc:
                channel.send(("value", str(exc)))
            except Exception as exc:
                channel.send(("error", f"{type(exc).__name__}: {exc}"))
            else:
                channel.send(("ok", result))


class _Slot:
    def __init__(self, engine: str, index: int) -> None:
        ctx = get_context("spawn")
        self.index = index
        self.last_max_penetration_tick: int | None = None
        self._lock = Lock()
        self._closed = False
        self._channel, child = ctx.Pipe()
        self._process: Any = ctx.Process(target=_serve, args=(child, engine), daemon=True)
        with child:
            try:
                self._process.start()
            except BaseException:
                self._channel.close()
                raise

    def _receive(self, method: str) -> Any:
        try:
            status, value = self._channel.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"slot {self.index} disconnected during {method}") from exc
        if status != "ok":
            errors = {
                "boundary": BoundaryViolationError,
                "invalid": InvalidContractError,
                "value": ValueError,
            }
            error = errors.get(status, RuntimeError)
            raise error(f"slot {self.index} {method}: {value}")
        return value

    def _call(self, method: str, *args: Any) -> Any:
        with self._lock:
            if self._closed or self._channel.closed:
                raise RuntimeError("batch backend is closed")
            try:
                self._channel.send((method, args))
            except OSError as exc:
                raise RuntimeError(f"slot {self.index} disconnected during {method}") from exc
            result = self._receive(method)
            if method == "export_record":
                result, self.last_max_penetration_tick = result
            elif method == "cold_reset":
                self.last_max_penetration_tick = None
            return result

    def cold_reset(self, scene: CompiledSceneSpec) -> SimStateSnapshot:
        return self._call("cold_reset", scene)

    def step(self, target_q: _Target, steps: int) -> SimStateSnapshot:
        return self._call("step", target_q, steps)

    def get_state(self) -> SimStateSnapshot:
        return self._call("get_state")

    def export_record(
        self,
        scene: CompiledSceneSpec,
        observations_sent: tuple[dict[str, Any], ...],
        actions_applied: tuple[dict[str, Any], ...],
        termination_reason: str,
        events: tuple[AuditEvent, ...] = (),
    ) -> TrustedEpisodeRecord:
        return self._call("export_record", scene, observations_sent, actions_applied, termination_reason, events)

    def close(self) -> None:
        self._closed = True
        self._channel.close()
        with self._lock:
            proc, self._process = self._process, None
            if proc is None:
                return
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()


class IsolatedBatchBackend:
    """Spawn one process per slot. If one slot fails, other slots may still advance."""

    def __init__(self, engine: str, size: int) -> None:
        if engine not in _FACTORIES:
            raise ValueError(f"unsupported simulation engine {engine!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        self.engine = engine
        self._slots: list[_Slot] = []
        self._resources = ExitStack()
        try:
            for i in range(size):
                self._slots.append(self._resources.enter_context(closing(_Slot(engine, i))))
            for slot in self._slots:
                slot._receive("startup")
            self._threads = self._resources.enter_context(ThreadPoolExecutor(max_workers=size))
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        self._resources.close()

    @property
    def size(self) -> int:
        return len(self._slots)

    def slot(self, index: int) -> TrustedSimBackend:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.size:
            raise IndexError("batch slot index out of range")
        return self._slots[index]

    def _batch(self, method: str, args: Sequence[tuple[Any, ...]]) -> _States:
        if len(args) != self.size:
            raise ValueError(f"expected inputs for {self.size} slots")
        futures = [
            self._threads.submit(slot._call, method, *values)
            for slot, values in zip(self._slots, args, strict=True)
        ]
        wait(futures)
        return tuple(future.result() for future in futures)

    def reset_batch(self, scenes: Sequence[CompiledSceneSpec]) -> _States:
        return self._batch("cold_reset", [(scene,) for scene in scenes])

    def step_batch(self, targets: Sequence[_Target], steps: int) -> _States:
        return self._batch("step", [(target, steps) for target in targets])

    def get_states(self) -> _States:
        return self._batch("get_state", [()] * self.size)

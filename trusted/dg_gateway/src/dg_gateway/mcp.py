import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

from dg_contracts import (
    BoundaryViolationError, BudgetExceededError, ReplayTokenError, StaleObservationError,
    UnauthorizedToolError, action_chunk_from_dict, to_json_dict,
)

from .session import GatewaySession


_PUBLIC = ("task.describe", "observation.read", "action.submit", "episode.give_up")
_DEV = ("dev.reset", "dev.replay", "dev.inspect_failure")
_ALIASES = {name.replace(".", "_"): name for name in _PUBLIC + _DEV}
_VERSION = "2024-11-05"
_CHUNK: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action_id": {"type": "string", "minLength": 1},
        "obs_seq": {"type": "integer", "minimum": 0},
        "targets_rad": {"type": "array", "minItems": 1, "items": {
            "type": "array", "minItems": 1, "items": {"type": "number"}}},
        "duration_s": {"type": "number", "exclusiveMinimum": 0},
        "robot_ids": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1},
                      "default": ["right"]},
        "joint_names": {"type": "array", "items": {"type": "string"}, "default": []},
    },
    "required": ["action_id", "obs_seq", "targets_rad", "duration_s"],
    "additionalProperties": False,
}


def _descriptor(name: str, style: str) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": name in _DEV}
    if name == "action.submit":
        schema.update(properties={"chunk": deepcopy(_CHUNK)}, required=["chunk"])
    elif name == "episode.give_up":
        schema.update(properties={"reason": {"type": "string"}}, required=["reason"])
    return {"name": name.replace(".", "_") if style == "underscore" else name, "inputSchema": schema}


def _validate_chunk(chunk: Any) -> None:
    if (not isinstance(chunk, dict) or chunk.keys() - _CHUNK["properties"].keys()
            or set(_CHUNK["required"]) - chunk.keys()):
        raise ValueError("invalid chunk")
    if not isinstance(chunk["action_id"], str) or type(chunk["obs_seq"]) is not int:
        raise ValueError("invalid action identifier or sequence")
    if type(chunk["duration_s"]) not in (float, int):
        raise ValueError("invalid duration")
    for key in ("robot_ids", "joint_names"):
        names = chunk.get(key, [])
        if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
            raise ValueError("invalid names")
    if not isinstance(chunk["targets_rad"], (list, tuple)):
        raise ValueError("invalid targets")
    for row in chunk["targets_rad"]:
        if not isinstance(row, (list, tuple)) or any(type(n) not in (float, int) for n in row):
            raise ValueError("invalid target row")


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class McpJsonRpcServer:
    def __init__(self, session: GatewaySession, is_dev: bool = False,
                 dev_tools: Mapping[str, Callable[..., Any]] | None = None, *,
                 tool_name_style: str = "dot", audit_sink: Callable[[str, dict[str, Any]], None] | None = None,
                 max_frame_bytes: int = 1 << 20):
        if tool_name_style not in ("dot", "underscore"):
            raise ValueError("invalid tool_name_style")
        if type(max_frame_bytes) is not int or max_frame_bytes <= 0:
            raise ValueError("invalid max_frame_bytes")
        self._session = session
        self.is_dev = is_dev
        self._names = _PUBLIC + _DEV if is_dev else _PUBLIC
        self._dev_tools = dict(dev_tools or {}) if is_dev else {}
        self._style = tool_name_style
        self._audit_sink = audit_sink
        self._max_frame_bytes = max_frame_bytes

    @contextmanager
    def _audit(self, method: str, name: Any, arguments: Any) -> Iterator[None]:
        if self._audit_sink is None:
            yield
            return
        start = time.monotonic()
        try:
            encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        except (ValueError, TypeError, RecursionError):
            encoded = b"invalid"
        event: dict[str, Any] = {"method": method, "tool": name if isinstance(name, str) else method,
                                 "args_sha256": hashlib.sha256(encoded).hexdigest()}
        kind = "tool_call"
        try:
            yield
        except Exception as exc:
            if isinstance(exc, _RpcError) and exc.code == -32601 and method != "tools/call":
                kind = "lifecycle"
                event["reason"] = "MethodNotFound"
            else:
                kind = "tool_denied"
                event["reason"] = type(exc).__name__
            raise
        finally:
            event["latency_ms"] = (time.monotonic() - start) * 1000
            self._audit_sink(kind, event)

    def call_tool(self, name: str, arguments: dict[str, Any], token: str) -> Any:
        with self._audit("tools/call", name, arguments):
            self._session.verify_token(token)
            return self._dispatch(name, arguments)

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("invalid tool parameters")
        name = _ALIASES.get(name, name)
        if name not in self._names:
            raise UnauthorizedToolError("tool unavailable")
        if name in _DEV:
            if name not in self._dev_tools:
                raise BoundaryViolationError("development handler not configured")
            return self._dev_tools[name](**arguments)
        if name == "action.submit":
            if arguments.keys() != {"chunk"}:
                raise ValueError("expected chunk")
            _validate_chunk(arguments["chunk"])
            try:
                chunk = action_chunk_from_dict(arguments["chunk"])
            except OverflowError as exc:
                raise ValueError("invalid chunk number") from exc
            return self._session.submit_action(chunk)
        if name == "episode.give_up":
            if arguments.keys() != {"reason"} or not isinstance(arguments["reason"], str):
                raise ValueError("invalid reason")
            return self._session.give_up(arguments["reason"])
        if arguments:
            raise ValueError("unexpected arguments")
        if name == "task.describe":
            return self._session.describe_task()
        return self._session.read_observation()

    def handle(self, request: dict[str, Any], token: str | None = None) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            request = {}
        method = request.get("method")
        request_id = request.get("id")
        valid_id = (request_id is None or type(request_id) in (str, int)
                    or isinstance(request_id, float) and math.isfinite(request_id))
        valid = request.get("jsonrpc") == "2.0" and isinstance(method, str) and valid_id
        notification = valid and "id" not in request
        params = request.get("params", {})
        response = {"jsonrpc": "2.0", "id": request_id if valid_id else None}
        name = method
        arguments = params
        if isinstance(params, dict):
            if token is None:
                token = params.get("token", request.get("token"))
            if method == "tools/call":
                name = params.get("name")
                raw_args = params.get("arguments")
                arguments = {} if raw_args is None else raw_args
            else:
                arguments = {key: value for key, value in params.items() if key != "token"}

        def error(code: int, message: str, **extra: Any) -> dict[str, Any] | None:
            if notification:
                return None
            return {**response, "error": {"code": code, "message": message, **extra}}

        try:
            with self._audit(method if valid else "invalid", name, arguments):
                if not valid:
                    raise _RpcError(-32600, "Invalid Request")
                self._session.verify_token(token if token is not None else "")
                if not isinstance(params, dict):
                    raise _RpcError(-32602, "Invalid params")
                frame = json.dumps(request, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                if len(frame.encode()) > self._max_frame_bytes:
                    raise _RpcError(-32600, "Frame too large")
                if notification or method == "notifications/initialized":
                    return None
                if method == "initialize":
                    tools = {"listChanged": True} if self.is_dev else {}
                    result = {"protocolVersion": _VERSION, "capabilities": {"tools": tools},
                              "serverInfo": {"name": "dg-gateway", "version": "0.1.0"}}
                elif method == "ping":
                    result = {}
                elif method == "tools/list":
                    result = {"tools": [_descriptor(n, self._style) for n in self._names]}
                elif method == "tools/call":
                    data = to_json_dict(self._dispatch(name, arguments))
                    result = {"content": [{"type": "text", "text": json.dumps(data, allow_nan=False)}],
                              "structuredContent": data}
                else:
                    raise _RpcError(-32601, "Method not found")
        except _RpcError as exc:
            return error(exc.code, str(exc))
        except ReplayTokenError as exc:
            return error(-32001, str(exc))
        except UnauthorizedToolError as exc:
            return error(-32003, str(exc))
        except BudgetExceededError as exc:
            return error(-32004, str(exc))
        except StaleObservationError as exc:
            return error(-32005, str(exc), data={"current_obs_seq": self._session.current_obs_seq()})
        except BoundaryViolationError as exc:
            return error(-32002, str(exc))
        except (ValueError, TypeError):
            return error(-32602, "Invalid params")
        except (KeyError, AttributeError, OverflowError, RuntimeError) as exc:
            return error(-32603, "Internal error", data={"type": type(exc).__name__})
        return {**response, "result": result}

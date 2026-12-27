import http.client
import json
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from dg_records import EnforcementMode, MeteringProvenance, TokenUsageRecord

from .meter import Pricing, priced, usage_record


@dataclass(frozen=True)
class ProxyConfig:
    upstream_base_url: str
    upstream_api_key: str = field(repr=False)
    provider: str = "openai"
    max_tokens: int = 0
    pricing_per_1m: Pricing = field(default_factory=dict)
    timeout_s: float = 60.0


@dataclass
class _Turn:
    number: int
    model: str
    estimate: int
    cap: int
    started: float = field(default_factory=time.monotonic)
    usage: dict = field(default_factory=dict)
    request_id: str = ""
    ended: bool = False

    def update(self, event: dict) -> None:
        data = event.get("response") or event.get("message") or event
        if not isinstance(data, dict):
            return
        model = data.get("model") or data.get("modelVersion")
        request_id = data.get("id") or data.get("responseId")
        if isinstance(model, str):
            self.model = model
        if isinstance(request_id, str):
            self.request_id = request_id
        usage = data.get("usage") or data.get("usageMetadata")
        if isinstance(usage, dict):
            self.usage.update(usage)
        candidates = data.get("candidates")
        if (event.get("type") in ("response.completed", "message_stop")
                or event.get("type") == "response.incomplete" and self.usage
                or isinstance(candidates, list) and any(isinstance(c, dict) and c.get("finishReason")
                                                        for c in candidates)):
            self.ended = True

    @property
    def bound(self) -> int:
        return self.estimate + self.cap


def _cap_output(data: dict, path: str, limit: int) -> int:
    if "generateContent" in path or "streamGenerateContent" in path:
        data = data.setdefault("generationConfig", {})
        fields = ["maxOutputTokens"]
        multiple = data.get("candidateCount", 1)
    else:
        fields = [k for k in ("max_output_tokens", "max_completion_tokens", "max_tokens") if k in data]
        if not fields:
            fields = ["max_output_tokens" if path.endswith("/responses") else "max_tokens"]
        multiple = data.get("n", 1)
    requested = [data.get(k, limit) for k in fields]
    if multiple != 1 or any(type(n) is not int or n <= 0 for n in requested):
        raise ValueError("invalid output limit")
    cap = min(limit, *requested)
    for key in fields:
        data[key] = cap
    return cap


class TrustedLlmProxy:
    def __init__(self, config: ProxyConfig, on_usage: Callable[[TokenUsageRecord], None] | None = None,
                 on_budget_exceeded: Callable[[str], None] | None = None):
        self._config = config
        self._base = urlsplit(config.upstream_base_url)
        if (self._base.scheme not in ("http", "https") or not self._base.hostname
                or self._base.username or config.max_tokens < 0):
            raise ValueError("invalid proxy configuration")
        self._token = secrets.token_urlsafe(24)
        self._on_usage = on_usage
        self._exceeded = on_budget_exceeded
        self._lock = threading.Lock()
        self._committed = 0
        self._reserved = 0
        self._counter = 0
        self._pending: dict[int, _Turn] = {}
        self._server: ThreadingHTTPServer | None = None
        self._connections: set[socket.socket] = set()

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("proxy is stopped")
        return self._server.server_port

    @property
    def ephemeral_token(self) -> str:
        return self._token

    def start(self) -> str:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def handle(self):
                self.connection.settimeout(owner._config.timeout_s)
                with owner._lock:
                    if owner._server is None:
                        return
                    owner._connections.add(self.connection)
                try:
                    super().handle()
                except OSError:
                    return
                finally:
                    with owner._lock:
                        owner._connections.discard(self.connection)

            def do_POST(self):
                owner._handle(self)

        if self._server is None:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self._server.daemon_threads = False
            self._thread = threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True)
            self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        with self._lock:
            server = self._server
            if server is None:
                return
            self._server = None
            connections = tuple(self._connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        server.shutdown()
        self._thread.join()
        server.server_close()

    def _reserve(self, data: dict, size: int, path: str) -> tuple[_Turn | None, bool]:
        with self._lock:
            if self._server is None:
                return None, False
            estimate = max(1, size // 4)
            for key in ("generationConfig", "stream_options", "max_output_tokens", "max_tokens",
                        "max_completion_tokens", "n"):
                if data.get(key) is None:
                    data.pop(key, None)
            generation = data.get("generationConfig")
            if isinstance(generation, dict):
                for key in ("maxOutputTokens", "candidateCount"):
                    if generation.get(key) is None:
                        generation.pop(key, None)
            if path.endswith("/chat/completions") and data.get("stream"):
                data.setdefault("stream_options", {})["include_usage"] = True
            cap = 0
            if self._config.max_tokens:
                available = self._config.max_tokens - self._committed - self._reserved
                if available <= estimate:
                    return None, self._reserved == 0 or self._committed >= self._config.max_tokens
                cap = _cap_output(data, path, available - estimate)
            self._counter += 1
            model = data.get("model") or path.split("/")[-1].split(":")[0]
            turn = _Turn(self._counter, model, estimate, cap)
            self._pending[turn.number] = turn
            self._reserved += turn.bound
            return turn, False

    def _update(self, turn: _Turn, payload: bytes, gemini: bool) -> None:
        if payload.strip() == b"[DONE]":
            if not gemini:
                with self._lock:
                    turn.ended = True
            return
        data = json.loads(payload)
        with self._lock:
            for event in data if isinstance(data, list) else (data,):
                if isinstance(event, dict):
                    turn.update(event)

    def _settle(self, turn: _Turn, complete: bool) -> None:
        with self._lock:
            if turn.number not in self._pending:
                return
            config = self._config
            source = MeteringProvenance.TRUSTED_PROXY
            enforcement = EnforcementMode.HARD_CAP if config.max_tokens else EnforcementMode.NONE
            try:
                usage = usage_record(turn.usage.copy(), config.provider, turn.model, provenance=source,
                                     enforcement=enforcement)
                complete = complete and bool(usage.input_tokens or usage.output_tokens)
            except (ValueError, AttributeError, TypeError):
                complete = False
                usage = TokenUsageRecord(0, config.provider, turn.model, 0, 0,
                                         provenance=source, enforcement=enforcement)
            if not complete:
                usage = replace(usage, input_tokens=max(turn.estimate, usage.input_tokens),
                                output_tokens=max(turn.cap, usage.output_tokens), complete=False)
            record = replace(usage, turn_id=turn.number, provider_request_id=turn.request_id,
                             latency_ms=(time.monotonic() - turn.started) * 1000)
            del self._pending[turn.number]
            self._reserved -= turn.bound
            self._committed += record.input_tokens + record.output_tokens
            exceeded = config.max_tokens and self._committed >= config.max_tokens
        if self._on_usage:
            self._on_usage(priced(record, config.pricing_per_1m))
        if exceeded and self._exceeded:
            self._exceeded("token_budget_exhausted")

    @staticmethod
    def _error(handler: BaseHTTPRequestHandler, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message}}).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        config = self._config
        try:
            target = urlsplit(handler.path)
        except ValueError:
            return self._error(handler, 400, "invalid path")
        query = parse_qs(target.query)
        bearer = handler.headers.get("Authorization", "")
        tokens = [handler.headers.get("x-api-key", ""), handler.headers.get("x-goog-api-key", ""),
                  *query.get("key", [])]
        if bearer.startswith("Bearer "):
            tokens.append(bearer[7:])
        if not any(secrets.compare_digest(value.encode(), self._token.encode()) for value in tokens):
            return self._error(handler, 401, "unauthorized")
        path = target.path
        if (not path.startswith("/") or ".." in path or "%" in path or
                not path.endswith(("/responses", "/chat/completions", "/messages",
                                   ":generateContent", ":streamGenerateContent"))):
            return self._error(handler, 404, "unsupported endpoint")
        try:
            size = int(handler.headers.get("Content-Length", "0"))
            if not 0 < size <= 16 << 20 or "Transfer-Encoding" in handler.headers:
                raise ValueError
            body = handler.rfile.read(size)
            data = json.loads(body)
            if not isinstance(data, dict) or not isinstance(data.get("model", ""), str) or len(body) != size:
                raise ValueError
            turn, exhausted = self._reserve(data, size, path)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return self._error(handler, 400, "invalid request")
        if turn is None:
            if exhausted and self._exceeded:
                self._exceeded("token_budget_exhausted")
            return self._error(handler, 429, "token_budget_exhausted")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if data.get("stream")
                   else "application/json"}
        for name in ("anthropic-beta", "openai-beta"):
            if name in handler.headers:
                headers[name] = handler.headers[name]
        if config.provider == "anthropic":
            headers["x-api-key"] = config.upstream_api_key
            headers["anthropic-version"] = handler.headers.get("anthropic-version", "2023-06-01")
        elif config.provider in ("gemini", "google"):
            headers["x-goog-api-key"] = config.upstream_api_key
        else:
            headers["Authorization"] = "Bearer " + config.upstream_api_key
        prefix = self._base.path.rstrip("/")
        if prefix and not path.startswith(prefix + "/"):
            if prefix.endswith("/v1") and path.startswith("/v1/"):
                path = path[3:]
            path = prefix + path
        if query.get("alt") == ["sse"]:
            path += "?alt=sse"
        cls = http.client.HTTPSConnection if self._base.scheme == "https" else http.client.HTTPConnection
        conn = cls(self._base.hostname, self._base.port, timeout=config.timeout_s)
        complete = sent = False
        upstream = None
        try:
            conn.connect()
            upstream = conn.sock
            with self._lock:
                if self._server is None:
                    return
                self._connections.add(upstream)
            conn.request("POST", path, json.dumps(data).encode(), headers)
            response = conn.getresponse()
            if response.status >= 300:
                with self._lock:
                    del self._pending[turn.number]
                    self._reserved -= turn.bound
                self._error(handler, response.status, "upstream request failed")
                return
            content_type = response.getheader("Content-Type", "application/json")
            handler.send_response(response.status)
            handler.send_header("Content-Type", content_type)
            handler.end_headers()
            sent = True
            gemini = config.provider in ("gemini", "google")
            if "text/event-stream" in content_type:
                event = bytearray()
                while line := response.readline(4 << 20):
                    if line.startswith(b"data:"):
                        event.extend(line[5:].removeprefix(b" ").rstrip(b"\r\n") + b"\n")
                        if len(event) > 4 << 20:
                            raise ValueError("SSE event too large")
                    elif line in (b"\n", b"\r\n") and event:
                        if event.strip():
                            self._update(turn, bytes(event), gemini)
                        event.clear()
                    handler.wfile.write(line)
                with self._lock:
                    complete = turn.ended
            else:
                payload = response.read(32 << 20)
                self._update(turn, payload, gemini)
                handler.wfile.write(payload)
                with self._lock:
                    complete = not target.path.endswith(":streamGenerateContent") or turn.ended
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError, RecursionError):
            if not sent:
                self._error(handler, 502, "upstream unavailable")
        finally:
            with self._lock:
                self._connections.discard(upstream)
            conn.close()
            self._settle(turn, complete)

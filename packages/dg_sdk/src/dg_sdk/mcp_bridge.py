import argparse
import json
import re
import selectors
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

_CHUNK = 65536
_HEADER_LIMIT = 8192
_HEADER_END = re.compile(rb"\r?\n\r?\n")
_DRAIN_TIMEOUT_S = 1.0
_PENDING_DRAIN_TIMEOUT_S = 30.0
_MAX_PENDING_IDS = 4096


def _content_length(headers: bytes, limit: int) -> int:
    length = None
    for line in headers.splitlines():
        key, separator, value = line.partition(b":")
        if not separator:
            raise ValueError("invalid header")
        if key.strip().lower() == b"content-length":
            if length is not None or not value.strip().isdigit():
                raise ValueError("invalid Content-Length")
            length = int(value)
    if length is None or not 0 < length <= limit:
        raise ValueError("invalid frame size")
    return length


def _frames(
    buffer: bytearray, limit: int, *, client: bool = False, eof: bool = False,
) -> Iterator[tuple[bytes, bool]]:
    while buffer:
        framed = client and b"content-".startswith(buffer[:8].lower())
        if framed:
            end = _HEADER_END.search(buffer, 0, _HEADER_LIMIT)
            if end is None:
                if eof or len(buffer) >= _HEADER_LIMIT:
                    raise ValueError("incomplete or oversized headers")
                return
            start = end.end()
            stop = start + _content_length(bytes(buffer[:end.start()]), limit)
            if len(buffer) < stop:
                if eof:
                    raise ValueError("incomplete frame")
                return
            payload = bytes(buffer[start:stop]).replace(b"\r", b" ").replace(b"\n", b" ")
            del buffer[:stop]
        else:
            stop = buffer.find(b"\n")
            if stop < 0:
                if len(buffer) > limit + int(buffer.endswith(b"\r")):
                    raise ValueError("oversized line")
                if not eof:
                    return
                stop = len(buffer)
            payload = bytes(buffer[:stop]).removesuffix(b"\r")
            if len(payload) > limit:
                raise ValueError("oversized line")
            del buffer[:stop + 1]
        if payload.strip():
            yield payload, framed


def _request_id(payload: bytes) -> str | int | None:
    try:
        message = json.loads(payload)
    except (ValueError, RecursionError):
        return None
    key = message.get("id") if isinstance(message, dict) else None
    return key if type(key) in (str, int) else None


def _write_response(output: BinaryIO, payload: bytes, framed: bool) -> None:
    if framed:
        packet = f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
    else:
        packet = payload + b"\n"
    remaining = memoryview(packet)
    while remaining:
        written = output.write(remaining)
        if not written:
            raise OSError("stdout write stalled")
        remaining = remaining[written:]
    output.flush()


def _forward(
    sock: socket.socket, source: BinaryIO, output: BinaryIO, limit: int,
) -> int:
    try:
        fd = source.fileno()
    except (AttributeError, OSError):
        fd = None
    read = getattr(source, "read1", source.read)
    requests = bytearray()
    responses = bytearray()
    outgoing = bytearray()
    framing: dict[str | int, bool] = {}
    last_framed = False
    eof = False
    sock.setblocking(False)
    with selectors.PollSelector() as selector:
        selector.register(sock, selectors.EVENT_READ)
        if fd is not None:
            selector.register(fd, selectors.EVENT_READ)
        while True:
            read_input = fd is None and not outgoing and not eof
            draining = eof and not outgoing
            timeout = (_PENDING_DRAIN_TIMEOUT_S if framing else _DRAIN_TIMEOUT_S) if draining else None
            events = selector.select(0 if read_input else timeout)
            if draining and not events:
                return 0
            for key, mask in events:
                if key.fileobj is not sock:
                    read_input = True
                    continue
                if mask & selectors.EVENT_READ:
                    try:
                        data = sock.recv(_CHUNK)
                    except BlockingIOError:
                        continue
                    if not data:
                        return 0
                    responses.extend(data)
                    for payload, _ in _frames(responses, limit):
                        request_id = _request_id(payload)
                        framed = last_framed
                        if request_id is not None:
                            framed = framing.pop(request_id, last_framed)
                        _write_response(output, payload, framed)
                if mask & selectors.EVENT_WRITE:
                    try:
                        sent = sock.send(outgoing)
                    except BlockingIOError:
                        continue
                    if not sent:
                        return 0
                    del outgoing[:sent]
                    if not outgoing:
                        selector.modify(sock, selectors.EVENT_READ)
                        if eof:
                            sock.shutdown(socket.SHUT_WR)
                        elif fd is not None:
                            selector.register(fd, selectors.EVENT_READ)
            if read_input:
                data = read(_CHUNK)
                eof = not data
                requests.extend(data)
                for payload, last_framed in _frames(requests, limit, client=True, eof=eof):
                    request_id = _request_id(payload)
                    if request_id is not None:
                        if len(framing) >= _MAX_PENDING_IDS:
                            framing.pop(next(iter(framing)))
                        framing[request_id] = last_framed
                    outgoing.extend(payload + b"\n")
                if fd is not None and (outgoing or eof):
                    selector.unregister(fd)
                if outgoing:
                    selector.modify(sock, selectors.EVENT_READ | selectors.EVENT_WRITE)
                elif eof:
                    sock.shutdown(socket.SHUT_WR)


def run_stdio_bridge(
    socket_path: str | Path, *, stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None, max_frame_bytes: int = 1 << 20,
) -> int:
    if max_frame_bytes <= 0:
        return 1
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(socket_path))
            try:
                return _forward(
                    sock, sys.stdin.buffer if stdin is None else stdin,
                    sys.stdout.buffer if stdout is None else stdout, max_frame_bytes,
                )
            except (BrokenPipeError, ConnectionResetError):
                return 0
    except (OSError, ValueError):
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--max-frame-bytes", type=int, default=1 << 20)
    args = parser.parse_args(argv)
    return run_stdio_bridge(args.socket, max_frame_bytes=args.max_frame_bytes)


if __name__ == "__main__":
    raise SystemExit(main())

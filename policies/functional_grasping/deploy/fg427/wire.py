"""Local socketpair only. The worker has no robot interface."""

import json
import struct

HEADER = struct.Struct("!II")


def send(sock, data, payload=b""):
    encoded = json.dumps(
        data, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()
    ).encode("utf-8")
    sock.sendall(HEADER.pack(len(encoded), len(payload)) + encoded + payload)


def read_exact(sock, n):
    chunks = bytearray(n)
    view = memoryview(chunks)
    while view:
        size = sock.recv_into(view)
        if not size:
            raise EOFError("planner stopped")
        view = view[size:]
    return chunks


def receive(sock):
    a, b = HEADER.unpack(read_exact(sock, HEADER.size))
    if not 0 < a <= 1_000_000 or b > 1_000_000:
        raise ValueError("bad planner frame")
    return json.loads(read_exact(sock, a)), read_exact(sock, b)

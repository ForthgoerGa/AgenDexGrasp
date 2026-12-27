import argparse
import ctypes as ct
import errno
import json
import os
import signal
import socket
import stat
import sys
from typing import Any


def _check(result: int) -> int:
    if result < 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def landlock_abi() -> int:
    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "aarch64", "riscv64"):
        return 0
    return max(0, ct.CDLL(None).syscall(444, 0, 0, 1))


class _PathRule(ct.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [("rights", ct.c_uint64), ("fd", ct.c_int32)]


def _landlock(libc: ct.CDLL, config: dict[str, Any]) -> None:
    abi = landlock_abi()
    if not abi:
        raise OSError("Landlock unavailable")
    rights = (1 << (12 + min(abi, 3))) - 1
    tcp = config.get("restrict_tcp", False)
    if tcp and abi < 4:
        raise OSError("TCP restrictions require Landlock ABI 4")
    rules = (ct.c_uint64 * 3)(rights, 3 if tcp else 0, 3 if abi >= 6 else 0)
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8
    fd = _check(libc.syscall(444, ct.byref(rules), size, 0))
    try:
        read = (1 << 0) | (1 << 2) | (1 << 3)
        file_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)
        proc = "/proc" if config.get("allow_full_proc", False) else f"/proc/{os.getpid()}"
        for paths, mask in (([*config["ro_paths"], proc], read),
                            (config["rw_paths"], rights)):
            for path in paths:
                handle = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    directory = stat.S_ISDIR(os.fstat(handle).st_mode)
                    rule = _PathRule(mask if directory else mask & file_mask, handle)
                    _check(libc.syscall(445, fd, 1, ct.byref(rule), 0))
                finally:
                    os.close(handle)
        if tcp:
            for port in config.get("allowed_tcp_ports", ()):
                if not 1 <= port <= 65535:
                    raise ValueError("invalid TCP port")
                rule = (ct.c_uint64 * 2)(2, port)
                _check(libc.syscall(445, fd, 2, ct.byref(rule), 0))
        _check(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)


class _Instruction(ct.Structure):
    _fields_ = [("code", ct.c_ushort), ("jt", ct.c_ubyte), ("jf", ct.c_ubyte), ("k", ct.c_uint32)]


class _Program(ct.Structure):
    _fields_ = [("length", ct.c_ushort), ("filter", ct.POINTER(_Instruction))]


def _seccomp(libc: ct.CDLL, block_udp: bool) -> None:
    if os.uname().machine != "x86_64":
        raise OSError("unsupported seccomp architecture")
    load, equal, ge, mask, ret = 0x20, 0x15, 0x35, 0x54, 0x06
    deny = _Instruction(ret, 0, 0, 0x50000 | errno.EPERM)
    allow = _Instruction(ret, 0, 0, 0x7FFF0000)
    code = [_Instruction(load, 0, 0, 4), _Instruction(equal, 1, 0, 0xC000003E), deny,
            _Instruction(load, 0, 0, 0), _Instruction(ge, 0, 1, 0x40000000), deny]
    blocked = (101, 310, 311, 321, 250, 248, 249, 165, 166, 272, 308, 323, 246, 175, 313,
               155, 161, 176, 298, 304, 320, 425, 428, 429, 430, 431, 432, 433, 438, 442)
    for number in blocked:
        code.extend((_Instruction(equal, 0, 1, number), deny))
    if block_udp:
        code.extend((_Instruction(equal, 1, 0, 41), allow,
                     _Instruction(load, 0, 0, 16), _Instruction(equal, 0, 1, socket.AF_UNIX), allow,
                     _Instruction(equal, 1, 0, socket.AF_INET), deny,
                     _Instruction(load, 0, 0, 24), _Instruction(mask, 0, 0, 15),
                     _Instruction(equal, 1, 0, socket.SOCK_STREAM), deny,
                     _Instruction(load, 0, 0, 32), _Instruction(equal, 2, 0, 0),
                     _Instruction(equal, 1, 0, socket.IPPROTO_TCP), deny))
    code.append(allow)
    instructions = (_Instruction * len(code))(*code)
    program = _Program(len(code), instructions)
    _check(libc.prctl(22, 2, ct.byref(program), 0, 0))


def _limits(plan: dict[str, Any]) -> None:
    import resource

    limits = {resource.RLIMIT_NOFILE: plan["max_nofile"],
              resource.RLIMIT_FSIZE: plan["max_fsize_bytes"], resource.RLIMIT_CORE: 0}
    if plan["cpu_seconds"] is not None and plan["cpu_seconds"] > 0:
        limits[resource.RLIMIT_CPU] = plan["cpu_seconds"]
    if plan["apply_rlimit_as"] and plan["memory_bytes"] is not None:
        limits[resource.RLIMIT_AS] = plan["memory_bytes"]
    for kind, value in limits.items():
        hard = resource.getrlimit(kind)[1]
        limit = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(kind, (limit, limit))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-fd", required=True, type=int)
    fd = parser.parse_args().plan_fd
    if fd < 3:
        raise ValueError("invalid launcher descriptor")
    if sys.platform == "linux":
        libc = ct.CDLL(None, use_errno=True)
        parent = os.getppid()
        _check(libc.prctl(1, signal.SIGKILL, 0, 0, 0))
        if os.getppid() != parent:
            raise RuntimeError("launcher parent exited")
        _check(libc.prctl(38, 1, 0, 0, 0))
    data = bytearray()
    while chunk := os.read(fd, 65536):
        data.extend(chunk)
    os.close(fd)
    if sys.platform == "linux":
        for number in os.listdir("/proc/self/fd"):
            if int(number) > 2:
                os.closerange(int(number), int(number) + 1)
    else:
        os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    plan = json.loads(data)
    if sys.platform == "linux":
        _limits(plan)
        if plan.get("landlock") is not None:
            _landlock(libc, plan["landlock"])
        if plan["enable_seccomp"]:
            _seccomp(libc, plan["block_udp"])
    os.chdir(plan["cwd"])
    os.execve(plan["argv"][0], plan["argv"], plan["env"])


if __name__ == "__main__":
    main()

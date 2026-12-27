import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from dg_contracts import BoundaryViolationError
from dg_records import IsolationReport, IsolationTier


@dataclass(frozen=True)
class IsolationConfig:
    min_tier: IsolationTier = IsolationTier.LANDLOCK_RESTRICTED
    allow_degraded_dev: bool = False
    require_network_isolation: bool = False
    enable_seccomp: bool = True
    block_udp: bool = False
    allowed_tcp_ports: tuple[int, ...] = ()
    apply_rlimit_as: bool = True
    memory_bytes: int | None = 1 << 30
    cpu_seconds: int | None = 30
    max_fsize_bytes: int = 64 << 20
    max_nofile: int = 256


_LAUNCHER = Path(__file__).with_name("_launcher.py")
_SYSTEM = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ssl", "/etc/ca-certificates",
           "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d")
_NETWORK = ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf")


def _existing(paths: Iterable[str | Path]) -> list[str]:
    return list(dict.fromkeys(str(Path(path).absolute()) for path in paths if Path(path).exists()))


def build_bwrap_argv(*, argv: Iterable[str], cwd: str | Path, ro_paths: Iterable[str | Path],
                     rw_paths: Iterable[str | Path], unshare_net: bool, tmp_size_mb: int = 128) -> list[str]:
    args = ["bwrap", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session"]
    if unshare_net:
        args.append("--unshare-net")
    for path in _existing(_SYSTEM if unshare_net else _SYSTEM + _NETWORK):
        args.extend(("--ro-bind", path, path))
    args.extend(("--dev", "/dev", "--proc", "/proc", "--size", str(tmp_size_mb << 20), "--tmpfs", "/tmp"))
    for option, paths in (("--ro-bind", ro_paths), ("--bind", rw_paths)):
        for path in _existing(paths):
            args.extend((option, path, path))
    return [*args, "--chdir", str(cwd), "--", *argv]


def _public_roots(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    roots = tuple(Path(path).resolve(strict=True) for path in paths)
    for path in roots:
        if "trusted" in path.parts or _LAUNCHER.resolve().is_relative_to(path):
            raise BoundaryViolationError("trusted source roots are forbidden in sandbox")
        if not path.is_dir() or any(c in str(path) for c in (os.pathsep, "\n", "\r")):
            raise ValueError("invalid public source path")
    return roots


def _runtime_paths(executable: str) -> list[str]:
    exe = Path(executable).absolute()
    paths = [exe, exe.resolve()]
    for binary in tuple(paths):
        prefix = binary.parent.parent
        if binary.parent.name == "bin" and prefix != Path("/usr"):
            paths.extend([prefix / "lib", prefix / "pyvenv.cfg"])
    return _existing(paths)


def _probe_child(landlock: bool) -> bool:
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as stream:
        secret = Path(directory) / "canary"
        secret.write_text("private")
        check = ("import sys\ntry: open(sys.argv[1])\nexcept PermissionError: sys.exit(0)\nsys.exit(1)"
                 if landlock else
                 "import ctypes,sys,errno\nc=ctypes.CDLL(None,use_errno=True)\n"
                 "sys.exit(0 if c.syscall(310,-1,0,0,0,0,0)==-1 and ctypes.get_errno()==errno.EPERM else 1)")
        plan = dict(asdict(IsolationConfig(enable_seccomp=not landlock)), cwd="/", env={},
                    argv=[sys.executable, "-I", "-B", "-S", "-c", check, str(secret)])
        if landlock:
            plan["landlock"] = {"ro_paths": _existing((*_SYSTEM, *_runtime_paths(sys.executable))),
                                "rw_paths": []}
        stream.write(json.dumps(plan).encode())
        stream.seek(0)
        fd = stream.fileno()
        result = subprocess.run([sys.executable, "-I", "-B", "-S", str(_LAUNCHER), "--plan-fd", str(fd)],
                                env={}, pass_fds=(fd,), capture_output=True, timeout=5)
        return result.returncode == 0


def _cgroup_available() -> bool:
    root = Path("/sys/fs/cgroup")
    try:
        location = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip()
        group = root / location.lstrip("/")
        return (root / "cgroup.controllers").exists() and os.access(group / "cgroup.kill", os.W_OK)
    except (IndexError, OSError):
        return False


def probe_isolation_capabilities() -> IsolationReport:
    from ._launcher import landlock_abi

    abi = landlock_abi()
    bwrap = False
    if shutil.which("bwrap"):
        try:
            result = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                                     "--unshare-pid", "--unshare-net", "--die-with-parent", "true"],
                                    timeout=5, capture_output=True)
            bwrap = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass

    def canary(landlock: bool) -> bool:
        try:
            return sys.platform == "linux" and _probe_child(landlock)
        except (OSError, subprocess.TimeoutExpired):
            return False

    confined = bool(abi) and canary(True)
    seccomp = canary(False)
    tier = (IsolationTier.NAMESPACE_STRICT if bwrap else IsolationTier.LANDLOCK_RESTRICTED
            if confined else IsolationTier.DEV_DEGRADED)
    return IsolationReport(tier, bwrap or confined, bwrap or confined, bwrap, bwrap, seccomp, abi, False,
                           {"bwrap": bwrap, "landlock_canary": confined, "seccomp": seccomp,
                            "cgroup_kill": _cgroup_available()})


def select_isolation_plan(config: IsolationConfig, probe_report: IsolationReport, *,
                          is_eval: bool = True) -> IsolationReport:
    report = probe_report
    tiers = (IsolationTier.DEV_DEGRADED, IsolationTier.LANDLOCK_RESTRICTED, IsolationTier.NAMESPACE_STRICT)
    degraded = report.tier == IsolationTier.DEV_DEGRADED
    if (report.tier not in tiers or config.min_tier not in tiers or
            (degraded and (is_eval or not config.allow_degraded_dev)) or
            (not degraded and (not report.os_enforced or not report.fs_confined or
                               tiers.index(report.tier) < tiers.index(config.min_tier)))):
        raise BoundaryViolationError("required filesystem isolation unavailable")
    if config.require_network_isolation and not (report.tier == IsolationTier.NAMESPACE_STRICT
                                                  and report.network_isolated):
        raise BoundaryViolationError("required network namespace unavailable")
    if config.enable_seccomp and not report.seccomp_enabled and not degraded:
        raise BoundaryViolationError("required seccomp filter unavailable")
    if config.block_udp and not (config.enable_seccomp and report.seccomp_enabled):
        raise BoundaryViolationError("UDP filtering unavailable")
    return replace(report, seccomp_enabled=config.enable_seccomp and report.seccomp_enabled)


@dataclass
class RunningPolicy:
    proc: subprocess.Popen
    child_pid: int
    strict: bool = False
    tail: bytes = b""

    @property
    def stderr_tail(self) -> str:
        return self.tail.decode(errors="replace").encode()[-4096:].decode(errors="ignore")

    def pid_ns_inode(self) -> tuple[int, int] | None:
        if not self.strict:
            return None
        st = os.stat(f"/proc/{self.child_pid}/ns/pid")
        return st.st_dev, st.st_ino

    def owns_pid(self, peer_pid: int) -> bool:
        if peer_pid <= 0:
            return False
        try:
            if self.strict:
                st = os.stat(f"/proc/{peer_pid}/ns/pid")
                return (st.st_dev, st.st_ino) == self.pid_ns_inode()
            seen = set()
            while peer_pid > 0 and peer_pid not in seen:
                if peer_pid == self.child_pid:
                    return True
                seen.add(peer_pid)
                with open(f"/proc/{peer_pid}/status", "rb") as status:
                    parent = next((line[5:] for line in status if line.startswith(b"PPid:")), b"")
                peer_pid = int(parent)
        except (OSError, ValueError):
            return False
        return False

    def kill(self) -> None:
        try:
            os.kill(self.child_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        for pid in {self.child_pid, self.proc.pid}:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def drain(self, stopped: threading.Event) -> None:
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stderr, selectors.EVENT_READ)
            while not stopped.is_set():
                if selector.select(.05):
                    data = self.proc.stderr.read1(8192)
                    if not data:
                        return
                    self.tail = (self.tail + data)[-4096:]
            os.set_blocking(self.proc.stderr.fileno(), False)
            if data := self.proc.stderr.read1(1 << 20):
                self.tail = (self.tail + data)[-4096:]


@contextmanager
def launch_policy(argv: list[str], cwd: Path, env: dict[str, str], ro_paths: Iterable[str | Path],
                  rw_paths: Iterable[str | Path], config: IsolationConfig, report: IsolationReport,
                  *, restrict_tcp: bool = False) -> Iterator[RunningPolicy]:
    strict = report.tier == IsolationTier.NAMESPACE_STRICT
    ro = _existing([*ro_paths, *_runtime_paths(sys.executable)])
    rw = _existing(rw_paths)
    plan = dict(asdict(config), cwd=str(cwd), argv=argv, env=env, enable_seccomp=report.seccomp_enabled)
    if report.tier == IsolationTier.LANDLOCK_RESTRICTED or (restrict_tcp and not report.network_isolated):
        if restrict_tcp and report.landlock_abi < 4:
            raise BoundaryViolationError("TCP filtering unavailable")
        system = _SYSTEM if restrict_tcp else _SYSTEM + _NETWORK
        devices = ["/dev/null", *rw]
        if strict:
            devices.extend(("/tmp", "/dev/zero", "/dev/full"))
        plan["landlock"] = dict(allow_full_proc=strict,
                                ro_paths=_existing((*system, "/dev/urandom", "/dev/random", *ro)),
                                rw_paths=devices, restrict_tcp=restrict_tcp,
                                allowed_tcp_ports=config.allowed_tcp_ports)
    with tempfile.TemporaryFile() as data, ExitStack() as stack:
        data.write(json.dumps(plan).encode())
        data.seek(0)
        fd = data.fileno()
        args = ["--plan-fd", str(fd)]
        descriptors = (fd,)
        if strict:
            inner = [sys.executable, "-I", "-B", "-S", "-c", _LAUNCHER.read_text(), *args]
            command = build_bwrap_argv(argv=inner, cwd=cwd, ro_paths=ro, rw_paths=rw,
                                       unshare_net=report.network_isolated)
            info_r, info_w = os.pipe()
            info = stack.enter_context(os.fdopen(info_r, "rb"))
            writer = stack.enter_context(os.fdopen(info_w, "wb"))
            descriptors += (info_w,)
            command[1:1] = ["--as-pid-1", "--info-fd", str(info_w)]
            command[0] = shutil.which("bwrap") or "bwrap"
        else:
            command = [sys.executable, "-I", "-B", "-S", str(_LAUNCHER), *args]
        proc = stack.enter_context(subprocess.Popen(
            command, start_new_session=True, cwd=cwd, env={}, pass_fds=descriptors,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        if strict:
            writer.close()
            try:
                child_pid = json.load(info)["child-pid"]
                if type(child_pid) is not int or child_pid <= 1:
                    raise ValueError("invalid child PID")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                proc.kill()
                raise BoundaryViolationError("missing or invalid bwrap child PID") from exc
            finally:
                info.close()
        else:
            child_pid = proc.pid
        running = RunningPolicy(proc, child_pid, strict)
        stopped = threading.Event()
        drain = threading.Thread(target=running.drain, args=(stopped,))
        drain.start()
        try:
            yield running
        finally:
            running.kill()
            proc.wait()
            stopped.set()
            drain.join()

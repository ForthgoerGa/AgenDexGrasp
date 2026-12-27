"""Host-side adapters for the optional CAP development services."""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import socket
import struct
import sys
import tempfile
import threading
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from contextvars import ContextVar, copy_context
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable

from dg_assets import compute_cap_train_fold
from dg_contracts import BoundaryViolationError, ExecutionMode, InvalidContractError, TaskId

from . import eval_funnel, rpc_pool
from .incidents import IncidentStore, sanitize_untrusted
from .mcp_proxy import McpWorkerServer, ReleaseSymlinkWatcher, UdsMcpProxy

if __package__ == "experiments.cap_runtime":
    from .. import cap_scene_shared as shared
else:
    import cap_scene_shared as shared

EXPECTED = ContextVar("expected_incumbent", default=None)
T3_DEVELOPMENT_RECIPE = "t3_focal_v2"
FOCAL_RECIPE = "focal_v2"
VISUAL_VIEWS = ("auto", "multiview", "front", "side", "overhead")


@contextmanager
def _install_directory(staged: Path, parent_fd: int, name: str):
    """Exchange nonempty directories atomically and keep the old copy for rollback."""
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        os.rename(staged, name, dst_dir_fd=parent_fd)
        try:
            yield
        except BaseException:
            os.rename(name, staged, src_dir_fd=parent_fd)
            raise
        return
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    at_fdcwd, rename_exchange = -100, 2

    def exchange():
        if rename(at_fdcwd, os.fsencode(staged), parent_fd, os.fsencode(name), rename_exchange):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    exchange()
    try:
        yield
    except BaseException:
        exchange()
        raise


def save_checkpoint(dev, path: Path, files: dict, note: str) -> None:
    from cap_sandbox_train import materialize

    public = dev.workspace / ".dev_checkpoints"
    path.parent.mkdir(parents=True, exist_ok=True)
    public.mkdir(exist_ok=True)
    updated = {**dev.checkpoints, path.name: note}
    with ExitStack() as stack:
        private = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent))) / "new"
        preview = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=dev.workspace.parent))) / "new"
        materialize(private, files)
        materialize(preview, files)
        for item in (preview, *preview.rglob("*")):
            item.chmod(0o755 if item.is_dir() else 0o444)
        index = private.parent / "index.json"
        if dev.session_root:
            index.write_text(json.dumps(updated, allow_nan=False))
        for folder, staged in ((path.parent, private), (public, preview)):
            fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            stack.enter_context(_install_directory(staged, fd, path.name))
        if dev.session_root:
            index.replace(dev.session_root / "checkpoints.json")
        dev.checkpoints = updated


def add_options(parser) -> None:
    for name in ("incident-db", "feedback-inbox", "release-current-link", "exposure-ledger",
                 "router-socket", "render-socket"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--mcp-proxy", action="store_true")
    parser.add_argument("--visual-debug-enabled", action=argparse.BooleanOptionalAction, default=True,
                        help="Expose visual development tools (requires Pillow on the controller).")
    parser.add_argument("--eval-funnel", action="store_true")
    parser.add_argument("--feasibility-index", type=Path)
    parser.add_argument("--t2-size", type=int, default=0, help="48–256 groups, 0 uses the validation seed count")
    parser.add_argument("--train-hands-file", type=Path, help="JSON list, keyed JSON object or one hand per line")
    parser.add_argument("--train-hands-key", default="train")
    parser.add_argument("--val-hand-sample", type=int, default=0, help="rotating cohort size, 0 uses all hands")


def configure_hands(parser, args) -> None:
    from embodiments import canonical_id

    if args.val_hand_sample < 0:
        parser.error("--val-hand-sample must be nonnegative")
    if args.train_hands_file is None:
        return
    if args.train_hands is not None:
        parser.error("choose only one of --train-hands and --train-hands-file")
    try:
        with os.fdopen(os.open(args.train_hands_file, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8") as stream:
            text = stream.read()
        if text.lstrip().startswith(("[", "{")):
            names = json.loads(text)
            if isinstance(names, dict):
                names = names.get(args.train_hands_key)
        else:
            names = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        if not isinstance(names, list) or not names or not all(isinstance(h, str) for h in names):
            raise ValueError("expected a nonempty list of hand IDs")
        args.train_hands = list(map(canonical_id, names))
    except (OSError, ValueError) as exc:
        parser.error(f"invalid --train-hands-file: {exc}")


def visual_parameter_schema(name: str) -> dict:
    if name == "view":
        return dict(enum=list(VISUAL_VIEWS))
    if name == "video":
        return dict(description="Set video=true for an H.264 MP4 at video_path alongside the inline JPEG.")
    if name == "overlays":
        return dict(items=dict(type="string", enum=["gap", "force", "extraction_aabb", "fixture_clearance"]))
    if name == "camera":
        properties = {
            key: dict(type="array", items=dict(type="number"), minItems=3, maxItems=3)
            for key in ("eye", "look_at", "eye_xyz_m", "look_at_xyz_m")
        }
        properties["preset"] = dict(type="string", enum=[*VISUAL_VIEWS, "wrist", "closeup_target", "closeup_fixture"])
        return dict(properties=properties, description=(
            "Optional eye and look_at XYZ in metres (aliases eye_xyz_m and look_at_xyz_m), fov_deg, width, height."))
    return {}


def development_options(args) -> dict:
    return {k: getattr(args, k, None) for k in (
        "incident_db", "feedback_inbox", "mcp_proxy", "release_current_link", "eval_funnel",
        "exposure_ledger", "router_socket", "render_socket", "feasibility_index")}


@lru_cache
def source_revision() -> str:
    revision = os.getenv("DG_SOURCE_REV")
    if revision and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", revision):
        return revision
    return hashlib.sha256(Path(__file__).with_name("wiring.py").read_bytes() +
                          (Path(__file__).parents[1] / "cap_sandbox_train.py").read_bytes()).hexdigest()[:16]


class Jobs:
    def __init__(self, path: Path, incumbent: str):
        self.path = path
        self.digest = incumbent
        self.lock = threading.Lock()
        self.tracker = None

    def get(self) -> rpc_pool.AsyncJobTracker:
        with self.lock:
            if self.tracker is None:
                self.tracker = rpc_pool.AsyncJobTracker(self.digest, state_db=self.path)
            return self.tracker

    def current(self) -> str:
        with self.lock:
            return self.digest

    def advance(self, digest: str, expected: str | None = None) -> bool:
        with self.lock:
            if expected is not None and expected != self.digest:
                return False
            self.digest = digest
            if self.tracker:
                self.tracker.set_incumbent(digest)
            return True

    @staticmethod
    def validate(wait_ms: int) -> None:
        if type(wait_ms) is not int or not 0 <= wait_ms <= threading.TIMEOUT_MAX * 1000:
            raise ValueError("expected nonnegative wait_ms")

    def submit(self, wait_ms: int, work: Callable[[], dict], *, kind: str = "eval") -> dict:
        self.validate(wait_ms)
        tracker = self.get()
        expected = tracker.current_incumbent()

        def execute():
            token = EXPECTED.set(expected)
            try:
                return work()
            finally:
                EXPECTED.reset(token)

        receipt = tracker.submit(execute, wait_ms=wait_ms, incumbent_digest=expected, kind=kind)
        return self.result(receipt)

    def wait(self, receipt: dict, wait_ms: int) -> dict:
        if receipt.get("status") != "running" or not wait_ms:
            return receipt
        return self.result(self.get().poll(receipt["job_id"], wait_ms=wait_ms))

    def result(self, receipt: dict) -> dict:
        if receipt["status"] == "completed":
            result = receipt["result"]
            if receipt["superseded"] and not result.get("promoted"):
                result["superseded"] = True
            return result
        return self.public(receipt)

    @staticmethod
    def public(receipt: dict) -> dict:
        if receipt["status"] == "pending":
            receipt["status"] = "running"
        if (receipt.get("result") or {}).get("promoted"):
            receipt["superseded"] = False
        return receipt

    def poll(self, job_id: str, wait_ms: int = 0) -> dict:
        self.validate(wait_ms)
        if not isinstance(job_id, str) or not re.fullmatch("[a-f0-9]{32}", job_id):
            raise ValueError("invalid job id")
        receipt = self.public(self.get().poll(job_id, wait_ms=min(wait_ms, 60000)))
        if receipt["status"] == "running":
            return {key: receipt[key] for key in ("job_id", "status", "result", "elapsed_s", "stage",
                                                  "completed_cases", "total_cases")}
        return receipt

    def close(self) -> None:
        if self.tracker:
            self.tracker.close()
            self.tracker = None


def revisions(dev) -> tuple[str, str]:
    rev = dev.proxy.status()["active_rev"] if dev.proxy else None
    return rev or dev.mcp_rev, dev.sim_rev


def sanitize_feedback(fields: dict) -> dict:
    return {name: sanitize_untrusted(value, max_chars=1200) if isinstance(value, str) else value
            for name, value in fields.items()}


def feedback(dev, row: dict) -> dict:
    with dev._state_lock:
        last = dev.last
        run = dev.runs.get(last.get("run_id"))
        case = run[-1] if run else dev.case
    mcp, sim = revisions(dev)
    tool = row["tool_name"]
    if tool not in dev.feedback_tools:
        tool = "dev_report_feedback"
    fields = dict(tool=tool, error_class=last.get("error") or "",
                  failure_stage=last.get("failure_stage") or "", protocol_rev="v2")
    provenance = dict(mcp_rev=mcp, sim_rev=sim, task=case.task, hand=case.hand, seed=case.seed,
                      round=dev.round_number, **fields)
    ticket = dev.incident_store.report(category=row["category"], title=row["title"], detail=row["detail"],
                                       provenance=provenance, **fields)
    return dict(ok=True, recorded=True, **ticket)


class SceneRouterClient(rpc_pool.RouterRpcClient):
    def __init__(self, path):
        super().__init__(path, timeout_s=100.)

    def lease_call(self, lease_id, lease_token, payload, *, timeout_s=None):
        deadline_s = 80. if payload.get("op") == "start_episode" else 30.
        return super().lease_call(lease_id, lease_token, payload, timeout_s=deadline_s)


def read_training_reset(router, case, tenant: str, *, observe: bool):
    from cap_scene_shared import case_wire_dict
    from isaac_rpc_bridge import RemoteGatewayProxy

    if case.validation or case.partition != "train" or case.track != "G1":
        raise BoundaryViolationError("expected a G1 development case")
    with router.lease_endpoint(case.hand, tenant=tenant, role="train", priority="interactive",
                               lease_s=120., wait_ms=60000, timeout_s=80.) as endpoint:
        start = endpoint.call(dict(op="start_episode", case=case_wire_dict(case), interactive=True,
                                   lease_s=120., track=case.track))
        if not start.get("ok"):
            raise ValueError("training case unavailable")
        episode = start["episode_id"]
        try:
            gateway = RemoteGatewayProxy(endpoint, episode)
            spec = gateway.describe_task()
            if spec.task_id != TaskId(case.task) or spec.track.value != case.track:
                raise BoundaryViolationError("unexpected development specification")
            frame = gateway.read_observation() if observe else None
            if observe and (frame.track != spec.track or not frame.valid or not frame.objects):
                raise ValueError("invalid training observation")
            return spec, frame
        finally:
            closed = endpoint.call(dict(op="finish_interactive", episode_id=episode))
            if not closed.get("ok"):
                raise RuntimeError("training episode cleanup failed")


def status(dev) -> dict:
    mcp, sim = revisions(dev)
    router = None
    if dev.router:
        try:
            router = dev.status_router.status()
            router = {k: v for k, v in router.items() if k in (
                "ok", "queue_depth_by_priority", "active_leases", "total_dispatched", "failovers", "quarantined_count")}
        except OSError:
            router = dict(ok=False)
    revisions_info = dev.proxy.code_status() if dev.proxy else {}
    return dict(**revisions_info, mcp_rev=mcp, sim_rev=sim, proxy=dev.proxy.status() if dev.proxy else None, router=router,
                render_socket=Path(dev.render_socket).name if dev.render_socket else None,
                incident_stats=dev.incident_store.stats() if dev.incident_store else None,
                funnel=dict(enabled=dev.eval_funnel, exposure_ledger=bool(dev.exposure.path),
                            **dev.exposure.budget()))


@lru_cache(maxsize=32)
def _tree_physics_digest(release_dir: str) -> str | None:
    base = Path(release_dir)
    if not (base / "packages").is_dir() or not (base / "trusted").is_dir():
        return None
    hasher = hashlib.sha256()
    count = 0
    for sub in ("packages", "trusted"):
        root = base / sub
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or not path.is_file() or path.suffix not in (".py", ".pyi", ".toml"):
                continue
            hasher.update(str(path.relative_to(base)).encode("utf-8") + b"\0")
            hasher.update(path.read_bytes() + b"\0")
            count += 1
    return hasher.hexdigest() if count else None


def _release_runtime_compatible(link: Path | str | None, loaded_rev: str, target_rev: str) -> bool:
    if loaded_rev == target_rev:
        return True
    if not link or not loaded_rev or not target_rev:
        return False
    parent = Path(link).parent
    loaded_digest = _tree_physics_digest(str(parent / loaded_rev))
    if loaded_digest is None:
        return False
    return loaded_digest == _tree_physics_digest(str(parent / target_rev))


def dev_wrapper_source(entry_name: str) -> str:
    return (
        "import base64, os, zlib\n"
        "_DG_LOG = '.dg_policy_debug.jsonl'\n"
        "os.environ['DG_DEV_DEBUG_LOG'] = _DG_LOG\n"
        f"from entries.{entry_name} import run_episode as _dg_inner_run\n"
        "def _dg_pack(rows):\n"
        "    return b'DG_ZDBG:' + base64.b64encode(zlib.compress(b''.join(rows), 9)) + b'\\n'\n"
        "def _dg_flush_debug():\n"
        "    try:\n"
        "        with open(_DG_LOG, 'rb') as f:\n"
        "            lines = [ln for ln in f.read(262144).splitlines(True) if ln.endswith(b'\\n')]\n"
        "    except OSError:\n"
        "        return\n"
        "    if not lines:\n"
        "        return\n"
        "    sel = lines[:256] + lines[-256:] if len(lines) > 512 else lines\n"
        "    out = _dg_pack(sel)\n"
        "    if len(out) > 3980:\n"
        "        lo, hi, best = 1, max(1, len(sel) // 2), b''\n"
        "        while lo <= hi:\n"
        "            mid = (lo + hi) // 2\n"
        "            cand = _dg_pack(sel[:mid] + sel[-mid:])\n"
        "            if len(cand) <= 3980:\n"
        "                best, lo = cand, mid + 1\n"
        "            else:\n"
        "                hi = mid - 1\n"
        "        out = best or sel[0][:3980]\n"
        "    try:\n"
        "        os.write(2, out)\n"
        "    except OSError:\n"
        "        pass\n"
        "def run_episode(client):\n"
        "    try:\n"
        "        return _dg_inner_run(client)\n"
        "    finally:\n"
        "        _dg_flush_debug()\n"
    )


def decode_debug_rows(lines) -> list[dict]:
    rows: list[dict] = []
    expanded: list[object] = []
    for line in lines:
        if isinstance(line, str) and line.startswith("DG_ZDBG:"):
            try:
                dec = zlib.decompressobj()
                raw = dec.decompress(base64.b64decode(line[8:].strip()), 524288)
                if not dec.unconsumed_tail:
                    expanded.extend(raw.decode("utf-8", errors="replace").splitlines())
                    continue
            except Exception:
                continue
        expanded.append(line)
    for item in expanded:
        try:
            row = json.loads(item) if isinstance(item, str) else item
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows[:256] + rows[-256:] if len(rows) > 512 else rows


def _invalid_seeds_path(dev) -> Path:
    return (dev.session_root or dev.trace_dir) / "invalid_seeds.json"


def load_invalid_seeds(dev) -> set[int]:
    path = _invalid_seeds_path(dev)
    if not path.is_file():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get(dev.case.task, ()) if isinstance(raw, dict) else ()
        return {s for s in items if type(s) is int and s >= 0}
    except (OSError, ValueError, TypeError):
        return set()


def record_invalid_seed(dev, seed: int) -> None:
    if type(seed) is not int or seed < 0:
        return
    with dev._state_lock:
        if seed in dev.invalid_seeds:
            return
        dev.invalid_seeds.add(seed)
        path = _invalid_seeds_path(dev)
        data: dict[str, list[int]] = {}
        if path.is_file():
            with suppress(OSError, ValueError, TypeError):
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = {str(k): [x for x in v if type(x) is int] for k, v in loaded.items() if isinstance(v, list)}
        data[dev.case.task] = sorted(set(data.get(dev.case.task, ())) | dev.invalid_seeds)
        with suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")


class DevelopmentProxy(UdsMcpProxy):
    """Keep the sandbox socket stable while replacing authenticated workers."""

    def __init__(self, dev, server, path, allowed_pgid, token):
        super().__init__(path, allowed_uid=os.getuid(), is_dev=dev.lab_enabled, request_timeout_s=7200.)
        self.dev = dev
        self.server = server
        self.allowed_pgid = allowed_pgid
        self.gateway_token = token
        self.stack = ExitStack()
        self.workers = []
        self.watcher = None
        self.loaded_code_rev = self.target_release_rev = dev.mcp_rev

    def _allowed(self, client):
        if not super()._allowed(client):
            return False
        pid, _, _ = struct.unpack("iII", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        group = self.allowed_pgid()
        if not group or group <= 0 or pid <= 0:
            return False
        try:
            if os.getpgid(pid) == group:
                return True
            with suppress(OSError):
                namespace = f"/proc/{pid}/ns/pid"
                if (not os.path.samefile(namespace, "/proc/self/ns/pid")
                        and os.path.samefile(namespace, f"/proc/{group}/ns/pid")):
                    return True
            while pid > 1:
                if pid == group:
                    return True
                pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        return False

    def code_status(self) -> dict:
        compatible = _release_runtime_compatible(
            self.dev.release_current_link, self.loaded_code_rev, self.target_release_rev)
        return dict(loaded_code_rev=self.loaded_code_rev, target_release_rev=self.target_release_rev,
                    code_reloaded=False, restart_required=not compatible)

    def dev_runtime_status(self):
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="dev_runtime_status", arguments={}))
        response = self.server.handle(request, self.gateway_token) or {}
        return response.get("result", {"isError": True})

    def _install(self, revision: str, *, initial=False):
        self.target_release_rev = revision
        server = self.server if initial else type(self.server)(self.server._session, self.dev)
        schema = server.handle(dict(jsonrpc="2.0", id=1, method="tools/list"), self.gateway_token)["result"]
        sha = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        worker_key = secrets.token_hex(32)

        def handle(request):
            return server.handle(request, self.gateway_token)

        worker = McpWorkerServer(self.root / secrets.token_hex(8), handle, rev=revision,
                                 schema_sha256=sha, auth_token=worker_key)
        path = worker.start()
        try:
            if initial:
                self.register_initial_worker(path, rev=revision, schema_sha256=sha, worker_token=worker_key)
            else:
                self.swap_worker(path, rev=revision, sim_rev=self.dev.sim_rev, worker_token=worker_key)
        except BaseException:
            worker.close()
            raise
        self.workers.append(worker)
        with self._state:
            retained = {g.path for g in (self._active, self._previous) if g}
        for old in self.workers.copy():
            if old.socket_path not in retained:
                self.workers.remove(old)
                old.close()

    def _change(self, target: str) -> bool:
        revision = Path(target).name
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", revision):
            try:
                self._install(revision)
                return True
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                with (self.dev.trace_dir / "worker_errors.jsonl").open("a") as log:
                    log.write(json.dumps(dict(error=type(exc).__name__)) + "\n")

        return False

    def start(self) -> Path:
        if self.workers:
            return self.socket_path
        try:
            self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
            self.dev.proxy = self
            link = self.dev.release_current_link
            revision = self.dev.mcp_rev
            if link:
                with suppress(OSError):
                    name = Path(os.readlink(link)).name
                    if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name):
                        revision = name
            self._install(revision, initial=True)
            path = super().start()
            if link:
                self.watcher = ReleaseSymlinkWatcher(link, self._change)
                self.watcher.start()
            return path
        except BaseException:
            self.close()
            raise

    def close(self):
        super().close()
        if self.watcher:
            self.watcher.close()
        while self.workers:
            self.workers.pop().close()
        self.stack.close()
        self.dev.proxy = None


def guard_scale(enabled: bool, scale: str) -> None:
    if enabled and scale in ("full_train", "full_val_fold"):
        raise BoundaryViolationError("This scale includes private fold 3. Request an operator audit.")


def ledger_path(args):
    return getattr(args, "exposure_ledger", None) or (
        args.out / "exposures.sqlite" if getattr(args, "eval_funnel", False) else None)


@lru_cache(maxsize=16)
def load_feasibility_allowlist(path_str: str, task: str, seed_residue: int | None = None) -> frozenset[str]:
    with os.fdopen(os.open(path_str, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8") as stream:
        data = json.load(stream)
    if (not isinstance(data, dict) or data.get("schema") != "train_feasibility_v2"
            or data.get("split_name") != "train" or not isinstance(data.get("entries"), dict)):
        raise ValueError("expected train_feasibility_v2 train index")

    def eligible(row: dict) -> bool:
        if not isinstance(row, dict):
            raise ValueError("invalid feasibility entry")
        if row.get("excluded_reason") is not None:
            return False
        if task in ("T3", "T5", "T6"):
            return bool(row.get("fits_" + task.lower()))
        if task != "T7":
            return True
        cabinet = ("fits_t7_cabinet_standard", "fits_t7_cabinet_clutter")
        box = ("fits_t7_box_standard", "fits_t7_box_deep")
        if seed_residue in (1, 2):
            return all(row.get(k) for k in (cabinet if seed_residue == 1 else box))
        return any(row.get(k) for k in cabinet + box)

    allowed = frozenset(key for key, row in data["entries"].items() if eligible(row))
    if not allowed:
        raise ValueError("empty feasibility allowlist")
    return allowed


def feasibility_allowlist(options, case) -> frozenset[str] | None:
    path = getattr(options, "feasibility_index", None)
    if path is None or case.fixture:
        return None
    residue, _ = eval_funnel.task_seed_constraint(case.task, options.seeds)
    return load_feasibility_allowlist(str(path), case.task, residue)


@lru_cache(maxsize=16)
def tier_assets(fold: int, validation: bool, derived: bool, *, audit: bool = False,
                allowed: frozenset[str] | None = None) -> tuple:
    from cap_sandbox_train import pool

    tier = "T0" if not validation else "T1" if fold == 4 else "T3" if audit else "T2"
    assets = eval_funnel._pool(pool(False, fold, validation, include_derived=derived), tier)
    return tuple(a for a in assets if allowed is None or a.asset_id in allowed)


def development_clutter(case) -> bool:
    return case.task == "T3" and not case.validation and not case.fixture and case.partition == "train"


def default_validation(case) -> bool:
    return (case.task in ("T3", "T5", "T6", "T7") and case.validation and not case.fixture
            and case.partition == "train" and not case.focal_asset_id
            and (not case.scale_profile or case.t5_recipe and case.scale_profile == "nominal")
            and case.clutter_tier is None)


@lru_cache(maxsize=16)
def _validation_targets(registry, task: str, fold: int, funnel: bool) -> tuple:
    tier = "T1" if fold == 4 else "T2"
    assets = (a for a in registry.list_assets("train") if compute_cap_train_fold(a.group_id) == fold
              and not a.parent_id and a.base_model_id in ("", a.asset_id)
              and (not funnel or eval_funnel._tier(a.group_id) == tier))
    return eval_funnel.ordered_targets(assets, fold, task)


def bind_validation(case):
    if not default_validation(case):
        return case
    assets = _validation_targets(train_registry(), case.task, case.fold, case.funnel)
    if not assets:
        raise InvalidContractError("empty validation target pool")
    index = shared.t5_index(case.seed, case.t5_recipe)
    return replace(case, focal_asset_id=assets[index % len(assets)].asset_id, scale_profile=None)


def development_focal(case) -> bool:
    return (case.task in ("T3", "T5", "T6", "T7") and not case.validation
            and not case.fixture and case.partition == "train")


def scene_identity(case) -> str:
    from cap_scene_shared import case_wire_dict

    payload = dict(case=case_wire_dict(case), recipe=development_metadata(case), source=source_revision(),
                   derived=os.getenv("DG_BROAD_TRAIN_DERIVED") == "1",
                   robots=os.getenv("AG_ROBOTS_ROOT"), catalog=os.getenv("AG_XHAND_V1_ROOT"))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def session_directory(out: Path, case) -> Path:
    root = out / "agent_session" / "objective_v1"
    if case.t5_recipe:
        return root / case.t5_recipe
    return root / T3_DEVELOPMENT_RECIPE if development_clutter(case) else root


def development_metadata(case) -> dict:
    if not development_focal(case):
        return {}
    recipe = T3_DEVELOPMENT_RECIPE if development_clutter(case) else FOCAL_RECIPE
    return {"dev_scene_recipe": case.t5_recipe or recipe}


@lru_cache(maxsize=4)
def _development_targets(registry, holdout: int, task: str) -> tuple:
    from itertools import zip_longest

    bins = defaultdict(list)
    for asset in eval_funnel._pool(registry.list_assets("train"), "T0"):
        fold = compute_cap_train_fold(asset.group_id)
        if fold != holdout and not asset.parent_id and asset.base_model_id in ("", asset.asset_id):
            bins[fold].append(asset)
    ordered = [eval_funnel.ordered_targets(bins[fold], fold, task) for fold in sorted(bins)]
    return tuple(a for batch in zip_longest(*ordered) for a in batch if a is not None)


def _development_target(case):
    if not development_focal(case):
        raise BoundaryViolationError("expected a development case")
    assets = _development_targets(train_registry(), case.fold, case.task)
    if not assets:
        raise InvalidContractError("empty development target pool")
    return assets[shared.t5_index(case.seed, case.t5_recipe) % len(assets)]


def catalog_preview(case, mode: ExecutionMode):
    from cap_sandbox_train import TRACK, _case_assets, _compiler_from_assets
    from cap_scene_shared import clutter_tier_options

    if development_focal(case):
        return frozen_scene(case, TaskId(case.task), "train", case.seed, TRACK, mode, catalog_only=True)
    selected, derived = _case_assets(case)
    compiler = _compiler_from_assets(selected, derived)
    return compiler.compile_episode(TaskId(case.task), case.partition, case.seed, TRACK, mode, **clutter_tier_options(case))


@lru_cache(maxsize=2048)
def targets(case) -> tuple[dict, ...]:
    from cap_sandbox_train import TRACK, compiler_for
    from cap_scene_shared import aspect_bucket, clutter_tier_options, mass_bucket, size_bucket

    if default_validation(case) or case.focal_asset_id:
        asset = focal_asset(bind_validation(case))
        return (dict(group_id=asset.group_id, asset_id=asset.asset_id, stratum=eval_funnel._stratum(asset),
                     tier=eval_funnel._tier(asset.group_id)),)
    if development_focal(case):
        asset = _development_target(case)
        return (dict(group_id=asset.group_id, asset_id=asset.asset_id, stratum=eval_funnel._stratum(asset), tier="T0"),)
    args = TaskId(case.task), TRACK, ExecutionMode.FROZEN_POLICY
    if case.scale_profile:
        from eval_suite import compile_validation

        scene = compile_validation(case, *args)
    else:
        try:
            compiler = compiler_for(case)
        except FileNotFoundError:
            if case.fixture or case.partition != "train":
                raise
            scene = catalog_preview(case, ExecutionMode.FROZEN_POLICY)
        else:
            scene = compiler.compile_episode(args[0], case.partition, case.seed, *args[1:], **clutter_tier_options(case))
    rows = []
    for idx in scene.target_indices:
        obj = scene.objects[idx]
        ext = obj["bbox_extents_m"]
        group = obj["group_id"]
        if obj["split_name"] != case.partition:
            raise BoundaryViolationError("unexpected exposure partition")
        stratum = "|".join((aspect_bucket(ext), size_bucket(max(ext)), mass_bucket(obj["hidden_props"]["mass_kg"])))
        tier = ("T2" if case.validation else "T0") if case.fixture else eval_funnel._tier(group)
        rows.append(dict(group_id=group, asset_id=obj["asset_id"], stratum=stratum, tier=tier))
    return tuple(rows)


class Exposure:
    """Use a thread-local lifetime for each SQLite connection, including replay workers."""

    def __init__(self, path, base: int = 0):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            eval_funnel.ExposureLedger(self.path).close()
        self.base = base
        self.seeds = set()
        self.strata = set()

    def budget(self) -> dict:
        return eval_funnel.compute_replay_budget(self.base, distinct_seeds=len(self.seeds),
                                                  distinct_strata=len(self.strata))

    def record(self, case, row: dict, round_id, *, replay=False, infra=False, manifest_case=None,
               epoch: int | None = None) -> dict:
        if not self.path:
            return row
        if manifest_case is not None:
            objects = ({k: manifest_case[k] for k in ("group_id", "asset_id", "stratum", "tier")},)
        elif case.focal_asset_id:
            asset = focal_asset(case)
            objects = (dict(group_id=asset.group_id, asset_id=asset.asset_id, stratum=eval_funnel._stratum(asset),
                            tier=eval_funnel._tier(asset.group_id)),)
        else:
            try:
                objects = targets(case)
            except (FileNotFoundError, InvalidContractError):
                if case.validation or not case.funnel or case.fixture:
                    raise
                return row
        if case.fixture and case.funnel and case.validation and case.fold == 4:
            objects = tuple(dict(obj, tier="T1") for obj in objects)
        infra = infra or row.get("infra_error") or row.get("status") in ("error", "timeout", "infra_error")
        if row.get("status") == "invalid_asset" and not infra:
            outcome = "invalid_asset"
        else:
            outcome = ("infra_error" if infra or row.get("error") else "success" if row.get("success")
                       else (row.get("failures") or ["failure"])[0])
        with closing(eval_funnel.ExposureLedger(self.path)) as ledger:
            for obj in objects:
                tier = obj["tier"]
                index = epoch
                if index is None:
                    index = ledger.t1_epoch if tier == "T1" else ledger.t2_epoch if tier in ("T2", "T3") else 0
                ledger.record(**obj, epoch=index, round_id=str(round_id), task=case.task, outcome=outcome)
                if replay and outcome != "infra_error" and tier == "T0":
                    self.seeds.add(case.seed)
                    self.strata.add(obj["stratum"])
        if case.validation and case.funnel:
            first = next((obj for obj in objects if obj["tier"] == "T3"), objects[0])
            return dict(row, **first, seed=case.seed, hand=case.hand, task=case.task,
                        subtype=first["stratum"], infra_error=outcome == "infra_error")
        return row


def sample(dev, n: int, focus: str) -> dict:
    if type(n) is not int or not 0 <= n <= 128 or focus not in ("balanced", "undersampled", "failures"):
        raise ValueError("invalid sampling request")
    if dev.case.fixture:
        return dict(cases=[dict(seed=s) for s in dev.seeds if dev._seed_allowed(s)][:n])
    if not n:
        return dict(cases=[])
    allowed = feasibility_allowlist(dev, dev.case)
    cycle, modulus = eval_funnel.task_seed_cycle(dev.case.task, dev.seeds, **shared.t5_options(dev.case))
    if development_focal(dev.case) and dev.broad_dev_pool:
        cycle, modulus = regression_cycle(dev.case.task, dev.seeds, **shared.t5_options(dev.case))
    residues = set(cycle or ()) if dev.broad_dev_pool else set()
    needed = Counter(cycle[i % len(cycle)] for i in range(n)) if residues else {}
    groups_by_residue = defaultdict(set)
    try:
        derived = not development_focal(dev.case) and os.getenv("DG_BROAD_TRAIN_DERIVED") == "1"
        assets = tier_assets(dev.case.fold, False, derived, allowed=allowed)
        cursor = getattr(dev, "_sample_cursor", 0) if dev.broad_dev_pool else 0
        call_index = getattr(dev, "_sample_calls", 0)
        scan = range(0)
        if dev.broad_dev_pool:
            step = math.gcd(modulus, *(r - cycle[0] for r in residues)) if residues else 1
            span = (step if dev.case.task == "T7" else modulus or 1) * max(24 * n, 256)
            if dev.exposure.path:
                with closing(eval_funnel.ExposureLedger(dev.exposure.path)) as ledger:
                    cursor = ledger.reserve_dev_scan(dev.case.task, span)
            start = cursor + ((cycle[0] - cursor) % step if cycle else 0)
            scan = range(start, cursor + span, step)
            dev._sample_calls = call_index + 1
        anchors = dict.fromkeys(dev.seeds if cursor == 0 else ())
        fixed_seeds = set(dev.seeds)
        available = {}
        groups = set()
        excluded_invalid = getattr(dev, "invalid_seeds", ())
        for index, seed in enumerate((*anchors, *scan)):
            if index >= len(anchors):
                dev._sample_cursor = seed + scan.step
                if seed in fixed_seeds:
                    continue
            if seed in excluded_invalid:
                continue
            if residues and seed % modulus not in residues:
                continue
            if not dev._seed_allowed(seed):
                continue
            try:
                objects = targets(replace(dev.case, seed=seed))
            except (OSError, InvalidContractError):
                continue
            if objects and all(obj["tier"] == "T0" and (allowed is None or obj["asset_id"] in allowed)
                               for obj in objects):
                target = objects[0]
                residue = seed % modulus if residues else None
                available.setdefault(target["asset_id"], {}).setdefault(residue, seed)
                group = target.get("group_id", target["asset_id"])
                groups.add(group)
                groups_by_residue[residue].add(group)
            if len(groups) >= 2 * n and (not dev.broad_dev_pool or index >= len(anchors)):
                if all(len(groups_by_residue[r]) >= count for r, count in needed.items()):
                    break
    except (OSError, KeyError, ValueError, ModuleNotFoundError):
        return dict(cases=[], error="train pool unavailable")
    if not available:
        return dict(cases=[], error="no eligible development targets")
    with ExitStack() as stack:
        ledger = (stack.enter_context(closing(eval_funnel.ExposureLedger(dev.exposure.path)))
                  if dev.exposure.path else None)
        eligible = (a for a in assets if a.asset_id in available)
        count = len(available) if len(residues) > 1 else n
        ranked = eval_funnel.sample_dev_cases(eligible, ledger=ledger, task=dev.case.task, n=count,
                                              focus=focus, seed=call_index)
    cases = []
    for i in range(min(n, len(ranked))):
        residue = cycle[i % len(cycle)] if residues else None
        index = next((j for j, item in enumerate(ranked) if residue in available[item["asset_id"]]), 0)
        item = ranked.pop(index)
        seeds = available[item["asset_id"]]
        seed = seeds.get(residue, next(iter(seeds.values())))
        item.update(seed=seed, case_id=f"{dev.case.task}:{seed}:{item['asset_id']}")
        cases.append(item)
    return dict(cases=cases)


def regression_cycle(task: str, seeds, *, t5_recipe: str | None = None) -> tuple[tuple[int, ...], int]:
    if task == "T7":
        families = {seed % 3 for seed in seeds}
        if families == {1}:
            return (1, 4), 6
        if families == {2}:
            return (2, 5), 6
        return (1, 2, 4, 5), 6
    if task == "T5":
        return eval_funnel.task_seed_cycle(task, seeds, t5_recipe=t5_recipe)
    return (0, 1), 2


def regression_seeds(case, seeds, excluded=(), allowed=None) -> list[int]:
    if not development_focal(case) or not case.funnel:
        return list(seeds)
    cycle, modulus = regression_cycle(case.task, seeds, **shared.t5_options(case))
    count = math.ceil(len(seeds) / len(cycle)) * len(cycle)
    blocked = set(excluded)
    chosen = []
    for i in range(count):
        residue = cycle[i % len(cycle)]
        initial = (s for s in seeds if s % modulus == residue)
        for seed in itertools.chain(initial, range(residue, residue + modulus * 4096, modulus)):
            if seed in blocked:
                continue
            if allowed is not None and _development_target(replace(case, seed=seed)).asset_id not in allowed:
                continue
            chosen.append(seed)
            blocked.add(seed)
            break
        else:
            raise InvalidContractError("no eligible regression case in task cycle")
    return chosen


class Evaluation:
    """Schedule paired train evaluations and keep blind reports scoped to one training run."""

    def __init__(self, args, case, train_hands, zero_shot_hands, evaluate_case, exposure):
        self.args, self.case = args, case
        self.train_hands, self.zero_shot_hands = train_hands, zero_shot_hands
        self.evaluate_case, self.exposure = evaluate_case, exposure
        self.manifests = case.funnel and not case.fixture
        self.k = getattr(args, "val_hand_sample", 0)
        self.sampled = 0 < self.k < len(train_hands)
        self.budget_max_steps = (
            1320
            if case.task == "T6"
            else (3600 if case.task in ("T3", "T5", "T7") and not case.fixture else None)
        )
        self.recipe_version = case.t5_recipe or (
            "v2_20261218" if case.task in ("T5", "T7") and not case.fixture else None)
        self.episode_wall_limit_s = (
            240.0 if self.manifests and self.budget_max_steps == 3600 and case.engine == "isaac"
            and getattr(args, "router_socket", None) and not getattr(args, "remote_eval_cmd", None)
            else None
        )
        self.cohort_cache: dict[tuple[str, str], dict] = {}
        self.boards = {}
        self.zero_shot = {}

    def hands(self, number: int) -> tuple[str, ...]:
        return eval_funnel.sample_hand_cohort(self.train_hands, self.k, number)

    def assets(self, tier: str) -> tuple:
        return tier_assets(4 if tier == "T1" else 3, tier != "T0", False, audit=tier == "T3",
                           allowed=feasibility_allowlist(self.args, self.case))

    def manifest(self, tier: str, hands: tuple[str, ...], epoch: int, *, start=None, size=None,
                 directory=None) -> eval_funnel.CohortManifest:
        assets = self.assets(tier)
        t2_size = getattr(self.args, "t2_size", 0) or min(128, max(48, len(self.args.validation_seeds)))
        cycle, modulus = (None, None) if self.case.t5_recipe else eval_funnel.task_seed_cycle(
            self.case.task, self.args.seeds)
        manifest = eval_funnel.build_manifest(
            assets, tier=tier, task=self.case.task, hands=hands, epoch=epoch, t1_size=size, start_offset=start,
            t2_size=t2_size, seed_residue=cycle[0] if cycle and len(set(cycle)) == 1 else None,
            seed_residues=cycle, seed_modulus=modulus, **shared.t5_options(self.case))
        directory = directory or self.args.out / "cohorts"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        index = f"s{start}" if tier == "T1" else f"e{epoch}"
        path = directory / f"{tier}_{index}_{manifest.manifest_id[:12]}.json"
        if path.exists():
            saved = eval_funnel.CohortManifest.load(path)
            if (saved.manifest_id != manifest.manifest_id or saved.cases != manifest.cases
                    or saved.hands != hands or saved.epoch != epoch or saved.tier != tier
                    or saved.task != manifest.task or saved.recipe_digest != manifest.recipe_digest):
                raise BoundaryViolationError("cohort changed")
            return saved
        manifest.save(path)
        return manifest

    def batch(self, directory, policy, *, dev=False, cache=None, scale_seeds=None, scale_profile=None,
              manifest_cases: Sequence[dict] | None = None, hands_override: Sequence[str] | None = None,
              epoch: int | None = None) -> dict:
        from cap_sandbox_train import public_metrics

        hands = tuple(hands_override) if hands_override is not None else self.train_hands
        parallel = (self.args.remote_eval_cmd or use_router(self.args)) and self.args.eval_workers > 1
        results = dict(cache or {})
        if manifest_cases is None:
            seeds = (regression_seeds(self.case, self.args.seeds, self.args.validation_seeds,
                                      feasibility_allowlist(self.args, self.case))
                     if dev else scale_seeds or self.args.validation_seeds)
            if not dev and not scale_seeds:
                hands += self.zero_shot_hands
                scale_profile = getattr(self.args, "scale_profile", None)
            if parallel and not dev and self.zero_shot_hands:
                schedule = {(h, seed): None for seed in seeds for h in hands}
            else:
                schedule = {(h, seed): None for h in hands for seed in seeds}
        else:
            if hands_override is None:
                hands = tuple(dict.fromkeys(c["hand"] for c in manifest_cases))
            for item in manifest_cases:
                shared.check_t5_identity(item, self.case.t5_recipe)
            schedule = {(c["hand"], c["seed"]): c for c in manifest_cases}
            if len(schedule) != len(manifest_cases) or {h for h, _ in schedule} != set(hands):
                raise ValueError("inconsistent manifest schedule")

        pairs = [pair for pair in schedule if pair not in results]
        tier = manifest_cases[0].get("tier") if manifest_cases else None
        progress = rpc_pool.JOB_PROGRESS.get() if tier != "T3" else None
        if progress:
            screen_batch = tier == "T1" or scale_seeds is not None
            stage = "dev_replay" if dev else "t1_screen" if screen_batch else "t2_confirm"
            progress.begin(stage, len(schedule), len(schedule) - len(pairs))

        def run_pair(pair):
            hand, seed = pair
            item = schedule[pair]
            subdir = "dev_final" if dev else "validation" if hand in self.train_hands else "zero_shot"
            base = directory / subdir
            if len(self.train_hands) > 1 or subdir != "validation":
                base /= hand
            current = replace(self.case, hand=hand, seed=seed, validation=not dev,
                              scale_profile=None if dev or item is not None else scale_profile)
            if item is not None:
                current = replace(current, fold=item["fold"], focal_asset_id=item["asset_id"], funnel=True)
                row = self.evaluate_target(current, policy, base / str(seed))
                row.update(item, subtype=item["stratum"])
            else:
                if self.case.funnel and scale_seeds:
                    current = replace(current, fold=4)
                row = self.evaluate_case(current, policy, output=base / str(seed))
            if progress and (not row.get("infra_error") or attempt == 2):
                progress.advance()
            return current, item, row

        pending = {}
        retry_wave = pairs
        for attempt in range(3):
            if not retry_wave:
                break
            if parallel and len(retry_wave) > 1:
                with ThreadPoolExecutor(max_workers=min(self.args.eval_workers, len(retry_wave))) as executor:
                    pending.update(zip(retry_wave, executor.map(run_pair, retry_wave), strict=True))
            else:
                pending.update((pair, run_pair(pair)) for pair in retry_wave)
            retry_wave = [pair for pair in retry_wave if pending[pair][2].get("infra_error")]
        for pair in pairs:
            hand, seed = pair
            current, item, row = pending[pair]
            if self.exposure.path:
                row = self.exposure.record(current, row, directory.name, manifest_case=item, epoch=epoch)
            results[pair] = dict(hand=hand, seed=seed, **public_metrics(row)) if dev else row
        groups = {h: [] for h in hands}
        for pair in schedule:
            groups[pair[0]].append(results[pair])
        return groups

    def evaluate_target(self, case, policy, output):
        from eval_sharded import InvalidAsset

        try:
            row = dict(self.evaluate_case(case, policy, output=output))
        except (InvalidAsset, InvalidContractError):
            row = dict(status="invalid_asset")
        except Exception as exc:
            if not _is_retryable_infra_error(exc):
                raise
            row = dict(status="infra_error", infra_error=True, error=type(exc).__name__)
        if (self.episode_wall_limit_s is not None and not row.get("infra_error")
                and row.get("status") not in ("error", "invalid_asset", "timeout", "infra_error")
                and row.get("episode_wall_limit_s") != self.episode_wall_limit_s):
            row.update(status="infra_error", infra_error=True, error="episode_wall_limit_mismatch")
        if row.get("status") in ("error", "invalid_asset", "timeout", "infra_error") or row.get("infra_error"):
            row.update(success=False, steps=0, termination="terminated")
            row.setdefault("failures", [])
        return row

    def dev_board(self, directory, policy, number=0, verified=()):
        cache = {(r["hand"], r["seed"]): dict(r, cached_from_dev_replay=True) for r in verified}
        groups = self.batch(directory, policy, dev=True, cache=cache, hands_override=self.hands(number))
        return [r for group in groups.values() for r in group]

    def refresh_development(self, active, board, files, number, recent):
        recipe = development_metadata(self.case).get("dev_scene_recipe")
        if recipe and active.get("dev_scene_recipe") != recipe:
            recent.clear()
            directory = self.args.out / "rebaseline" / recipe / secrets.token_hex(12)
            board = self.dev_board(directory, files, number)
            active = dict(active, dev_scoreboard=board, **development_metadata(self.case))
        return active, board

    def cohort(self, number, epoch=None):
        hands = self.hands(number)
        if self.manifests:
            if epoch is None:
                with closing(eval_funnel.ExposureLedger(self.exposure.path)) as ledger:
                    epoch = ledger.t2_epoch
            return hands, self.manifest("T2", hands, epoch)
        return hands, None

    def validate(self, directory, policy, cohort, reference=None):
        from cap_sandbox_train import digest, validation

        hands, manifest = cohort
        if manifest:
            cases = manifest.cases
            if self.zero_shot_hands:
                cases += tuple(dict(c, hand=h) for c in manifest.cases if c["hand"] == hands[0]
                               for h in self.zero_shot_hands)
            groups = self.batch(directory, policy, manifest_cases=cases, epoch=manifest.epoch,
                                hands_override=hands + self.zero_shot_hands)
        else:
            groups = self.batch(directory, policy, hands_override=hands)

        def compare(current, previous):
            return validation(current, [row["success"] for row in (previous["results"] if previous else current)])

        base = reference["validation"] if reference else None
        report = compare([r for h in hands for r in groups[h]], base)
        if manifest or self.sampled:
            report.update(active_hands=list(hands), cohort_digest=manifest.manifest_sha256 if manifest
                          else digest(list(hands)))
        if manifest:
            report.update(manifest_id=manifest.manifest_id, tier=manifest.tier, epoch=manifest.epoch)
        if self.budget_max_steps is not None:
            report["budget_max_steps"] = self.budget_max_steps
        if self.episode_wall_limit_s is not None and not any(r.get("infra_error") for r in report["results"]):
            report["episode_wall_limit_s"] = self.episode_wall_limit_s
        if self.recipe_version is not None:
            report.update(recipe_version=self.recipe_version, **shared.t5_identity(self.case.t5_recipe))
        if len(self.train_hands) > 1:
            report["by_hand"] = {h: compare(groups[h], base["by_hand"].get(h) if base else None) for h in hands}
        zero_shot = {h: compare(groups[h], reference["zero_shot_validation"][h] if reference else None)
                     for h in self.zero_shot_hands}
        return report, zero_shot

    def remember(self, record: dict) -> None:
        report = record["validation"]
        if report.get("t5_recipe") != self.case.t5_recipe:
            return
        shared.check_t5_identity(report, self.case.t5_recipe)
        if self.case.engine == "isaac" and (
            (self.budget_max_steps is not None and report.get("budget_max_steps") != self.budget_max_steps)
            or (self.episode_wall_limit_s is not None and report.get("episode_wall_limit_s") != self.episode_wall_limit_s)
            or (self.recipe_version is not None and report.get("recipe_version") != self.recipe_version)
        ):
            return
        if "cohort_digest" in report:
            key = record["policy_sha256"], report["cohort_digest"]
            self.cohort_cache[key] = report
            self.boards[key] = record["dev_scoreboard"]
            self.zero_shot[key] = record.get("zero_shot_validation", {})

    def match(self, directory, active, files, cohort, number):
        from cap_sandbox_train import digest

        hands, manifest = cohort
        shared.check_t5_identity(active, self.case.t5_recipe)
        if not manifest and not self.sampled:
            return active
        key = active["policy_sha256"], manifest.manifest_sha256 if manifest else digest(list(hands))
        if key not in self.cohort_cache:
            report, zero_shot = self.validate(directory, files, cohort)
            board = self.dev_board(directory, files, number) if self.sampled and not self.case.funnel else []
            matched = dict(active, validation=report, zero_shot_validation=zero_shot, dev_scoreboard=board)
            self.remember(matched)
            return matched
        return dict(active, validation=self.cohort_cache[key], dev_scoreboard=self.boards[key],
                    zero_shot_validation=self.zero_shot[key])

    def audit(self, ledger: eval_funnel.ExposureLedger, number: int, policy: dict,
              hands: tuple[str, ...], t2_rate: float) -> None:
        directory = self.args.out / "t3_audits" / f"round_{number:04d}"
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory.chmod(0o700)
            if not self.assets("T3"):
                return
            manifest = self.manifest("T3", hands, ledger.t2_promotions // 5, directory=directory)
            groups = self.batch(directory, policy, manifest_cases=manifest.cases, hands_override=hands,
                                epoch=manifest.epoch)
            valid = [value for rows in groups.values() for r in rows if not r.get("infra_error")
                     and (value := eval_funnel._success(r)) is not None]
            rate = sum(valid) / len(valid) if valid else None
            rotated = bool(valid) and ledger.check_overfit_gap(t2_rate, rate)
            summary = dict(manifest_id=manifest.manifest_id, t2_rate=t2_rate, t3_rate=rate, rotated=rotated,
                           t3_valid=len(valid), scheduled=len(manifest.cases))
        except Exception as exc:
            summary = dict(t3_audit_error=type(exc).__name__)
        with suppress(OSError):
            with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as stream:
                json.dump(summary, stream)
            os.replace(stream.name, directory / "summary.json")


def screen(path: Path, batch: Callable, incumbent: dict, policy: dict, directory: Path,
           seeds, profile, groups: dict | None = None, *, evaluation: Evaluation | None = None,
           size: int = 24) -> dict:
    """Compare paired fold-four outcomes per hand and reserve one screen."""
    options = dict(scale_seeds=seeds, scale_profile=profile)
    with closing(eval_funnel.ExposureLedger(path)) as ledger:
        if evaluation and evaluation.manifests:
            count = len({a.group_id for a in evaluation.assets("T1")})
            reservation = ledger.reserve_t1(min(size, count))
            hands = evaluation.hands(reservation["screen_index"])
            manifest = evaluation.manifest("T1", hands, reservation["epoch"], start=reservation["start"], size=size)
            options = dict(manifest_cases=manifest.cases, hands_override=hands, epoch=manifest.epoch)
            groups = None
        else:
            if evaluation:
                options.update(hands_override=evaluation.hands(ledger.t1_submissions))
            ledger.record_submission("T1")
    if groups is None:
        groups = batch(directory, policy, **options)
    reference = batch(directory / "incumbent", incumbent, **options)
    gain = total = 0
    incomplete = dict(promoted=False, verdict="inconclusive", reason="infra_incomplete")
    if not groups or groups.keys() != reference.keys():
        return incomplete
    rejected = False
    for hand, rows in groups.items():
        valid = []
        if len(reference[hand]) != len(rows):
            return incomplete
        for a, b in zip(reference[hand], rows, strict=True):
            if not eval_funnel._matched(a, b):
                return incomplete
            if a.get("status") == b.get("status") == "invalid_asset":
                continue
            pair = eval_funnel._success(a), eval_funnel._success(b)
            if None in pair:
                return incomplete
            valid.append(pair)
        if len(valid) < max(1, math.ceil(.5 * len(rows))):
            return incomplete
        before, after = map(sum, zip(*valid))
        rejected |= eval_funnel.t1_early_reject(after / len(valid), before / len(valid), len(valid))
        gain += after - before
        total += len(valid)
    if rejected:
        return dict(promoted=False, verdict="rejected", reason="t1_early_reject")
    return dict(t1_passed=True, t1_delta=gain / total)


def reserve_confirmation(path: Path, screening: dict, *, return_epoch=False) -> dict | int | None:
    if "verdict" in screening:
        return screening
    effective = dict(screening)
    min_t1_delta = float(os.getenv("DG_T1_CONFIRM_MIN_DELTA", "0.0"))
    if (os.getenv("DG_ALLOW_T1_TIE_CONFIRM") == "1"
            and effective.get("t1_passed") and float(effective.get("t1_delta", -1.0)) >= min_t1_delta - 1e-12):
        effective["t1_delta"] = max(float(effective["t1_delta"]), 0.02)
    with closing(eval_funnel.ExposureLedger(path)) as ledger:
        try:
            epoch = ledger.record_submission("T2", **effective)
        except ValueError as exc:
            if str(exc) != "T2 confirmation budget exhausted":
                raise
            return dict(promoted=False, verdict="inconclusive", reason="confirmation_budget_exhausted")
    return epoch if return_epoch else None


def promotion(active: dict, record: dict, expected: str | None = None) -> dict:
    def gate_rows(report):
        return [row for row in report["validation"]["results"] if "tier" not in row or row["tier"] == "T2"]

    incumbent = active["policy_sha256"]
    if expected is None:
        expected = EXPECTED.get()
    return eval_funnel.decide_promotion(
        incumbent_digest=incumbent, expected_incumbent_digest=expected if expected is not None else incumbent,
        candidate_digest=record["policy_sha256"], incumbent_rows=gate_rows(active), candidate_rows=gate_rows(record))


def dev_summary(record: dict) -> dict:
    decision = record.get("decision", record)
    if "wilson_ci95_candidate" in decision:
        decision = eval_funnel.coarse_dev_summary(decision)
    if "verdict" not in decision:
        return dict(promoted=False, verdict="inconclusive")
    if decision.get("reason") == "t1_early_reject":
        return dict(verdict=decision["verdict"], promoted=False, reason="t1_early_reject")
    keys = ("verdict", "promoted", "candidate_rate_rounded", "wilson_ci95_rounded", "delta_rounded")
    return {k: decision[k] for k in keys if k in decision}


def record_shards(args, directory: Path, output: Path, fold: int) -> None:
    from cap_sandbox_train import pool

    path = ledger_path(args)
    if not path:
        return
    assets = {hashlib.sha256(a.asset_id.encode()).hexdigest(): a
              for a in pool(False, fold, True, include_derived=True)}
    with closing(eval_funnel.ExposureLedger(path)) as ledger:
        for journal in (output / "shards").glob("shard_*.jsonl"):
            with journal.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    asset = assets[row["asset_id"]]
                    tier = eval_funnel._tier(asset.group_id)
                    epoch = ledger.t1_epoch if tier == "T1" else ledger.t2_epoch if tier != "T0" else 0
                    outcome = ("infra_error" if row["status"] in ("error", "timeout", "invalid_asset") else
                               "success" if row["success"] else (row["failures"] or ["failure"])[0])
                    ledger.record(group_id=asset.group_id, asset_id=asset.asset_id, stratum=eval_funnel._stratum(asset),
                                  task=args.task, tier=tier, round_id=directory.name, epoch=epoch, outcome=outcome)


def render_video(directory: Path, socket_path: Path, trace_path: Path, ticks, camera) -> dict:
    import base64
    import io
    from PIL import Image
    from render_rtx_pool import RenderPoolClient

    opts = camera or {}
    preset = opts.get("preset", "multiview")
    if preset not in ("auto", "multiview", "front", "overhead", "side"):
        raise ValueError("unsupported RTX camera")
    for dim in ("width", "height"):
        if dim in opts and (type(opts[dim]) is not int or not 16 <= opts[dim] <= 4096):
            raise ValueError("invalid RTX dimensions")
    reply = RenderPoolClient(socket_path).render(
        Path(trace_path).absolute(), directory.absolute() / "preview.mp4",
        camera=preset, ticks=ticks, storyboard_jpg=True)
    if not reply.get("ok"):
        raise RuntimeError("render service unavailable")
    jpg = directory / "preview.jpg"
    with Image.open(jpg) as image:
        image.load()
        width, height = image.size
        req_w = opts.get("width", width)
        req_h = opts.get("height", height)
        if (req_w, req_h) != (width, height):
            resized = image.convert("RGB").resize((req_w, req_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=90)
            raw_bytes = buf.getvalue()
            width, height = req_w, req_h
        else:
            raw_bytes = jpg.read_bytes()
    return dict(image_b64=base64.b64encode(raw_bytes).decode("ascii"),
                mime_type="image/jpeg", width=width, height=height, target="run",
                camera_used=preset, actual_mode="rtx", ticks=reply["ticks"])


def try_render_rtx(directory: Path, socket_path, target: str, trace, runs: dict, metadata: dict,
                   ticks, camera, overlays, q_traj, video: bool) -> dict | None:
    if (socket_path and target == "run" and trace and not overlays and not q_traj
            and (not camera or (isinstance(camera, dict) and set(camera) <= {"preset", "width", "height"}))):
        try:
            result = render_video(directory, Path(socket_path), runs[metadata["run_id"]][4], ticks, camera)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            pass
        else:
            if not video:
                (directory / "preview.mp4").unlink(missing_ok=True)
            return result
    (directory / "preview.mp4").unlink(missing_ok=True)
    return None


@contextmanager
def leased_bridge(client, hand, *, tenant, priority="dev_replay", operation_id=None, timeout_s=360.):
    """Adapt a router lease to the bridge's authenticated host:port context manager."""
    import socketserver

    key = secrets.token_hex(32)
    lease_s = min(timeout_s, 300.)
    wait_ms = max(30000, int(min(timeout_s, 360.0) * 1000))
    with client.lease_endpoint(hand, tenant=tenant, role="train", priority=priority,
                               lease_s=lease_s, wait_ms=wait_ms) as endpoint:
        class RelayServer(rpc_pool.LimitedThreads, socketserver.ThreadingTCPServer):
            allow_reuse_address = daemon_threads = True
            slots = threading.BoundedSemaphore(4)

        class Relay(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(min(10., timeout_s))
                try:
                    while True:
                        body = rpc_pool.read_frame(self.rfile)
                        supplied = body.pop("token", None)
                        if not isinstance(supplied, str) or not secrets.compare_digest(key.encode(), supplied.encode()):
                            return
                        self.request.settimeout(timeout_s)
                        if operation_id and body["op"] in ("start_episode", "finish_episode"):
                            body.update(request_id=operation_id, interactive=False)
                        if body.get("op") == "extend_lease":
                            renewed = endpoint.keepalive(lease_s=body.get("lease_s", lease_s))
                            if not renewed.get("ok"):
                                self.wfile.write(rpc_pool.encode_frame(renewed))
                                return
                        self.wfile.write(rpc_pool.encode_frame(endpoint.call(body)))
                except (OSError, ValueError):
                    return

        with RelayServer(("127.0.0.1", 0), Relay) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                yield f"127.0.0.1:{server.server_address[1]}", key
            finally:
                server.shutdown()
                thread.join()


def resolver(args):
    return partial(leased_bridge, rpc_pool.RouterRpcClient(args.router_socket), tenant=f"{args.task}:{args.out.name}")


def routed(args) -> bool:
    return bool(getattr(args, "router_socket", None)) and args.engine == "isaac"


def use_router(args) -> bool:
    return bool(getattr(args, "router_socket", None) and not args.remote_eval_cmd and args.engine != "cpu")


def _is_retryable_infra_error(exc: BaseException) -> bool:
    from eval_sharded import InvalidAsset

    if isinstance(exc, (BoundaryViolationError, InvalidContractError, InvalidAsset)):
        return False
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    return isinstance(exc, RuntimeError) and any(marker in str(exc) for marker in (
        "disconnected during ", "batch backend is closed", "lease_lost", "lease_timeout",
        "remote gateway error", "transport", "bridge RPC failed"))


def _run_leased_episode(client, case, files: dict, *, tenant: str, priority: str, timeout_s: float,
                        operation_id: str | None = None, **options) -> dict:
    from isaac_rpc_bridge import run_remote_episode

    attempts_left = 3
    while True:
        try:
            with leased_bridge(client, case.hand, tenant=tenant, priority=priority,
                               operation_id=operation_id, timeout_s=timeout_s) as (endpoint, token):
                return run_remote_episode(case=case, files=files, endpoint=endpoint, token=token,
                                          retries=1, rpc_timeout_s=timeout_s, **options)
        except Exception as exc:
            attempts_left -= 1
            if not attempts_left or not _is_retryable_infra_error(exc):
                raise


def route_case(args, asset, files: dict, seed: int, *, include_trace=False, output: Path | None = None) -> dict:
    import cap_sandbox_train as cap

    if output is not None:
        case = asset
        cap.require_train(case.split)
        timeout = min(args.max_wall_s, 360.)
        client = rpc_pool.RouterRpcClient(args.router_socket, timeout_s=timeout + 15.)
        response = _run_leased_episode(
            client, case, files, tenant=f"{case.task}:{args.out.name}", timeout_s=timeout,
            priority="confirmation" if case.validation else "dev_replay",
            require_namespace_strict=getattr(args, "require_namespace_strict", False),
            policy_python=args.policy_python or sys.executable, trace_dir=None if case.validation else output)
        if not case.validation and response.get("policy_debug"):
            output.mkdir(parents=True, exist_ok=True)
            for row in response["policy_debug"]:
                cap.append_json(output / "policy_debug.jsonl", row)
        return response

    if asset.split_name != args.split or args.split not in ("train", "sealed-test"):
        raise BoundaryViolationError("mismatched router partition")
    client = rpc_pool.RouterRpcClient(args.router_socket, timeout_s=args.timeout_s)
    sha = cap.digest(files)
    index = asset.metadata["schedule_index"]
    op_id = cap.digest([args.plan_digest, index, args.hand])
    scales = ("full_train", "full_val_fold")
    broad = getattr(args, "scale", None) in scales or any(s in args.out_dir.parts for s in scales)
    priority = "broad" if broad else "confirmation"
    if asset.split_name == "sealed-test":
        payload = dict(op="frozen_eval_asset", task=args.task, hand=args.hand, engine=args.engine,
                       split=args.split, asset_id=asset.asset_id, seed=seed, submission_id=sha,
                       mode=ExecutionMode.FROZEN_POLICY.value, include_trace=include_trace)
        payload.update(shared.t5_options(args))
        if getattr(args, "clutter_tier", None) is not None:
            payload["clutter_tier"] = args.clutter_tier
        receipt = client.submit_and_wait(payload, operation_id=op_id, role="sealed", priority=priority,
                                         policy_digest=sha, hand=args.hand, timeout_s=args.timeout_s)
        reply = receipt.get("result") or {}
        if receipt.get("state") == "POLICY_FAILURE" and reply.get("error_type") in ("InvalidAsset", "InvalidContractError"):
            return dict(split=args.split, status="invalid_asset", failures=[reply["error_type"]],
                        error_reason=reply.get("error_reason"))
        if not receipt.get("ok") or receipt.get("state") != "COMPLETED" or not reply.get("ok"):
            raise RuntimeError("sealed router dispatch failed")
        result = reply["result"]
        if result.get("split") != args.split:
            raise BoundaryViolationError("unexpected router result partition")
        return result

    from eval_sharded import InvalidAsset

    case = cap.Case(args.task, args.hand, "isaac", seed, args.fold, True, shared_entry=True,
                    clutter_tier=getattr(args, "clutter_tier", None),
                    focal_asset_id=None if args.remote_eval_cmd else asset.asset_id, **shared.t5_options(args))
    try:
        return _run_leased_episode(
            client, case, files, tenant=args.plan_digest, priority=priority, operation_id=op_id,
            timeout_s=args.timeout_s, require_namespace_strict=True, policy_python=args.policy_python or sys.executable)
    except (InvalidAsset, InvalidContractError) as exc:
        return dict(split=args.split, status="invalid_asset", failures=[type(exc).__name__],
                    error_reason=cap.invalid_asset_reason(exc))


@lru_cache(maxsize=1)
def train_registry():
    from eval_sharded import SPEC, load_pinned_train_catalog

    return load_pinned_train_catalog(SPEC)


def focal_asset(case):
    asset = train_registry().get_asset(case.focal_asset_id)
    if (asset.split_name != "train" or compute_cap_train_fold(asset.group_id) != case.fold
            or case.funnel and case.fold == 3 and eval_funnel._tier(asset.group_id) not in ("T2", "T3")):
        raise BoundaryViolationError("target outside requested train fold")
    return asset


def frozen_scene(case, task_id, split_name, seed, track, mode, *, catalog_only=False):
    from eval_sharded import FrozenCompiler, InvalidAsset

    registry = train_registry()
    development = development_focal(case)
    asset = _development_target(case) if development else focal_asset(case)
    fold = compute_cap_train_fold(asset.group_id)
    known = {k: registry.get_asset(k) for k in (asset.base_model_id, asset.parent_id) if k and k != asset.asset_id}
    tier = eval_funnel._tier(asset.group_id) if case.funnel or development else None
    pool = () if case.task == "T6" else tuple(
        a for a in registry.list_assets("train") if compute_cap_train_fold(a.group_id) == fold
        and (tier is None or eval_funnel._tier(a.group_id) == tier))
    compiler = FrozenCompiler(case, asset, known, pool)
    if not development:
        return compiler.compile_episode(task_id, split_name, seed, track, mode)
    try:
        return compiler.compile_development(task_id, split_name, seed, track, mode, catalog_only=catalog_only)
    except InvalidAsset as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            raise exc.__cause__
        raise InvalidContractError("invalid training geometry") from exc


def dispatch_replay(executor, fn, job):
    if EXPECTED.get() is not None:
        return executor.submit(copy_context().run, fn, job)
    return executor.submit(fn, job)


def serialized(evaluate):
    lock = threading.Lock()

    def run(*args, **kwargs):
        with lock:
            return evaluate(*args, **kwargs)

    return run

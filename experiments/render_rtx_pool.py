"""Warm RTX renderer for bridge trace JSON or a bundle with adjacent .render_meta.json."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import queue
import secrets
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cap_runtime.rpc_pool import Frame, PrivateServer, unix_rpc
else:
    from .cap_runtime.rpc_pool import Frame, PrivateServer, unix_rpc


def _unique_fields(pairs: list[tuple[str, Any]]) -> Frame:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate metadata field")
    return fields


def _asset(path: Path, roots: tuple[Path, ...]) -> Path:
    if (not path.is_absolute() or ".." in path.parts or not any(path.is_relative_to(r) for r in roots)
            or path.resolve(strict=True) != path or not path.is_file()):
        raise ValueError("invalid asset path")
    return path


def _validate_urdf(path: Path, roots: tuple[Path, ...]) -> None:
    tree = ET.parse(_asset(path, roots))
    for node in tree.iter():
        if node.tag.split("}")[-1] in ("mesh", "texture"):
            name = node.get("filename")
            if not name or ":" in name or "\\" in name or name.strip() != name:
                raise ValueError("invalid asset reference")
            _asset(path.parent / name, roots)


def _validate_assets(value: Any, roots: tuple[Path, ...]) -> None:
    if isinstance(value, dict):
        if value.get("urdf_path"):
            _validate_urdf(Path(value["urdf_path"]), roots)
        for child in value.values():
            _validate_assets(child, roots)
    elif isinstance(value, list):
        for child in value:
            _validate_assets(child, roots)


def _robots(meta: Frame, roots: tuple[Path, ...]) -> list[Frame]:
    result = []
    rigs = meta.get("public_rigs") or []
    for index, entry in enumerate(meta.get("embodiments", [])):
        rig = rigs[index] if index < len(rigs) else {}
        robot = dict(entry)
        robot.setdefault("joint_names", rig.get("joint_names", []))
        if not robot.get("urdf_path"):
            try:
                import embodiments

                root = Path(os.environ["AG_ROBOTS_ROOT"])
                hand = embodiments.canonical_id(entry.get("hand") or meta["hand"])
                side = entry.get("side", "right")
                if side not in ("left", "right"):
                    continue
                if hasattr(embodiments, "urdf_path"):
                    path = Path(embodiments.urdf_path(root, hand, side))
                else:
                    family = embodiments.PREASSEMBLED.get(hand, hand)
                    stem = f"xarm7_{family}" if hand in ("xhand", "shadow") or hand in embodiments.PREASSEMBLED else hand
                    path = root / f"{stem}_{side}.urdf"
                _validate_urdf(path, roots)
                robot["urdf_path"] = str(path)
            except (ImportError, AttributeError, OSError, RuntimeError, KeyError, TypeError, ValueError, ET.ParseError):
                continue
        result.append(robot)
    return result


def isaac_rtx_renderer_factory(*, allowed_root: Path | None = None,
                               allowed_roots: tuple[Path, ...] | None = None) -> Callable:
    """Run the demo stage builder with a borrowed app on the Kit main thread."""
    if __package__:
        from . import render_rtx_demo as demo
    else:
        import render_rtx_demo as demo

    roots = allowed_roots if allowed_roots is not None else ((allowed_root,) if allowed_root else ())
    roots = tuple(_directory(Path(root)) for root in roots)
    app = demo._launch_rtx_app(1280, 720)
    borrowed = SimpleNamespace(update=app.update, close=lambda **kwargs: None)

    def decode(array: Frame) -> Any:
        key = "f64_b64" if "f64_b64" in array else "f32_b64"
        raw = base64.b64decode(array[key], validate=True)
        return demo.np.frombuffer(raw, dtype="float64" if key == "f64_b64" else "float32").reshape(array["shape"])

    def render(trace_path: Path, out_mp4: Path, *, camera: str, width: int, height: int,
               fps: float, ticks: list[int] | None) -> Frame:
        bundle = trace_path.is_dir()
        meta_path = trace_path.with_name(trace_path.name + ".render_meta.json") if bundle else trace_path
        meta = json.loads(meta_path.read_text(), object_pairs_hook=_unique_fields)
        _validate_assets(meta, roots)
        if bundle:
            record = demo.TrustedEpisodeRecord.load_bundle(trace_path)
        else:
            meta = meta.get("trace", meta)
            meta["objects"] = meta.get("objects", meta.get("objects_meta", []))
            meta["embodiments"] = _robots(meta, roots)
            record = SimpleNamespace(q=decode(meta["q"]), object_poses=decode(meta["object_poses"]),
                                     hz=meta["hz"], table_height_m=meta["table_height_m"],
                                     task_metadata=meta, task_id=SimpleNamespace(value=meta["task"]))
        stride = max(1, round(record.hz / fps))
        if ticks and max(ticks) >= len(record.object_poses):
            raise ValueError("tick outside trace")
        encode = demo._encode_frames_ffmpeg

        def encode_at_fps(frames: Any, path: Path, w: int, h: int, rate: float) -> None:
            encode(frames, path, w, h, fps)

        overrides = dict(_launch_rtx_app=lambda w, h: borrowed, _encode_frames_ffmpeg=encode_at_fps,
                         TrustedEpisodeRecord=SimpleNamespace(load_bundle=lambda path: record))
        if ticks:
            overrides["schedule_ticks"] = lambda n, step: [(tick, 1) for tick in ticks]
        original = {name: getattr(demo, name) for name in overrides}
        temp = None
        try:
            if not bundle:
                with tempfile.NamedTemporaryFile("w", suffix=".render_meta.json", dir=out_mp4.parent,
                                                 delete=False) as stream:
                    temp = meta_path = Path(stream.name)
                    json.dump(meta, stream, allow_nan=False)
            vars(demo).update(overrides)
            info = demo.render_bundle_rtx_mp4(trace_path, meta_path, out_mp4, stride=stride,
                                               width=width, height=height, camera_preset=camera)
            return dict(info, fps=fps)
        finally:
            vars(demo).update(original)
            if temp:
                temp.unlink(missing_ok=True)

    render.close = app.close
    return render


def _directory(path: Path, *, create: bool = False) -> Path:
    path = path.absolute()
    if ".." in path.parts or path.resolve() != path:
        raise ValueError("unsafe directory")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.chmod(0o700)
    if not path.is_dir():
        raise ValueError("directory required")
    return path


@contextmanager
def _parent(root: Path, path: Path) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in path.relative_to(root).parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _snapshot(parent: int, name: str, dest: Path, digest: Any, *, nested: bool = False) -> None:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            dest.mkdir()
            children = sorted(os.listdir(fd))
            digest.update(f"dir:{len(children)}:".encode())
            for child in children:
                digest.update(json.dumps(child).encode())
                _snapshot(fd, child, dest / child, digest, nested=True)
        elif stat.S_ISREG(info.st_mode):
            if nested:
                digest.update(f"file:{info.st_size}:".encode())
            with dest.open("xb") as out:
                while chunk := os.read(fd, 1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
        else:
            raise ValueError("invalid input")
    finally:
        os.close(fd)


class RenderPool:
    def __init__(self, socket_path: Path | str, *, allowed_root: Path | str, cache_dir: Path | str,
                 asset_roots: tuple[Path | str, ...] | None = None,
                 renderer_factory: Callable = isaac_rtx_renderer_factory, renderer_rev: str = "rtx-v1",
                 allowed_uid: int | None = None, timeout_s: float = 420, queue_size: int = 64):
        self.root = _directory(Path(allowed_root))
        self.asset_roots = tuple(_directory(Path(p)) for p in asset_roots) if asset_roots is not None else (self.root,)
        if not self.asset_roots or len(set(self.asset_roots)) != len(self.asset_roots):
            raise ValueError("expected distinct asset roots")
        self.cache = _directory(Path(cache_dir), create=True)
        self.renderer_rev = renderer_rev
        self.factory = renderer_factory
        self.timeout_s = timeout_s
        self.jobs = queue.Queue(maxsize=queue_size)
        self.stopping = threading.Event()
        self.busy = False
        self.rendered = self.hits = 0
        self.server = PrivateServer(socket_path, self.dispatch, allowed_uid)

    def _path(self, raw: str) -> Path:
        path = self.root / raw
        if (".." in path.parts or not path.is_relative_to(self.root) or path == self.root
                or path.is_relative_to(self.cache) or path.resolve() != path):
            raise ValueError("unsafe path")
        return path

    def dispatch(self, req: Frame) -> Frame:
        op = req["op"]
        if op in ("status", "ping"):
            return dict(ok=True, busy=self.busy, queue_depth=self.jobs.qsize(),
                        rendered=self.rendered, cache_hits=self.hits, renderer_rev=self.renderer_rev)
        if op == "shutdown":
            self.shutdown()
            return dict(ok=True)
        if op != "render" or self.stopping.is_set():
            return dict(ok=False, error="unavailable")
        timeout = min(self.timeout_s, float(req.get("timeout_s", self.timeout_s)))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid timeout")
        future = Future()
        reply = dict(request_id=req.get("request_id"))
        try:
            self.jobs.put_nowait((req, time.monotonic() + timeout, future))
            reply.update(future.result(timeout=timeout))
        except queue.Full:
            reply.update(ok=False, error="queue_full")
        except TimeoutError:
            reply.update(ok=False, error="timeout")
        return reply

    def _render(self, renderer: Callable, req: Frame, deadline: float) -> Frame:
        trace = self._path(req["trace_path"])
        out = self._path(req["out_mp4"])
        if (out.suffix.lower() != ".mp4" or out.is_relative_to(trace)
                or self.cache.is_relative_to(trace)):
            raise ValueError("invalid destination or trace")
        camera = req.get("camera", "auto")
        width, height, fps = req.get("width", 1280), req.get("height", 720), req.get("fps", 30)
        ticks = req.get("ticks")
        if ticks == []:
            ticks = None
        if (camera not in ("auto", "front", "side", "overhead", "wrist", "closeup", "closeup_target",
                           "closeup_fixture", "multiview")
                or any(type(x) is not int or x % 2 or not 2 <= x <= 8192 for x in (width, height))
                or type(fps) not in (int, float) or not 0 < fps <= 240
                or ticks is not None and (not isinstance(ticks, list) or not ticks
                                          or any(type(t) is not int or t < 0 for t in ticks))):
            raise ValueError("invalid render settings")
        with tempfile.TemporaryDirectory(dir=self.cache) as tmp, _parent(self.root, out) as parent:
            local = Path(tmp) / trace.name
            digest = hashlib.sha256()
            with _parent(self.root, trace) as src:
                _snapshot(src, trace.name, local, digest)
                if local.is_dir():
                    meta = trace.name + ".render_meta.json"
                    _snapshot(src, meta, Path(tmp) / meta, digest, nested=True)
            spec = f"{digest.hexdigest()}:{self.renderer_rev}:{camera}:{width}x{height}@{fps}:{ticks}"
            key = hashlib.sha256(spec.encode()).hexdigest()[:24]
            cached = self.cache / (key + ".mp4")
            if cached.is_symlink():
                raise ValueError("invalid cache entry")
            hit = cached.is_file() and cached.stat().st_size > 0
            if not hit:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                target = Path(tmp) / (secrets.token_hex(12) + ".mp4")
                renderer(local, target, camera=camera, width=width, height=height, fps=fps, ticks=ticks)
                if target.is_symlink() or not target.is_file() or not target.stat().st_size:
                    raise ValueError("renderer produced no video")
                if time.monotonic() >= deadline:
                    raise TimeoutError
                os.replace(target, cached)
                self.rendered += 1
            else:
                self.hits += 1
            temp = "." + secrets.token_hex(12)
            fd = os.open(temp, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as dest, cached.open("rb") as src:
                    shutil.copyfileobj(src, dest)
                if time.monotonic() >= deadline:
                    raise TimeoutError
                os.replace(temp, out.name, src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(temp, dir_fd=parent)
                except FileNotFoundError:
                    pass
        return dict(ok=True, cached=hit, cache_key=key, out_mp4=str(out))

    def serve_forever(self) -> None:
        renderer = None
        server = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        try:
            if self.factory is isaac_rtx_renderer_factory:
                renderer = self.factory(allowed_roots=self.asset_roots)
            else:
                renderer = self.factory()
            server.start()
            while not self.stopping.is_set():
                try:
                    req, deadline, future = self.jobs.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.busy = True
                try:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    future.set_result(self._render(renderer, req, deadline))
                except TimeoutError:
                    future.set_result(dict(ok=False, error="timeout"))
                except Exception as exc:
                    future.set_result(dict(ok=False, error=type(exc).__name__))
                finally:
                    self.busy = False
        finally:
            self.shutdown()
            if server.is_alive():
                self.server.shutdown()
                server.join()
            self.server.server_close()
            while not self.jobs.empty():
                self.jobs.get_nowait()[2].set_result(dict(ok=False, error="shutdown"))
            if hasattr(renderer, "close"):
                renderer.close()

    def shutdown(self) -> None:
        self.stopping.set()


class RenderPoolClient:
    def __init__(self, socket_path: Path | str, *, timeout_s: float = 450):
        self.socket_path = socket_path
        self.timeout_s = timeout_s

    def call(self, op: str, **params: Any) -> Frame:
        return unix_rpc(self.socket_path, dict(op=op, **params), self.timeout_s)

    def render(self, trace_path: Path | str, out_mp4: Path | str, **params: Any) -> Frame:
        params.setdefault("request_id", secrets.token_hex(16))
        return self.call("render", trace_path=str(trace_path), out_mp4=str(out_mp4), **params)

    def status(self) -> Frame:
        return self.call("status")

    def ping(self) -> Frame:
        return self.call("ping")

    def shutdown(self) -> Frame:
        return self.call("shutdown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--asset-root", action="append", type=Path)
    parser.add_argument("--renderer-rev", default="rtx-v1")
    parser.add_argument("--timeout-s", type=float, default=420)
    args = parser.parse_args()
    pool = RenderPool(args.socket, allowed_root=args.allowed_root, cache_dir=args.cache_dir,
                      asset_roots=args.asset_root, renderer_rev=args.renderer_rev, timeout_s=args.timeout_s)
    signal.signal(signal.SIGTERM, lambda *_: pool.shutdown())
    pool.serve_forever()


if __name__ == "__main__":
    main()

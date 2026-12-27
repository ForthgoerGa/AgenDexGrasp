from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from render_rtx_pool import RenderPool, RenderPoolClient, _validate_assets, isaac_rtx_renderer_factory


class FakeRenderer:
    def __init__(self):
        self.calls = []
        self.initialized = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = False
        self.threads = set()

    def factory(self):
        self.initialized += 1
        self.threads.add(threading.get_ident())
        return self

    def __call__(self, trace: Path, out: Path, **params) -> None:
        self.threads.add(threading.get_ident())
        data = trace.read_bytes()
        self.calls.append((data, params))
        if data == b"fail":
            out.write_bytes(b"incomplete")
            raise RuntimeError("renderer failure")
        if data == b"wait":
            self.entered.set()
            self.release.wait(2)
        out.write_bytes(b"video-" + data)

    def close(self):
        self.threads.add(threading.get_ident())
        self.closed = True


class AssetTests(unittest.TestCase):
    def test_nested_mesh_and_texture_references_must_be_local_files(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        assets = root / "assets"
        assets.mkdir()
        urdf = assets / "robot.urdf"
        meta = dict(embodiments=[dict(urdf_path=str(urdf))])
        (root / "outside").touch()
        (assets / "local").touch()
        (assets / "link").symlink_to(assets / "local")
        for tag in ("mesh", "texture"):
            for value in ("local", "link", "missing", "../outside", "file://local", "http://local",
                          "package://local", str(root / "outside")):
                urdf.write_text(f'<robot><link><visual><geometry><{tag} filename="{value}"/></geometry>'
                                '</visual></link></robot>')
                if value == "local":
                    _validate_assets(meta, (assets,))
                else:
                    with self.subTest(tag=tag, value=value), self.assertRaises((OSError, ValueError)):
                        _validate_assets(meta, (assets,))

    def test_normalized_metadata_is_temporary_and_robot_paths_are_preserved(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        assets = root / "robots"
        assets.mkdir()
        path = assets / "xarm7_xhand_right.urdf"
        path.write_text("<robot/>")
        trace = root / "trace.json"
        array = dict(f32_b64="", shape=[0])
        data = dict(hand="xhand", task="T5", table_height_m=0, hz=120, q=array, object_poses=array,
                    embodiments=[dict(urdf_path=str(path)), dict(side="right")],
                    public_rigs=[{}, dict(joint_names=["joint"])])
        original = json.dumps(dict(trace=data))
        trace.write_text(original)
        temporary = []

        def stage(source, meta, output, **kwargs):
            temporary.append(meta)
            self.assertNotEqual(source, meta)
            robots = json.loads(meta.read_text())["embodiments"]
            self.assertEqual([r["urdf_path"] for r in robots], [str(path)] * 2)
            self.assertEqual(robots[1]["joint_names"], ["joint"])
            raise RuntimeError("stage failure")

        demo = Mock()
        demo.render_bundle_rtx_mp4 = stage
        naming = SimpleNamespace(canonical_id=lambda hand: hand, PREASSEMBLED={})
        with patch.dict(sys.modules, render_rtx_demo=demo, embodiments=naming), patch.dict(
                os.environ, AG_ROBOTS_ROOT=str(assets)):
            render = isaac_rtx_renderer_factory(allowed_roots=(assets,))
            with self.assertRaisesRegex(RuntimeError, "stage failure"):
                render(trace, root / "out.mp4", camera="front", width=640, height=480, fps=30, ticks=[])
        self.assertEqual(trace.read_text(), original)
        self.assertFalse(temporary[0].exists())


class RenderPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.root = root / "traces"
        self.root.mkdir()
        self.socket = root / "renderer.sock"
        self.cache = root / "cache"
        self.trace = self.root / "episode.json"
        self.trace.write_bytes(b"sample")
        self.out = self.root / "demo.mp4"
        self.fake = FakeRenderer()
        self.start()
        self.addCleanup(self.stop)

    def start(self, **params):
        self.pool = RenderPool(self.socket, allowed_root=self.root, cache_dir=self.cache,
                               renderer_factory=self.fake.factory, renderer_rev="test", **params)
        self.thread = threading.Thread(target=self.pool.serve_forever, daemon=True)
        self.thread.start()
        self.client = RenderPoolClient(self.socket, timeout_s=3)

    def stop(self):
        self.fake.release.set()
        self.pool.shutdown()
        self.thread.join(3)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(self.socket.exists())
        self.assertTrue(self.fake.closed)
        self.assertEqual(len(self.fake.threads), 1)

    def test_private_socket_cache_hit_content_key_and_clean_shutdown(self):
        self.assertTrue(self.client.ping()["ok"])
        self.assertEqual(self.socket.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.cache.stat().st_mode & 0o777, 0o700)
        options = dict(width=640, height=480, camera="side", fps=24, ticks=[2, 5])
        initial = self.client.render(self.trace, self.out, request_id="first", **options)
        self.assertTrue(initial["ok"])
        self.assertFalse(initial["cached"])
        self.assertEqual(initial["request_id"], "first")
        digest = hashlib.sha256(b"sample").hexdigest()
        key = hashlib.sha256(f"{digest}:test:side:640x480@24:[2, 5]".encode()).hexdigest()[:24]
        self.assertEqual(initial["cache_key"], key)
        self.out.write_bytes(b"changed")
        duplicate = self.root / "second.json"
        duplicate.write_bytes(b"sample")
        second = self.client.render(duplicate, self.root / "second.mp4", **options)
        self.assertTrue(second["cached"])
        self.assertEqual((self.root / "second.mp4").read_bytes(), b"video-sample")
        self.assertEqual(len(self.fake.calls), 1)
        self.assertFalse(self.client.render(self.trace, self.out, **dict(options, fps=30))["cached"])
        self.trace.write_bytes(b"changed")
        self.assertFalse(self.client.render(self.trace, self.out, **options)["cached"])
        self.assertEqual(self.fake.initialized, 1)
        status = self.client.status()
        self.assertEqual((status["rendered"], status["cache_hits"]), (3, 1))
        self.assertTrue(self.client.shutdown()["ok"])
        self.thread.join(2)
        self.assertTrue(self.fake.closed)

    def test_camera_presets_and_empty_ticks(self):
        for camera in ("wrist", "closeup", "closeup_target", "closeup_fixture", "multiview"):
            self.assertTrue(self.client.render(self.trace, self.out, camera=camera, ticks=[])["ok"])
            self.assertIsNone(self.fake.calls[-1][1]["ticks"])

    def test_reject_traversal_symlink_input_output_and_invalid_settings(self):
        outside = self.root.parent / "other.mp4"
        outside.write_bytes(b"other")
        link = self.root / "linked.mp4"
        link.symlink_to(outside)
        directory = self.root / "redirect"
        directory.symlink_to(self.root, target_is_directory=True)
        for trace, output in ((outside, self.out), (self.trace, outside), (link, self.out),
                              (self.trace, link), (directory / self.trace.name, self.out),
                              (self.trace, directory / self.out.name),
                              (self.root / ".." / self.root.name / self.trace.name, self.out),
                              (self.trace, self.root / ".." / outside.name)):
            with self.subTest(trace=trace, output=output):
                self.assertFalse(self.client.render(trace, output)["ok"])
        self.assertEqual(outside.read_bytes(), b"other")
        self.assertFalse(self.client.render(self.trace, self.out, width=-2)["ok"])
        self.assertFalse(self.client.render(self.trace, self.out, ticks=[-1])["ok"])
        self.assertFalse(self.fake.calls)

    def test_error_does_not_publish_partial_file_or_poison_queue(self):
        self.trace.write_bytes(b"fail")
        self.out.write_bytes(b"original")
        self.assertFalse(self.client.render(self.trace, self.out)["ok"])
        self.assertEqual(self.out.read_bytes(), b"original")
        self.assertEqual(list(self.cache.iterdir()), [])
        self.trace.write_bytes(b"good")
        self.assertTrue(self.client.render(self.trace, self.out)["ok"])
        self.assertEqual(self.out.read_bytes(), b"video-good")

    def test_serialized_renders_and_queued_timeout(self):
        self.trace.write_bytes(b"wait")
        with ThreadPoolExecutor() as executor:
            first = executor.submit(self.client.render, self.trace, self.out)
            self.assertTrue(self.fake.entered.wait(1))
            self.assertTrue(self.client.status()["busy"])
            another = self.root / "second.mp4"
            timeout = self.client.render(self.trace, another, timeout_s=0.05, fps=10)
            self.assertEqual(timeout["error"], "timeout")
            self.assertEqual(len(self.fake.calls), 1)
            second = executor.submit(self.client.render, self.trace, another)
            self.fake.release.set()
            self.assertFalse(first.result(2)["cached"])
            self.assertTrue(second.result(2)["cached"])
            self.assertEqual(len(self.fake.calls), 1)

    def test_expired_running_render_does_not_publish(self):
        self.trace.write_bytes(b"wait")
        self.assertEqual(self.client.render(self.trace, self.out, timeout_s=0.1)["error"], "timeout")
        self.assertTrue(self.fake.entered.is_set())
        self.fake.release.set()
        self.trace.write_bytes(b"next")
        self.assertTrue(self.client.render(self.trace, self.root / "next.mp4")["ok"])
        self.assertFalse(self.out.exists())
        self.assertEqual(len(list(self.cache.iterdir())), 1)

    def test_peer_uid_rejected(self):
        self.stop()
        self.fake = FakeRenderer()
        self.start(allowed_uid=os.getuid() + 1)
        self.assertEqual(self.client.ping()["error"], "forbidden")

    def test_default_factory_borrows_app_and_restores_demo_hooks(self):
        self.stop()
        app = Mock()
        launch = Mock(return_value=app)
        record = SimpleNamespace(hz=60, object_poses=[0, 1, 2])
        demo = SimpleNamespace(_launch_rtx_app=launch, schedule_ticks=Mock(),
                               _encode_frames_ffmpeg=Mock(),
                               TrustedEpisodeRecord=SimpleNamespace(load_bundle=lambda path: record))
        calls = []

        def stage(bundle, meta_path, output, **params):
            borrowed = demo._launch_rtx_app(params["width"], params["height"])
            borrowed.update()
            calls.append(demo.schedule_ticks(3, params["stride"]))
            demo._encode_frames_ffmpeg([], output, params["width"], params["height"], 60)
            output.write_bytes(b"video")
            borrowed.close()
            return {}

        demo.render_bundle_rtx_mp4 = stage
        bundle = self.root / "example"
        bundle.mkdir()
        (bundle / "data").write_bytes(b"record")
        meta = self.root / "example.render_meta.json"
        meta.write_text("{}")
        encoder = demo._encode_frames_ffmpeg
        with patch.dict(sys.modules, {"render_rtx_demo": demo}):
            pool = RenderPool(self.socket, allowed_root=self.root, cache_dir=self.cache)
            thread = threading.Thread(target=pool.serve_forever, daemon=True)
            thread.start()
            try:
                for revision in (1, 2):
                    meta.write_text('{"revision": %d}' % revision)
                    reply = self.client.render(bundle, self.out, ticks=[0, 2], fps=24)
                    self.assertTrue(reply["ok"], reply)
                    self.assertFalse(reply["cached"])
                    self.assertIs(demo._launch_rtx_app, launch)
                    self.assertIs(demo._encode_frames_ffmpeg, encoder)
                    app.close.assert_not_called()
            finally:
                pool.shutdown()
                thread.join(3)
        launch.assert_called_once()
        app.close.assert_called_once()
        self.assertEqual(app.update.call_count, 2)
        self.assertEqual(calls, [[(0, 1), (2, 1)]] * 2)
        self.assertEqual(encoder.call_args.args[-1], 24)

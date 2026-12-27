import base64
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import cap_visual_debug as debug


def _encode(array: np.ndarray) -> dict:
    return {"shape": list(array.shape), "f32_b64": base64.b64encode(array.astype("f4").tobytes()).decode()}


def _trace() -> dict:
    q = np.zeros((120, 1, 19))
    q[:, 0, 5] = np.pi
    q[:, 0, 7:] = np.linspace(0, .8, len(q))[:, None]
    poses = np.zeros((120, 4, 7))
    poses[:, :, 3] = 1
    poses[:, :, :3] = [[.32, -.08, .58], [.45, 0, .58], [.55, .07, .58], [.56, -.09, .58]]
    poses[60:, 1, 2] += np.linspace(0, .04, 60)
    return {
        "q": _encode(q), "object_poses": _encode(poses), "task": "T3", "hand": "xhand",
        "scene_type": "deep_box", "hz": 120, "table_height_m": .55, "seed": 9, "validation": False,
        "objects_meta": [{"role": role, "bbox_extents_m": [.05, .05, .06]}
                         for role in ("forbidden", "target", "protected", "distractor")],
        "embodiments": [{"arm_dof": 7, "side": "right", "base_pose": [.396, 0, 0, 1, 0, 0, 0]}],
        "confined_fixtures": [{"center_m": [.45, .14, .61], "size_m": [.4, .012, .12]}],
        "metrics": {"success": False, "failures": ["fixture_contact"]},
    }


class VisualDebugTests(unittest.TestCase):
    def _lab_server(self, **options):
        import cap_sandbox_train as train

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "trace.json"
        path.write_text(json.dumps(_trace()))
        workspace = root / "workspace"
        train.materialize(workspace, {"entries/__init__.py": "", "skills/__init__.py": ""})
        case = train.Case("T3", "xhand", "isaac", 9, 3, False, shared_entry=True)
        evaluate = Mock(return_value=dict(trace_path=str(path), success=False, steps=119,
                                          termination="completed", failures=["no_lift"]))
        dev = train.Development(case, [9], workspace, evaluate, root, lab_enabled=True, **options)
        self.addCleanup(dev.close)
        return train.DevelopmentServer(Mock(), dev)

    def _call(self, server, name, **arguments):
        request = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=name, arguments=arguments))
        return server.handle(request, "token")

    def _render(self, server, name, **arguments):
        response = self._call(server, name, **arguments)
        self.assertIn("result", response)
        result = response["result"]
        meta = result["structuredContent"]
        text, block = result["content"]
        self.assertEqual(meta, json.loads(text["text"]))
        self.assertNotIn("image_b64", meta)
        self.assertEqual((block["type"], block["mimeType"]), ("image", "image/jpeg"))
        jpeg = base64.b64decode(block["data"], validate=True)
        with Image.open(io.BytesIO(jpeg)) as image:
            image.load()
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (meta["width"], meta["height"]))
        self.assertEqual(Path(meta["image_path"]).parent, Path("debug_visuals"))
        self.assertEqual(jpeg, (server.dev.workspace / meta["image_path"]).read_bytes())
        record = json.loads((server.dev.trace_dir / "mcp_calls.jsonl").read_text().splitlines()[-1])
        self.assertEqual(record["tool"], name)
        self.assertTrue(record["ok"] and record["has_image"])
        self.assertIn(meta["image_path"], record["artifact_paths"])
        return meta

    def test_camera_si_aliases_match_including_multiview_and_reject_conflicts(self):
        trace = _trace()
        for preset in ("auto", "multiview"):
            def render(**camera):
                return debug.render_custom_camera("run", trace=trace, ticks=[10], camera=dict(preset=preset, **camera))

            canonical = dict(eye=[.12, -.5, .85], look_at=[.45, 0., .58])
            aliases = dict(eye_xyz_m=canonical["eye"], look_at_xyz_m=canonical["look_at"])
            expected = render(**canonical)
            self.assertEqual(render(**aliases), expected)
            self.assertEqual(render(**canonical, **aliases), expected)
            for key in aliases:
                with self.assertRaisesRegex(ValueError, key):
                    render(**canonical, **{key: [0., 0., 0.]})

    def test_visual_runtime_guard_and_disabled_lab_without_pillow(self):
        import cap_sandbox_train as train

        with patch.dict(sys.modules, {"PIL": None}):
            with self.assertRaisesRegex(RuntimeError, "Pillow.*--no-visual-debug-enabled"):
                self._lab_server()
            server = self._lab_server(visual_debug_enabled=False)
            tools = server.handle(dict(jsonrpc="2.0", id=1, method="tools/list"), "token")["result"]["tools"]
            names = {t["name"] for t in tools}
            for name in ("dev_render_camera", "dev_render_visual", "dev_env_render"):
                self.assertNotIn(name, names)
                with self.assertRaisesRegex(train.BoundaryViolationError, "development visual tool disabled"):
                    server._dispatch(name, {})
                with self.assertRaisesRegex(train.BoundaryViolationError, "development visual tool disabled"):
                    server.handlers[name]()
                self.assertIn("error", self._call(server, name))
            self.assertTrue({"dev_replay_batch", "dev_inspect_failure", "dev_trace_read"} <= names)
            batch = self._call(server, "dev_replay_batch", cases=[dict(seed=9)])["result"]["structuredContent"]
            run_id = batch["results"][0]["run_id"]
            for name in ("dev_inspect_failure", "dev_trace_read"):
                result = self._call(server, name, run_id=run_id)["result"]["structuredContent"]
                self.assertEqual(result["run_id"], run_id)

    def test_video_dependency_is_optional_for_still_images(self):
        import cap_sandbox_train as train

        with patch.object(debug.shutil, "which", return_value=None), patch.dict(sys.modules, {"imageio_ffmpeg": None}):
            self.assertEqual(train.check_visual_debug_runtime(), dict(pillow=True, ffmpeg=False))
            with self.assertRaisesRegex(RuntimeError, "ffmpeg"):
                train.check_visual_debug_runtime(require_video=True)

    def test_mcp_directional_views_cache_by_view_and_tick(self):
        server = self._lab_server()
        run_id = server.dev.replay()["run_id"]
        with patch.object(debug, "render_custom_camera", wraps=debug.render_custom_camera) as render:
            for view in ("side", "front", "overhead", "side"):
                meta = self._render(server, "dev_render_visual", run_id=run_id, view=view, tick=42)
                self.assertEqual(meta["camera_used"]["preset"], view)
                self.assertEqual(meta["ticks"], [42])
            self.assertEqual(render.call_count, 3)
            meta = self._render(server, "dev_render_visual", run_id=run_id, view="side")
            self.assertEqual(meta["ticks"], debug.select_diagnostic_ticks(120))

    def test_mcp_video_publishes_decodable_h264_and_inline_jpeg(self):
        server = self._lab_server()
        tools = server.handle(dict(jsonrpc="2.0", id=1, method="tools/list"), "token")["result"]["tools"]
        props = next(t["inputSchema"]["properties"] for t in tools if t["name"] == "dev_render_camera")
        camera_props = props["camera"]["properties"]
        self.assertTrue({"eye", "look_at", "eye_xyz_m", "look_at_xyz_m"} <= camera_props.keys())
        self.assertEqual(set(camera_props["preset"]["enum"]),
                         {"auto", "front", "side", "overhead", "wrist", "closeup_target", "closeup_fixture", "multiview"})
        self.assertEqual(set(props["overlays"]["items"]["enum"]), {"gap", "force", "extraction_aabb", "fixture_clearance"})
        self.assertEqual(props["video"]["type"], "boolean")
        run_id = server.dev.replay()["run_id"]
        ticks = [0, 42, 119]
        meta = self._render(server, "dev_render_camera", run_id=run_id, ticks=ticks, video=True,
                            overlays=["gap", "fixture_clearance"])
        self.assertEqual(meta["ticks"], ticks)
        self.assertEqual(meta["actual_mode"], "fast_cpu")
        self.assertEqual(meta["camera_used"]["preset"], "auto")
        self.assertEqual(Path(meta["video_path"]), Path(meta["image_path"]).with_suffix(".mp4"))
        path = server.dev.workspace / meta["video_path"]
        data = path.read_bytes()
        self.assertEqual(data[4:8], b"ftyp")
        self.assertIn(b"avc1", data)
        decoded = subprocess.run([debug.ffmpeg_executable(required=True), "-v", "error", "-xerror", "-i", str(path),
                                  "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, stdout=subprocess.PIPE)
        camera = meta["camera_used"]
        self.assertEqual(len(decoded.stdout), len(ticks) * camera["width"] * camera["height"])

    def test_hulls_for_every_role_are_prepared_once_and_shared_across_views(self):
        trace = _trace()
        points = np.array([[-1, -1, -1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]]) * [.025, .025, .03]
        for obj in trace["objects_meta"]:
            obj["vertices_local_m"] = points.tolist()
        with patch.object(debug, "ConvexHull", wraps=debug.ConvexHull) as hull:
            result = debug.render_dev_storyboard(trace)
            self.assertEqual(hull.call_count, 1)
        packed = _trace()
        packed["object_vertices_local"] = _encode(np.stack([points]*4))
        self.assertEqual(result, debug.render_dev_storyboard(packed))
        for render in (lambda t: debug.render_dev_storyboard(t, ticks=[5]),
                       lambda t: debug.render_dev_closeup_multiview(t, tick=5),
                       lambda t: debug.render_custom_camera("run", trace=t, ticks=[5]),
                       lambda t: debug.render_custom_camera("env", scene_spec=t)):
            self.assertNotEqual(render(trace)["image_b64"], render(_trace())["image_b64"])
        for i in range(4):
            with self.subTest(role=trace["objects_meta"][i]["role"]):
                one = _trace()
                one.pop("q")
                boxes = dict(one, objects_meta=_trace()["objects_meta"])
                one["objects_meta"][i]["vertices_local_m"] = points
                camera = dict(focus_target=i, preset="overhead")
                render = debug.render_custom_camera
                self.assertNotEqual(render("env", scene_spec=one, camera=camera)["image_b64"],
                                    render("env", scene_spec=boxes, camera=camera)["image_b64"])

    def test_dense_subpixel_facets_cover_both_windings_and_clip_to_panel(self):
        xy = np.array([[[0, 0], [1, 0], [0, 1.5]], [[1, 1.5], [2, 0], [1, 0]],
                       [[-2, 0], [-1, 0], [-2, 1.5]]])
        faces = []
        debug._mesh_faces(faces, np.tile(xy, (200, 1, 1)), np.tile([2., 1., 3.], 200),
                          np.tile([12, 34, 56], (600, 1)), 4, 4)
        self.assertEqual(len(faces), 400)
        self.assertEqual(set(faces), {(2., (0, 0), (12, 34, 56), None), (1., (1, 0), (12, 34, 56), None)})

    def test_hull_degeneracy_and_unavailable_scipy_restore_oriented_boxes(self):
        trace = _trace()
        poses = debug.video.decode_array(trace["object_poses"]).copy()
        poses[0, 1, 3:] = [.9238795, 0., 0., .3826834]
        trace["object_poses"] = _encode(poses)
        boxes = debug.render_dev_storyboard(trace, ticks=[0])
        for points in (np.zeros((4, 3)), np.eye(3), np.full((5, 3), np.nan),
                       [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]):
            trace["objects_meta"][1]["vertices_local_m"] = points
            self.assertEqual(boxes, debug.render_dev_storyboard(trace, ticks=[0]))
        with patch.object(debug, "ConvexHull", None):
            trace["objects_meta"][1]["vertices_local_m"] = np.vstack([np.eye(3), np.zeros(3)])
            self.assertEqual(boxes, debug.render_dev_storyboard(trace, ticks=[0]))

    def test_fixture_aliases_and_nested_metadata_render_translucent_walls(self):
        trace = _trace()
        panels = trace.pop("confined_fixtures")
        fixture = dict(pose_world=dict(xyz_m=panels[0]["center_m"], quat_wxyz=[1, 0, 0, 0]),
                       bbox_extents_m=panels[0]["size_m"])
        for render in (lambda t: debug.render_dev_closeup_multiview(t, tick=0),
                       lambda t: debug.render_custom_camera("env", scene_spec=t)):
            wall = render(dict(trace, fixtures=[fixture]))
            self.assertNotEqual(wall, render(trace))
            self.assertEqual(wall, render(dict(trace, task_metadata=dict(confined_fixtures=panels))))
            self.assertEqual(wall, render(_trace()))

    def test_force_thresholds_directions_and_peak_caption_follow_tick(self):
        trace = _trace()
        trace.update(link_names=["right_palm", "index_tip"],
                     link_forces_n=_encode(np.array([[[.99, 0, 0], [0, 0, 0]],
                                                     [[1, 0, 0], [0, 50, 0]],
                                                     [[-51, 0, 0], [0, 0, 0]]])))
        with patch.object(debug, "_draw_contacts", wraps=debug._draw_contacts) as draw:
            debug.render_dev_storyboard(trace, ticks=[0, 1, 2])
            frames = [call.args[2] for call in draw.call_args_list]
        self.assertEqual([f.force_caption.strip() for f in frames],
                         ["peak link 1.0 N", "peak link 50.0 N", "peak link 51.0 N"])
        def project(points):
            return (points[:, :2] * 1000).tolist(), np.ones(2)

        scene = debug._inputs(trace, "run", None)[0]
        for frame, count in zip(frames, (0, 2, 1)):
            painter = Mock()
            debug._draw_contacts(painter, scene, frame, project)
            self.assertEqual(painter.line.call_count, count)
            if count:
                start, end = painter.line.call_args_list[0].args[0]
                self.assertEqual(end[0] > start[0], frame.tick == 1)
                self.assertEqual(painter.line.call_args.kwargs["fill"],
                                 (255, 95, 42) if frame.tick == 2 else (255, 221, 81))
        self.assertNotEqual(debug.render_custom_camera("run", trace=trace, ticks=[2]),
                            debug.render_custom_camera("run", trace=_trace(), ticks=[2]))
        self.assertEqual(debug.render_dev_closeup_multiview(trace, tick=3),
                         debug.render_dev_closeup_multiview(_trace(), tick=3))

    def test_development_trace_mcp_image_pair_and_validation_boundary(self):
        import cap_sandbox_train as train

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trace = _trace()
        path = root / "trace.json"
        path.write_text(json.dumps(trace))
        case = train.Case("T3", "xhand", "isaac", 9, 3, False, shared_entry=True)
        workspace = root / "workspace"
        files = {"entries/__init__.py": "", "skills/__init__.py": ""}
        train.materialize(workspace, files)
        args = train.argparse.Namespace(remote_eval_cmd="worker", max_wall_s=60)
        response = dict(trace_path=str(path), steps=119, termination="completed", success=False, failures=["no_lift"])

        def evaluate(current, policy, *, output):
            with patch.object(train.subprocess, "run", return_value=Mock(stdout=json.dumps(response))):
                return train.evaluate(current, policy, args=args, sim=None, key=b"", output=output)

        dev = train.Development(case, [9], workspace, evaluate, root)
        server = train.DevelopmentServer(Mock(), dev)
        req = dict(jsonrpc="2.0", id=1, method="tools/list")
        tools = server.handle(req, "token")["result"]["tools"]
        self.assertEqual({t["name"] for t in tools}, {
            "task_describe", "dev_reset", "dev_replay", "dev_replay_batch", "dev_inspect_failure", "dev_render_visual",
        })
        row = dev.replay(seed=9)
        self.assertEqual(row["executed_action_ticks"], 119)
        self.assertEqual(len(row["initial_objects"]), 4)
        self.assertEqual(len(row["fixtures"]), 1)
        self.assertNotIn("trace_path", row)
        for view in ("auto", "multiview"):
            arguments = dict(hand="xhand", seed=9, view=view)
            req.update(method="tools/call", params=dict(name="dev_render_visual", arguments=arguments))
            result = server.handle(req, "token")["result"]
            text, image = result["content"]
            meta = json.loads(text["text"])
            self.assertEqual(meta, result["structuredContent"])
            self.assertNotIn("image_b64", meta)
            self.assertEqual((image["type"], image["mimeType"]), ("image", "image/jpeg"))
            self.assertEqual(base64.b64decode(image["data"]), (workspace / meta["path"]).read_bytes())
            self.assertEqual(train.snapshot(workspace), files)
        path.write_text(json.dumps(dict(trace, validation=True)))
        self.assertIn("error", server.handle(req, "token"))
        response.update(diagnostics={"failure_stage": "hidden"})
        val = evaluate(train.replace(case, validation=True), files, output=root / "validation")
        self.assertEqual(val, train.public_metrics(response))
        dev.reset()
        self.assertIn("error", server.handle(req, "token"))

    def test_public_kinematics_drive_palm_and_tip_positions(self):
        from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D, to_json_dict

        zero = (0., 0., 0.)
        emb = EmbodimentPublicSpec(
            "rig", "right", Pose7D((.4, 0., .6), (1., 0., 0., 0.)), ("arm", "hand"), ((-1., 1.),) * 2,
            "palm", ("tip",), 1, 1,
            (KinematicJointSpec("arm", "root", "palm", "prismatic", zero, zero),
             KinematicJointSpec("hand", "palm", "tip", "prismatic", (.05, 0., 0.), zero)),
        )
        trace = dict(_trace(), public_rigs=[to_json_dict(emb)], q=_encode(np.array([[[.1, -.02]]])))
        with patch.object(debug.video, "arm_palm_poses", side_effect=AssertionError), patch.object(
                debug, "_scene", wraps=debug._scene) as scene:
            debug.render_dev_storyboard(trace, ticks=[0])
        hand = scene.call_args.args[2].hands[0]
        np.testing.assert_allclose(hand.palm, [.4, 0., .7])
        np.testing.assert_allclose(hand.fingers[0, -1], [.45, 0., .68])
        np.testing.assert_allclose(debug._link_position([hand], "/World/right/tip"), [.45, 0., .68])
        with patch.object(debug, "_scene", wraps=debug._scene) as scene:
            debug.render_custom_camera("trajectory", trace=trace, q_traj=[[0., 0.], [.2, -.05]],
                                       camera=dict(preset="wrist"), overlays=["gap"])
        hand = scene.call_args.args[2].hands[0]
        np.testing.assert_allclose(hand.fingers[0, -1], [.45, 0., .75])

    def test_even_coverage_and_keyframes(self):
        self.assertEqual(debug.select_diagnostic_ticks(15), list(range(0, 15, 2)))
        self.assertEqual(debug.select_diagnostic_ticks(3), [0, 1, 2])
        self.assertEqual(debug.select_diagnostic_ticks(0), [])
        ticks = debug.select_diagnostic_ticks(120, diagnostics={
            "closest_approach_tick": 26, "first_contact_tick": 27, "peak_lift_tick": 95,
            "first_failure_tick": 96, "safety_hotspot_ticks": [97, 97, 145, -1],
        })
        self.assertEqual(len(ticks), 8)
        self.assertEqual(ticks, sorted(set(ticks)))
        self.assertTrue({0, 26, 27, 95, 96, 97, 119}.issubset(ticks))

    def test_storyboard_jpeg_size_latency_and_borders(self):
        trace = _trace()
        start = time.perf_counter()
        result = debug.render_dev_storyboard(trace, diagnostics={"first_failure_tick": 85})
        self.assertLess(time.perf_counter() - start, 2)
        self.assertEqual(result["mime_type"], "image/jpeg")
        self.assertEqual((result["width"], result["height"]), (1920, 640))
        jpeg = base64.b64decode(result["image_b64"], validate=True)
        self.assertLess(len(jpeg), 300_000)
        with Image.open(io.BytesIO(jpeg)) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (1920, 640))
            self.assertEqual(len(result["ticks"]), 8)
            i = result["ticks"].index(85)
            red, green, _ = image.getpixel((480*(i%4)+200, 320*(i//4)+1))
            self.assertGreater(red, green)
            red, green, _ = image.getpixel((1650, 321))
            self.assertGreater(green, red)

    def test_synchronized_views_and_output_formats(self):
        trace = _trace()
        with tempfile.TemporaryDirectory() as directory:
            png = Path(directory) / "detail.png"
            result = debug.render_dev_closeup_multiview(
                trace, diagnostics={"first_failure_tick": 78, "closest_approach_tick": 40}, out_path=png)
            self.assertEqual(result["ticks"], [78]*4)
            self.assertEqual(result["views"], ["auto", "front", "side", "overhead"])
            with Image.open(png) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (960, 640))
                panels = {image.crop((x+5, y+32, x+475, y+288)).tobytes()
                          for x in (0, 480) for y in (0, 320)}
                self.assertEqual(len(panels), 4)
            jpg = Path(directory) / "views.jpg"
            result = debug.render_dev_storyboard(trace, view="multiview", ticks=[0], out_path=jpg)
            self.assertEqual(result["ticks"], [0]*4)
            self.assertEqual(result["views"], ["front", "side", "overhead", "closeup"])
            self.assertEqual(jpg.read_bytes(), base64.b64decode(result["image_b64"]))

    def test_closest_approach_and_manual_tick_override(self):
        trace = _trace()
        diagnostics = {"closest_approach_tick": 42, "first_contact_tick": 60}
        result = debug.render_dev_closeup_multiview(trace, diagnostics=diagnostics)
        self.assertEqual(result["ticks"], [42]*4)
        override = debug.render_dev_closeup_multiview(trace, tick=0, diagnostics=diagnostics)
        self.assertEqual(override["ticks"], [0]*4)
        with self.assertRaises(ValueError):
            debug.render_dev_closeup_multiview(trace, tick=-1)

    def test_reject_validation_before_decoding(self):
        for renderer in (debug.render_dev_storyboard, debug.render_dev_closeup_multiview):
            with self.assertRaisesRegex(ValueError, "^visual debug is restricted to development episodes$"):
                renderer({"validation": True})

    def test_mcp_block_and_private_metadata_exclusion(self):
        trace = _trace()
        trace["metrics"] = {"failures": ["private_asset_id"]}
        result = debug.render_dev_storyboard(trace, ticks=[5])
        self.assertEqual(debug.mcp_image_content_block(result), {
            "type": "image", "data": result["image_b64"], "mimeType": "image/jpeg",
        })
        trace.update(bundle_id="private_bundle", hand="private_hand", seed=100, variant="private_variant")
        trace["metrics"] = {"failures": ["private/path"], "friction": .42}
        self.assertEqual(result, debug.render_dev_storyboard(trace, ticks=[5]))

    def test_custom_camera_projection_and_panel_limits(self):
        trace = _trace()
        camera = dict(eye=[.12, -.5, .85], look_at=[.45, 0., .58], fov_deg=37., width=384, height=256)
        with patch.object(debug.video, "project", wraps=debug.video.project) as project:
            result = debug.render_custom_camera("run", trace=trace, camera=camera, ticks=[18])
        _, eye, basis, w, h, fov = project.call_args.args
        np.testing.assert_allclose(eye, camera["eye"])
        delta = np.subtract(camera["look_at"], eye)
        np.testing.assert_allclose(basis[2], delta / np.linalg.norm(delta))
        self.assertEqual((w, h, fov), (384, 256, 37.))
        self.assertEqual(result["ticks"], [18])
        self.assertEqual((result["width"], result["height"]), (w, h))
        for key, value in camera.items():
            self.assertEqual(result["camera_used"][key], value)
        bounded = debug.render_custom_camera("env", trace=trace, camera=dict(width=10, height=9999))
        self.assertEqual((bounded["width"], bounded["height"]), (160, 960))
        with self.assertRaises(ValueError):
            debug.render_custom_camera("env", trace=trace, camera=dict(eye=[1, 2, 3], look_at=[1, 2, 3]))

    def test_env_centers_all_targets_and_synchronizes_multiview(self):
        trace = _trace()
        trace["objects_meta"][2]["role"] = "target"
        poses = debug.video.decode_array(trace["object_poses"])[0]
        scene = dict(initial_objects=[dict(o, pose_world=p.tolist()) for o, p in zip(trace["objects_meta"], poses)],
                     fixtures=trace["confined_fixtures"], table_height_m=.55)
        camera = dict(preset="multiview", focus_target="all")
        result = debug.render_custom_camera("env", scene_spec=scene, camera=camera, mode="embree_mesh")
        self.assertEqual(result["actual_mode"], "fast_cpu")
        np.testing.assert_allclose(result["camera_used"]["look_at"], [.5, .035, .58])
        self.assertEqual((result["width"], result["height"]), (960, 640))
        self.assertEqual(result["ticks"], [0]*4)
        focused = debug.render_custom_camera("env", trace=trace, camera=dict(focus_target=2))
        np.testing.assert_allclose(focused["camera_used"]["look_at"], poses[2, :3])
        self.assertEqual(focused["ticks"], [0])

    def test_run_mp4_and_mcp_storyboard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            available = bool(debug.ffmpeg_executable())
            result = debug.render_custom_camera("run", trace=_trace(), out_dir=root, video=available)
            self.assertEqual((result["width"], result["height"]), (1920, 640))
            self.assertEqual(result["ticks"], debug.select_diagnostic_ticks(120))
            jpeg = base64.b64decode(debug.mcp_image_content_block(result)["data"], validate=True)
            self.assertEqual(jpeg, Path(result["image_path"]).read_bytes())
            self.assertEqual(Image.open(io.BytesIO(jpeg)).format, "JPEG")
            if available:
                self.assertEqual(Path(result["video_path"]), root / "render.mp4")
                mp4 = (root / "render.mp4").read_bytes()
                self.assertEqual(mp4[4:8], b"ftyp")
                self.assertIn(b"mdat", mp4)
                self.assertIn(b"moov", mp4)

    def test_trajectory_uses_custom_fk_and_freezes_initial_poses(self):
        trace = _trace()
        q = debug.video.decode_array(trace["q"])[:12, 0].copy()
        q[:, 0] = np.linspace(0., .6, len(q))
        scene = dict(trace, object_poses=debug.video.decode_array(trace["object_poses"])[0].tolist())
        del scene["q"]
        for source, rows in ((dict(trace=trace), q.tolist()), (dict(scene_spec=scene), q)):
            with patch.object(debug, "_scene", wraps=debug._scene) as draw:
                result = debug.render_custom_camera("trajectory", q_traj=rows, **source)
            self.assertEqual(result["ticks"], debug.select_diagnostic_ticks(12))
            first, last = draw.call_args_list[0].args, draw.call_args_list[-1].args
            np.testing.assert_equal(first[1][0], last[1][-1])
            self.assertFalse(np.allclose(first[2].hands[0].palm, last[2].hands[0].palm))
            expected = debug.video.arm_palm_poses(trace, q[-1:])[0][1]
            np.testing.assert_allclose(last[2].hands[0].palm, expected)
        for bad in ([], [1], [[np.nan]*19]):
            with self.assertRaises(ValueError):
                debug.render_custom_camera("trajectory", trace=trace, q_traj=bad)

    def test_gap_extraction_clearance_and_force_overlays(self):
        trace = dict(_trace(), extraction_aabb_m=[[.33, -.14, .55], [.58, .15, .65]], extraction_min_z_m=.68)
        q = debug.video.decode_array(trace["q"])
        palm = debug.video.arm_palm_poses(trace, q[0])[0][1]
        trace["confined_fixtures"][0]["center_m"] = palm.tolist()
        args = dict(trace=trace, diagnostics=dict(keyframes=[dict(tick=0, hand_upward_force_n=4., fixture_contact_n=2.)]))
        plain = debug.render_custom_camera("env", **args)
        for overlay in ("gap", "extraction_aabb", "fixture_clearance", "force"):
            result = debug.render_custom_camera("env", overlays=[overlay], **args)
            self.assertNotEqual(result["image_b64"], plain["image_b64"], overlay)
        absent = debug.render_custom_camera("env", trace=trace, overlays=["force"])
        self.assertEqual(absent, plain)

    def test_custom_validation_guard_precedes_decoding_for_all_targets(self):
        for target in ("env", "run", "trajectory"):
            for source in ("trace", "scene_spec"):
                args = dict(trace={"q": None}, scene_spec={})
                args[source]["validation"] = True
                with self.assertRaisesRegex(ValueError, "development episodes"):
                    debug.render_custom_camera(target, **args)

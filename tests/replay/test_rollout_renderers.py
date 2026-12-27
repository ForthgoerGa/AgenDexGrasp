import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))
import cap_sandbox_train as train
import isaac_rpc_bridge as bridge
import render_mesh_rollout as mesh_render
import render_pointcloud_rollout as pc_render
import render_rtx_demo as rtx_render
from dg_primitives import quat_wxyz_to_matrix
from dg_records import verify_bundle_manifest
from dg_sim import DeterministicCpuSimBackend


class RolloutRendererReplayTests(unittest.TestCase):
    def test_carrier_without_urdf_keeps_separate_compiled_hulls_and_recorded_scale(self):
        piece = np.array([[0., 0., 0.], [.03, 0., 0.], [0., .02, 0.], [0., 0., .01]])
        second = piece + [.10, 0., 0.]
        scene = types.SimpleNamespace(embodiments=(), task_metadata={}, objects=[
            dict(role="target", render_urdf_path="", mesh_pieces=(piece, second), tabletop_scale=3.)])
        case = train.Case("T6", "xhand", "isaac", 0, 3, True)
        record = types.SimpleNamespace(hz=120., table_height_m=0.)
        with tempfile.TemporaryDirectory() as tmp:
            bridge._write_server_render_meta(Path(tmp), "carrier", case, scene, record, {})
            obj = json.loads((Path(tmp) / "carrier.render_meta.json").read_text())["objects"][0]
        self.assertEqual(obj["urdf_path"], "")
        for kwargs, expected in (
            (dict(mesh_pieces=obj["mesh_pieces"], recorded_vertices=piece), np.vstack((piece, second))),
            (dict(vertices_local_m=second, recorded_vertices=piece), second),
            (dict(recorded_vertices=piece), piece),
        ):
            mesh, fallback = mesh_render._load_urdf_object_mesh("", [.2, .2, .2], scale=3., **kwargs)
            self.assertFalse(fallback)
            self.assertEqual(len(mesh.faces), len(expected))
            np.testing.assert_allclose(mesh.bounds, [expected.min(axis=0), expected.max(axis=0)])
            self.assertLessEqual(np.ptp(mesh.triangles[:, :, 0], axis=1).max(), .031)

    def test_compiled_hulls_report_fallback_for_missing_or_unusable_urdf(self):
        piece = np.array([[0., 0., 0.], [.03, 0., 0.], [0., .02, 0.], [0., 0., .01]])
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.urdf"
            empty.write_text('<robot name="empty"><link name="base"/></robot>')
            for path in (Path(tmp) / "missing.urdf", empty):
                mesh, fallback = mesh_render._load_urdf_object_mesh(str(path), [.2] * 3, recorded_vertices=piece)
                self.assertTrue(fallback)
                np.testing.assert_allclose(mesh.bounds, [piece.min(axis=0), piece.max(axis=0)])

    def test_camera_views_and_rtx_look_at_quaternion_align_usd_axes(self):
        for task, scene_type in (("T3", "tabletop"), ("T5", "tabletop"), ("T6", "tabletop"), ("T7", "shelf"), ("T7", "deep_box")):
            for preset in ("auto", "front", "overhead", "side"):
                eye, at = mesh_render.select_camera_view(task, scene_type, 0.0, preset=preset)
                self.assertTrue(np.all(np.isfinite(eye)))
                self.assertTrue(np.all(np.isfinite(at)))
                quat = rtx_render.camera_look_at_quat_wxyz(eye, at)
                self.assertAlmostEqual(float(np.linalg.norm(quat)), 1.0, places=5)
                rot = quat_wxyz_to_matrix(quat)
                expected_fwd = (at - eye) / np.linalg.norm(at - eye)
                usd_view_dir = rot @ np.array([0.0, 0.0, -1.0])
                np.testing.assert_allclose(usd_view_dir, expected_fwd, atol=1e-5)
                usd_up = rot @ np.array([0.0, 1.0, 0.0])
                self.assertGreater(float(usd_up[2]), 0.0)
        with self.assertRaises(ValueError):
            rtx_render.camera_look_at_quat_wxyz(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))

    def test_isolated_renderer_scripts_boot_without_pythonpath_and_schedule_ticks(self):
        for script in ("render_mesh_rollout.py", "render_rtx_demo.py", "render_pointcloud_rollout.py"):
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(EXP / script), "--help"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("EXP_DIR = Path(__file__).resolve().parent", (EXP / "render_trace_video.py").read_text(encoding="utf-8"))
        sched = mesh_render.schedule_ticks(13, 6)
        self.assertEqual([t for t, _ in sched], [0, 6, 12])
        self.assertEqual(sum(r for _, r in sched), 31)
        with self.assertRaises(ValueError):
            mesh_render.schedule_ticks(0, 6)

    def test_urdf_sphere_validation_and_visual_fallback_to_collision(self):
        class _FakeMesh:
            def __init__(self, tag):
                self.tag = tag
                self.faces = [(0, 1, 2)]

            def apply_scale(self, _s):
                return self

            def apply_transform(self, _tf):
                return self

        fake_trimesh = types.ModuleType("trimesh")
        fake_trimesh.util = types.SimpleNamespace(concatenate=lambda parts: parts[0])
        fake_trimesh.creation = types.SimpleNamespace(
            box=lambda extents: _FakeMesh("box"),
            icosphere=lambda radius: _FakeMesh(f"sphere:{radius:.3f}"),
        )
        fake_capture = types.ModuleType("capture")
        fake_capture.matrix = lambda _origin: np.eye(4)

        def fake_mesh(_base, elem, _tf):
            if elem.tag == "visual":
                raise AttributeError("unsupported visual primitive")
            return _FakeMesh("collision_ok")

        fake_capture.mesh = fake_mesh
        with tempfile.TemporaryDirectory() as tmp:
            urdf_capsule = Path(tmp) / "capsule.urdf"
            urdf_capsule.write_text(
                '<robot name="o"><link name="base">'
                '<visual><geometry><capsule radius="0.02" length="0.1"/></geometry></visual>'
                '<collision><geometry><box size="0.05 0.05 0.05"/></geometry></collision>'
                '</link></robot>',
                encoding="utf-8",
            )
            urdf_sphere_ok = Path(tmp) / "sphere_ok.urdf"
            urdf_sphere_ok.write_text(
                '<robot name="o"><link name="base">'
                '<visual><geometry><sphere radius="0.03"/></geometry></visual>'
                '</link></robot>',
                encoding="utf-8",
            )
            urdf_sphere_missing = Path(tmp) / "sphere_missing.urdf"
            urdf_sphere_missing.write_text(
                '<robot name="o"><link name="base">'
                '<visual><geometry><sphere/></geometry></visual>'
                '<collision><geometry><box size="0.05 0.05 0.05"/></geometry></collision>'
                '</link></robot>',
                encoding="utf-8",
            )
            urdf_sphere_bad = Path(tmp) / "sphere_bad.urdf"
            urdf_sphere_bad.write_text(
                '<robot name="o"><link name="base">'
                '<visual><geometry><sphere radius="-0.01"/></geometry></visual>'
                '<collision><geometry><box size="0.05 0.05 0.05"/></geometry></collision>'
                '</link></robot>',
                encoding="utf-8",
            )
            with patch.dict(sys.modules, {"trimesh": fake_trimesh, "capture": fake_capture}):
                loaded_cap, fell_cap = mesh_render._load_urdf_object_mesh(str(urdf_capsule), [0.05, 0.05, 0.05])
                loaded_ok, fell_ok = mesh_render._load_urdf_object_mesh(str(urdf_sphere_ok), [0.05, 0.05, 0.05])
                loaded_miss, fell_miss = mesh_render._load_urdf_object_mesh(str(urdf_sphere_missing), [0.05, 0.05, 0.05])
                loaded_bad, fell_bad = mesh_render._load_urdf_object_mesh(str(urdf_sphere_bad), [0.05, 0.05, 0.05])
        self.assertFalse(fell_cap)
        self.assertEqual(loaded_cap.tag, "collision_ok")
        self.assertFalse(fell_ok)
        self.assertEqual(loaded_ok.tag, "sphere:0.030")
        self.assertFalse(fell_miss)
        self.assertEqual(loaded_miss.tag, "collision_ok")
        self.assertFalse(fell_bad)
        self.assertEqual(loaded_bad.tag, "collision_ok")

    def test_bridge_persists_render_meta_validates_params_handles_timeout_and_forwards_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            token = "0123456789abcdef0123456789abcdef"
            host = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", base / "srv", token)
            server = bridge._BridgeTCPServer(("127.0.0.1", 0), host)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                files = train.snapshot(ROOT / "library", library=True)
                case = train.Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
                metrics = bridge.run_remote_episode(
                    case=case,
                    files=files,
                    endpoint=f"127.0.0.1:{port}",
                    token=token,
                    trace_dir=base / "traces",
                    retries=1,
                )
                self.assertTrue(metrics["success"])
                trace_path = next((base / "traces").glob("T5_xhand_dev_s0_*.json"))
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                bundle_id = trace["bundle_id"]
                self.assertRegex(bundle_id, r"^[0-9a-f]{32}$")
                bundle_dir = base / "srv" / bundle_id
                meta_path = base / "srv" / f"{bundle_id}.render_meta.json"
                self.assertTrue(meta_path.is_file())
                key = (base / "srv" / ".signing-key").read_bytes()
                self.assertTrue(verify_bundle_manifest(bundle_dir, signing_key=key))

                with bridge._RpcConnection("127.0.0.1", port, token, 10.0) as conn:
                    bad = conn.call({"op": "render_episode", "bundle_id": "../escape"})
                    self.assertFalse(bad["ok"])
                    self.assertEqual(bad["error_type"], "ValueError")

                    odd = conn.call({"op": "render_episode", "bundle_id": bundle_id, "width": 161, "height": 120})
                    self.assertFalse(odd["ok"])
                    self.assertEqual(odd["error_type"], "ValueError")

                    bad_mode = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "invalid"})
                    self.assertFalse(bad_mode["ok"])
                    self.assertEqual(bad_mode["error_type"], "ValueError")

                    with patch.object(
                        bridge.subprocess,
                        "run",
                        side_effect=subprocess.TimeoutExpired(cmd=["render"], timeout=180),
                    ):
                        timed_out = conn.call({"op": "render_episode", "bundle_id": bundle_id})
                    self.assertFalse(timed_out["ok"])
                    self.assertEqual(timed_out["error_type"], "TimeoutError")

                    fake_mp4 = b"\x00\x00\x00\x18ftypmp42fake_mesh_video"
                    seen_cmds = []

                    def fake_run(cmd, **_kwargs):
                        seen_cmds.append(cmd)
                        out_idx = cmd.index("--out") + 1
                        Path(cmd[out_idx]).write_bytes(fake_mp4)
                        return bridge.subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

                    with patch.object(bridge.subprocess, "run", side_effect=fake_run):
                        ok = conn.call({
                            "op": "render_episode",
                            "bundle_id": bundle_id,
                            "stride": 12,
                            "width": 320,
                            "height": 240,
                            "camera_preset": "front",
                        })
                    self.assertTrue(ok["ok"])
                    self.assertEqual(ok["renderer"], "mesh")
                    self.assertEqual(ok["bytes"], len(fake_mp4))
                    self.assertEqual(ok["sha256"], hashlib.sha256(fake_mp4).hexdigest())
                    self.assertEqual(base64.b64decode(ok["mp4_b64"].encode("ascii")), fake_mp4)
                    self.assertEqual(len(seen_cmds), 1)
                    cmd = seen_cmds[0]
                    self.assertEqual(cmd[cmd.index("--stride") + 1], "12")
                    self.assertEqual(cmd[cmd.index("--width") + 1], "320")
                    self.assertEqual(cmd[cmd.index("--height") + 1], "240")
                    self.assertEqual(cmd[cmd.index("--camera-preset") + 1], "front")
                    self.assertEqual(Path(cmd[cmd.index("--bundle") + 1]), bundle_dir)
                    self.assertEqual(Path(cmd[cmd.index("--meta") + 1]), meta_path)

                    rtx_on_cpu = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "rtx"})
                    self.assertFalse(rtx_on_cpu["ok"])
                    self.assertEqual(rtx_on_cpu["error_type"], "ValueError")

                    with patch.object(bridge.subprocess, "run", side_effect=OSError("spawn failed")):
                        launch_err = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "mesh"})
                    self.assertFalse(launch_err["ok"])
                    self.assertEqual(launch_err["error_type"], "OSError")

                    host.engine = "isaac"
                    seen_cmds.clear()
                    with patch.object(bridge.subprocess, "run", side_effect=fake_run):
                        rtx_ok = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "rtx"})
                    self.assertTrue(rtx_ok["ok"])
                    self.assertEqual(rtx_ok["renderer"], "rtx")
                    self.assertEqual(len(seen_cmds), 1)
                    self.assertTrue(seen_cmds[0][3].endswith("render_rtx_demo.py"))

                    seen_cmds.clear()
                    with patch.object(
                        bridge.subprocess,
                        "run",
                        return_value=bridge.subprocess.CompletedProcess(["rtx"], 1, stdout="Traceback: empty frame", stderr="protobuf warning"),
                    ):
                        rtx_fail = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "rtx"})
                    self.assertFalse(rtx_fail["ok"])
                    self.assertEqual(rtx_fail["error_type"], "RuntimeError")
                    self.assertIn("Traceback: empty frame", rtx_fail["error"])
                    self.assertIn("protobuf warning", rtx_fail["error"])

                    busy_sem = types.SimpleNamespace(acquire=lambda timeout=0.0: False, release=lambda: None)
                    with patch.object(host, "_rtx_sem", busy_sem):
                        rtx_busy = conn.call({"op": "render_episode", "bundle_id": bundle_id, "render_mode": "rtx"})
                    self.assertFalse(rtx_busy["ok"])
                    self.assertEqual(rtx_busy["error_type"], "TimeoutError")
                    host.engine = "cpu"
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

    def test_workbench_render_meta_binds_exact_simulated_embodiment_urdf_instead_of_xarm_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            robots_dir = Path(tmp) / "robots"
            robots_dir.mkdir()
            decoy_right = robots_dir / "xarm6__bent_45deg__leap_right.urdf"
            decoy_left = robots_dir / "xarm6__bent_45deg__leap_left.urdf"
            actual_right = robots_dir / "z1__straight_0deg__leap_right.urdf"
            actual_left = robots_dir / "z1__straight_0deg__leap_left.urdf"
            for urdf in (decoy_right, decoy_left, actual_right, actual_left):
                urdf.write_text(f'<robot name="{urdf.stem}"><link name="base"/></robot>', encoding="utf-8")
            sha_right = hashlib.sha256(actual_right.read_bytes()).hexdigest()
            sha_left = hashlib.sha256(actual_left.read_bytes()).hexdigest()
            pose = types.SimpleNamespace(to_tuple=lambda: (0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0))
            emb_r = types.SimpleNamespace(
                embodiment_id="z1__straight_0deg__leap_right",
                side="right",
                base_pose_world=pose,
                joint_names=("right_arm_joint1", "right_hand_leap_joint_0"),
                arm_dof=6,
                metadata={},
            )
            emb_l = types.SimpleNamespace(
                embodiment_id="z1__straight_0deg__leap_left",
                side="left",
                base_pose_world=pose,
                joint_names=("left_arm_joint1", "left_hand_leap_joint_0"),
                arm_dof=6,
                metadata={},
            )
            scene = types.SimpleNamespace(
                workbench_meshes={},
                embodiments=(emb_r, emb_l),
                robot_paths=(Path(actual_right.name), Path(actual_left.name)),
                embodiment_urdf_sha256s=(sha_right, sha_left),
                task_metadata={"bimanual": True},
                objects=[],
            )
            case = train.Case("T6", "z1__straight_0deg__leap", "isaac", 217, 3, False)
            record = types.SimpleNamespace(hz=120.0, table_height_m=0.0)
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            with patch.dict("os.environ", {"AG_ROBOTS_ROOT": str(robots_dir)}):
                bridge._write_server_render_meta(out_dir, "c09_fix", case, scene, record, {})
            meta = json.loads((out_dir / "c09_fix.render_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["embodiments"][0]["urdf_path"], str(actual_right.resolve()))
            self.assertEqual(meta["embodiments"][1]["urdf_path"], str(actual_left.resolve()))
            self.assertEqual(meta["embodiments"][0]["urdf_sha256"], sha_right)
            self.assertEqual(meta["embodiments"][1]["urdf_sha256"], sha_left)

    def test_plan_c_and_plan_cm_colors_realtime_schedule_and_geometry_helpers(self):
        import trimesh

        self.assertEqual(pc_render.default_target_colors("plan-c")[0], (220, 116, 66))
        self.assertEqual(pc_render.default_target_colors("plan-c-m")[0], mesh_render.ROLE_COLORS["target"])
        self.assertNotEqual(pc_render.default_target_colors("plan-c-m")[0], (220, 116, 66))
        self.assertEqual(pc_render.default_target_colors("plan-c-m", (80, 140, 200))[0], (80, 140, 200))
        self.assertEqual(pc_render.parse_rgb_color("10, 20, 30"), (10, 20, 30))
        with self.assertRaises(ValueError):
            pc_render.parse_rgb_color("300,0,0")

        ticks, fps, excluded = pc_render.schedule_realtime_ticks(1382, hz=60.0, tick_step=5)
        self.assertAlmostEqual(fps, 12.0, places=6)
        self.assertEqual(int(ticks[0]), 0)
        self.assertEqual(int(ticks[-1]), 1380)
        self.assertEqual(excluded, 2)
        self.assertEqual(len(ticks), 277)

        ellipsoid = trimesh.creation.icosphere(subdivisions=3, radius=0.04)
        ellipsoid.apply_scale([1.4, 0.9, 0.6])
        dense, _ = trimesh.sample.sample_surface(ellipsoid, 2400, seed=7)
        dense = np.asarray(dense, dtype=np.float64)
        mesh, metrics = pc_render.reconstruct_target_alpha_mesh(dense, sample_count=600)
        self.assertTrue(metrics["watertight"])
        self.assertTrue(mesh.is_volume)
        self.assertLess(metrics["median_mm"], 1.5)
        self.assertLess(metrics["p95_mm"], 3.0)

        splat = pc_render.pointcloud_splat_mesh(dense[:100], radius_m=0.0024)
        self.assertEqual(len(splat.vertices), 600)
        self.assertEqual(len(splat.faces), 800)

        rot_deg = np.deg2rad(18.0)
        rot_mat = np.array(
            [
                [np.cos(rot_deg), -np.sin(rot_deg), 0.0],
                [np.sin(rot_deg), np.cos(rot_deg), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        shift = np.array([0.02, -0.01, 0.03], dtype=np.float64)
        obs0 = dense[:512]
        obs1 = dense[512:1024] @ rot_mat.T + shift
        canon, poses, max_err_mm = pc_render.track_target_poses_and_interpolate(
            dense[None, :, :],
            np.stack((obs0, obs1), axis=0)[:, None, :, :],
            np.array([0, 20], dtype=np.int64),
            np.array([0, 10, 20], dtype=np.int64),
            canonical_points=512,
        )
        self.assertEqual(canon[0].shape, (512, 3))
        self.assertLess(max_err_mm, 1.5)
        np.testing.assert_allclose(poses[0][2, :3, 3], shift, atol=2e-3)
        np.testing.assert_allclose(poses[0][2, :3, :3], rot_mat, atol=3e-2)
        np.testing.assert_allclose(poses[0][1, :3, 3], 0.5 * shift, atol=2e-3)

        palm_box = trimesh.creation.box(extents=[0.04, 0.04, 0.04]).apply_translation([0.0, 0.0, 0.02])
        fk_batch = {
            "link7": np.broadcast_to(np.eye(4), (3, 4, 4)).copy(),
            "palm": np.broadcast_to(
                np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.06], [0, 0, 0, 1]], dtype=np.float64),
                (3, 4, 4),
            ).copy(),
        }
        coupler = pc_render.build_shadow_wrist_coupler({"palm": [palm_box]}, fk_batch)
        self.assertIsNotNone(coupler)
        self.assertTrue(coupler.is_watertight)
        np.testing.assert_allclose(coupler.bounds[:, 2], [0.0, 0.060], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

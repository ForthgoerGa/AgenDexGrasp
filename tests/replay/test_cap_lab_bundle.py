import base64
import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from dg_assets import AssetEntry
from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D, to_json_dict
from dg_sdk import PolicyClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from cap_lab_bundle import (
    embodiment_morphology_summary, explain_verdict, inspect_dev_scene, read_trace_slice,
    summarize_plan_funnel, write_dev_bundle,
)
from cap_sandbox_train import CODING, TRACK, Case, DeterministicCpuSimBackend, Development, TaskId, TrainCompiler


def _checks(**kwargs):
    return {row["quantity"]: row for row in explain_verdict(**kwargs)["checks"]}


class DevBundleTests(unittest.TestCase):
    def test_debug_rows_have_a_separate_512_row_limit_and_keep_slice_order(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        rows = [dict(event="phase", tick=i, text="a"*140) for i in range(550)]
        write_dev_bundle(root, run_id="dev", meta={}, metrics={}, diagnostics={}, verdict_explain={},
                         trace=dict(q=np.zeros((600, 1)), policy_debug=rows))
        self.assertEqual(list(map(json.loads, (root / "policy_debug.jsonl").read_text().splitlines())), rows[:512])
        for limit, expected in ((12, 128), (256, 256), (999, 512)):
            result = read_trace_slice(root, fields=["q", "policy_debug"], max_rows=limit)
            self.assertEqual(result["policy_debug"], rows[:expected])
            self.assertEqual(len(result["rows"]), min(limit, 128))
        self.assertEqual(read_trace_slice(root, fields=["policy_debug"], ticks=[511, 513, 0])["policy_debug"],
                         [rows[511], rows[0]])
        self.assertEqual(read_trace_slice(root, fields=["policy_debug"], tick_range=[500, 515], stride=2)
                         ["policy_debug"], rows[500:512:2])

    def test_active_contacts_preserve_vectors_and_sort_by_magnitude_without_pickle(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        forces = np.zeros((4, 4, 3), dtype="<f4")
        forces[1] = [[.05, 0., 0.], [-3, 4, 0], [0, 0, -60], [np.nan, 0., 0.]]
        forces[3, 3, 1] = .051
        names = ["palm", "thumb", "arm", "index"]
        trace = dict(link_names=names, link_forces_n=dict(shape=forces.shape, f32_b64=base64.b64encode(forces).decode()),
                     q=np.zeros((5, 2)))
        args = dict(run_id="dev", meta={}, metrics={}, diagnostics={}, verdict_explain={})
        write_dev_bundle(root, trace=trace, **args)
        with np.load(root / "trajectory.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["link_names"].tolist(), names)
        key = "active_link_contacts"
        result = read_trace_slice(root, fields=[key, "link_names"], ticks=[3, 1, 0])
        self.assertEqual(result["link_names"], names)
        self.assertEqual(result["ticks"], [3, 1, 0])
        self.assertEqual(result["unavailable"], [])
        self.assertEqual(result["rows"][0][key][0]["link"], "index")
        self.assertEqual(result["rows"][1][key], [
            dict(link="arm", force_xyz_n=[0, 0, -60], force_n=60),
            dict(link="thumb", force_xyz_n=[-3, 4, 0], force_n=5)])
        self.assertEqual(result["rows"][2][key], [])
        json.dumps(result, allow_nan=False)
        mixed = read_trace_slice(root, fields=[key, "q"], tick_range=[0, 6], stride=2)
        self.assertEqual(mixed["ticks"], [0, 2, 4])
        self.assertNotIn(key, mixed["rows"][-1])
        for missing in ([], ["mismatch"], None):
            write_dev_bundle(root, trace=dict(trace, link_names=missing), **args)
            self.assertEqual(read_trace_slice(root, fields=[key])["unavailable"], [key])

    def test_router_preview_uses_g1_gateway_once_and_caches_only_public_geometry(self):
        from cap_sandbox_train import TrackProjector
        from dg_contracts import SensorFrameView

        root = Path(self.enterContext(TemporaryDirectory()))
        fixture = Case("T7", "xhand", "cpu", 2, 3, False, True)
        scene = TrainCompiler(fixture).compile_episode(TaskId.T7, fixture.partition, 2, TRACK, CODING)
        projector = TrackProjector()
        spec = replace(projector.bind_episode(scene, 2), extraction_aabb_m=((0., 0., 0.), (.8, .8, .8)))
        frame = projector.project(scene, DeterministicCpuSimBackend().cold_reset(scene), 0, scene.budget)
        obj = frame.objects[0]
        sensor = SensorFrameView("g1_physics", (1, 1, 1), "0"*64, mass_kg={obj.handle_id: .42})
        frame = replace(frame, sensors=(sensor,))
        case = replace(fixture, fixture=False, engine="isaac")
        dev = Development(case, [2], root, self.fail, root / "out", router_socket=root / "router")
        self.addCleanup(dev.close)
        preview = inspect_dev_scene(fixture, include_pc0=False)
        preview.update(pose_stage="control_host_catalog_bbox_preview", public_rigs=[to_json_dict(r) for r in spec.embodiments],
                       objects=[dict(bbox_extents_m=[.06]*3)])
        self.enterContext(patch.dict(os.environ, AG_ROBOTS_ROOT=""))
        self.enterContext(patch("cap_lab_bundle.inspect_dev_scene", side_effect=lambda *a, **kw: dict(preview)))
        dev.router = MagicMock()
        lease = dev.router.lease_endpoint.return_value
        endpoint = lease.__enter__.return_value
        def reply(data):
            return dict(ok=True, reply=dict(ok=True, result=to_json_dict(data)))

        start = dict(ok=True, episode_id="private_episode")
        endpoint.call.side_effect = [start, reply(spec), reply(frame), dict(ok=True)]
        result = dev.scene_inspector(include_pc0=False)
        self.assertEqual(result["pose_stage"], "settled_g1_reset")
        observed = result["objects"][0]
        self.assertEqual(observed["mass_kg"], .42)
        np.testing.assert_allclose(observed["vertices_local_m"], obj.vertices_local_m)
        np.testing.assert_allclose(observed["bbox_extents_m"], np.ptp(obj.vertices_local_m, axis=0))
        np.testing.assert_allclose(observed["pose_world"], obj.pose_world.to_tuple())
        self.assertEqual(len(result["fixtures"]), len(spec.fixtures))
        self.assertEqual(result["extraction_aabb_m"], to_json_dict(spec)["extraction_aabb_m"])
        self.assertNotIn("private_episode", json.dumps(result))
        self.assertEqual([c.args[0]["op"] for c in endpoint.call.call_args_list],
                         ["start_episode", "gateway_op", "gateway_op", "finish_interactive"])
        self.assertEqual(endpoint.call.call_args_list[0].args[0]["track"], "G1")
        lease.__exit__.assert_called_once()
        self.assertEqual(dev.scene_inspector(include_pc0=False), result)
        dev.router.lease_endpoint.assert_called_once()
        cache = dev.output / "scenes" / case.hand / str(case.seed) / "settled_g1.json"
        self.assertNotIn("private_episode", cache.read_text())
        endpoint.call.side_effect = [start, reply(spec), dict(ok=True)]
        self.assertEqual(dev.describe_case(seed=2)["budget"], to_json_dict(spec.budget))
        self.assertEqual(endpoint.call.call_args.args[0]["op"], "finish_interactive")
        self.assertEqual(lease.__exit__.call_count, 2)
        with patch("cap_runtime.wiring.source_revision", return_value="changed"):
            endpoint.call.side_effect = [start, reply(spec), reply(frame), dict(ok=True)]
            self.assertEqual(dev.scene_inspector(include_pc0=False), result)
            self.assertEqual(lease.__exit__.call_count, 3)
        cache.unlink()
        endpoint.call.side_effect = [start, reply(spec), TimeoutError("private"), dict(ok=True)]
        with self.assertRaises(TimeoutError):
            dev.scene_inspector(include_pc0=False)
        self.assertEqual(endpoint.call.call_args.args[0]["op"], "finish_interactive")
        self.assertEqual(lease.__exit__.call_count, 4)
        self.assertFalse(cache.exists())
        with self.assertRaises(ValueError):
            dev.scene_inspector(seed=3, include_pc0=False)
        self.assertEqual(dev.router.lease_endpoint.call_count, 4)

    def test_router_deadlines_cover_slow_resets_and_close_lease_on_failure(self):
        from cap_sandbox_train import TrackProjector, wiring

        root = Path(self.enterContext(TemporaryDirectory()))
        fixture = Case("T7", "xhand", "cpu", 1, 3, False, True)
        scene = TrainCompiler(fixture).compile_episode(TaskId.T7, "tier0", 1, TRACK, CODING)
        projector = TrackProjector()
        spec = projector.bind_episode(scene, 1)
        frame = projector.project(scene, DeterministicCpuSimBackend().cold_reset(scene), 0, scene.budget)
        case = replace(fixture, fixture=False, engine="isaac")
        dev = Development(case, [1], root, self.fail, root / "out", router_socket=root / "router")
        self.addCleanup(dev.close)
        operations = []
        failed = False

        def delayed_rpc(path, req, timeout_s):
            op = req["op"]
            if op == "lease_call":
                op = req["payload"]["op"]
            operations.append(op)
            if op == "status":
                self.assertEqual(timeout_s, 2.)
                return dict(ok=True)
            if op == "lease_open":
                self.assertLess(req["wait_ms"] / 1000., timeout_s)
                self.assertGreater(req["lease_s"], req["timeout_s"])
                return dict(ok=True, backend_id="fixture", lease_id="id", lease_token="test")
            if op == "start_episode":
                if min(req["timeout_s"], timeout_s) <= 8.42:
                    raise TimeoutError
                self.assertLess(req["timeout_s"], timeout_s)
                if failed:
                    raise TimeoutError
                return dict(ok=True, episode_id="ep")
            if op == "gateway_op":
                data = spec if req["payload"]["request"]["op"] == "describe_task" else frame
                return dict(ok=True, reply=dict(ok=True, result=to_json_dict(data)))
            return dict(ok=True)

        with patch.object(wiring.rpc_pool, "unix_rpc", side_effect=delayed_rpc):
            dev.runtime_status()
            self.assertEqual(dev.describe_case()["budget"]["max_wall_s"], 240.)
            self.assertEqual(operations[-2:], ["finish_interactive", "lease_close"])
            preview = dict(pose_stage="control_host_catalog_bbox_preview")
            import cap_lab_bundle
            result = cap_lab_bundle.router_scene_preview(case, preview, dev.router, root, "fixture")
            self.assertEqual(result["pose_stage"], "settled_g1_reset")
            self.assertEqual(operations[-2:], ["finish_interactive", "lease_close"])
            failed = True
            with self.assertRaises(TimeoutError):
                dev.describe_case()
            self.assertEqual(operations[-2:], ["start_episode", "lease_close"])

    def test_shelf_inspector_keeps_adjusted_home_and_never_hydrates_another_hand(self):
        from cap_lab_bundle import _hydrate_from_runs

        root = Path(self.enterContext(TemporaryDirectory()))
        case = Case("T7", "xhand", "cpu", 1, 3, False, True)
        scene = TrainCompiler(case).compile_episode(TaskId.T7, case.partition, 1, TRACK, CODING)
        preview = inspect_dev_scene(case, include_pc0=False)
        rig = SimpleNamespace(embodiments=scene.embodiments, homes=scene.initial_robot_q)
        adjusted = [rig.homes[0][0] + .12, *rig.homes[0][1:]]
        preview["embodiments"][0]["home_q"] = adjusted
        dev = Development(case, [1], root, self.fail, root / "out")
        self.addCleanup(dev.close)
        with patch.dict(os.environ, AG_ROBOTS_ROOT=str(root)), patch("cap_sandbox_train._installation", return_value=rig), \
                patch("cap_lab_bundle.inspect_dev_scene", return_value=preview):
            self.assertEqual(dev.scene_inspector(include_pc0=False)["embodiments"][0]["home_q"], adjusted)
        other = replace(case, hand="shadow")
        with patch.object(Path, "read_text", side_effect=AssertionError("wrong hand read")):
            self.assertIsNone(_hydrate_from_runs(case, {"r1": (None, None, None, None, root / "trace", other)}))

    def test_top_margins_rank_gates_before_advisories_and_label_only_advisories(self):
        checks = [dict(check=f"advice{i}", advisory=True, passed=False, signed_margin=-.001 * i)
                  for i in range(4, 0, -1)]
        checks.extend([dict(check="pass", passed=True, signed_margin=.01),
                       dict(check="fail", advisory=False, passed=False, signed_margin=-.1)])
        with TemporaryDirectory() as folder:
            summary = write_dev_bundle(Path(folder), run_id="run", meta={}, metrics={}, diagnostics={},
                                       verdict_explain=dict(checks=checks), trace={})
        rows = summary["top_margins"]
        self.assertEqual([r["check"] for r in rows], ["fail", "pass", "advice1", "advice2"])
        for row in rows[:2]:
            self.assertNotIn("advisory", row)
        for row in rows[2:]:
            self.assertIs(row["advisory"], True)

    def test_debug_opt_in_once_clipping_and_shared_file_limits(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ):
            path = Path(directory) / "debug.jsonl"
            os.environ.pop("DG_DEV_DEBUG_LOG", None)
            disabled = PolicyClient(None)
            os.environ["DG_DEV_DEBUG_LOG"] = str(path)
            disabled.log_debug("unused")
            disabled.debug_candidate("unused", False)
            self.assertFalse(path.exists())
            client = PolicyClient(None)
            client.log_debug("x" * 200, nested=["y" * 200, float("inf"), float("nan")])
            client.debug_candidate("ik", False, "joint", {"limit": -.01}, 2)
            for _ in range(520):
                client.log_debug("x")
            PolicyClient(None).log_debug("extra")
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual(len(rows), 512)
            self.assertEqual(rows[0], dict(event="x" * 120, nested=["y" * 120, None, None]))
            self.assertEqual(summarize_plan_funnel(rows)["closest_rejected"][0]["candidate"], 2)
            path.unlink()
            for _ in range(512):
                client.log_debug("x" * 120, value="y" * 120)
            self.assertLessEqual(path.stat().st_size, 65536)

    def test_funnel_ranks_worst_constraint_for_each_candidate(self):
        rows = [dict(event="candidate", phase="ik", candidate=i, reason="reach", accepted=i == 0,
                     margins=dict(x=-i, y=1)) for i in range(8)]
        result = summarize_plan_funnel(rows + [dict(event="other")])
        self.assertEqual(result["phases"]["ik"], dict(generated=8, accepted=1, rejected_by_reason={"reach": 7}))
        self.assertEqual([r["candidate"] for r in result["closest_rejected"]], [1, 2, 3, 4, 5])

    def test_trace_world_palm_and_nearest_tip_follow_moving_targets(self):
        zero = (0., 0., 0.)
        emb = EmbodimentPublicSpec(
            "rig", "single", Pose7D((1., 0., 0.), (1., 0., 0., 0.)), ("slide",), ((0., 1.),),
            "palm", ("tip",), 1, 0,
            (KinematicJointSpec("slide", "base", "palm", "prismatic", zero, zero, (1., 0., 0.)),
             KinematicJointSpec("mount", "palm", "tip", "fixed", (.1, 0., 0.), zero)))
        poses = np.zeros((2, 2, 7))
        poses[:, :, 0] = [[1.1, 1.3], [1.6, 1.2]]
        with TemporaryDirectory() as folder:
            for key, rigs, q in (("embodiments", [emb], [[0.], [.5]]),
                                 ("public_rigs", [to_json_dict(emb)], [[[0.]], [[.5]]])):
                trace = {key: rigs, "q": q, "object_poses": poses, "target_indices": [1]}
                write_dev_bundle(Path(folder), run_id="run", meta={}, metrics={}, diagnostics={},
                                 verdict_explain={}, trace=trace)
                result = read_trace_slice(Path(folder), fields=["palm_pos_m", "tip_to_target_m", "tip_dist_m"])
                self.assertEqual(result["unavailable"], [])
                for row, x, gap in zip(result["rows"], [1., 1.5], [.2, .4], strict=True):
                    self.assertEqual(row["palm_pos_m"], [x, 0., 0.])
                    self.assertAlmostEqual(row["tip_dist_m"], gap)
                    self.assertEqual(row["tip_to_target_m"], row["tip_dist_m"])

    def test_dev_rpc_telemetry_and_oriented_gap_roundtrip(self):
        from isaac_rpc_bridge import _pack_sealed_trace, _pack_trace
        from cap_visual_debug import _closest_gap, _frame, _rigs

        zero = (0., 0., 0.)
        emb = EmbodimentPublicSpec(
            "generic", "single", Pose7D(zero, (1., 0., 0., 0.)), ("slide",), ((0., 1.),),
            "palm", ("a", "b"), 1, 0,
            (KinematicJointSpec("slide", "base", "palm", "prismatic", zero, zero, (1., 0., 0.)),
             KinematicJointSpec("first", "palm", "a", "fixed", (.1, 0., 0.), zero),
             KinematicJointSpec("other", "palm", "b", "fixed", (-.1, 0., 0.), zero)))
        summary = embodiment_morphology_summary(emb)
        self.assertEqual(summary["palm_normal_home"], [0., 0., 1.])
        self.assertEqual(summary["thumb_opposition_axis"], [-1., 0., 0.])
        self.assertAlmostEqual(summary["max_aperture_m"], .2)
        scene = SimpleNamespace(task_metadata={}, embodiments=[emb],
                                objects=[dict(role="target", bbox_extents_m=(.2, .04, .1))])
        case = Case("T3", "xhand", "cpu", 0, 3, False, True)
        poses = np.array([[[.18, 0., 0., 2**-.5, 0., 0., 2**-.5]], [[.18, 0., 0., 1., 0., 0., 0.]]])
        record = SimpleNamespace(q=np.zeros((2, 1, 1)), object_poses=poses, table_height_m=0., hz=120,
                                 commanded_q=[[.1], [.2]], hand_upward_force_n=[0., 2.], fixture_contact_n=[0., 3.],
                                 external_support_n=[4., 0.], task_metadata=dict(hand_net_force_n=[[1.], [2.]]),
                                 contact_targets=[(), (0, 1)])
        fields = ["q_cmd", "hand_upward_force_n", "hand_net_force_n", "fixture_contact_n",
                  "external_support_n", "contact_targets"]
        validation = _pack_trace(replace(case, validation=True), scene, record, {}, "x")
        self.assertFalse(set(validation).intersection(fields))
        scene.objects[0]["vertices_local_m"] = [(1., 2., 3.)] * 4097
        trace = _pack_trace(case, scene, record, {}, "x")
        vertices = trace["objects_meta"][0]["vertices_local_m"]
        self.assertLessEqual(len(vertices), 2048)
        self.assertEqual(vertices[0], [1., 2., 3.])
        scene.track = TRACK
        for private in (_pack_trace(replace(case, validation=True), scene, record, {}, "x"),
                        _pack_sealed_trace(case, scene, record, {}, "x")):
            self.assertNotIn("vertices_local_m", private["objects_meta"][0])
        scene.track = "PC0"
        self.assertNotIn("vertices_local_m", _pack_trace(case, scene, record, {}, "x")["objects_meta"][0])
        scene.objects[0].pop("vertices_local_m")
        trace = _pack_trace(case, scene, record, {}, "x")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            summary = write_dev_bundle(root, run_id="x", meta={}, metrics={}, diagnostics={},
                                       verdict_explain={}, trace=trace)
            result = read_trace_slice(root, fields=fields + ["tip_to_target_center_m", "tip_to_surface_gap_m"])
            self.assertEqual(summary["distance_definitions"], result["distance_definitions"])
            self.assertFalse(result["unavailable"])
            self.assertEqual(result["rows"][1]["contact_targets"], 2)
            self.assertEqual(result["rows"][1]["hand_net_force_n"], [2.])
            for tick, gap in enumerate((.06, 0.)):
                row = result["rows"][tick]
                self.assertAlmostEqual(row["tip_to_target_center_m"], .08)
                self.assertAlmostEqual(row["tip_to_surface_gap_m"], gap)
                frame = _frame(trace, record.q, poses, 0, tick, _rigs(trace))
                self.assertAlmostEqual(_closest_gap(trace, poses, frame, [0])[0], row["tip_to_surface_gap_m"])

    def test_target_fixture_support_is_distinct_from_panel_contact_and_hand_force(self):
        from cap_lab_bundle import _array, _contact_curves
        from isaac_rpc_bridge import _dev_telemetry

        names = ("/World/Table", "/World/Fixture/panel", "/World/TargetSupport/fixture", "unlabelled")
        forces = np.zeros((1, 4, 3))
        forces[0, :, 2] = [1., 10., 3., 2.]
        record = SimpleNamespace(link_names=names, link_forces_n=forces)
        curves = _contact_curves(record, {}, 1)
        telemetry = _dev_telemetry(record)
        for curve, channel, expected in (("external_support", "external_support_n", 4.),
                                         ("fixture", "fixture_contact_n", 10.),
                                         ("contact", "hand_upward_force_n", 2.)):
            self.assertEqual(curves[curve].item(), expected)
            self.assertEqual(_array(telemetry[channel]).item(), expected)

    def test_rpc_command_history_and_invalid_forces(self):
        from isaac_rpc_bridge import _dev_telemetry
        from cap_lab_bundle import _array

        record = SimpleNamespace(q=np.zeros((2, 1, 1)), hz=10., hand_upward_force_n=[np.nan],
                                 fixture_contact_n=[], actions_applied=[dict(action_id="a", duration_s=.1,
                                                                             targets_rad=[[.25]])])
        data = _dev_telemetry(record)
        self.assertNotIn("hand_upward_force_n", data)
        self.assertNotIn("fixture_contact_n", data)
        np.testing.assert_allclose(_array(data["q_cmd"]), [[[0.]], [[.25]]])

    def test_hold_crossing_and_motion_filter(self):
        poses = np.zeros((8, 1, 7))
        poses[2:, 0, 2] = .15
        poses[6, 0, 2] = .09
        trace = dict(hz=10, hold_s=.2, object_poses=poses, robot_arm_dofs=[1],
                     q=np.array([[0.], [.2], [.2], [.2], [.2], [.2], [.2], [.2]]))
        verdict = explain_verdict(task="T3", metrics={"failures": ["lost_lift"]}, trace=trace)
        self.assertEqual(verdict["lift_crossing_tick"], 2)
        self.assertEqual(verdict["hold_window_ticks"], [5, 7])
        rows = {r["quantity"]: r for r in verdict["checks"]}
        self.assertEqual(rows["min_lift_m"]["worst_tick"], 6)
        self.assertAlmostEqual(rows["min_lift_m"]["signed_margin"], -.010)
        self.assertTrue(rows["max_meas_arm_vel_rad_s"]["passed"])
        self.assertFalse(rows["max_meas_arm_vel_peak_rad_s"]["passed"])
        self.assertEqual(rows["max_arm_contact_n"]["source"], "unavailable")
        self.assertIsNone(rows["max_arm_contact_n"]["actual"])
        json.dumps(verdict, allow_nan=False)

    def test_robot_force_explanation_separates_reference_peaks_and_median_gate(self):
        net = np.zeros((12, 2))
        net[0, 0] = 200.
        net[1, 1] = 200.
        arm = np.zeros(12)
        arm[5:10] = 120.
        trace = dict(hand_net_force_n=net, arm_contact_n=arm, hand_scalar_force_n=net + 150.)
        rows = _checks(task="T6", trace=trace, metrics=dict(steps=11, failures=["excessive_robot_force"]))
        gate = rows["max_robot_force_n"]
        self.assertEqual(gate["check"], "excessive_robot_force")
        self.assertEqual((gate["actual"], gate["required_max"], gate["worst_tick"]), (120., 100., 7))
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["advisory"])
        self.assertTrue(rows["max_hand_impact_peak_n"]["advisory"])
        self.assertTrue(rows["max_arm_contact_n"]["advisory"])
        rows = _checks(task="T1", metrics=dict(sustained_robot_force_n=50., peak_robot_force_n=200.))
        self.assertTrue(rows["max_robot_force_n"]["passed"])
        self.assertEqual(rows["max_robot_force_n"]["actual"], 50.)

    def test_extra_pick_explanation_uses_one_objects_minimum_hold_rise(self):
        poses = np.zeros((6, 3, 7))
        poses[1:, 0, 2] = .2
        poses[1:4, 1, 2] = .3
        poses[4:, 2, 2] = .3
        trace = dict(object_poses=poses, objects_meta=[dict(role=role) for role in ("target", "forbidden", "other")])
        rows = _checks(task="T3", trace=trace, metrics=dict(hold_frames=3))
        self.assertTrue(rows["max_forbidden_displacement_m"]["advisory"])
        self.assertTrue(rows["other_lift_m"]["passed"])
        poses[4:, 1, 2] = .15
        rows = _checks(task="T4", trace=trace, metrics=dict(hold_frames=3))
        self.assertFalse(rows["other_lift_m"]["passed"])
        self.assertEqual(rows["other_lift_m"]["actual"], .15)

    def test_contact_explanations_tolerate_flicker_and_reject_sustained_gaps(self):
        forces = np.zeros((121, 3, 3))
        forces[:, :2, 2] = 1.
        forces[12:16, 0, 2] = 0.
        forces[12, 2, 2] = 1.
        record = SimpleNamespace(link_forces_n=forces, link_names=("left_hand", "right_hand", "table"))
        metrics = dict(steps=120, hold_frames=121)
        rows = _checks(task="T6", record=record, metrics=metrics)
        self.assertTrue(rows["left_contact_n"]["passed"])
        self.assertTrue(rows["external_support_n"]["passed"])
        forces[16, 0, 2] = 0.
        forces[14, 2, 2] = 1.
        rows = _checks(task="T6", record=record, metrics=metrics)
        self.assertFalse(rows["left_contact_n"]["passed"])
        self.assertFalse(rows["external_support_n"]["passed"])
        self.assertEqual(rows["external_support_n"]["worst_tick"], 14)

    def test_chain_explanation_counts_gaps_across_all_targets(self):
        direct = np.ones((121, 3))
        direct[0:3, 0] = 0.
        direct[3:5, 1] = 0.
        trace = dict(target_indices=[0, 1, 2], t5_body_hand_contact_n=direct, t5_pair_contact_n=np.zeros((121, 3, 3)))
        rows = _checks(task="T5", trace=trace, metrics=dict(steps=120, hold_frames=121))
        self.assertTrue(rows["target_0_support"]["passed"])
        self.assertTrue(rows["target_1_support"]["passed"])
        self.assertFalse(rows["support_chain_n"]["passed"])

    def test_extraction_share_and_support(self):
        rows = _checks(task="T7", metrics=dict(lowest_target_z_m=.201), diagnostics=dict(extraction_min_z_m=.215))
        self.assertAlmostEqual(rows["lowest_target_z_m"]["signed_margin"], -.014)
        rows = _checks(task="T6", metrics=dict(min_left_share=.22, max_left_share=.80))
        self.assertAlmostEqual(rows["left_share"]["signed_margin"], -.05)
        poses = np.zeros((4, 3, 7))
        poses[1:, :, 2] = [.09, .11, .12]
        pairs = np.zeros((3, 3, 3))
        pairs[:, 1, 2] = .04
        record = SimpleNamespace(object_poses=poses, target_indices=(0, 1, 2), hz=2, hold_s=1,
                                 task_metadata=dict(t5_body_hand_contact_n=[[.02, .1, 0]] * 3, t5_pair_contact_n=pairs))
        rows = _checks(task="T5", metrics={}, record=record)
        self.assertEqual(rows["target_0_lift"]["units"], "m")
        self.assertAlmostEqual(rows["target_0_lift"]["signed_margin"], -.01)
        self.assertAlmostEqual(rows["target_2_support"]["signed_margin"], .03)

    def test_bundle_roundtrip_bounds_and_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "bundle"
            args = dict(run_id="episode", metrics=dict(success=False, failures=["no_lift"], steps=299),
                        diagnostics=dict(failure_stage="lift"), verdict_explain={"checks": []})
            with self.assertRaises(ValueError):
                write_dev_bundle(root, meta={"validation": True}, **args)
            self.assertFalse(root.exists())
            q = np.arange(600, dtype="<f4").reshape(300, 2)
            trace = dict(q=dict(shape=q.shape, f32_b64=base64.b64encode(q).decode()), q_cmd=q,
                         object_poses=np.zeros((300, 1, 7)), hand_net_force_n=q)
            summary = write_dev_bundle(root, meta={"validation": False}, trace=trace, policy_debug=[dict(event="x")],
                                       artifacts={str(i): "a" * 100 for i in range(100)}, **args)
            self.assertLessEqual(len(json.dumps(summary)), 1800)
            self.assertFalse(Path(summary["bundle_dir"]).is_absolute())
            self.assertEqual(len(read_trace_slice(root, max_rows=999)["rows"]), 128)
            result = read_trace_slice(root, fields=["q", "q_cmd", "hand_net_force_n"], tick_range=[1, 8], stride=3)
            self.assertEqual(result["ticks"], [1, 4, 7])
            self.assertEqual(result["rows"][1]["q"], q[4].tolist())
            details = read_trace_slice(root, fields=["diagnostics", "policy_debug", "verdict_explain"])
            self.assertEqual(details["policy_debug"], [dict(event="x")])
            self.assertEqual(details["diagnostics"]["failure_stage"], "lift")
            with self.assertRaises(ValueError):
                read_trace_slice(root, ticks=[-1])

    def test_tier0_reset_and_native_pc0(self):
        case = Case("T7", "xhand", "cpu", 2, 3, False, True)
        with self.assertRaises(ValueError):
            inspect_dev_scene(replace(case, validation=True))
        with TemporaryDirectory() as directory:
            result = inspect_dev_scene(case, out_dir=Path(directory))
            self.assertTrue(result["fixtures"])
            self.assertNotIn("asset_id", json.dumps(result))
            pc = result["pc0"]
            self.assertEqual(pc["camera_id"], "dev_overhead")
            with np.load(pc["npz_path"], allow_pickle=False) as archive:
                for field, count in (("target_xyz", "target_points_n"), ("environment_xyz", "env_points_n")):
                    self.assertGreater(pc[count], 0)
                    self.assertEqual(archive[field].shape, (pc[count], 3))
                    self.assertEqual(archive[field].dtype, np.dtype("<f4"))
            self.assertEqual(result["objects"], inspect_dev_scene(case, include_pc0=False)["objects"])

    def test_catalog_preview_uses_installed_robot_without_publishing_missing_pc0(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        fixture = Case("T2", "xhand", "cpu", 0, 3, False, True)
        self.enterContext(patch.dict(os.environ, AG_ROBOTS_ROOT="", DG_BROAD_TRAIN_DERIVED="0", AG_ASSET_ALLOWED_ROOT=""))
        scene = TrainCompiler(fixture).compile_episode(TaskId.T2, "tier0", 0, TRACK, CODING)
        robot = replace(scene.embodiments[0], palm_link="installed_palm")
        rig = SimpleNamespace(embodiments=(robot,), homes=scene.initial_robot_q, digests=scene.embodiment_urdf_sha256s)
        asset = AssetEntry("remote", group_id="g0", split_name="train", bbox_extents_m=(.03, .04, .05),
                           metadata=dict(urdf_root=str(root), urdf_relpath="remote.urdf"))
        case = Case("T2", "shadow", "isaac", 0, 3, False)
        dev = Development(case, [0], root, self.fail, root / "out")
        self.addCleanup(dev.close)
        self.enterContext(patch("cap_sandbox_train.pool", return_value=(asset,)))
        self.enterContext(patch("cap_sandbox_train.load_urdf_collision_geometry", side_effect=FileNotFoundError))
        self.enterContext(patch("cap_lab_bundle._pc0_sensor", side_effect=ModuleNotFoundError(name="embreex")))
        with patch.dict(os.environ, AG_ROBOTS_ROOT=str(root)), patch("cap_sandbox_train._installation", return_value=rig):
            preview = inspect_dev_scene(case, include_pc0=False)
            self.assertEqual(preview["embodiments"][0]["palm_link"], robot.palm_link)
            self.assertNotIn("pc0", preview)
            result = dev.scene_inspector()
        self.assertEqual(result["pose_stage"], "control_host_catalog_bbox_preview")
        self.assertIn("dev_env_observe", result["pose_stage_note"])
        self.assertEqual(result["objects"][0]["vertex_count"], 8)
        self.assertEqual(tuple(result["objects"][0]["bbox_extents_m"]), asset.bbox_extents_m)
        self.assertNotIn("asset_id", json.dumps(result))
        self.assertEqual(result["pc0"], dict(available=False, reason=(
            "embreex unavailable on control host; use G1 vertices_local_m via dev_env_observe or dev_replay")))
        self.assertNotIn("pc0_path", result)
        self.assertEqual(dev.scene_inspector()["pc0"], result["pc0"])

    def test_missing_pc0_dependency_preserves_normal_reset_scene(self):
        case = Case("T3", "xhand", "cpu", 0, 3, False, True)
        with patch("cap_lab_bundle._pc0_sensor", side_effect=ModuleNotFoundError(name="embreex")):
            result = inspect_dev_scene(case)
        self.assertFalse(result["pc0"]["available"])
        self.assertEqual(result["pose_stage"], "pre_settle_cpu_reset")
        with patch("cap_sandbox_train.compiler_for", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                inspect_dev_scene(case)

    def test_real_cpu_empty_hold_record(self):
        case = Case("T3", "xhand", "cpu", 0, 3, False, True)
        scene = TrainCompiler(case).compile_episode(TaskId.T3, case.partition, case.seed, TRACK, CODING)
        backend = DeterministicCpuSimBackend()
        backend.cold_reset(scene)
        record = backend.export_record(scene, (), (), "completed")
        result = explain_verdict(task="T3", metrics={}, scene=scene, record=record)
        self.assertEqual(result["failures"], ["empty_hold"])
        self.assertEqual(result["checks"][0]["signed_margin"], -120)
        json.dumps(result, allow_nan=False)

    def test_force_worst_tick_and_geometric_provenance(self):
        forces = np.zeros((5, 2, 3))
        forces[:, :, 2] = 2
        forces[4, 1, 2] = 8
        record = SimpleNamespace(link_forces_n=forces, link_names=("right_palm", "left_palm"))
        rows = _checks(task="T6", record=record, metrics=dict(steps=4, hold_frames=3))
        self.assertEqual(rows["left_share"]["worst_tick"], 4)
        self.assertAlmostEqual(rows["left_share"]["signed_margin"], -.05)
        poses = np.zeros((5, 1, 7))
        poses[:, 0, 3] = 1
        poses[2:, 0, 2] = [.25, .22, .25]
        trace = dict(object_poses=poses, extraction_min_z_m=.215,
                     objects_meta=[dict(role="target", bbox_extents_m=[.04] * 3)])
        rows = _checks(task="T7", trace=trace, metrics=dict(hold_frames=3))
        self.assertEqual(rows["lowest_target_z_m"]["source"], "geometric_estimate")
        self.assertEqual(rows["lowest_target_z_m"]["worst_tick"], 3)
        self.assertAlmostEqual(rows["lowest_target_z_m"]["signed_margin"], -.015)

    def test_si_thresholds_and_penetration_tick_sources(self):
        metrics = dict(min_lift_m=.125, min_clearance_m=.095, max_penetration_m=.003,
                       max_penetration_tick=8, reset_drift_m=.004)
        for diagnostics, tick in (({}, 8), (dict(max_penetration_tick=0), 0)):
            rows = _checks(task="T3", metrics=metrics, diagnostics=diagnostics)
            for name in ("min_lift_m", "min_clearance_m", "max_penetration_m", "reset_drift_m"):
                self.assertEqual((rows[name]["units"], rows[name]["actual"]), ("m", metrics[name]))
            self.assertEqual(rows["min_lift_m"]["required_min"], .1)
            self.assertEqual(rows["max_penetration_m"]["required_max"], .002)
            self.assertEqual(rows["max_penetration_m"]["worst_tick"], tick)
        metrics.pop("max_penetration_tick")
        for trace in (dict(max_penetration_tick=0), dict(metadata=dict(max_penetration_tick=0))):
            rows = _checks(task="T3", metrics=metrics, trace=trace)
            self.assertEqual(rows["max_penetration_m"]["worst_tick"], 0)

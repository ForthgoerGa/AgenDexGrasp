import json
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import isaac_rpc_bridge as bridge
from cap_interactive_env import EnvError, InteractiveEnvManager, _summary
from cap_sandbox_train import Case
from dg_contracts import BoundaryViolationError, StaleObservationError
from dg_sim import DeterministicCpuSimBackend


class InteractiveEnvTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.case = Case("T5", "xhand", "cpu", 0, 3, False, fixture=True)
        self.manager = self.make_manager()

    def make_manager(self, case=None, **options):
        manager = InteractiveEnvManager(case or self.case, [0, 1], ["xhand"], self.out, **options)
        self.addCleanup(manager.close_all)
        return manager

    def events(self):
        return [json.loads(line) for line in self.manager.trace_log_path.read_text().splitlines()]

    def test_lifecycle_records_every_tick_and_preserves_pre_reset_trace(self):
        manager = self.manager
        opened = manager.open_env(seed=0, hand="xhand")
        env_id = opened["env_id"]
        self.assertEqual((opened["engine"], opened["track"], opened["lease_s"]), ("cpu", "G1", 90.))
        obs = manager.observe_env(env_id)
        self.assertEqual(obs["obs_seq"], 0)
        self.assertEqual(obs["trace_snapshot"]["tick"], 0)
        self.assertTrue(obs["observation"]["oracle_forces"]["hand_net_force_n"])
        self.assertNotIn("asset_id", json.dumps(obs))
        self.assertTrue(obs["observation"]["objects"][0]["handle_id"].startswith("obj_"))
        q = obs["observation"]["positions_rad"]
        hz = opened["spec_summary"]["control_hz"]
        step = manager.step_env(env_id, targets_rad=[q], duration_s=4 / hz, expected_obs_seq=0)
        self.assertTrue(step["receipt"]["accepted"])
        self.assertFalse(step["done"])
        self.assertEqual((step["obs_seq"], step["total_steps"]), (1, 4))
        live = manager.current_trace(env_id)
        self.assertEqual(live["q"]["shape"][0], 5)
        self.assertEqual(live["object_poses"]["shape"][0], 5)
        reset = manager.reset_env(env_id)
        self.assertEqual((reset["env_id"], reset["obs_seq"]), (env_id, 0))
        self.assertEqual(reset["observation"], opened["observation"])
        manager.step_env(env_id, targets_rad=[q, q], duration_s=2 / hz,
                         robot_ids=opened["spec_summary"]["robot_ids"])
        closed = manager.close_env(env_id)
        self.assertTrue(closed["closed"])
        self.assertEqual(closed["total_steps"], 2)
        trace = json.loads(Path(closed["trace_path"]).read_text())
        self.assertEqual(trace["metrics"], closed["summary"])
        self.assertEqual(trace["metrics"]["steps"], 2)
        self.assertEqual(trace["q"]["shape"][0], 3)
        self.assertTrue({"objects_meta", "embodiments", "confined_fixtures", "table_height_m", "hz",
                         "public_rigs", "object_poses"} <= trace.keys())
        events = self.events()
        self.assertEqual([e["action"] for e in events], ["open", "observe", "step", "observe", "reset", "step", "close"])
        self.assertEqual([e["obs_seq"] for e in events], [0, 0, 1, 1, 0, 1, 1])
        self.assertEqual(events[2]["chunk_steps"], 4)
        self.assertEqual(events[2]["duration_s"], 4 / hz)
        self.assertEqual(json.loads(Path(events[4]["trace_path"]).read_text())["q"], live["q"])
        for event in events:
            self.assertTrue({"timestamp_unix", "env_id", "action", "seed", "hand", "engine", "obs_seq",
                             "wall_s", "chunk_steps", "duration_s", "ok", "error"} <= event.keys())
            self.assertTrue(event["ok"])
            self.assertIsNone(event["error"])
            self.assertEqual(event["env_id"], env_id)

    def test_invalid_actions_do_not_advance_simulator_and_are_logged(self):
        opened = self.manager.open_env(seed=0, hand="xhand")
        env_id = opened["env_id"]
        q = opened["observation"]["positions_rad"]
        with self.assertRaises(StaleObservationError):
            self.manager.step_env(env_id, targets_rad=[q], duration_s=.1, expected_obs_seq=1)
        with self.assertRaises(BoundaryViolationError):
            self.manager.step_env(env_id, targets_rad=[q], duration_s=.1, robot_ids=["wrong"])
        with self.assertRaises(ValueError):
            self.manager.step_env(env_id, targets_rad=[q], duration_s=float("nan"))
        for event in self.events()[1:]:
            self.assertFalse(event["ok"])
            self.assertTrue(event["error"])
            self.assertEqual(event["chunk_steps"], 0)
        self.assertEqual(self.manager.observe_env(env_id)["trace_snapshot"]["tick"], 0)

    def test_train_allowlist_and_finite_lease_enforced_before_acquisition(self):
        with self.assertRaises(ValueError):
            self.make_manager(replace(self.case, validation=True))
        for seed, hand in ((2, "xhand"), (False, "xhand"), (0, "shadow")):
            with self.assertRaises(ValueError):
                self.manager.open_env(seed=seed, hand=hand)
        for lease in ("invalid", None, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.manager.open_env(seed=0, hand="xhand", lease_s=lease)
        self.assertEqual(len(self.events()), 8)
        self.assertFalse(any(e["ok"] for e in self.events()))
        opened = self.manager.open_env(seed=1, hand="xhand", lease_s=400.)
        self.assertEqual(opened["lease_s"], 120.)
        self.assertEqual(opened["requested_lease_s"], 400.)
        self.assertEqual(opened["effective_lease_s"], 120.)
        self.assertTrue(opened["lease_clamped"])
        second = self.manager.open_env(seed=0, hand="xhand", lease_s=0.)
        self.assertEqual(second["effective_lease_s"], 10.)
        self.assertTrue(second["lease_clamped"])
        with self.assertRaisesRegex(EnvError, "dev_env_close") as error:
            self.manager.open_env(seed=0, hand="xhand")
        self.assertEqual(error.exception.payload["active_env_ids"], [opened["env_id"], second["env_id"]])
        with self.assertRaises(EnvError):
            self.manager.observe_env()
        self.manager.close_env(opened["env_id"])
        self.assertEqual(self.manager.observe_env()["env_id"], second["env_id"])
        self.assertEqual(self.manager.reset_env()["requested_lease_s"], 0.)
        self.assertEqual(self.manager.close_env()["env_id"], second["env_id"])
        self.manager.close_all()
        self.manager.close_all()
        self.assertEqual(self.events()[-1]["action"], "close")

    def test_only_g1_exposes_vertices_mass_and_velocity(self):
        obj = dict(handle_id="obj", role="target", pose_world={}, bbox_extents_m=[.05] * 3,
                   vertices_local_m=[[.025] * 3])
        frame = dict(robot_joints=[], sim_time_s=0, objects=[obj], sensors=[])
        for track in ("REAL", "PC0"):
            summary = _summary(dict(frame, track=track), None, None)
            self.assertNotIn("vertices_local_m", summary["objects"][0])
            self.assertNotIn("oracle_forces", summary)
        physics = dict(mass_kg=dict(obj=.1), linear_velocity_m_s=dict(obj=[0., 0., .1]))
        summary = _summary(dict(frame, track="G1", sensors=[dict(physics, camera_id="g1_physics")]), None, None)
        self.assertEqual(summary["objects"], [obj])
        self.assertEqual(summary["oracle_forces"], physics)

    def test_suspended_remote_lease_renews_and_stops_with_ping_fallback(self):
        host, port = self.start_server()
        manager = self.make_manager(endpoint_resolver=lambda hand: (f"{host}:{port}", self.host.token))
        opened = manager.open_env(seed=0, hand="xhand")
        env = manager._active[opened["env_id"]]
        before = self.host._active["timer"]
        with manager.suspend_expiry():
            self.assertIsNot(self.host._active["timer"], before)
            with manager.suspend_expiry():
                self.assertTrue(manager._thread.is_alive())
        self.assertFalse(manager._thread.is_alive())

        def keepalive(op, **params):
            self.assertFalse(manager._lock._is_owned())
            if op == "extend_lease":
                raise RuntimeError("unknown op")
            return {}

        with patch.object(env, "call", side_effect=keepalive) as call:
            with manager.suspend_expiry():
                pass
        self.assertEqual([c.args[0] for c in call.call_args_list], ["extend_lease", "ping"] * 2)

    def test_pc0_reports_anonymous_reset_cloud_only(self):
        opened = self.manager.open_env(seed=0, hand="xhand", track="PC0")
        obs = opened["observation"]
        self.assertEqual(obs["objects"], [])
        self.assertNotIn("oracle_forces", obs)
        self.assertGreater(obs["point_cloud"]["environment_points"], 0)
        self.assertEqual(obs["point_cloud"]["camera_id"], "dev_overhead_bbox")
        step = self.manager.step_env(opened["env_id"], targets_rad=[obs["positions_rad"]], duration_s=.01)
        self.assertIsNone(step["observation"]["point_cloud"])

    def start_server(self):
        self.host = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", self.out / "rpc", "test-token")
        server = self.enterContext(bridge._BridgeTCPServer(("127.0.0.1", 0), self.host))
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2.)
        self.addCleanup(server.shutdown)
        return server.server_address

    def test_server_rejects_validation_even_with_cached_request_id_and_reclaims_idle_connection(self):
        address = self.start_server()
        self.host._cache_put("old", {"ok": True})
        with bridge._RpcConnection(*address, self.host.token, 2.) as conn:
            request = dict(op="start_episode", interactive=True, lease_s=.1, request_id="old")
            for fields in ({"validation": True}, {"split": "other"}):
                reply = conn.call(dict(request, case=dict(vars(self.case), **fields)))
                self.assertFalse(reply["ok"])
                self.assertFalse(self.host._episode_lock.locked())
            start = conn.call(dict(request, case=vars(self.case)))
            self.assertEqual(start["idle_timeout_s"], .1)
            self.assertTrue(self.host._episode_lock.locked())
            self.assertTrue(self.host._episode_lock.acquire(timeout=2.))
            self.host._episode_lock.release()
        self.assertIsNone(self.host._active)

    def test_remote_gateway_finish_and_reap_return_pool_lease(self):
        host, port = self.start_server()
        released = threading.Event()

        @contextmanager
        def resolver(hand):
            self.assertEqual(hand, "xhand")
            try:
                yield f"{host}:{port}", self.host.token
            finally:
                released.set()

        manager = self.make_manager(endpoint_resolver=resolver)
        opened = manager.open_env(seed=0, hand="xhand")
        env_id = opened["env_id"]
        manager.step_env(env_id, targets_rad=[opened["observation"]["positions_rad"]], duration_s=.05)
        result = manager.close_env(env_id)
        self.assertTrue(released.is_set())
        self.assertFalse(self.host._episode_lock.locked())
        self.assertEqual(result["summary"]["steps"], 6)
        self.assertEqual(self.host.episodes_served, 1)
        released.clear()
        abandoned = manager.open_env(seed=1, hand="xhand", lease_s=.15)
        env = manager._active[abandoned["env_id"]]
        env.deadline = 0.
        manager._expire(env)
        self.assertTrue(released.wait(2.))
        with self.assertRaisesRegex(EnvError, "lease_expired"):
            manager.observe_env(abandoned["env_id"])
        self.assertTrue(self.host._episode_lock.acquire(timeout=2.))
        self.host._episode_lock.release()
        reap = self.events()[-2]
        self.assertEqual(reap["action"], "auto_reap")
        self.assertTrue(reap["ok"])
        self.assertTrue(Path(reap["trace_path"]).exists())

    def test_failed_connection_releases_port_and_only_explicitly_falls_back(self):
        calls = []

        def resolver(hand):
            return "localhost:1", "secret", lambda: calls.append(hand)

        with patch.object(bridge._RpcConnection, "__enter__", side_effect=bridge.BridgeTransportError("offline")):
            with self.assertRaises(bridge.BridgeTransportError):
                self.make_manager(endpoint_resolver=resolver).open_env(seed=0, hand="xhand")
            manager = self.make_manager(endpoint_resolver=resolver, allow_cpu_fallback=True)
            opened = manager.open_env(seed=0, hand="xhand")
        self.assertEqual(opened["engine"], "cpu")
        self.assertEqual(calls, ["xhand", "xhand"])
        self.assertNotIn("secret", self.manager.trace_log_path.read_text())

    def test_terminal_action_keeps_final_observation_and_complete_trace(self):
        opened = self.manager.open_env(seed=0, hand="xhand")
        env_id = opened["env_id"]
        spec = opened["spec_summary"]
        steps = spec["budget"]["max_steps"]
        step = self.manager.step_env(env_id, targets_rad=[opened["observation"]["positions_rad"]],
                                     duration_s=steps / spec["control_hz"])
        self.assertTrue(step["done"])
        self.assertEqual(step["obs_seq"], 1)
        self.assertEqual(step["total_steps"], steps)
        self.assertAlmostEqual(step["observation"]["sim_time_s"], steps / spec["control_hz"])
        self.assertEqual(self.manager.current_trace(env_id)["q"]["shape"][0], steps + 1)
        with self.assertRaises(RuntimeError):
            self.manager.step_env(env_id, targets_rad=[opened["observation"]["positions_rad"]], duration_s=.1)
        self.assertEqual(self.manager.close_env(env_id)["summary"]["steps"], steps)

    def test_finish_is_owner_scoped_and_releases_lock_on_export_failure(self):
        host = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", self.out, "test-token")
        start = host.handle(dict(token=host.token, op="start_episode", case=vars(self.case),
                                 interactive=True), owner_id="owner")
        self.addCleanup(host.release_owner, "owner")
        self.assertEqual(start["idle_timeout_s"], 90.)
        finish = dict(token=host.token, op="finish_interactive", episode_id=start["episode_id"])
        self.assertFalse(host.handle(finish, owner_id="stranger")["ok"])
        self.assertTrue(host._episode_lock.locked())
        with patch.object(host.sim, "export_record", side_effect=RuntimeError("export failed")):
            self.assertFalse(host.handle(finish, owner_id="owner")["ok"])
        self.assertFalse(host._episode_lock.locked())

    def test_lost_connection_releases_pool_without_waiting_for_expiry(self):
        host, port = self.start_server()
        released = threading.Event()
        manager = self.make_manager(endpoint_resolver=lambda hand: (f"{host}:{port}", self.host.token, released.set))
        opened = manager.open_env(seed=0, hand="xhand")
        with patch.object(bridge._RpcConnection, "call", side_effect=bridge.BridgeTransportError("disconnected")):
            with self.assertRaises(bridge.BridgeTransportError):
                manager.observe_env(opened["env_id"])
        self.assertTrue(released.is_set())
        self.assertTrue(self.host._episode_lock.acquire(timeout=2.))
        self.host._episode_lock.release()
        self.assertEqual(self.events()[-1]["error"], "BridgeTransportError")

    def test_local_background_reap_and_reopen(self):
        opened = self.manager.open_env(seed=0, hand="xhand", lease_s=.08)
        env_id = opened["env_id"]
        self.manager._active[env_id].deadline = 0.
        self.manager._expire(self.manager._active[env_id])
        self.assertEqual(self.events()[-1]["action"], "auto_reap")
        self.assertEqual(self.manager.open_env(seed=1, hand="xhand")["seed"], 1)
        for method in (self.manager.observe_env, self.manager.reset_env, self.manager.close_env,
                       self.manager.current_trace, lambda eid: self.manager.step_env(eid, targets_rad=[], duration_s=.1)):
            with self.assertRaisesRegex(EnvError, f"lease_expired: env {env_id} auto-reclaimed after 10s idle"):
                method(env_id)
        self.assertEqual(self.manager.observe_env()["obs_seq"], 0)

    def test_step_clamps_float32_boundary_rounding_and_rejects_genuine_limit_violations(self):
        opened = self.manager.open_env(seed=0, hand="xhand")
        env_id = opened["env_id"]
        spec = opened["spec_summary"]
        q = list(opened["observation"]["positions_rad"])
        hz = spec["control_hz"]
        low, high = spec["joint_limits_rad"][0]
        at_low = [low - 5e-7, *q[1:]]
        at_high = [high + 5e-7, *q[1:]]
        step = self.manager.step_env(env_id, targets_rad=[at_low, at_high], duration_s=2 / hz, expected_obs_seq=0)
        self.assertTrue(step["receipt"]["accepted"])
        self.assertEqual(step["total_steps"], 2)
        for bad_val in (low - 1e-3, high + 1e-3):
            with self.assertRaises(EnvError) as ctx:
                self.manager.step_env(env_id, targets_rad=[[bad_val, *q[1:]]], duration_s=1 / hz)
            self.assertEqual(ctx.exception.payload["error"], "joint_target_outside_limits")
            self.assertEqual(ctx.exception.payload["joint_index"], 0)


if __name__ == "__main__":
    unittest.main()

import base64
import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh as tm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import isaac_rpc_bridge as bridge
from cap_interactive_env import InteractiveEnvManager
from cap_sandbox_train import Case
from dg_assets import AssetRegistry
from dg_contracts import ExecutionMode, ObservationTrack, TaskId
from dg_sim import DeterministicCpuSimBackend
from dg_tasks import TaskCompiler
from oracle_cloud import SurfaceProjector


class MovingFixture(DeterministicCpuSimBackend):
    def get_state(self):
        snap = super().get_state()
        first, *others = snap.object_poses
        x, y, z = first.xyz_m
        first = replace(first, xyz_m=(x + snap.tick * .002, y, z))
        return replace(snap, object_poses=(first, *others))


class CloudRouteTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.case = Case("T5", "xhand", "cpu", 0, 3, False, t5_recipe="t5-pair-v1")
        self.host = bridge.WarmSimEpisodeHost(MovingFixture(), "cpu", self.out, "local", oracle_cloud=True)

    def test_training_staging_requires_authorized_roots_and_preserves_source(self):
        from dg_assets import AssetEntry
        from dg_contracts import BoundaryViolationError
        from oracle_cloud_train import stage_training_asset

        source, meshes = self.out / "model", self.out / "meshes"
        source.mkdir()
        meshes.mkdir()
        mesh = meshes / "surface.obj"
        mesh.write_bytes(tm.creation.box().export(file_type="obj").encode())
        model = source / "shape.urdf"
        raw = '<robot name="shape"><link name="base"><visual><geometry><mesh filename="' + str(mesh) + '"/></geometry></visual></link></robot>'
        model.write_text(raw)
        asset = AssetEntry("synthetic", split_name="train", group_id="group",
                           metadata={"urdf_root": str(source), "urdf_relpath": model.name})
        with self.assertRaises(BoundaryViolationError):
            stage_training_asset(asset, self.out, (source,))
        other = replace(asset, split_name="tier0")
        with self.assertRaises(BoundaryViolationError):
            stage_training_asset(other, self.out, (meshes,))
        copy = stage_training_asset(asset, self.out, (meshes,))
        folder = Path(copy.metadata["urdf_root"])
        self.assertEqual(model.read_text(), raw)
        self.assertEqual((folder / "0.obj").read_bytes(), mesh.read_bytes())
        self.assertNotIn(str(mesh), (folder / "shape.urdf").read_text())
        self.assertEqual(asset.group_id, copy.group_id)
        link = meshes / "other.obj"
        link.symlink_to(mesh)
        model.write_text(raw.replace(str(mesh), str(link)))
        with self.assertRaises(BoundaryViolationError):
            stage_training_asset(asset, self.out, (meshes,))

    def test_other_routes_and_different_revisions_cannot_start(self):
        req = dict(op="start_episode", token="local", case=vars(self.case), interactive=True,
                   track="ORACLE_CLOUD", **bridge.cloud_identity())
        for fields in ({"track": "G1"}, {"cloud_revision": "bad"}, {"cloud_protocol": "bad"},
                       {"case": dict(vars(self.case), validation=True)}, {"interactive": False}):
            self.assertFalse(self.host.handle(dict(req, **fields), owner_id="test")["ok"])
            self.assertFalse(self.host._episode_lock.locked())
        ordinary = bridge.WarmSimEpisodeHost(MovingFixture(), "cpu", self.out, "local")
        self.assertFalse(ordinary.handle(req, owner_id="test")["ok"])

    def test_live_rpc_pair_moves_with_fixture_and_trace_hides_privileged_channels(self):
        scene = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            TaskId.T5, "tier0", 0, ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY)
        surface = SurfaceProjector(lambda obj: tm.creation.box(obj["bbox_extents_m"]))
        server = bridge._BridgeTCPServer(("127.0.0.1", 0), self.host)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2.)
        self.addCleanup(server.shutdown)
        manager = InteractiveEnvManager(self.case, [0], ["xhand"], self.out,
                                        endpoint_resolver=lambda hand: ("%s:%d" % server.server_address, "local"))
        self.addCleanup(manager.close_all)
        with patch("oracle_cloud_train.prepare_training_case", return_value=(scene, surface)):
            initial = manager.open_env(seed=0, hand="xhand", track="ORACLE_CLOUD")
        again = manager.observe_env()
        first = initial["observation"]["point_cloud"]["targets_xyz_f32le"]
        self.assertEqual(first, again["observation"]["point_cloud"]["targets_xyz_f32le"])
        self.assertEqual(len(first), 2)
        row = initial["observation"]["positions_rad"]
        after = manager.step_env(targets_rad=[row], duration_s=1 / 120., expected_obs_seq=0)
        self.assertEqual(after["receipt"]["applied_tick"], 1)
        second = after["observation"]["point_cloud"]["targets_xyz_f32le"]
        self.assertEqual(second[1], first[1])
        def points(s):
            return np.frombuffer(base64.b64decode(s), dtype="<f4").reshape(8192, 3)
        np.testing.assert_allclose((points(second[0]) - points(first[0]))[:, 0], .002, atol=1e-6)
        self.assertNotIn("object_poses", again["trace_snapshot"])
        trace = manager.current_trace()
        for name in ("object_poses", "hand_net_force_n", "mass_kg", "vertices_local_m", "asset_id"):
            self.assertNotIn(name, json.dumps(trace))
        self.assertEqual(manager.close_env()["summary"]["steps"], 1)

    def test_gateway_accepts_steps_past_four_seconds_and_protects_terminal_observation(self):
        from dg_contracts import ActionChunk, BudgetExceededError, ExecutionBudget

        scene = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            TaskId.T5, "tier0", 0, ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY)
        scene = replace(scene, budget=ExecutionBudget(3601, 3601, 1800.), max_steps=3601)
        surface = SurfaceProjector(lambda obj: tm.creation.box(obj["bbox_extents_m"]))
        request = dict(op="start_episode", token="local", case=vars(self.case), interactive=True,
                       track="ORACLE_CLOUD", **bridge.cloud_identity())
        with patch("oracle_cloud_train.prepare_training_case", return_value=(scene, surface)):
            result = self.host.handle(request, owner_id="budget")
        self.assertTrue(result["ok"])
        self.addCleanup(self.host.release_owner, "budget")
        session = self.host._active["session"]
        spec = session.describe_task()
        first = session.read_observation()
        row = tuple(x for j in first.robot_joints for x in j.positions_rad)

        def advance(seq, count):
            return session.submit_action(ActionChunk(f"step{seq}", seq, (row,), count / 120.,
                                                     spec.robot_names, spec.joint_names))

        self.assertEqual(advance(0, 481).applied_tick, 481)
        mid = self.host.handle(dict(op="interactive_trace", token="local", episode_id=result["episode_id"]),
                               owner_id="budget")
        self.assertFalse(mid["done"])
        self.assertEqual(mid["metrics"]["steps"], 481)
        self.assertEqual(advance(1, 3119).applied_tick, 3600)
        last = session.read_observation()
        self.assertAlmostEqual(last.sim_time_s, 30.)
        self.assertEqual(last.remaining_budget.max_steps, 1)
        with self.assertRaises(BudgetExceededError):
            advance(2, 1)
        self.assertEqual(self.host.sim.get_state().tick, 3600)

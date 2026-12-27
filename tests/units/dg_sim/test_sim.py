import ast
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dg_assets import AssetRegistry
from dg_contracts import (
    BoundaryViolationError,
    InvalidContractError,
    ExecutionBudget,
    ExecutionMode,
    ObservationTrack,
    Pose7D,
    TaskId,
)
from dg_records import CompiledSceneSpec, TrustedEpisodeRecord, TrustedSimBackend
from dg_sim import DeterministicCpuSimBackend, IsaacPhysxBackend, compute_palm_pose


def _solve_arm_ik(
    base_pose: Pose7D,
    limits: tuple[tuple[float, float], ...],
    target_xyz: tuple[float, float, float],
    q_init: tuple[float, ...] = (1.57, 0.4, 0.0, 1.4, 0.0, 0.4, 0.0),
) -> tuple[float, ...]:
    q = np.array(q_init, dtype=np.float64)
    tgt = np.array(target_xyz, dtype=np.float64)
    lo = np.array([lim[0] for lim in limits[:7]], dtype=np.float64)
    hi = np.array([lim[1] for lim in limits[:7]], dtype=np.float64)
    eps = 1e-4
    for _ in range(120):
        pos = np.array(compute_palm_pose(base_pose, q).xyz_m, dtype=np.float64)
        err = tgt - pos
        if float(np.linalg.norm(err)) < 1e-4:
            break
        jac = np.zeros((3, 7), dtype=np.float64)
        for j in range(7):
            qp = q.copy()
            qp[j] += eps
            p_plus = np.array(compute_palm_pose(base_pose, qp).xyz_m, dtype=np.float64)
            jac[:, j] = (p_plus - pos) / eps
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(3), err)
        q = np.clip(q + 0.6 * dq, lo, hi)
    return tuple(float(v) for v in q)


def _build_scene(
    reg: AssetRegistry,
    *,
    bimanual: bool = False,
    task_id: TaskId = TaskId.T1,
    fault_injection: dict[str, bool] | None = None,
    episode_id: str = "ep_sim_test",
) -> CompiledSceneSpec:
    right = reg.get_embodiment("xarm7_xhand_2camfe_right")
    left = reg.get_embodiment("xarm7_xhand_2camfe_left")
    embs = (right, left) if bimanual else (right,)
    cube = reg.get_asset("cube")
    mug = reg.get_asset("mug")
    tray = reg.get_asset("tray")
    if bimanual:
        objs = (
            {
                "name": "target_tray",
                "asset_id": tray.asset_id,
                "family_id": tray.family_id,
                "split_name": tray.split_name,
                "role": "target",
                "spawn_pose": (0.0, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0),
                "bbox_extents_m": tray.bbox_extents_m,
                "vertices_local_m": tray.vertices_local_m,
                "hidden_props": {"mass_kg": tray.mass_kg, "friction": tray.friction},
            },
        )
        forb = ()
    else:
        objs = (
            {
                "name": "target_cube",
                "asset_id": cube.asset_id,
                "family_id": cube.family_id,
                "split_name": cube.split_name,
                "role": "target",
                "spawn_pose": (0.0, 0.0, 0.0275, 1.0, 0.0, 0.0, 0.0),
                "bbox_extents_m": cube.bbox_extents_m,
                "vertices_local_m": cube.vertices_local_m,
                "hidden_props": {"mass_kg": cube.mass_kg, "friction": cube.friction},
            },
            {
                "name": "forbidden_mug",
                "asset_id": mug.asset_id,
                "family_id": mug.family_id,
                "split_name": mug.split_name,
                "role": "forbidden",
                "spawn_pose": (0.20, 0.15, 0.0475, 1.0, 0.0, 0.0, 0.0),
                "bbox_extents_m": mug.bbox_extents_m,
                "vertices_local_m": mug.vertices_local_m,
                "hidden_props": {"mass_kg": mug.mass_kg, "friction": mug.friction},
            },
        )
        forb = (1,)
    return CompiledSceneSpec(
        episode_id=episode_id,
        task_id=task_id,
        track=ObservationTrack.G1,
        mode=ExecutionMode.FROZEN_POLICY,
        split_name="tier0",
        split_digest="digest_tier0",
        seed_commitment="seed_commit",
        hz=120.0,
        hold_s=1.0,
        max_steps=480,
        table_height_m=0.0,
        embodiments=tuple(e.to_public_spec() for e in embs),
        embodiment_urdf_sha256s=tuple(e.urdf_sha256 for e in embs),
        initial_robot_q=tuple(e.home_q for e in embs),
        objects=objs,
        target_indices=(0,),
        forbidden_indices=forb,
        protected_indices=(),
        budget=ExecutionBudget(max_steps=480, max_actions=40, max_wall_s=30.0),
        instruction="grasp target",
        task_metadata={"bimanual": bimanual, "fault_injection": fault_injection or {}},
    )


def _grasp_and_lift(
    backend: DeterministicCpuSimBackend,
    scene: CompiledSceneSpec,
) -> tuple[float, tuple[tuple[float, float, float], ...], float]:
    emb = scene.embodiments[0]
    obj_xyz = scene.objects[0]["spawn_pose"][:3]
    q_reach_arm = _solve_arm_ik(emb.base_pose_world, emb.joint_limits_rad, obj_xyz)
    q_lift_arm = _solve_arm_ik(
        emb.base_pose_world,
        emb.joint_limits_rad,
        (obj_xyz[0], obj_xyz[1], obj_xyz[2] + 0.20),
        q_init=q_reach_arm,
    )
    open_hand = (0.0,) * emb.hand_dof
    closed_hand = (0.75,) * emb.hand_dof

    if len(scene.embodiments) == 2:
        emb_l = scene.embodiments[1]
        q_r_reach = _solve_arm_ik(emb.base_pose_world, emb.joint_limits_rad, (0.0, -0.15, 0.02))
        q_l_reach = _solve_arm_ik(emb_l.base_pose_world, emb_l.joint_limits_rad, (0.0, 0.15, 0.02), q_init=(-1.57, 0.4, 0.0, 1.4, 0.0, 0.4, 0.0))
        q_r_lift = _solve_arm_ik(emb.base_pose_world, emb.joint_limits_rad, (0.0, -0.15, 0.22), q_init=q_r_reach)
        q_l_lift = _solve_arm_ik(emb_l.base_pose_world, emb_l.joint_limits_rad, (0.0, 0.15, 0.22), q_init=q_l_reach)
        backend.step((q_r_reach + open_hand, q_l_reach + open_hand), 60)
        backend.step((q_r_reach + closed_hand, q_l_reach + closed_hand), 25)
        snap = backend.step((q_r_lift + closed_hand, q_l_lift + closed_hand), 80)
        return snap.object_poses[0].xyz_m[2], snap.link_forces_n, snap.penetration_m

    backend.step((q_reach_arm + open_hand,), 60)
    backend.step((q_reach_arm + closed_hand,), 25)
    snap = backend.step((q_lift_arm + closed_hand,), 80)
    return snap.object_poses[0].xyz_m[2], snap.link_forces_n, snap.penetration_m


class SimTest(unittest.TestCase):
    def setUp(self):
        self.reg = AssetRegistry().load_tier0_catalog()

    def test_fk_zero_and_ik_grasp_lift_release(self):
        right = self.reg.get_embodiment("xarm7_xhand_2camfe_right")
        zero_palm = compute_palm_pose(right.base_pose_world, (0.0,) * 7)
        self.assertAlmostEqual(zero_palm.xyz_m[0], 0.206, places=6)
        self.assertAlmostEqual(zero_palm.xyz_m[1], -0.58, places=6)
        self.assertAlmostEqual(zero_palm.xyz_m[2], 1.1195, places=6)

        backend = DeterministicCpuSimBackend()
        self.assertIsInstance(backend, TrustedSimBackend)
        scene = _build_scene(self.reg)
        snap0 = backend.cold_reset(scene)
        self.assertEqual(snap0.tick, 0)

        emb = scene.embodiments[0]
        far_arm = _solve_arm_ik(emb.base_pose_world, emb.joint_limits_rad, (0.0, -0.15, 0.03))
        closed_hand = (0.75,) * emb.hand_dof
        backend.step((far_arm + closed_hand,), 60)
        far_lift = _solve_arm_ik(emb.base_pose_world, emb.joint_limits_rad, (0.0, -0.15, 0.25), q_init=far_arm)
        snap_miss = backend.step((far_lift + closed_hand,), 40)
        self.assertAlmostEqual(snap_miss.object_poses[0].xyz_m[2], 0.0275, places=4)

        backend.cold_reset(scene)
        z_lifted, forces, _pen = _grasp_and_lift(backend, scene)
        self.assertGreater(z_lifted, 0.16)
        total_fz = sum(f[2] for f in forces)
        self.assertAlmostEqual(total_fz, 0.18 * 9.81, places=3)

        q_curr = backend.get_state().q_robots[0][:7]
        released = backend.step((q_curr + (0.0,) * emb.hand_dof,), 80)
        self.assertAlmostEqual(released.object_poses[0].xyz_m[2], 0.0275, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            rec = backend.export_record(scene, ({"obs_seq": 0},), ({"action_id": "a0"},), "completed")
            rec.validate()
            bundle = rec.save_bundle(Path(tmp) / "ep")
            loaded = TrustedEpisodeRecord.load_bundle(bundle)
            self.assertEqual(loaded.episode_id, scene.episode_id)
            self.assertEqual(loaded.q.shape[0], 246)

    def test_cpu_lift_separates_net_support_from_squeeze_and_declares_missing_geometry(self):
        scene = _build_scene(self.reg)
        backend = DeterministicCpuSimBackend()
        backend.cold_reset(scene)
        _grasp_and_lift(backend, scene)
        record = backend.export_record(scene, (), (), "done")
        meta = record.task_metadata
        for channel in ("arm_contact_n", "robot_table_contact_n"):
            self.assertNotIn(channel, meta)
            self.assertIs(meta["contact_channels_supported"][channel], False)
        weight_n = scene.objects[0]["hidden_props"]["mass_kg"] * 9.81
        net_n = np.linalg.norm(record.link_forces_n.sum(axis=1), axis=1)
        scalar_n = np.linalg.norm(record.link_forces_n, axis=2).sum(axis=1)
        self.assertAlmostEqual(net_n[-1], weight_n)
        self.assertGreater(scalar_n[-1], weight_n)
        for channel, expected in (("hand_net_force_n", net_n), ("hand_scalar_force_n", scalar_n)):
            self.assertIs(meta["contact_channels_supported"][channel], True)
            np.testing.assert_allclose(meta[channel], expected[:, None])

    def test_cpu_palm_and_fixture_loads_are_equal_and_opposite(self):
        backend = DeterministicCpuSimBackend()
        backend._fixtures = {0: (np.array([-.004, -.02, -.02]), np.array([.016, .02, .02]))}
        fixture_n = np.zeros((1, 3))
        palm_n = np.zeros((1, 3))
        backend._palm_fixture_contacts(fixture_n, [np.eye(4)], palm_n, np.zeros(1))
        np.testing.assert_allclose(fixture_n, [[-40., 0., 0.]])
        np.testing.assert_allclose(palm_n, -fixture_n)

    def test_cpu_opposing_fixture_forces_are_separate_from_object_support(self):
        scene = _build_scene(self.reg, bimanual=True)
        emb = scene.embodiments[0]
        palm = compute_palm_pose(emb.base_pose_world, scene.initial_robot_q[0][:emb.arm_dof])
        scene.task_metadata["confined_fixtures"] = [
            dict(name=name, center_m=np.array(palm.xyz_m) + [dx, 0., 0.], size_m=[.02, .04, .04])
            for name, dx in (("left", -.006), ("right", .006))
        ]
        backend = DeterministicCpuSimBackend()
        backend.cold_reset(scene)
        backend.step(scene.initial_robot_q, 1)
        record = backend.export_record(scene, (), (), "done")
        np.testing.assert_allclose(record.task_metadata["hand_net_force_n"], [[0., 0.], [0., 0.]], atol=1e-9)
        np.testing.assert_allclose(record.task_metadata["hand_scalar_force_n"], [[0., 0.], [80., 0.]])
        np.testing.assert_allclose(record.link_forces_n[-1, -2:, 0], [40., -40.])

    def test_cold_reset_determinism_across_episodes(self):
        backend = DeterministicCpuSimBackend()
        s_a = _build_scene(self.reg, bimanual=False, episode_id="ep_a")
        s_b = _build_scene(self.reg, bimanual=True, task_id=TaskId.T6, episode_id="ep_b")

        backend.cold_reset(s_a)
        z1, f1, _ = _grasp_and_lift(backend, s_a)
        rec1 = backend.export_record(s_a, (), (), "done")

        backend.cold_reset(s_b)
        _grasp_and_lift(backend, s_b)

        backend.cold_reset(s_a)
        z2, f2, _ = _grasp_and_lift(backend, s_a)
        rec2 = backend.export_record(s_a, (), (), "done")

        self.assertEqual(z1, z2)
        self.assertEqual(f1, f2)
        self.assertTrue(np.array_equal(rec1.q, rec2.q))
        self.assertTrue(np.array_equal(rec1.object_poses, rec2.object_poses))
        self.assertTrue(np.array_equal(rec1.link_forces_n, rec2.link_forces_n))

    def test_tilted_carrier_stays_above_table_during_one_hand_grasp(self):
        from dg_sim.cpu_backend import _pose_to_mat

        scene = _build_scene(self.reg, bimanual=True, task_id=TaskId.T6, fault_injection={"unilateral_bimanual": True})
        backend = DeterministicCpuSimBackend()
        backend.cold_reset(scene)
        _grasp_and_lift(backend, scene)
        record = backend.export_record(scene, (), (), "done")
        vertices = record.object_vertices_local[0]
        tilted = [pose for pose in record.object_poses[:, 0] if abs(pose[3]) < .99]
        self.assertTrue(tilted)
        bottom = min(pose[2] + np.min(vertices @ _pose_to_mat(pose)[2, :3]) for pose in tilted)
        self.assertAlmostEqual(bottom, scene.table_height_m, places=9)

    def test_fault_injection_modes(self):
        backend = DeterministicCpuSimBackend()

        s_drop = _build_scene(self.reg, fault_injection={"drop_on_hold": True})
        backend.cold_reset(s_drop)
        z_drop, f_drop, _ = _grasp_and_lift(backend, s_drop)
        self.assertAlmostEqual(z_drop, 0.0275, places=4)
        self.assertEqual(sum(f[2] for f in f_drop), 0.0)

        s_prop = _build_scene(self.reg, fault_injection={"table_prop_only": True})
        backend.cold_reset(s_prop)
        z_prop, f_prop, _ = _grasp_and_lift(backend, s_prop)
        self.assertLessEqual(z_prop, 0.04)
        self.assertEqual(sum(f[2] for f in f_prop), 0.0)

        s_extra = _build_scene(self.reg, fault_injection={"extra_pick": True})
        backend.cold_reset(s_extra)
        _grasp_and_lift(backend, s_extra)
        extra_z = backend.get_state().object_poses[1].xyz_m[2]
        self.assertGreater(extra_z, 0.12)

        s_uni = _build_scene(self.reg, bimanual=True, task_id=TaskId.T6, fault_injection={"unilateral_bimanual": True})
        backend.cold_reset(s_uni)
        _z_uni, f_uni, _ = _grasp_and_lift(backend, s_uni)
        n_right_links = 1 + len(s_uni.embodiments[0].fingertip_links)
        left_fz = sum(f[2] for f in f_uni[n_right_links:])
        self.assertEqual(left_fz, 0.0)
        quat = backend.get_state().object_poses[0].quat_wxyz
        self.assertLess(abs(quat[0]), 0.99)

        s_pen = _build_scene(self.reg, fault_injection={"penetration_spike": True})
        backend.cold_reset(s_pen)
        _, _, pen = _grasp_and_lift(backend, s_pen)
        self.assertGreaterEqual(pen, 0.05)
        rec_pen = backend.export_record(s_pen, (), (), "done")
        self.assertGreaterEqual(rec_pen.max_penetration_m, 0.05)

    def test_batch_export_carries_penetration_tick_outside_record_and_resets_it(self):
        from threading import Lock
        from unittest.mock import MagicMock, Mock, patch
        from dg_sim import batch

        backend = Mock(last_max_penetration_tick=7)
        channel = MagicMock()
        channel.recv.side_effect = [("export_record", ()), EOFError]
        with patch.dict(batch._FACTORIES, fixture=lambda resources: backend):
            batch._serve(channel, "fixture")
        slot = batch._Slot.__new__(batch._Slot)
        slot._lock, slot._closed, slot._channel = Lock(), False, channel
        channel.closed = False
        channel.recv.side_effect = [channel.send.call_args.args[0], ("ok", None)]
        self.assertIs(slot.export_record(None, (), (), "done"), backend.export_record.return_value)
        self.assertEqual(slot.last_max_penetration_tick, 7)
        slot.cold_reset(None)
        self.assertIsNone(slot.last_max_penetration_tick)

    def test_headless_app_keeps_physics_and_replay_settings_separate(self):
        from dg_sim import launch_headless_app

        launch = Mock()
        modules = {"torch": types.SimpleNamespace(__version__="test"),
                   "isaacsim": types.SimpleNamespace(SimulationApp=launch)}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"DG_ISAAC_ACTIVE_GPU": "2"}, clear=True):
            launch_headless_app()
            physics = launch.call_args.args[0]
            self.assertEqual(physics["renderer"], "MinimalRendering")
            self.assertNotIn("omni.replicator.core", physics["extra_args"])
            self.assertEqual(launch.call_args.kwargs, {"experience": ""})
            os.environ["DEXGRASP_KIT"] = "unavailable-physics-kit"
            launch_headless_app(rtx_size=(1280, 720))
            replay = launch.call_args.args[0]
            self.assertEqual((replay["width"], replay["height"]), (1280, 720))
            self.assertEqual(replay["renderer"], "RaytracedLighting")
            self.assertEqual(replay["physics_gpu"], 2)
            self.assertIn("omni.replicator.core", replay["extra_args"])
            self.assertNotIn("experience", launch.call_args.kwargs)
            os.environ["DG_RTX_KIT"] = "unavailable-rtx-kit"
            with self.assertRaises(FileNotFoundError):
                launch_headless_app(rtx_size=(1280, 720))

    def test_isaac_driver_lazy_imports_and_protocol(self):
        driver_path = Path("trusted/dg_sim/src/dg_sim/isaac_driver.py")
        if driver_path.is_file():
            tree = ast.parse(driver_path.read_bytes())
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], {"omni", "pxr", "isaacsim", "isaaclab"})
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], {"omni", "pxr", "isaacsim", "isaaclab"})

        self.assertNotIn("omni", sys.modules)
        self.assertNotIn("pxr", sys.modules)

        isaac = IsaacPhysxBackend()
        self.assertIsInstance(isaac, TrustedSimBackend)
        scene = _build_scene(self.reg)
        with self.assertRaises(RuntimeError):
            isaac.cold_reset(scene)

        fake_omni = types.ModuleType("omni")
        fake_pxr = types.ModuleType("pxr")
        fake_pxr.Usd = types.SimpleNamespace(Stage=types.SimpleNamespace(CreateInMemory=lambda: "stage"))
        fake_pxr.UsdGeom = types.SimpleNamespace()
        fake_pxr.UsdPhysics = types.SimpleNamespace(Scene=types.SimpleNamespace(Define=lambda s, p: None))
        sys.modules["omni"] = fake_omni
        sys.modules["pxr"] = fake_pxr
        try:
            with self.assertRaisesRegex(RuntimeError, "live PhysX"):
                isaac.cold_reset(scene)
            with self.assertRaises(InvalidContractError):
                isaac.get_state()
        finally:
            sys.modules.pop("omni", None)
            sys.modules.pop("pxr", None)

    def test_t5_four_body_mediated_cluster_lift(self):
        backend = DeterministicCpuSimBackend()
        right = self.reg.get_embodiment("xarm7_xhand_2camfe_right")
        cube = self.reg.get_asset("cube")
        offsets = ((-0.0266, -0.0266), (-0.0266, 0.0266), (0.0266, -0.0266), (0.0266, 0.0266))
        objs = tuple(
            {
                "name": f"target_cube_{idx}",
                "asset_id": cube.asset_id,
                "family_id": cube.family_id,
                "split_name": cube.split_name,
                "role": "target",
                "spawn_pose": (ox, oy, 0.0275, 1.0, 0.0, 0.0, 0.0),
                "bbox_extents_m": cube.bbox_extents_m,
                "vertices_local_m": cube.vertices_local_m,
                "hidden_props": {"mass_kg": cube.mass_kg, "friction": cube.friction},
            }
            for idx, (ox, oy) in enumerate(offsets)
        )
        scene = CompiledSceneSpec(
            episode_id="ep_sim_t5_4body",
            task_id=TaskId.T5,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
            split_name="tier0",
            split_digest="digest_tier0",
            seed_commitment="seed_t5",
            hz=120.0,
            hold_s=1.0,
            max_steps=480,
            table_height_m=0.0,
            embodiments=(right.to_public_spec(),),
            embodiment_urdf_sha256s=(right.urdf_sha256,),
            initial_robot_q=(right.home_q,),
            objects=objs,
            target_indices=(0, 1, 2, 3),
            forbidden_indices=(),
            protected_indices=(),
            budget=ExecutionBudget(max_steps=480, max_actions=40, max_wall_s=30.0),
            instruction="grasp cluster",
            task_metadata={"bimanual": False, "fault_injection": {}},
        )
        backend.cold_reset(scene)
        q_reach = _solve_arm_ik(right.base_pose_world, right.joint_limits_rad, (0.0, 0.0, 0.0275))
        q_lift = _solve_arm_ik(
            right.base_pose_world,
            right.joint_limits_rad,
            (0.0, 0.0, 0.2275),
            q_init=q_reach,
        )
        open_hand = (0.0,) * right.hand_dof
        closed_hand = (0.75,) * right.hand_dof
        backend.step((q_reach + open_hand,), 60)
        backend.step((q_reach + closed_hand,), 25)
        snap = backend.step((q_lift + closed_hand,), 140)
        for pose in snap.object_poses:
            self.assertGreater(pose.xyz_m[2], 0.16)
        rec = backend.export_record(scene, (), (), "done")
        self.assertIn("t5_body_hand_contact_n", rec.task_metadata)
        self.assertIn("t5_pair_contact_n", rec.task_metadata)
        bh = np.asarray(rec.task_metadata["t5_body_hand_contact_n"], dtype=np.float64)
        pf = np.asarray(rec.task_metadata["t5_pair_contact_n"], dtype=np.float64)
        self.assertEqual(bh.shape, (121, 4))
        self.assertEqual(pf.shape, (121, 4, 4))
        self.assertTrue((bh[:, :2] > 0.01).all())
        self.assertTrue((bh[:, 2:] == 0.0).all())
        self.assertTrue((pf[:, 0, 2] > 0.01).all())
        self.assertTrue((pf[:, 1, 3] > 0.01).all())


class LiveRigTest(unittest.TestCase):
    def test_part_uses_first_nonempty_vertex_array(self):
        from dg_sim._physx_rig import _part

        points = np.arange(12).reshape(4, 3)
        for empty in ((), [], np.empty((0, 3))):
            part = dict(vertices_local_m=empty, vertices_link_m=points, vertices=points + 1)
            np.testing.assert_array_equal(_part(part), points)
            np.testing.assert_array_equal(_part(dict(part, vertices_link_m=empty)), points + 1)

    def test_no_module_level_engine_imports(self):
        engines = {"omni", "pxr", "isaacsim", "isaaclab", "carb", "warp", "torch"}
        for path in Path("trusted/dg_sim/src/dg_sim").rglob("*.py"):
            pending = [ast.parse(path.read_text())]
            for node in pending:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], engines, path)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], engines, path)
                pending.extend(ast.iter_child_nodes(node))

    def test_execute_in_headless_app(self):
        from unittest.mock import Mock

        from dg_sim import execute_in_headless_app

        app = Mock()
        self.assertEqual(execute_in_headless_app(app, sum, [1, 2], close=False), 3)
        app.close.assert_not_called()
        self.assertEqual(execute_in_headless_app(app, abs, -2), 2)
        app.close.assert_called_once_with()
        with self.assertRaises(ValueError):
            execute_in_headless_app(app, int, "bad")
        app.close.assert_called_with(exit_code=1)

    def test_mimic_chain_updates_drive_targets(self):
        import xml.etree.ElementTree as ET
        from unittest.mock import Mock

        from dg_sim._physx_rig import _Robot, _joint

        joints = {}
        for name, source in (("distal", "middle"), ("middle", "finger"), ("finger", "")):
            mimic = f'<mimic joint="{source}" multiplier="0.5" offset="0.1"/>' if source else ""
            joints[name] = _joint(ET.fromstring(
                f'<joint name="{name}" type="revolute"><parent link="a"/><child link="b"/>{mimic}</joint>'))
            joints[name].drive = Mock()
        robot = _Robot(joints, ("finger",), {}, (0.0,))
        robot.command((0.6,))
        self.assertAlmostEqual(joints["middle"].drive.Set.call_args.args[0], np.degrees(0.4))
        self.assertAlmostEqual(joints["distal"].drive.Set.call_args.args[0], np.degrees(0.3))

    def test_mimic_limits_do_not_modify_input_targets(self) -> None:
        import xml.etree.ElementTree as ET

        from dg_sim._physx_rig import _joint, _targets

        joints = {}
        for name, mimic in (("finger", ""), ("tip", '<mimic joint="finger" multiplier="2"/>')):
            joints[name] = _joint(ET.fromstring(
                f'<joint name="{name}" type="revolute"><parent link="a"/><child link="b"/>'
                f'<limit lower="-0.3" upper="0.4"/>{mimic}</joint>'))
        for value, expected in ((0.3, 0.4), (-0.2, -0.3)):
            targets = {"finger": value}
            self.assertEqual(_targets(joints, targets), {"finger": value, "tip": expected})
            self.assertEqual(targets, {"finger": value})

    def test_fixed_wrist_is_arm_and_finger_tips_can_collide(self) -> None:
        import xml.etree.ElementTree as ET
        from unittest.mock import MagicMock, patch

        from dg_sim import _physx_rig as physx

        joints = {}
        edges = [("link7", "wrist"), ("wrist", "palm_link")]
        for digit in ("index", "middle"):
            links = ["palm_link", *(f"{digit}_link{i}" for i in range(1, 5))]
            edges.extend(zip(links, links[1:]))
        for parent, child in edges:
            joints[child] = physx._joint(ET.fromstring(
                f'<joint name="{child}" type="fixed"><parent link="{parent}"/><child link="{child}"/></joint>'))
        scene = _build_scene(AssetRegistry.load_tier0_catalog())
        emb = types.SimpleNamespace(side="right", palm_link="palm_link", arm_dof=0, joint_names=(),
                                    joint_limits_rad=(), base_pose_world=scene.embodiments[0].base_pose_world)
        rt = MagicMock()
        rt.sdf = rt.Articulation = None
        rt.tools.sdfPathToInt.side_effect = iter(range(len(edges) + 1))
        rig = physx.PhysxRig(rt, scene)
        with patch.object(physx, "_robot", return_value=("link7", joints, {})), \
             patch.object(physx, "_robot_masses", return_value={}), patch.object(rig, "_filter") as filtered:
            rig._build_robot(0, emb, (), (None, None))
        paths = rig.robots[0].paths
        hand = {rig.links[i] for i in rig.hand}
        self.assertNotIn(paths["wrist"], hand)
        self.assertIn(paths["palm_link"], hand)
        pairs = {frozenset(call.args) for call in filtered.call_args_list}
        self.assertIn(frozenset((paths["index_link1"], paths["index_link4"])), pairs)
        self.assertNotIn(frozenset((paths["index_link4"], paths["middle_link4"])), pairs)

    def test_lowered_workbench_preserves_triangle_meshes_and_floor(self):
        from unittest.mock import MagicMock
        from dg_sim._physx_rig import PhysxRig

        rt = MagicMock()
        rt.sdf = None
        rt.tools.sdfPathToInt.side_effect = iter(range(4))
        rt.gf.Vec3d.side_effect = lambda *xyz: xyz
        rt.gf.Vec3f.side_effect = lambda *xyz: xyz
        geometry = types.SimpleNamespace(
            vertices=np.array([[0.0, 0.0, -0.1], [0.12, 0.0, 0.0], [0.12, 0.42, 0.0]]),
            faces=np.array([[0, 1, 2]]),
        )
        meshes = dict.fromkeys(("Worktop", "Frame", "Feet"), geometry)
        rig = PhysxRig(rt, types.SimpleNamespace(workbench_meshes=meshes, target_indices=(0,)))
        rig.material = object()
        rig._build_table()
        self.assertEqual(set(rig.links.values()), {f"/World/Table/{x}" for x in (*meshes, "Floor")})
        mesh = rt.geom.Mesh.Define.return_value
        mesh.CreateFaceVertexIndicesAttr.assert_called_with([0, 1, 2])
        mesh.CreatePointsAttr.assert_called_with([tuple(v) for v in geometry.vertices])
        rt.physics.MeshCollisionAPI.Apply.return_value.CreateApproximationAttr.assert_called_with("none")
        floor = rt.geom.Cube.Define.return_value
        floor.AddTranslateOp.return_value.Set.assert_called_once_with((0.33, 0.0, -0.55))
        floor.AddScaleOp.return_value.Set.assert_called_once_with((60.0, 60.0, 0.04))
        self.assertGreaterEqual(rt.shade.MaterialBindingAPI.Apply.return_value.Bind.call_count, 4)

    def test_live_world_contact_history_and_readback(self):
        from dataclasses import replace
        import os
        from unittest.mock import MagicMock, patch

        base_scene = _build_scene(AssetRegistry.load_tier0_catalog(), task_id=TaskId.T5)
        scene = replace(
            base_scene,
            objects=(*base_scene.objects, {**base_scene.objects[1], "asset_id": "distractor_obj",
                                           "hidden_props": {"fixed": True, "com_x_m": 0.01}}),
            target_indices=(0, 1),
            forbidden_indices=(2,),
            task_metadata={"settle_steps": 2},
        )
        world = MagicMock()
        runtime = MagicMock()
        runtime.World.return_value = world
        transforms = {}
        ids = {}
        runtime.tools.sdfPathToInt.side_effect = lambda p: ids.setdefault(p, len(ids))
        runtime.gf.Matrix4d.side_effect = np.array
        world.stage.GetPrimAtPath.side_effect = lambda p: p
        runtime.geom.XformCache.return_value.GetLocalToWorldTransform.side_effect = transforms.__getitem__

        def define(stage, path):
            shape = MagicMock()
            shape.AddTransformOp.return_value.Set.side_effect = lambda value: transforms.update({path: value})
            shape.GetPrim.return_value = path
            return shape

        runtime.geom.Xform.Define.side_effect = define
        rigid = MagicMock()
        runtime.physics.RigidBodyAPI.Apply.side_effect = lambda path: rigid if path == "/World/Object2" else MagicMock()
        api = types.ModuleType("isaacsim.core.api")
        api.World = runtime.World
        pxr = types.ModuleType("pxr")
        pxr.Usd = runtime.usd
        pxr.UsdGeom = runtime.geom
        pxr.UsdPhysics = runtime.physics
        pxr.PhysxSchema = runtime.schema
        pxr.PhysicsSchemaTools = runtime.tools
        pxr.Gf = runtime.gf
        pxr.UsdShade = runtime.shade
        omni = types.ModuleType("omni")
        omni.physx = runtime.physx
        isaac_pkg = types.ModuleType("isaacsim")
        isaac_core = types.ModuleType("isaacsim.core")
        isaac_pkg.core = isaac_core
        isaac_core.api = api
        modules = {
            "isaacsim": isaac_pkg,
            "isaacsim.core": isaac_core,
            "isaacsim.core.api": api,
            "isaacsim.core.prims": None,
            "omni": omni,
            "omni.physx": runtime.physx,
            "pxr": pxr,
        }
        with patch.dict(sys.modules, modules), patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            backend = IsaacPhysxBackend()
            initial = backend.cold_reset(scene)
            self.assertIsNone(backend.last_max_penetration_tick)
            runtime.World.clear_instance.assert_called_once_with()
            runtime.World.assert_called_once_with(stage_units_in_meters=1.0, physics_dt=1 / 120, rendering_dt=1 / 120)
            self.assertEqual(world.step.call_count, 2)
            rigid.CreateKinematicEnabledAttr.assert_called_once_with(True)
            mass_paths = [call.args[0] for call in runtime.physics.MassAPI.Apply.call_args_list]
            self.assertIn("/World/Object0", mass_paths)
            self.assertNotIn("/World/Object2", mass_paths)
            world.get_physics_context().set_gravity.assert_called_once_with(-9.81)
            runtime.schema.PhysxArticulationAPI.Apply().CreateEnabledSelfCollisionsAttr.assert_called_with(True)
            runtime.physics.MeshCollisionAPI.Apply().CreateApproximationAttr.assert_called_with("convexHull")
            np.testing.assert_allclose(initial.q_robots, scene.initial_robot_q, atol=1e-9)
            subscribe = runtime.physx.get_physx_simulation_interface().subscribe_contact_report_events
            callback = subscribe.call_args.args[0]
            tip = next(p for p in ids if p.endswith(scene.embodiments[0].fingertip_links[0]))
            self.assertIn("/right/", tip)
            a, b, c = "/World/Object0", "/World/Object1", "/World/Object2"
            headers = [types.SimpleNamespace(actor0=ids[x], actor1=ids[y], contact_data_offset=i, num_contact_data=1)
                       for i, (x, y) in enumerate(((tip, a), (a, b), (b, "/World/Table"), (c, "/World/Table")))]
            data = [
                types.SimpleNamespace(impulse=(0, 0, -1 / scene.hz), separation=-0.001),
                types.SimpleNamespace(impulse=(0, 0, 2 / scene.hz), separation=-0.002),
                types.SimpleNamespace(impulse=(0, 0, 3 / scene.hz), separation=-0.003),
                types.SimpleNamespace(impulse=(0, 0, 9 / scene.hz), separation=0.0),
            ]

            def advance(render):
                self.assertFalse(render)
                transforms[a][3, 2] = 0.2
                callback(headers, data)

            world.step.side_effect = advance
            state = backend.step(scene.initial_robot_q, 1)
            self.assertEqual(backend.last_max_penetration_tick, 1)
            self.assertIs(backend.get_state(), state)
            self.assertAlmostEqual(state.object_poses[0].xyz_m[2], 0.2)
            self.assertEqual(state.link_forces_n[state.link_names.index("/World/Table")][2], 3)
            self.assertAlmostEqual(state.link_forces_n[state.link_names.index(tip)][2], 1)
            world.step.side_effect = None
            self.assertEqual(backend.step(scene.initial_robot_q, 1).penetration_m, 0)
            self.assertEqual(backend.last_max_penetration_tick, 1)
            record = backend.export_record(scene, (), (), "done")
            record.validate()
            self.assertEqual(record.object_pair_contacts, ((0, 1),))
            self.assertEqual(record.max_penetration_m, 0.002)
            self.assertEqual(record.task_metadata["t5_body_hand_contact_n"], [[0, 0], [1, 0], [0, 0]])
            pair = np.asarray(record.task_metadata["t5_pair_contact_n"])
            self.assertEqual(pair.shape, (3, 2, 2))
            np.testing.assert_allclose(pair[1], [[0, 2], [2, 0]])
            world.step.side_effect = advance
            backend.step(scene.initial_robot_q, 1)
            self.assertEqual(backend.last_max_penetration_tick, 1)
            data[0].separation = -.004
            backend.step(scene.initial_robot_q, 2)
            self.assertEqual(backend.last_max_penetration_tick, 4)
            backend.close()
            self.assertEqual(backend.last_max_penetration_tick, 4)
            world.step.side_effect = None
            backend.cold_reset(scene)
            self.assertIsNone(backend.last_max_penetration_tick)
            backend.close()

    def test_carrier_hulls_in_root_frame_and_robot_urdf_discovery(self):
        from unittest.mock import patch

        from dg_assets import UrdfCollisionPiece, load_urdf_collision_geometry, rescale_collision_geometry_to_span_m
        from dg_sim._physx_rig import _hull_faces, _object_shapes, _robot

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xarm7_xhand_right_hand.urdf"
            path.write_text('<robot><link name="base"/><link name="child"><collision>'
                            '<geometry><box size="2 1 1"/></geometry></collision></link>'
                            '<joint name="fixed" type="fixed"><parent link="base"/><child link="child"/>'
                            '<origin xyz="0 1 0"/></joint></robot>')
            with patch.dict("os.environ", {"AG_ROBOTS_ROOT": directory}):
                emb = types.SimpleNamespace(embodiment_id="xarm7_xhand_right", side="right")
                root, joints, shapes = _robot(emb)
                self.assertEqual(root, "base")
                self.assertEqual(joints["fixed"].child, "child")
                np.testing.assert_allclose(shapes["child"][0].mean(axis=0), 0)
                escaped = types.SimpleNamespace(
                    embodiment_id="xarm7_xhand_right",
                    side="right",
                    metadata={"urdf_path": "../outside.urdf"},
                )
                with self.assertRaises(BoundaryViolationError):
                    _robot(escaped)
                sym_dir = Path(directory) / "sym_robots"
                sym_dir.mkdir()
                (sym_dir / "xarm7_xhand_right_sym.urdf").symlink_to(path)
                with patch.dict("os.environ", {"AG_ROBOTS_ROOT": str(sym_dir)}):
                    with self.assertRaises(BoundaryViolationError):
                        _robot(emb)
            points, = _object_shapes({"urdf_path": path, "rescale_span_m": 0.265, "scale": 2})
            geometry = rescale_collision_geometry_to_span_m(load_urdf_collision_geometry(path), .265)
            from_pieces, = _object_shapes({"mesh_pieces": geometry.pieces, "scale": 2})
            np.testing.assert_allclose(from_pieces, points)
            piece, = geometry.pieces
            legacy = UrdfCollisionPiece(piece.link_name, piece.kind, piece.vertices_link_m,
                                        piece.faces, piece.bbox_min_m, piece.bbox_max_m)
            legacy_points, = _object_shapes({"mesh_pieces": (legacy,)})
            np.testing.assert_allclose(legacy_points, piece.vertices_link_m)
            np.testing.assert_allclose(points.mean(axis=0), [0, 0.53, 0], atol=1e-10)
            np.testing.assert_allclose(np.ptp(points, axis=0), [1.06, 0.53, 0.53])
            faces = _hull_faces(points)
            self.assertEqual(faces.shape, (12, 3))
            a, b, c = points[faces.T]
            normals = np.cross(b - a, c - a)
            self.assertTrue(np.all(np.einsum("ij,ij->i", normals, a - points.mean(axis=0)) > 0))
            cap_angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            cap = np.vstack([
                np.column_stack([0.04 * np.cos(cap_angles), 0.04 * np.sin(cap_angles), np.full(16, z)])
                for z in (-0.05, 0.05)
            ]).astype(np.float32)
            rng = np.random.default_rng(7)
            noisy = cap + rng.normal(0.0, 1e-7, size=cap.shape).astype(np.float32)
            cap_faces = _hull_faces(noisy.astype(np.float64))
            self.assertGreater(len(cap_faces), 0)
            self.assertEqual(cap_faces.shape[1], 3)

    def test_xhand_2camfe_alias_and_thumb_sign_reflection(self):
        import xml.etree.ElementTree as ET
        from unittest.mock import Mock

        from dg_sim._physx_rig import _Robot, _axis_rot, _joint, _resolve_joint_name

        urdf_names = (
            "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7",
            "right_hand_thumb_joint1", "right_hand_thumb_joint2", "right_hand_thumb_joint3",
            "right_hand_index_spread_joint", "right_hand_index_joint1", "right_hand_index_joint2",
            "right_hand_middle_joint1", "right_hand_middle_joint2",
            "right_hand_ring_joint1", "right_hand_ring_joint2",
            "right_hand_pinky_joint1", "right_hand_pinky_joint2",
        )
        emb = AssetRegistry.load_tier0_catalog().get_embodiment("xarm7_xhand_2camfe_right")
        resolved = tuple(_resolve_joint_name(n, emb.side, set(urdf_names)) for n in emb.joint_names)
        self.assertEqual(resolved, urdf_names)

        j = _joint(ET.fromstring(
            '<joint name="right_hand_thumb_joint1" type="revolute">'
            '<parent link="p"/><child link="c"/><axis xyz="0 0 1"/>'
            '<limit lower="-1.8326" upper="0.0"/></joint>'
        ))
        j.drive = Mock()
        robot = _Robot({"right_hand_thumb_joint1": j}, ("right_hand_thumb_joint1",),
                       {"p": "p", "c": "c"}, (0.2,), (-1.0,))
        robot.command((0.65,))
        self.assertAlmostEqual(j.drive.Set.call_args.args[0], np.degrees(-0.65))
        t_parent = np.eye(4)
        t_child = np.eye(4)
        t_child[:3, :3] = j.frame @ _axis_rot("Z", -0.65) @ j.frame.T
        q_out, qd_out = robot.read({"p": t_parent, "c": t_child}, 120.0)
        self.assertAlmostEqual(q_out[0], 0.65, places=6)
        self.assertAlmostEqual(qd_out[0], (0.65 - 0.2) * 120.0, places=6)

    def test_live_articulation_and_rigid_prim_views(self):
        from dataclasses import replace
        import os
        from unittest.mock import MagicMock, patch

        scene = _build_scene(AssetRegistry.load_tier0_catalog(), task_id=TaskId.T3)
        scene = replace(scene, objects=(scene.objects[0],), forbidden_indices=(),
                        task_metadata={"settle_steps": 2, "pose_stride": 1})
        world = MagicMock()
        world.scene.add.side_effect = lambda view: view
        runtime = MagicMock()
        runtime.World.return_value = world
        transforms: dict[str, np.ndarray] = {}
        ids: dict[str, int] = {}
        runtime.tools.sdfPathToInt.side_effect = lambda p: ids.setdefault(p, len(ids))
        runtime.gf.Matrix4d.side_effect = np.array
        world.stage.GetPrimAtPath.side_effect = lambda p: p
        runtime.geom.XformCache.return_value.GetLocalToWorldTransform.side_effect = transforms.__getitem__

        def define(stage, path):
            shape = MagicMock()
            shape.AddTransformOp.return_value.Set.side_effect = lambda value: transforms.update({path: value})
            return shape

        runtime.geom.Xform.Define.side_effect = define
        art_instances = []
        rigid_instances = []
        reversed_names = list(reversed(scene.embodiments[0].joint_names))

        class FakeArticulation:
            def __init__(self, prim_paths_expr: str, name: str, reset_xform_properties: bool = False) -> None:
                self.prim_paths_expr = prim_paths_expr
                self.name = name
                self.reset_xform_properties = reset_xform_properties
                self.dof_names = reversed_names
                self.targets: list[np.ndarray] = []
                self.current_pos = np.zeros((1, len(reversed_names)), dtype=np.float32)
                art_instances.append(self)

            def set_joint_position_targets(self, positions: np.ndarray) -> None:
                self.targets.append(np.asarray(positions, dtype=np.float32).copy())
                self.current_pos = self.targets[-1].copy()

            def get_joint_positions(self) -> np.ndarray:
                return self.current_pos.copy()

        class FakeRigidPrim:
            def __init__(self, prim_paths_expr: str, name: str, reset_xform_properties: bool = False) -> None:
                self.prim_paths_expr = prim_paths_expr
                self.name = name
                self.reset_xform_properties = reset_xform_properties
                self.z = 0.0275
                rigid_instances.append(self)

            def get_world_poses(self) -> tuple[np.ndarray, np.ndarray]:
                return (
                    np.array([[0.0, 0.0, self.z]], dtype=np.float32),
                    np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )

        api = types.ModuleType("isaacsim.core.api")
        api.World = runtime.World
        def settle(render: bool) -> None:
            art_instances[0].current_pos[0, -1] += 0.01
            rigid_instances[0].z -= 0.001

        world.step.side_effect = settle
        prims = types.ModuleType("isaacsim.core.prims")
        prims.Articulation = FakeArticulation
        prims.RigidPrim = FakeRigidPrim
        pxr = types.ModuleType("pxr")
        pxr.Usd = runtime.usd
        pxr.UsdGeom = runtime.geom
        pxr.UsdPhysics = runtime.physics
        pxr.PhysxSchema = runtime.schema
        pxr.PhysicsSchemaTools = runtime.tools
        pxr.Gf = runtime.gf
        pxr.UsdShade = runtime.shade
        omni = types.ModuleType("omni")
        omni.physx = runtime.physx
        isaac_pkg = types.ModuleType("isaacsim")
        isaac_core = types.ModuleType("isaacsim.core")
        isaac_pkg.core = isaac_core
        isaac_core.api = api
        isaac_core.prims = prims
        modules = {
            "isaacsim": isaac_pkg,
            "isaacsim.core": isaac_core,
            "isaacsim.core.api": api,
            "isaacsim.core.prims": prims,
            "omni": omni,
            "omni.physx": runtime.physx,
            "pxr": pxr,
        }
        with patch.dict(sys.modules, modules), patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            backend = IsaacPhysxBackend()
            initial = backend.cold_reset(scene)
            world.step.side_effect = None
            self.assertEqual(initial.tick, 0)
            np.testing.assert_array_equal(initial.qd_robots, np.zeros_like(scene.initial_robot_q))
            self.assertEqual(len(art_instances), 1)
            self.assertEqual(len(rigid_instances), 1)
            self.assertEqual(art_instances[0].targets[-1].dtype, np.float32)
            self.assertEqual(art_instances[0].targets[-1].shape, (1, len(reversed_names)))
            self.assertAlmostEqual(initial.q_robots[0][0], scene.initial_robot_q[0][0] + 0.02, places=6)
            np.testing.assert_allclose(initial.q_robots[0][1:], scene.initial_robot_q[0][1:], atol=1e-6)
            cmd = tuple(float(v + 0.15) if i == 0 else float(v) for i, v in enumerate(scene.initial_robot_q[0]))
            rigid_instances[0].z = 0.185
            snap = backend.step((cmd,), 1)
            self.assertAlmostEqual(float(art_instances[0].targets[-1][0, -1]), cmd[0], places=6)
            self.assertAlmostEqual(snap.q_robots[0][0], cmd[0], places=6)
            self.assertGreater(snap.qd_robots[0][0], 10.0)
            self.assertAlmostEqual(snap.object_poses[0].xyz_m[2], 0.185, places=6)
            self.assertNotAlmostEqual(transforms["/World/Object0"][3, 2], 0.185)
            record = backend.export_record(scene, (), (), "done")
            metadata = record.task_metadata
            self.assertEqual(metadata["link_pose_ticks"], [0, 1])
            self.assertEqual(metadata["link_pose_source"], "measured_joint_fk")
            poses = np.asarray(metadata["link_poses_xyz_wxyz"])
            self.assertEqual(poses.shape, (2, len(metadata["robot_links"][0]), 7))
            self.assertFalse(np.allclose(poses[0], poses[1]))
            np.testing.assert_allclose(record.object_poses[:, 0, 2], [0.0255, 0.185], atol=1e-6)
            np.testing.assert_allclose(record.spawn_poses, [scene.objects[0]["spawn_pose"]])

    def test_random_drop_walls_settle_and_palm_alias_and_symlink_masses(self):
        from dataclasses import replace
        import os
        from unittest.mock import MagicMock, patch
        from dg_sim._physx_rig import PhysxRig, _robot_masses

        reg = AssetRegistry.load_tier0_catalog()
        base_scene = _build_scene(reg, task_id=TaskId.T3)
        o0 = dict(base_scene.objects[0], spawn_pose=(0.40, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0),
                  hidden_props={**base_scene.objects[0]["hidden_props"], "drop_order": 0})
        o1 = dict(base_scene.objects[1], spawn_pose=(0.40, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0),
                  hidden_props={**base_scene.objects[1]["hidden_props"], "drop_order": 1})
        drop_scene = replace(
            base_scene,
            objects=(o0, o1),
            task_metadata={
                **base_scene.task_metadata,
                "clutter_generation": "random_drop",
                "drop_zone_xy_m": [[0.22, -0.26], [0.74, 0.26]],
                "drop_wall_height_m": 0.50,
                "drop_settle_steps": 3,
                "post_wall_settle_steps": 2,
                "record_drop_trace": True,
            },
        )
        cpu = DeterministicCpuSimBackend()
        snap = cpu.cold_reset(drop_scene)
        self.assertLess(snap.object_poses[0].xyz_m[2], 0.10)
        self.assertLess(snap.object_poses[1].xyz_m[2], 0.20)
        xy_sep = float(np.hypot(
            snap.object_poses[1].xyz_m[0] - snap.object_poses[0].xyz_m[0],
            snap.object_poses[1].xyz_m[1] - snap.object_poses[0].xyz_m[1],
        ))
        self.assertTrue(xy_sep > 0.02 or snap.object_poses[1].xyz_m[2] > snap.object_poses[0].xyz_m[2])
        rec = cpu.export_record(drop_scene, (), (), "done")
        np.testing.assert_allclose(rec.spawn_poses[0, :3], snap.object_poses[0].xyz_m)
        np.testing.assert_allclose(rec.spawn_poses[1, :3], snap.object_poses[1].xyz_m)

        def make_drop_runtime():
            mock_world = MagicMock()
            mock_rt = MagicMock()
            mock_rt.World.return_value = mock_world
            mock_rt.Articulation = None
            mock_rt.RigidPrim = None
            mock_rt.sdf = None
            xforms = {}
            path_ids = {}
            mock_rt.tools.sdfPathToInt.side_effect = lambda p: path_ids.setdefault(p, len(path_ids))
            mock_rt.gf.Matrix4d.side_effect = np.array
            mock_world.stage.GetPrimAtPath.side_effect = lambda p: p
            mock_rt.geom.XformCache.return_value.GetLocalToWorldTransform.side_effect = xforms.__getitem__

            def define_prim(stage, path):
                shape = MagicMock()
                shape.AddTransformOp.return_value.Set.side_effect = lambda value: xforms.update({path: value})
                shape.GetPrim.return_value = path
                return shape

            mock_rt.geom.Xform.Define.side_effect = define_prim
            mock_rt.geom.Cube.Define.side_effect = define_prim
            mock_rt.geom.Mesh.Define.side_effect = define_prim
            def simulate_home(render):
                if mock_world.step.call_count == 196:
                    from dg_sim._physx_rig import _frames, _pose_to_mat, _robot, _targets

                    emb = drop_scene.embodiments[0]
                    root, joints, _ = _robot(emb, (None, None))
                    angles = _targets(joints, dict(zip(emb.joint_names, drop_scene.initial_robot_q[0], strict=True)))
                    for i, (name, pose) in enumerate(_frames(root, _pose_to_mat(emb.base_pose_world), joints, angles).items()):
                        xforms[f"/World/{emb.side}/robot0/link{i}_{name}"] = pose.T

            mock_world.step.side_effect = simulate_home
            return mock_world, mock_rt

        world, runtime = make_drop_runtime()
        rig = PhysxRig(runtime, drop_scene)
        with patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            rig.cold_reset()
        self.assertEqual(world.step.call_count, 217)
        removed = [call.args[0] for call in world.stage.RemovePrim.call_args_list]
        self.assertEqual(removed, [f"/World/DropWall{i}" for i in range(4)])
        self.assertIsNotNone(rig.settled_spawn_poses)
        self.assertEqual(rig.settled_spawn_poses.shape, (2, 7))
        self.assertEqual(len(rig.drop_trajectory), 6)
        j0_drive = rig.robots[0].joints[rig.robots[0].names[0]].drive.Set
        self.assertAlmostEqual(j0_drive.call_args_list[0].args[0], 180.0, places=4)
        self.assertAlmostEqual(j0_drive.call_args_list[-1].args[0], 0.0, places=4)

        world_invalid, runtime_invalid = make_drop_runtime()
        phys_ctx = world_invalid.get_physics_context.return_value
        art_view = MagicMock()
        art_view.dof_names = list(drop_scene.embodiments[0].joint_names)
        obj_view = MagicMock()
        obj_view.get_world_poses.return_value = (np.array([[0.3, 0.0, 0.05]]), np.array([[1.0, 0.0, 0.0, 0.0]]))
        removed_wall = {"done": False}
        world_invalid.stage.RemovePrim.side_effect = lambda _p: removed_wall.__setitem__("done", True)

        def fail_after_remove(_vec):
            if removed_wall["done"]:
                raise AttributeError("'Articulation' object has no attribute '_physics_view'")

        art_view.set_joint_positions.side_effect = fail_after_remove
        art_view.set_joint_position_targets.side_effect = fail_after_remove
        art_view.get_joint_positions.side_effect = AttributeError("'Articulation' object has no attribute '_physics_view'")
        runtime_invalid.Articulation = MagicMock(return_value=art_view)
        runtime_invalid.RigidPrim = MagicMock(return_value=obj_view)
        world_invalid.scene.add.side_effect = lambda prim: prim
        rig_inv = PhysxRig(runtime_invalid, drop_scene)
        with patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            snap_inv = rig_inv.cold_reset()
        self.assertIsNone(rig_inv.robots[0].art_view)
        self.assertEqual(len(rig_inv.object_views), len(drop_scene.objects))
        self.assertEqual(snap_inv.tick, 0)
        self.assertEqual(world_invalid.step.call_count, 217)
        inv_sync_calls = phys_ctx.set_physx_update_transformations_settings.call_args_list
        self.assertGreater(len(inv_sync_calls), 0)
        self.assertTrue(all(call.kwargs.get("update_to_usd") is True for call in inv_sync_calls))

        world_probe, runtime_probe = make_drop_runtime()
        phys_probe = world_probe.get_physics_context.return_value
        art_probe = MagicMock()
        art_probe.dof_names = list(drop_scene.embodiments[0].joint_names)
        art_probe.get_joint_positions.return_value = None
        runtime_probe.Articulation = MagicMock(return_value=art_probe)
        runtime_probe.RigidPrim = MagicMock(return_value=obj_view)
        world_probe.scene.add.side_effect = lambda prim: prim
        rig_probe = PhysxRig(runtime_probe, drop_scene)
        with patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            snap_probe = rig_probe.cold_reset()
        art_probe.get_joint_positions.assert_called()
        self.assertIsNone(rig_probe.robots[0].art_view)
        self.assertEqual(snap_probe.tick, 0)
        probe_sync_calls = phys_probe.set_physx_update_transformations_settings.call_args_list
        self.assertGreater(len(probe_sync_calls), 0)
        self.assertTrue(all(call.kwargs.get("update_to_usd") is True for call in probe_sync_calls))

        world_rigid, runtime_rigid = make_drop_runtime()
        phys_rigid = world_rigid.get_physics_context.return_value
        art_ok = MagicMock()
        art_ok.dof_names = list(drop_scene.embodiments[0].joint_names)
        art_ok.get_joint_positions.return_value = np.zeros((1, len(art_ok.dof_names)), dtype=np.float32)
        bad_obj_view = MagicMock()
        bad_obj_view.get_world_poses.side_effect = AttributeError("invalid rigid view")
        runtime_rigid.Articulation = MagicMock(return_value=art_ok)
        runtime_rigid.RigidPrim = MagicMock(return_value=bad_obj_view)
        world_rigid.scene.add.side_effect = lambda prim: prim
        rig_rigid = PhysxRig(runtime_rigid, drop_scene)
        with patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
            snap_rigid = rig_rigid.cold_reset()
        bad_obj_view.get_world_poses.assert_called()
        self.assertEqual(len(rig_rigid.object_views), 0)
        self.assertEqual(len(snap_rigid.object_poses), len(drop_scene.objects))
        rigid_sync_calls = phys_rigid.set_physx_update_transformations_settings.call_args_list
        self.assertGreater(len(rigid_sync_calls), 0)
        self.assertTrue(all(call.kwargs.get("update_to_usd") is True for call in rigid_sync_calls))

        for bad_meta in (
            {"drop_zone_xy_m": [[float("nan"), -0.2], [0.7, 0.2]]},
            {"drop_zone_xy_m": [[0.7, -0.2], [0.2, 0.2]]},
            {"drop_wall_height_m": 0.0},
            {"drop_settle_steps": -1},
            {"post_wall_settle_steps": True},
        ):
            bad_scene = replace(drop_scene, task_metadata={**drop_scene.task_metadata, **bad_meta})
            with self.assertRaises(InvalidContractError):
                with patch.dict("os.environ", {"AG_ROBOTS_ROOT": ""}):
                    PhysxRig(runtime, bad_scene).cold_reset()
        with self.assertRaises(InvalidContractError):
            cpu.cold_reset(replace(drop_scene, task_metadata={**drop_scene.task_metadata, "drop_zone_xy_m": [[0.7, -0.2], [0.2, 0.2]]}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "robots"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            ext_urdf = outside / "bot.urdf"
            ext_urdf.write_text('<robot name="r"><link name="a"><inertial><mass value="1.0"/></inertial></link></robot>')
            (root / "escape").symlink_to(outside)
            self.assertEqual(_robot_masses(base_scene.embodiments[0], (root / "escape" / "bot.urdf", str(root))), {})
            self.assertEqual(_robot_masses(base_scene.embodiments[0], (root / "escape" / "bot.urdf", None)), {})
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                self.assertEqual(_robot_masses(base_scene.embodiments[0], (root / "escape" / "bot.urdf", "robots")), {})
            finally:
                os.chdir(old_cwd)

    def _capture_robot_joint_prims(
        self,
        embodiment_id: str,
        *,
        task_metadata: dict[str, object] | None = None,
        arm_effort_nm: float = 50.0,
        finger_effort_nm: float = 1.2,
        source_stem: str | None = None,
        workbench: bool = False,
    ) -> tuple[object, dict[str, dict[str, object]]]:
        import xml.etree.ElementTree as ET
        from unittest.mock import MagicMock, patch

        from dg_sim import _physx_rig as physx

        joints = {
            "right_arm_joint1": physx._joint(ET.fromstring(
                f'<joint name="right_arm_joint1" type="revolute">'
                f'<parent link="base_link"/><child link="arm_link1"/><axis xyz="0 0 1"/>'
                f'<limit lower="-3.14" upper="3.14" effort="{arm_effort_nm}"/></joint>'
            )),
            "right_hand_joint1": physx._joint(ET.fromstring(
                f'<joint name="right_hand_joint1" type="revolute">'
                f'<parent link="arm_link1"/><child link="finger_link1"/><axis xyz="0 0 1"/>'
                f'<limit lower="0.0" upper="1.57" effort="{finger_effort_nm}"/></joint>'
            )),
            "right_hand_mimic1": physx._joint(ET.fromstring(
                f'<joint name="right_hand_mimic1" type="revolute">'
                f'<parent link="finger_link1"/><child link="finger_tip"/><axis xyz="0 0 1"/>'
                f'<limit lower="0.0" upper="1.57" effort="{finger_effort_nm}"/>'
                f'<mimic joint="right_hand_joint1" multiplier="1.0" offset="0.0"/></joint>'
            )),
        }
        base_scene = _build_scene(AssetRegistry.load_tier0_catalog())
        emb = types.SimpleNamespace(
            embodiment_id=embodiment_id,
            side="right",
            palm_link="arm_link1",
            fingertip_links=("finger_tip",),
            arm_dof=1,
            hand_dof=1,
            joint_names=("right_arm_joint1", "right_hand_joint1"),
            joint_limits_rad=((-3.14, 3.14), (0.0, 1.57)),
            base_pose_world=base_scene.embodiments[0].base_pose_world,
        )
        scene = types.SimpleNamespace(
            hz=120.0,
            embodiments=(emb,),
            embodiment_urdf_sha256s=("0" * 64,),
            initial_robot_q=((0.0, 0.0),),
            objects=(),
            target_indices=(0,),
            task_metadata=dict(task_metadata or {}),
            workbench_meshes={} if workbench else None,
        )
        recorded: dict[str, dict[str, object]] = {}
        rt = MagicMock()
        rt.sdf = None
        rt.Articulation = None
        rt.tools.sdfPathToInt.side_effect = iter(range(32))

        def define_revolute(_stage: object, path: str) -> MagicMock:
            name = path.rsplit("/", 1)[-1]
            info: dict[str, object] = {"armature": [], "max_force": []}
            recorded[name] = info
            api = MagicMock()
            api.GetPrim.return_value = name
            return api

        def apply_drive(prim_name: str, _axis: str) -> MagicMock:
            info = recorded[prim_name]
            drv = MagicMock()
            drv.CreateTypeAttr.side_effect = lambda v: info.__setitem__("type", v)
            drv.CreateStiffnessAttr.side_effect = lambda v: info.__setitem__("stiffness", v)
            drv.CreateDampingAttr.side_effect = lambda v: info.__setitem__("damping", v)
            drv.CreateMaxForceAttr.side_effect = lambda v: info["max_force"].append(v)
            return drv

        def apply_physx_joint(prim_name: str) -> MagicMock:
            info = recorded[prim_name]
            ph = MagicMock()
            ph.CreateMaxJointVelocityAttr.side_effect = lambda v: info.__setitem__("max_vel", v)
            ph.CreateArmatureAttr.side_effect = lambda v: info["armature"].append(v)
            return ph

        rt.physics.RevoluteJoint.Define.side_effect = define_revolute
        rt.physics.DriveAPI.Apply.side_effect = apply_drive
        rt.schema.PhysxJointAPI.Apply.side_effect = apply_physx_joint
        rig = physx.PhysxRig(rt, scene)
        rig.world = MagicMock()
        rig.stage = MagicMock()
        source = (Path(f"/robots/{source_stem}.urdf"), "/robots") if source_stem else (None, None)
        with patch.object(physx, "_robot", return_value=("base_link", joints, {})), \
             patch.object(physx, "_robot_masses", return_value={}):
            rig._build_robot(0, emb, (0.0, 0.0), source)
        return rig, recorded

    def test_passing_rigs_preserve_bit_identical_drive_parameters_and_restore_home_thresholds(self) -> None:
        import math

        passing_rigs = (
            "xhand",
            "shadow",
            "xarm7_xhand",
            "xarm7_xhand_right",
            "xarm7_xhand_2camfe_right",
            "xarm7_xhand_2camfe_left",
            "xarm7_shadow",
            "xarm7_shadow_right",
            "ur5e__straight_0deg__xhand",
            "ur5e__straight_0deg__shadow",
            "ur5e__sharpa_wrist__sharpa_wave",
            "panda__straight_0deg__xhand",
            "panda__eaas_quick_change__xhand_pro",
            "panda__sharpa_wrist__sharpa_wave",
            "panda__sharpa_wrist__shadow",
            "panda__straight_0deg__shadow",
            "panda__yaw_45deg__shadow",
            "z1__straight_0deg__xhand",
            "z1__straight_0deg__leap",
            "z1__bent_45deg__shadow",
            "z1__sharpa_wrist__shadow",
            "z1__straight_0deg__shadow",
            "z1__yaw_45deg__shadow",
            "fr3__straight_0deg__shadow",
            "kinova__straight_0deg__xhand",
            "kuka_custom__bent_45deg__shadow",
            "kuka__tilted_30deg__xhand_pro_left",
            "xarm7__straight_0deg__shadow",
            "xarm7__yaw_45deg__wuji",
            "xarm7__sharpa_wrist__unknown",
        )
        for rig_id in passing_rigs:
            for meta, smooth_expected in (
                ({"environment_id": "tabletop_v1", "smooth_drive": True}, False),
                ({}, False),
                ({"smooth_drive": True}, True),
            ):
                with self.subTest(rig_id=rig_id, meta=meta):
                    _, rec = self._capture_robot_joint_prims(
                        rig_id,
                        task_metadata=meta,
                        arm_effort_nm=50.0,
                        finger_effort_nm=1.2,
                    )
                    arm = rec["right_arm_joint1"]
                    expected_arm_kp = math.radians(2000.0 if smooth_expected else 5000.0)
                    expected_arm_kd = math.radians(95.0 if smooth_expected else 140.0)
                    expected_arm_vel = math.degrees(2.0 if smooth_expected else 3.14)
                    expected_arm_armature = [0.01] if smooth_expected else []
                    self.assertEqual(arm["type"], "acceleration")
                    self.assertEqual(arm["stiffness"], expected_arm_kp)
                    self.assertEqual(arm["damping"], expected_arm_kd)
                    self.assertEqual(arm["max_force"], [50.0])
                    self.assertEqual(arm["max_vel"], expected_arm_vel)
                    self.assertEqual(arm["armature"], expected_arm_armature)
                    for finger_name in ("right_hand_joint1", "right_hand_mimic1"):
                        finger = rec[finger_name]
                        self.assertEqual(finger["type"], "force")
                        self.assertEqual(finger["stiffness"], math.radians(5.0))
                        self.assertEqual(finger["damping"], math.radians(0.15 if smooth_expected else 0.12))
                        self.assertEqual(finger["max_force"], [0.85])
                        self.assertEqual(finger["max_vel"], math.degrees(3.0))
                        self.assertEqual(finger["armature"], [0.00035])

        for rig_id in ("xhand", "ur5e__straight_0deg__shadow", "panda__straight_0deg__xhand"):
            rig_ok, _ = self._capture_robot_joint_prims(rig_id, task_metadata={"environment_id": "tabletop_v1"})
            robot = rig_ok.robots[0]
            view_ok = types.SimpleNamespace(
                dof_names=("right_arm_joint1", "right_hand_joint1", "right_hand_mimic1"),
                pos=np.array([[9.9e-4, 0.0, 0.0]], dtype=np.float64),
                set_joint_positions=lambda vec: None,
                set_joint_velocities=lambda vec: None,
                set_joint_position_targets=lambda vec: None,
                get_joint_positions=lambda: view_ok.pos.copy(),
            )
            robot.art_view = view_ok
            robot.bind_articulation()
            steps = {"n": 0}

            def step_exact_21(render: bool) -> None:
                self.assertFalse(render)
                steps["n"] += 1
                view_ok.pos[0, 0] = 9.9e-4 if steps["n"] >= 1 else 0.0

            rig_ok.world.step.side_effect = step_exact_21
            rig_ok._restore_home()
            self.assertEqual(steps["n"], 22)

            for err_val, delta_per_tick in ((1.01e-3, 0.0), (0.0, 1.01e-3 / 120.0)):
                rig_fail, _ = self._capture_robot_joint_prims(rig_id, task_metadata={"environment_id": "tabletop_v1"})
                robot_f = rig_fail.robots[0]
                state = {"q": err_val, "sign": 1.0}
                view_f = types.SimpleNamespace(
                    dof_names=("right_arm_joint1", "right_hand_joint1", "right_hand_mimic1"),
                    set_joint_positions=lambda vec: None,
                    set_joint_velocities=lambda vec: None,
                    set_joint_position_targets=lambda vec: None,
                    get_joint_positions=lambda: np.array([[state["q"], 0.0, 0.0]], dtype=np.float64),
                )
                robot_f.art_view = view_f
                robot_f.bind_articulation()

                def step_nonconverging(render: bool, st: dict[str, float] = state, dq: float = delta_per_tick) -> None:
                    self.assertFalse(render)
                    if dq > 0.0:
                        st["q"] = dq if st["sign"] > 0.0 else 0.0
                        st["sign"] *= -1.0

                rig_fail.world.step.side_effect = step_nonconverging
                with self.assertRaisesRegex(InvalidContractError, "home convergence failed"):
                    rig_fail._restore_home()
                self.assertEqual(rig_fail.world.step.call_count, 480)

    def test_workbench_uses_modular_drives_only_for_screened_matching_assemblies(self) -> None:
        import math

        for name, gain in (
            ("xarm7__yaw_45deg__allegro_v4", 45000.0),
            ("kuka__bent_45deg__ability", 20000.0),
            ("panda__bent_45deg__shadow", 8000.0),
            ("xarm7_xhand", 5000.0),
            ("xarm7__unknown__shadow", 5000.0),
        ):
            stem = name + "_right"
            rig, prims = self._capture_robot_joint_prims(
                stem, source_stem=stem, workbench=True,
                task_metadata={"environment_id": "tabletop_v1", "right_hand": name},
            )
            self.assertIsNotNone(rig.workbench)
            self.assertEqual(prims["right_arm_joint1"]["stiffness"], math.radians(gain))
            self.assertEqual(prims["right_arm_joint1"]["max_force"], [50.0])

        with self.assertRaisesRegex(InvalidContractError, "assembly identity mismatch"):
            self._capture_robot_joint_prims(
                "xarm7__yaw_45deg__allegro_v4_right", source_stem="xarm7_xhand_right", workbench=True,
                task_metadata={"right_hand": "xarm7__yaw_45deg__allegro_v4"},
            )

    def test_screened_drive_gains_preserve_effort_and_mimic_limits(self) -> None:
        import math

        for kuka_id, src_stem, shadow_hand in (
            ("kuka__straight_0deg__xhand", None, False),
            ("kuka__bent_45deg__xhand_pro_left", None, False),
            ("kuka__straight_0deg__shadow", None, True),
            ("", "kuka__straight_0deg__xhand", False),
        ):
            _, rec = self._capture_robot_joint_prims(
                kuka_id,
                task_metadata={"environment_id": "tabletop_v1"},
                arm_effort_nm=300.0,
                source_stem=src_stem,
            )
            self.assertEqual(rec["right_arm_joint1"]["stiffness"], math.radians(20000.0))
            self.assertEqual(rec["right_arm_joint1"]["damping"], math.radians(1000.0))
            self.assertEqual(rec["right_arm_joint1"]["armature"], [0.25])
            self.assertEqual(rec["right_arm_joint1"]["max_force"], [300.0])
            expected_f_kd = math.radians(0.65 if shadow_hand else 0.12)
            expected_f_arm = [0.0025] if shadow_hand else [0.00035]
            self.assertEqual(rec["right_hand_joint1"]["stiffness"], math.radians(5.0))
            self.assertEqual(rec["right_hand_joint1"]["damping"], expected_f_kd)
            self.assertEqual(rec["right_hand_joint1"]["armature"], expected_f_arm)

        for xarm_id, effort_nm, shadow_hand in (
            ("xarm7__eaas_quick_change__xhand_pro", 20.0, False),
            ("xarm7__sharpa_wrist__sharpa_wave", 50.0, False),
            ("xarm7__straight_0deg__wuji", 30.0, False),
            ("xarm7__eaas_quick_change__shadow", 30.0, True),
        ):
            _, rec = self._capture_robot_joint_prims(
                xarm_id,
                task_metadata={"environment_id": "tabletop_v1"},
                arm_effort_nm=effort_nm,
            )
            self.assertEqual(rec["right_arm_joint1"]["stiffness"], math.radians(45000.0))
            self.assertEqual(rec["right_arm_joint1"]["damping"], math.radians(1500.0))
            self.assertEqual(rec["right_arm_joint1"]["armature"], [0.25])
            self.assertEqual(rec["right_arm_joint1"]["max_force"], [effort_nm])
            self.assertEqual(
                rec["right_hand_joint1"]["damping"],
                math.radians(0.65 if shadow_hand else 0.12),
            )

        for shadow_id in (
            "panda__bent_45deg__shadow",
            "panda__bent_90deg__shadow",
            "panda__eaas_quick_change__shadow",
            "z1__bent_90deg__shadow",
            "z1__eaas_quick_change__shadow_right",
        ):
            _, rec = self._capture_robot_joint_prims(
                shadow_id,
                task_metadata={"environment_id": "tabletop_v1"},
                arm_effort_nm=12.0,
            )
            self.assertEqual(rec["right_arm_joint1"]["stiffness"], math.radians(8000.0))
            self.assertEqual(rec["right_arm_joint1"]["damping"], math.radians(450.0))
            self.assertEqual(rec["right_arm_joint1"]["armature"], [0.08])
            for finger_name in ("right_hand_joint1", "right_hand_mimic1"):
                self.assertEqual(rec[finger_name]["stiffness"], math.radians(5.0))
                self.assertEqual(rec[finger_name]["damping"], math.radians(0.65))
                self.assertEqual(rec[finger_name]["armature"], [0.0025])

    def test_only_the_99_screened_identifiers_select_a_drive_profile(self) -> None:
        import hashlib

        from dg_sim import _physx_rig as physx

        rigs = sorted(f"{arm}__{adapter}__{hand}"
                      for (arm, adapter), hands in physx._SCREENED_HANDS.items() for hand in hands)
        self.assertEqual(len(rigs), 99)
        self.assertEqual(hashlib.sha256("\n".join(rigs).encode()).hexdigest(),
                         "3be495b78afefded4b603cef9a99e085a7642571415c6a374de37192cc3ba2c5")
        for name in rigs:
            arm, _, hand = name.split("__")
            for alias in (name, "left_" + name, name + "_right"):
                emb = types.SimpleNamespace(embodiment_id=alias)
                self.assertEqual(physx._screened_rig(emb, None), (arm, hand))
        default = types.SimpleNamespace(embodiment_id="xarm7_xhand_2camfe_right")
        self.assertIsNone(physx._screened_rig(default, Path(rigs[0] + ".urdf")))

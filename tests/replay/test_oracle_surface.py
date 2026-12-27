import hashlib
import sys
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh as tm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from cross_embodiment.cloud_grasp import clouds
from cross_embodiment.cloud_grasp.clouds import environment_pc, sample_object, world_object
from dg_assets import AssetRegistry, load_urdf_collision_geometry
from dg_contracts import BoundaryViolationError, ExecutionMode, ObservationTrack, Pose7D, TaskId
from dg_sim import DeterministicCpuSimBackend, rig_geometry
from dg_tasks import TaskCompiler
from oracle_cloud import SurfaceProjector, visual_surface


class CloudIntegration(unittest.TestCase):
    def test_full_surface_sampling_is_once_per_mesh_and_poses_refresh_on_every_action(self):
        reference = Path(clouds.__file__).read_bytes()
        self.assertEqual(hashlib.sha256(reference).hexdigest(),
                         "4955049e22896f785252aece50a76b0ee802db8634ce6be4584aa0ab414cb55d")
        scene = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            TaskId.T5, "tier0", 0, ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY)
        sim = DeterministicCpuSimBackend()
        initial = sim.cold_reset(scene)
        projector = SurfaceProjector(lambda obj: tm.creation.box(obj["bbox_extents_m"]))
        with (patch.object(clouds, "sample_object", wraps=sample_object) as sample,
              patch.object(clouds, "world_object", wraps=world_object) as world,
              patch.object(clouds, "environment_pc", wraps=environment_pc) as static):
            spec = projector.bind_episode(scene, 0)
            projector.project(scene, initial, 0, spec.budget)
            moved = sim.step(initial.q_robots, 1)
            projector.project(scene, moved, 1, spec.budget)
            self.assertEqual(sample.call_count, len(scene.objects))
            self.assertEqual(static.call_count, 1)
            self.assertEqual(world.call_count, 2 * len(scene.objects))
            for i in range(len(scene.objects)):
                self.assertIs(world.call_args_list[i].args[0], world.call_args_list[i + len(scene.objects)].args[0])

    def test_frozen_surface_functions_match_two_ticks_and_sampling_spec(self):
        protocol = tomllib.loads((ROOT / "protocols/public/oracle_cloud_v1.toml").read_text())
        compiler = TaskCompiler(AssetRegistry.load_tier0_catalog())
        scene = compiler.compile_episode(TaskId.T6, "tier0", 0, ObservationTrack.ORACLE_CLOUD,
                                         ExecutionMode.FROZEN_POLICY)
        mesh = tm.creation.box((.06, .11, .03))
        table = tm.creation.box((1.6, 1.6, .07)).apply_translation((0., 0., scene.table_height_m - .035))
        snap = DeterministicCpuSimBackend().cold_reset(scene)
        projector = SurfaceProjector(lambda obj: mesh)
        spec = projector.bind_episode(scene, 0)
        self.assertEqual(spec.control_hz, protocol["control_hz"])
        for tick in (0, 1):
            pose = Pose7D((.3, .1, .05 * tick), (0.5, .5, .5, .5))
            moved = replace(snap, tick=tick, object_poses=(pose,))
            frame = projector.project(scene, moved, tick, scene.budget)
            sensor, = frame.sensors
            expected = world_object(sample_object(mesh, 0), rig_geometry.pose_to_matrix(pose)[:3, :3], pose.xyz_m)
            self.assertEqual(sensor.target_xyz_f32le, expected.tobytes())
            self.assertEqual(sensor.environment_xyz_f32le, environment_pc([table]).tobytes())
            self.assertEqual(len(expected), protocol["target_samples"])
            self.assertFalse(frame.objects)
        with self.assertRaises(BoundaryViolationError):
            projector.project(replace(scene, episode_id="different"), snap, 0, scene.budget)

    def test_pair_dynamic_environment_and_anonymous_targets(self):
        scene = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            TaskId.T5, "tier0", 0, ObservationTrack.ORACLE_CLOUD, ExecutionMode.FROZEN_POLICY)
        snap = DeterministicCpuSimBackend().cold_reset(scene)
        projector = SurfaceProjector(lambda obj: tm.creation.box(obj["bbox_extents_m"]))
        spec = projector.bind_episode(scene, 0)
        original = projector.project(scene, snap, 0, spec.budget)
        self.assertEqual(len(original.sensors), 2)
        idx, = scene.protected_indices
        poses = list(snap.object_poses)
        poses[idx] = replace(poses[idx], xyz_m=(.11, .2, .8))
        other = projector.project(scene, replace(snap, object_poses=tuple(poses)), 0, spec.budget)
        self.assertNotEqual(original.sensors[0].environment_xyz_f32le, other.sensors[0].environment_xyz_f32le)
        self.assertEqual([f.target_xyz_f32le for f in original.sensors], [f.target_xyz_f32le for f in other.sensors])

    def test_full_visual_not_collision_is_transformed_into_anisotropic_task_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "body.urdf"
            path.write_text('<robot name="box"><link name="shape"><collision><geometry>'
                            '<box size=".1 .1 .1"/></geometry></collision><visual><origin xyz=".02 0 0"/>'
                            '<geometry><box size=".03 .05 .07"/></geometry></visual></link></robot>')
            raw = load_urdf_collision_geometry(path, allowed_root=root)
            vertices = np.array(raw.pieces[0].vertices_local_m)
            scaled = vertices * [2., 3., .5] + [.1, 0., 0.]
            mesh = visual_surface(path, root, {"mesh_pieces": (scaled,)})
            np.testing.assert_allclose(mesh.extents, [.06, .15, .035])
            np.testing.assert_allclose(mesh.bounds.mean(0), [.14, 0., 0.], atol=1e-8)
            scaled[0, 0] += .1
            with self.assertRaises(ValueError):
                visual_surface(path, root, {"mesh_pieces": (scaled,)})

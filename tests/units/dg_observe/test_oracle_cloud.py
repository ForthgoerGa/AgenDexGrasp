import struct
import unittest
from dataclasses import replace

from dg_contracts import (
    InvalidContractError, ObservationTrack, SensorFrameView, TaskId, observation_from_dict, to_json_dict,
)
from dg_observe import TrackProjector
from test_tabletop_observation import _tabletop


class OracleBoundary(unittest.TestCase):
    def setUp(self):
        scene, self.snap = _tabletop(TaskId.T5, ObservationTrack.ORACLE_CLOUD)
        self.scene = replace(scene, hz=120, table_height_m=.2, instruction="private",
                             task_metadata={"min_extract_z_m": .8})
        self.projector = TrackProjector()
        self.spec = self.projector.bind_episode(self.scene, 7)
        blob = struct.pack("<fff", .12, .25, .5) * 8192
        self.sensor = SensorFrameView("private", (3, 3, 1), "private", True,
                                      target_xyz_f32le=blob, environment_xyz_f32le=blob * 4,
                                      mass_kg={"private": .5}, instruction="private")
        self.other = replace(self.sensor, environment_xyz_f32le=b"")

    def test_live_pair_strips_scene_and_physics_even_after_reset(self):
        spec = self.spec
        self.assertEqual(spec.target_handles, ("target_0", "target_1"))
        self.assertFalse(spec.protected_handles or spec.forbidden_handles or spec.fixtures or spec.instruction)
        self.assertIsNone(spec.extraction_min_z_m)
        self.assertEqual(spec.table_height_m, 0.)
        frame = self.projector.project(self.scene, replace(self.snap, tick=4,
                                       sensor_frames=(self.sensor, self.other)), 4, self.scene.budget)
        self.assertFalse(frame.objects or frame.uncertainty)
        self.assertIsNone(frame.robot_joints[0].velocities_rad_s)
        self.assertIsNone(frame.robot_joints[0].efforts_nm)
        self.assertEqual(observation_from_dict(to_json_dict(frame)), frame)
        for i, sensor in enumerate(frame.sensors):
            self.assertEqual(sensor.camera_id, spec.target_handles[i])
            self.assertFalse(sensor.mass_kg or sensor.instruction or sensor.link_contact_forces_n)
            self.assertNotEqual(sensor.digest, "private")

    def test_invalid_cloud_cannot_fall_back_to_geometry(self):
        bad = replace(self.other, target_xyz_f32le=struct.pack("<fff", float("nan"), 1., 1.) * 8192)
        for frames in ((), (self.sensor,), (self.sensor, self.sensor), (self.sensor, bad)):
            with self.assertRaises(InvalidContractError):
                self.projector.project(self.scene, replace(self.snap, sensor_frames=frames), 0, self.scene.budget)

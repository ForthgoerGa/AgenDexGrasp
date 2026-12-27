import struct
import unittest
from dataclasses import replace

from dg_contracts import (
    BoundaryViolationError,
    InvalidContractError,
    ObservationTrack,
    Pose7D,
    SensorFrameView,
    TaskId,
    observation_from_dict,
    task_spec_from_dict,
    to_json_dict,
)
from dg_observe import TrackProjector, verify_sentinel_invariance
from dg_records import CompiledSceneSpec, SimStateSnapshot
from test_observe import _make_scene, _make_snapshot


def _tabletop(task: TaskId, track: ObservationTrack) -> tuple[CompiledSceneSpec, SimStateSnapshot]:
    scene = replace(_make_scene(track, split_name="tier0"), task_id=task)
    snap = _make_snapshot()
    if task == TaskId.T5:
        extra = dict(scene.objects[0], name="second_target", spawn_pose=(0.125, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0))
        scene = replace(scene, objects=(*scene.objects, extra), target_indices=(3, 0))
        snap = replace(snap, object_poses=(*snap.object_poses, Pose7D.from_sequence(extra["spawn_pose"])))
    else:
        right = scene.embodiments[0]
        left = replace(
            right,
            embodiment_id="xarm7_xhand_2camfe_left",
            side="left",
            joint_names=("left_joint1", "left_joint2"),
            base_pose_world=Pose7D((0.0, 0.58, 0.0), (1.0, 0.0, 0.0, 0.0)),
            palm_link="left_hand_palm_link",
            fingertip_links=("left_hand_thumb_tip",),
        )
        scene = replace(
            scene,
            embodiments=(right, left),
            embodiment_urdf_sha256s=(*scene.embodiment_urdf_sha256s, "left_secret"),
            initial_robot_q=(*scene.initial_robot_q, (0.0, 0.0)),
        )
        snap = replace(
            snap,
            q_robots=(*snap.q_robots, (-0.4, 0.6)),
            qd_robots=(*snap.qd_robots, (0.02, -0.03)),
            tau_robots=(*snap.tau_robots, (2.5, 1.2)),
        )
    cloud = SensorFrameView(
        "C01", (1, 3, 1), "view", True,
        target_mask_handle="private_mask",
        instruction="private_instruction",
        tactile_summary={"private_force": 10.0},
        target_xyz_f32le=struct.pack("<6f", 0.125, 0.0, 0.0625, 0.0, 0.0, 0.0625),
        environment_xyz_f32le=struct.pack("<3f", 0.25, 0.0, 0.0),
    )
    return scene, replace(snap, sensor_frames=(cloud,))


class TabletopProjectionTests(unittest.TestCase):
    def test_pc0_union_is_anonymous_and_independent_of_hidden_geometry(self) -> None:
        scene, snap = _tabletop(TaskId.T5, ObservationTrack.PC0)
        projector = TrackProjector()
        spec = projector.bind_episode(scene, seed=11)
        self.assertEqual(spec.target_handles, ("target",))
        self.assertFalse(spec.forbidden_handles or spec.protected_handles or spec.instruction)
        frame = projector.project(scene, snap, 0, scene.budget)
        self.assertEqual(observation_from_dict(to_json_dict(frame)), frame)
        self.assertFalse(frame.objects or frame.uncertainty)
        sensor, = frame.sensors
        self.assertEqual(sensor.target_points_world_m, ((0.125, 0.0, 0.0625), (0.0, 0.0, 0.0625)))
        self.assertEqual(sensor.environment_points_world_m, ((0.25, 0.0, 0.0),))
        self.assertIsNone(sensor.target_mask_handle)
        self.assertIsNone(sensor.instruction)
        self.assertIsNone(sensor.tactile_summary)
        alternate = replace(
            scene,
            objects=tuple(dict(o, vertices_local_m=(), bbox_extents_m=(1.0, 1.0, 1.0)) for o in scene.objects),
            target_indices=(0,),
            forbidden_indices=(1, 3),
            task_metadata={"private_target_count": 1},
        )
        self.assertTrue(verify_sentinel_invariance(scene, alternate, snap))
        changed = replace(snap, object_poses=snap.object_poses[::-1], link_forces_n=(), link_names=())
        self.assertEqual(projector.project(scene, changed, 0, scene.budget), frame)

    def test_bimanual_joint_readback_and_reset_only_pc0_cloud(self) -> None:
        for track in (ObservationTrack.PC0, ObservationTrack.G0, ObservationTrack.G1):
            with self.subTest(track=track):
                scene, snap = _tabletop(TaskId.T6, track)
                projector = TrackProjector()
                spec = projector.bind_episode(scene, seed=12)
                self.assertEqual(task_spec_from_dict(to_json_dict(spec)), spec)
                self.assertEqual(spec.robot_names, ("right", "left"))
                self.assertEqual(spec.joint_names, tuple(j for e in scene.embodiments for j in e.joint_names))
                later = replace(snap, tick=2, sim_time_s=2 / scene.hz, q_robots=((0.3, -0.1), (0.2, 0.7)))
                for seq, state in enumerate((snap, later)):
                    frame = projector.project(scene, state, seq, scene.budget)
                    self.assertEqual(tuple(j.robot_id for j in frame.robot_joints), spec.robot_names)
                    for i, joint in enumerate(frame.robot_joints):
                        self.assertEqual(joint.joint_names, scene.embodiments[i].joint_names)
                        self.assertEqual(joint.positions_rad, state.q_robots[i])
                        self.assertEqual(joint.velocities_rad_s, state.qd_robots[i])
                        self.assertIsNone(joint.efforts_nm)
                    self.assertEqual(len(frame.sensors), int(track == ObservationTrack.PC0 and seq == 0))
                    self.assertEqual(len(frame.objects), 0 if track == ObservationTrack.PC0 else len(scene.objects))

    def test_occluded_targets_still_require_a_visible_environment(self) -> None:
        for task in (TaskId.T5, TaskId.T6):
            with self.subTest(task=task):
                scene, snap = _tabletop(task, ObservationTrack.PC0)
                projector = TrackProjector()
                projector.bind_episode(scene, seed=3)
                hidden = replace(snap.sensor_frames[0], target_xyz_f32le=b"")
                frame = projector.project(scene, replace(snap, sensor_frames=(hidden,)), 0, scene.budget)
                self.assertFalse(frame.objects or frame.sensors[0].target_xyz_f32le)
                self.assertEqual(frame.sensors[0].environment_xyz_f32le, hidden.environment_xyz_f32le)
                empty = replace(hidden, environment_xyz_f32le=b"")
                with self.assertRaises(InvalidContractError):
                    projector.project(scene, replace(snap, sensor_frames=(empty,)), 0, scene.budget)

    def test_geometry_tracks_preserve_each_target_handle_and_pose_visibility(self) -> None:
        for track in (ObservationTrack.G0, ObservationTrack.G1):
            with self.subTest(track=track):
                scene, snap = _tabletop(TaskId.T5, track)
                projector = TrackProjector()
                spec = projector.bind_episode(scene, seed=8)
                self.assertEqual(len(set(spec.target_handles)), 2)
                moved = replace(snap, tick=1, sim_time_s=1 / scene.hz, object_poses=snap.object_poses[::-1])
                for seq, state in enumerate((snap, moved)):
                    frame = projector.project(scene, state, seq, scene.budget)
                    self.assertFalse(frame.sensors)
                    views = {o.handle_id: o for o in frame.objects}
                    self.assertEqual({h for h, o in views.items() if o.role == "target"}, set(spec.target_handles))
                    for handle, index in zip(spec.target_handles, scene.target_indices, strict=True):
                        view = views[handle]
                        visible = seq == 0 or track == ObservationTrack.G1
                        self.assertEqual(view.pose_world, state.object_poses[index] if visible else None)
                        obj = scene.objects[index]
                        self.assertEqual(view.vertices_local_m, obj["vertices_local_m"] if visible else None)
                        self.assertEqual(view.bbox_extents_m, obj["bbox_extents_m"] if visible else None)

    def test_same_episode_id_cannot_switch_to_live_geometry_without_rebinding(self) -> None:
        for track in (ObservationTrack.PC0, ObservationTrack.G0):
            with self.subTest(track=track):
                scene, snap = _tabletop(TaskId.T5, track)
                projector = TrackProjector()
                projector.bind_episode(scene, seed=4)
                live = replace(scene, track=ObservationTrack.G1)
                with self.assertRaises(BoundaryViolationError):
                    projector.project(live, snap, 1, scene.budget)
                with self.assertRaises(InvalidContractError):
                    projector.bind_episode(replace(live, hz=0.0), seed=4)
                with self.assertRaises(BoundaryViolationError):
                    projector.project(live, snap, 1, scene.budget)
                projector.bind_episode(live, seed=4)
                self.assertTrue(projector.project(live, snap, 1, scene.budget).objects)

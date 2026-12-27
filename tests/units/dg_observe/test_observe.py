import json
import struct
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path

from dg_contracts import (
    BoundaryViolationError,
    EmbodimentPublicSpec,
    ExecutionBudget,
    ExecutionMode,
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
from dg_records import CompiledSceneSpec, SimStateSnapshot, TrustedProjector


def _make_scene(
    track: ObservationTrack,
    *,
    episode_id: str = "ep_obs_1",
    split_name: str = "sealed-test",
    seed_commitment: str = "secret_seed_hash_1234",
    asset_id: str = "secret_asset_cube_99",
    family_id: str = "secret_family_box",
    mass_kg: float = 0.42,
    friction: float = 0.77,
    verts: tuple[tuple[float, float, float], ...] = (
        (-0.02, -0.02, -0.02),
        (0.02, 0.02, 0.02),
    ),
) -> CompiledSceneSpec:
    emb = EmbodimentPublicSpec(
        embodiment_id="xarm7_xhand_2camfe_right",
        side="right",
        base_pose_world=Pose7D((0.0, -0.58, 0.0), (1.0, 0.0, 0.0, 0.0)),
        joint_names=("right_joint1", "right_joint2"),
        joint_limits_rad=((-3.14, 3.14), (-2.0, 2.0)),
        palm_link="right_hand_palm_link",
        fingertip_links=("right_hand_thumb_tip",),
        arm_dof=1,
        hand_dof=1,
    )
    objects = (
        {
            "name": "internal_target_name",
            "asset_id": asset_id,
            "family_id": family_id,
            "group_id": "secret_grp_1",
            "split_name": split_name,
            "role": "target",
            "spawn_pose": (0.0, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0),
            "bbox_extents_m": (0.04, 0.04, 0.04),
            "vertices_local_m": verts,
            "hidden_props": {"mass_kg": mass_kg, "friction": friction, "com_x_m": 0.01},
        },
        {
            "name": "internal_forbidden_name",
            "asset_id": "secret_forbidden_mug",
            "family_id": "secret_family_mug",
            "group_id": "secret_grp_2",
            "split_name": split_name,
            "role": "forbidden",
            "spawn_pose": (0.15, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0),
            "bbox_extents_m": (0.08, 0.08, 0.08),
            "vertices_local_m": ((-0.04, -0.04, -0.04), (0.04, 0.04, 0.04)),
            "hidden_props": {"mass_kg": 0.99, "friction": 0.21},
        },
        {
            "name": "internal_protected_name",
            "asset_id": "secret_protected_nut",
            "family_id": "secret_family_nut",
            "group_id": "secret_grp_3",
            "split_name": split_name,
            "role": "protected",
            "spawn_pose": (-0.15, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0),
            "bbox_extents_m": (0.02, 0.02, 0.02),
            "vertices_local_m": ((-0.01, -0.01, -0.01), (0.01, 0.01, 0.01)),
            "hidden_props": {"mass_kg": 0.05, "friction": 0.44},
        },
    )
    return CompiledSceneSpec(
        episode_id=episode_id,
        task_id=TaskId.T4,
        track=track,
        mode=ExecutionMode.FROZEN_POLICY,
        split_name=split_name,
        split_digest="secret_split_digest",
        seed_commitment=seed_commitment,
        hz=120.0,
        hold_s=1.0,
        max_steps=480,
        table_height_m=0.0,
        embodiments=(emb,),
        embodiment_urdf_sha256s=("urdf_digest_secret",),
        initial_robot_q=((0.0, 0.0),),
        objects=objects,
        target_indices=(0,),
        forbidden_indices=(1,),
        protected_indices=(2,),
        budget=ExecutionBudget(max_steps=480, max_actions=40, max_wall_s=30.0),
        instruction="Pick up the target object cleanly.",
        task_metadata={"hidden_secret": "do_not_leak"},
    )


def _make_snapshot(tick: int = 0) -> SimStateSnapshot:
    return SimStateSnapshot(
        tick=tick,
        sim_time_s=tick / 120.0,
        q_robots=((0.1, 0.2),),
        qd_robots=((0.01, -0.02),),
        tau_robots=((1.2, 0.5),),
        object_poses=(
            Pose7D((0.0, 0.0, 0.03 + 0.01 * tick), (1.0, 0.0, 0.0, 0.0)),
            Pose7D((0.15, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0)),
            Pose7D((-0.15, 0.0, 0.02), (1.0, 0.0, 0.0, 0.0)),
        ),
        link_forces_n=((0.0, 0.0, 0.0), (0.0, 0.5, 4.1)),
        link_names=("right_hand_palm_link", "right_hand_thumb_tip"),
        sensor_frames=(
            SensorFrameView("cam_front", (64, 64, 4), f"digest_tick_{tick}", depth_available=True),
        ),
        penetration_m=0.0,
    )


def _sensor_sample(track, snapshot):
    if track != ObservationTrack.ORACLE_CLOUD:
        return snapshot
    frame = replace(snapshot.sensor_frames[0], target_xyz_f32le=bytes(8192 * 12),
                    environment_xyz_f32le=bytes(32768 * 12))
    return replace(snapshot, sensor_frames=(frame,))


class ObserveTest(unittest.TestCase):
    def test_robot_link_forces_only_on_g1_physics(self):
        tracks = Path(__file__).resolve().parents[3] / "protocols/tracks/g1_physics.toml"
        fields = set(tomllib.loads(tracks.read_text(encoding="utf-8"))["tracks"]["G1"]["physics_fields"])
        metadata = {"camera_id", "shape", "digest", "depth_available", "target_mask_handle",
                    "instruction", "tactile_summary"}
        snap = _make_snapshot()
        excluded = ("table", "/World/Table", "/World/Table/top", "/World/Fixture/roof",
                    "/World/TargetSupport/pad", "/World/Object0/mesh")
        state = replace(snap, link_names=snap.link_names + excluded,
                        link_forces_n=snap.link_forces_n + ((1., 2., 3.),) * len(excluded),
                        hand_upward_force_n=(1.,), hand_net_force_n=(2.,), hand_contact_targets=((0,),),
                        linear_velocity_m_s=((0., 0., 0.),) * 3, external_support_n=(0.,) * 3,
                        fixture_contact_n=(0.,) * 3,
                        sensor_frames=(replace(snap.sensor_frames[0], environment_xyz_f32le=bytes(12)),))
        for track in ObservationTrack:
            with self.subTest(track=track):
                scene = _make_scene(track)
                projector = TrackProjector()
                projector.bind_episode(scene, 13)
                obs = projector.project(scene, _sensor_sample(track, state), 0, scene.budget)
                wire = to_json_dict(obs)
                self.assertEqual(observation_from_dict(wire), obs)
                if track == ObservationTrack.G1:
                    sensor, = wire["sensors"]
                    self.assertEqual(sensor["camera_id"], "g1_physics")
                    self.assertEqual(set(sensor), metadata | fields)
                    self.assertEqual(projector.project(scene, snap, 0, scene.budget).sensors, ())
                    self.assertEqual(obs.sensors[0].link_contact_forces_n,
                                     dict(zip(snap.link_names, snap.link_forces_n, strict=True)))
                    self.assertTrue(verify_sentinel_invariance(scene, _make_scene(track, friction=.15), state))
                else:
                    for sensor in wire["sensors"]:
                        self.assertFalse(fields.intersection(sensor))
                    self.assertNotIn("link_contact_forces_n", json.dumps(wire))
                    for sensor in obs.sensors:
                        self.assertEqual(sensor.link_contact_forces_n, {})

    def test_pc0_initial_target_and_environment(self):
        proj = TrackProjector()
        scene = _make_scene(ObservationTrack.PC0)
        public = proj.bind_episode(scene, seed=17)
        self.assertEqual(public.target_handles, ("target",))
        self.assertFalse(public.forbidden_handles or public.protected_handles)
        cloud = SensorFrameView(
            "C01", (1, 2, 1), "abc", True, target_xyz_f32le=struct.pack("<fff", 0.5, 0.0, 0.125),
            environment_xyz_f32le=struct.pack("<fff", 0.25, 0.0, 0.0),
        )
        for frames in ((), (cloud, cloud), (replace(cloud, environment_xyz_f32le=b""),)):
            with self.assertRaises(InvalidContractError):
                proj.project(scene, replace(_make_snapshot(), sensor_frames=frames), 0, scene.budget)
        snap = replace(_make_snapshot(), sensor_frames=(cloud,))
        frame = proj.project(scene, snap, 0, scene.budget)
        self.assertEqual(observation_from_dict(to_json_dict(frame)), frame)
        self.assertEqual(frame.sensors[0].target_points_world_m, ((0.5, 0.0, 0.125),))
        self.assertEqual(frame.sensors[0].environment_points_world_m, ((0.25, 0.0, 0.0),))
        self.assertEqual(frame.objects, ())
        hidden = replace(snap, sensor_frames=(replace(cloud, target_xyz_f32le=b""),))
        unseen = proj.project(scene, hidden, 0, scene.budget)
        self.assertEqual(observation_from_dict(to_json_dict(unseen)), unseen)
        self.assertEqual(unseen.sensors[0].target_points_world_m, ())
        self.assertEqual(unseen.sensors[0].environment_points_world_m, cloud.environment_points_world_m)
        for tick, seq in ((1, 0), (0, 1), (1, 1)):
            later = proj.project(scene, replace(snap, tick=tick), seq, scene.budget)
            self.assertFalse(later.sensors or later.objects)
            self.assertTrue(later.robot_joints)

    def test_oracle_contacts_and_motion_use_only_public_handles(self):
        state = replace(_make_snapshot(2), hand_upward_force_n=(1.2,), hand_net_force_n=(1.8,),
                        hand_contact_targets=((0, 2),), linear_velocity_m_s=((0., 0., .5), (0., 0., 0.), (0., 0., 0.)),
                        external_support_n=(.2, 1., 2.), fixture_contact_n=(.1, 0., 0.))
        for track in (ObservationTrack.G1, ObservationTrack.G0, ObservationTrack.V_M, ObservationTrack.REAL):
            scene = _make_scene(track, split_name="train")
            projector = TrackProjector()
            spec = projector.bind_episode(scene, 13)
            frame = projector.project(scene, state, 1, scene.budget)
            wire = json.dumps(to_json_dict(frame))
            self.assertNotIn("secret_", wire)
            self.assertNotIn("friction", wire)
            if track != ObservationTrack.G1:
                self.assertNotIn("hand_contact_targets", wire)
                self.assertNotIn("mass_kg", wire)
                continue
            self.assertEqual(observation_from_dict(json.loads(wire)), frame)
            physics, = frame.sensors
            self.assertEqual(physics.hand_upward_force_n, {"right": 1.2})
            self.assertEqual(physics.hand_net_force_n, {"right": 1.8})
            target, = spec.target_handles
            self.assertEqual(set(physics.hand_contact_targets["right"]), {target, *spec.protected_handles})
            self.assertEqual(physics.mass_kg[target], .42)
            self.assertEqual(physics.linear_velocity_m_s[target], (0., 0., .5))
            self.assertEqual(physics.external_support_n[target], .2)
            self.assertEqual(physics.fixture_contact_n[target], .1)

    def test_opaque_handle_shuffling_and_all_tracks(self):
        proj = TrackProjector()
        self.assertIsInstance(proj, TrustedProjector)

        scene_g0 = _make_scene(ObservationTrack.G0)
        with self.assertRaises(BoundaryViolationError):
            proj.project(scene_g0, _make_snapshot(0), 0, scene_g0.budget)

        spec_g0 = proj.bind_episode(scene_g0, seed=17)
        self.assertEqual(task_spec_from_dict(to_json_dict(spec_g0)), spec_g0)
        self.assertEqual(len(spec_g0.target_handles), 1)
        self.assertEqual(
            {spec_g0.target_handles[0], spec_g0.forbidden_handles[0], spec_g0.protected_handles[0]},
            {"obj_0", "obj_1", "obj_2"},
        )

        f0 = proj.project(scene_g0, _make_snapshot(0), 0, scene_g0.budget)
        f0_nonzero_tick = proj.project(scene_g0, _make_snapshot(1), 0, scene_g0.budget)
        f1 = proj.project(scene_g0, _make_snapshot(5), 1, scene_g0.budget)
        self.assertEqual(observation_from_dict(to_json_dict(f0)), f0)
        self.assertEqual(observation_from_dict(to_json_dict(f1)), f1)
        self.assertEqual(tuple(o.handle_id for o in f0.objects), ("obj_0", "obj_1", "obj_2"))
        self.assertTrue(all(o.vertices_local_m is not None and o.pose_world is not None for o in f0.objects))
        self.assertTrue(all(o.vertices_local_m is None and o.pose_world is None for o in f0_nonzero_tick.objects))
        self.assertTrue(all(o.vertices_local_m is None and o.pose_world is None for o in f1.objects))

        scene_g1 = _make_scene(ObservationTrack.G1)
        proj_g1 = TrackProjector()
        spec_g1 = proj_g1.bind_episode(scene_g1, seed=17)
        g1_f1 = proj_g1.project(scene_g1, _make_snapshot(5), 1, scene_g1.budget)
        self.assertTrue(all(o.vertices_local_m is not None and o.pose_world is not None for o in g1_f1.objects))
        target_view = [o for o in g1_f1.objects if o.handle_id == spec_g1.target_handles[0]][0]
        self.assertAlmostEqual(target_view.pose_world.xyz_m[2], 0.08)

        dumped_g1 = json.dumps(to_json_dict(g1_f1)) + json.dumps(to_json_dict(spec_g1))
        for secret in (
            "secret_asset_cube_99",
            "secret_family_box",
            "sealed-test",
            "secret_seed_hash_1234",
            "internal_target_name",
            "mass_kg",
            "friction",
            "link_forces_n",
            "4.1",
            "do_not_leak",
        ):
            self.assertNotIn(secret, dumped_g1)

        scene_vm = _make_scene(ObservationTrack.V_M)
        proj_vm = TrackProjector()
        spec_vm = proj_vm.bind_episode(scene_vm, seed=17)
        self.assertEqual(spec_vm.forbidden_handles, ())
        self.assertEqual(spec_vm.protected_handles, ())
        vm_f = proj_vm.project(scene_vm, _make_snapshot(2), 1, scene_vm.budget)
        self.assertEqual(vm_f.objects, ())
        self.assertEqual(len(vm_f.sensors), 1)
        self.assertTrue(vm_f.sensors[0].depth_available)
        self.assertEqual(vm_f.sensors[0].target_mask_handle, spec_vm.target_handles[0])
        self.assertIsNone(vm_f.sensors[0].instruction)
        self.assertIsNone(vm_f.sensors[0].tactile_summary)

        scene_vl = _make_scene(ObservationTrack.V_L)
        proj_vl = TrackProjector()
        proj_vl.bind_episode(scene_vl, seed=17)
        vl_f = proj_vl.project(scene_vl, _make_snapshot(2), 1, scene_vl.budget)
        self.assertEqual(vl_f.objects, ())
        self.assertIsNone(vl_f.sensors[0].target_mask_handle)
        self.assertEqual(vl_f.sensors[0].instruction, scene_vl.instruction)
        self.assertIsNone(vl_f.sensors[0].tactile_summary)

        scene_real = _make_scene(ObservationTrack.REAL)
        proj_real = TrackProjector(include_tactile_on_real=True)
        proj_real.bind_episode(scene_real, seed=17)
        real_f = proj_real.project(scene_real, _make_snapshot(2), 1, scene_real.budget)
        self.assertEqual(real_f.objects, ())
        self.assertIsNotNone(real_f.sensors[0].tactile_summary)
        self.assertAlmostEqual(real_f.sensors[0].tactile_summary["total_fz_n"], 4.1)

        proj_real_notac = TrackProjector(include_tactile_on_real=False)
        proj_real_notac.bind_episode(scene_real, seed=17)
        real_notac_f = proj_real_notac.project(scene_real, _make_snapshot(2), 1, scene_real.budget)
        self.assertIsNone(real_notac_f.sensors[0].tactile_summary)

    def test_real_tactile_summary_ignores_target_support_channels(self):
        scene = _make_scene(ObservationTrack.REAL)
        projector = TrackProjector()
        projector.bind_episode(scene, seed=17)
        snap = _make_snapshot(2)

        def tactile(snapshot):
            return projector.project(scene, snapshot, 1, scene.budget).sensors[0].tactile_summary

        name = "/World/TargetSupport/fixture"
        force = (50., 0., 10.)
        self.assertEqual(tactile(replace(snap, link_names=(*snap.link_names, name),
                                         link_forces_n=(*snap.link_forces_n, force))), tactile(snap))
        self.assertIsNone(tactile(replace(snap, link_names=(name,), link_forces_n=(force,))))
        self.assertEqual(tactile(replace(snap, link_names=())), tactile(snap))

    def test_sentinel_invariance_helper(self):
        snap = _make_snapshot(3)
        for track in ObservationTrack:
            scene_a = _make_scene(
                track,
                episode_id="ep_a",
                split_name="train",
                seed_commitment="seed_a",
                asset_id="asset_alpha",
                family_id="fam_alpha",
                mass_kg=0.11,
                friction=0.22,
            )
            scene_b = _make_scene(
                track,
                episode_id="ep_b",
                split_name="sealed-test",
                seed_commitment="seed_b",
                asset_id="asset_omega",
                family_id="fam_omega",
                mass_kg=9.88,
                friction=1.45,
            )
            with self.subTest(track=track):
                self.assertTrue(verify_sentinel_invariance(scene_a, scene_b, _sensor_sample(track, snap), seed=9, obs_seq=0))
                self.assertTrue(verify_sentinel_invariance(scene_a, scene_b, _sensor_sample(track, snap), seed=9, obs_seq=2))

        g1_a = _make_scene(ObservationTrack.G1)
        g1_bad = _make_scene(
            ObservationTrack.G1,
            verts=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        )
        with self.assertRaises(BoundaryViolationError):
            verify_sentinel_invariance(g1_a, g1_bad, snap, seed=9, obs_seq=0)

        vl_a = _make_scene(ObservationTrack.V_L)
        vl_bad = replace(vl_a, instruction="Different instruction")
        with self.assertRaises(BoundaryViolationError):
            verify_sentinel_invariance(vl_a, vl_bad, snap, seed=9, obs_seq=0)

    def test_confined_fixtures_visible_on_g1_and_hidden_on_sensor_tracks(self):
        meta = {
            "confined_fixtures": [
                {"name": "roof", "center_m": [0.66, 0.0, 0.28], "size_m": [0.38, 0.48, 0.02]},
            ],
            "extraction_box_aabb_m": [[0.48, -0.22, 0.02], [0.84, 0.22, 0.27]],
            "min_extract_z_m": 0.255,
        }
        for track in (ObservationTrack.G0, ObservationTrack.G1):
            with self.subTest(track=track):
                scene = replace(_make_scene(track), task_metadata=meta)
                spec = TrackProjector().bind_episode(scene, seed=1)
                self.assertEqual(len(spec.fixtures), 1)
                self.assertEqual(spec.fixtures[0].handle_id, "fixture_0")
                self.assertEqual(spec.extraction_aabb_m, ((0.48, -0.22, 0.02), (0.84, 0.22, 0.27)))
                self.assertEqual(spec.extraction_min_z_m, 0.255)

        for track in (ObservationTrack.ORACLE_CLOUD, ObservationTrack.PC0, ObservationTrack.V_M, ObservationTrack.V_L, ObservationTrack.REAL):
            with self.subTest(track=track):
                scene = replace(_make_scene(track), task_metadata=meta)
                spec = TrackProjector().bind_episode(scene, seed=1)
                self.assertEqual(spec.fixtures, ())
                self.assertIsNone(spec.extraction_aabb_m)
                self.assertIsNone(spec.extraction_min_z_m)

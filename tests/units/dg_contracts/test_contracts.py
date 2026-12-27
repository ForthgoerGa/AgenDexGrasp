import math
import unittest

from dg_contracts import (
    ActionChunk,
    ActionReceipt,
    BoundaryViolationError,
    BudgetExceededError,
    EmbodimentPublicSpec,
    EpisodeVerdictSummary,
    ExecutionBudget,
    ExecutionMode,
    InvalidContractError,
    JointState,
    KinematicJointSpec,
    ObjectGeometryView,
    ObservationFrame,
    ObservationTrack,
    Pose7D,
    ReplayTokenError,
    SensorFrameView,
    StaleObservationError,
    TaskId,
    TaskPublicSpec,
    UnauthorizedToolError,
    action_chunk_from_dict,
    action_receipt_from_dict,
    observation_from_dict,
    observation_receipt,
    sensor_view_from_dict,
    task_spec_from_dict,
    to_json_dict,
    verdict_summary_from_dict,
)


class ContractsTest(unittest.TestCase):
    def test_link_contact_forces_normalize_and_roundtrip_legacy_frames(self):
        frame = SensorFrameView("g1_physics", (1, 1, 1), "digest", link_contact_forces_n={"tip": (1, -2.5, 0)})
        wire = to_json_dict(frame)
        self.assertEqual(wire["link_contact_forces_n"], {"tip": [1., -2.5, 0.]})
        restored = sensor_view_from_dict(wire)
        self.assertEqual(restored, frame)
        self.assertTrue(all(type(v) is float for v in restored.link_contact_forces_n["tip"]))
        del wire["link_contact_forces_n"]
        self.assertEqual(sensor_view_from_dict(wire).link_contact_forces_n, {})

    def test_invalid_link_contact_forces_rejected_before_coercion(self):
        for forces in ({"": (0, 0, 0)}, {1: (0, 0, 0)}, {"tip": (1, 2)}, {"tip": (1, 2, 3, 4)},
                       {"tip": (1, math.nan, 2)}, {"tip": (math.inf, 0, 0)}, {"tip": (0, 0, True)}):
            with self.subTest(forces=forces), self.assertRaises(InvalidContractError):
                sensor_view_from_dict({"camera_id": "g1_physics", "shape": [1, 1, 1], "digest": "abc",
                                       "link_contact_forces_n": forces})

    def test_receipt_distinguishes_surface_partitions_and_preserves_other_tracks(self):
        def frame(n, track):
            sensor = SensorFrameView("target_0", (1, 1, 3), "same", target_xyz_f32le=bytes(n),
                                     environment_xyz_f32le=bytes(48 - n))
            return ObservationFrame(0, 0., track, "sensor", True, {}, (), (), (sensor,), ExecutionBudget(1, 1, 1.))

        a, b = (frame(n, ObservationTrack.ORACLE_CLOUD) for n in (12, 24))
        self.assertNotEqual(observation_receipt(a), observation_receipt(b))
        camera = frame(12, ObservationTrack.PC0)
        self.assertEqual(observation_receipt(camera), to_json_dict(camera))
        self.assertEqual(observation_from_dict(to_json_dict(a)), a)

    def test_pose_validation_and_roundtrip(self):
        pose = Pose7D((0.1, -0.2, 0.3), (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(Pose7D.from_sequence(pose.to_tuple()), pose)
        with self.assertRaises(InvalidContractError):
            Pose7D((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(InvalidContractError):
            Pose7D((math.nan, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    def test_joint_and_action_validation(self):
        js = JointState("right", ("j1", "j2"), (0.0, 0.5), (0.0, 0.0), (0.1, 0.2))
        self.assertEqual(js.robot_id, "right")
        with self.assertRaises(InvalidContractError):
            JointState("right", ("j1", "j1"), (0.0, 0.0))
        with self.assertRaises(InvalidContractError):
            ActionChunk("a1", 0, ((0.1, 0.2), (0.1,)), 0.1)
        with self.assertRaises(InvalidContractError):
            ActionChunk("a1", 0, ((0.1, 0.2),), 0.0)
        with self.assertRaises(InvalidContractError):
            ActionChunk("a1", 0, ((0.1, 0.2),), 0.1, ())
        with self.assertRaises(InvalidContractError):
            EmbodimentPublicSpec(
                embodiment_id="bad_dof",
                side="right",
                base_pose_world=Pose7D((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                joint_names=("j1",),
                joint_limits_rad=((-1.0, 1.0),),
                palm_link="right_hand_palm_link",
                fingertip_links=(),
                arm_dof=-1,
                hand_dof=2,
            )

    def test_json_serde_roundtrip(self):
        budget = ExecutionBudget(max_steps=120, max_actions=8, max_wall_s=5.0, max_tokens=100, max_tool_calls=12)
        emb = EmbodimentPublicSpec(
            embodiment_id="xarm7_xhand_2camfe_right",
            side="right",
            base_pose_world=Pose7D((0.0, -0.5, 0.0), (1.0, 0.0, 0.0, 0.0)),
            joint_names=("j1", "j2"),
            joint_limits_rad=((-1.0, 1.0), (-0.5, 0.5)),
            palm_link="right_hand_palm_link",
            fingertip_links=("right_hand_thumb_tip",),
            arm_dof=1,
            hand_dof=1,
        )
        spec = TaskPublicSpec(
            task_id=TaskId.T1,
            episode_handle="ep_001",
            target_handles=("obj_a",),
            forbidden_handles=(),
            protected_handles=("obj_c",),
            robot_names=("right",),
            joint_names=("j1", "j2"),
            joint_limits_rad=((-1.0, 1.0), (-0.5, 0.5)),
            control_hz=120.0,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
            budget=budget,
            embodiments=(emb,),
            instruction="grasp target",
            table_height_m=0.0,
        )
        self.assertEqual(task_spec_from_dict(to_json_dict(spec)), spec)

        obs = ObservationFrame(
            obs_seq=0,
            sim_time_s=0.0,
            track=ObservationTrack.G1,
            source="cpu_double",
            valid=True,
            uncertainty={"pose_m": 0.0},
            robot_joints=(JointState("right", ("j1", "j2"), (0.0, 0.1)),),
            objects=(ObjectGeometryView("obj_a", ((0.0, 0.0, 0.0),), Pose7D((0.3, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0)), "target"),),
            sensors=(SensorFrameView("cam_front", (64, 64, 3), "abc123", True),),
            remaining_budget=budget,
        )
        self.assertEqual(observation_from_dict(to_json_dict(obs)), obs)

        chunk = ActionChunk("act_0", 0, ((0.1, 0.2), (0.2, 0.3)), 0.1, ("right",), ("j1", "j2"))
        self.assertEqual(action_chunk_from_dict(to_json_dict(chunk)), chunk)

        receipt = ActionReceipt("act_0", True, 12, "applied")
        self.assertEqual(action_receipt_from_dict(to_json_dict(receipt)), receipt)

        verdict = EpisodeVerdictSummary("ep_001", TaskId.T1, True, "success", False, 120, {"min_lift_m": 0.15})
        self.assertEqual(verdict_summary_from_dict(to_json_dict(verdict)), verdict)

    def test_exception_hierarchy(self):
        for exc_cls in (BudgetExceededError, StaleObservationError, ReplayTokenError, UnauthorizedToolError):
            self.assertTrue(issubclass(exc_cls, BoundaryViolationError))

    def test_kinematic_joints_and_confined_fixtures_roundtrip(self):
        joints = (
            KinematicJointSpec(
                name="j1", parent="base", child="l1", joint_type="revolute",
                origin_xyz_m=(0.0, 0.0, 0.267), origin_rpy_rad=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0), limits_rad=(-3.14, 3.14), velocity_limit_rad_s=3.14,
            ),
            KinematicJointSpec(
                name="mount", parent="l1", child="palm", joint_type="fixed",
                origin_xyz_m=(0.0475, -0.0014, 0.07), origin_rpy_rad=(1.57, 0.0, 1.57),
            ),
            KinematicJointSpec(
                name="f1", parent="palm", child="tip", joint_type="revolute",
                origin_xyz_m=(0.0065, 0.004, 0.1082), origin_rpy_rad=(0.0, 0.0, 0.0),
                axis=(0.0, 1.0, 0.0), limits_rad=(0.0, 1.9), velocity_limit_rad_s=3.0,
                mimic_joint=None,
            ),
        )
        emb = EmbodimentPublicSpec(
            embodiment_id="xarm7_xhand_right", side="right",
            base_pose_world=Pose7D((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            joint_names=("j1", "f1"), joint_limits_rad=((-3.14, 3.14), (0.0, 1.9)),
            palm_link="palm", fingertip_links=("tip",), arm_dof=1, hand_dof=1,
            kinematic_joints=joints,
            link_collision_spheres=(("l1", (0.0, 0.0, 0.05), 0.045), ("palm", (0.0, 0.0, 0.04), 0.032)),
        )
        with self.assertRaises(InvalidContractError):
            EmbodimentPublicSpec(
                embodiment_id="xarm7_xhand_right", side="right",
                base_pose_world=Pose7D((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                joint_names=("j1", "f1"), joint_limits_rad=((-3.14, 3.14), (0.0, 1.9)),
                palm_link="palm", fingertip_links=("tip",), arm_dof=1, hand_dof=1,
                link_collision_spheres=(("l1", (0.0, 0.0, 0.0), 0.0),),
            )
        fixture = ObjectGeometryView(
            "fixture_0", pose_world=Pose7D((0.66, 0.0, 0.28), (1.0, 0.0, 0.0, 0.0)),
            role="fixture", bbox_extents_m=(0.38, 0.48, 0.02),
        )
        spec = TaskPublicSpec(
            task_id=TaskId.T7, episode_handle="ep_t7", target_handles=("obj_0",),
            forbidden_handles=(), protected_handles=(), robot_names=("right",),
            joint_names=("j1", "f1"), joint_limits_rad=((-3.14, 3.14), (0.0, 1.9)),
            control_hz=120.0, track=ObservationTrack.G1, mode=ExecutionMode.FROZEN_POLICY,
            budget=ExecutionBudget(660, 55, 30.0), embodiments=(emb,),
            fixtures=(fixture,),
            extraction_aabb_m=((0.48, -0.22, 0.02), (0.84, 0.22, 0.27)),
            extraction_min_z_m=0.255,
        )
        self.assertEqual(task_spec_from_dict(to_json_dict(spec)), spec)
        with self.assertRaises(InvalidContractError):
            KinematicJointSpec("bad", "a", "b", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                               axis=(0.0, 0.0, 0.0))
        with self.assertRaises(InvalidContractError):
            KinematicJointSpec("badv", "a", "b", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                               velocity_limit_rad_s=-1.0)

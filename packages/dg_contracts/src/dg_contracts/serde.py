import base64
from dataclasses import replace
from hashlib import sha256
from enum import Enum
from typing import Any

from .types import (
    ActionChunk,
    ActionReceipt,
    EmbodimentPublicSpec,
    EpisodeVerdictSummary,
    ExecutionBudget,
    ExecutionMode,
    JointState,
    KinematicJointSpec,
    ObjectGeometryView,
    ObservationFrame,
    ObservationTrack,
    Pose7D,
    SensorFrameView,
    TaskId,
    TaskPublicSpec,
)


def observation_receipt(frame: ObservationFrame) -> dict[str, Any]:
    """Commit both buffers of each live surface without duplicating raw point streams."""
    if frame.track != ObservationTrack.ORACLE_CLOUD:
        return to_json_dict(frame)
    sensors = tuple(replace(s, target_xyz_f32le=b"", environment_xyz_f32le=b"") for s in frame.sensors)
    payload = to_json_dict(replace(frame, sensors=sensors))
    for view, sensor in zip(payload["sensors"], frame.sensors, strict=True):
        view["xyz_receipt"] = {
            name: {"bytes": len(blob), "sha256": sha256(blob).hexdigest()}
            for name, blob in (("target", sensor.target_xyz_f32le), ("environment", sensor.environment_xyz_f32le))
        }
    return payload


def to_json_dict(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Pose7D):
        return {"xyz_m": list(value.xyz_m), "quat_wxyz": list(value.quat_wxyz)}
    if isinstance(value, JointState):
        return {
            "robot_id": value.robot_id,
            "joint_names": list(value.joint_names),
            "positions_rad": list(value.positions_rad),
            "velocities_rad_s": (
                list(value.velocities_rad_s) if value.velocities_rad_s is not None else None
            ),
            "efforts_nm": list(value.efforts_nm) if value.efforts_nm is not None else None,
        }
    if isinstance(value, ObjectGeometryView):
        return {
            "handle_id": value.handle_id,
            "vertices_local_m": (
                [list(pt) for pt in value.vertices_local_m]
                if value.vertices_local_m is not None
                else None
            ),
            "pose_world": to_json_dict(value.pose_world) if value.pose_world is not None else None,
            "role": value.role,
            "bbox_extents_m": (
                list(value.bbox_extents_m) if value.bbox_extents_m is not None else None
            ),
        }
    if isinstance(value, SensorFrameView):
        return {
            "camera_id": value.camera_id,
            "shape": list(value.shape),
            "digest": value.digest,
            "depth_available": value.depth_available,
            "target_mask_handle": value.target_mask_handle,
            "instruction": value.instruction,
            "tactile_summary": value.tactile_summary,
            **({
                "hand_upward_force_n": value.hand_upward_force_n,
                "hand_net_force_n": value.hand_net_force_n,
                "hand_contact_targets": {k: list(v) for k, v in value.hand_contact_targets.items()},
                "mass_kg": value.mass_kg,
                "linear_velocity_m_s": {k: list(v) for k, v in value.linear_velocity_m_s.items()},
                "external_support_n": value.external_support_n,
                "fixture_contact_n": value.fixture_contact_n,
                "link_contact_forces_n": {k: list(v) for k, v in value.link_contact_forces_n.items()},
            } if value.camera_id == "g1_physics" else {}),
            **({
                "target_xyz_f32le": base64.b64encode(value.target_xyz_f32le).decode("ascii"),
                "environment_xyz_f32le": base64.b64encode(value.environment_xyz_f32le).decode("ascii"),
            } if value.target_xyz_f32le or value.environment_xyz_f32le else {}),
        }
    if isinstance(value, ExecutionBudget):
        return {
            "max_steps": value.max_steps,
            "max_actions": value.max_actions,
            "max_wall_s": value.max_wall_s,
            "max_tokens": value.max_tokens,
            "max_tool_calls": value.max_tool_calls,
        }
    if isinstance(value, ObservationFrame):
        return {
            "obs_seq": value.obs_seq,
            "sim_time_s": value.sim_time_s,
            "track": value.track.value,
            "source": value.source,
            "valid": value.valid,
            "uncertainty": dict(value.uncertainty),
            "robot_joints": [to_json_dict(r) for r in value.robot_joints],
            "objects": [to_json_dict(o) for o in value.objects],
            "sensors": [to_json_dict(s) for s in value.sensors],
            "remaining_budget": to_json_dict(value.remaining_budget),
        }
    if isinstance(value, ActionChunk):
        return {
            "action_id": value.action_id,
            "obs_seq": value.obs_seq,
            "targets_rad": [list(row) for row in value.targets_rad],
            "duration_s": value.duration_s,
            "robot_ids": list(value.robot_ids),
            "joint_names": list(value.joint_names),
        }
    if isinstance(value, ActionReceipt):
        return {
            "action_id": value.action_id,
            "accepted": value.accepted,
            "applied_tick": value.applied_tick,
            "reason": value.reason,
        }
    if isinstance(value, KinematicJointSpec):
        return {
            "name": value.name,
            "parent": value.parent,
            "child": value.child,
            "joint_type": value.joint_type,
            "origin_xyz_m": list(value.origin_xyz_m),
            "origin_rpy_rad": list(value.origin_rpy_rad),
            "axis": list(value.axis),
            "limits_rad": list(value.limits_rad) if value.limits_rad is not None else None,
            "velocity_limit_rad_s": value.velocity_limit_rad_s,
            "mimic_joint": value.mimic_joint,
            "mimic_multiplier": value.mimic_multiplier,
            "mimic_offset_rad": value.mimic_offset_rad,
        }
    if isinstance(value, EmbodimentPublicSpec):
        return {
            "embodiment_id": value.embodiment_id,
            "side": value.side,
            "base_pose_world": to_json_dict(value.base_pose_world),
            "joint_names": list(value.joint_names),
            "joint_limits_rad": [list(pair) for pair in value.joint_limits_rad],
            "palm_link": value.palm_link,
            "fingertip_links": list(value.fingertip_links),
            "arm_dof": value.arm_dof,
            "hand_dof": value.hand_dof,
            **(
                {"kinematic_joints": [to_json_dict(j) for j in value.kinematic_joints]}
                if value.kinematic_joints
                else {}
            ),
            **(
                {
                    "link_collision_spheres": [
                        {"link": link, "center_m": list(center), "radius_m": radius}
                        for link, center, radius in value.link_collision_spheres
                    ]
                }
                if value.link_collision_spheres
                else {}
            ),
        }
    if isinstance(value, TaskPublicSpec):
        return {
            "task_id": value.task_id.value,
            "episode_handle": value.episode_handle,
            "target_handles": list(value.target_handles),
            "forbidden_handles": list(value.forbidden_handles),
            "protected_handles": list(value.protected_handles),
            "robot_names": list(value.robot_names),
            "joint_names": list(value.joint_names),
            "joint_limits_rad": [list(pair) for pair in value.joint_limits_rad],
            "control_hz": value.control_hz,
            "track": value.track.value,
            "mode": value.mode.value,
            "budget": to_json_dict(value.budget),
            "embodiments": [to_json_dict(e) for e in value.embodiments],
            "instruction": value.instruction,
            "table_height_m": value.table_height_m,
            **(
                {"fixtures": [to_json_dict(f) for f in value.fixtures]}
                if value.fixtures
                else {}
            ),
            **(
                {"extraction_aabb_m": [list(value.extraction_aabb_m[0]), list(value.extraction_aabb_m[1])]}
                if value.extraction_aabb_m is not None
                else {}
            ),
            **(
                {"extraction_min_z_m": value.extraction_min_z_m}
                if value.extraction_min_z_m is not None
                else {}
            ),
        }
    if isinstance(value, EpisodeVerdictSummary):
        return {
            "episode_handle": value.episode_handle,
            "task_id": value.task_id.value,
            "success": value.success,
            "reason": value.reason,
            "terminated_early": value.terminated_early,
            "steps_executed": value.steps_executed,
            "metrics": dict(value.metrics),
        }
    if isinstance(value, (list, tuple)):
        return [to_json_dict(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_json_dict(v) for k, v in value.items()}
    return value


def pose_from_dict(data: dict[str, Any]) -> Pose7D:
    return Pose7D(
        xyz_m=(float(data["xyz_m"][0]), float(data["xyz_m"][1]), float(data["xyz_m"][2])),
        quat_wxyz=(
            float(data["quat_wxyz"][0]),
            float(data["quat_wxyz"][1]),
            float(data["quat_wxyz"][2]),
            float(data["quat_wxyz"][3]),
        ),
    )


def joint_state_from_dict(data: dict[str, Any]) -> JointState:
    return JointState(
        robot_id=str(data["robot_id"]),
        joint_names=tuple(str(x) for x in data["joint_names"]),
        positions_rad=tuple(float(x) for x in data["positions_rad"]),
        velocities_rad_s=(
            tuple(float(x) for x in data["velocities_rad_s"])
            if data.get("velocities_rad_s") is not None
            else None
        ),
        efforts_nm=(
            tuple(float(x) for x in data["efforts_nm"])
            if data.get("efforts_nm") is not None
            else None
        ),
    )


def object_view_from_dict(data: dict[str, Any]) -> ObjectGeometryView:
    verts = data.get("vertices_local_m")
    ext = data.get("bbox_extents_m")
    pose = data.get("pose_world")
    return ObjectGeometryView(
        handle_id=str(data["handle_id"]),
        vertices_local_m=(
            tuple((float(p[0]), float(p[1]), float(p[2])) for p in verts)
            if verts is not None
            else None
        ),
        pose_world=pose_from_dict(pose) if pose is not None else None,
        role=str(data.get("role", "object")),
        bbox_extents_m=(float(ext[0]), float(ext[1]), float(ext[2])) if ext is not None else None,
    )


def sensor_view_from_dict(data: dict[str, Any]) -> SensorFrameView:
    shape = data["shape"]
    return SensorFrameView(
        camera_id=str(data["camera_id"]),
        hand_upward_force_n={k: float(v) for k, v in data.get("hand_upward_force_n", {}).items()},
        hand_net_force_n={k: float(v) for k, v in data.get("hand_net_force_n", {}).items()},
        hand_contact_targets={k: tuple(v) for k, v in data.get("hand_contact_targets", {}).items()},
        mass_kg={k: float(v) for k, v in data.get("mass_kg", {}).items()},
        linear_velocity_m_s={k: tuple(map(float, v)) for k, v in data.get("linear_velocity_m_s", {}).items()},
        external_support_n={k: float(v) for k, v in data.get("external_support_n", {}).items()},
        fixture_contact_n={k: float(v) for k, v in data.get("fixture_contact_n", {}).items()},
        link_contact_forces_n=data.get("link_contact_forces_n", {}),
        target_xyz_f32le=base64.b64decode(data.get("target_xyz_f32le", ""), validate=True),
        environment_xyz_f32le=base64.b64decode(data.get("environment_xyz_f32le", ""), validate=True),
        shape=(int(shape[0]), int(shape[1]), int(shape[2])),
        digest=str(data["digest"]),
        depth_available=bool(data.get("depth_available", False)),
        target_mask_handle=data.get("target_mask_handle"),
        instruction=data.get("instruction"),
        tactile_summary=(
            {str(k): float(v) for k, v in data["tactile_summary"].items()}
            if data.get("tactile_summary") is not None
            else None
        ),
    )


def budget_from_dict(data: dict[str, Any]) -> ExecutionBudget:
    return ExecutionBudget(
        max_steps=int(data["max_steps"]),
        max_actions=int(data["max_actions"]),
        max_wall_s=float(data["max_wall_s"]),
        max_tokens=int(data.get("max_tokens", 0)),
        max_tool_calls=int(data.get("max_tool_calls", 0)),
    )


def observation_from_dict(data: dict[str, Any]) -> ObservationFrame:
    return ObservationFrame(
        obs_seq=int(data["obs_seq"]),
        sim_time_s=float(data["sim_time_s"]),
        track=ObservationTrack(data["track"]),
        source=str(data["source"]),
        valid=bool(data["valid"]),
        uncertainty={str(k): float(v) for k, v in data["uncertainty"].items()},
        robot_joints=tuple(joint_state_from_dict(r) for r in data["robot_joints"]),
        objects=tuple(object_view_from_dict(o) for o in data["objects"]),
        sensors=tuple(sensor_view_from_dict(s) for s in data["sensors"]),
        remaining_budget=budget_from_dict(data["remaining_budget"]),
    )


def action_chunk_from_dict(data: dict[str, Any]) -> ActionChunk:
    return ActionChunk(
        action_id=str(data["action_id"]),
        obs_seq=int(data["obs_seq"]),
        targets_rad=tuple(tuple(float(v) for v in row) for row in data["targets_rad"]),
        duration_s=float(data["duration_s"]),
        robot_ids=tuple(str(r) for r in data.get("robot_ids", ("right",))),
        joint_names=tuple(str(j) for j in data.get("joint_names", ())),
    )


def action_receipt_from_dict(data: dict[str, Any]) -> ActionReceipt:
    return ActionReceipt(
        action_id=str(data["action_id"]),
        accepted=bool(data["accepted"]),
        applied_tick=int(data["applied_tick"]),
        reason=str(data["reason"]),
    )


def kinematic_joint_from_dict(data: dict[str, Any]) -> KinematicJointSpec:
    lim = data.get("limits_rad")
    axis = data.get("axis", (0.0, 0.0, 1.0))
    return KinematicJointSpec(
        name=str(data["name"]),
        parent=str(data["parent"]),
        child=str(data["child"]),
        joint_type=str(data["joint_type"]),
        origin_xyz_m=(float(data["origin_xyz_m"][0]), float(data["origin_xyz_m"][1]), float(data["origin_xyz_m"][2])),
        origin_rpy_rad=(
            float(data["origin_rpy_rad"][0]),
            float(data["origin_rpy_rad"][1]),
            float(data["origin_rpy_rad"][2]),
        ),
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        limits_rad=(float(lim[0]), float(lim[1])) if lim is not None else None,
        velocity_limit_rad_s=(
            float(data["velocity_limit_rad_s"]) if data.get("velocity_limit_rad_s") is not None else None
        ),
        mimic_joint=str(data["mimic_joint"]) if data.get("mimic_joint") is not None else None,
        mimic_multiplier=float(data.get("mimic_multiplier", 1.0)),
        mimic_offset_rad=float(data.get("mimic_offset_rad", 0.0)),
    )


def embodiment_from_dict(data: dict[str, Any]) -> EmbodimentPublicSpec:
    return EmbodimentPublicSpec(
        embodiment_id=str(data["embodiment_id"]),
        side=str(data["side"]),
        base_pose_world=pose_from_dict(data["base_pose_world"]),
        joint_names=tuple(str(j) for j in data["joint_names"]),
        joint_limits_rad=tuple((float(p[0]), float(p[1])) for p in data["joint_limits_rad"]),
        palm_link=str(data["palm_link"]),
        fingertip_links=tuple(str(f) for f in data["fingertip_links"]),
        arm_dof=int(data["arm_dof"]),
        hand_dof=int(data["hand_dof"]),
        kinematic_joints=tuple(kinematic_joint_from_dict(j) for j in data.get("kinematic_joints", ())),
        link_collision_spheres=tuple(data.get("link_collision_spheres", ())),
    )


def task_spec_from_dict(data: dict[str, Any]) -> TaskPublicSpec:
    return TaskPublicSpec(
        task_id=TaskId(data["task_id"]),
        episode_handle=str(data["episode_handle"]),
        target_handles=tuple(str(h) for h in data["target_handles"]),
        forbidden_handles=tuple(str(h) for h in data["forbidden_handles"]),
        protected_handles=tuple(str(h) for h in data["protected_handles"]),
        robot_names=tuple(str(r) for r in data["robot_names"]),
        joint_names=tuple(str(j) for j in data["joint_names"]),
        joint_limits_rad=tuple((float(p[0]), float(p[1])) for p in data["joint_limits_rad"]),
        control_hz=float(data["control_hz"]),
        track=ObservationTrack(data["track"]),
        mode=ExecutionMode(data["mode"]),
        budget=budget_from_dict(data["budget"]),
        embodiments=tuple(embodiment_from_dict(e) for e in data.get("embodiments", ())),
        instruction=str(data.get("instruction", "")),
        table_height_m=float(data.get("table_height_m", 0.0)),
        fixtures=tuple(object_view_from_dict(f) for f in data.get("fixtures", ())),
        extraction_aabb_m=(
            (
                (
                    float(data["extraction_aabb_m"][0][0]),
                    float(data["extraction_aabb_m"][0][1]),
                    float(data["extraction_aabb_m"][0][2]),
                ),
                (
                    float(data["extraction_aabb_m"][1][0]),
                    float(data["extraction_aabb_m"][1][1]),
                    float(data["extraction_aabb_m"][1][2]),
                ),
            )
            if data.get("extraction_aabb_m") is not None
            else None
        ),
        extraction_min_z_m=(
            float(data["extraction_min_z_m"]) if data.get("extraction_min_z_m") is not None else None
        ),
    )


def verdict_summary_from_dict(data: dict[str, Any]) -> EpisodeVerdictSummary:
    return EpisodeVerdictSummary(
        episode_handle=str(data["episode_handle"]),
        task_id=TaskId(data["task_id"]),
        success=bool(data["success"]),
        reason=str(data["reason"]),
        terminated_early=bool(data["terminated_early"]),
        steps_executed=int(data["steps_executed"]),
        metrics=dict(data.get("metrics", {})),
    )

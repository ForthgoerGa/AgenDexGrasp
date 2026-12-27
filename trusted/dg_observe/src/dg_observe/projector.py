import hashlib
import json
import math
import random
from dataclasses import replace

from dg_contracts import (
    BoundaryViolationError,
    ExecutionBudget,
    InvalidContractError,
    JointState,
    ObjectGeometryView,
    ObservationFrame,
    ObservationTrack,
    Pose7D,
    SensorFrameView,
    TaskPublicSpec,
)
from dg_records import CompiledSceneSpec, SimStateSnapshot


def _causal_sensor_digest(snapshot: SimStateSnapshot, camera_id: str) -> str:
    q_round = [[round(float(v), 5) for v in row] for row in snapshot.q_robots]
    p_round = [[round(float(v), 5) for v in p.to_tuple()] for p in snapshot.object_poses]
    body = {"camera_id": camera_id, "tick": snapshot.tick, "q": q_round, "objects": p_round}
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode("utf-8")).hexdigest()[:32]


def _is_non_robot_scene_link(name: str) -> bool:
    lowered = name.strip().lower()
    return (
        not lowered
        or lowered == "table"
        or lowered.endswith("/table")
        or "/table/" in lowered
        or lowered.startswith("/world/fixture/")
        or lowered.startswith("/world/targetsupport/")
        or lowered.startswith("/world/object")
    )


def _object_role(scene: CompiledSceneSpec, idx: int) -> str:
    if idx in scene.target_indices:
        return "target"
    if idx in scene.forbidden_indices:
        return "forbidden"
    if idx in scene.protected_indices:
        return "protected"
    return "distractor"


def _robot_names(scene: CompiledSceneSpec) -> tuple[str, ...]:
    raw = [e.side for e in scene.embodiments]
    if len(set(raw)) == len(raw):
        return tuple(raw)
    return tuple(f"{side}_{idx}" for idx, side in enumerate(raw))


def _versioned_scene(scene: CompiledSceneSpec) -> CompiledSceneSpec | None:
    if hasattr(scene, "environment_id") or "environment_id" in scene.task_metadata:
        return scene
    return None


class TrackProjector:
    def __init__(self, include_tactile_on_real: bool = True) -> None:
        self.include_tactile_on_real = include_tactile_on_real
        self._bound_episode: tuple[str, ObservationTrack] | None = None
        self._bound_environment: CompiledSceneSpec | None = None
        self._idx_to_handle: dict[int, str] = {}
        self._handle_to_idx: dict[str, int] = {}
        self._ordered_handles: tuple[str, ...] = ()
        self._target_handles: tuple[str, ...] = ()

    def bind_episode(self, scene: CompiledSceneSpec, seed: int) -> TaskPublicSpec:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise InvalidContractError(f"seed must be a non-negative integer, got {seed!r}")
        environment = _versioned_scene(scene)
        if environment is not None:
            validate = getattr(environment, "validate_environment", None)
            if not callable(validate):
                raise InvalidContractError("versioned scene requires validate_environment")
            validate()
        if not scene.objects or not scene.embodiments or not scene.target_indices:
            raise InvalidContractError("scene must have embodiments, objects, and target_indices")

        n_obj = len(scene.objects)
        perm = list(range(n_obj))
        perm_digest = hashlib.sha256(
            f"dg-perm:{scene.task_id.value}:{scene.track.value}:{n_obj}:{seed}".encode("utf-8")
        ).hexdigest()
        random.Random(int(perm_digest[:16], 16)).shuffle(perm)

        idx_to_handle: dict[int, str] = {}
        handle_to_idx: dict[str, int] = {}
        ordered_handles: list[str] = []
        for slot, obj_idx in enumerate(perm):
            handle = f"obj_{slot}"
            idx_to_handle[obj_idx] = handle
            handle_to_idx[handle] = obj_idx
            ordered_handles.append(handle)

        target_handles = tuple(idx_to_handle[i] for i in scene.target_indices)

        episode_handle = (
            "ep_"
            + hashlib.sha256(f"dg-ep:{scene.episode_id}:{seed}".encode("utf-8")).hexdigest()[:16]
        )
        robot_names = _robot_names(scene)
        joint_names = tuple(j for e in scene.embodiments for j in e.joint_names)
        joint_limits = tuple(lim for e in scene.embodiments for lim in e.joint_limits_rad)
        public_instruction = (
            scene.instruction
            if scene.track in {ObservationTrack.V_L, ObservationTrack.REAL}
            else ""
        )

        oracle = scene.track == ObservationTrack.ORACLE_CLOUD
        if oracle:
            if scene.hz != 120 or len(scene.target_indices) != (2 if scene.task_id.value == "T5" else 1):
                raise InvalidContractError("oracle cloud requires 120 Hz and one mask per designated target")
            target_handles = tuple(f"target_{i}" for i in range(len(scene.target_indices)))
        sensor_track = oracle or scene.track in {ObservationTrack.PC0, ObservationTrack.V_M, ObservationTrack.V_L, ObservationTrack.REAL}
        fixtures: tuple[ObjectGeometryView, ...] = ()
        extraction_aabb_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        extraction_min_z_m: float | None = None
        if not sensor_track:
            raw_fixtures = scene.task_metadata.get("confined_fixtures", ())
            fixtures = tuple(
                ObjectGeometryView(
                    handle_id=f"fixture_{idx}",
                    pose_world=Pose7D(
                        (float(panel["center_m"][0]), float(panel["center_m"][1]), float(panel["center_m"][2])),
                        (1.0, 0.0, 0.0, 0.0),
                    ),
                    role="fixture",
                    bbox_extents_m=(
                        float(panel["size_m"][0]),
                        float(panel["size_m"][1]),
                        float(panel["size_m"][2]),
                    ),
                )
                for idx, panel in enumerate(raw_fixtures)
            )
            raw_aabb = scene.task_metadata.get("extraction_box_aabb_m")
            if raw_aabb is not None:
                extraction_aabb_m = (
                    (float(raw_aabb[0][0]), float(raw_aabb[0][1]), float(raw_aabb[0][2])),
                    (float(raw_aabb[1][0]), float(raw_aabb[1][1]), float(raw_aabb[1][2])),
                )
            raw_min_z = scene.task_metadata.get("min_extract_z_m")
            if raw_min_z is not None:
                extraction_min_z_m = float(raw_min_z)
        spec = TaskPublicSpec(
            task_id=scene.task_id,
            episode_handle=episode_handle,
            target_handles=("target",) if scene.track == ObservationTrack.PC0 else target_handles,
            forbidden_handles=() if sensor_track else tuple(idx_to_handle[i] for i in scene.forbidden_indices),
            protected_handles=() if sensor_track else tuple(idx_to_handle[i] for i in scene.protected_indices),
            robot_names=robot_names,
            joint_names=joint_names,
            joint_limits_rad=joint_limits,
            control_hz=scene.hz,
            track=scene.track,
            mode=scene.mode,
            budget=scene.budget,
            embodiments=scene.embodiments,
            instruction=public_instruction,
            table_height_m=0.0 if oracle else scene.table_height_m,
            fixtures=fixtures,
            extraction_aabb_m=extraction_aabb_m,
            extraction_min_z_m=extraction_min_z_m,
        )
        self._bound_episode = (scene.episode_id, scene.track)
        self._bound_environment = environment
        self._idx_to_handle = idx_to_handle
        self._handle_to_idx = handle_to_idx
        self._ordered_handles = tuple(ordered_handles)
        self._target_handles = target_handles
        return spec

    def project(
        self,
        scene: CompiledSceneSpec,
        snapshot: SimStateSnapshot,
        obs_seq: int,
        remaining_budget: ExecutionBudget,
    ) -> ObservationFrame:
        if self._bound_episode != (scene.episode_id, scene.track):
            raise BoundaryViolationError("TrackProjector must bind_episode for active episode and track before project")
        if self._bound_environment is not _versioned_scene(scene):
            raise BoundaryViolationError("TrackProjector requires the bound versioned scene instance")
        if obs_seq < 0:
            raise InvalidContractError(f"obs_seq must be non-negative, got {obs_seq}")
        if len(snapshot.q_robots) != len(scene.embodiments):
            raise InvalidContractError("snapshot robot count mismatch against scene embodiments")
        if len(snapshot.object_poses) != len(scene.objects):
            raise InvalidContractError("snapshot object count mismatch against scene objects")

        robot_names = _robot_names(scene)
        robot_joints = tuple(
            JointState(
                robot_id=robot_names[r_idx],
                joint_names=emb.joint_names,
                positions_rad=snapshot.q_robots[r_idx],
                velocities_rad_s=snapshot.qd_robots[r_idx] if (scene.track != ObservationTrack.ORACLE_CLOUD
                    and r_idx < len(snapshot.qd_robots)) else None,
                efforts_nm=snapshot.tau_robots[r_idx]
                if scene.track == ObservationTrack.REAL and r_idx < len(snapshot.tau_robots)
                else None,
            )
            for r_idx, emb in enumerate(scene.embodiments)
        )

        objects: tuple[ObjectGeometryView, ...] = ()
        sensors: tuple[SensorFrameView, ...] = ()
        source = f"projector_{scene.track.value.lower()}"
        uncertainty: dict[str, float] = {"pose_m": 0.0}

        if scene.track == ObservationTrack.ORACLE_CLOUD:
            uncertainty = {}
            if len(snapshot.sensor_frames) != len(scene.target_indices):
                raise InvalidContractError("missing live target cloud")
            selected = []
            for index, frame in enumerate(snapshot.sensor_frames):
                target = frame.target_xyz_f32le
                environment = frame.environment_xyz_f32le
                if len(target) != 8192 * 12 or (len(environment) < 32768 * 12 if index == 0 else bool(environment)):
                    raise InvalidContractError("incorrect surface sampling or duplicated environment")
                for data in (target, environment):
                    if not all(map(math.isfinite, memoryview(data).cast("f"))):
                        raise InvalidContractError("nonfinite surface point")
                selected.append(SensorFrameView(
                    camera_id=f"target_{index}", shape=(1, 8192, 3), depth_available=True,
                    digest=hashlib.sha256(target + environment).hexdigest(),
                    target_xyz_f32le=target, environment_xyz_f32le=environment,
                ))
            sensors = tuple(selected)
        elif scene.track == ObservationTrack.PC0:
            uncertainty = {}
            if obs_seq == 0 and snapshot.tick == 0:
                if len(snapshot.sensor_frames) != 1:
                    raise InvalidContractError("PC0 requires one camera at reset")
                frame = snapshot.sensor_frames[0]
                if not frame.environment_xyz_f32le:
                    raise InvalidContractError("PC0 requires a visible environment cloud at reset")
                sensors = (SensorFrameView(
                    camera_id=frame.camera_id, shape=frame.shape, digest=frame.digest,
                    depth_available=True, target_xyz_f32le=frame.target_xyz_f32le,
                    environment_xyz_f32le=frame.environment_xyz_f32le,
                ),)
        elif scene.track == ObservationTrack.G0:
            views: list[ObjectGeometryView] = []
            for handle in self._ordered_handles:
                obj_idx = self._handle_to_idx[handle]
                role = _object_role(scene, obj_idx)
                if obs_seq == 0 and snapshot.tick == 0:
                    obj = scene.objects[obj_idx]
                    verts = tuple(
                        (float(pt[0]), float(pt[1]), float(pt[2]))
                        for pt in obj["vertices_local_m"]
                    )
                    ext = tuple(float(v) for v in obj["bbox_extents_m"])
                    views.append(
                        ObjectGeometryView(
                            handle_id=handle,
                            vertices_local_m=verts,
                            pose_world=snapshot.object_poses[obj_idx],
                            role=role,
                            bbox_extents_m=(ext[0], ext[1], ext[2]),
                        )
                    )
                else:
                    views.append(
                        ObjectGeometryView(
                            handle_id=handle,
                            vertices_local_m=None,
                            pose_world=None,
                            role=role,
                            bbox_extents_m=None,
                        )
                    )
            objects = tuple(views)
        elif scene.track == ObservationTrack.G1:
            views = []
            for handle in self._ordered_handles:
                obj_idx = self._handle_to_idx[handle]
                obj = scene.objects[obj_idx]
                verts = tuple(
                    (float(pt[0]), float(pt[1]), float(pt[2]))
                    for pt in obj["vertices_local_m"]
                )
                ext = tuple(float(v) for v in obj["bbox_extents_m"])
                views.append(
                    ObjectGeometryView(
                        handle_id=handle,
                        vertices_local_m=verts,
                        pose_world=snapshot.object_poses[obj_idx],
                        role=_object_role(scene, obj_idx),
                        bbox_extents_m=(ext[0], ext[1], ext[2]),
                    )
                )
            objects = tuple(views)
            if snapshot.linear_velocity_m_s:
                indices = [self._handle_to_idx[h] for h in self._ordered_handles]
                link_contact_forces_n = {}
                if (snapshot.link_names and snapshot.link_forces_n
                        and len(snapshot.link_names) == len(snapshot.link_forces_n)):
                    link_contact_forces_n = {
                        str(name): (float(force[0]), float(force[1]), float(force[2]))
                        for name, force in zip(snapshot.link_names, snapshot.link_forces_n, strict=True)
                        if not _is_non_robot_scene_link(str(name))
                    }
                sensors = (SensorFrameView(
                    camera_id="g1_physics", shape=(1, 1, 1),
                    digest=_causal_sensor_digest(snapshot, "g1_physics"),
                    hand_upward_force_n=dict(zip(robot_names, snapshot.hand_upward_force_n, strict=True)),
                    hand_net_force_n=dict(zip(robot_names, snapshot.hand_net_force_n, strict=True)),
                    hand_contact_targets={
                        side: tuple(sorted(self._idx_to_handle[i] for i in contacts))
                        for side, contacts in zip(robot_names, snapshot.hand_contact_targets, strict=True)
                    },
                    mass_kg={
                        self._idx_to_handle[i]: float(obj.get("mass_kg", obj.get("hidden_props", {}).get("mass_kg", .25)))
                        for i in indices for obj in (scene.objects[i],)
                    },
                    linear_velocity_m_s={self._idx_to_handle[i]: snapshot.linear_velocity_m_s[i] for i in indices},
                    external_support_n={self._idx_to_handle[i]: snapshot.external_support_n[i] for i in indices},
                    fixture_contact_n={self._idx_to_handle[i]: snapshot.fixture_contact_n[i] for i in indices},
                    link_contact_forces_n=link_contact_forces_n,
                ),)
        else:
            raw_sensors = snapshot.sensor_frames or (
                SensorFrameView(
                    camera_id="cam_front",
                    shape=(64, 64, 4),
                    digest=_causal_sensor_digest(snapshot, "cam_front"),
                    depth_available=True,
                ),
            )
            if scene.track == ObservationTrack.V_M:
                target_mask = ",".join(self._target_handles)
                sensors = tuple(
                    SensorFrameView(
                        camera_id=sf.camera_id,
                        shape=sf.shape,
                        digest=sf.digest,
                        depth_available=True,
                        target_mask_handle=target_mask,
                        instruction=None,
                        tactile_summary=None,
                    )
                    for sf in raw_sensors
                )
                uncertainty = {"depth_m": 0.002}
            elif scene.track == ObservationTrack.V_L:
                sensors = tuple(
                    SensorFrameView(
                        camera_id=sf.camera_id,
                        shape=sf.shape,
                        digest=sf.digest,
                        depth_available=True,
                        target_mask_handle=None,
                        instruction=scene.instruction,
                        tactile_summary=None,
                    )
                    for sf in raw_sensors
                )
                uncertainty = {"depth_m": 0.002}
            elif scene.track == ObservationTrack.REAL:
                tactile: dict[str, float] | None = None
                if self.include_tactile_on_real and snapshot.link_forces_n:
                    forces = snapshot.link_forces_n
                    if snapshot.link_names:
                        forces = tuple(force for name, force in zip(snapshot.link_names, forces, strict=True)
                                       if not name.lower().startswith("/world/targetsupport/"))
                    mags = [math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in forces]
                    if mags:
                        tactile = {
                            "total_fz_n": float(sum(fz for _fx, _fy, fz in forces)),
                            "max_force_n": float(max(mags)),
                            "active_contacts": float(sum(1 for m in mags if m > 0.05)),
                        }
                sensors = tuple(
                    SensorFrameView(
                        camera_id=sf.camera_id,
                        shape=sf.shape,
                        digest=sf.digest,
                        depth_available=True,
                        target_mask_handle=None,
                        instruction=scene.instruction or None,
                        tactile_summary=tactile,
                    )
                    for sf in raw_sensors
                )
                uncertainty = {"pose_m": 0.005, "tactile_n": 0.1}

        return ObservationFrame(
            obs_seq=obs_seq,
            sim_time_s=snapshot.sim_time_s,
            track=scene.track,
            source=source,
            valid=True,
            uncertainty=uncertainty,
            robot_joints=robot_joints,
            objects=objects,
            sensors=sensors,
            remaining_budget=remaining_budget,
        )


def verify_sentinel_invariance(
    scene_a: CompiledSceneSpec,
    scene_b: CompiledSceneSpec,
    snapshot: SimStateSnapshot,
    *,
    seed: int = 0,
    obs_seq: int = 0,
    remaining_budget: ExecutionBudget | None = None,
) -> bool:
    if scene_a.track != scene_b.track or scene_a.mode != scene_b.mode:
        raise InvalidContractError("sentinel invariance requires matching track and mode")
    budget = remaining_budget or scene_a.budget
    proj_a = TrackProjector()
    proj_b = TrackProjector()
    spec_a = proj_a.bind_episode(scene_a, seed)
    spec_b = proj_b.bind_episode(scene_b, seed)
    if replace(spec_a, episode_handle="sentinel") != replace(spec_b, episode_handle="sentinel"):
        raise BoundaryViolationError("sentinel invariance violated on TaskPublicSpec")
    obs_a = proj_a.project(scene_a, snapshot, obs_seq, budget)
    obs_b = proj_b.project(scene_b, snapshot, obs_seq, budget)
    if obs_a != obs_b:
        raise BoundaryViolationError(
            "sentinel invariance violated: hidden field mutation altered projected observation"
        )
    return True

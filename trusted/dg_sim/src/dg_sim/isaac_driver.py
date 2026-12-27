import math
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from dg_contracts import InvalidContractError, Pose7D
from dg_records import AuditEvent, CompiledSceneSpec, SimStateSnapshot, TrustedEpisodeRecord

from ._physx_rig import PhysxRig


def execute_in_headless_app(app: Any, fn: Callable[..., Any], *args: Any, close: bool = True) -> Any:
    try:
        result = fn(*args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if close:
            try:
                app.close(exit_code=1)
            except TypeError:
                app.close()
        raise
    if close:
        app.close()
    return result


def resolve_isaac_env_paths() -> dict[str, str]:
    return {
        "robots_root": os.environ.get("AG_ROBOTS_ROOT", ""),
        "xhand_v1_root": os.environ.get("AG_XHAND_V1_ROOT", ""),
        "dexgrasp_kit": os.environ.get("DEXGRASP_KIT", ""),
        "isaac_sim_root": os.environ.get("ISAAC_SIM_ROOT", ""),
    }


def launch_headless_app(*, rtx_size: tuple[int, int] | None = None) -> Any:
    import torch

    from isaacsim import SimulationApp

    override = os.environ.get("DG_ISAAC_ACTIVE_GPU", "").strip()
    active_gpu = int(override) if override.isdigit() else 0
    isaac_path = os.environ.get("ISAAC_PATH") or os.environ.get("ISAAC_SIM_ROOT", "")
    width, height = rtx_size if rtx_size is not None else (320, 240)
    extra = ["--/app/extensions/registryEnabled=false"]
    config: dict[str, Any] = {
        "headless": True,
        "multi_gpu": False,
        "width": width,
        "height": height,
        "limit_cpu_threads": 8,
        "renderer": "MinimalRendering",
        "active_gpu": active_gpu,
        "extra_args": extra,
    }
    if isaac_path:
        extensions = Path(isaac_path) / "extsDeprecated"
        if rtx_size is None or extensions.is_dir():
            extra.extend(["--ext-folder", str(extensions)])
    extra.extend(["--enable", "isaacsim.core.api"])
    kit = os.environ.get("DEXGRASP_KIT", "")
    if rtx_size is not None:
        config.update(renderer="RaytracedLighting", sync_loads=True, physics_gpu=active_gpu)
        extra.insert(0, "--/rtx/hydra/supportMultiTickRate=false")
        extra.extend(["--enable", "omni.replicator.core"])
        kit = os.environ.get("DG_RTX_KIT", "").strip()
        if not kit and isaac_path:
            default_kit = Path(isaac_path) / "apps" / "isaacsim.exp.base.python.kit"
            if default_kit.is_file():
                kit = str(default_kit)
    if kit and not Path(kit).is_file():
        raise FileNotFoundError(kit)
    _ = torch.__version__
    if rtx_size is not None and not kit:
        return SimulationApp(config)
    return SimulationApp(config, experience=kit)


def open_rtx_stage() -> SimpleNamespace:
    """Create the offline replay stage after Kit starts on the render thread."""
    from pxr import Gf, UsdGeom, UsdLux
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return SimpleNamespace(stage=stage, Gf=Gf, UsdGeom=UsdGeom, UsdLux=UsdLux,
                           replicator=rep, timeline=omni.timeline)


class IsaacPhysxBackend:
    def __init__(self, headless: bool = True, app: Any = None) -> None:
        self.headless = headless
        self._app = app
        self._rig: PhysxRig | None = None
        self.last_max_penetration_tick: int | None = None
        self._scene: CompiledSceneSpec | None = None
        self._state: SimStateSnapshot | None = None
        self._q_hist: list[np.ndarray] = []
        self._obj_hist: list[np.ndarray] = []
        self._force_hist: list[np.ndarray] = []

    def _import_isaac_runtime(self) -> tuple[Any, Any, Any, Any]:
        try:
            import omni
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError as exc:
            raise RuntimeError(
                "Isaac Sim / PhysX runtime (omni, pxr) is not available in this environment"
            ) from exc
        return omni, Usd, UsdGeom, UsdPhysics

    def _live_runtime(self, geom: Any, physics: Any) -> SimpleNamespace:
        try:
            try:
                from isaacsim.core.api import World
            except ImportError:
                from omni.isaac.core import World
            import omni.physx as physx
            from pxr import PhysicsSchemaTools, PhysxSchema
        except ImportError as exc:
            raise RuntimeError("World and live PhysX contact reporting are required") from exc
        from pxr import Gf, UsdShade
        try:
            from pxr import Sdf
        except ImportError:
            Sdf = None
        try:
            from isaacsim.core.prims import Articulation, RigidPrim
        except ImportError:
            try:
                from omni.isaac.core.prims import Articulation, RigidPrim
            except ImportError:
                Articulation = None
                RigidPrim = None
        try:
            import omni.usd as usd_ctx
        except ImportError:
            usd_ctx = None

        return SimpleNamespace(
            World=World,
            physx=physx,
            tools=PhysicsSchemaTools,
            schema=PhysxSchema,
            geom=geom,
            physics=physics,
            gf=Gf,
            shade=UsdShade,
            sdf=Sdf,
            Articulation=Articulation,
            RigidPrim=RigidPrim,
            usd_ctx=usd_ctx,
        )

    def _capture(self, state: SimStateSnapshot) -> SimStateSnapshot:
        self._state = state
        self.last_max_penetration_tick = self._rig.max_penetration_tick if self._rig is not None else None
        self._q_hist.append(self._pack_q(state.q_robots))
        self._obj_hist.append(self._pack_obj(state.object_poses))
        self._force_hist.append(self._pack_force(state.link_forces_n))
        return state

    def _pack_q(self, q_robots: tuple[tuple[float, ...], ...]) -> np.ndarray:
        width = max(len(row) for row in q_robots)
        out = np.zeros((len(q_robots), width), dtype=np.float64)
        for idx, row in enumerate(q_robots):
            out[idx, : len(row)] = np.asarray(row, dtype=np.float64)
        return out

    def _pack_obj(self, poses: tuple[Pose7D, ...]) -> np.ndarray:
        return np.asarray([p.to_tuple() for p in poses], dtype=np.float64)

    def _pack_force(self, forces: tuple[tuple[float, float, float], ...]) -> np.ndarray:
        return np.asarray(forces, dtype=np.float64)

    def cold_reset(self, scene: CompiledSceneSpec) -> SimStateSnapshot:
        if hasattr(scene, "environment_id") or "environment_id" in scene.task_metadata:
            validate_environment = getattr(scene, "validate_environment", None)
            if not callable(validate_environment):
                raise InvalidContractError("versioned scene requires validate_environment()")
            validate_environment()
        if not scene.embodiments or not scene.objects:
            raise InvalidContractError("scene must have embodiments and objects")
        initial_q = getattr(scene, "initial_robot_q", None)
        if initial_q is not None:
            if len(initial_q) != len(scene.embodiments):
                raise InvalidContractError("initial_robot_q length must match embodiments")
            for idx, (row, emb) in enumerate(zip(initial_q, scene.embodiments, strict=True)):
                arr = np.asarray(row, dtype=np.float64)
                if arr.shape != (len(emb.joint_names),) or not np.isfinite(arr).all():
                    raise InvalidContractError(f"invalid initial_robot_q[{idx}]")
        if scene.hz <= 0.0 or not math.isfinite(scene.hz):
            raise InvalidContractError("scene.hz must be positive finite")
        self.close()
        self.last_max_penetration_tick = None
        _, _, geom, physics = self._import_isaac_runtime()
        live = self._live_runtime(geom, physics)
        self._rig = PhysxRig(live, scene)
        try:
            initial = self._rig.cold_reset()
            self._scene = scene
            return self._capture(initial)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        rig, self._rig = self._rig, None
        self._state = None
        self._scene = None
        self._q_hist.clear()
        self._obj_hist.clear()
        self._force_hist.clear()
        if rig is not None:
            self.last_max_penetration_tick = rig.max_penetration_tick
            rig.close()

    def step(self, target_q: tuple[tuple[float, ...], ...], steps: int) -> SimStateSnapshot:
        if self._scene is None or self._state is None:
            raise InvalidContractError("cold_reset must be called before step")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise InvalidContractError(f"steps must be positive int, got {steps!r}")
        if len(target_q) != len(self._scene.embodiments):
            raise InvalidContractError("target_q robot count mismatch")
        clamped: list[tuple[float, ...]] = []
        for idx, (row, emb) in enumerate(zip(target_q, self._scene.embodiments, strict=True)):
            arr = np.asarray(row, dtype=np.float64)
            if arr.shape != (len(emb.joint_names),):
                raise InvalidContractError(f"target_q[{idx}] length mismatch")
            if not np.isfinite(arr).all():
                raise InvalidContractError("target_q contains non-finite value")
            lo = np.asarray([lim[0] for lim in emb.joint_limits_rad], dtype=np.float64)
            hi = np.asarray([lim[1] for lim in emb.joint_limits_rad], dtype=np.float64)
            clamped.append(tuple(float(v) for v in np.clip(arr, lo, hi)))

        assert self._rig is not None
        for _ in range(min(steps, self._scene.max_steps - self._state.tick)):
            self._capture(self._rig.step(tuple(clamped)))
        return self._state

    def get_state(self) -> SimStateSnapshot:
        if self._state is None:
            raise InvalidContractError("cold_reset must be called before get_state")
        return self._rig.get_state() if self._rig else self._state

    def export_record(
        self,
        scene: CompiledSceneSpec,
        observations_sent: tuple[dict[str, Any], ...],
        actions_applied: tuple[dict[str, Any], ...],
        termination_reason: str,
        events: tuple[AuditEvent, ...] = (),
    ) -> TrustedEpisodeRecord:
        if self._scene is None or self._state is None or scene.episode_id != self._scene.episode_id:
            raise InvalidContractError("export_record scene does not match active reset scene")

        q_arr = np.stack(self._q_hist, axis=0)
        obj_arr = np.stack(self._obj_hist, axis=0)
        force_arr = np.stack(self._force_hist, axis=0)
        assert self._rig is not None
        details = self._rig.export_record()
        return TrustedEpisodeRecord(
            episode_id=scene.episode_id,
            task_id=scene.task_id,
            track=scene.track,
            mode=scene.mode,
            split_name=scene.split_name,
            split_digest=scene.split_digest,
            seed_commitment=scene.seed_commitment,
            asset_ids=tuple(str(o["asset_id"]) for o in scene.objects),
            family_ids=tuple(str(o["family_id"]) for o in scene.objects),
            embodiment_ids=tuple(e.embodiment_id for e in scene.embodiments),
            urdf_sha256s=scene.embodiment_urdf_sha256s,
            target_indices=scene.target_indices,
            forbidden_indices=scene.forbidden_indices,
            protected_indices=scene.protected_indices,
            table_height_m=scene.table_height_m,
            hz=scene.hz,
            hold_s=scene.hold_s,
            q=q_arr,
            object_poses=obj_arr,
            link_forces_n=force_arr,
            link_names=self._state.link_names,
            spawn_poses=(
                self._rig.settled_spawn_poses.copy()
                if getattr(self._rig, "settled_spawn_poses", None) is not None
                else np.asarray(
                    [Pose7D.from_sequence(o["spawn_pose"]).to_tuple() for o in scene.objects],
                    dtype=np.float64,
                )
            ),
            observations_sent=tuple(observations_sent),
            actions_applied=tuple(actions_applied),
            termination_reason=termination_reason or self._state.termination_reason or "completed",
            hidden_object_props=tuple(dict(o.get("hidden_props", {})) for o in scene.objects),
            robot_base_poses=tuple(e.base_pose_world for e in scene.embodiments),
            robot_joint_names=tuple(e.joint_names for e in scene.embodiments),
            object_names=tuple(str(o.get("name", f"obj_{i}")) for i, o in enumerate(scene.objects)),
            events=tuple(events),
            **details,
        )

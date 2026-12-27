"""Short-lived training sessions shared by the local and remote development tools."""

import base64
import json
import math
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import isaac_rpc_bridge as bridge
from cap_sandbox_train import Case, case_wire_dict
from dg_contracts import ActionChunk, BoundaryViolationError, ReplayTokenError, StaleObservationError, TaskPublicSpec, to_json_dict
from dg_sim import DeterministicCpuSimBackend


Endpoint = tuple[str, str]
EndpointResolver = Callable[[str], AbstractContextManager[Endpoint] | Endpoint | tuple[str, str, Callable[[], None]]]


class EnvError(ValueError):
    def __init__(self, error, message, **details):
        self.payload = dict(error=error, message=message, **details)
        super().__init__(message)


class _LocalConnection:
    def __init__(self, out_dir: Path):
        self.owner = secrets.token_hex(16)
        self.host = bridge.WarmSimEpisodeHost(DeterministicCpuSimBackend(), "cpu", out_dir, self.owner)

    def call(self, payload: dict) -> dict:
        return self.host.handle(dict(payload, token=self.owner), owner_id=self.owner)

    def close(self) -> None:
        self.host.release_owner(self.owner)


def _summary(frame: dict, spec: TaskPublicSpec, net_force: list | None) -> dict:
    joints = frame["robot_joints"]
    result = {
        "sim_time_s": frame["sim_time_s"],
        "positions_rad": [v for joint in joints for v in joint["positions_rad"]],
        "robot_joints": [{k: row[k] for k in ("robot_id", "positions_rad")} for row in joints],
        "objects": [{k: obj[k] for k in ("handle_id", "role", "pose_world", "bbox_extents_m")}
                    for obj in frame["objects"]],
    }
    if frame["track"] == "G1":
        for item, obj in zip(result["objects"], frame["objects"], strict=True):
            if obj.get("vertices_local_m") is not None:
                item["vertices_local_m"] = obj["vertices_local_m"]
    if frame["track"] == "ORACLE_CLOUD":
        if frame["objects"] or tuple(s["camera_id"] for s in frame["sensors"]) != spec.target_handles:
            raise BoundaryViolationError("unexpected oracle cloud stream")
        result["point_cloud"] = {
            "targets_xyz_f32le": [s["target_xyz_f32le"] for s in frame["sensors"]],
            "environment_xyz_f32le": frame["sensors"][0]["environment_xyz_f32le"],
        }
    elif frame["track"] == "PC0":
        result["point_cloud"] = None
        if frame["sensors"]:
            sensor, = frame["sensors"]
            result["point_cloud"] = {
                "camera_id": sensor["camera_id"],
                "target_points": len(base64.b64decode(sensor["target_xyz_f32le"])) // 12,
                "environment_points": len(base64.b64decode(sensor["environment_xyz_f32le"])) // 12,
            }
    elif frame["track"] == "G1":
        result["oracle_forces"] = {
            k: v for sensor in frame["sensors"] if sensor["camera_id"] == "g1_physics"
            for k, v in sensor.items() if k.endswith("_n") or k in ("hand_contact_targets", "mass_kg", "linear_velocity_m_s")
        }
        if net_force is not None:
            result["oracle_forces"]["hand_net_force_n"] = dict(zip(spec.robot_names, net_force, strict=True))
    return result


def _last_frame(packed: dict) -> list:
    data = np.frombuffer(base64.b64decode(packed["f32_b64"]), dtype=np.float32)
    return data.reshape(packed["shape"])[-1].tolist()


@dataclass
class _Env:
    env_id: str
    case: Case
    track: str
    lease_s: float
    requested_lease_s: float
    stack: ExitStack = field(default_factory=ExitStack)
    timer: threading.Timer | None = None
    deadline: float = 0.
    obs_seq: int = 0
    total_steps: int = 0
    done: bool = False
    gateway_only: bool = False
    trace: dict = field(default_factory=dict)
    observation: dict = field(default_factory=dict)
    connection: bridge._RpcConnection | _LocalConnection = field(init=False)
    episode_id: str = field(init=False)
    gateway: bridge.RemoteGatewayProxy = field(init=False)
    spec: TaskPublicSpec = field(init=False)

    def call(self, op: str, **params) -> dict:
        result = self.connection.call(dict(op=op, **params))
        if not result.get("ok"):
            bridge._raise_remote_error(result)
        return result

    def _sample_gateway(self) -> None:
        """Older G1 servers expose observations at action boundaries, not per-tick traces."""
        frame = self.gateway.read_observation()
        self.obs_seq = frame.obs_seq
        self.observation = _summary(to_json_dict(frame), self.spec, None)
        if not self.trace:
            self.trace = dict(task=self.case.task, hand=self.case.hand, seed=self.case.seed,
                              validation=False, engine=self.case.engine, hz=self.spec.control_hz,
                              table_height_m=self.spec.table_height_m, sample_ticks=[],
                              extraction_aabb_m=self.spec.extraction_aabb_m,
                              extraction_min_z_m=self.spec.extraction_min_z_m,
                              confined_fixtures=[dict(center_m=f.pose_world.xyz_m, size_m=f.bbox_extents_m)
                                                 for f in self.spec.fixtures],
                              objects_meta=[dict(role=o.role, bbox_extents_m=o.bbox_extents_m) for o in frame.objects],
                              embodiments=[dict(side=e.side, base_pose=e.base_pose_world.to_tuple(), arm_dof=e.arm_dof)
                                           for e in self.spec.embodiments],
                              public_rigs=[to_json_dict(e) for e in self.spec.embodiments])
        ticks = self.trace["sample_ticks"]
        if not ticks or ticks[-1] != self.total_steps:
            ticks.append(self.total_steps)
            joints = [j.positions_rad for j in frame.robot_joints]
            poses = [o.pose_world.to_tuple() for o in frame.objects]
            for key, values in (("q", joints), ("object_poses", poses)):
                samples = np.asarray([values])
                if key in self.trace:
                    packed = self.trace[key]
                    old = np.frombuffer(base64.b64decode(packed["f32_b64"]), dtype=np.float32)
                    samples = np.concatenate((old.reshape(packed["shape"]), samples))
                self.trace[key] = bridge._encode_array(samples)
        self.trace["metrics"] = dict(steps=self.total_steps, termination="interactive")

    def refresh(self) -> None:
        if self.gateway_only:
            self._sample_gateway()
            return
        reply = self.call("interactive_trace", episode_id=self.episode_id)
        self.trace = reply["trace"]
        self.trace["public_rigs"] = [to_json_dict(rig) for rig in self.spec.embodiments]
        self.done = reply["done"]
        frame = reply["observation"] if self.done else to_json_dict(self.gateway.read_observation())
        self.obs_seq = frame["obs_seq"]
        self.observation = _summary(frame, self.spec, reply.get("hand_net_force_n"))

    def view(self) -> dict:
        return dict(env_id=self.env_id, obs_seq=self.obs_seq, observation=deepcopy(self.observation))

    def opened(self) -> dict:
        spec = self.spec
        return dict(**self.view(), engine=self.case.engine, seed=self.case.seed, hand=self.case.hand,
                    track=self.track, lease_s=self.lease_s, requested_lease_s=self.requested_lease_s,
                    effective_lease_s=self.lease_s, lease_clamped=self.lease_s != self.requested_lease_s,
                    trace_sampling="action_boundaries" if self.gateway_only else "all_ticks", spec_summary=dict(
                        task=self.case.task, robot_ids=list(spec.robot_names), joint_names=list(spec.joint_names),
                        joint_limits_rad=[list(pair) for pair in spec.joint_limits_rad], control_hz=spec.control_hz,
                        target_handles=list(spec.target_handles), budget=to_json_dict(spec.budget)))


class InteractiveEnvManager:
    """A resolver receives a hand and leases (host:port, token) until the connection closes."""

    def __init__(self, case: Case, seeds: Iterable[int], train_hands: Iterable[str], out_dir: Path,
                 *, endpoint_resolver: EndpointResolver | None = None, allow_cpu_fallback: bool = False,
                 trace_log_path: Path | None = None, max_active: int = 2,
                 seed_allowed: Callable[[int], bool] | None = None, confined_ordinal: bool = False):
        if case.validation or case.split != "train":
            raise ValueError("interactive sessions require a non-validation training case")
        if type(max_active) is not int or max_active < 1:
            raise ValueError("expected positive max_active")
        if type(confined_ordinal) is not bool or (confined_ordinal and case.task != "T7"):
            raise ValueError("ordinal selection requires a confined training session")
        self.confined_ordinal = confined_ordinal
        self.max_active = max_active
        self.case = case
        self.seeds = frozenset(seeds)
        self.seed_allowed = seed_allowed or self.seeds.__contains__
        self.train_hands = frozenset(train_hands)
        self.out_dir = Path(out_dir)
        self.trace_log_path = Path(trace_log_path) if trace_log_path else self.out_dir / "agent_trace" / "interactive_env.jsonl"
        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.endpoint_resolver = endpoint_resolver
        self.allow_cpu_fallback = allow_cpu_fallback is True
        self._lock = threading.RLock()
        self._active: dict[str, _Env] = {}
        self.expired_envs: dict[str, dict] = {}
        self._suspend_depth = 0
        self._thread: threading.Thread | None = None

    @contextmanager
    def _event(self, action: str, env_id: str | None, *, seed=None, hand=None, duration_s=0.):
        with self._lock:
            if action != "auto_reap" and self._suspend_depth == 0:
                for current in list(self._active.values()):
                    if time.monotonic() >= current.deadline:
                        self._close(current.env_id, "auto_reap")
            if env_id is None and len(self._active) == 1:
                env_id = next(iter(self._active))
            env = self._active.get(env_id)
            started = time.monotonic()
            row = dict(timestamp_unix=time.time(), env_id=env_id, action=action,
                       seed=seed if type(seed) is int else None, hand=hand if isinstance(hand, str) else None,
                       engine=self.case.engine, obs_seq=0, chunk_steps=0, ok=False, error=None,
                       duration_s=duration_s if type(duration_s) in (float, int) and math.isfinite(duration_s) else None)
            try:
                if action != "open" and env is None:
                    if env_id in self.expired_envs:
                        old = self.expired_envs[env_id]
                        raise EnvError("lease_expired", f"lease_expired: env {env_id} auto-reclaimed after "
                                       f"{old['lease_s']:g}s idle; call dev_env_open(seed={old['seed']}, "
                                       f"hand={old['hand']!r}) to reopen", env_id=env_id, **old)
                    raise EnvError("unknown_env", "Select an active env_id or call dev_env_open first",
                                   active_env_ids=list(self._active))
                yield env, row
                row["ok"] = True
            except (bridge.BridgeTransportError, ReplayTokenError) as exc:
                row["error"] = type(exc).__name__
                if env is not None and self._active.get(env.env_id) is env:
                    self._close(env_id, "auto_reap")
                raise
            except Exception as exc:
                row["error"] = type(exc).__name__
                raise
            finally:
                if action in ("open", "reset"):
                    env = self._active.get(env_id, env)
                if env:
                    row.update(seed=env.case.seed, hand=env.case.hand, engine=env.case.engine, obs_seq=env.obs_seq)
                row["wall_s"] = time.monotonic() - started
                with self.trace_log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row, allow_nan=False) + "\n")

    def _renew(self, env: _Env) -> None:
        if env.timer:
            env.timer.cancel()
        env.deadline = time.monotonic() + env.lease_s
        env.timer = threading.Timer(env.lease_s, self._expire, args=(env,))
        env.timer.daemon = True
        env.timer.start()

    def _expire(self, env: _Env) -> None:
        with self._lock:
            if self._suspend_depth > 0:
                return
            if self._active.get(env.env_id) is env and time.monotonic() >= env.deadline:
                self._close(env.env_id, "auto_reap")

    def _keepalive(self) -> float:
        with self._lock:
            endpoints = [(env.call, env.episode_id, env.lease_s) for env in self._active.values()]
        for call, episode_id, lease_s in endpoints:
            try:
                call("extend_lease", episode_id=episode_id, lease_s=lease_s)
            except (ValueError, RuntimeError, OSError, BoundaryViolationError):
                with suppress(ValueError, RuntimeError, OSError, BoundaryViolationError):
                    call("ping")
        return min((max(5., lease_s / 3) for _, _, lease_s in endpoints), default=5.)

    def _heartbeat(self, stop: threading.Event, interval: float):
        while not stop.wait(interval):
            interval = self._keepalive()

    @contextmanager
    def suspend_expiry(self):
        with self._lock:
            first = self._suspend_depth == 0
            if first:
                self._thread = None
            self._suspend_depth += 1
            for current in self._active.values():
                if current.timer:
                    current.timer.cancel()
        try:
            if first:
                interval = self._keepalive()
                with self._lock:
                    self._stop = threading.Event()
                    self._thread = threading.Thread(target=self._heartbeat, args=(self._stop, interval), daemon=True)
                    self._thread.start()
            yield
        finally:
            with self._lock:
                self._suspend_depth -= 1
                thread = self._thread if not self._suspend_depth else None
                if thread:
                    self._stop.set()
                if not self._suspend_depth:
                    for current in self._active.values():
                        self._renew(current)
            if thread:
                thread.join()
                self._keepalive()

    def _start(self, env_id: str, case: Case, track: str, requested: float, remote: bool) -> _Env:
        lease_s = min(120., max(10., requested))
        env = _Env(env_id, case, track, lease_s, requested)
        try:
            if remote:
                if self.endpoint_resolver is None:
                    raise RuntimeError("Isaac requires a leased RPC endpoint")
                lease = self.endpoint_resolver(case.hand)
                if isinstance(lease, tuple):
                    if len(lease) == 3:
                        env.stack.callback(lease[2])
                    endpoint, token = lease[:2]
                else:
                    endpoint, token = env.stack.enter_context(lease)
                env.connection = env.stack.enter_context(
                    bridge._RpcConnection(*bridge.parse_endpoint(endpoint), token, timeout_s=120.))
            else:
                env.connection = _LocalConnection(self.out_dir)
                env.stack.callback(env.connection.close)
            if self.confined_ordinal and track != "ORACLE_CLOUD":
                raise BoundaryViolationError("confined ordinal selection requires the cloud route")
            identity = bridge.cloud_identity(confined_ordinal=self.confined_ordinal) if track == "ORACLE_CLOUD" else {}
            if identity:
                hello = env.call("hello_v2")
                if (hello.get("cloud_schedule") != identity.get("cloud_schedule")
                        or any(hello.get(k) != v for k, v in identity.items())):
                    raise BoundaryViolationError("cloud server identity mismatch")
            start = env.call("start_episode", case=case_wire_dict(case), interactive=True, lease_s=lease_s,
                             track=track, **identity)
            if any(start.get(k) != v for k, v in identity.items()):
                raise BoundaryViolationError("cloud episode identity mismatch")
            if remote and track == "G1" and "idle_timeout_s" not in start and "engine" not in start:
                if env.call("ping").get("engine") != case.engine:
                    raise RuntimeError("wrong RPC engine")
                env.gateway_only = True
            elif start.get("engine") != case.engine or start.get("idle_timeout_s") != lease_s:
                raise RuntimeError("server did not confirm interactive lease")
            env.episode_id = start["episode_id"]
            env.gateway = bridge.RemoteGatewayProxy(env.connection, env.episode_id)
            env.spec = env.gateway.describe_task()
            if env.spec.track.value != track:
                raise BoundaryViolationError("wrong observation track")
            env.refresh()
            self._renew(env)
            return env
        except BaseException:
            env.stack.close()
            raise

    def _open(self, env_id: str, case: Case, track: str, lease_s: float) -> dict:
        remote = self.endpoint_resolver is not None or case.engine == "isaac"
        try:
            self._active[env_id] = self._start(env_id, case, track, lease_s, remote)
        except (OSError, RuntimeError):
            if track == "ORACLE_CLOUD" or not remote or not self.allow_cpu_fallback:
                raise
            self._active[env_id] = self._start(env_id, replace(case, engine="cpu"), track, lease_s, False)
        return self._active[env_id].opened()

    def open_env(self, *, seed: int, hand: str, track: str = "G1", lease_s: float = 90.0) -> dict:
        env_id = secrets.token_hex(16)
        with self._event("open", env_id, seed=seed, hand=hand):
            if type(seed) is not int or not self.seed_allowed(seed) or not isinstance(hand, str) or hand not in self.train_hands:
                raise ValueError("seed and hand must belong to the development run")
            if track not in ("G1", "PC0", "ORACLE_CLOUD"):
                raise ValueError("unsupported interactive track")
            if type(lease_s) not in (float, int) or not math.isfinite(lease_s):
                raise ValueError("lease_s must be finite")
            if len(self._active) >= self.max_active:
                ids = list(self._active)
                raise EnvError("max_active", f"max_active={self.max_active}, active_env_ids={ids}. "
                               f"Call dev_env_close(env_id={ids[0]!r}) before opening another environment",
                               active_env_ids=ids, max_active=self.max_active)
            return self._open(env_id, replace(self.case, seed=seed, hand=hand), track, float(lease_s))

    def episode_spec(self, env_id: str) -> TaskPublicSpec:
        with self._event("describe", env_id) as (env, _):
            return env.spec

    def observe_env(self, env_id: str | None = None) -> dict:
        with self._event("observe", env_id) as (env, _):
            env.refresh()
            self._renew(env)
            fields = ("q",) if env.track == "ORACLE_CLOUD" else ("q", "object_poses")
            snapshot = {name: _last_frame(env.trace[name]) for name in fields}
            return dict(**env.view(), trace_snapshot=dict(tick=env.total_steps, **snapshot))

    def step_env(self, env_id: str | None = None, *, targets_rad: list[list[float]], duration_s: float,
                 expected_obs_seq: int | None = None, robot_ids: list[str] | None = None) -> dict:
        with self._event("step", env_id, duration_s=duration_s) as (env, row):
            if expected_obs_seq is not None and (type(expected_obs_seq) is not int or expected_obs_seq != env.obs_seq):
                raise StaleObservationError("expected_obs_seq does not match current observation")
            if env.done:
                raise RuntimeError("episode is done")
            # INVARIANT: float32 trajectory serialization rounds joint limits by up to ~1e-7 rad; clamping <= 1e-6 rad boundary drift preserves exact contract bounds without hiding genuine violations.
            limit_eps_rad = 1e-6
            clamped_rows = []
            for tick, targets in enumerate(targets_rad):
                clamped = []
                for index, value in enumerate(targets):
                    if (index < len(env.spec.joint_limits_rad)
                            and isinstance(value, (int, float)) and not isinstance(value, bool)
                            and math.isfinite(value)):
                        low, high = env.spec.joint_limits_rad[index]
                        if value < low - limit_eps_rad or value > high + limit_eps_rad:
                            name = env.spec.joint_names[index]
                            raise EnvError("joint_target_outside_limits",
                                           f"Tick {tick}, joint {index} ({name}) outside [{low}, {high}] rad",
                                           tick=tick, joint_index=index, joint_name=name, value_rad=float(value),
                                           lower_rad=low, upper_rad=high)
                        if value < low:
                            value = low
                        elif value > high:
                            value = high
                    clamped.append(value)
                clamped_rows.append(tuple(clamped))
            chunk = ActionChunk(secrets.token_hex(16), env.obs_seq, tuple(clamped_rows), duration_s,
                                env.spec.robot_names if robot_ids is None else tuple(robot_ids))
            receipt = env.gateway.submit_action(chunk)
            row["chunk_steps"] = receipt.applied_tick - env.total_steps
            env.total_steps = receipt.applied_tick
            env.refresh()
            self._renew(env)
            return dict(**env.view(), receipt=to_json_dict(receipt), done=env.done, total_steps=env.total_steps)

    def current_trace(self, env_id: str | None = None) -> dict:
        with self._event("observe", env_id) as (env, _):
            env.refresh()
            self._renew(env)
            return dict(deepcopy(env.trace), env_id=env.env_id)

    def _finish(self, env: _Env, *, expired: bool = False) -> dict:
        del self._active[env.env_id]
        if expired:
            self.expired_envs[env.env_id] = dict(lease_s=env.lease_s, seed=env.case.seed, hand=env.case.hand)
            if len(self.expired_envs) > 32:
                del self.expired_envs[next(iter(self.expired_envs))]
        env.timer.cancel()
        trace = env.trace
        try:
            if expired:
                trace["metrics"]["termination"] = "auto_reap"
            elif not env.gateway_only:
                reply = env.call("finish_interactive", episode_id=env.episode_id)
                trace = reply["trace"]
                trace["public_rigs"] = env.trace["public_rigs"]
        except (bridge.BridgeTransportError, ReplayTokenError):
            trace["metrics"]["termination"] = "disconnected"
        finally:
            env.stack.close()
        path = bridge._save_trace(self.out_dir, env.case, trace)
        return dict(env_id=env.env_id, closed=True, total_steps=env.total_steps,
                    trace_path=str(path), summary=trace["metrics"])

    def reset_env(self, env_id: str | None = None) -> dict:
        with self._event("reset", env_id) as (env, row):
            case = replace(self.case, seed=env.case.seed, hand=env.case.hand)
            track, requested_lease = env.track, env.requested_lease_s
            target_id = env.env_id
            try:
                row["trace_path"] = self._finish(env)["trace_path"]
            except (bridge.BridgeTransportError, ReplayTokenError, TimeoutError, OSError):
                self._active.pop(target_id, None)
                if env.timer:
                    env.timer.cancel()
                env.stack.close()
            return self._open(target_id, case, track, requested_lease)

    def _close(self, env_id: str | None, action: str) -> dict:
        with self._event(action, env_id) as (env, row):
            result = self._finish(env, expired=action == "auto_reap")
            row["trace_path"] = result["trace_path"]
            return result

    def close_env(self, env_id: str | None = None) -> dict:
        return self._close(env_id, "close")

    def close_all(self) -> None:
        with self._lock:
            while self._active:
                env = next(iter(self._active.values()))
                action = "auto_reap" if time.monotonic() >= env.deadline else "close"
                self._close(env.env_id, action)

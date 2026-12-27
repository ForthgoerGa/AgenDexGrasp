import hashlib
import json
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from dg_contracts import (
    InvalidContractError,
    Pose7D,
    SensorFrameView,
    TaskId,
)
from dg_records import AuditEvent, CompiledSceneSpec, SimStateSnapshot, TrustedEpisodeRecord

XARM7_JOINT_ORIGINS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.267),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.293),
    (0.0525, 0.0, 0.0),
    (0.0775, 0.0, 0.3425),
    (0.0, 0.0, 0.0),
    (0.076, 0.0, 0.097),
)
XARM7_JOINT_AXES: tuple[str, ...] = ("Z", "Y", "Z", "Y", "Z", "Y", "Z")
PALM_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.120)
GRASP_CAPTURE_RADIUS_M = 0.085
FINGER_CLOSURE_THRESHOLD_RAD = 0.35
_FAULT_NAMES = frozenset(
    {
        "drop_on_hold",
        "table_prop_only",
        "extra_pick",
        "unilateral_bimanual",
        "penetration_spike",
    }
)


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 0.0:
        raise InvalidContractError("zero-norm quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (float(w / norm), float(x / norm), float(y / norm), float(z / norm))


def _axis_rot(axis: str, angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    if axis == "Z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    raise InvalidContractError(f"unsupported joint axis: {axis}")


def _pose_to_mat(pose: Pose7D | Sequence[float]) -> np.ndarray:
    if isinstance(pose, Pose7D):
        xyz = pose.xyz_m
        quat = pose.quat_wxyz
    else:
        xyz = (float(pose[0]), float(pose[1]), float(pose[2]))
        quat = (float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6]))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_to_rot(*quat)
    mat[:3, 3] = np.array(xyz, dtype=np.float64)
    return mat


def _mat_to_pose(mat: np.ndarray) -> Pose7D:
    p = mat[:3, 3]
    return Pose7D(
        xyz_m=(float(p[0]), float(p[1]), float(p[2])),
        quat_wxyz=_rot_to_quat(mat[:3, :3]),
    )


def compute_palm_pose(base_pose: Pose7D, q_arm: Sequence[float]) -> Pose7D:
    if len(q_arm) < 7:
        raise InvalidContractError(f"expected at least 7 arm joints, got {len(q_arm)}")
    pos = np.array(base_pose.xyz_m, dtype=np.float64)
    rot = _quat_to_rot(*base_pose.quat_wxyz)
    for origin, axis, angle in zip(XARM7_JOINT_ORIGINS, XARM7_JOINT_AXES, q_arm[:7]):
        pos = pos + rot @ np.array(origin, dtype=np.float64)
        rot = rot @ _axis_rot(axis, float(angle))
    pos = pos + rot @ np.array(PALM_OFFSET, dtype=np.float64)
    return Pose7D(
        xyz_m=(float(pos[0]), float(pos[1]), float(pos[2])),
        quat_wxyz=_rot_to_quat(rot),
    )


def _confined_fixtures(metadata: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    panels = {}
    for fixture in metadata.get("confined_fixtures", ()):
        if not isinstance(fixture, dict):
            raise InvalidContractError("invalid fixture")
        name = fixture.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise InvalidContractError("invalid fixture name")
        path = "/World/Fixture/" + name
        center = np.asarray(fixture.get("center_m"), dtype=float)
        size = np.asarray(fixture.get("size_m"), dtype=float)
        if (path in panels or center.shape != (3,) or size.shape != (3,)
                or not np.isfinite(center).all() or not np.isfinite(size).all() or (size <= 0).any()):
            raise InvalidContractError("invalid or duplicate fixture")
        panels[path] = center, size
    return panels


def _extract_faults(scene: CompiledSceneSpec) -> set[str]:
    active: set[str] = set()
    meta = scene.task_metadata
    raw = meta.get("fault_injection")
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v and str(k) in _FAULT_NAMES:
                active.add(str(k))
    elif isinstance(raw, (list, tuple, set)):
        for item in raw:
            if str(item) in _FAULT_NAMES:
                active.add(str(item))
    elif isinstance(raw, str) and raw in _FAULT_NAMES:
        active.add(raw)
    for name in _FAULT_NAMES:
        if meta.get(name):
            active.add(name)
    return active


def _causal_sensor_frames(
    tick: int,
    q_robots: tuple[tuple[float, ...], ...],
    object_poses: tuple[Pose7D, ...],
) -> tuple[SensorFrameView, ...]:
    q_round = [[round(v, 5) for v in row] for row in q_robots]
    p_round = [[round(v, 5) for v in p.to_tuple()] for p in object_poses]
    frames: list[SensorFrameView] = []
    for cam_id in ("cam_front", "cam_wrist"):
        body = {"camera_id": cam_id, "tick": tick, "q": q_round, "objects": p_round}
        digest = hashlib.sha256(json.dumps(body, separators=(",", ":")).encode("utf-8")).hexdigest()[:32]
        frames.append(
            SensorFrameView(
                camera_id=cam_id,
                shape=(64, 64, 4),
                digest=digest,
                depth_available=True,
            )
        )
    return tuple(frames)


class DeterministicCpuSimBackend:
    def __init__(self) -> None:
        self._scene: CompiledSceneSpec | None = None
        self._tick: int = 0
        self._sim_time_s: float = 0.0
        self._q: list[np.ndarray] = []
        self._qd: list[np.ndarray] = []
        self._tau: list[np.ndarray] = []
        self._obj_poses: list[np.ndarray] = []
        self._obj_vels_z: list[float] = []
        self._obj_extents: list[tuple[float, float, float]] = []
        self._obj_local_pts: list[np.ndarray] = []
        self._obj_rest_z: list[float] = []
        self._obj_fixed: list[bool] = []
        self._obj_masses: list[float] = []
        self._grasps: dict[int, dict[int, np.ndarray]] = {}
        self._hold_ticks: list[int] = []
        self._dropped_once: list[bool] = []
        self._pair_contacts: set[tuple[int, int]] = set()
        self._max_penetration_m: float = 0.0
        self._last_penetration_m: float = 0.0
        self._link_names: tuple[str, ...] = ()
        self._robot_link_slices: list[tuple[int, int]] = []
        self._last_forces: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._q_hist: list[np.ndarray] = []
        self._obj_hist: list[np.ndarray] = []
        self._force_hist: list[np.ndarray] = []
        self._hand_net_hist_n: list[np.ndarray] = []
        self._hand_scalar_hist_n: list[np.ndarray] = []
        self._body_hand_hist: list[np.ndarray] = []
        self._terminated: bool = False
        self._termination_reason: str = ""
        self._faults: set[str] = set()
        self._sensor_frames: tuple[SensorFrameView, ...] = ()

    def cold_reset(self, scene: CompiledSceneSpec) -> SimStateSnapshot:
        if not scene.embodiments or not scene.objects:
            raise InvalidContractError("scene must have at least one embodiment and one object")
        if scene.hz <= 0.0 or not math.isfinite(scene.hz):
            raise InvalidContractError("scene.hz must be positive and finite")
        if len(scene.initial_robot_q) != len(scene.embodiments):
            raise InvalidContractError("initial_robot_q length must match embodiments")

        self._scene = scene
        self._tick = 0
        self._sim_time_s = 0.0
        self._terminated = False
        self._termination_reason = ""
        self._faults = _extract_faults(scene)
        self._grasps = {}
        self._pair_contacts = set()
        self._max_penetration_m = 0.0
        self._last_penetration_m = 0.0

        self._q = []
        self._qd = []
        self._tau = []
        links: list[str] = []
        self._robot_link_slices = []
        for idx, emb in enumerate(scene.embodiments):
            init_q = np.array(scene.initial_robot_q[idx], dtype=np.float64)
            if init_q.shape != (len(emb.joint_names),):
                raise InvalidContractError(f"initial_robot_q[{idx}] length mismatch")
            if not np.isfinite(init_q).all():
                raise InvalidContractError(f"initial_robot_q[{idx}] contains non-finite value")
            lo = np.array([lim[0] for lim in emb.joint_limits_rad], dtype=np.float64)
            hi = np.array([lim[1] for lim in emb.joint_limits_rad], dtype=np.float64)
            init_q = np.clip(init_q, lo, hi)
            self._q.append(init_q)
            self._qd.append(np.zeros_like(init_q))
            self._tau.append(np.zeros_like(init_q))
            start_idx = len(links)
            links.append(emb.palm_link)
            links.extend(emb.fingertip_links)
            self._robot_link_slices.append((start_idx, len(links)))
        panels = _confined_fixtures(scene.task_metadata)
        self._fixtures = {
            len(links) + i: (center - size / 2, center + size / 2)
            for i, (center, size) in enumerate(panels.values())
        }
        self._link_names = (*links, *panels)

        self._obj_poses = []
        self._obj_vels_z = []
        self._obj_extents = []
        self._obj_local_pts = []
        self._obj_rest_z = []
        self._obj_fixed = []
        self._obj_masses = []
        self._hold_ticks = []
        self._dropped_once = []
        self._spawn_poses = np.asarray(
            [Pose7D.from_sequence(obj["spawn_pose"]).to_tuple() for obj in scene.objects],
            dtype=np.float64,
        )
        for idx, obj in enumerate(scene.objects):
            pose = Pose7D.from_sequence(obj["spawn_pose"])
            ext = tuple(float(v) for v in obj["bbox_extents_m"])
            hidden = obj.get("hidden_props", {})
            mass = float(hidden.get("mass_kg", 0.25))
            fixed = bool(hidden.get("fixed", False))
            self._obj_poses.append(_pose_to_mat(pose))
            self._obj_vels_z.append(0.0)
            self._obj_extents.append((ext[0], ext[1], ext[2]))
            verts = obj.get("vertices_local_m")
            if verts is not None and len(verts):
                self._obj_local_pts.append(np.asarray(verts, dtype=np.float64))
            else:
                sx, sy, sz = ext[0] * 0.5, ext[1] * 0.5, ext[2] * 0.5
                self._obj_local_pts.append(
                    np.array(
                        [
                            (dx_s, dy_s, dz_s)
                            for dx_s in (-sx, sx)
                            for dy_s in (-sy, sy)
                            for dz_s in (-sz, sz)
                        ],
                        dtype=np.float64,
                    )
                )
            rest_z = float(pose.xyz_m[2]) if fixed else self._fixture_rest_heights(idx, self._obj_poses[idx])[0]
            self._obj_rest_z.append(rest_z)
            self._obj_fixed.append(fixed)
            self._obj_masses.append(mass)
            self._hold_ticks.append(0)
            self._dropped_once.append(False)
        if scene.task_metadata.get("clutter_generation") == "random_drop":
            raw_zone = scene.task_metadata.get("drop_zone_xy_m")
            drop_zone: tuple[tuple[float, float], tuple[float, float]] | None = None
            if raw_zone is not None:
                if (
                    not isinstance(raw_zone, (list, tuple)) or len(raw_zone) != 2
                    or not isinstance(raw_zone[0], (list, tuple)) or len(raw_zone[0]) != 2
                    or not isinstance(raw_zone[1], (list, tuple)) or len(raw_zone[1]) != 2
                ):
                    raise InvalidContractError("drop_zone_xy_m must be a 2x2 sequence")
                vals = (raw_zone[0][0], raw_zone[0][1], raw_zone[1][0], raw_zone[1][1])
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
                    raise InvalidContractError("drop_zone_xy_m coordinates must be finite numbers")
                zx0, zy0, zx1, zy1 = (float(v) for v in vals)
                if not all(math.isfinite(v) for v in (zx0, zy0, zx1, zy1)) or zx0 >= zx1 or zy0 >= zy1:
                    raise InvalidContractError("drop_zone_xy_m must satisfy finite x0 < x1 and y0 < y1")
                drop_zone = ((zx0, zy0), (zx1, zy1))
            floor_z = float(scene.table_height_m)
            in_box = bool(panels) and all(f.get("role") == "box" for f in scene.task_metadata["confined_fixtures"])
            if in_box:
                floors = [(lo, hi) for lo, hi in self._fixtures.values() if np.argmin(hi - lo) == 2]
                if len(floors) != 1:
                    raise InvalidContractError("expected one box floor")
                base_lo, base_hi = floors[0]
                floor_z = float(base_hi[2])
                center_xy = (base_hi[:2] + base_lo[:2]) / 2
                lower, upper = base_lo[:2].copy(), base_hi[:2].copy()
                for lo, hi in self._fixtures.values():
                    axis = int(np.argmin(hi - lo))
                    if axis == 2:
                        continue
                    if hi[axis] <= center_xy[axis]:
                        lower[axis] = max(lower[axis], hi[axis])
                    else:
                        upper[axis] = min(upper[axis], lo[axis])
                if drop_zone is not None:
                    lower = np.maximum(lower, drop_zone[0])
                    upper = np.minimum(upper, drop_zone[1])
                drop_zone = (tuple(lower), tuple(upper))
            drop_order = sorted(
                range(len(scene.objects)),
                key=lambda i: (
                    int(scene.objects[i].get("hidden_props", {}).get("drop_order", i)),
                    float(self._obj_poses[i][2, 3]),
                    i,
                ),
            )
            ring = [(0.0, 0.0)]
            for radius in (0.04, 0.08, 0.12):
                for k in range(8):
                    ang = k * (math.tau / 8.0)
                    ring.append((radius * math.cos(ang), radius * math.sin(ang)))
            settled_boxes: list[tuple[float, float, float, float, float]] = []
            for idx in drop_order:
                if self._obj_fixed[idx]:
                    continue
                mat = self._obj_poses[idx]
                x0_orig, y0_orig = float(mat[0, 3]), float(mat[1, 3])
                rot_v = self._obj_local_pts[idx] @ mat[:3, :3].T
                hx = max(float(np.abs(rot_v[:, 0]).max()), 0.005)
                hy = max(float(np.abs(rot_v[:, 1]).max()), 0.005)
                lo_z = max(float(-rot_v[:, 2].min()), 0.005)
                hi_z = max(float(rot_v[:, 2].max()), 0.005)
                offset_x = offset_y = 0.0
                if in_box:
                    low, high = rot_v.min(axis=0), rot_v.max(axis=0)
                    offset_x, offset_y = (high[:2] + low[:2]) / 2
                    hx, hy = (high[:2] - low[:2]) / 2
                    lo_z, hi_z = -low[2], high[2]
                    x0_orig += offset_x
                    y0_orig += offset_y
                    if (high[:2] - low[:2] > upper - lower).any():
                        raise InvalidContractError("object exceeds box opening")
                best = None
                for ox_off, oy_off in (ring[:1] if in_box else ring):
                    cx = x0_orig + ox_off
                    cy = y0_orig + oy_off
                    if drop_zone is not None:
                        if cx - hx < drop_zone[0][0] or cx + hx > drop_zone[1][0]:
                            continue
                        if cy - hy < drop_zone[0][1] or cy + hy > drop_zone[1][1]:
                            continue
                    bx0, bx1 = cx - hx, cx + hx
                    by0, by1 = cy - hy, cy + hy
                    support_z = floor_z
                    for sx0, sx1, sy0, sy1, sz1 in settled_boxes:
                        if bx0 < sx1 and bx1 > sx0 and by0 < sy1 and by1 > sy0 and sz1 > support_z:
                            support_z = sz1
                    score = (support_z, ox_off * ox_off + oy_off * oy_off)
                    if best is None or score < best[0]:
                        best = (score, cx, cy, support_z)
                    if support_z <= floor_z + 1e-6:
                        break
                if best is None:
                    if drop_zone is not None:
                        cx = (
                            min(max(x0_orig, drop_zone[0][0] + hx), drop_zone[1][0] - hx)
                            if drop_zone[0][0] + hx <= drop_zone[1][0] - hx
                            else 0.5 * (drop_zone[0][0] + drop_zone[1][0])
                        )
                        cy = (
                            min(max(y0_orig, drop_zone[0][1] + hy), drop_zone[1][1] - hy)
                            if drop_zone[0][1] + hy <= drop_zone[1][1] - hy
                            else 0.5 * (drop_zone[0][1] + drop_zone[1][1])
                        )
                    else:
                        cx, cy = x0_orig, y0_orig
                    support_z = floor_z
                    for sx0, sx1, sy0, sy1, sz1 in settled_boxes:
                        if cx - hx < sx1 and cx + hx > sx0 and cy - hy < sy1 and cy + hy > sy0 and sz1 > support_z:
                            support_z = sz1
                    best = ((support_z, 0.0), cx, cy, support_z)
                _, x, y, support_z = best
                cz = support_z + lo_z + (0.0 if in_box else 0.0005)
                mat[0, 3] = x - offset_x
                mat[1, 3] = y - offset_y
                mat[2, 3] = cz
                self._obj_rest_z[idx] = cz
                self._spawn_poses[idx] = np.array(_mat_to_pose(mat).to_tuple(), dtype=np.float64)
                settled_boxes.append((x - hx, x + hx, y - hy, y + hy, cz + hi_z))

        self._last_forces = np.zeros((len(self._link_names), 3), dtype=np.float64)
        if panels:
            for i, mat in enumerate(self._obj_poses):
                if self._obj_fixed[i]:
                    continue
                if scene.task_metadata.get("clutter_generation") == "random_drop":
                    continue
                rest = self._obj_rest_z[i]
                mat[2, 3] = rest
                self._spawn_poses[i, 2] = rest
            self._last_penetration_m = self._fixture_contacts(self._last_forces)
            self._max_penetration_m = self._last_penetration_m
        self._q_hist = [self._pack_q_frame()]
        self._obj_hist = [self._pack_obj_frame()]
        self._force_hist = [self._last_forces.copy()]
        self._hand_net_hist_n = [np.zeros(len(scene.embodiments))]
        self._hand_scalar_hist_n = [np.zeros(len(scene.embodiments))]
        self._body_hand_hist = [np.zeros((len(scene.target_indices),), dtype=np.float64)]
        self._grasp_hist: list[frozenset[int]] = [frozenset()]
        self._sensor_frames = _causal_sensor_frames(
            0,
            tuple(tuple(float(v) for v in arr) for arr in self._q),
            tuple(_mat_to_pose(m) for m in self._obj_poses),
        )
        return self.get_state()

    def _pack_q_frame(self) -> np.ndarray:
        max_dof = max(len(arr) for arr in self._q)
        out = np.zeros((len(self._q), max_dof), dtype=np.float64)
        for idx, arr in enumerate(self._q):
            out[idx, : len(arr)] = arr
        return out

    def _pack_obj_frame(self) -> np.ndarray:
        out = np.zeros((len(self._obj_poses), 7), dtype=np.float64)
        for idx, mat in enumerate(self._obj_poses):
            out[idx] = np.array(_mat_to_pose(mat).to_tuple(), dtype=np.float64)
        return out

    def _grasp_distance(self, palm_pos: np.ndarray, obj_idx: int) -> float:
        obj_mat = self._obj_poses[obj_idx]
        obj_pos = obj_mat[:3, 3]
        center_dist = float(np.linalg.norm(palm_pos - obj_pos))
        ext = self._obj_extents[obj_idx]
        local_palm = obj_mat[:3, :3].T @ (palm_pos - obj_pos)
        surface_dist = float(
            np.linalg.norm(
                np.maximum(0.0, np.abs(local_palm) - np.asarray(ext, dtype=np.float64) * 0.5)
            )
        )
        best = min(center_dist, surface_dist + 0.030)
        if max(ext[0], ext[1]) <= 0.16:
            return best
        if ext[1] >= ext[0]:
            half = max(0.0, ext[1] * 0.5 - 0.02)
            local_pts = ((0.0, -half, 0.0), (0.0, half, 0.0))
        else:
            half = max(0.0, ext[0] * 0.5 - 0.02)
            local_pts = ((-half, 0.0, 0.0), (half, 0.0, 0.0))
        for lp in local_pts:
            world_pt = obj_pos + obj_mat[:3, :3] @ np.array(lp, dtype=np.float64)
            best = min(best, float(np.linalg.norm(palm_pos - world_pt)))
        return best

    def _fixture_rest_heights(self, i: int, mat: np.ndarray) -> tuple[float, float]:
        assert self._scene is not None
        if not self._fixtures:
            table_rest_z = self._scene.table_height_m - float(np.min(self._obj_local_pts[i] @ mat[2, :3]))
            return table_rest_z, table_rest_z
        rotated = self._obj_local_pts[i] @ mat[:3, :3].T
        low, high = rotated.min(axis=0), rotated.max(axis=0)
        pos = mat[:3, 3]
        support = self._scene.table_height_m
        for lo, hi in self._fixtures.values():
            if (lo[2] <= self._scene.table_height_m + 1e-9 and np.argmin(hi - lo) == 2
                    and (pos[:2] + high[:2] > lo[:2]).all() and (pos[:2] + low[:2] < hi[:2]).all()):
                support = max(support, float(hi[2]))
        return support - float(low[2]), self._scene.table_height_m - float(low[2])

    def _fixture_contacts(self, forces: np.ndarray) -> float:
        assert self._scene is not None
        peak = 0.0
        for i, mat in enumerate(self._obj_poses):
            if self._obj_fixed[i]:
                continue
            rotated = self._obj_local_pts[i] @ mat[:3, :3].T
            low, high = rotated.min(axis=0), rotated.max(axis=0)
            pos = mat[:3, 3]
            for link, (lo, hi) in self._fixtures.items():
                left, right = pos + high - lo, hi - pos - low
                depth = np.minimum(left, right)
                axis = int(depth.argmin())
                delta = float(depth[axis])
                if delta < -1e-9:
                    continue
                direction = 1 if right[axis] <= left[axis] else -1
                peak = max(peak, delta)
                pos[axis] += direction * max(0., delta)
                load = self._obj_masses[i] * max(0., delta) * self._scene.hz ** 2
                if axis == 2 and direction == 1:
                    load += self._obj_masses[i] * 9.81
                    self._obj_vels_z[i] = 0.
                if i in self._scene.target_indices or i in self._grasps:
                    forces[link, axis] += direction * load
        return peak

    def _palm_fixture_contacts(
        self, forces: np.ndarray, palms: Sequence[np.ndarray], palm_forces_n: np.ndarray, scalar_n: np.ndarray,
    ) -> float:
        peak = 0.
        for robot, palm in enumerate(palms):
            pos = palm[:3, 3]
            for link, (lo, hi) in self._fixtures.items():
                depth = np.minimum(pos - lo, hi - pos)
                axis = int(depth.argmin())
                if depth[axis] > 0:
                    peak = max(peak, float(depth[axis]))
                    load_n = 10000. * depth[axis]
                    direction = 1 if hi[axis] - pos[axis] < pos[axis] - lo[axis] else -1
                    forces[link, axis] += direction * load_n
                    palm_forces_n[robot, axis] -= direction * load_n
                    scalar_n[robot] += load_n
        return peak

    def _substep(self, clamped_targets: list[np.ndarray]) -> None:
        assert self._scene is not None
        scene = self._scene
        dt = 1.0 / scene.hz
        self._tick += 1
        self._sim_time_s = self._tick * dt

        palm_mats: list[np.ndarray] = []
        closures: list[float] = []
        for r_idx, emb in enumerate(scene.embodiments):
            q_prev = self._q[r_idx]
            err = clamped_targets[r_idx] - q_prev
            max_dq = 3.5 * dt
            dq = np.clip(12.0 * err * dt, -max_dq, max_dq)
            lo = np.array([lim[0] for lim in emb.joint_limits_rad], dtype=np.float64)
            hi = np.array([lim[1] for lim in emb.joint_limits_rad], dtype=np.float64)
            q_next = np.clip(q_prev + dq, lo, hi)
            qd_next = (q_next - q_prev) / dt
            tau_next = 20.0 * err - 1.5 * qd_next
            self._q[r_idx] = q_next
            self._qd[r_idx] = qd_next
            self._tau[r_idx] = tau_next
            palm_mats.append(_pose_to_mat(compute_palm_pose(emb.base_pose_world, q_next[: emb.arm_dof])))
            hand_q = q_next[emb.arm_dof :]
            closure = float(np.mean(np.maximum(0.0, hand_q))) if len(hand_q) > 0 else 0.0
            closures.append(closure)

        n_obj = len(self._obj_poses)
        drop_fault = "drop_on_hold" in self._faults
        table_prop_fault = "table_prop_only" in self._faults
        extra_pick_fault = "extra_pick" in self._faults
        unilateral_fault = "unilateral_bimanual" in self._faults
        pen_fault = "penetration_spike" in self._faults
        bimanual_scene = bool(scene.task_metadata.get("bimanual")) and len(scene.embodiments) >= 2

        for obj_idx in range(n_obj):
            holders = self._grasps.get(obj_idx)
            if not holders:
                continue
            for r_idx in list(holders):
                if closures[r_idx] < FINGER_CLOSURE_THRESHOLD_RAD or (unilateral_fault and r_idx >= 1):
                    del holders[r_idx]
            if drop_fault and not self._dropped_once[obj_idx]:
                lifted = float(self._obj_poses[obj_idx][2, 3]) >= self._obj_rest_z[obj_idx] + 0.04
                if lifted and self._hold_ticks[obj_idx] >= max(2, int(0.08 * scene.hz)):
                    holders.clear()
                    self._dropped_once[obj_idx] = True
            if not holders:
                self._grasps.pop(obj_idx, None)
                self._hold_ticks[obj_idx] = 0

        for r_idx in range(len(scene.embodiments)):
            if unilateral_fault and r_idx >= 1:
                continue
            if closures[r_idx] < FINGER_CLOSURE_THRESHOLD_RAD:
                continue
            already_holding = [o for o, h in self._grasps.items() if r_idx in h]
            allow_multi = scene.task_id == TaskId.T5
            if already_holding and not allow_multi:
                continue
            palm_pos = palm_mats[r_idx][:3, 3]
            capture_r = 0.095 if allow_multi else GRASP_CAPTURE_RADIUS_M
            candidates: list[tuple[float, int]] = []
            for obj_idx in range(n_obj):
                if obj_idx in already_holding or self._dropped_once[obj_idx] or self._obj_fixed[obj_idx]:
                    continue
                dist = self._grasp_distance(palm_pos, obj_idx)
                if dist <= capture_r:
                    candidates.append((dist, obj_idx))
            candidates.sort()
            if not candidates:
                continue
            picked_idx = candidates[0][1]
            holders = self._grasps.setdefault(picked_idx, {})
            if r_idx not in holders:
                holders[r_idx] = np.linalg.inv(palm_mats[r_idx]) @ self._obj_poses[picked_idx]
            if allow_multi:
                for _dist, cand_idx in candidates[1:]:
                    if cand_idx in scene.target_indices:
                        sec_holders = self._grasps.setdefault(cand_idx, {})
                        if r_idx not in sec_holders:
                            sec_holders[r_idx] = np.linalg.inv(palm_mats[r_idx]) @ self._obj_poses[cand_idx]
            if extra_pick_fault:
                extra_pool = [
                    idx
                    for idx in (*scene.forbidden_indices, *range(n_obj))
                    if idx not in scene.target_indices and idx != picked_idx
                ]
                if extra_pool:
                    ex_idx = extra_pool[0]
                    ex_holders = self._grasps.setdefault(ex_idx, {})
                    if r_idx not in ex_holders:
                        ex_holders[r_idx] = np.linalg.inv(palm_mats[r_idx]) @ self._obj_poses[ex_idx]

        forces = np.zeros((len(self._link_names), 3), dtype=np.float64)
        scalar_n = np.zeros(len(palm_mats))
        palm_forces_n = np.zeros((len(palm_mats), 3))
        for obj_idx in range(n_obj):
            holders = self._grasps.get(obj_idx)
            rest_z = self._obj_rest_z[obj_idx]
            if holders:
                self._hold_ticks[obj_idx] += 1
                self._obj_vels_z[obj_idx] = 0.0
                holder_ids = sorted(holders)
                if len(holder_ids) >= 2:
                    mats = [palm_mats[r] @ holders[r] for r in holder_ids]
                    avg_pos = np.mean([m[:3, 3] for m in mats], axis=0)
                    new_mat = np.eye(4, dtype=np.float64)
                    new_mat[:3, :3] = mats[0][:3, :3]
                    new_mat[:3, 3] = avg_pos
                    if bimanual_scene and abs(float(palm_mats[0][1, 3] - palm_mats[1][1, 3])) < 0.14:
                        new_mat[:3, :3] = new_mat[:3, :3] @ _axis_rot("X", 0.35)
                else:
                    r_only = holder_ids[0]
                    new_mat = palm_mats[r_only] @ holders[r_only]
                    if bimanual_scene and max(self._obj_extents[obj_idx][:2]) > 0.16:
                        tilt_sign = 1.0 if r_only == 0 else -1.0
                        new_mat[:3, :3] = new_mat[:3, :3] @ _axis_rot("X", tilt_sign * 0.35)
                if table_prop_fault:
                    new_mat[2, 3] = min(float(new_mat[2, 3]), rest_z + 0.008)
                rest_z, table_rest_z = self._fixture_rest_heights(obj_idx, new_mat)
                if self._fixtures:
                    self._obj_rest_z[obj_idx] = rest_z
                new_mat[2, 3] = max(new_mat[2, 3], table_rest_z)
                self._obj_poses[obj_idx] = new_mat
                if not table_prop_fault and float(new_mat[2, 3]) > rest_z + 0.001:
                    weight_n = self._obj_masses[obj_idx] * 9.81
                    share_n = weight_n / len(holder_ids)
                    for r_idx in holder_ids:
                        s_idx, e_idx = self._robot_link_slices[r_idx]
                        tip_start = s_idx + 1
                        tip_count = max(1, e_idx - tip_start)
                        if e_idx > tip_start:
                            fz_each = share_n / tip_count
                            forces[tip_start, 1] += .35 * share_n
                            forces[tip_start:e_idx, 2] += fz_each
                            scalar_n[r_idx] += math.hypot(.35 * share_n, fz_each)
                            if tip_count > 1:
                                lat = -.35 * share_n / (tip_count - 1)
                                forces[tip_start + 1:e_idx, 1] += lat
                                scalar_n[r_idx] += (tip_count - 1) * math.hypot(lat, fz_each)
                        else:
                            forces[s_idx, 2] += share_n
                            scalar_n[r_idx] += share_n
            else:
                z_curr = float(self._obj_poses[obj_idx][2, 3])
                if z_curr > rest_z:
                    vz = self._obj_vels_z[obj_idx] - 9.81 * dt
                    z_next = z_curr + vz * dt
                    if z_next <= rest_z:
                        z_next = rest_z
                        vz = 0.0
                    self._obj_vels_z[obj_idx] = vz
                    self._obj_poses[obj_idx][2, 3] = z_next

        step_pen = 0.
        if self._fixtures:
            step_pen = max(self._fixture_contacts(forces),
                           self._palm_fixture_contacts(forces, palm_mats, palm_forces_n, scalar_n))
        net_n = np.zeros_like(scalar_n)
        for robot, (first, end) in enumerate(self._robot_link_slices):
            net_n[robot] = np.linalg.norm(forces[first:end].sum(axis=0) + palm_forces_n[robot])
        self._hand_net_hist_n.append(net_n)
        self._hand_scalar_hist_n.append(scalar_n)
        aabbs = []
        for i in range(n_obj):
            pi = self._obj_poses[i][:3, 3]
            rot_pts = self._obj_local_pts[i] @ self._obj_poses[i][:3, :3].T
            aabbs.append((pi + rot_pts.min(axis=0), pi + rot_pts.max(axis=0)))
        for i in range(n_obj):
            lo_i, hi_i = aabbs[i]
            for j in range(i + 1, n_obj):
                lo_j, hi_j = aabbs[j]
                ox = float(min(hi_i[0], hi_j[0]) - max(lo_i[0], lo_j[0]))
                oy = float(min(hi_i[1], hi_j[1]) - max(lo_i[1], lo_j[1]))
                oz = float(min(hi_i[2], hi_j[2]) - max(lo_i[2], lo_j[2]))
                if ox > 0.0 and oy > 0.0 and oz > 0.0:
                    pen = min(ox, oy, oz)
                    if pen > 0.001:
                        self._pair_contacts.add((i, j))
                        step_pen = max(step_pen, pen)
        if pen_fault:
            step_pen = max(step_pen, 0.055)
            if n_obj >= 2:
                self._pair_contacts.add((0, 1))

        self._last_penetration_m = step_pen
        self._max_penetration_m = max(self._max_penetration_m, step_pen)
        self._last_forces = forces
        self._q_hist.append(self._pack_q_frame())
        self._obj_hist.append(self._pack_obj_frame())
        self._force_hist.append(forces.copy())
        body_hand = np.zeros((len(scene.target_indices),), dtype=np.float64)
        for slot, tidx in enumerate(scene.target_indices):
            if self._grasps.get(tidx) and float(self._obj_poses[tidx][2, 3]) > self._obj_rest_z[tidx] + 0.001:
                body_hand[slot] = self._obj_masses[tidx] * 9.81 if (scene.task_id != TaskId.T5 or slot < 2 or len(scene.target_indices) <= 2) else 0.0
        self._body_hand_hist.append(body_hand)
        self._grasp_hist.append(frozenset(self._grasps))
        if self._tick >= scene.max_steps:
            self._terminated = True
            self._termination_reason = "horizon_reached"

    def step(self, target_q: tuple[tuple[float, ...], ...], steps: int) -> SimStateSnapshot:
        if self._scene is None:
            raise InvalidContractError("cold_reset must be called before step")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise InvalidContractError(f"steps must be positive int, got {steps!r}")
        scene = self._scene
        if len(target_q) != len(scene.embodiments):
            raise InvalidContractError("target_q robot count mismatch")
        clamped: list[np.ndarray] = []
        for idx, emb in enumerate(scene.embodiments):
            row = np.array(target_q[idx], dtype=np.float64)
            if row.shape != (len(emb.joint_names),):
                raise InvalidContractError(f"target_q[{idx}] length mismatch")
            if not np.isfinite(row).all():
                raise InvalidContractError("target_q contains non-finite value")
            lo = np.array([lim[0] for lim in emb.joint_limits_rad], dtype=np.float64)
            hi = np.array([lim[1] for lim in emb.joint_limits_rad], dtype=np.float64)
            clamped.append(np.clip(row, lo, hi))
        for _ in range(steps):
            if self._terminated:
                break
            self._substep(clamped)
        self._sensor_frames = _causal_sensor_frames(
            self._tick,
            tuple(tuple(float(v) for v in arr) for arr in self._q),
            tuple(_mat_to_pose(m) for m in self._obj_poses),
        )
        return self.get_state()

    def get_state(self) -> SimStateSnapshot:
        if self._scene is None:
            raise InvalidContractError("cold_reset must be called before get_state")
        return SimStateSnapshot(
            tick=self._tick,
            sim_time_s=float(self._sim_time_s),
            q_robots=tuple(tuple(float(v) for v in arr) for arr in self._q),
            qd_robots=tuple(tuple(float(v) for v in arr) for arr in self._qd),
            tau_robots=tuple(tuple(float(v) for v in arr) for arr in self._tau),
            object_poses=tuple(_mat_to_pose(m) for m in self._obj_poses),
            link_forces_n=tuple(
                (float(row[0]), float(row[1]), float(row[2])) for row in self._last_forces
            ),
            link_names=self._link_names,
            sensor_frames=self._sensor_frames,
            penetration_m=float(self._last_penetration_m),
            terminated=self._terminated,
            termination_reason=self._termination_reason,
        )

    def export_record(
        self,
        scene: CompiledSceneSpec,
        observations_sent: tuple[dict[str, Any], ...],
        actions_applied: tuple[dict[str, Any], ...],
        termination_reason: str,
        events: tuple[AuditEvent, ...] = (),
    ) -> TrustedEpisodeRecord:
        if self._scene is None or scene.episode_id != self._scene.episode_id:
            raise InvalidContractError("export_record scene does not match active reset scene")
        q_arr = np.stack(self._q_hist, axis=0)
        obj_arr = np.stack(self._obj_hist, axis=0)
        force_arr = np.stack(self._force_hist, axis=0)
        verts = tuple(np.asarray(obj["vertices_local_m"], dtype=np.float64) for obj in scene.objects)
        meta = dict(scene.task_metadata)
        meta.pop("arm_contact_n", None)
        meta.pop("robot_table_contact_n", None)
        meta.update(
            robot_arm_dofs=[emb.arm_dof for emb in scene.embodiments],
            contact_model="cpu_palm_fingertips",
            contact_channels_supported=dict(arm_contact_n=False, robot_table_contact_n=False,
                                            hand_net_force_n=True, hand_scalar_force_n=True),
            hand_net_force_n=np.stack(self._hand_net_hist_n).tolist(),
            hand_scalar_force_n=np.stack(self._hand_scalar_hist_n).tolist(),
        )
        if scene.task_id == TaskId.T5:
            window = min(len(self._body_hand_hist), math.ceil(scene.hz * scene.hold_s) + 1)
            bh = np.stack(self._body_hand_hist[-window:], axis=0)
            grasp_window = self._grasp_hist[-window:]
            m_tgt = len(scene.target_indices)
            pair_n = np.zeros((window, m_tgt, m_tgt), dtype=np.float64)
            if m_tgt >= 3:
                for f_idx, held in enumerate(grasp_window):
                    for s_i in range(m_tgt):
                        if scene.target_indices[s_i] not in held:
                            continue
                        for s_j in range(s_i + 1, m_tgt):
                            if scene.target_indices[s_j] in held:
                                val = max(0.25, self._obj_masses[scene.target_indices[s_j]] * 2.5)
                                pair_n[f_idx, s_i, s_j] = val
                                pair_n[f_idx, s_j, s_i] = val
            meta["t5_body_hand_contact_n"] = bh.tolist()
            meta["t5_pair_contact_n"] = pair_n.tolist()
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
            link_names=self._link_names,
            object_vertices_local=verts,
            spawn_poses=self._spawn_poses.copy(),
            observations_sent=tuple(observations_sent),
            actions_applied=tuple(actions_applied),
            termination_reason=termination_reason or self._termination_reason or "completed",
            object_pair_contacts=tuple(sorted(self._pair_contacts)),
            max_penetration_m=float(self._max_penetration_m),
            hidden_object_props=tuple(dict(o.get("hidden_props", {})) for o in scene.objects),
            robot_base_poses=tuple(e.base_pose_world for e in scene.embodiments),
            robot_joint_names=tuple(e.joint_names for e in scene.embodiments),
            object_names=tuple(str(o.get("name", f"obj_{i}")) for i, o in enumerate(scene.objects)),
            task_metadata=meta,
            events=tuple(events),
        )

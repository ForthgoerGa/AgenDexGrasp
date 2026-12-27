import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dg_contracts import (
    ExecutionMode,
    InvalidContractError,
    ObservationTrack,
    Pose7D,
    TaskId,
    to_json_dict,
)

from .audit import AuditEvent, AuditTrail


_HAND_LINK_TOKENS = (
    "hand",
    "palm",
    "thumb",
    "index",
    "mid",
    "ring",
    "pinky",
    "finger",
    "tip",
)


def _quat_wxyz_to_matrix(quat: Pose7D | tuple[float, float, float, float] | list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(quat.quat_wxyz if isinstance(quat, Pose7D) else quat, dtype=np.float64)
    w, x, y, z = arr / max(float(np.linalg.norm(arr)), 1e-12)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _parts_to_vertices(parts: list[dict[str, Any]]) -> np.ndarray:
    corners_box = np.array(list(itertools.product((-0.5, 0.5), repeat=3)), dtype=np.float64)
    octant = corners_box * 2.0 / np.sqrt(3.0)
    pts_list: list[np.ndarray] = []
    for part in parts:
        pose = np.asarray(part.get("pose", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)), dtype=np.float64)
        rot = _quat_wxyz_to_matrix(pose[3:7])
        pos = pose[:3]
        shape = str(part.get("shape", "box")).lower()
        size = np.asarray(part.get("size", (0.05, 0.05, 0.05)), dtype=np.float64)
        if shape == "box":
            local = corners_box * size[:3]
        elif shape == "cylinder":
            r = float(size[0])
            hz = float(size[1]) * 0.5
            angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            xs = r * np.cos(angles)
            ys = r * np.sin(angles)
            local = np.vstack(
                (
                    np.column_stack((xs, ys, np.full_like(xs, -hz))),
                    np.column_stack((xs, ys, np.full_like(xs, hz))),
                )
            )
        elif shape == "sphere":
            r = float(size[0])
            axes = np.vstack((np.eye(3), -np.eye(3))) * r
            local = np.vstack((axes, octant * r))
        else:
            local = corners_box * size[:3]
        pts_list.append(local @ rot.T + pos)
    if not pts_list:
        return corners_box * 0.05
    return np.vstack(pts_list)


def _legacy_object_vertices(z: Any, scene_obj: dict[str, Any], obj_idx: int) -> np.ndarray:
    for key in (f"hull_{obj_idx}",):
        if key in z:
            return np.asarray(z[key], dtype=np.float64)
    if obj_idx == 0 and "hull_a" in z:
        return np.asarray(z["hull_a"], dtype=np.float64)
    if obj_idx == 1 and "hull_b" in z:
        return np.asarray(z["hull_b"], dtype=np.float64)
    if obj_idx == 0 and "collision_vertices" in z:
        return np.asarray(z["collision_vertices"], dtype=np.float64)
    parts = scene_obj.get("parts")
    if isinstance(parts, list) and parts:
        return _parts_to_vertices(parts)
    ext = scene_obj.get("bbox_extents_m")
    if isinstance(ext, (list, tuple)) and len(ext) == 3:
        sx, sy, sz = (float(v) for v in ext)
    else:
        sx = sy = sz = 0.05
    return np.array(list(itertools.product((-0.5, 0.5), repeat=3)), dtype=np.float64) * np.array([sx, sy, sz])


def _positive_timing(value: object) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer))
            or not math.isfinite(value) or value <= 0.0):
        raise InvalidContractError("hz and hold_s must be positive finite values")
    return float(value)


@dataclass
class TrustedEpisodeRecord:
    episode_id: str
    task_id: TaskId
    track: ObservationTrack
    mode: ExecutionMode
    split_name: str
    split_digest: str
    seed_commitment: str
    asset_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    embodiment_ids: tuple[str, ...]
    urdf_sha256s: tuple[str, ...]
    target_indices: tuple[int, ...]
    forbidden_indices: tuple[int, ...]
    protected_indices: tuple[int, ...]
    table_height_m: float
    hz: float
    hold_s: float
    q: np.ndarray
    object_poses: np.ndarray
    link_forces_n: np.ndarray
    link_names: tuple[str, ...]
    object_vertices_local: tuple[np.ndarray, ...]
    spawn_poses: np.ndarray
    observations_sent: tuple[dict[str, Any], ...]
    actions_applied: tuple[dict[str, Any], ...]
    termination_reason: str
    object_pair_contacts: tuple[tuple[int, int], ...] = ()
    max_penetration_m: float = 0.0
    hidden_object_props: tuple[dict[str, float | str], ...] = ()
    robot_base_poses: tuple[Pose7D, ...] = ()
    robot_joint_names: tuple[tuple[str, ...], ...] = ()
    object_names: tuple[str, ...] = ()
    task_metadata: dict[str, Any] = field(default_factory=dict)
    events: tuple[AuditEvent, ...] = ()

    def __post_init__(self) -> None:
        self.q = np.asarray(self.q, dtype=np.float64)
        self.object_poses = np.asarray(self.object_poses, dtype=np.float64)
        self.link_forces_n = np.asarray(self.link_forces_n, dtype=np.float64)
        self.spawn_poses = np.asarray(self.spawn_poses, dtype=np.float64)
        self.object_vertices_local = tuple(
            np.asarray(v, dtype=np.float64) for v in self.object_vertices_local
        )
        self.validate()

    def validate(self) -> None:
        if not self.episode_id or not self.split_name or not self.split_digest:
            raise InvalidContractError("episode_id, split_name and split_digest must be non-empty")
        _positive_timing(self.hz)
        _positive_timing(self.hold_s)
        if self.q.ndim != 3 or self.q.shape[0] == 0 or self.q.shape[1] == 0 or self.q.shape[2] == 0:
            raise InvalidContractError(f"invalid q shape: {self.q.shape}")
        t_steps, r_count, _ = self.q.shape
        if self.object_poses.ndim != 3 or self.object_poses.shape[0] != t_steps or self.object_poses.shape[2] != 7:
            raise InvalidContractError(f"invalid object_poses shape: {self.object_poses.shape}")
        n_obj = self.object_poses.shape[1]
        if n_obj == 0 or self.spawn_poses.shape != (n_obj, 7):
            raise InvalidContractError(f"invalid spawn_poses shape: {self.spawn_poses.shape}")
        if len(self.object_vertices_local) != n_obj:
            raise InvalidContractError("object_vertices_local count must match object count")
        for verts in self.object_vertices_local:
            if verts.ndim != 2 or verts.shape[0] == 0 or verts.shape[1] != 3 or not np.isfinite(verts).all():
                raise InvalidContractError("each object_vertices_local must be finite (V, 3)")
        if self.link_forces_n.ndim != 3 or self.link_forces_n.shape[:2] != (t_steps, len(self.link_names)) or self.link_forces_n.shape[2] != 3:
            raise InvalidContractError("link_forces_n shape mismatch against (T, L, 3)")
        for arr in (self.q, self.object_poses, self.link_forces_n, self.spawn_poses):
            if not np.isfinite(arr).all():
                raise InvalidContractError("non-finite simulation trajectory array")
        if not np.allclose(np.linalg.norm(self.object_poses[:, :, 3:], axis=-1), 1.0, atol=1e-3):
            raise InvalidContractError("non-unit quaternion in object_poses")
        if not np.allclose(np.linalg.norm(self.spawn_poses[:, 3:], axis=-1), 1.0, atol=1e-3):
            raise InvalidContractError("non-unit quaternion in spawn_poses")
        if len(self.asset_ids) != n_obj or len(self.family_ids) != n_obj:
            raise InvalidContractError("asset_ids and family_ids must align with objects")
        if len(self.embodiment_ids) != r_count or len(self.urdf_sha256s) != r_count:
            raise InvalidContractError("embodiment_ids and urdf_sha256s must align with robots")
        if not self.target_indices:
            raise InvalidContractError("target_indices must be non-empty")
        for idx in (*self.target_indices, *self.forbidden_indices, *self.protected_indices):
            if idx < 0 or idx >= n_obj:
                raise InvalidContractError(f"object index out of range: {idx}")
        if self.events and not AuditTrail.verify_chain(self.events):
            raise InvalidContractError("audit event chain failed integrity verification")

    def save_bundle(self, directory: Path | str) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        robots = []
        for idx, emb_id in enumerate(self.embodiment_ids):
            base = (
                list(self.robot_base_poses[idx].to_tuple())
                if idx < len(self.robot_base_poses)
                else [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            )
            joints = (
                list(self.robot_joint_names[idx])
                if idx < len(self.robot_joint_names)
                else [f"j_{j}" for j in range(self.q.shape[2])]
            )
            robots.append({"embodiment_id": emb_id, "urdf_sha256": self.urdf_sha256s[idx], "base": base, "joints": joints})
        objects = []
        for i in range(len(self.asset_ids)):
            objects.append(
                {
                    "name": self.object_names[i] if i < len(self.object_names) else f"obj_{i}",
                    "asset_id": self.asset_ids[i],
                    "family_id": self.family_ids[i],
                    "hidden_props": dict(self.hidden_object_props[i]) if i < len(self.hidden_object_props) else {},
                }
            )
        scene_meta = {
            "episode_id": self.episode_id,
            "task_id": self.task_id.value,
            "track": self.track.value,
            "mode": self.mode.value,
            "split_name": self.split_name,
            "split_digest": self.split_digest,
            "seed_commitment": self.seed_commitment,
            "target_indices": list(self.target_indices),
            "forbidden_indices": list(self.forbidden_indices),
            "protected_indices": list(self.protected_indices),
            "table_height_m": self.table_height_m,
            "fps": self.hz,
            "hold_s": self.hold_s,
            "max_penetration_m": self.max_penetration_m,
            "object_pair_contacts": [list(p) for p in self.object_pair_contacts],
            "task_metadata": self.task_metadata,
            "robots": robots,
            "objects": objects,
            "termination_reason": self.termination_reason,
        }
        (root / "scene.json").write_text(json.dumps(scene_meta, indent=2), encoding="utf-8")
        vert_counts = np.array([len(v) for v in self.object_vertices_local], dtype=np.int64)
        vert_packed = np.vstack(self.object_vertices_local)
        np.savez(
            root / "trace.npz",
            q=self.q,
            objects=self.object_poses,
            contact=self.link_forces_n,
            links=np.asarray(self.link_names, dtype=np.str_),
            spawn=self.spawn_poses,
            vertex_counts=vert_counts,
            vertices_packed=vert_packed,
        )
        audit_doc = {
            "observations_sent": list(self.observations_sent),
            "actions_applied": list(self.actions_applied),
            "events": [
                {
                    "campaign_id": e.campaign_id,
                    "submission_id": e.submission_id,
                    "episode_id": e.episode_id,
                    "tick": e.tick,
                    "event_seq": e.event_seq,
                    "kind": e.kind,
                    "payload": e.payload,
                    "prev_digest": e.prev_digest,
                    "digest": e.digest,
                }
                for e in self.events
            ],
        }
        (root / "audit.json").write_text(json.dumps(to_json_dict(audit_doc), indent=2), encoding="utf-8")
        return root

    @classmethod
    def load_bundle(cls, directory: Path | str) -> "TrustedEpisodeRecord":
        root = Path(directory)
        scene = json.loads((root / "scene.json").read_text(encoding="utf-8"))
        audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
        with np.load(root / "trace.npz", allow_pickle=False) as z:
            q = z["q"]
            object_poses = z["objects"]
            link_forces_n = z["contact"]
            link_names = tuple(str(x) for x in z["links"].tolist())
            spawn_poses = z["spawn"]
            counts = z["vertex_counts"].tolist()
            packed = z["vertices_packed"]
        vertices = []
        offset = 0
        for count in counts:
            vertices.append(packed[offset : offset + count])
            offset += count
        events = tuple(AuditEvent(**item) for item in audit.get("events", []))
        return cls(
            episode_id=scene["episode_id"],
            task_id=TaskId(scene["task_id"]),
            track=ObservationTrack(scene["track"]),
            mode=ExecutionMode(scene["mode"]),
            split_name=scene["split_name"],
            split_digest=scene["split_digest"],
            seed_commitment=scene["seed_commitment"],
            asset_ids=tuple(o["asset_id"] for o in scene["objects"]),
            family_ids=tuple(o["family_id"] for o in scene["objects"]),
            embodiment_ids=tuple(r["embodiment_id"] for r in scene["robots"]),
            urdf_sha256s=tuple(r["urdf_sha256"] for r in scene["robots"]),
            target_indices=tuple(int(i) for i in scene["target_indices"]),
            forbidden_indices=tuple(int(i) for i in scene["forbidden_indices"]),
            protected_indices=tuple(int(i) for i in scene["protected_indices"]),
            table_height_m=float(scene["table_height_m"]),
            hz=scene["fps"],
            hold_s=scene["hold_s"],
            q=q,
            object_poses=object_poses,
            link_forces_n=link_forces_n,
            link_names=link_names,
            object_vertices_local=tuple(vertices),
            spawn_poses=spawn_poses,
            observations_sent=tuple(audit["observations_sent"]),
            actions_applied=tuple(audit["actions_applied"]),
            termination_reason=scene["termination_reason"],
            object_pair_contacts=tuple((int(a), int(b)) for a, b in scene.get("object_pair_contacts", [])),
            max_penetration_m=float(scene.get("max_penetration_m", 0.0)),
            hidden_object_props=tuple(o.get("hidden_props", {}) for o in scene["objects"]),
            robot_base_poses=tuple(Pose7D.from_sequence(r["base"]) for r in scene["robots"]),
            robot_joint_names=tuple(tuple(r["joints"]) for r in scene["robots"]),
            object_names=tuple(o["name"] for o in scene["objects"]),
            task_metadata=dict(scene.get("task_metadata", {})),
            events=events,
        )

    @classmethod
    def load_legacy_pilot_bundle(cls, directory: Path | str) -> "TrustedEpisodeRecord":
        root = Path(directory)
        scene = json.loads((root / "scene.json").read_text(encoding="utf-8"))
        metrics_path = root / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        with np.load(root / "trace.npz", allow_pickle=False) as z:
            q = np.asarray(z["q"], dtype=np.float64)
            object_poses = np.asarray(z["objects"], dtype=np.float64)
            n_obj = object_poses.shape[1]
            vertices = tuple(
                _legacy_object_vertices(z, scene["objects"][i] if i < len(scene.get("objects", [])) else {}, i)
                for i in range(n_obj)
            )
            if "initial" in z:
                spawn_poses = np.asarray(z["initial"], dtype=np.float64)
            elif scene.get("objects") and all("initial" in o for o in scene["objects"][:n_obj]):
                spawn_poses = np.asarray([o["initial"] for o in scene["objects"][:n_obj]], dtype=np.float64)
            else:
                spawn_poses = object_poses[0].copy()

            raw_links = tuple(
                str(x)
                for x in (
                    z["contact_links"].tolist()
                    if "contact_links" in z
                    else z["contact_labels"].tolist()
                )
            )
            hz = _positive_timing(scene.get("fps", 120.0))
            hold_s = _positive_timing(metrics.get("hold_s", metrics.get("test_duration_s", scene.get("hold_s", 1.0))))
            window = min(object_poses.shape[0], math.ceil(hz * hold_s) + 1)
            meta: dict[str, Any] = {"legacy_bundle": True}
            max_pen = float(metrics.get("max_penetration_m", 0.0))
            if "penetration_m" in z:
                max_pen = max(max_pen, float(np.asarray(z["penetration_m"], dtype=np.float64).max()))

            if "contact_forces_N" in z:
                cf = np.asarray(z["contact_forces_N"], dtype=np.float64)
                hand_cols = [
                    i
                    for i, name in enumerate(raw_links)
                    if any(tok in name.lower() for tok in _HAND_LINK_TOKENS)
                ]
                if not hand_cols:
                    hand_cols = list(range(len(raw_links)))
                table_cols = [
                    i
                    for i, name in enumerate(raw_links)
                    if "table" in name.lower() and i not in hand_cols
                ]
                kept_cols = [*hand_cols, *table_cols]
                link_names = tuple(raw_links[i] for i in kept_cols)
                link_forces_n = cf[:, :, kept_cols, :].sum(axis=1)
                body_hand = np.linalg.norm(cf[-window:][:, :, hand_cols, :], axis=-1).sum(axis=-1)
                meta["t5_body_hand_contact_n"] = body_hand.tolist()
                if "pair_forces_N" in z:
                    pf = np.linalg.norm(np.asarray(z["pair_forces_N"], dtype=np.float64)[-window:], axis=-1)
                    meta["t5_pair_contact_n"] = pf.tolist()
                else:
                    other_cols = [i for i, name in enumerate(raw_links) if name.lower() == "other_block"]
                    if other_cols and n_obj == 2:
                        pf = np.zeros((window, 2, 2), dtype=np.float64)
                        other_mag = np.linalg.norm(cf[-window:][:, :, other_cols[0], :], axis=-1)
                        pf[:, 0, 1] = other_mag[:, 0]
                        pf[:, 1, 0] = other_mag[:, 1]
                        meta["t5_pair_contact_n"] = pf.tolist()
                if "rest" in z:
                    rest = np.asarray(z["rest"], dtype=np.float64)
                    meta["settle_drift_m"] = float(
                        np.linalg.norm(rest[:, :, :3] - object_poses[0, :, :3], axis=-1).max()
                    )
            elif "forces_N" in z:
                link_forces_n = np.asarray(z["forces_N"], dtype=np.float64)
                link_names = raw_links
            else:
                link_forces_n = np.asarray(z["contact"], dtype=np.float64)
                link_names = raw_links

        task_raw = scene.get("task", 1)
        task_enum = TaskId(f"T{int(task_raw)}") if isinstance(task_raw, int) or str(task_raw).isdigit() else TaskId(str(task_raw))
        raw_targets = scene.get("target_indices")
        if raw_targets is not None:
            target_indices = tuple(int(i) for i in raw_targets)
        elif task_enum == TaskId.T5:
            target_indices = tuple(range(n_obj))
        else:
            target_indices = (0,)
        if task_enum == TaskId.T6:
            meta["bimanual"] = True
            if "max_tilt_deg" in metrics:
                meta.setdefault("max_tilt_deg", 15.0)
        objs_scene = scene.get("objects", [])
        obj_names = tuple(
            str(objs_scene[i].get("name", f"obj_{i}")) if i < len(objs_scene) else f"obj_{i}"
            for i in range(n_obj)
        )
        asset_ids = tuple(
            str(objs_scene[i].get("asset_id", obj_names[i])) if i < len(objs_scene) else obj_names[i]
            for i in range(n_obj)
        )
        robots_scene = scene.get("robots", [])
        n_robots = q.shape[1]
        emb_ids = tuple(
            str(robots_scene[r].get("embodiment_id", f"robot_{r}")) if r < len(robots_scene) else f"robot_{r}"
            for r in range(n_robots)
        )
        urdf_shas = tuple(
            str(robots_scene[r].get("urdf_sha256", "legacy_urdf")) if r < len(robots_scene) else "legacy_urdf"
            for r in range(n_robots)
        )
        digest_src = hashlib.sha256(str(root.name).encode("utf-8")).hexdigest()[:16]
        return cls(
            episode_id=f"legacy_{task_enum.value.lower()}_{root.name}_{digest_src[:8]}",
            task_id=task_enum,
            track=ObservationTrack.G1,
            mode=ExecutionMode.FROZEN_POLICY,
            split_name=str(scene.get("split", "train")),
            split_digest=f"legacy_{digest_src}",
            seed_commitment=str(scene.get("case", root.name)),
            asset_ids=asset_ids,
            family_ids=asset_ids,
            embodiment_ids=emb_ids,
            urdf_sha256s=urdf_shas,
            target_indices=target_indices,
            forbidden_indices=(),
            protected_indices=(),
            table_height_m=float(scene.get("table_z", 0.0)),
            hz=hz,
            hold_s=hold_s,
            q=q,
            object_poses=object_poses,
            link_forces_n=link_forces_n,
            link_names=link_names,
            object_vertices_local=vertices,
            spawn_poses=spawn_poses,
            observations_sent=(),
            actions_applied=(),
            termination_reason=str(metrics.get("reason", "completed")),
            max_penetration_m=max_pen,
            object_names=obj_names,
            task_metadata=meta,
        )

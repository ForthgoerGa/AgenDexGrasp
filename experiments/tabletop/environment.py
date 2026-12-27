"""Shared physical installation. Only the bimanual configuration changes the mounts."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from dg_assets import load_urdf_collision_geometry, mirror_shadow_urdf, mirror_xhand_urdf, probe_robot_embodiment_urdf
from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_records import CompiledSceneSpec
import numpy as np

from assembly import assembled_path, mirror_preassembled, verify_staged
from embodiments import ARMS, CONNECTORS, HANDS, LEGACY_ARM, PREASSEMBLED, ArmSpec, canonical_id, components
from identity import scene_fingerprint, validate_scene
from tabletop_spec import ENVIRONMENT_ID, INSTALLATION, SPEC

BASE_Z = INSTALLATION["base_z_m"]
ARM = INSTALLATION["arm_home_rad"]
FINGERS = INSTALLATION["finger_home_rad"]
MIRRORS = {"xhand": mirror_xhand_urdf, "shadow": mirror_shadow_urdf}
PALMS = {key: hand.palm_link for key, hand in HANDS.items()}
TIPS = {key: hand.fingertip_links for key, hand in HANDS.items()}

@dataclass(frozen=True)
class Installation:
    workbench_meshes: dict
    embodiments: tuple[EmbodimentPublicSpec, ...]
    paths: tuple[Path, ...]
    digests: tuple[str, ...]
    homes: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, kw_only=True)
class TabletopScene(CompiledSceneSpec):
    environment_id = ENVIRONMENT_ID
    physics = SPEC["physics"]

    installation: Installation
    sample_root: Path

    def fingerprint(self) -> str:
        return scene_fingerprint(self)

    def validate_environment(self) -> None:
        validate_scene(self)

    @property
    def workbench_meshes(self):
        return self.installation.workbench_meshes

    @property
    def robot_paths(self):
        return self.installation.paths

    @property
    def robot_path(self) -> Path:
        return self.robot_paths[0]


@lru_cache
def furniture() -> dict:
    from workbench import bench

    return bench()


def _parse_vec3(node, attr: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if node is None or not node.get(attr):
        return default
    vals = tuple(float(v) for v in node.get(attr).split())
    if len(vals) != 3:
        raise ValueError(f"invalid URDF vector for {attr}")
    return vals


def _urdf_kinematic_joints(root: ET.Element, arm_joint_names: set[str]) -> tuple[KinematicJointSpec, ...]:
    specs: list[KinematicJointSpec] = []
    for node in root.findall("joint"):
        jtype = node.get("type", "")
        if jtype not in ("fixed", "revolute", "continuous", "prismatic"):
            continue
        parent = node.find("parent")
        child = node.find("child")
        name = node.get("name", "")
        if not name or parent is None or child is None:
            continue
        origin = node.find("origin")
        axis = node.find("axis")
        limit = node.find("limit")
        mimic = node.find("mimic")
        limits_rad = None
        vel_limit = None
        if jtype != "fixed":
            cap = 3.14 if name in arm_joint_names else 3.0
            if limit is not None:
                if jtype in ("revolute", "prismatic"):
                    lo = limit.get("lower")
                    hi = limit.get("upper")
                    if lo is not None and hi is not None:
                        limits_rad = (float(lo), float(hi))
                raw_vel = limit.get("velocity")
                if raw_vel is not None:
                    v = float(raw_vel)
                    if math.isfinite(v) and v > 0.0:
                        vel_limit = min(v, cap)
            if vel_limit is None:
                vel_limit = cap
        mimic_joint = mimic.get("joint") if mimic is not None and mimic.get("joint") else None
        mimic_mult = float(mimic.get("multiplier", "1.0")) if mimic_joint else 1.0
        mimic_off = float(mimic.get("offset", "0.0")) if mimic_joint else 0.0
        specs.append(
            KinematicJointSpec(
                name=name,
                parent=parent.attrib["link"],
                child=child.attrib["link"],
                joint_type=jtype,
                origin_xyz_m=_parse_vec3(origin, "xyz", (0.0, 0.0, 0.0)),
                origin_rpy_rad=_parse_vec3(origin, "rpy", (0.0, 0.0, 0.0)),
                axis=_parse_vec3(axis, "xyz", (1.0, 0.0, 0.0)),
                limits_rad=limits_rad,
                velocity_limit_rad_s=vel_limit,
                mimic_joint=mimic_joint,
                mimic_multiplier=mimic_mult,
                mimic_offset_rad=mimic_off,
            )
        )
    return tuple(specs)


def _enclosing_spheres_for_triangles(
    link_name: str,
    pts: np.ndarray,
    tris: np.ndarray,
    *,
    max_radius_m: float = 0.038,
    max_depth: int = 5,
) -> list[tuple[str, tuple[float, float, float], float]]:
    tri_pts = pts[tris]
    centroids = tri_pts.mean(axis=1)
    out: list[tuple[str, tuple[float, float, float], float]] = []

    def split(indices: np.ndarray, depth: int) -> None:
        verts = tri_pts[indices].reshape(-1, 3)
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        center = 0.5 * (lo + hi)
        radius = float(np.linalg.norm(verts - center, axis=1).max())
        if radius <= max_radius_m or depth >= max_depth or len(indices) <= 2:
            out.append((link_name, (float(center[0]), float(center[1]), float(center[2])), radius + 0.001))
            return
        sub_c = centroids[indices]
        centered = sub_c - sub_c.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vh[0]
        med = float(np.median(proj))
        left = indices[proj <= med]
        right = indices[proj > med]
        if len(left) == 0 or len(right) == 0:
            half = len(indices) // 2
            order = np.argsort(proj)
            left, right = indices[order[:half]], indices[order[half:]]
        split(left, depth + 1)
        split(right, depth + 1)

    split(np.arange(len(tris), dtype=int), 0)
    return out


def _enclosing_spheres_for_box(
    link_name: str,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    max_radius_m: float = 0.038,
    max_depth: int = 5,
) -> list[tuple[str, tuple[float, float, float], float]]:
    center = 0.5 * (lo + hi)
    radius = float(0.5 * np.linalg.norm(hi - lo))
    if radius <= max_radius_m or max_depth <= 0:
        return [(link_name, (float(center[0]), float(center[1]), float(center[2])), radius + 0.001)]
    axis = int(np.argmax(hi - lo))
    mid = 0.5 * (lo[axis] + hi[axis])
    hi_l = hi.copy()
    hi_l[axis] = mid
    lo_r = lo.copy()
    lo_r[axis] = mid
    return (
        _enclosing_spheres_for_box(link_name, lo, hi_l, max_radius_m=max_radius_m, max_depth=max_depth - 1)
        + _enclosing_spheres_for_box(link_name, lo_r, hi, max_radius_m=max_radius_m, max_depth=max_depth - 1)
    )


def _urdf_link_collision_spheres(
    path: Path, robots: Path, tree_root: ET.Element,
) -> tuple[tuple[str, tuple[float, float, float], float], ...]:
    if not tree_root.findall("link/collision"):
        return ()
    geom = load_urdf_collision_geometry(path, allowed_root=robots, max_vertices_per_piece=2**63 - 1)
    spheres: list[tuple[str, tuple[float, float, float], float]] = []
    for piece in geom.pieces:
        pts = np.asarray(piece.vertices_link_m, dtype=float)
        if len(pts) == 0:
            continue
        if piece.faces:
            tris = np.asarray(piece.faces, dtype=int)
            spheres.extend(_enclosing_spheres_for_triangles(piece.link_name, pts, tris))
        else:
            lo = np.asarray(piece.bbox_min_m, dtype=float)
            hi = np.asarray(piece.bbox_max_m, dtype=float)
            spheres.extend(_enclosing_spheres_for_box(piece.link_name, lo, hi))
    return tuple(spheres)


def _coupled_limits(joints: tuple[KinematicJointSpec, ...], desc: dict) -> tuple:
    bounds = dict(zip(desc["joint_names"], desc["joint_limits_rad"], strict=True))
    speeds = {j.name: j.velocity_limit_rad_s for j in joints if j.name in bounds}
    for follower in joints:
        name = follower.mimic_joint
        if not name:
            continue
        if name not in bounds:
            raise ValueError("mimic requires an independent source")
        scale, offset = follower.mimic_multiplier, follower.mimic_offset_rad
        if not scale:
            if follower.limits_rad and not follower.limits_rad[0] <= offset <= follower.limits_rad[1]:
                raise ValueError("constant mimic outside limits")
            continue
        if follower.limits_rad:
            a, b = sorted((v - offset) / scale for v in follower.limits_rad)
            lo, hi = bounds[name]
            lo, hi = max(lo, a), min(hi, b)
            if lo > hi:
                raise ValueError(f"empty coupled interval for {name}")
            bounds[name] = lo, hi
        if follower.velocity_limit_rad_s is not None:
            speeds[name] = min(speeds[name] or math.inf, follower.velocity_limit_rad_s / abs(scale))
    adjusted = tuple(
        replace(j, limits_rad=bounds[j.name], velocity_limit_rad_s=speeds[j.name])
        if j.name in bounds else j for j in joints
    )
    return adjusted, tuple(bounds.values())


def arm_home_rad(key: str, arm: ArmSpec, dual: bool) -> tuple[float, ...]:
    if dual:
        return arm.dual_home_rad if arm.dual_home_rad is not None else arm.home_rad
    if key in {
        "kuka__sharpa_wrist__linkerhand_l30",
        "kuka__straight_0deg__linkerhand_l30",
        "kuka__yaw_45deg__linkerhand_l30",
    }:
        # INVARIANT: Retracting the shoulder by 0.5 rad raises the lowest L30 finger from 68 mm to at least 288 mm during the return sweep.
        return (arm.home_rad[0], arm.home_rad[1] - 0.5, *arm.home_rad[2:])
    return arm.home_rad


def _robot(robots: Path, hand: str, side: str, dual: bool, *, candidate_arm: ArmSpec | None = None):
    key = canonical_id(hand) if candidate_arm is None else hand
    if key in MIRRORS or key in PREASSEMBLED:
        family = PREASSEMBLED.get(key, key)
        arm = LEGACY_ARM if key in MIRRORS else ARMS["xarm7"]
        model = HANDS[family]
        path = robots / f"xarm7_{family}_{side}.urdf"
        palm, tips = model.palm_link, model.fingertip_links
        if side == "left":
            right = robots / f"xarm7_{family}_right.urdf"
            if path.read_bytes() != MIRRORS.get(key, mirror_preassembled)(right.read_bytes()):
                raise ValueError(f"rebuild the left {key} from the verified right assembly")
            palm = "left_" + palm.removeprefix("right_")
            tips = tuple("left_" + name.removeprefix("right_") for name in tips)
    else:
        if candidate_arm is None:
            arm, _, model = components(key)
            path = assembled_path(robots, key, side)
        else:
            arm_id, connector, hand_id = key.split("__")
            if arm_id != candidate_arm.arm_id or connector not in CONNECTORS or hand_id not in HANDS:
                raise ValueError("candidate components do not match")
            arm, model = candidate_arm, HANDS[hand_id]
            path = robots / f"{key}_{side}.urdf"
            if path.is_symlink() or not (robots / "manifest.json").is_file():
                raise ValueError("unverified candidate assembly")
        prefix = side + "_hand_"
        palm = prefix + model.palm_link
        tips = tuple(prefix + name for name in model.fingertip_links)
    desc = probe_robot_embodiment_urdf(path, allowed_root=robots)
    if (len(desc["arm_joint_names"]), len(desc["hand_joint_names"])) != (arm.dof, model.dof):
        raise ValueError("assembly joint count mismatch")
    tree_root = ET.parse(path).getroot()
    if not {palm, *tips} <= {x.get("name") for x in tree_root.findall("link")}:
        raise ValueError("missing palm or tip link")
    kinematic_joints = _urdf_kinematic_joints(tree_root, set(desc["arm_joint_names"]))
    limits = desc["joint_limits_rad"]
    if key not in MIRRORS:
        verify_staged(robots, path, tree_root)
        if len(kinematic_joints) != len(tree_root.findall("joint")) or not tree_root.findall("link/collision"):
            raise ValueError("incomplete robot kinematics or collision geometry")
        kinematic_joints, limits = _coupled_limits(kinematic_joints, desc)
    home = arm_home_rad(key, arm, dual) + model.finger_home_rad
    if not all(lo <= v <= hi for v, (lo, hi) in zip(home, limits, strict=True)):
        raise ValueError("invalid tabletop home pose")
    direction = (1 if side == "right" else -1) if dual else 0
    yaw = direction * math.radians(arm.dual_yaw_deg)
    base = Pose7D((0., -arm.dual_half_spacing_m * direction, arm.base_z_m), (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)))
    link_spheres = _urdf_link_collision_spheres(path, robots, tree_root)
    body = EmbodimentPublicSpec(
        path.stem, side, base, desc["joint_names"], limits,
        palm, tips, arm.dof, model.dof, kinematic_joints, link_spheres,
    )
    return body, path, desc["sha256"], home


@lru_cache
def _workbench():
    return {key: furniture()[key] for key in ("Worktop", "Frame", "Feet")}


@lru_cache
def installation(robots: Path, hand: str, dual: bool) -> Installation:
    return _installation(robots, hand, dual)


def _installation(robots: Path, hand: str, dual: bool, *, candidate_arm: ArmSpec | None = None) -> Installation:
    mounts = [_robot(robots, hand, "right", dual, candidate_arm=candidate_arm)]
    if dual:
        mounts.append(_robot(robots, hand, "left", True, candidate_arm=candidate_arm))
    bodies, paths, digests, homes = zip(*mounts, strict=True)
    bench = _workbench()
    if "Frame" in bench and bodies[0].base_pose_world.xyz_m[2] > BASE_Z:
        import trimesh

        supports = [bench["Frame"]]
        for body in bodies:
            x, y, z = body.base_pose_world.xyz_m
            riser = trimesh.creation.cylinder(radius=.08, height=z - BASE_Z, sections=48)
            supports.append(riser.apply_translation((x, y, (z + BASE_Z) / 2)))
        bench = dict(bench, Frame=trimesh.util.concatenate(supports))
    return Installation(bench, bodies, paths, digests, homes)

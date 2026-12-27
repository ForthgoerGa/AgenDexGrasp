from pathlib import Path
from collections.abc import Sequence
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
from numpy.typing import ArrayLike

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D

from .math3d import euler_xyz_to_matrix, matrix_to_pose7d, matrix_to_quat_wxyz, pose7d_to_matrix

Vec3 = tuple[float, float, float]
BasePose = Pose7D | ArrayLike | None
_ZERO = (0., 0., 0.)
_HAND = ("thumb_bend", "thumb_rota1", "thumb_rota2", "index_bend", "index1", "index2",
         "mid1", "mid2", "ring1", "ring2", "pinky1", "pinky2")
_XHAND_URDF = (
    "hand_thumb_bend_joint", "hand_thumb_rota_joint1", "hand_thumb_rota_joint2",
    "hand_index_bend_joint", "hand_index_joint1", "hand_index_joint2",
    "hand_mid_joint1", "hand_mid_joint2", "hand_middle_joint1", "hand_middle_joint2",
    "hand_ring_joint1", "hand_ring_joint2", "hand_pinky_joint1", "hand_pinky_joint2",
    "hand_thumb_joint1", "hand_thumb_joint2", "hand_thumb_joint3",
    "hand_index_spread_joint",
    "thumb_bend_joint", "thumb_rota_joint1", "thumb_rota_joint2",
    "thumb_joint1", "thumb_joint2", "thumb_joint3",
    "index_bend_joint", "index_spread_joint", "index_joint1", "index_joint2",
    "mid_joint1", "mid_joint2", "middle_joint1", "middle_joint2",
    "ring_joint1", "ring_joint2", "pinky_joint1", "pinky_joint2",
)
_HAND_SUFFIXES = _HAND + _XHAND_URDF


def _is_hand_joint(name: str) -> bool:
    return (
        name.endswith(_HAND_SUFFIXES)
        or name.startswith(("hand_", "right_hand_", "left_hand_"))
        or "_hand_" in name
    )


def _vector(node, key, default="0 0 0"):
    values = tuple(map(float, (node.get(key, default) if node is not None else default).split()))
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("invalid URDF vector")
    return values


@dataclass(frozen=True)
class UrdfArmHandChain:
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    origins: tuple[Vec3, ...]
    axes: tuple[Vec3, ...]
    palm_offset: Vec3 = _ZERO
    base_pose: Pose7D = Pose7D(_ZERO, (1., 0., 0., 0.))
    origin_rpys: tuple[Vec3, ...] = ()
    palm_rpy: Vec3 = _ZERO

    @property
    def joint_names(self):
        return self.arm_joint_names + self.hand_joint_names

    @property
    def arm_dof(self):
        return len(self.arm_joint_names)

    @property
    def hand_dof(self):
        return len(self.hand_joint_names)

    @classmethod
    def from_urdf_xml(cls, xml_text: str) -> "UrdfArmHandChain":
        joints = ElementTree.fromstring(xml_text).findall("joint")
        movable = [j for j in joints if j.get("type") in ("revolute", "continuous")]
        hand = [j for j in movable if _is_hand_joint(j.attrib["name"])]
        arm = [j for j in movable if j not in hand]
        if not arm or len(arm) > 7:
            raise ValueError("expected one serial arm with up to seven revolute joints")
        by_child = {j.find("child").attrib["link"]: j for j in joints if j.find("child") is not None}
        base = np.eye(4)
        if by_child:
            def depth(joint):
                seen = set()
                while joint is not None:
                    if joint in seen:
                        raise ValueError("cyclic URDF")
                    seen.add(joint)
                    joint = by_child.get(joint.find("parent").attrib["link"])
                return len(seen)
            arm.sort(key=depth)
            parent = by_child.get(arm[0].find("parent").attrib["link"])
            while parent is not None:
                if parent.get("type") != "fixed":
                    raise ValueError("expected a fixed base")
                transform = np.eye(4)
                origin = parent.find("origin")
                transform[:3, :3] = euler_xyz_to_matrix(_vector(origin, "rpy"))
                transform[:3, 3] = _vector(origin, "xyz")
                base = transform @ base
                parent = by_child.get(parent.find("parent").attrib["link"])
            for first, second in zip(arm, arm[1:]):
                if first.find("child").get("link") != second.find("parent").get("link"):
                    raise ValueError("expected directly connected arm joints")
        fixed = [j for j in joints if j.get("type") == "fixed"]
        palm = next((j for j in fixed if "palm" in j.attrib["name"]
                     or (j.find("child") is not None and "palm" in j.find("child").get("link"))), None)
        origin = palm.find("origin") if palm is not None else None
        return cls(
            tuple(j.attrib["name"] for j in arm), tuple(j.attrib["name"] for j in hand),
            tuple(_vector(j.find("origin"), "xyz") for j in arm),
            tuple(_vector(j.find("axis"), "xyz", "1 0 0") for j in arm),
            _vector(origin, "xyz"), base_pose=matrix_to_pose7d(base),
            origin_rpys=tuple(_vector(j.find("origin"), "rpy") for j in arm),
            palm_rpy=_vector(origin, "rpy"),
        )


def default_xarm7_xhand_chain(side="right") -> UrdfArmHandChain:
    if side not in ("right", "left"):
        raise ValueError("expected left or right")
    z, y = (0., 0., 1.), (0., 1., 0.)
    return UrdfArmHandChain(
        tuple(f"joint{i}" for i in range(1, 8)), _HAND,
        ((0., 0., .267), _ZERO, (0., 0., .293), (.0525, 0., 0.),
         (.0775, 0., .3425), _ZERO, (.076, 0., .097)),
        (z, y, z, y, z, y, z), (0., 0., .120),
        Pose7D((0., -.58 if side == "right" else .58, 0.), (1., 0., 0., 0.)),
    )


def _model(chain, base_pose):
    base = chain.base_pose if base_pose is None else base_pose
    if isinstance(base, Pose7D) or np.shape(base) == (7,):
        base = pose7d_to_matrix(base)
    base = np.asarray(base, dtype=float)
    if base.shape != (4, 4):
        raise ValueError("expected a single base pose")
    rpys = chain.origin_rpys or (_ZERO,) * chain.arm_dof
    links = []
    for origin, axis, rpy in zip(chain.origins, chain.axes, rpys, strict=True):
        norm = np.linalg.norm(axis)
        if not norm:
            raise ValueError("zero joint axis")
        x, y, z = unit = np.asarray(axis) / norm
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        links.append((np.asarray(origin), euler_xyz_to_matrix(rpy), unit, skew, skew @ skew))
    return base, links, np.asarray(chain.palm_offset), euler_xyz_to_matrix(chain.palm_rpy)


def _forward(model, q):
    base, links, offset, palm_rotation = model
    p, r = base[:3, 3], base[:3, :3]
    pivots, axes = [], []
    for angle, (origin, fixed, axis, skew, square) in zip(q, links, strict=True):
        p = p + r @ origin
        r = r @ fixed
        pivots.append(p)
        axes.append(r @ axis)
        r = r @ (np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*square)
    return p + r @ offset, r @ palm_rotation, np.array(pivots), np.array(axes)


def _array(values, shape):
    data = np.asarray(values, dtype=float)
    if (data.shape[-len(shape):] != shape or data.ndim > len(shape) + 1
            or not data.size or not np.isfinite(data).all()):
        raise ValueError(f"expected finite samples of shape {shape}")
    return data


def forward_kinematics(chain, q_arm, base_pose=None):
    model = _model(chain, base_pose)
    q = _array(q_arm, (chain.arm_dof,))
    if q.ndim == 1:
        return _forward(model, q)[:2]
    poses = [_forward(model, row)[:2] for row in q]
    return tuple(np.stack(items) for items in zip(*poses))


def _pose_error(position, rotation, p, r):
    quat = matrix_to_quat_wxyz(rotation @ r.T)
    length = np.linalg.norm(quat[1:])
    omega = quat[1:] * (2 * np.arctan2(length, quat[0]) / max(length, 1e-15))
    return np.concatenate((position - p, omega))


def _solve(model, initial, position, rotation, max_iters, damping, bounds):
    q = initial.copy() if bounds is None else np.clip(initial, *bounds)
    best, minimum = q, np.inf
    regularizer = np.eye(6) * damping**2
    rng = np.random.default_rng(0)
    for iteration in range(max_iters + 1):
        p, r, pivots, axes = _forward(model, q)
        error = _pose_error(position, rotation, p, r)
        score = np.linalg.norm(error)
        if score < minimum:
            best, minimum = q, score
        if score < 1e-6 or iteration == max_iters:
            break
        jac = np.vstack((np.cross(axes, p - pivots).T, axes.T))
        step = jac.T @ np.linalg.solve(jac @ jac.T + regularizer, error)
        if np.linalg.norm(step) < 1e-8:
            step = rng.normal(0, .05, q.shape)
        q = q + step / max(1., np.max(np.abs(step)) / .4)
        if bounds is not None:
            q = np.clip(q, *bounds)
    return best


def inverse_kinematics(chain, q_init, target_pos_m, target_rot, base_pose=None,
                       max_iters=64, damping=0.05, joint_limits_rad=None,
                       limit_margin_rad: float = 0.0) -> np.ndarray:
    if max_iters < 1 or not np.isfinite(damping) or damping <= 0:
        raise ValueError("positive iteration count and damping required")
    model = _model(chain, base_pose)
    q = _array(q_init, (chain.arm_dof,))
    p = _array(target_pos_m, (3,))
    r = _array(target_rot, (3, 3))
    bounds = None
    if joint_limits_rad is not None:
        limits = np.asarray(joint_limits_rad, dtype=float)[:chain.arm_dof]
        if (limits.shape != (chain.arm_dof, 2) or not np.isfinite(limits).all()
                or not np.isfinite(limit_margin_rad) or limit_margin_rad < 0):
            raise ValueError("invalid joint limits or margin")
        bounds = limits[:, 0] + limit_margin_rad, limits[:, 1] - limit_margin_rad
        if np.any(bounds[0] > bounds[1]):
            raise ValueError("empty joint range")
    batch = np.broadcast_shapes(q.shape[:-1], p.shape[:-1], r.shape[:-2])
    if not batch:
        return _solve(model, q, p, r, max_iters, damping, bounds)
    samples = zip(np.broadcast_to(q, batch+(chain.arm_dof,)),
                  np.broadcast_to(p, batch+(3,)), np.broadcast_to(r, batch+(3, 3)))
    return np.stack([_solve(model, *sample, max_iters, damping, bounds) for sample in samples])


def phase_ramp(steps: int) -> np.ndarray:
    if steps < 1:
        raise ValueError("positive step count required")
    return np.arange(1, steps + 1) / steps


def linear_joint_trajectory(start, end, steps: int) -> np.ndarray:
    if steps < 1:
        raise ValueError("positive step count required")
    return np.linspace(start, end, steps + 1)[1:]


def grasp_approach_basis(yaw_rad: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    forward = np.array([c, s, 0.])
    lateral = np.array([-s, c, 0.])
    angle = np.deg2rad(pitch_deg)
    z = np.sin(angle) * forward - [0., 0., np.cos(angle)]
    z /= np.linalg.norm(z)
    return np.column_stack((np.cross(-lateral, z), -lateral, z)), forward, lateral


def smoothstep_quintic(steps: int) -> np.ndarray:
    if steps < 1:
        raise ValueError("positive step count required")
    t = np.arange(1, steps + 1, dtype=float) / steps
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


def xhand_self_collision_filtered_pairs(link_names: Sequence[str]) -> tuple[tuple[str, str], ...]:
    def digit(name):
        return next((token for token in ("thumb", "index", "mid", "ring", "pinky")
                     if token in name), None)

    def proximal(name):
        return "thumb" not in name and ("link1" in name or "spread" in name)

    pairs = set()
    for i, first in enumerate(link_names):
        for j in range(i + 1, len(link_names)):
            second = link_names[j]
            if j <= 9:
                exclude = j - i <= 2
            elif i == 9:
                exclude = (not second.endswith(("link2", "link3", "link4"))
                           or second.endswith("thumb_link2"))
            else:
                exclude = i > 9 and ((digit(first) and digit(first) == digit(second))
                                     or (proximal(first) and proximal(second)))
            if exclude:
                pairs.add((first, second))
    return tuple(sorted(pairs))


@dataclass(frozen=True)
class _Joint:
    name: str
    parent: str
    child: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    limits: tuple[float, float]
    velocity_limit: float | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @classmethod
    def parse(cls, node: ElementTree.Element) -> "_Joint":
        kind = node.get("type")
        if kind not in ("fixed", "revolute", "continuous", "prismatic"):
            raise ValueError("unsupported joint type")
        parent, child = node.find("parent"), node.find("child")
        if parent is None or child is None or not node.get("name"):
            raise ValueError("missing joint name or endpoint")
        origin = np.eye(4)
        origin[:3, :3] = euler_xyz_to_matrix(_vector(node.find("origin"), "rpy"))
        origin[:3, 3] = _vector(node.find("origin"), "xyz")
        axis = np.array(_vector(node.find("axis"), "xyz", "1 0 0"))
        norm = np.linalg.norm(axis)
        if kind != "fixed":
            if not norm or not np.isfinite(norm):
                raise ValueError("invalid joint axis")
            axis /= norm
        limit = node.find("limit")
        limits = (-np.inf, np.inf)
        velocity_limit = None
        if limit is not None:
            if kind in ("revolute", "prismatic"):
                limits = (float(limit.get("lower", "-inf")), float(limit.get("upper", "inf")))
                if not limits[0] <= limits[1]:
                    raise ValueError("invalid joint limits")
            raw_vel = limit.get("velocity")
            if raw_vel is not None:
                vel = float(raw_vel)
                if np.isfinite(vel) and vel > 0.0:
                    velocity_limit = vel
        mimic = node.find("mimic")
        mimic_joint = None
        mimic_mult = 1.0
        mimic_off = 0.0
        if mimic is not None and mimic.get("joint"):
            mimic_joint = mimic.get("joint")
            mimic_mult = float(mimic.get("multiplier", "1.0"))
            mimic_off = float(mimic.get("offset", "0.0"))
        return cls(
            node.get("name"), parent.get("link"), child.get("link"), kind,
            origin, axis, limits, velocity_limit, mimic_joint, mimic_mult, mimic_off,
        )

    @classmethod
    def from_spec(cls, spec: KinematicJointSpec) -> "_Joint":
        origin = np.eye(4)
        origin[:3, :3] = euler_xyz_to_matrix(spec.origin_rpy_rad)
        origin[:3, 3] = spec.origin_xyz_m
        axis = np.array(spec.axis, dtype=float)
        if spec.joint_type != "fixed":
            norm = np.linalg.norm(axis)
            if not norm or not np.isfinite(norm):
                raise ValueError("invalid joint axis")
            axis /= norm
        limits = spec.limits_rad if spec.limits_rad is not None else (-np.inf, np.inf)
        return cls(
            spec.name, spec.parent, spec.child, spec.joint_type,
            origin, axis, limits, spec.velocity_limit_rad_s,
            spec.mimic_joint, spec.mimic_multiplier, spec.mimic_offset_rad,
        )


def _rpy(rotation: np.ndarray) -> Vec3:
    c = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], c)
    if c < 1e-12:
        return 0., pitch, np.arctan2(-rotation[0, 1], rotation[1, 1])
    return (np.arctan2(rotation[2, 1], rotation[2, 2]), pitch,
            np.arctan2(rotation[1, 0], rotation[0, 0]))


@dataclass(frozen=True)
class UrdfKinematicTree:
    link_names: tuple[str, ...]
    root_link: str
    leaf_links: tuple[str, ...]
    active_joint_names: tuple[str, ...]
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    _ordered: tuple[_Joint, ...]
    _trunk: tuple[_Joint, ...]
    palm_link: str = ""
    joint_velocity_limits_rad_s: tuple[float | None, ...] = ()

    @classmethod
    def _build(
        cls,
        names: tuple[str, ...],
        joints: list[_Joint],
        *,
        palm_link: str | None = None,
        arm_joint_names: Sequence[str] = (),
    ) -> "UrdfKinematicTree":
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("missing or duplicate link name")
        children: dict[str, list[_Joint]] = {name: [] for name in names}
        parent_of: dict[str, _Joint] = {}
        roots = set(names)
        if len({j.name for j in joints}) != len(joints):
            raise ValueError("duplicate joint name")
        for j in joints:
            if j.parent not in children or j.child not in roots:
                raise ValueError("invalid link or multiple parents")
            roots.remove(j.child)
            children[j.parent].append(j)
            parent_of[j.child] = j
        if len(roots) != 1:
            raise ValueError("cyclic or disconnected URDF")
        root = roots.pop()
        ordered = list(children[root])
        for j in ordered:
            ordered.extend(children[j.child])
        if len(ordered) != len(joints):
            raise ValueError("disconnected cycle")
        active = [j for j in joints if j.kind != "fixed" and j.mimic_joint is None]
        active_set = {j.name for j in active}
        for j in joints:
            if j.mimic_joint is not None and j.mimic_joint not in active_set:
                raise ValueError(f"unknown mimic target {j.mimic_joint!r}")
        if palm_link is not None:
            if palm_link not in children:
                raise ValueError(f"unknown palm link {palm_link!r}")
            path: list[_Joint] = []
            cur = palm_link
            while cur != root:
                edge = parent_of[cur]
                path.append(edge)
                cur = edge.parent
            path.reverse()
            trunk = path
            resolved_palm = palm_link
        else:
            moving = set()
            for j in reversed(ordered):
                if j.kind != "fixed" or j.child in moving:
                    moving.add(j.parent)
            trunk = []
            link = root
            while children[link] and "palm" not in link.lower():
                branches = [j for j in children[link] if j.kind != "fixed" or j.child in moving]
                if not branches:
                    branches = [j for j in children[link] if "palm" in j.child] or children[link]
                if len(branches) != 1:
                    break
                j = branches[0]
                if j.kind == "prismatic" or (j.kind != "fixed" and _is_hand_joint(j.name)):
                    break
                trunk.append(j)
                link = j.child
            resolved_palm = link
        trunk_arm = tuple(j.name for j in trunk if j.kind != "fixed" and j.mimic_joint is None)
        if arm_joint_names:
            requested = tuple(arm_joint_names)
            if requested != trunk_arm:
                raise ValueError("arm_joint_names do not match trunk active joints")
            arm = requested
        else:
            arm = trunk_arm
        return cls(
            names, root, tuple(n for n in names if not children[n]),
            tuple(j.name for j in active), arm,
            tuple(j.name for j in active if j.name not in arm),
            tuple(j.limits for j in active), tuple(ordered), tuple(trunk),
            resolved_palm, tuple(j.velocity_limit for j in active),
        )

    @classmethod
    def from_urdf_path(cls, urdf_path: str | Path, *, palm_link: str | None = None) -> "UrdfKinematicTree":
        path = Path(urdf_path)
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("symlink in URDF path")
        return cls.from_urdf_xml(path.read_text(encoding="utf-8"), palm_link=palm_link)

    @classmethod
    def from_urdf_xml(cls, xml_text: str, *, palm_link: str | None = None) -> "UrdfKinematicTree":
        robot = ElementTree.fromstring(xml_text)
        names = tuple(link.get("name") for link in robot.findall("link"))
        joints = [_Joint.parse(node) for node in robot.findall("joint")]
        return cls._build(names, joints, palm_link=palm_link)

    @classmethod
    def from_kinematic_joints(
        cls,
        kinematic_joints: Sequence[KinematicJointSpec],
        *,
        palm_link: str | None = None,
        arm_joint_names: Sequence[str] = (),
    ) -> "UrdfKinematicTree":
        if not kinematic_joints:
            raise ValueError("kinematic_joints must be non-empty")
        joints = [_Joint.from_spec(spec) for spec in kinematic_joints]
        seen: list[str] = []
        seen_set: set[str] = set()
        for j in joints:
            for link in (j.parent, j.child):
                if link not in seen_set:
                    seen_set.add(link)
                    seen.append(link)
        return cls._build(tuple(seen), joints, palm_link=palm_link, arm_joint_names=arm_joint_names)

    def link_transforms(self, q_active: ArrayLike, base_pose: BasePose = None) -> dict[str, np.ndarray]:
        q = np.asarray(q_active, dtype=float)
        if q.shape != (len(self.active_joint_names),) or not np.isfinite(q).all():
            raise ValueError("expected one finite active joint vector")
        values = dict(zip(self.active_joint_names, q))
        base = np.eye(4) if base_pose is None else base_pose
        if isinstance(base, Pose7D) or np.shape(base) == (7,):
            base = pose7d_to_matrix(base)
        base = np.asarray(base, dtype=float)
        matrix_to_pose7d(base)
        frames = {self.root_link: base.copy()}
        for j in self._ordered:
            frame = frames[j.parent] @ j.origin
            if j.kind != "fixed":
                angle = (
                    j.mimic_multiplier * values[j.mimic_joint] + j.mimic_offset
                    if j.mimic_joint is not None
                    else values[j.name]
                )
                if j.kind == "prismatic":
                    frame[:3, 3] += frame[:3, :3] @ j.axis * angle
                else:
                    x, y, z = j.axis
                    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    frame[:3, :3] = frame[:3, :3] @ (
                        np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew))
            frames[j.child] = frame
        return frames

    def arm_hand_chain(self, base_pose: BasePose = None) -> UrdfArmHandChain:
        if not 1 <= len(self.arm_joint_names) <= 7:
            raise ValueError("expected a serial arm with one to seven rotary joints")
        origins, rpys, axes = [], [], []
        fixed = np.eye(4)
        for j in self._trunk:
            if j.kind == "fixed":
                fixed = fixed @ j.origin
                continue
            if j.kind == "prismatic" or j.mimic_joint is not None:
                raise ValueError(f"unsupported trunk joint {j.name!r} for serial rotary arm chain")
            transform = fixed @ j.origin
            origins.append(tuple(transform[:3, 3]))
            rpys.append(_rpy(transform[:3, :3]))
            axes.append(tuple(j.axis))
            fixed = np.eye(4)
        if len(origins) != len(self.arm_joint_names):
            raise ValueError("arm chain length mismatch")
        base = Pose7D(_ZERO, (1., 0., 0., 0.)) if base_pose is None else (
            base_pose if isinstance(base_pose, Pose7D) else matrix_to_pose7d(pose7d_to_matrix(base_pose) if np.shape(base_pose) == (7,) else base_pose)
        )
        return UrdfArmHandChain(self.arm_joint_names, self.hand_joint_names, tuple(origins),
                                tuple(axes), tuple(fixed[:3, 3]), base,
                                tuple(rpys), _rpy(fixed[:3, :3]))


def kinematic_tree_from_embodiment(embodiment: EmbodimentPublicSpec) -> UrdfKinematicTree:
    if not embodiment.kinematic_joints:
        raise ValueError("embodiment does not declare kinematic_joints")
    return UrdfKinematicTree.from_kinematic_joints(
        embodiment.kinematic_joints,
        palm_link=embodiment.palm_link,
        arm_joint_names=embodiment.joint_names[:embodiment.arm_dof],
    )


def arm_hand_chain_from_embodiment(embodiment: EmbodimentPublicSpec) -> UrdfArmHandChain:
    tree = kinematic_tree_from_embodiment(embodiment)
    return tree.arm_hand_chain(base_pose=embodiment.base_pose_world)


def solve_independent_dls_ik(
    chain: UrdfArmHandChain, q_init: ArrayLike, target_pos_m: ArrayLike,
    target_rot: ArrayLike, base_pose: BasePose = None, max_iters: int = 28,
    damping: float = .001, step_limit_rad: float = .22, joint_limits_rad: ArrayLike | None = None,
    limit_margin_rad: float = .015, tol: float = 8e-5,
) -> np.ndarray:
    if (max_iters < 1 or min(damping, step_limit_rad, tol) <= 0 or limit_margin_rad < 0
            or not np.isfinite([damping, step_limit_rad, tol, limit_margin_rad]).all()):
        raise ValueError("invalid IK parameters")
    model = _model(chain, base_pose)
    initial = _array(q_init, (chain.arm_dof,))
    positions = _array(target_pos_m, (3,))
    rotations = _array(target_rot, (3, 3))
    batch = np.broadcast_shapes(initial.shape[:-1], positions.shape[:-1], rotations.shape[:-2])
    size = batch or (1,)
    q = np.broadcast_to(initial, size + (chain.arm_dof,)).copy()
    positions = np.broadcast_to(positions, size + (3,))
    rotations = np.broadcast_to(rotations, size + (3, 3))
    if joint_limits_rad is not None:
        limits = np.asarray(joint_limits_rad, dtype=float)
        if limits.ndim != 2 or limits.shape[1] != 2 or len(limits) < chain.arm_dof:
            raise ValueError("invalid joint limits")
        low, high = limits[:chain.arm_dof].T
        low, high = low + limit_margin_rad, high - limit_margin_rad
        if not np.all(low <= high):
            raise ValueError("empty joint range")
        q = np.clip(q, low, high)
    active = np.ones(size, dtype=bool)
    regularizer = damping * np.eye(6)
    for _ in range(max_iters):
        for i in np.flatnonzero(active):
            p, r, pivots, axes = _forward(model, q[i])
            error = _pose_error(positions[i], rotations[i], p, r)
            if np.max(np.abs(error)) < tol:
                active[i] = False
                continue
            jac = np.vstack((np.cross(axes, p - pivots).T, axes.T))
            step = jac.T @ np.linalg.solve(jac @ jac.T + regularizer, error)
            q[i] += step / max(1., np.max(np.abs(step)) / step_limit_rad)
            if joint_limits_rad is not None:
                q[i] = np.clip(q[i], low, high)
        if not active.any():
            break
    return q if batch else q[0]

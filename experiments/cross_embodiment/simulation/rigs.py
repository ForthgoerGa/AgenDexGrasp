"""Build the numerical rigs from local URDFs and the experiment mount settings."""

import json
import os
from pathlib import Path
from functools import cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
import trimesh as tm
from cloud_grasp.clouds import bench, environment_pc
from cloud_grasp.pads import calibrate
from cloud_grasp.profiles import read

FILES = {
    "XHand": "standard/xarm7_xhand_right.urdf",
    "Shadow": "standard/xarm7_shadow_right.urdf",
    "XHandPro": "pro/xarm7_xhandpro.urdf",
    "Wuji": "wuji/urdf/right.urdf",
    "Franka": "panda/robots/franka_panda.urdf",
}
FILES["xArm7"] = FILES["XHand"]
PALM = {
    "XHand": "right_hand_link",
    "Shadow": "palm",
    "XHandPro": "right_hand_link",
    "Wuji": "palm_link",
}


FILES.update(
    xArm6="arm_xarm6.urdf",
    UR5="ur5/ur5.urdf",
    Sharpa="hand_sharpa_wave.urdf",
    wrist="xarm7__straight_0deg__sharpa_wave_right.urdf",
)
PALM["Sharpa"] = "right_hand_C_MC"
MOUNTS = json.loads(Path(__file__).with_name("mounts.json").read_text())


def robot_root():
    env_root = os.environ.get("AG_ROBOTS_ROOT")
    if env_root:
        return Path(env_root)
    return Path(__file__).resolve().parents[3] / "assets" / "robots"


def pose(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    mat = np.eye(4)
    mat[:3, 3] = xyz
    mat[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
    return mat


def vec(element, key, default="0 0 0"):
    return np.fromstring(element.get(key, default), sep=" ")


def origin(element):
    o = element.find("origin")
    return np.eye(4) if o is None else pose(vec(o, "xyz"), vec(o, "rpy"))


@cache
def model(name):
    return ET.parse(robot_root() / FILES[name]).getroot()


def joint(model_name, name):
    return model(model_name).find(f"joint[@name='{name}']")


@cache
def chain(arm):
    if arm in ("UR5", "xArm6"):
        joints = [j for j in model(arm).findall("joint") if j.get("type") == "revolute"]
        links = [joints[0].find("parent").get("link")]
        for j in joints:
            assert j.find("parent").get("link") == links[-1]
            links.append(j.find("child").get("link"))
        assert len(joints) == 6
        return (
            links,
            [origin(j) for j in joints],
            np.array([vec(j.find("axis"), "xyz") for j in joints]),
            np.array(
                [
                    [float(j.find("limit").get(k)) for j in joints]
                    for k in ("lower", "upper")
                ]
            ),
        )
    links = ["link_base" if arm == "xArm7" else "panda_link0"]
    transforms, limits, axes = [], [], []
    for i in range(1, 8):
        j = joint(arm, ("panda_" if arm == "Franka" else "") + f"joint{i}")
        assert j.find("parent").get("link") == links[-1]
        links.append(j.find("child").get("link"))
        transforms.append(origin(j))
        axes.append(vec(j.find("axis"), "xyz"))
        limits.append([float(j.find("limit").get(k)) for k in ("lower", "upper")])
    return links, transforms, np.array(axes), np.array(limits).T


@cache
def adapter(wrist):
    if wrist == "Vertical":
        return origin(joint("XHand", "xhand_xarm_mount_base_joint")) @ origin(
            joint("XHand", "xhand_mount_joint")
        )
    assert wrist == "Parallel"
    return pose((0, 0, 0.045))


def palm_offset(hand):
    if hand == "Sharpa":
        return origin(joint("wrist", "right_wrist"))
    if hand == "Wuji":
        return pose((0, 0, 0.009))
    if hand == "Shadow":
        return np.linalg.inv(origin(joint("XHand", "xhand_mount_joint"))) @ origin(
            joint(hand, "shadow_mount_joint")
        )
    return pose()


def geometry(g, folder):
    if g.tag == "box":
        return tm.creation.box(vec(g, "size"))
    if g.tag == "cylinder":
        return tm.creation.cylinder(float(g.get("radius")), float(g.get("length")))
    assert g.tag == "mesh"
    path = g.get("filename")
    if path.startswith("package://franka_description/"):
        path = robot_root() / "panda" / path.split("/", 3)[3]
    mesh = tm.load_mesh(folder / path, process=False, skip_materials=True)
    mesh.apply_scale(vec(g, "scale", "1 1 1"))
    return mesh


@cache
def visual(name, link):
    node = model(name).find(f"link[@name='{link}']")
    parts = [
        geometry(
            v.find("geometry")[0], (robot_root() / FILES[name]).parent
        ).apply_transform(origin(v))
        for v in node.findall("visual")
    ]
    return tm.util.concatenate(parts) if parts else None


@cache
def open_hand(hand):
    frames = {PALM[hand]: pose()}
    angles = {}
    for _ in range(len(model(hand).findall("link"))):
        count = len(frames)
        for j in model(hand).findall("joint"):
            a, b = [j.find(t).get("link") for t in ("parent", "child")]
            if a not in frames or b in frames:
                continue
            if j.get("type") != "fixed":
                limit = j.find("limit")
                assert j.get("type") == "revolute" and float(
                    limit.get("lower")
                ) <= 0 <= float(limit.get("upper"))
                angles[j.get("name")] = 0.0
            frames[b] = frames[a] @ origin(j)
        if count == len(frames):
            break
    return frames, angles


@cache
def hull(mesh):
    if mesh is None or max(mesh.extents) < 0.006:
        return None
    obj = mesh.convex_hull
    if len(obj.faces) > 260:
        obj = obj.simplify_quadric_decimation(face_count=260).convex_hull
    return np.asarray(obj.vertices)


@cache
def hand_spec(h):
    frames, angles = open_hand(h)
    nodes = []
    limits = []
    node_ids = {PALM[h]: 0}
    nodes.append((-1, palm_offset(h), None, None, hull(visual(h, PALM[h]))))
    chains = [()]
    for name in list(frames)[1:]:
        j = next(
            j for j in model(h).findall("joint") if j.find("child").get("link") == name
        )
        parent = j.find("parent").get("link")
        index = axis = None
        if j.get("type") != "fixed":
            axis = vec(j.find("axis"), "xyz")
            index = len(limits)
            limits.append([float(j.find("limit").get(s)) for s in ("lower", "upper")])
        node_ids[name] = len(nodes)
        nodes.append((node_ids[parent], origin(j), index, axis, hull(visual(h, name))))
        chains.append(chains[node_ids[parent]] + (() if index is None else (index,)))
    parents = {node[0] for node in nodes}
    tips = [
        i
        for i, path in enumerate(chains)
        if path
        and i not in parents
        and not any(len(x) > len(path) and x[: len(path)] == path for x in chains)
    ]
    if h in ("XHand", "Shadow", "Sharpa"):
        tips = [i for name, i in node_ids.items() if name.endswith("tip")]
    assert len(tips) == 5 and len(limits) == len(angles)

    hl = np.array(limits)
    return nodes, hl, {"pads": calibrate(nodes, hl, read("a055.json"))}, tips


@cache
def build(cell):
    hand, arm, base, wrist = cell.split(".")
    placement = MOUNTS[".".join((arm, base, wrist))]
    names, offsets, axes, limits = chain(arm)
    nodes, hl, cal, tips = hand_spec(hand)
    tool = np.array(placement["tool"])
    flange = tool @ np.linalg.inv(adapter(wrist))
    if wrist == "Vertical":
        mount = visual("XHand", "xhand_xarm_90_degree_mount")
        transform = origin(joint("XHand", "xhand_xarm_mount_base_joint"))
    else:
        mount = tm.creation.cylinder(0.032, 0.045)
        transform = pose((0, 0, 0.0225))
    bracket = [(flange @ transform, hull(mount))]
    if hand in ("Shadow", "Wuji"):
        length = float(palm_offset(hand)[2, 3])
        bracket.append(
            (tool @ pose((0, 0, length / 2)), hull(tm.creation.cylinder(0.019, length)))
        )
    scene = bench(base)
    indices = {n: i for i, n in enumerate(names[1:])}
    arm_names = [""] * len(indices)
    for j in model(arm).findall("joint"):
        child = j.find("child").get("link")
        if child in indices:
            arm_names[indices[child]] = j.get("name")
    finger_names = [
        next(
            j.get("name")
            for j in model(hand).findall("joint")
            if j.find("child").get("link") == link
        )
        for link, node in zip(open_hand(hand)[0], nodes, strict=True)
        if node[2] is not None
    ]
    assert all(arm_names) and len(finger_names) == len(hl)
    return dict(
        joint_names=arm_names + finger_names,
        base=np.array(placement["base"]),
        home=np.array(placement["home"]),
        tool=tool,
        axes=axes,
        offsets=offsets,
        limits=limits,
        links=[hull(visual(arm, n)) for n in names],
        bracket=bracket,
        nodes=nodes,
        hl=hl,
        cal=cal,
        tips=tips,
        bench=[(m.bounds.mean(0), m.extents) for m in scene],
        cloud=environment_pc(scene),
    )

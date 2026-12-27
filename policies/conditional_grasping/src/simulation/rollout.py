"""Experimental CPU rigid-body rollouts, separate from the official judge."""

import copy
from cloud_grasp.clouds import world_object
from cloud_grasp.policy import Controller
from .criterion import consecutive, LIFT_M
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R


def fmt(x):
    return " ".join("%.10g" % n for n in np.ravel(x))


def pose(t):
    return dict(
        pos=fmt(t[:3, 3]), quat=fmt(np.roll(R.from_matrix(t[:3, :3]).as_quat(), 1))
    )


def compile_model(spec, obj):
    root = ET.Element("mujoco")
    sub = ET.SubElement
    sub(
        root, "compiler", angle="radian", inertiafromgeom="false", balanceinertia="true"
    )
    sub(
        root,
        "option",
        timestep=str(1 / 480),
        integrator="implicitfast",
        cone="elliptic",
        iterations="25",
        tolerance="1e-8",
        impratio="5",
    )
    sub(
        sub(root, "default"),
        "geom",
        friction="1.0 0.003 0.0001",
        condim="4",
        solref=".006 1",
        solimp=".95 .99 .001",
        density="0",
    )
    assets = sub(root, "asset")
    world = sub(root, "worldbody")
    controls = sub(root, "actuator")

    def mesh(body, v, kind=1, **kw):
        if v is None:
            return
        name = "m" + str(len(assets))
        sub(assets, "mesh", name=name, vertex=fmt(v))
        sub(
            body,
            "geom",
            type="mesh",
            mesh=name,
            contype=str(kind),
            conaffinity=str(7 - kind),
            **kw,
        )

    def link(parent, t, name, v, mass):
        b = sub(parent, "body", name=name, gravcomp="1", **pose(t))
        if mass:
            com = v.mean(0) if v is not None else np.zeros(3)
            size = np.ptp(v, axis=0) if v is not None else np.full(3, 0.01)
            inertia = (np.sum(size**2) - size**2) * mass / 12 + 1.0e-7
            sub(b, "inertial", pos=fmt(com), mass=str(mass), diaginertia=fmt(inertia))
        mesh(b, v)
        return b

    def servo(b, k, axis, limits):
        arm = k < len(spec["home"])
        name = "q" + str(k)
        kp, kv, torque, rotor = (2800, 65, 85, 0.12) if arm else (9, 0.12, 1.2, 0.00024)
        sub(
            b,
            "joint",
            name=name,
            axis=fmt(axis),
            range=fmt(limits),
            damping=str(kv),
            armature=str(rotor),
        )
        sub(
            controls,
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            forcerange=fmt([-torque, torque]),
            ctrlrange=fmt(limits),
        )

    for center, ext in spec["bench"]:
        sub(
            world,
            "geom",
            type="box",
            contype="2",
            conaffinity="5",
            size=fmt(ext / 2),
            pos=fmt(center),
            friction=".65 .003 .0001",
        )
    b = link(world, spec["base"], "base", spec["links"][0], 0)
    for k, t in enumerate(spec["offsets"]):
        b = link(b, t, "arm" + str(k), spec["links"][k + 1], 2.0 if k < 4 else 0.7)
        servo(b, k, spec["axes"][k], spec["limits"][:, k])
    for t, v in spec["bracket"]:
        mesh(b, v, **pose(t))
    socket = sub(b, "body", name="socket", **pose(spec["tool"]))
    bodies = []
    for n, (parent, t, index, axis, v) in enumerate(spec["nodes"]):
        body = link(
            socket if parent < 0 else bodies[parent],
            t,
            "digit" + str(n),
            v,
            0.35 if n == 0 else 0.018,
        )
        bodies.append(body)
        if index is not None:
            servo(body, index + len(spec["home"]), axis, spec["hl"][index])
    target = sub(
        world, "body", name="target", pos=fmt(obj["xyz"]), quat=fmt(obj["quat"])
    )
    sub(target, "freejoint")
    sub(
        target,
        "inertial",
        pos="0 0 0",
        mass=fmt(obj["mass"]),
        diaginertia=fmt(obj["diag"]),
    )
    for name, pts in obj.items():
        if name.startswith("h"):
            mesh(target, pts, kind=4, friction=".65 .003 .0001")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    ids = np.array([m.joint("q" + str(k)).id for k in range(m.nu)])
    assert np.array_equal(m.actuator_trnid[:, 0], ids)
    assert m.nq == m.nu + 7
    return m, m.jnt_qposadr[ids], m.body("target").id, m.body("digit0").id


def regions(s):
    paths = []
    for parent, _, k, _, _ in s["nodes"]:
        paths.append(
            (paths[parent] if parent >= 0 else ()) + (() if k is None else (k,))
        )
    digits = [paths[n] for n in s["tips"]]
    assert len(set(p[0] for p in digits)) == 5
    result = []
    for p in paths:
        if not p:
            result.append((-1, True))
            continue
        (j,) = [k for k, d in enumerate(digits) if d[0] == p[0]]
        assert p == digits[j][: len(p)]
        result.append((j, len(p) < len(digits[j])))
    return result


def enable_interdigit(m, first, spec):
    region = regions(spec)
    mask = sum(8 << j for j in range(len(spec["tips"])))
    for g, b in enumerate(m.geom_bodyid):
        if first <= b < first + len(region):
            finger = region[b - first][0]
            if finger < 0:
                continue
            bit = 8 << finger
            m.geom_contype[g] |= bit
            m.geom_conaffinity[g] |= mask ^ bit
            m.body_contype[b] |= bit
            m.body_conaffinity[b] |= mask ^ bit


def settle(spec, obj):
    m, addr, target, first = compile_model(spec, obj)
    enable_interdigit(m, first, spec)
    initial = mj.MjData(m)
    initial.qpos[addr] = initial.ctrl[:] = np.r_[
        spec["home"], np.zeros(m.nu - len(spec["home"]))
    ]
    mj.mj_step(m, initial, nstep=960)
    mj.mj_forward(m, initial)
    z0 = initial.xpos[target, 2]
    assert z0 >= -0.01 and np.linalg.norm(initial.qvel[-6:-3]) <= 0.20, "spawn"
    return m, addr, target, first, initial


def run(spec, obj, configs, observe=None, *, direction=None, trace=None):
    """Evaluate candidates from an identical settled state. Observe receives policy inputs and reference."""
    robot = {
        k: spec[k] for k in ("base", "offsets", "axes", "limits", "home", "tool", "cal")
    }
    if direction is not None:
        from cloud_grasp.direction import downward

        direction = downward(direction)
        palm_axis = spec["cal"]["pads"]["palm"][:3, 0]
    m, addr, target, first, initial = settle(spec, obj)
    z0 = initial.xpos[target, 2]
    cloud = obj["cloud"]
    force = np.zeros(6)
    outcomes = []
    for cfg in configs:
        d = initial if len(configs) == 1 else copy.copy(initial)
        control = Controller(robot, cfg)
        count = best = 0
        if direction is not None:
            from .alignment import Alignment

            socket = m.body("socket").id
            metric = Alignment(direction)
        for t in range(481):
            pos = d.xpos[target]
            object_pc = world_object(cloud, d.xmat[target], pos)
            env_pc = spec["cloud"]
            q = d.qpos[addr]
            action = control.step(t, object_pc, env_pc, q)
            if observe is not None:
                observe(t, object_pc, env_pc, q, action.copy())
            held = False
            if pos[2] - z0 >= LIFT_M:
                for k, c in enumerate(d.contact):
                    u, v = m.geom_bodyid[c.geom]
                    if (u == target and v >= first) or (v == target and u >= first):
                        mj.mj_contactForce(m, d, k, force)
                        if force[0] > 1e-5:
                            held = True
                            break
            count = consecutive(count, pos[2] - z0, held)
            best = max(best, count)
            if direction is not None:
                normal = d.xmat[socket].reshape(3, 3) @ palm_axis
                metric.update(t, normal, count > 0)
            if trace is not None:
                trace(t, m, d, target, first, control)
            if t < 480:
                d.ctrl[:] = action
                mj.mj_step(m, d, nstep=4)
                mj.mj_forward(m, d)
        assert not any(d.warning.number) and abs(d.time - 6) < 1e-5, "solver"
        if direction is None:
            outcomes.append([best, bool(control.ok)])
        else:
            outcomes.append(metric.result(best, bool(control.ok)))
    return outcomes

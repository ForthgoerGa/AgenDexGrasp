import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from dg_contracts import EmbodimentPublicSpec, KinematicJointSpec, Pose7D
from dg_primitives import arm_hand_chain_from_embodiment, default_xarm7_xhand_chain, forward_kinematics
from skills import opc_t3_xhand
from skills.opc_t3_xhand import (
    Candidate, _Columns, _edge_strips, _floor, _footprint, _grasp_section, _lateral_drift, _limit_trim,
    _ridge_walls, _vertical, _wall_offsets,
)


def _calibration() -> EmbodimentPublicSpec:
    joints = []
    tips = []
    spheres = []
    zero = (0., 0., 0.)
    x, y, z = tuple(map(tuple, np.eye(3)))

    def joint(name, parent, origin, axis, limits):
        joints.append(KinematicJointSpec(name, parent, name, "revolute", origin, zero, axis, limits, 3.))

    link = "base"
    for i, (axis, rise) in enumerate(zip((z, y, x, y, z, y, z), (.14, .05, .18, .16, .30, 0., 0.), strict=True)):
        joint(f"a{i}", link, (0., 0., rise), axis, (-3., 3.))
        link = f"a{i}"
    for i, lateral in enumerate((0., -.033, -.011, .011, .033)):
        root = (.055, lateral, .029) if i == 0 else (0., lateral, .085)
        parent = "a6"
        if i < 2:
            joint(f"spread{i}", parent, root, z, (-1.57, 1.57) if not i else (-.2, .2))
            parent = f"spread{i}"
            root = zero
        axis = y if i else (0., -1., 0.)
        joint(f"bend{i}", parent, root, axis, (-.55, 1.6))
        joint(f"curl{i}", f"bend{i}", (0., 0., .045), axis, (0., 1.5))
        tip = f"tip{i}"
        tips.append(tip)
        joints.append(KinematicJointSpec(tip, f"curl{i}", tip, "fixed", (0., 0., .044), zero))
        spheres.append((tip, zero, .008))
    active = [j for j in joints if j.joint_type != "fixed"]
    return EmbodimentPublicSpec(
        "hand", "right", Pose7D(zero, (1., 0., 0., 0.)), tuple(j.name for j in active),
        tuple(j.limits_rad for j in active), "a6", tuple(tips), 7, 12, tuple(joints), tuple(spheres),
    )

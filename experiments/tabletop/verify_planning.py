from itertools import product
from pathlib import Path
import json
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from embodiments import PREASSEMBLED, matrix

import numpy as np
from dg_contracts import (
    ExecutionBudget, ExecutionMode, JointState, ObjectGeometryView, ObservationFrame, ObservationTrack,
    Pose7D, TaskId, TaskPublicSpec,
)
from dg_primitives import forward_kinematics
from environment import installation
from skills import plan_bimanual_grasp, plan_clutter_grasp, plan_confined_grasp, plan_multi_grasp
from skills import arms_for, palmar_grasp_basis


def box(name, xyz, size, role="object"):
    return ObjectGeometryView(name, pose_world=Pose7D(xyz, (1, 0, 0, 0)), role=role, bbox_extents_m=size)


def check_plan(root: Path, key: str, task: str) -> dict:
    dual = task == "T6"
    rig = installation(root, key, dual)
    bodies = rig.embodiments
    states = tuple(JointState(b.side, b.joint_names, q) for b, q in zip(bodies, rig.homes, strict=True))
    budget = ExecutionBudget(660 if task.startswith("T7") else 540, 45, 30.)
    targets = (box("a", (.435, -.05, .03), (.045, .045, .06)),)
    kwargs = {}
    if task == "T5":
        targets += (box("b", (.435, .005, .03), (.045, .045, .06)),)
    if dual:
        walls = tuple(product((-.09, .09), (-.12, .12), (-.05, .05)))
        rails = tuple(product((-.03, .03), (-.16, .16), (.04, .06)))
        targets = (ObjectGeometryView("a", walls + rails, Pose7D((.42, 0., .06), (1, 0, 0, 0))),)
    if task == "T7_in_cabinet":
        targets = (box("a", (.42, -.05, .12), (.06, .06, .06)),)
        kwargs.update(fixtures=(box("roof", (.48, -.05, .30), (.30, .40, .02), "fixture"),),
                      extraction_aabb_m=((.33, -.25, .02), (.63, .15, .29)))
    if task == "T7_in_box":
        targets = (box("a", (.42, -.05, .05), (.05, .05, .05)),)
        kwargs.update(fixtures=(box("floor", (.45, -.05, .0075), (.30, .24, .015), "fixture"),
                                box("rim", (.30, -.05, .125), (.015, .24, .22), "fixture")),
                      extraction_min_z_m=.255)
    spec = TaskPublicSpec(
        TaskId(task[:2]), "synthetic", tuple(o.handle_id for o in targets), (), (), tuple(b.side for b in bodies),
        tuple(n for b in bodies for n in b.joint_names), tuple(v for b in bodies for v in b.joint_limits_rad),
        120., ObservationTrack.G1, ExecutionMode.FROZEN_POLICY, budget, embodiments=bodies, **kwargs,
    )
    obs = ObservationFrame(0, 0., spec.track, "cpu", True, {}, states, targets, (), budget)
    arms = arms_for(spec, obs, len(bodies))
    for arm in arms:
        seed = arm.current[:arm.arm_dof]
        pos, rot = forward_kinematics(arm.chain, seed, arm.base)
        q, error = arm.solve(pos, rot, seed + .01)
        palm, frame, pre = arm.preshape_for_grasp(np.array([.42, 0., .06]), palmar_grasp_basis(0.), table_height_m=0.)
        if error > .008 or not np.isfinite(np.r_[q, palm, frame.ravel(), pre, arm.closed()]).all():
            raise ValueError("invalid FK, IK or preshape")
    try:
        if task == "T3":
            chunks = plan_clutter_grasp(spec, obs, targets[0], (box("d", (.55, .06, .03), (.05, .05, .06)),))
        elif task == "T5":
            chunks = plan_multi_grasp(spec, obs, targets)
        elif dual:
            chunks = plan_bimanual_grasp(spec, obs, targets[0])
        else:
            chunks = plan_confined_grasp(spec, obs, targets[0], ())
    except ValueError as exc:
        return dict(rejected=str(exc))
    rows = np.concatenate([c.targets_rad for c in chunks])
    lo, hi = np.array(spec.joint_limits_rad).T
    if not np.all((lo <= rows) & (rows <= hi)) or len(rows) > budget.max_steps:
        raise ValueError("invalid trajectory")
    speeds = np.abs(np.diff(rows, axis=0, prepend=np.concatenate(rig.homes)[None])) * spec.control_hz
    for arm in arms:
        limits = arm.velocity_limits
        violations = np.argwhere(speeds[:, arm.indices] > limits)
        if len(violations):
            step, local = violations[0]
            joint = arm.indices[local]
            raise ValueError(f"{key} {task} step {step + 1} {spec.joint_names[joint]} velocity "
                             f"{speeds[step, joint]} exceeds {limits[local]} rad/s")
    return dict(steps=len(rows))


def check_tasks(key: str) -> list[dict]:
    root = Path(os.environ["AG_ROBOTS_ROOT"])
    rows = []
    for task in ("T3", "T5", "T6", "T7_in_cabinet", "T7_in_box"):
        rows.append(dict(key=key, task=task, **check_plan(root, key, task)))
    installation.cache_clear()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic planning probes, recording rejections separately")
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for rows in pool.map(check_tasks, args.keys or (*matrix(), *PREASSEMBLED, "xhand", "shadow")):
            for row in rows:
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

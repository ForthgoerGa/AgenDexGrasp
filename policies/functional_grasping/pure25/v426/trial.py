"""Independent single-attempt PhysX scoring with the pure25 runtime.

This evaluator has access to target geometry and the functional-zone annotation.
Only a segmented observation, the request, and joint positions reach the planner.
It applies no retries. The three-hand lab scores retries separately.
"""

from pathlib import Path

import numpy as np

from .preview import Monitor
from .criteria import passed


def _rest(stage):
    for _ in range(4):
        x, r, speed = stage.settle(960)
        if not (speed > 0.2 and x[2] >= -0.01 and abs(x[1]) <= 0.32 and 0.25 < x[0] < 0.70):
            break
    if not (
        np.isfinite(speed) and speed <= 0.2 and x[2] >= -0.01 and abs(x[1]) <= 0.32 and 0.25 < x[0] < 0.70
    ):
        return None
    return stage.cloud(x, r).copy(), stage.angles().copy()


def _validate_role(role):
    if not isinstance(role, dict) or role.get("status") in (None, "unscored_role"):
        raise ValueError("Physical grading requires an annotated functional region")
    if not all(k in role for k in ("axis", "grip_min_m", "protected_max_m")):
        raise ValueError("Incomplete functional region")
    if (
        np.shape(role["axis"]) != (3,)
        or role["axis"][0] not in (-1, 1)
        or not np.isfinite([role["grip_min_m"], role["protected_max_m"]]).all()
    ):
        raise ValueError("Invalid functional region")


def _clear_end(contacts, links, role, low, high):
    """Only check the keep-out zone. The requested interval is scored separately."""
    sign = role["axis"][0]
    cut = role["protected_max_m"]
    if any(
        d == -2 or (sign * x <= cut and (distance <= 0 or load > 1e-6)) for d, x, load, distance in contacts
    ):
        return False
    inside = (links >= low - 0.009).all(1) & (links <= high + 0.009).all(1)
    return not np.any(inside & (sign * links[:, 0] <= cut))


def trial(
    planner,
    asset,
    *,
    role=None,
    text=None,
    command=None,
    record=None,
    require_verified=False,
    require_new_finger=False,
    require_first_contact=False,
    require_low_motion=False,
    protect_work_end=False,
):
    """Run one closed-loop simulated pickup and score the last 121 frames.

    Supply the original asset dict with collision parts. Handle requests
    require a judge annotation (axis, grip_min_m, protected_max_m, status).
    Other requests use the specified interval, matching v424. Setting
    protect_work_end also checks the annotated keep-out zone on other
    requests without forcing those grasps into the handle. Returned ok
    always refers to the observed hook and secondary squeeze.
    """
    if type(protect_work_end) is not bool:
        raise ValueError("protect_work_end must be boolean")
    import judge
    from .evidence import engagement, after_separation
    import scene
    from v424.contacts import Score
    from v424.search import Stage

    stage = Stage(planner.policy, asset)
    try:
        with stage:
            start = _rest(stage)
        if start is None:
            return dict(ok=False, reason="reset")
        pc, q = start
        task = planner.policy.task(pc, text=text, command=command)
        handle = task["region"] == "handle"
        if handle or protect_work_end:
            _validate_role(role)
        ctrl, info = planner.choose(
            pc,
            None,
            q,
            text=text,
            command=command,
            require_verified=require_verified,
            require_new_finger=require_new_finger,
            require_first_contact=require_first_contact,
            require_low_motion=require_low_motion,
        )
        if ctrl is None:
            return dict(ok=False, reason=info.get("withheld", "no_plan"), plan=info)
        with stage:
            check = _rest(stage)
            if check is None or any(not np.array_equal(a, b) for a, b in zip(start, check)):
                raise RuntimeError("Physical start changed after planning")
            score = Score(stage, task, *stage.state())
            trace = Monitor(stage, score)
            low, high = stage.vertices.min(0), stage.vertices.max(0)
            commands, xyz, rot = [], [], []
            for tick in range(481):
                x, r = stage.state()
                angles = stage.angles()
                xyz.append(x)
                rot.append(r)
                trace.add(x, r, angles)
                if tick >= 360:
                    score.add(x, r)
                    if handle or protect_work_end:
                        contacts = scene.contacts(x, r, stage.tags)
                        links = (stage.links() - x) @ r
                        check_region = judge.valid_frame if handle else _clear_end
                        if not check_region(contacts, links, role, low, high):
                            score.values[-1][1] = 0.0
                if tick == 480:
                    break
                target = ctrl.step(tick, stage.cloud(x, r), None, angles)
                if not np.isfinite(target).all():
                    raise ValueError("Nonfinite joint reference")
                commands.append(target.copy())
                stage.go(target)
            legacy, metrics, clearance = score.finish()
            verdict = trace.verdict(planner.policy.h, commands, legacy)
            if record is not None:
                with Path(record).open("xb") as f:
                    np.savez_compressed(
                        f,
                        xyz=xyz,
                        rot=rot,
                        metrics=metrics,
                        clearance=clearance,
                        reference=commands,
                        **trace.arrays(),
                    )
            history = engagement(verdict, trace.loads)
            return dict(
                ok=passed(
                    verdict,
                    history,
                    require_new_finger=require_new_finger,
                    require_first_contact=require_first_contact,
                ),
                strict=verdict["ok"],
                legacy=legacy,
                wrap=verdict,
                plan=info,
                engagement=history,
                after=after_separation(planner.policy.h, verdict, trace.loads, trace.q, commands),
                feedback_onset_tick=getattr(ctrl.body, "onset", None),
            )
    finally:
        stage.close()

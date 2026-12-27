"""Post-planning finger timing and cloud-centred corrections on a single grasp."""

import numpy as np


def prepare(plan, edit):
    if not plan.ok or not edit:
        return
    plan.contact_edit = edit
    plan.tune = plan.tune.copy()
    if "seat_cap" in edit:
        plan.tune["seat"] = {
            "mode": "spring",
            "at": edit.get("at", 32),
            "cap": edit["seat_cap"],
            "k": edit.get("spring", 0.4),
        }
    if "hold" in edit:
        plan.tune.update(hold_gain=edit["hold"], slip=edit.get("slip", 0.06))
    if "follow" in edit:
        plan.cfg = dict(plan.cfg, follow=edit["follow"])
        plan.tune.update(min_drift=0.002, response=12, late_follow=True)
    idx = plan.hand["thumb"]
    for mat in (plan.cmd[:, plan.n :], plan.mix):
        if mat is None:
            continue
        ticks = np.arange(plan.start - 15, plan.grip + 1)
        for group, lead in (
            (idx, edit.get("lead", 0)),
            (np.setdiff1d(np.arange(len(plan.open)), idx), edit.get("advance", 0)),
        ):
            if lead:
                src = np.interp(
                    ticks,
                    [ticks[0], plan.start + 22, plan.grip],
                    [ticks[0], plan.start + 22 + lead, plan.grip],
                )
                for j in group:
                    mat[ticks, j] = np.interp(src, ticks, mat[ticks, j])


def track(plan, t, points):
    ed = plan.contact_edit
    if t in ed.get("updates", []):
        plan.correct(t, points, True)
    if t == plan.grip and ed.get("lock"):
        plan.lock_point = points.mean(0, dtype=float)
        plan.lock_offset = None


def tighten(plan, t, points, q, action):
    edit = plan.contact_edit
    if t < plan.grip or not edit.get("lock"):
        return action
    if (t - plan.grip) % 4 == 0:
        x, r, *_ = plan.arm.fk(q[: plan.n])
        rel = (points.mean(0, dtype=float) - x[0]) @ r[0]
        if plan.lock_offset is None:
            plan.lock_offset = rel
        err = np.linalg.norm(rel - plan.lock_offset)
        plan.boost = (
            edit["lock"] * np.clip((err - 0.001) / 0.007, 0.0, 1.0)
            if err < 0.04
            else 0.0
        )
    if plan.boost > 0:
        action = action.copy()
        action[plan.n :] = np.clip(
            action[plan.n :] + plan.boost * (plan.closed - plan.open),
            *plan.hand["limits"],
        )
    return action

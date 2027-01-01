"""Optional geometry-first extension of the frozen v426 public planner.

The default requires agreement on both local support and a delayed new digit.
For paired simulator evaluation only, screen="compare" keeps every fallback.
"""

import time
import numpy as np
import v426


def screened(rank, mode):
    if mode not in ("compare", "delayed", "under", "fresh", "clear"):
        raise ValueError("screen must be compare, delayed, under, fresh or clear")
    if mode == "compare":
        return True
    if rank["level"] < 1:
        return False
    if mode == "delayed":
        return True
    if rank["level"] != 5:
        return False
    if mode == "under":
        return True
    return bool(rank["fresh"] and (mode == "fresh" or rank["clear"]))


class Planner:
    """Select a staged action with up to forty additional simulation previews.

    Use the normal public controller step and fresh_cloud flag. A withheld action
    always returns None. Even an accepted action requires independent assessment.
    """

    def __init__(self, hand, spec, tpl, *, screen="under"):
        screened(dict(level=0), screen)
        self.parent = v426.Planner(hand, spec, tpl)
        self.policy = self.parent.policy
        self.parent_budget = self.parent.budget
        self.additional = 40
        self.budget = self.parent_budget + self.additional
        self.screen = screen

    def choose(
        self,
        pc,
        env,
        q,
        budget=None,
        *,
        text=None,
        command=None,
        require_verified=False,
        require_new_finger=False,
        require_first_contact=False,
        require_low_motion=False,
    ):
        from v424 import Controller
        from v424.grounding import observation
        from v426.criteria import options
        from .combine import search

        if budget is not None and (type(budget) is not int or budget != self.budget):
            raise ValueError("wrong search budget")
        options(require_verified, require_new_finger, require_first_contact, require_low_motion)
        started = time.monotonic()
        base, old = self.parent.choose(pc, env, q, text=text, command=command)
        parent_elapsed = time.monotonic() - started
        pc = observation(pc)
        task = self.policy.task(pc, text=text, command=command)
        q = np.asarray(q, float)
        ctrl, extra = search(
            self.policy, pc, q, task, None if base is None else base.body, old, self.additional
        )
        if old["calls"] > self.parent_budget or extra["calls"] > self.additional:
            raise ValueError("preview count")
        rank = extra["rank"]
        answer = dict(
            version=427,
            calls=old["calls"] + extra["calls"],
            parent_calls=old["calls"],
            parent_profile=old["selection"].get("wrap", {}).get("profile"),
            parent_budget=self.parent_budget,
            parent_seconds=round(parent_elapsed, 5),
            extra_seconds=round(time.monotonic() - started - parent_elapsed, 5),
            additional=self.additional,
            chosen=extra["name"],
            screen=self.screen,
            selection=extra,
        )
        if ctrl is None:
            return None, answer
        accept = screened(rank, self.screen)
        if require_verified or require_new_finger or require_low_motion or require_first_contact:
            accept = accept and rank["level"] > 0
        if require_first_contact:
            accept = accept and bool(rank.get("fresh"))
        if require_low_motion:
            accept = accept and bool(rank.get("calm"))
        if not accept:
            return None, dict(answer, withheld="screen")
        return v426._feedback_controller(Controller, ctrl, task), answer

"""Bindings for the v424 research and release runtimes. No case metadata is passed here."""

from contextlib import contextmanager
from copy import copy

import numpy as np


class Runtime:
    def __init__(self, planner=None, *, selection=None):
        # Preview the parent with the resolution that qualified it. For a
        # changed v424 extension, the qualifying light preview always used 13.
        choice = selection or {}
        bins = {413: 13, 414: 16, 415: 9}.get(choice.get("needed"), 13)
        self.light_bins = 13 if (choice.get("extension") or {}).get("changed") else bins
        self.planner = planner
        if planner is None:
            from physical import HAND, agent
            from shape_v17 import reconstruct
            from payloads import apply_mass

            self.hand = HAND
            self.light = agent.reconstruct
        else:
            from v424.shape import reconstruct, apply_mass

            self.hand = planner.h
            self.light = planner.reconstruct
        self.heavy = lambda pc, frame: apply_mass(reconstruct(pc, frame, 18, 0.0018), 0.495)

    def stage(self, obj):
        if self.planner is None:
            from physical import tpl
            from world413 import Stage

            return Stage(tpl, obj)
        from v424.search import Stage

        return Stage(self.planner, obj)

    def score(self, stage, task, x0, r0):
        if self.planner is None:
            from quality413 import Score

            s = Score(stage, task, None, x0, r0)
            return s, lambda x, r, t: s.add(x, r, t, True)
        from v424.contacts import Score

        s = Score(stage, task, x0, r0)
        return s, lambda x, r, t: s.add(x, r)

    @contextmanager
    def stages(self, pc, task):
        stage = []
        frame = np.asarray(task["frame"])
        try:
            stage.append(self.stage(self.light(pc, frame, self.light_bins)))
            stage.append(self.stage(self.heavy(pc, frame)))
            yield stage
        finally:
            for s in stage:
                s.close()

    def backup(self, pc, task, q):
        """Allow new staged actions on a wrist with no viable v424 closure."""
        if self.planner is None:
            from grip413 import stream

            return stream(pc, task, q, 415, False)
        from v424.search import stream

        return stream(self.planner, pc, task, q, 415)

    def raise_path(self, body, extra):
        from copy import deepcopy

        if self.planner is None:
            from rescue import raise_path
        else:
            from v424.motion import raise_path
        candidate = deepcopy(body)
        if raise_path(candidate.c, extra):
            return candidate
        return None

    def alternatives(self, pc, task, q, raw):
        """Generate nearby wrist, width and tripod alternatives from the same observation."""
        if not hasattr(raw, "proposal"):
            # The v424 retry balance controller omits the optional proposal ID.
            raw = copy(raw)
            raw.proposal = None
        if self.planner is None:
            from first418 import choices

            return choices(pc, task, q, raw)
        from v424.search import choices

        return choices(self.planner, pc, task, q, raw)

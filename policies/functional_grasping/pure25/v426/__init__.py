"""Functional Grasp v426, staged tabletop pickup for three xArm7 right hands.

Use Planner in the restored pure25 runtime. The v424 release and its evaluation
lock remain intact. evaluate() can be used offline without loading Isaac Sim.
"""

from .criteria import options, withhold, passed
from .quality import evaluate
from .trial import trial

__all__ = ["Planner", "evaluate", "trial", "withhold", "passed"]


class Planner:
    """Same contract as agent.Planner. Retain the hand-specific budget."""

    def __init__(self, hand, spec, tpl):
        from agent import Planner as Baseline
        from v424 import FunctionalPlanner

        self.baseline = Baseline(hand, spec, tpl)
        self.policy = self.baseline.policy
        if not isinstance(self.policy, FunctionalPlanner):
            raise ValueError("v426 requires the v424 pure25 planners")
        self.budget = self.baseline.budget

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
        """Optionally abstain unless both models pass the wrap and force challenge.

        require_new_finger additionally asks both models to use a common,
        previously unloaded digit with at least 0.09 rad measured closure.
        require_first_contact excludes even a brief earlier load of 0.35 N.
        require_low_motion also requires tighter motion, pad and force limits.
        Actual success requires an independently scored physical trajectory.
        """
        import numpy as np
        from v424 import Controller as ParentController
        from v424.grounding import observation
        from v424.search import digest
        from .runtime import Runtime
        from .search import select

        if budget is not None and (type(budget) is not int or budget != self.budget):
            raise ValueError("wrong budget for the frozen hand")
        options(require_verified, require_new_finger, require_first_contact, require_low_motion)
        q = np.asarray(q, dtype=float)
        pc = observation(pc)
        task = self.policy.task(pc, text=text, command=command)
        base, info = self.policy.choose(pc, env, q, self.budget - 2, text=text, command=command)
        used = info["calls"] - info["selection"]["trials"].get("413", 0)
        remaining = max(0, min(self.budget - info["calls"], 104 - used))
        runtime = Runtime(self.policy, selection=info["selection"])
        ctrl, plan, trace = select(
            runtime, None if base is None else base.body, pc, task, q, min(36, remaining)
        )
        plan["light_bins"] = runtime.light_bins
        if ctrl is not None and base is None:
            info["chosen"] = info["selection"]["selected"] = plan["source"]
        info["calls"] += plan["trials"]
        info["version"] = 426
        info["selection"]["wrap"] = plan
        if trace is not None:
            info["preview_sha256"] = digest(trace[0])
        if ctrl is None:
            return None, info
        reason = withhold(
            plan,
            require_verified=require_verified,
            require_new_finger=require_new_finger,
            require_first_contact=require_first_contact,
            require_low_motion=require_low_motion,
        )
        if reason:
            return None, dict(info, withheld=reason)
        return _feedback_controller(ParentController, ctrl, task), info


def _feedback_controller(parent, ctrl, task):
    """Preserve the parent interface and pass through camera timestamps via a flag."""
    from .staged import Staged

    class FeedbackController(parent):
        def step(self, t, points, environment, q, *, fresh_cloud=True):
            """Mark unchanged camera samples False when the sensor is slower than 120 Hz."""
            import numpy as np
            from v424.grounding import observation

            if type(fresh_cloud) is not bool:
                raise ValueError("fresh_cloud must be boolean")
            if t == 0 or not isinstance(self.body, Staged):
                return super().step(t, points, environment, q)
            if points is None:
                raise ValueError("Missing object cloud")
            q = np.asarray(q, dtype=float)
            if q.shape != (self.dof,) or not np.isfinite(q).all():
                raise ValueError("Invalid joint feedback")
            return self.body.step(t, observation(points), None, q, fresh=fresh_cloud)

    return FeedbackController(ctrl, task)

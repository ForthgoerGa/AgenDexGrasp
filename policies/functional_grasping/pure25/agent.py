"""Three-hand entry point. Run from pure25 inside Isaac Sim Kit after release."""
from pathlib import Path
from importlib import import_module
import json

class Planner:
    def __init__(self, h, spec, tpl):
        # Dispatch on the hand only. Asset IDs, role labels and pose stay in the evaluator.
        settings = json.loads(Path('frozen.json').read_text())['hands'][h]
        self.budget = settings['budget']
        self.policy = import_module(settings['policy']).Planner(h, spec, tpl)

    def choose(self, pc, env, q, budget=None, *, text=None, command=None):
        if budget is not None and budget != self.budget:
            raise ValueError('wrong budget for frozen policy')
        return self.policy.choose(pc, env, q, self.budget, text=text, command=command)

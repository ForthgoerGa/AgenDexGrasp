"""Functional Grasp v424 for Shadow."""
from n0705 import Grasp
from v424 import FunctionalPlanner


class Planner(FunctionalPlanner):
    hand = "Shadow"
    grasp = Grasp

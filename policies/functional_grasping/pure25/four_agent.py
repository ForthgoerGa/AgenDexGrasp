"""Functional Grasp v424 for Wuji."""
from n0725 import Grasp
from v424 import FunctionalPlanner


class Planner(FunctionalPlanner):
    hand = "Wuji"
    grasp = Grasp

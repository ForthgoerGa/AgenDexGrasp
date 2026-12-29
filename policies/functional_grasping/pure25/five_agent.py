"""Functional Grasp v424 for XHand."""
from n0645 import Grasp
from v424 import FunctionalPlanner


class Planner(FunctionalPlanner):
    hand = "XHand"
    grasp = Grasp

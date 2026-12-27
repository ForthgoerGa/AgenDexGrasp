"""Directional success at the A077 grip waypoint and throughout lift and hold."""

import math

from .criterion import SAMPLES

GRIP = 265
COS_LIMIT = math.cos(math.radians(15))


class Alignment:
    def __init__(self, direction):
        self.direction = direction
        self.grip_cos = -1.0
        self.count = self.best = 0

    def update(self, t, normal, lifted_with_contact):
        dot = float(normal @ self.direction)
        if t == GRIP:
            self.grip_cos = dot
        valid = t >= GRIP and lifted_with_contact and dot > COS_LIMIT
        self.count = self.count + 1 if valid else 0
        self.best = max(self.count, self.best)

    def result(self, lift_ticks, feasible):
        return {
            "feasible": feasible,
            "grip_deg": math.degrees(math.acos(min(1, max(-1, self.grip_cos)))),
            "grip_aligned": self.grip_cos > COS_LIMIT,
            "lift_ticks": lift_ticks,
            "aligned_ticks": self.best,
            "success": self.grip_cos > COS_LIMIT and self.best >= SAMPLES,
        }

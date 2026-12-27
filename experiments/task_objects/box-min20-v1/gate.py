"""Classify the target collision bounds before the Box drop."""

from collections.abc import Iterable
from math import isfinite

VERSION = "box-min20-v1"
MIN_SIDE_M = 0.020


def general(extents_m: Iterable[float]) -> bool:
    sides = tuple(extents_m)
    if len(sides) != 3 or any(not isfinite(x) or x <= 0 for x in sides):
        raise ValueError("Expected three finite positive collision extents in metres")
    return min(sides) >= MIN_SIDE_M

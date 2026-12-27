"""Task General v1. Execute at scene construction, before the policy runs."""
from math import isfinite

VERSION = "task-general-v1"
T3_MIN = 0.020
T5_MIN = 0.025
CAB_MIN, CAB_MAX = 0.030, 0.050
CAB_LONG_MIN = 0.050
CAB_RATIO = 2.0

def measured(extents):
    lengths = sorted(extents)
    if len(lengths) != 3 or any(not isfinite(x) or x <= 0 for x in lengths):
        raise ValueError("expected three positive finite extents in metres")
    return lengths

def t3(extents):
    return measured(extents)[0] >= T3_MIN

def cabinet(extents):
    s, m, b = measured(extents)
    return (CAB_MIN <= s <= CAB_MAX and b >= CAB_LONG_MIN
            and b < CAB_RATIO * m and m < CAB_RATIO * s)

def t5(summary):
    """Use scene_geometry_summary after t5-pair-v1 scaling, before rollout."""
    if (summary["t5_recipe"], summary["n_targets"], summary["n_objects"]) != ("t5-pair-v1", 2, 3):
        raise ValueError("expected two scaled targets and one protected object")
    v = summary["min_target_extent_m"]
    if not isfinite(v) or v <= 0:
        raise ValueError("missing or invalid target size")
    return v >= T5_MIN

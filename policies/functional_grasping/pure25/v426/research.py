"""v426 policy entry for the v424 three-hand lab and device preview."""

from .runtime import Runtime
from .search import select


def choose(pc, task, q, retry=False, *, limit=36, record=False, cached=None):
    from boost423 import choose as backbone

    if cached is not None:
        raw, selection, trace = cached
    else:
        raw, selection, trace = backbone(pc, task, q, 424, retry, record=record)
    # Reserve the original v424 extension cost even on a cache hit. Count
    # its extra trace replay when an alternate was selected.
    used = sum(n for k, n in selection["trials"].items() if k != "413")
    extra = selection.get("extension") or {}
    used += extra.get("trials", 0) + int(extra.get("changed", False))
    available = max(0, (50 if retry else 104) - used)
    runtime = Runtime(selection=selection)
    ctrl, detail, preview = select(runtime, raw, pc, task, q, min(limit, 14 if retry else limit, available))
    detail["light_bins"] = runtime.light_bins
    if ctrl is not None and raw is None:
        selection = dict(selection, selected=detail["source"])
    detail["budget"] = available
    return ctrl, dict(selection, wrap=detail), preview if preview is not None else trace

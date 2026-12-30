"""Read-only PhysX instrumentation. All contact forces are in newtons."""

import numpy as np


def sample(stage, x, r, score):
    import scene

    headers, data = scene.sim.get_contact_report()
    # digit 0 is thumb in the preview and in the v424 standalone evaluator.
    # Each row contains normal load, load-weighted unit normal, contact position
    # and upward-facing support load. Ignore contact reports outside the request.
    forces = np.zeros((5, 8))
    table = 0.0
    for header in headers:
        if not header.num_contact_data:
            continue
        a, b = scene.path(header.actor0), scene.path(header.actor1)
        if scene.target not in (a, b):
            continue
        other = b if a == scene.target else a
        digit = stage.tags.get(other, -2)
        origin = header.contact_data_offset
        for k in range(origin, origin + header.num_contact_data):
            c = data[k]
            normal = np.asarray(list(c.normal))
            f = abs(normal @ list(c.impulse)) / scene.DT
            if f < 0.01:
                continue
            if digit < 0:
                if other.startswith("/World/bench"):
                    table += f
                continue
            position = np.asarray(list(c.position))
            along = float((position - x) @ (r @ score.axis))
            if not score.lo <= along <= score.hi:
                continue
            if a != scene.target:
                normal = -normal
            forces[digit, 0] += f
            forces[digit, 1:4] += f * normal
            forces[digit, 4:7] += f * (position - x)
            if normal[2] >= 0.15:
                forces[digit, 7] += f
    return forces, table

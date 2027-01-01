"""Independent normal impulse monitor on hypothetical reconstructed stages only."""

import numpy as np


def step(stage, target):
    import motor
    import scene

    result = []
    stage.robot.set_dof_position_targets(target[stage.inv].astype("f")[None], motor.idx)
    for _ in range(4):
        motor.step(1)
        load = 0.0
        headers, points = scene.sim.get_contact_report()
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = scene.path(h.actor0), scene.path(h.actor1)
            if (a.startswith("/World/Robot/") and b.startswith("/World/bench")) or (
                b.startswith("/World/Robot/") and a.startswith("/World/bench")
            ):
                first = h.contact_data_offset
                for k in range(first, first + h.num_contact_data):
                    c = points[k]
                    load += abs(np.asarray(list(c.normal)) @ list(c.impulse)) / scene.DT
        result.append(load)
    return result


def stats(series):
    force = np.asarray(series)
    if force.shape != (1920,) or not np.isfinite(force).all():
        raise ValueError("incomplete preview loads")
    sustained = np.lib.stride_tricks.sliding_window_view(force, 16).min(1)
    return dict(
        bench=round(float(force.max()), 5),
        bench4=round(float(sustained.max()), 5),
        impulse=round(float(force.sum() / 480.0), 6),
        time=int(force.argmax() // 4),
    )

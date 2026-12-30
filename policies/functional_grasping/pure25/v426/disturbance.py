"""Low-cost extra load test for a reconstructed model. Never run on hardware."""

import numpy as np
from scipy.spatial.transform import Rotation


def challenge(stage, score):
    import scene
    import motor

    body = stage.view.create_rigid_body_view(scene.target)
    if body.count != 1:
        raise ValueError("incomplete preview")
    index = np.array([0], dtype=np.int32)
    x0, r0 = stage.state()
    axis = r0 @ score.axis
    across = np.cross([0.0, 0.0, 1.0], axis)
    across /= max(0.3, np.linalg.norm(across))
    max_mm = max_deg = 0.0
    good = True
    for i in range(1, 73):
        wave = np.sin(2.0 * np.pi * i / 72.0)
        scale = wave * abs(wave)
        force = np.asarray([1.75 * scale * across + [0.0, 0.0, -0.55 * abs(scale)]], dtype=np.float32)
        torque = np.asarray([0.055 * scale * axis], dtype=np.float32)
        for _ in range(4):
            body.apply_forces_and_torques_at_position(force, torque, None, index, True)
            motor.step(1)
        x, r = stage.state()
        max_mm = max(max_mm, 1000.0 * float(np.linalg.norm(x - x0)))
        max_deg = max(max_deg, float(np.degrees(Rotation.from_matrix(r @ r0.T).magnitude())))
        if max_mm > 14.0 or max_deg > 12.0 or (i % 3 == 0 and not score.region(x, r)):
            good = False
            break
    return dict(ok=good, drift_mm=round(max_mm, 3), turn_deg=round(max_deg, 3))

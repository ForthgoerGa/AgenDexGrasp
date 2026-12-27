"""C2 joint paths, sampled in the control clock."""

import numpy as np
from dg_primitives import smoothstep_quintic


def motion_scale(
    rows: np.ndarray,
    start: np.ndarray | float,
    hz: float,
    velocity: float | np.ndarray,
    accel: float | np.ndarray,
    jerk: float | np.ndarray,
) -> float:
    padded = np.concatenate((np.broadcast_to(start, (3, *rows.shape[1:])), rows, rows[[-1, -1]]))
    v = np.diff(padded, axis=0) * hz
    a = np.diff(v, axis=0) * hz
    j = np.diff(a, axis=0) * hz
    return float(
        max(
            np.max(abs(v) / velocity),
            np.sqrt(np.max(abs(a) / accel)),
            np.cbrt(np.max(abs(j) / jerk)),
        )
    )


def cubic_spline_eval(knots: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    x = np.asarray(knots, dtype=float)
    y = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if (
        x.ndim != 1
        or y.ndim < 1
        or len(x) < 2
        or len(x) != len(y)
        or not all(np.isfinite(a).all() for a in (x, y, query))
        or not np.all(np.diff(x) > 0)
    ):
        raise ValueError("expected increasing spline knots paired with values")
    h = np.diff(x)
    points = y.reshape(len(x), -1)
    second = np.zeros_like(points)
    if len(x) > 2:
        off = np.diag(h[1:-1], 1)
        matrix = np.diag(2 * (h[:-1] + h[1:])) + off + off.T
        slopes = np.diff(points, axis=0) / h[:, None]
        second[1:-1] = np.linalg.solve(matrix, 6 * np.diff(slopes, axis=0))
    t = np.clip(query, x[0], x[-1])
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(h) - 1)
    b = ((t - x[i]) / h[i])[..., None]
    a = 1.0 - b
    curve = (a**3 - a) * second[i] + (b**3 - b) * second[i + 1]
    result = a * points[i] + b * points[i + 1] + curve * h[i][..., None] ** 2 / 6.0
    return result.reshape(t.shape + y.shape[1:])


def path(model, points, duration=0.0, *, transit=False):
    points = np.array(points)
    # On a retry spend fewer ticks in free travel and opening. Keep the
    # original timing at the bottom of the box and under load.
    travel = transit and getattr(model, "recovering", False)
    speed = model.speed * (1.24 if travel else 1.)
    if travel:
        duration *= 0.84
    n = max(
        4, int(np.ceil(model.hz * max(duration, np.max(abs(points[-1] - points[0]) / speed))))
    )
    knots = np.linspace(0.0, 1.0, len(points))
    for _ in range(8):
        if n > model.remaining:
            raise ValueError("path exceeds motion budget")
        length = n / model.hz
        ramp = min(0.31, length / 2)
        if length <= 0.62:
            t = smoothstep_quintic(n)
        else:
            clock = np.arange(1, n + 1) / model.hz
            u = np.minimum(clock, length - clock)
            x = np.minimum(1.0, u / ramp)
            dist = ramp * x**4 * (2.5 - 3 * x + x * x) + np.maximum(0.0, u - ramp)
            alpha = dist / (length - ramp)
            t = np.where(clock <= length / 2, alpha, 1.0 - alpha)
        rows = cubic_spline_eval(knots, points, t)
        if (rows < model.limits[:, 0] - 0.00001).any() or (
            rows > model.limits[:, 1] + 0.00001
        ).any():
            raise ValueError("joint range")
        rows = np.clip(rows, *model.limits.T)
        scale = motion_scale(rows, points[0], model.hz, speed,
                             18.0 if travel else 12.0, 330.0 if travel else 185.0)
        if scale <= 1.0:
            return rows
        n = int(np.ceil(n * (1.0 + (scale - 1.0) * max(0.65, 1 - ramp / length)) * 1.01))
    raise ValueError("time scaling")

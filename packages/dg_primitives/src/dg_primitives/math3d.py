import numpy as np

from dg_contracts import Pose7D


def normalize_quat_wxyz(quat) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not q.any():
        raise ValueError("expected finite nonzero WXYZ")
    q = q / np.max(np.abs(q))
    return q / np.linalg.norm(q)


def quat_wxyz_to_matrix(quat) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(quat)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def matrix_to_quat_wxyz(rotation) -> np.ndarray:
    r = np.asarray(rotation, dtype=float)
    if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-7)
            or np.linalg.det(r) < 0):
        raise ValueError("expected a proper rotation")
    skew = np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]])
    trace = np.trace(r)
    if trace > 0:
        q = np.r_[1 + trace, skew]
    else:
        i = np.argmax(r.diagonal())
        vector = r[i] + r[:, i]
        vector[i] += 1 - trace
        q = np.r_[skew[i], vector]
    return normalize_quat_wxyz(-q if q[0] < 0 else q)


def euler_xyz_to_matrix(roll, pitch=None, yaw=None) -> np.ndarray:
    if pitch is None and yaw is None:
        roll, pitch, yaw = roll
    a, b, c = np.cos([roll, pitch, yaw])
    x, y, z = np.sin([roll, pitch, yaw])
    return np.array([[b*c, x*y*c-a*z, a*y*c+x*z],
                     [b*z, x*y*z+a*c, a*y*z-x*c],
                     [-y, x*b, a*b]])


def pose7d_to_matrix(pose) -> np.ndarray:
    if not isinstance(pose, Pose7D):
        pose = Pose7D.from_sequence(pose)
    transform = np.eye(4)
    transform[:3, :3] = quat_wxyz_to_matrix(pose.quat_wxyz)
    transform[:3, 3] = pose.xyz_m
    return transform


def matrix_to_pose7d(matrix) -> Pose7D:
    t = np.asarray(matrix, dtype=float)
    if t.shape != (4, 4) or not np.allclose(t[3], (0, 0, 0, 1)):
        raise ValueError("expected homogeneous transform")
    return Pose7D(tuple(t[:3, 3]), tuple(matrix_to_quat_wxyz(t[:3, :3])))


def transform_points(points, transform) -> np.ndarray:
    t = pose7d_to_matrix(transform) if isinstance(transform, Pose7D) else np.asarray(transform)
    if t.shape != (4, 4):
        raise ValueError("expected homogeneous transform")
    return np.asarray(points, dtype=float) @ t[:3, :3].T + t[:3, 3]

import math
from collections.abc import Sequence

import numpy as np

from dg_contracts import InvalidContractError, TaskId
from dg_records import JudgeVerdict, TrustedEpisodeRecord


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if not 0 <= k <= n or not n:
        raise ValueError("expected 0 <= k <= n with positive n")
    z = 1.959963984540054
    center = k + z * z / 2
    radius = z * math.sqrt(k * (n - k) / n + z * z / 4)
    return (0.0 if not k else (center - radius) / (n + z * z),
            1.0 if k == n else (center + radius) / (n + z * z))


def compare_paired_runs(baseline_bools: Sequence[bool], candidate_bools: Sequence[bool]) -> dict[str, int]:
    counts = dict(rescued=0, regressed=0, retained=0, lost=0)
    for before, after in zip(baseline_bools, candidate_bools, strict=True):
        if before:
            key = "retained" if after else "regressed"
        else:
            key = "rescued" if after else "lost"
        counts[key] += 1
    counts["union_count"] = len(baseline_bools) - counts["lost"]
    counts["net_gain"] = counts["rescued"] - counts["regressed"]
    return counts


def _world_z(quats):
    w, x, y, z = (quats / np.linalg.norm(quats, axis=1, keepdims=True)).T
    return np.column_stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)))


def _world_vertices(pose: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])
    return vertices @ rotation.T + pose[:3]


def _intersects_interior(poses: np.ndarray, vertices: np.ndarray, bounds: np.ndarray) -> bool:
    for pose in poses:
        world = _world_vertices(pose, vertices)
        if (world.max(axis=0) >= bounds[0]).all() and (world.min(axis=0) <= bounds[1]).all():
            return True
    return False


def _median_curve(values: np.ndarray, ticks: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(values, min(ticks, len(values)), axis=0)
    return np.median(windows, axis=-1)


def _sustained_above(values: np.ndarray, threshold: float, ticks: int) -> bool:
    filtered = _median_curve(values, ticks) if len(values) >= ticks else values
    return bool(filtered.max() > threshold)


def _has_sustained_gap(active: np.ndarray, max_gap_ticks: int = 5) -> bool:
    if len(active) < max_gap_ticks:
        return not active.any()
    windows = np.lib.stride_tricks.sliding_window_view(active, max_gap_ticks)
    return not windows.any(axis=1).all()


def _contact_lost(active: np.ndarray) -> bool:
    return np.count_nonzero(active) < math.ceil(.9 * len(active)) or _has_sustained_gap(active)


def _contact_checks(record, window, failures, metrics):
    names = [name.lower() for name in record.link_names]
    hand_tokens = (
        "hand", "palm", "thumb", "index", "mid", "ring", "pinky", "finger", "tip",
        "proximal", "distal", "knuckle", "metacarpal", "thbase", "thhub",
    )
    table_cols = [
        i for i, name in enumerate(names)
        if name == "table" or name.endswith("/table") or "/table/" in name
    ]
    fixture_cols = [i for i, name in enumerate(names) if name.startswith("/world/fixture/")]
    target_fixture_cols = [i for i, name in enumerate(names) if name == "/world/targetsupport/fixture"]
    supports = table_cols + (target_fixture_cols if target_fixture_cols else fixture_cols)
    if supports:
        loads = np.linalg.norm(record.link_forces_n[-window:, supports, :], axis=2).sum(axis=1)
        if _sustained_above(loads, 0.05, 3) or (len(loads) >= 10 and int((loads > 0.05).sum()) > len(loads) // 10):
            failures.append("external_support")
    if fixture_cols:
        fixture_loads = np.linalg.norm(record.link_forces_n[:, fixture_cols, :], axis=2)
        metrics["peak_fixture_contact_n"] = float(fixture_loads.sum(axis=1).max())
    non_hands = set(supports) | set(fixture_cols) | set(target_fixture_cols)
    hands = [
        i
        for i, name in enumerate(names)
        if i not in non_hands and any(tok in name for tok in hand_tokens)
    ] or [i for i in range(len(names)) if i not in non_hands]
    forces = record.link_forces_n[:, hands, :]
    contacts = np.linalg.norm(forces, axis=2) > 0.01
    if _contact_lost(contacts[-window:].any(axis=1)):
        failures.append("lost_contact" if contacts.any() else "no_contact")
    if record.task_id == TaskId.T5 and "t5_body_hand_contact_n" in record.task_metadata:
        _t5_support_graph_check(record, window, failures, metrics)
    if record.task_id != TaskId.T6:
        return
    if record.q.shape[1] < 2:
        failures.append("requires_two_robots")
    loads, side_active = [], []
    for side in ("left", "right"):
        links = [
            j
            for j, i in enumerate(hands)
            if names[i].startswith(side) or f"/{side}/" in names[i] or f"{side}_" in names[i]
        ]
        active = contacts[-window:, links].any(axis=1)
        side_active.append(active)
        if _contact_lost(active):
            failures.append(side + "_no_contact")
        loads.append(forces[-window:, links, 2].sum(axis=1))
    left_active, right_active = side_active
    if ("left_no_contact" not in failures and "right_no_contact" not in failures
            and "lost_contact" not in failures and _contact_lost(left_active & right_active)):
        failures.append("lost_contact")
    left, right = loads
    total = left + right
    positive = total > 0
    if positive.any():
        share = left[positive] / total[positive]
        metrics.update(min_left_share=float(share.min()), max_left_share=float(share.max()))


def _t5_support_graph_check(record, window, failures, metrics):
    try:
        raw_bh = np.asarray(record.task_metadata["t5_body_hand_contact_n"], dtype=np.float64)
    except (TypeError, ValueError):
        failures.append("invalid_support_metadata")
        return
    n_t = len(record.target_indices)
    if raw_bh.ndim != 2 or raw_bh.shape[1] < n_t or raw_bh.shape[0] < window:
        failures.append("invalid_support_metadata")
        return
    bh = raw_bh[-window:]
    if not np.all(np.isfinite(bh[:, :n_t])):
        failures.append("invalid_support_metadata")
        return
    direct = [not _contact_lost(column > 0.01) for column in bh[:, :n_t].T]
    metrics["direct_supported_targets"] = sum(direct)
    if n_t <= 2 or "t5_pair_contact_n" not in record.task_metadata:
        metrics["mediated_supported_targets"] = 0
        if _contact_lost((bh[:, :n_t] > 0.01).all(axis=1)):
            failures.append("missing_direct_support")
        return
    try:
        raw_pf = np.asarray(record.task_metadata["t5_pair_contact_n"], dtype=np.float64)
    except (TypeError, ValueError):
        failures.append("invalid_support_metadata")
        return
    if (
        raw_pf.ndim != 3
        or raw_pf.shape[1] != raw_pf.shape[2]
        or raw_pf.shape[1] < n_t
        or raw_pf.shape[0] < len(bh)
    ):
        failures.append("invalid_support_metadata")
        return
    pf = raw_pf[-len(bh) :]
    if not np.all(np.isfinite(pf[:, :n_t, :n_t])):
        failures.append("invalid_support_metadata")
        return
    supported = np.zeros(len(bh), dtype=bool)
    mediated_ever: set[int] = set()
    for frame in range(len(bh)):
        queue = [idx for idx in range(n_t) if bh[frame, idx] > 0.01]
        frame_direct = set(queue)
        visited = frame_direct.copy()
        while queue:
            cur = queue.pop()
            for nxt in range(n_t):
                if nxt not in visited and (pf[frame, cur, nxt] > 0.01 or pf[frame, nxt, cur] > 0.01):
                    visited.add(nxt)
                    queue.append(nxt)
        supported[frame] = len(visited) == n_t
        mediated_ever.update(idx for idx in visited if idx not in frame_direct and not direct[idx])
    metrics["mediated_supported_targets"] = len(mediated_ever)
    if _contact_lost(supported):
        failures.append("support_chain")


_MOTION_LIMITS = {
    "max_cmd_arm_vel_rad_s", "max_cmd_hand_vel_rad_s", "max_meas_arm_vel_rad_s",
    "max_meas_hand_vel_rad_s", "max_meas_arm_vel_peak_rad_s", "max_meas_hand_vel_peak_rad_s",
    "max_cmd_arm_accel_rad_s2", "max_cmd_hand_accel_rad_s2", "max_meas_arm_accel_rad_s2",
    "max_meas_arm_accel_peak_rad_s2",
    "max_cmd_arm_jerk_rad_s3", "max_cmd_hand_jerk_rad_s3", "max_rms_cmd_arm_jerk_rad_s3",
}
_IMPACT_LIMITS = {
    "max_robot_force_n",
    "max_arm_contact_n", "max_arm_contact_peak_n", "max_table_contact_n", "max_table_contact_peak_n",
    "max_hand_impact_n", "max_hand_impact_peak_n", "max_hand_impact_impulse_ns", "max_hand_crush_n",
}
_TOLERANCE = 1e-6
_CONSECUTIVE_TICKS = 2
_ACCELERATION_TICKS = 3
_MEDIAN_TICKS = 3
_ROBOT_FORCE_MEDIAN_TICKS = 5
_IMPULSE_TICKS = 4


def _threshold(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.integer, np.floating)):
        raise ValueError("expected a numeric threshold")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("expected a finite threshold")
    return result


def _safety_limits(meta: dict) -> dict[str, float]:
    limits = {}
    for key in sorted((_MOTION_LIMITS | _IMPACT_LIMITS).intersection(meta)):
        try:
            limit = _threshold(meta[key])
        except ValueError as exc:
            raise ValueError(f"invalid motion safety limit for {key}") from exc
        if limit < 0:
            raise ValueError(f"invalid motion safety limit for {key}")
        limits[key] = limit
    return limits


def _over(limits: dict[str, float], key: str, value: float) -> bool:
    if not math.isfinite(value):
        raise ValueError(f"invalid motion safety value for {key}")
    return key in limits and value > limits[key] + _TOLERANCE


def _sustained(values: np.ndarray, ticks: int = _CONSECUTIVE_TICKS) -> float:
    if len(values) < ticks:
        return 0.
    windows = np.lib.stride_tricks.sliding_window_view(values, ticks, axis=0)
    return float(windows.min(axis=-1).max(initial=0.))


def _motion_safety_checks(record: TrustedEpisodeRecord, limits: dict[str, float], metrics: dict) -> None:
    meta = record.task_metadata
    if _MOTION_LIMITS.isdisjoint(limits):
        return
    ticks, robots, width = record.q.shape
    widths = [len(names) for names in record.robot_joint_names] or [width] * robots
    dofs = meta["robot_arm_dofs"]
    if (len(dofs) != robots or len(widths) != robots
            or any(type(n) is not int or not 0 <= n <= w <= width for n, w in zip(dofs, widths))):
        raise ValueError("invalid robot arm widths")
    measured = np.concatenate([record.q[:, i, :w] for i, w in enumerate(widths)], axis=1)
    mask = np.concatenate([np.arange(w) < n for n, w in zip(dofs, widths)])
    hz = record.hz
    remaining = meta.get("max_steps", ticks - 1)
    if type(remaining) is not int or remaining < 0:
        raise ValueError("invalid step budget")
    remaining = min(remaining, ticks - 1)
    budgets = {obs["obs_seq"]: obs["remaining_budget"]["max_steps"]
               for obs in record.observations_sent if "remaining_budget" in obs}
    commands = [np.repeat(measured[:1], 3, axis=0)]
    for seq, action in enumerate(record.actions_applied):
        budget = budgets.get(seq, remaining)
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid step budget")
        remaining = min(remaining, budget)
        duration_s = action["duration_s"]
        if isinstance(duration_s, (bool, np.bool_)) or not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("invalid action duration")
        rows = np.asarray(action["targets_rad"], dtype=float)
        if (rows.ndim != 2 or rows.shape[1] != measured.shape[1] or not len(rows)
                or not np.isfinite(rows).all()):
            raise ValueError("invalid joint command")
        count = max(1, round(duration_s * hz)) if len(rows) == 1 else len(rows)
        if count > remaining:
            raise ValueError("commands exceed measured transitions or step budget")
        remaining -= count
        if len(rows) == 1:
            rows = np.repeat(rows, count, axis=0)
        commands.append(rows)
    q = np.concatenate(commands)
    velocity = np.diff(q, axis=0) * hz
    accel = np.diff(velocity, axis=0) * hz
    jerk = np.diff(accel, axis=0) * hz
    speed = np.diff(measured, axis=0, prepend=measured[:1]) * hz
    recoil = np.diff(speed, axis=0) * hz
    for part, cols in (("arm", mask), ("hand", ~mask)):
        values = np.abs(speed[:, cols])
        metrics[f"max_meas_{part}_vel_rad_s"] = float(values.max(initial=0.))
        for order, unit, data in (("vel", "rad_s", velocity), ("accel", "rad_s2", accel),
                                  ("jerk", "rad_s3", jerk)):
            name = f"max_cmd_{part}_{order}_{unit}"
            metrics[name] = float(np.abs(data[:, cols]).max(initial=0.))
    arm_accel = recoil[:, mask]
    metrics["max_meas_arm_accel_rad_s2"] = max(
        _sustained(np.maximum(sign * arm_accel, 0.), _ACCELERATION_TICKS) for sign in (1., -1.)
    )
    metrics["max_meas_arm_accel_peak_rad_s2"] = float(np.abs(arm_accel).max(initial=0.))
    arm_jerk = jerk[:, mask]
    rms = float(np.sqrt(np.mean(arm_jerk**2, axis=0)).max()) if arm_jerk.size else 0.
    metrics["rms_cmd_arm_jerk_rad_s3"] = rms
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("non-finite motion metric")


def _impact_safety_checks(record: TrustedEpisodeRecord, limits: dict[str, float],
                          failures: list[str], metrics: dict) -> None:
    meta = record.task_metadata
    cpu = meta.get("contact_model") == "cpu_palm_fingertips"
    if cpu:
        supported = meta.get("contact_channels_supported")
        if (not isinstance(supported, dict) or supported.get("arm_contact_n") is not False
                or supported.get("robot_table_contact_n") is not False
                or supported.get("hand_net_force_n") is not True or supported.get("hand_scalar_force_n") is not True
                or "arm_contact_n" in meta or "robot_table_contact_n" in meta):
            raise ValueError("invalid CPU contact channels")
        metrics["arm_contact_supported"] = False
        metrics["robot_table_contact_supported"] = False
    robot_channels = ("hand_net_force_n", "arm_contact_n")
    for name, channel in (
        ("arm_contact", "arm_contact_n"),
        ("table_contact", "robot_table_contact_n"),
        ("hand_impact", "hand_net_force_n"),
        ("hand_crush", "hand_scalar_force_n"),
    ):
        if cpu and channel in ("arm_contact_n", "robot_table_contact_n"):
            continue
        if "max_robot_force_n" in limits and channel in robot_channels and channel not in meta:
            raise ValueError(f"missing {channel}")
        required = (f"max_{name}_n" in limits or f"max_{name}_peak_n" in limits
                    or (name == "hand_impact" and "max_hand_impact_impulse_ns" in limits))
        if not required and not (channel in robot_channels and channel in meta):
            continue
        values = np.asarray(meta[channel], dtype=float)
        shape = record.q.shape[:2] if name.startswith("hand") else record.q.shape[:1]
        if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"invalid {channel}")
        maximum = float(values.max())
        metrics[f"peak_{name}_n"] = maximum
        if channel in robot_channels:
            sustained = float(_median_curve(values, _ROBOT_FORCE_MEDIAN_TICKS).max())
            metrics["peak_robot_force_n"] = max(metrics.get("peak_robot_force_n", 0.), maximum)
            metrics["sustained_robot_force_n"] = max(metrics.get("sustained_robot_force_n", 0.), sustained)
        if name == "hand_impact":
            windows = np.lib.stride_tricks.sliding_window_view(values, min(_IMPULSE_TICKS, len(values)), axis=0)
            metrics["peak_hand_impact_impulse_ns"] = float(windows.sum(axis=-1).max() / record.hz)
            if not math.isfinite(metrics["peak_hand_impact_impulse_ns"]):
                raise ValueError("non-finite hand impact impulse")
    if "max_robot_force_n" in limits:
        if "sustained_robot_force_n" not in metrics:
            raise ValueError("missing robot force channels")
        if _over(limits, "max_robot_force_n", metrics["sustained_robot_force_n"]):
            failures.append("excessive_robot_force")


class EpisodeJudge:
    def evaluate(self, record: TrustedEpisodeRecord) -> JudgeVerdict:
        try:
            record.validate()
            task = TaskId(record.task_id)
            meta = record.task_metadata
            lift = _threshold(meta.get("min_lift_m", meta.get("lift_m", meta.get("lift_threshold_m", 0.10))))
            min_clearance = _threshold(meta.get("min_clearance_m", 0.10))
            has_tilt = task == TaskId.T6 or "max_tilt_deg" in meta
            max_tilt = _threshold(meta.get("max_tilt_deg", 10.0)) if has_tilt else 180.0
            default_bounds = (
                (0.12, 0.94, 0.50, 0.02)
                if meta.get("environment_id") == "tabletop_v1"
                else (0.10, 0.85, 0.45, 0.02)
            )
            xmin, xmax, ymax, drop = map(_threshold, meta.get("table_bounds", default_bounds))
            max_penetration = _threshold(meta.get("max_penetration_m", 0.002))
            max_reset_drift = _threshold(meta.get("max_reset_drift_m", 0.03))
            max_forbidden_disp = _threshold(meta.get("max_forbidden_displacement_m", 0.01))
            max_protected_disp = _threshold(meta.get("max_protected_displacement_m", 0.01))
            raw_share = meta.get("load_share_ratio_bounds", (0.25, 0.75))
            if not isinstance(raw_share, (list, tuple)) or len(raw_share) != 2:
                raise ValueError("invalid load_share_ratio_bounds")
            share_min, share_max = map(_threshold, raw_share)
            if (
                not math.isfinite(record.table_height_m) or not math.isfinite(record.max_penetration_m)
                or min(
                    lift,
                    min_clearance,
                    max_tilt,
                    ymax,
                    drop,
                    max_penetration,
                    max_reset_drift,
                    max_forbidden_disp,
                    max_protected_disp,
                    share_min,
                )
                < 0
                or xmin > xmax
                or share_min > share_max
                or share_max > 1.0
            ):
                raise ValueError("invalid thresholds")
            limit = _threshold(meta.get("max_fixture_contact_n", 0.0))
            if limit < 0:
                raise ValueError("invalid fixture force threshold")
            interior = None
            if meta.get("require_clear_extraction_zone") and "extraction_box_aabb_m" in meta:
                interior = np.asarray(meta["extraction_box_aabb_m"], dtype=float)
                if (interior.shape != (2, 3) or not np.isfinite(interior).all()
                        or (interior[0] >= interior[1]).any()):
                    raise ValueError("invalid extraction zone")
            extract_z = bool(meta.get("require_clear_extraction_zone") and "min_extract_z_m" in meta)
            min_extract_z = _threshold(meta["min_extract_z_m"]) if extract_z else 0.0
            box_bounds = None
            if meta.get("scene_type") in ("deep_box", "in_box"):
                zone = meta.get("box_bounds_xy_m", meta.get("drop_zone_xy_m"))
                if zone is not None:
                    box_bounds = np.asarray(zone, dtype=float)
                    if (box_bounds.shape != (2, 2) or not np.isfinite(box_bounds).all()
                            or (box_bounds[0] >= box_bounds[1]).any()):
                        raise ValueError("invalid box perimeter")
            window = math.ceil(record.hz * record.hold_s) + 1
            failures: list[str] = []
            metrics: dict = {}
            if not meta.get("legacy_bundle"):
                limits = _safety_limits(meta)
                _motion_safety_checks(record, limits, metrics)
                _impact_safety_checks(record, limits, failures, metrics)
        except (InvalidContractError, ValueError, TypeError, OverflowError, KeyError) as exc:
            return JudgeVerdict(False, "invalid_record", ("invalid_record",), {"error": str(exc)})
        poses = record.object_poses
        if len(poses) < window:
            metrics["required_frames"] = window
            return JudgeVerdict(False, "empty_hold", ("empty_hold", *failures), metrics)
        xyz = poses[:, :, :3]
        drift = float(np.linalg.norm(xyz[0] - record.spawn_poses[:, :3], axis=1).max())
        metrics.update(reset_drift_m=drift, hold_frames=window, max_penetration_m=float(record.max_penetration_m))
        if drift > max_reset_drift:
            failures.append("reset_drift")
        displacement = xyz - xyz[0]
        rise = displacement[:, :, 2]
        target_rise = rise[:, record.target_indices].min(axis=1)
        metrics["min_lift_m"] = float(target_rise[-window:].min())
        if metrics["min_lift_m"] <= lift:
            failures.append("lost_lift" if (target_rise > lift).any() else "no_lift")
        lowest_z = math.inf
        tilt = 0.0
        for i in record.target_indices:
            z = _world_z(poses[-window:, i, 3:])
            vertices = record.object_vertices_local[i]
            for axis, height in zip(z, xyz[-window:, i, 2]):
                lowest_z = min(lowest_z, float(height + (vertices @ axis).min()))
            tilt = max(tilt, math.degrees(math.acos(float(np.clip(z[:, 2].min(), -1, 1)))))
        not_extracted = False
        if interior is not None and any(
            _intersects_interior(poses[-window:, i], record.object_vertices_local[i], interior)
            for i in record.target_indices
        ):
            not_extracted = True
        if extract_z:
            metrics["lowest_target_z_m"] = lowest_z
            if lowest_z < min_extract_z - 1e-12:
                not_extracted = True
        if not_extracted:
            failures.append("not_extracted")
        metrics["min_clearance_m"] = lowest_z - record.table_height_m
        if has_tilt:
            metrics["max_tilt_deg"] = tilt
        _contact_checks(record, window, failures, metrics)
        movement = np.linalg.norm(displacement, axis=2).max(axis=0)
        if record.forbidden_indices:
            metrics["max_forbidden_disp_m"] = float(movement[list(record.forbidden_indices)].max())
        if record.protected_indices:
            metrics["max_protected_disp_m"] = float(movement[list(record.protected_indices)].max())
        others = set(range(xyz.shape[1])).difference(record.target_indices)
        restricted = others if task in (TaskId.T1, TaskId.T3) else others.intersection(
            (*record.forbidden_indices, *record.protected_indices))
        if any(rise[-window:, i].min() > lift for i in restricted):
            failures.append("extra_pick")
        bounds_points = xyz.copy()
        for idx, vertices in enumerate(getattr(record, "object_vertices_local", ())):
            if vertices is not None and vertices.size:
                for tick, pose in enumerate(poses[:, idx]):
                    world = _world_vertices(pose, vertices)
                    lo, hi = world.min(axis=0), world.max(axis=0)
                    bounds_points[tick, idx, :2] = .5 * (lo[:2] + hi[:2])
                    bounds_points[tick, idx, 2] = lo[2]
        x, y, bottom = bounds_points.transpose(2, 0, 1)
        outside = (x < xmin) | (x > xmax) | (np.abs(y) > ymax) | (bottom < record.table_height_m - drop)
        if box_bounds is not None:
            for idx in others:
                centers = bounds_points[:, idx, :2]
                outside[:, idx] |= ((centers < box_bounds[0]) | (centers > box_bounds[1])).any(axis=1)
        if outside.any() or meta.get("spill") or record.termination_reason == "spill":
            failures.append("spill")
        return JudgeVerdict(not failures, failures[0] if failures else "success", tuple(failures), metrics)

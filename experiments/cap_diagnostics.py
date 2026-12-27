"""Bounded development diagnostics for CAP training replays."""

import base64
from itertools import product
from types import SimpleNamespace
from typing import Any

import numpy as np

from dg_primitives import kinematic_tree_from_embodiment, quat_wxyz_to_matrix


_SAFETY = {"excessive_velocity", "excessive_acceleration", "jerky_motion", "arm_collision",
           "table_collision", "hard_impact", "penetration", "wall_jamming", "shelf_collision",
           "protected_disturbed", "spill", "extra_pick", "excessive_robot_force"}
_PLANNER = {"planner_rejected", "planner_reject", "no_plan", "unreachable palm waypoint",
            "no collision-free box extraction trajectory", "no collision-free cabinet extraction trajectory"}
_BUDGET = {"timeout", "memory_exceeded", "step_limit", "horizon_reached", "token_budget_exhausted",
           "insufficient actions", "insufficient steps", "insufficient action budget",
           "insufficient steps for smooth motion", "action exceeds remaining steps", "budget_exceeded"}


def _array(value: Any) -> np.ndarray:
    try:
        data = np.asarray(value, dtype=float)
        if np.isfinite(data).all():
            return data
    except (ValueError, TypeError, OverflowError):
        pass
    return np.empty(0)


def _items(value: Any) -> tuple:
    if isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim):
        return tuple(value)
    return ()


def _number(value: Any, default: Any = None) -> Any:
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
        return round(float(value), 6)
    return default


def _commands(record, measured, hz):
    commands = np.full_like(measured, np.nan)
    actions = getattr(record, "actions_applied", None)
    if actions is None:
        return len(measured) - 1, commands, {}
    tick, count, phases = 1, 0, {}
    for action in _items(actions):
        if not isinstance(action, dict) or tick >= len(measured):
            continue
        rows = _array(action.get("targets_rad"))
        if rows.ndim != 2 or not len(rows):
            continue
        size = len(rows)
        if size == 1:
            duration = _number(action.get("duration_s"), 0)
            size = max(1, round(min(duration * hz, len(measured))))
        size = min(size, len(measured) - tick)
        if rows.shape[1] == measured.shape[1]:
            commands[tick:tick + size] = rows[:size]
        name = action.get("action_id")
        phase = name.rsplit(":", 1)[-1].lower() if isinstance(name, str) else ""
        if phase != "home":
            count += size
        phases.setdefault(phase, tick)
        tick += size
    return count, commands, phases


def _forces(record, meta, hands, n):
    names = [str(name).lower() for name in _items(getattr(record, "link_names", ()))]
    forces = _array(getattr(record, "link_forces_n", None))
    if forces.shape != (n, len(names), 3):
        forces = np.zeros((n, len(names), 3))
    fixture = np.zeros(n)
    upward = np.zeros((n, len(hands)))
    net = np.zeros_like(upward)
    touching = np.zeros_like(upward, dtype=bool)
    tokens = ("hand", "palm", "finger", "tip", "thumb", "index", "mid", "ring", "pinky",
              "distal", "proximal", "knuckle", "metacarpal", "thbase", "thhub")
    for col, name in enumerate(names):
        if "/fixture/" in name or name.startswith("fixture"):
            fixture += np.linalg.norm(forces[:, col], axis=1)
    for i, (side, emb) in enumerate(hands):
        links = {link for link in (getattr(emb, "palm_link", ""), *_items(getattr(emb, "fingertip_links", ())))
                 if isinstance(link, str) and link}
        for joint in _items(getattr(emb, "kinematic_joints", ())):
            if getattr(joint, "parent", None) in links and isinstance(getattr(joint, "child", None), str):
                links.add(joint.child)
        cols = [j for j, name in enumerate(names)
                if "/fixture/" not in name and "table" not in name
                and (len(hands) == 1 or name.startswith(side) or f"/{side}/" in name
                     or f"/robot{i}/" in name or f"{side}_" in name)
                and (any(token in name for token in tokens)
                     or any(link and name.endswith(link.lower()) for link in links))]
        vectors = forces[:, cols]
        total = vectors.sum(axis=1)
        upward[:, i] = total[:, 2]
        net[:, i] = np.linalg.norm(total, axis=1)
        touching[:, i] = (np.linalg.norm(vectors, axis=2) > .01).any(axis=1)
    for key, dest in (("hand_net_force_n", net), ("hand_upward_force_n", upward)):
        data = _array(meta.get(key, getattr(record, key, None)))
        if data.shape == dest.shape:
            dest[:] = data
    data = _array(meta.get("fixture_contact_n", getattr(record, "fixture_contact_n", None)))
    if data.ndim in (1, 2) and len(data) == n and n:
        fixture = data.reshape(n, -1).sum(axis=1)
    if not names:
        touching |= (net > .01) | (upward > .01)
    return upward, net, touching, fixture


def _target_summary(scene, record, meta, poses, indices, contacts, window):
    objects = _items(getattr(scene, "objects", ()))
    vertices = _items(getattr(record, "object_vertices_local", ()))
    zone = _array(meta.get("extraction_aabb_m", meta.get("extraction_box_aabb_m")))
    height = _number(meta.get("extraction_min_z_m", meta.get("min_extract_z_m")))
    results = []
    for k, idx in enumerate(indices):
        obj = objects[idx] if idx < len(objects) else {}
        extent = _array(obj.get("bbox_extents_m") if isinstance(obj, dict) else None)
        verts = _array(vertices[idx] if idx < len(vertices) else None)
        if verts.ndim == 2 and verts.shape[1] == 3 and len(verts):
            if extent.shape != (3,):
                extent = np.ptp(verts, axis=0)
        elif extent.shape == (3,):
            verts = np.array(list(product((-.5, .5), repeat=3))) * extent
        else:
            verts = np.zeros((1, 3))
        path = poses[:, idx]
        delta = path[:, :3] - path[0, :3]
        extracted = None
        if zone.shape == (2, 3) or height is not None:
            extracted = True
            for pose in path[-window:]:
                rotation = quat_wxyz_to_matrix(pose[3:7]) if len(pose) >= 7 and np.any(pose[3:7]) else np.eye(3)
                world = verts @ rotation.T + pose[:3]
                low, high = world.min(axis=0), world.max(axis=0)
                if ((height is not None and low[2] < height - 1e-12)
                        or (zone.shape == (2, 3) and (high >= zone[0]).all() and (low <= zone[1]).all())):
                    extracted = False
                    break
        results.append(dict(role=f"target_{k}", bbox_extents_m=extent.round(5).tolist() if extent.shape == (3,) else None,
                            start_pos_m=path[0, :3].round(5).tolist(), end_pos_m=path[-1, :3].round(5).tolist(),
                            max_lift_m=_number(delta[:, 2].max()), end_lift_m=_number(delta[-1, 2]),
                            planar_disp_m=_number(np.linalg.norm(delta[-1, :2])),
                            contact_ticks=int(contacts[:, k].sum()), extracted=extracted))
    return results


def _kinematics(emb, rows, targets):
    palms = [None] * len(rows)
    distances = np.full(len(rows), np.inf)
    if _items(getattr(emb, "kinematic_joints", None)):
        try:
            tree = kinematic_tree_from_embodiment(emb)
            order = [emb.joint_names.index(name) for name in tree.active_joint_names]
            for t, q in enumerate(rows):
                frames = tree.link_transforms(q[order], emb.base_pose_world)
                palms[t] = frames[emb.palm_link][:3, 3].round(5).tolist()
                if targets.size:
                    for tip in emb.fingertip_links:
                        if tip in frames:
                            d = np.linalg.norm(targets[t] - frames[tip][:3, 3], axis=1)
                            distances[t] = min(distances[t], d.min())
        except (AttributeError, ValueError, TypeError, KeyError, IndexError):
            pass
    return palms, distances


def _first_safety_tick(failures, meta, signals, commands, positions, arm_mask, hz):
    ticks = []

    def crossing(curve, key, fallback=None, offset=0):
        limit = _number(meta.get(key), fallback)
        if limit is not None:
            hits = np.flatnonzero(curve > limit + 1e-6)
            if len(hits):
                ticks.append(offset + int(hits[0]))

    if "excessive_robot_force" in failures:
        for channel in ("hand_net_force_n", "arm_contact_n"):
            values = _array(meta.get(channel))
            if values.ndim in (1, 2) and values.size and len(values) == len(positions):
                width = min(5, len(values))
                windows = np.lib.stride_tricks.sliding_window_view(values.reshape(len(values), -1), width, axis=0)
                crossing(np.median(windows, axis=-1).max(axis=1), "max_robot_force_n", offset=width - 1)
    if failures & {"wall_jamming", "shelf_collision"}:
        crossing(signals["fixture_contact_n"], "max_fixture_contact_n")
    if "penetration" in failures:
        crossing(signals["penetration_m"], "max_penetration_m", .002)
    for failure, key, channel in (("arm_collision", "arm_contact", "arm_contact_n"),
                                  ("table_collision", "table_contact", "robot_table_contact_n"),
                                  ("hard_impact", "hand_impact", "hand_net_force_n"),
                                  ("hard_impact", "hand_crush", "hand_scalar_force_n")):
        if failure in failures:
            data = _array(meta.get(channel))
            if data.ndim in (1, 2) and len(data) == len(positions):
                force = data.reshape(len(data), -1).max(axis=1, initial=0.)
                crossing(force, f"max_{key}_peak_n")
                crossing(force, f"max_{key}_n")
    if failures & {"excessive_velocity", "excessive_acceleration", "jerky_motion"}:
        cmd = commands.copy()
        cmd[0] = positions[0]
        for failure, unit in (("excessive_velocity", "vel_rad_s"),
                              ("excessive_acceleration", "accel_rad_s2"), ("jerky_motion", "jerk_rad_s3")):
            cmd = np.diff(cmd, axis=0, prepend=cmd[:1]) * hz
            if failure in failures:
                for part, cols in (("arm", arm_mask), ("hand", ~arm_mask)):
                    crossing(np.abs(cmd[:, cols]).max(axis=1, initial=0.), f"max_cmd_{part}_{unit}")
                    name = f"{part}_{unit}"
                    if name in signals:
                        crossing(signals[name], f"max_meas_{name}")
                        crossing(signals[name], "max_meas_" + name.replace("_rad", "_peak_rad"))
    return min(ticks, default=None)


def _stage(metrics, record, verdict, failures, count, contacts, nearest, rise, phases, window, safety_tick):
    reasons = {x for x in (getattr(record, "termination_reason", None), metrics.get("termination"))
               if isinstance(x, str)}
    end = len(rise) - 1
    if metrics.get("success", getattr(verdict, "success", False)) is True:
        return "success", "completed", None
    budget = bool(reasons & _BUDGET)
    if budget or "policy_error" in failures or reasons & {"policy_error", "agent_failed"}:
        return "policy_error", "budget_or_timeout" if budget else "policy_error", end
    if reasons & {"safety_abort", "safety_violation", "spill"} or failures & _SAFETY:
        return "safety_violation", "safety_abort", safety_tick
    if not count:
        hint = "planner_rejected" if reasons & _PLANNER else "zero_action_early_exit"
        return "zero_action_planner_reject", hint, 0
    if "no_contact" in failures or (not contacts.any() and not failures & {
        "not_extracted", "lost_lift", "lost_contact", "no_lift", "empty_hold",
    }):
        distance = _number(nearest.min(), _number(metrics.get("min_tip_to_target_m")))
        close = distance < .06 if distance is not None else "close" in phases
        closest = int(nearest.argmin()) if np.isfinite(nearest.min()) else end
        return ("close" if close else "approach"), "completed", phases.get("close", closest)
    hold_start = max(0, end + 1 - window)
    if "lost_lift" in failures or ("lost_contact" in failures and "no_lift" not in failures):
        lost = np.flatnonzero(~contacts[hold_start:]) if "lost_contact" in failures else []
        return "hold", "completed", hold_start + int(lost[0]) if len(lost) else hold_start
    if "not_extracted" in failures:
        return "extract", "completed", hold_start
    if failures & {"load_share", "tilt", "empty_hold", "left_no_support", "right_no_support"}:
        return "hold", "completed", hold_start
    if "no_lift" in failures or rise.max() < .01:
        return "lift", "completed", phases.get("lift", end)
    return "hold", "completed", hold_start


def build_causal_diagnostics(scene: Any, record: Any, metrics: dict[str, Any], verdict: Any = None) -> dict[str, Any]:
    """Return only anonymous numeric evidence and fixed labels for development episodes."""
    metrics = metrics if isinstance(metrics, dict) else {}
    if any(getattr(item, "split_name", None) not in (None, "tier0", "train", "dev") for item in (scene, record)):
        return {}
    meta = {}
    for source in (scene, record):
        data = getattr(source, "task_metadata", None)
        if isinstance(data, dict):
            meta.update(data)
    hz = _number(getattr(record, "hz", getattr(scene, "hz", None)), 120.)
    hz = hz if hz > 0 else 120.
    hold = _number(getattr(record, "hold_s", getattr(scene, "hold_s", None)), 0)
    window = max(1, int(_number(metrics.get("hold_frames"), np.ceil(hold * hz) + 1)))
    q = _array(getattr(record, "q", None))
    poses = _array(getattr(record, "object_poses", None))
    if poses.ndim != 3 or poses.shape[2] < 3:
        poses = np.empty((0, 0, 3))
    n = len(q) if q.ndim in (2, 3) and len(q) else max(1, len(poses))
    if len(poses) != n:
        poses = np.empty((n, 0, 3))
    indices = [int(i) for i in _items(getattr(scene, "target_indices", getattr(record, "target_indices", ())))
               if isinstance(i, (int, np.integer)) and 0 <= i < poses.shape[1]]
    targets = poses[:, indices, :3]
    rise = (targets[:, :, 2] - targets[0, :, 2]).max(axis=1) if indices else np.zeros(n)
    embodiments = _items(getattr(scene, "embodiments", ()))
    robots = len(embodiments) or (q.shape[1] if q.ndim == 3 else int(q.ndim == 2))
    hands, measured, arms = [], [], []
    offset = 0
    dofs = _items(meta.get("robot_arm_dofs"))
    for i in range(robots):
        emb = embodiments[i] if embodiments else None
        side = getattr(emb, "side", None)
        hands.append((side if side in ("left", "right") else f"robot_{i}", emb))
        width = len(_items(getattr(emb, "joint_names", ()))) or (q.shape[-1] if q.ndim >= 2 else 0)
        arm = getattr(emb, "arm_dof", dofs[i] if i < len(dofs) else min(width, 7))
        arms.append(int(_number(arm, 0)))
        rows = np.zeros((n, width))
        if q.ndim == 3 and len(q) and i < q.shape[1] and width <= q.shape[2]:
            rows = q[:, i, :width]
        elif q.ndim == 2 and len(q) and offset + width <= q.shape[1]:
            rows = q[:, offset:offset + width]
        measured.append(rows)
        offset += width
    positions = np.concatenate(measured, axis=1) if measured else np.empty((n, 0))
    count, commands, phases = _commands(record, positions, hz)
    upward, net, touching, fixture = _forces(record, meta, hands, n)
    contacts = np.zeros((n, len(indices)), dtype=bool)
    if len(indices) == 1:
        contacts[:, 0] = touching.any(axis=1)
    direct = _array(meta.get("t5_body_hand_contact_n"))
    if direct.ndim == 2 and len(direct) and direct.shape[1] >= len(indices):
        contacts[-len(direct):] = direct[-n:, :len(indices)] > .01
    per_target = _target_summary(scene, record, meta, poses, indices, contacts, window)
    nearest = np.full(n, np.inf)
    arm_vel, arm_accel, hand_vel = np.zeros((3, n))
    per_hand, palms = [], []
    offset = 0
    for i, ((side, emb), rows, arm) in enumerate(zip(hands, measured, arms, strict=True)):
        palm, distance = _kinematics(emb, rows, targets)
        palms.append(palm)
        nearest = np.minimum(nearest, distance)
        speed = np.diff(rows, axis=0, prepend=rows[:1]) * hz
        velocity = np.abs(speed[:, :arm]).max(axis=1, initial=0.)
        accel = np.abs(np.diff(speed[:, :arm], axis=0, prepend=speed[:1, :arm]) * hz).max(axis=1, initial=0.)
        arm_vel = np.maximum(arm_vel, velocity)
        arm_accel = np.maximum(arm_accel, accel)
        hand_vel = np.maximum(hand_vel, np.abs(speed[:, arm:]).max(axis=1, initial=0.))
        error = np.abs(commands[:, offset:offset + rows.shape[1]] - rows)
        offset += rows.shape[1]
        per_hand.append(dict(side=side, min_tip_to_target_m=_number(distance.min()),
                             peak_upward_force_n=_number(upward[:, i].max()), peak_net_force_n=_number(net[:, i].max()),
                             contact_ticks=int(touching[:, i].sum()), max_arm_vel_rad_s=_number(velocity.max()),
                             max_arm_accel_rad_s2=_number(accel.max()),
                             max_tracking_err_rad=_number(error[np.isfinite(error)].max(initial=0.))))
    hotspots = {}
    peaks = []
    penetration = _array(meta.get("penetration_m", getattr(record, "penetration_m", None)))
    signals = dict(arm_vel_rad_s=arm_vel, arm_accel_rad_s2=arm_accel, hand_vel_rad_s=hand_vel,
                   fixture_contact_n=fixture, penetration_m=penetration if penetration.shape == (n,) else np.empty(0))
    for name, values in signals.items():
        if values.shape == (n,):
            tick = int(values.argmax())
            hotspots[name] = dict(tick=tick, value=_number(values[tick]))
            if values[tick] > 0:
                peaks.append(tick)
        elif name == "penetration_m":
            maximum = _number(getattr(record, "max_penetration_m", metrics.get("max_penetration_m")))
            if maximum is not None:
                hotspots[name] = dict(tick=None, value=maximum)
    touched = touching.any(axis=1) | contacts.any(axis=1)
    failures = {x for x in _items(metrics.get("failures", getattr(verdict, "failed_checks", ())))
                if isinstance(x, str)}
    arm_mask = np.array([j < arm for rows, arm in zip(measured, arms) for j in range(rows.shape[1])], dtype=bool)
    safety_tick = _first_safety_tick(failures, meta, signals, commands, positions, arm_mask, hz)
    stage, hint, failed = _stage(metrics, record, verdict, failures, count, touched, nearest, rise, phases,
                                 window, safety_tick)
    lift_force, net_force = upward.sum(axis=1), net.sum(axis=1)
    ticks = {0, n - 1, int(nearest.argmin()), int(touched.argmax()), int(lift_force.argmax()), int(rise.argmax())}
    if peaks:
        ticks.add(min(peaks))
    if failed is not None:
        ticks.add(failed)
    while len(ticks) < min(8, n):
        ordered = sorted(ticks)
        a, b = max(zip(ordered, ordered[1:]), key=lambda pair: pair[1] - pair[0])
        ticks.add((a + b) // 2)
    frames = []
    for t in sorted(ticks):
        palm = [p[t] for p in palms]
        frames.append(dict(tick=t, t_s=round(t / hz, 5), palm_pos_m=palm[0] if len(palm) == 1 else palm,
                           min_tip_to_target_m=_number(nearest[t]), target_max_lift_m=_number(rise[t]),
                           hand_upward_force_n=_number(lift_force[t]), hand_net_force_n=_number(net_force[t]),
                           fixture_contact_n=_number(fixture[t]), max_arm_vel_rad_s=_number(arm_vel[t]),
                           max_arm_accel_rad_s2=_number(arm_accel[t]), contact_targets=int(contacts[t].sum())))
    return dict(executed_action_ticks=count, failure_stage=stage, raw_termination_hint=hint,
                first_failure_tick=failed, first_failure_time_s=None if failed is None else round(failed / hz, 5),
                keyframes=frames, per_target=per_target, per_hand=per_hand, safety_hotspots=hotspots)


def trace_diagnostics(trace, *, spec=None, actions=None, diagnostics=None):
    if trace.get("validation") is not False:
        raise ValueError("development trace required")

    def decode(field):
        data = trace[field]
        return np.frombuffer(base64.b64decode(data["f32_b64"], validate=True), dtype=np.float32).reshape(data["shape"])

    objects = trace["objects_meta"]
    poses = decode("object_poses")
    initial = [dict(role=o["role"], bbox_extents_m=o["bbox_extents_m"], pose_world=pose.tolist())
               for o, pose in zip(objects, poses[0], strict=True)]
    fixtures = [dict(center_m=f["center_m"], size_m=f["size_m"]) for f in trace.get("confined_fixtures", [])]
    geometry = dict(initial_objects=initial, fixtures=fixtures,
                    extraction_aabb_m=getattr(spec, "extraction_aabb_m", trace.get("extraction_aabb_m")),
                    extraction_min_z_m=getattr(spec, "extraction_min_z_m", trace.get("extraction_min_z_m")))
    if diagnostics:
        return {**diagnostics, **geometry}
    scene = SimpleNamespace(objects=objects, target_indices=[i for i, o in enumerate(objects) if o["role"] == "target"],
                            task_metadata=geometry, embodiments=getattr(spec, "embodiments", ()))
    record = SimpleNamespace(q=decode("q"), object_poses=poses, hz=trace["hz"], actions_applied=actions)
    result = build_causal_diagnostics(scene, record, trace["metrics"])
    for frame in result["keyframes"]:
        for field in ("hand_upward_force_n", "hand_net_force_n", "fixture_contact_n", "contact_targets"):
            frame.pop(field)
    for hand in result["per_hand"]:
        for field in ("peak_upward_force_n", "peak_net_force_n", "contact_ticks"):
            hand.pop(field)
        if actions is None:
            hand.pop("max_tracking_err_rad")
    for target in result["per_target"]:
        target.pop("contact_ticks")
    result["safety_hotspots"].pop("fixture_contact_n", None)
    return dict(result, **geometry, source="client_trace")

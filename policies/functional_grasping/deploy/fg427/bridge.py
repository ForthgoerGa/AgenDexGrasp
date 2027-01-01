"""Robot integration with an explicit driver contract. No motor-enable operation."""

from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Protocol
import numpy as np
from scipy.spatial import cKDTree
from .configuration import Site, check, number
from .client import Plan, NoPlan
from .gates import ensure_screen, validate_pair


@dataclass(frozen=True)
class Observation:
    xyz: np.ndarray  # one tracked target in metres
    positions: dict[str, float]  # measured radians, indexed by driver name
    cloud_time: float  # capture times on the host monotonic clock
    joint_time: float
    target_id: str  # stable track ID for this attempt
    valid: bool  # include segmentation, visibility and tracking status
    frame: str = "camera"  # use 'world' for fused, already registered clouds


class RobotIO(Protocol):
    def read(self) -> Observation: ...
    def permitted(self) -> bool: ...
    def approve_preview(self, paths: np.ndarray, period: float) -> bool: ...
    def send(self, positions: dict[str, float], deadline: float) -> bool: ...
    def hold(self, positions: dict[str, float], deadline: float) -> bool: ...
    def stop(self, reason: str) -> None: ...


def _bounded(values, limits, site, what):
    if limits is None:
        return
    ratio = abs(values) / limits
    if ratio.max() > 1.0 + 1.0e-9:
        index = np.unravel_index(ratio.argmax(), ratio.shape)[-1]
        raise ValueError(
            f"{what} limit at {site.names[index]}, ratio {ratio.max():.3f}"
        )


def inspect_preview(site, q0, preview):
    """Check the complete preview, including transition from rest and into hold."""
    preview = np.asarray(preview, float)
    check(
        preview.shape == (480, site.n) and np.isfinite(preview).all(), "invalid preview"
    )
    lo, hi = site.limits.T
    check(
        (preview >= lo - 1.0e-12).all() and (preview <= hi + 1.0e-12).all(),
        "preview position limit",
    )
    q0 = site.check_q(q0, initial=True)
    check(
        abs(preview[0] - q0).max() <= site.cfg["start_tolerance_rad"],
        "initial reference jump",
    )
    velocity = np.diff(np.vstack((q0, q0, preview, preview[-1])), axis=0) / site.period
    acceleration = np.diff(velocity, axis=0) / site.period
    _bounded(velocity, site.speed_rad_s, site, "preview speed")
    _bounded(acceleration, site.accel_rad_s2, site, "preview acceleration")
    return dict(
        driver_order=list(site.drivers),
        period_s=site.period,
        peak_speed_rad_s=abs(velocity).max(0).tolist(),
        peak_accel_rad_s2=abs(acceleration).max(0).tolist(),
    )


def _fresh(site, obs, now):
    check(obs.valid is True, "lost target")
    tc = number(obs.cloud_time, "cloud timestamp")
    tj = number(obs.joint_time, "joint timestamp")
    check(0 <= now - tc <= site.cfg["max_cloud_age_s"], "stale or future cloud")
    check(0 <= now - tj <= site.cfg["max_joint_age_s"], "stale or future encoders")


def _read(io, site, before=None):
    obs = io.read()
    check(
        isinstance(obs, Observation)
        and isinstance(obs.target_id, str)
        and obs.target_id.strip(),
        "missing target track",
    )
    _fresh(site, obs, time.monotonic())
    check(obs.frame in ("world", "camera"), "unknown point cloud frame")
    if before is not None:
        check(obs.frame == before.frame, "point cloud frame changed")
        check(obs.target_id == before.target_id, "target changed")
        check(
            obs.joint_time > before.joint_time and obs.cloud_time >= before.cloud_time,
            "repeated encoder or reversed sensor time",
        )
    q = site.from_driver(obs.positions)
    # The driver may reuse its acquisition buffers after each read.
    xyz = np.array(obs.xyz, copy=True)
    check(
        xyz.ndim == 2
        and xyz.shape[1] == 3
        and 128 <= len(xyz) <= 262144
        and xyz.dtype.kind == "f"
        and np.isfinite(xyz).all(),
        "invalid target points",
    )
    return Observation(
        xyz,
        dict(obs.positions),
        obs.cloud_time,
        obs.joint_time,
        obs.target_id,
        obs.valid,
        obs.frame,
    ), q


def _distance(a, b):
    # Both directions reject an object move and a suddenly incomplete segmentation.
    return float(
        max(np.quantile(cKDTree(u).query(v)[0], 0.95) for u, v in ((a, b), (b, a)))
    )


def _center(site, obs):
    center = obs.xyz.mean(0, dtype=float)
    if obs.frame == "camera":
        center = site.camera[:3, :3] @ center + site.camera[:3, 3]
    return center


def _floor(site, obs):
    if obs.frame == "camera":
        z = obs.xyz @ site.camera[2, :3] + site.camera[2, 3]
    else:
        z = obs.xyz[:, 2]
    k = max(1, len(z) // 512)
    return float(np.partition(z, k)[k])


def _drive(io, plan, origin):
    site = plan.site
    cfg = site.cfg
    period = site.period
    lag = cfg["max_lag_s"]
    wait_until = plan.planned_at + cfg["max_plan_age_s"]
    while True:
        check(time.monotonic() < wait_until, "plan expired")
        check(io.permitted() is True, "driver interlock")
        first, q = _read(io, site, origin)
        if (
            first.cloud_time >= plan.planned_at
            and first.joint_time >= plan.planned_at
            and first.cloud_time > origin.cloud_time
        ):
            break
        time.sleep(min(0.002, period / 2))
    check(
        first.cloud_time > origin.cloud_time
        and first.cloud_time >= plan.planned_at
        and first.joint_time >= plan.planned_at,
        "need a new image and encoders captured after planning",
    )
    check(abs(q - plan.q0).max() <= cfg["start_tolerance_rad"], "start pose drift")
    cloud = site.cloud(first.xyz, frame=first.frame, initial=True)
    check(
        _distance(cloud, plan.initial) <= cfg["start_cloud_p95_m"],
        "object changed since plan",
    )
    check(time.monotonic() - plan.planned_at <= cfg["max_plan_age_s"], "plan expired")
    start = time.monotonic()
    before = first
    prior = q
    prior_v = np.zeros(site.n)
    last_center = _center(site, first)
    start_z = last_center[2]
    start_floor = max(0.0, _floor(site, first))
    hold_frames = 0
    last_xyz = None
    last_send = start - period
    for t in range(481):
        due = start + t * period
        remaining = due - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        deadline = due + lag
        check(time.monotonic() <= deadline, "missed tick")
        if t:
            obs, q = _read(io, site, before)
            fresh = obs.cloud_time > before.cloud_time
            before = obs
        else:
            obs = first
            fresh = True
        _fresh(site, obs, time.monotonic())
        check(io.permitted() is True, "driver interlock")
        if not fresh:
            check(
                np.array_equal(obs.xyz, last_xyz),
                "different frame at unchanged timestamp",
            )
        last_xyz = obs.xyz
        center = _center(site, obs)
        check(
            np.linalg.norm(center - last_center) <= cfg["max_feedback_shift_m"],
            "lost object track",
        )
        last_center = center
        _bounded(q - prior, site.tracking_rad, site, "tracking error")
        # Check observable lift prerequisites only. Occlusion, rotation and
        # sparse depth can invalidate these proxies. Abort on doubt.
        if fresh and obs.cloud_time >= start + 342 * period:
            check(center[2] - start_z >= 0.035, "missing lift")
        if fresh and obs.cloud_time >= start + 360 * period:
            check(
                center[2] - start_z >= 0.1 and _floor(site, obs) - start_floor >= 0.1,
                "insufficient lift or possible drop",
            )
            hold_frames += 1
        if t == 360:
            check(plan.onset is not None, "missing controller lift trigger")
        if t == 480:
            check(hold_frames >= 3, "too few hold observations")
            site.cloud(obs.xyz, frame=obs.frame)
            target = prior
        else:
            target = plan.step(obs.xyz, q, fresh_cloud=fresh)
        _bounded(target - q, site.tracking_rad, site, "position error")
        positions = site.to_driver(target)
        now = time.monotonic()
        dt = min(period, now - last_send)
        check(dt > 0, "non-increasing send time")
        velocity = (target - prior) / dt
        _bounded(velocity, site.speed_rad_s, site, "reference speed")
        _bounded(
            (velocity - prior_v) / dt, site.accel_rad_s2, site, "reference acceleration"
        )
        check(io.permitted() is True, "interlock before send")
        now = time.monotonic()
        _fresh(site, obs, now)
        check(now <= deadline, "late reference")
        if t == 480:
            check(io.hold(positions, deadline) is True, "hold not acknowledged")
        else:
            check(io.send(positions, deadline) is True, "reference not acknowledged")
        check(time.monotonic() <= deadline, "late acknowledgement")
        prior, prior_v, last_send = target.copy(), velocity, now
    return obs, q, fresh


def inspect_pair(plan):
    """Check both recorded paths from the chosen proposal, never replay them."""
    summary = plan.summary
    check(
        summary["qualified_preview"] is True and summary.get("withheld") is None,
        "unverified candidate",
    )
    validate_pair(
        summary["screen"],
        summary["rank"],
        summary["previews"],
        region=summary["task"]["region"],
    )
    check(plan.previews.shape == (2, 480, plan.site.n), "missing second preview")
    return [inspect_preview(plan.site, plan.q0, p) for p in plan.previews]


def run(
    io: RobotIO,
    config: dict,
    *,
    text: str,
    command: dict,
    enable_output=False,
    screen="under",
    python=None,
    log=None,
    timeout=900.0,
):
    """One guarded attempt. Read only unless a commissioned driver explicitly opts in."""
    check(type(enable_output) is bool, "enable_output must be boolean")
    ensure_screen(screen)
    site = Site(config, hardware=enable_output)
    if enable_output:
        check(
            all(
                callable(getattr(io, k, None))
                for k in (
                    "read",
                    "permitted",
                    "approve_preview",
                    "send",
                    "hold",
                    "stop",
                )
            ),
            "incomplete driver",
        )
        if hasattr(io, "allow_output"):
            check(io.allow_output is True, "adapter is read-only")
        check(io.permitted() is True, "driver interlock")
    if hasattr(io, "site"):
        check(io.site.cfg == site.cfg, "driver and planner site differ")
    initial, q0 = _read(io, site)
    try:
        plan = Plan(
            site,
            initial.xyz,
            q0,
            frame=initial.frame,
            text=text,
            command=command,
            screen=screen,
            python=python,
            log=log,
            timeout=timeout,
        )
    except NoPlan as blocked:
        return dict(
            summary=blocked.result,
            kit_log=blocked.result.get("kit_log"),
            qualified_preview=False,
            withheld=blocked.result["withheld"],
            output=False,
            held=False,
            verified_grasp=None,
        )
    with plan:
        check(plan.summary["screen"] == screen, "screen mismatch")
        checks = inspect_pair(plan)
        report = dict(
            summary=plan.summary,
            input_frame=initial.frame,
            calibration_id=site.cfg["calibration_id"],
            checks=checks,
            kit_log=str(plan.log),
            qualified_preview=True,
            withheld=None,
            output=False,
            held=False,
            verified_grasp=None,
        )
        if not enable_output:
            return report
        try:
            check(
                io.approve_preview(plan.previews.copy(), site.period) is True,
                "site preflight declined",
            )
            plan.channel.settimeout(site.period)
            final, measured, fresh = _drive(io, plan, initial)
        except BaseException as exc:
            io.stop(str(exc))
            raise
        report.update(output=True, held=True)
        try:
            report["lift"] = plan.step(final.xyz, measured, fresh_cloud=fresh)
        except Exception as exc:
            report["diagnostic_error"] = str(exc)
        return report

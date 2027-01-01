"""Read-only bring-up utilities. Only the observation callback is consulted."""

from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from .bridge import _read
from .configuration import Site, check, site_digest
from .gates import sha


def capture(io, config, directory):
    """Write one snapshot in the frame supplied by the tracker, with an audit record."""
    site = Site(config)
    if hasattr(io, "site"):
        check(io.site.cfg == site.cfg, "reader and capture site differ")
    obs, q = _read(io, site)
    q = site.check_q(q, initial=True)
    cloud = site.cloud(obs.xyz, frame=obs.frame, initial=True)
    report = dict(
        version=427,
        hand=site.hand,
        frame=obs.frame,
        calibration_id=site.cfg["calibration_id"],
        site_sha256=site_digest(site.cfg),
        target_id=obs.target_id,
        cloud_time=obs.cloud_time,
        joint_time=obs.joint_time,
        xyz_sha256=sha(cloud),
        q_sha256=sha(q),
        joint_order=list(site.names),
        raw_points=len(obs.xyz),
        output=False,
        verified_grasp=None,
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "input.npz", xyz=obs.xyz, q=q)
    (directory / "metadata.json").write_text(
        json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def verify_capture(record, site, frame, cloud, q, raw_count):
    """Match capture metadata to the normalized input before starting PhysX."""
    expected = dict(
        version=427,
        hand=site.hand,
        frame=frame,
        calibration_id=site.cfg["calibration_id"],
        site_sha256=site_digest(site.cfg),
        xyz_sha256=sha(cloud),
        q_sha256=sha(q),
        joint_order=list(site.names),
        raw_points=raw_count,
        output=False,
        verified_grasp=None,
    )
    for key, value in expected.items():
        check(
            key in record and type(record[key]) is type(value) and record[key] == value,
            f"capture mismatch for {key}",
        )


def survey(io, config, *, samples=120):
    """Measure idle input timing. No plan, acknowledgement, motor access or writes."""
    check(type(samples) is int and 2 <= samples <= 3600, "invalid survey length")
    site = Site(config)
    if hasattr(io, "site"):
        check(io.site.cfg == site.cfg, "reader and survey site differ")
    before = None
    q_last = None
    start = time.monotonic()
    duration = []
    lag = []
    cloud_age = []
    encoder_age = []
    intervals = []
    peaks = []
    frames = 0
    for t in range(samples):
        target = start + t * site.period
        left = target - time.monotonic()
        if left > 0:
            time.sleep(left)
        when = time.monotonic()
        obs, q = _read(io, site, before)
        site.check_q(q, initial=True)
        if before is None or obs.cloud_time > before.cloud_time:
            if before is not None:
                intervals.append(obs.cloud_time - before.cloud_time)
            site.cloud(obs.xyz, frame=obs.frame)
            frames += 1
        else:
            check(
                np.array_equal(obs.xyz, before.xyz),
                "different frame at unchanged timestamp",
            )
        now = time.monotonic()
        cloud_age.append(now - obs.cloud_time)
        encoder_age.append(now - obs.joint_time)
        lag.append(now - target)
        duration.append(now - when)
        if before is not None:
            peaks.append(float(abs(q - q_last).max()))
        before, q_last = obs, q

    def stats(a):
        if not a:
            return None
        return (np.percentile(a, [50, 95, 100]) * 1000).round(4).tolist()

    return dict(
        samples=samples,
        distinct_clouds=frames,
        frame=before.frame,
        hand=site.hand,
        period_ms=site.period * 1000,
        read_ms_p50_p95_max=stats(duration),
        cloud_interval_ms_p50_p95_max=stats(intervals),
        cloud_age_ms_p50_p95_max=stats(cloud_age),
        encoder_age_ms_p50_p95_max=stats(encoder_age),
        max_joint_change_rad=max(peaks),
        read_deadline_misses=int((np.array(lag) > config["max_lag_s"]).sum()),
        output=False,
        verified_grasp=None,
    )

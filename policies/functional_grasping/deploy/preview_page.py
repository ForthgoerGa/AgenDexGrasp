"""Make a local HTML report from the matching input and a read-only v427 preview."""

import argparse
import json
from pathlib import Path

import numpy as np

from fg427 import Site, example, load_json
from fg427.bridge import inspect_preview
from fg427.checks import read_snapshot, verify_runtime
from fg427.configuration import check, request, vector, site_digest, number
from fg427.gates import ensure_screen, sha, validate_pair


def build_data(folder, snapshot, site_file=None):
    """Only report validated diagnostics. Never emit an actuator stream."""
    verify_runtime()
    report = load_json(folder / "report.json")
    check(
        report["version"] == 427
        and report["output"] is False
        and report["verified_grasp"] is None
        and report["status"] in ("ready", "no_plan"),
        "expected a completed read-only preview",
    )
    ensure_screen(report["screen"])
    hand = report["hand"]
    cfg = load_json(site_file) if site_file else example(hand)
    site = Site(cfg)
    check(
        site.hand == hand
        and site_digest(cfg) == report["site_sha256"]
        and list(site.names) == report["joint_order"]
        and cfg["calibration_id"] == report["calibration_id"]
        and cfg["commissioned"] == report["commissioned"]
        and (site_file is not None or report["frame"] == "world"),
        "site and report differ",
    )
    raw, joint = read_snapshot(snapshot)
    points = site.cloud(raw, frame=report["frame"], initial=True)
    start = site.check_q(joint, initial=True)
    check(
        sha(points) == report["xyz_sha256"] and sha(start) == report["q_sha256"],
        "snapshot and report differ",
    )
    task = report["task"]
    confidence = number(task["confidence"], "direction confidence")
    check(0 <= confidence <= 1, "confidence out of range")
    check(len(points) == report["samples"] == 8192, "wrong normalized sample count")
    req = request(**report["request"])
    check(
        req["command"]["intent"]["region"] == task["region"]
        and req["command"]["mode"] == task["mode"],
        "wrong intent",
    )
    axis = vector(task["frame"], (3, 3), "tool axes")[:, 0]
    check(abs(np.linalg.norm(axis) - 1) < 1e-6, "tool axis length")
    lo, hi = vector(task["interval"], (2,), "interval")
    check(0 <= lo < hi <= 1, "tool region")
    coord = points @ axis
    length = np.ptp(coord)
    check(length > 0 and abs(task["length"] - length) < 1e-6, "tool length")
    ratio = (coord - coord.min()) / length
    inside = (ratio >= lo) & (ratio <= hi)
    active = report["status"] == "ready"
    check(active is report["qualified_preview"], "invalid screen flag")
    data = dict(
        hand=hand,
        active=active,
        reason=report.get("withheld"),
        screen=report["screen"],
        name=report.get("candidate"),
        version=427,
        instruction=req["text"],
        region=task["region"],
        mode=task["mode"],
        confidence=confidence,
        interval=[lo, hi],
        axis=axis.tolist(),
        length_mm=round(1000 * length, 1),
        selected=int(inside.sum()),
        xyz_sha256=report["xyz_sha256"],
        calibrated=bool(cfg["commissioned"]),
        level=report.get("rank", {}).get("level"),
        cloud=np.column_stack(
            ((points.astype(float) * 1000).round(2), inside.astype(int))
        ).tolist(),
    )
    file = folder / "preview.npz"
    if not active:
        check(
            report["withheld"] and not file.exists(),
            "unexpected command data in a rejection",
        )
        return data
    pair = report["previews"]
    rank = report["rank"]
    validate_pair(report["screen"], rank, pair, region=task["region"])
    check(
        confidence >= cfg["min_confidence"]
        and report.get("withheld") is None
        and report["model_masses_kg"] == [0.15, 0.495]
        and report["ticks"] == 480
        and report["rate_hz"] == 120,
        "invalid preview metadata",
    )
    check(file.stat().st_size <= 1024**2, "preview too large")
    with np.load(file, allow_pickle=False) as z:
        check(
            sorted(z.files) == ["heavy_rad", "joint_names", "light_rad"],
            "unexpected preview fields",
        )
        check(tuple(z["joint_names"]) == site.names, "wrong joint order")
        paths = np.stack([z["light_rad"], z["heavy_rad"]])
    check(sha(paths) == report["previews_sha256"], "preview and report differ")
    limits = [inspect_preview(site, start, p) for p in paths]
    for now, old in zip(limits, report["checks"], strict=True):
        check(
            now["driver_order"] == old["driver_order"]
            and now["period_s"] == old["period_s"],
            "driver mismatch",
        )
        for key in ("peak_speed_rad_s", "peak_accel_rad_s2"):
            check(
                np.allclose(now[key], old[key], rtol=1e-9, atol=1e-10),
                "derived checks differ",
            )
    checks = []
    for m, mass in zip(pair, [150, 495]):
        x = m["extra"]
        checks.append(
            dict(
                grams=mass,
                off=x["off"],
                controller=m["onset"],
                assist=[[k, x["onset"][str(k)]] for k in rank["same"]],
                turn=m["turn_deg"],
                drift=m["drift_mm"],
                desk=x["bench"],
                impulse=x["impulse"],
            )
        )
    # A sparse visualization only. The two full paths stay in the input directory.
    milestones = set()
    for event in checks:
        off = event["off"]
        check(type(off) is int and 0 < off < 480, "invalid separation")
        milestones.update((off, event["controller"]))
        for _, delay in event["assist"]:
            check(off + delay < 480, "invalid assistance time")
            milestones.add(off + delay)
    ticks = np.array(sorted(set(range(0, 480, 3)) | milestones | {479}))
    data.update(
        primary=rank["primary"],
        same=rank["same"],
        checks=checks,
        period_s=site.period,
        names=list(site.names),
        drivers=list(site.drivers),
        speed=[[round(v, 3) for v in line["peak_speed_rad_s"]] for line in limits],
        accel=[[round(v, 3) for v in line["peak_accel_rad_s2"]] for line in limits],
        ticks=ticks.tolist(),
        angles=np.rad2deg(paths[:, ticks]).round(2).tolist(),
    )
    return data


def make_page(directory, snapshot, output, site_file=None):
    data = build_data(directory, snapshot, site_file)
    template = (
        Path(__file__).with_name("preview_template.html").read_text(encoding="utf-8")
    )
    text = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    check(template.count("@@DATA@@") == 1, "invalid template")
    with output.open("x", encoding="utf-8") as writer:
        writer.write(template.replace("@@DATA@@", text.replace("<", r"\u003c")))
    return dict(
        output=str(output),
        qualified_preview=data["active"],
        selected_samples=data["selected"],
        hardware_output=False,
        verified_grasp=None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="New or existing CLI preview directory")
    p.add_argument("--input", type=Path, required=True, help="Original input NPZ")
    p.add_argument("--site", type=Path, help="Same site used for the CLI")
    p.add_argument("--out", type=Path, required=True, help="New HTML file")
    a = p.parse_args()
    print(
        json.dumps(make_page(a.directory, a.input, a.out, a.site), ensure_ascii=False)
    )

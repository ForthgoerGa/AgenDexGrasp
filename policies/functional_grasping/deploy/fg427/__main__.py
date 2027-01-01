"""Read-only functional grasp preview. No hardware module is selected by the CLI."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from . import HANDS, Site, Plan, NoPlan, example, load_json, __version__
from .configuration import check, request, site_digest
from .recording import verify_capture
from .bridge import inspect_pair
from .checks import read_snapshot, verify_runtime
from .gates import SCREENS, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("hand", choices=HANDS)
    p.add_argument(
        "--input",
        required=True,
        type=Path,
        help="NPZ with xyz in m and q in rad, model order",
    )
    p.add_argument("--request", required=True, type=Path)
    p.add_argument("--frame", required=True, choices=["camera", "world"])
    p.add_argument("--site", type=Path)
    p.add_argument(
        "--metadata", type=Path, help="Capture metadata to verify before planning"
    )
    p.add_argument("--screen", choices=SCREENS, default="under")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--python", help="Python executable with Isaac Sim 6.0")
    p.add_argument("--timeout", type=float, default=900.0)
    args = p.parse_args()
    if args.check_only and args.out is not None:
        p.error("--check-only does not create an output directory")
    if not args.check_only and args.out is None:
        p.error("supply --out NEW_DIRECTORY or --check-only")
    cfg = load_json(args.site) if args.site else example(args.hand)
    check(cfg["hand"] == args.hand, "hand mismatch")
    if args.frame == "camera":
        check(
            args.site is not None,
            "camera requires explicit --site",
        )
    site = Site(cfg)
    req = request(**load_json(args.request))
    verify_runtime()
    xyz, raw_q = read_snapshot(args.input)
    q = site.check_q(raw_q, initial=True)
    pc = site.cloud(xyz, frame=args.frame, initial=True)
    meta = args.metadata
    if (
        args.input.name == "input.npz"
        and args.input.with_name("metadata.json").exists()
    ):
        original = args.input.with_name("metadata.json")
        check(
            meta is None or meta.resolve() == original.resolve(), "conflicting metadata"
        )
        meta = original
    if meta is not None:
        verify_capture(load_json(meta), site, args.frame, pc, q, len(xyz))
    report = dict(
        hand=site.hand,
        capture_matched=meta is not None,
        site_sha256=site_digest(site.cfg),
        version=427,
        screen=args.screen,
        request=req,
        frame=args.frame,
        calibration_id=cfg["calibration_id"],
        commissioned=cfg["commissioned"],
        joint_order=list(site.names),
        q_sha256=sha(q),
        xyz_sha256=sha(pc),
        samples=len(pc),
        output=False,
        verified_grasp=None,
        qualified_preview=None,
        status="input_checked",
    )
    code = 0
    if not args.check_only:
        dest = args.out.resolve()
        dest.mkdir(parents=True, exist_ok=False)
        try:
            with Plan(
                site,
                xyz,
                q,
                frame=args.frame,
                **req,
                screen=args.screen,
                log=dest / "kit.log",
                python=args.python,
                timeout=args.timeout,
            ) as plan:
                checkdata = inspect_pair(plan)
                report.update(plan.summary, checks=checkdata)
                np.savez_compressed(
                    dest / "preview.npz",
                    light_rad=plan.previews[0],
                    heavy_rad=plan.previews[1],
                    joint_names=site.names,
                )
        except NoPlan as e:
            report.update(e.result)
            report.pop("kit_log", None)
            code = 3
        except (ValueError, RuntimeError, TimeoutError, OSError) as e:
            report.update(status="failed", error=str(e), qualified_preview=False)
            code = 2
        (dest / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("previews", "checks", "task")
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
    return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        print("fg427:", error, file=sys.stderr)
        raise SystemExit(2)

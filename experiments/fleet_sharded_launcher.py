"""Launch shards via a local RPC controller or one supervised SSH command per GPU worker.

With --remote-eval-cmd, run --num-shards locally against a shared RPC router.
For SSH, share checkout and output trees and supply host:gpu slots separated by
spaces, commas or lines. Launches stay attached
until all workers exit. Run --status in another terminal against the shared directory.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sharded as evaluation


def slots(args) -> list[tuple[str, int]]:
    raw = list(args.gpu_slots or [])
    if args.hosts_file:
        raw.extend(line.partition("#")[0] for line in args.hosts_file.read_text().splitlines())
    result = []
    for token in " ".join(raw).replace(",", " ").split():
        match = re.fullmatch(r"((?:[\w.]+[\w.-]*@)?[a-zA-Z0-9][a-zA-Z0-9.-]*):([0-9]+)", token, re.ASCII)
        if not match:
            raise ValueError("expected host:gpu_idx")
        result.append((match[1], int(match[2])))
    unique = {(host.split("@")[-1].lower(), gpu) for host, gpu in result}
    if not result or len(unique) != len(result) or args.workers_per_gpu < 1:
        raise ValueError("provide distinct slots and a positive worker count")
    return result


def _ssh(host, command):
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
            "-o", "SendEnv=-*", "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=15", "--", host, command]


def _worker_command(args, gpu, idx, total):
    tmp = args.out_dir / "runtime" / f"{idx:04d}"
    command = [args.python, "-I", "-B", str(args.repo_dir / "experiments/eval_sharded.py"),
               "--shard-index", str(idx), "--num-shards", str(total), "--out-dir", str(args.out_dir)]
    for name in ("split", "fold", "scope", "limit", "seed", "task", "hand", "engine", "timeout_s",
                 "policy_dir", "policy_python", "workers_per_shard", "clutter_tier", "t5_recipe"):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    for name in ("allow_sealed_test", "redact", "resume"):
        if getattr(args, name):
            command.append("--" + name.replace("_", "-"))
    env = dict(CUDA_VISIBLE_DEVICES=gpu, DG_ISAAC_ACTIVE_GPU=gpu, TMPDIR=tmp, TMP=tmp, TEMP=tmp,
               XDG_DATA_HOME=tmp / "data", XDG_CONFIG_HOME=tmp / "config",
               OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1)
    for key in ("AG_XHAND_V1_ROOT", "AG_XHAND_V1_URDF_ROOT", "AG_ASSET_ALLOWED_ROOT", "AG_ROBOTS_ROOT",
                "DEXGRASP_KIT", "ISAAC_SIM_ROOT"):
        if key in os.environ:
            env[key] = os.environ[key]
    port_base = getattr(args, "cache_port_base", None)
    if port_base is not None and not 1 <= port_base <= 65536 - total:
        raise ValueError("invalid cache port range")
    worker_key = str(port_base + idx) if port_base is not None else f"{args.split}-{idx}"
    return " && ".join([
        "set -eu", "umask 077", "root=" + shlex.quote(str(tmp)),
        'while [ ! -d "$root" ]; do root=$(dirname "$root"); done',
        'fs=$(findmnt -n -o FSTYPE -T "$root")', '[ -n "$fs" ] && [ "$fs" != overlay ]',
        shlex.join(["mkdir", "-p", str(tmp)]),
        'uid="$(id -u)"', 'tmp=' + shlex.quote(str(tmp)),
        'base=/var/tmp',
        'case "$(findmnt -n -o FSTYPE -T "$base" || true)" in overlay|"") base="$tmp" ;; esac',
        'root="$base/dg-gpu-cache-${uid}"',
        'if [ ! -L "$root" ] && mkdir -p "$root" && [ ! -L "$root" ] && [ -d "$root" ] && [ -O "$root" ]; '
        'then chmod 700 "$root"; else root="$(mktemp -d "$base/dg-gpu-cache-${uid}.XXXXXX")"; fi',
        f'cache="$root/gpu-{gpu}/w-{worker_key}"',
        'mkdir -p "$cache/kit" "$cache/cuda" "$cache/xdg"',
        'export OMNI_KIT_CACHE_ROOT="$cache/kit" CUDA_CACHE_PATH="$cache/cuda" XDG_CACHE_HOME="$cache/xdg"',
        "cd " + shlex.quote(str(tmp)),
        "exec " + shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *command]),
    ])


def build_plan(args) -> list[dict]:
    devices = slots(args)
    if args.probe_multiworker:
        if args.workers_per_gpu not in (2, 3) or args.engine != "isaac" or args.split != "train":
            raise ValueError("probe requires two or three Isaac workers on train")
        devices = devices[:1]
        args.limit = 2 * args.workers_per_gpu
        args.out_dir = args.out_dir / f"probe-{time.time_ns()}"
    if args.engine == "isaac" and not args.policy_python:
        if not args.dry_run:
            raise ValueError("Isaac requires --policy-python")
        args.policy_python = "python3"
    if not args.repo_dir.is_absolute() or (args.policy_dir and not args.policy_dir.is_absolute()):
        raise ValueError("checkout and policy paths must be absolute on all hosts")
    plan = []
    total = len(devices) * args.workers_per_gpu
    for host, gpu in devices:
        for worker in range(args.workers_per_gpu):
            idx = len(plan)
            command = _worker_command(args, gpu, idx, total)
            plan.append(dict(host=host, gpu=gpu, worker=worker, shard_index=idx, num_shards=total,
                             command=_ssh(host, command)))
    return plan


def status(out: Path) -> dict:
    plan = json.loads((out / "plan.json").read_text())
    n, total = plan["expected_total"], plan["total_shards"]
    workers = []
    for idx in range(total):
        path = out / "shards" / f"shard_{idx:04d}.jsonl"
        done, active = 0, False
        if path.exists():
            with path.open("rb") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    fcntl.flock(stream, fcntl.LOCK_UN)
                except BlockingIOError:
                    active = True
                done = sum(line.endswith(b"\n") for line in stream)
        workers.append(dict(shard_index=idx, active=active, completed=done, expected=len(range(idx, n, total)),
                            updated_at=path.stat().st_mtime if path.exists() else None))
    return dict(expected=n, completed=sum(w["completed"] for w in workers), workers=workers)


def _probe_memory(worker) -> int:
    command = ["nvidia-smi", "-i", str(worker["gpu"]), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(_ssh(worker["host"], shlex.join(command)), timeout=25, text=True).strip())


def launch(args, plan):
    probe = args.probe_multiworker
    if probe:
        peak = initial = _probe_memory(plan[0])
    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        jobs = [pool.submit(subprocess.call, w["command"]) for w in plan]
        if probe:
            while any(not job.done() for job in jobs):
                time.sleep(2)
                peak = max(peak, _probe_memory(plan[0]))
        failed = [idx for idx, job in enumerate(jobs) if job.result()]
    if failed:
        raise RuntimeError(f"failed shards {failed}")
    if probe:
        result = evaluation.merge_shards(args.out_dir)
        print(json.dumps(dict(out_dir=str(args.out_dir), initial_mib=initial, peak_mib=peak,
                              workers=len(plan), episodes_per_hour=result["episodes_per_hour"],
                              status_counts=result["status_counts"])))
        if result["completed"] != args.limit:
            raise RuntimeError("probe did not complete every Isaac episode")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    evaluation.add_options(parser)
    parser.set_defaults(engine="isaac")
    parser.add_argument("--num-shards", type=int, help="parallel controller shards for RPC")
    parser.add_argument("--hosts-file", type=Path)
    parser.add_argument("--gpu-slots", nargs="+")
    parser.add_argument("--workers-per-gpu", type=int, default=3)
    parser.add_argument("--cache-port-base", type=int, help="Use the persistent port base plus shard index as cache key")
    parser.add_argument("--shared-tmp-root", type=Path, default=Path("/mnt/shared/dg_sharded_eval"))
    parser.add_argument("--repo-dir", type=Path, default=evaluation.cap.ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe-multiworker", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    evaluation.guard(args)
    args.out_dir = args.out_dir or args.shared_tmp_root / "run"
    if args.status:
        print(json.dumps(status(args.out_dir)))
        return
    if args.merge:
        command = [sys.executable, "-I", "-B", evaluation.__file__, "--merge-shards", str(args.out_dir)]
        if args.baseline_report:
            command.extend(["--baseline-report", str(args.baseline_report)])
        if args.dry_run:
            print(json.dumps(command))
        else:
            subprocess.run(command, check=True)
        return
    if args.remote_eval_cmd:
        if args.gpu_slots or args.hosts_file or args.probe_multiworker:
            parser.error("RPC routing uses --num-shards without direct GPU slots or probes")
        args.num_shards = 1 if args.num_shards is None else args.num_shards
        evaluation.partition_shard([], 0, args.num_shards)
        args.shard_index, args.parallel_shards = 0, True
        if args.dry_run:
            print(json.dumps(dict(out_dir=str(args.out_dir), num_shards=args.num_shards,
                                  workers_per_shard=args.workers_per_shard, mode="rpc")))
        else:
            evaluation.run(args)
        return
    if args.num_shards is not None:
        parser.error("direct shard count comes from GPU slots and --workers-per-gpu")
    root = args.shared_tmp_root
    if (not root.is_absolute() or root == Path("/") or ".." in root.parts or ".." in args.out_dir.parts
            or not args.out_dir.is_relative_to(root) or not args.out_dir.resolve().is_relative_to(root.resolve())):
        parser.error("use an absolute shared root and an output directory within it")
    evaluation.cap.canonical_id(args.hand)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(dict(out_dir=str(args.out_dir), num_shards=len(plan), workers=plan), indent=2))
    else:
        launch(args, plan)


if __name__ == "__main__":
    main()

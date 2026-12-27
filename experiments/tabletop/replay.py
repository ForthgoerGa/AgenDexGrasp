"""Compare synchronized G0/G1 tabletop traces in an inspection video."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from dg_contracts import Pose7D
from PIL import Image, ImageDraw, ImageFont

from capture import DepthScene, SimStateSnapshot
from preview import render, unit
from identity import validate_preview_record
from scene import build_scene
from tabletop_spec import HANDS, SPEC

WIDTH, HEIGHT = 480, 360
TASKS = ("T3", "T5", "T6")
STRIDE = 6


def panel(source, row, dest):
    scene = build_scene(
        row["hand"],
        row["sample"],
        clutter_mode=row.get("clutter_mode", "locked"),
        clutter_seed=row.get("clutter_seed"),
    )
    validate_preview_record(scene, row)
    if (scene.task_id.value != row["task"] or row["split"] != scene.split_name
            or row["track"] not in ("G0", "G1") or row["sample"] not in SPEC["samples"][row["task"]]
            or scene.hz != row["hz"] or row["engine"] != "isaac"
            or list(scene.embodiment_urdf_sha256s) != row["urdf_sha256s"]):
        raise ValueError("trace does not match the tabletop scene")
    with np.load(source / row["case"] / "trace.npz", allow_pickle=False) as trace:
        q, objects = trace["q"], trace["objects"]
    if "environment_id" in row and hashlib.sha256(q.tobytes()).hexdigest() != row.get("joints_sha256"):
        raise ValueError("joint trajectory changed")
    if (len(q) != len(objects) or len(q) != row["steps"] + 1
            or hashlib.sha256(objects.tobytes()).hexdigest() != row["sha256"]
            or not np.isfinite(q).all() or not np.isfinite(objects).all()):
        raise ValueError("invalid tabletop trace")
    index = TASKS.index(row["task"])
    at = np.array(((.46, 0., .10), (.435, -.055, .15), (.39, 0., .135))[index])
    theta = np.deg2rad((-25, 12, 14)[index])
    eye = at + (1.48, 1.12, 1.15)[index] * unit(np.array([np.cos(theta), np.sin(theta), .68]))
    path = dest / row["case"]
    path.mkdir()
    ticks = list(range(0, len(q) - 1, STRIDE)) + [len(q) - 1]
    for tick in ticks:
        joints = tuple(tuple(a[:len(e.joint_names)]) for a, e in zip(q[tick], scene.embodiments, strict=True))
        poses = tuple(Pose7D.from_sequence(p) for p in objects[tick])
        snapshot = SimStateSnapshot(tick, tick / scene.hz, joints, (), (), poses, (), ())
        picture = render(DepthScene(scene, snapshot), eye, at, WIDTH, HEIGHT)
        picture.save(path / f"{tick}.png", compress_level=1)
    return ticks


def main():
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    results = json.loads((args.run / "results.json").read_text())
    cases = [f"{task}-{args.seed}-{hand}" for hand in HANDS for task in TASKS]
    rows = [r for r in results if r["case"] in cases]
    if any(r["case"] != f'{r["task"]}-{args.seed}-{r["hand"]}' or r["seed"] != args.seed for r in rows):
        raise ValueError("mislabeled tabletop replay case")
    if sorted(r["case"] for r in rows) != sorted(cases) or len({r["track"] for r in rows}) != 1:
        raise ValueError("expected both hands on T3, T5, T6 with the same track")
    rows.sort(key=lambda r: cases.index(r["case"]))
    for a, b in zip(rows[:3], rows[3:], strict=True):
        if a["sample"] != b["sample"]:
            raise ValueError("cross-hand samples differ")
    font = ImageFont.load_default(size=16)
    with TemporaryDirectory() as folder:
        dest = Path(folder)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(panel, args.run, row, dest) for row in rows]
            timelines = [job.result() for job in jobs]
        frames = max(map(len, timelines))
        writer = imageio_ffmpeg.write_frames(
            str(args.out), (WIDTH * 3, HEIGHT * 2), fps=SPEC["control_hz"] / STRIDE, codec="libx264",
            macro_block_size=1, output_params=["-crf", "17", "-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            for index in range(frames):
                grid = Image.new("RGB", (WIDTH * 3, HEIGHT * 2))
                for j, (row, ticks) in enumerate(zip(rows, timelines, strict=True)):
                    tick = ticks[min(index, len(ticks) - 1)]
                    with Image.open(dest / row["case"] / f"{tick}.png") as tile:
                        grid.paste(tile, (j % 3 * WIDTH, j // 3 * HEIGHT))
                    draw = ImageDraw.Draw(grid)
                    x, y = j % 3 * WIDTH + 11, (j // 3 + 1) * HEIGHT - 35
                    name = ("XHand", "Shadow")[j // 3]
                    label = f'{row["task"]}   {row["sample"]}    /    {name}    /    {row["track"]}    {tick/row["hz"]:.2f} s'
                    draw.rounded_rectangle((x, y, x + 18 + draw.textlength(label, font), y + 26), 4, fill="#23383F")
                    draw.text((x + 9, y + 3), label, font=font, fill="#EFF8F9")
                    if tick == ticks[-1]:
                        status = "PASS" if row["success"] else "FAIL"
                        color = "#136A5A" if row["success"] else "#9F4528"
                        x = (j % 3 + 1) * WIDTH - 75
                        draw.rounded_rectangle((x, y, x + 62, y + 26), 4, fill=color)
                        draw.text((x + 12, y + 3), status, font=font, fill="white")
                for _ in range(1 + 10 * (index == 0) + 30 * (index == frames - 1)):
                    writer.send(grid.tobytes())
        finally:
            writer.close()


if __name__ == "__main__":
    main()

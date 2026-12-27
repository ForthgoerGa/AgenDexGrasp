"""Render a reference grid from settled simulator states for human inspection."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from capture import DepthScene, settled_snapshot
from scene import build_scene


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def render(depth_scene, eye, at, width, height):
    """Trace all visual surfaces. The independent PC0 pipeline still masks robot hits."""
    forward = unit(at - eye)
    right = unit(np.cross(forward, [0., 0., 1.]))
    down = np.cross(forward, right)
    y, x = np.indices((height, width))
    focal = 1.52 * height
    dirs = unit(forward + (x[..., None] + 0.5 - width / 2) * right / focal
                + (y[..., None] + 0.5 - height / 2) * down / focal)
    dirs = dirs.reshape(-1, 3).astype("f")
    origins = np.broadcast_to(eye, dirs.shape).astype("f")
    hit = depth_scene.scene.run(origins, dirs, query="INTERSECT", output=1)
    mask = hit["geomID"] >= 0
    points = origins[mask] + dirs[mask] * hit["tfar"][mask, None]
    view = -dirs[mask]
    normals = unit(hit["Ng"][mask])
    normals[(normals * view).sum(1) < 0] *= -1
    colors = np.array(depth_scene.palette)[hit["geomID"][mask]] / 255.
    sun = unit(np.array([0.3, -0.55, 1.]))
    light = np.maximum(normals @ sun, 0.)
    cast = np.zeros(len(points))
    rng = np.random.default_rng(42)
    for _ in range(5):
        rays = rng.uniform(-.115, .115, size=points.shape).astype("f")
        rays += sun
        blocked = depth_scene.scene.run((points + normals * 0.00015).astype("f"), rays)
        cast += (blocked >= 0) * 0.2
    spec = np.clip((normals * unit(view + sun)).sum(1), 0, 1) ** 38
    rgb = colors * (0.74 + 0.12 * normals[:, 2] + 0.36 * light * (1. - cast))[:, None]
    rgb += (0.15 * spec * (1. - cast))[:, None]
    pixels = np.tile([211, 220, 222], (width * height, 1)).astype("uint8")
    pixels[mask] = np.clip(rgb * 255, 0, 255).astype("uint8")
    return Image.fromarray(pixels.reshape(height, width, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    width, height = 480, 360
    sheet = Image.new("RGB", (4 * width, 3 * height), "white")
    font = ImageFont.load_default(size=15)
    cases = ("clutter12", "multi2", "multi4", "multi6", "carrier", "handle_free")
    for j, sample in enumerate(cases):
        for i, hand in enumerate(("xhand", "shadow")):
            spec = build_scene(hand, sample)
            ds = DepthScene(spec, settled_snapshot(spec))
            theta = np.deg2rad((-25, 12, 35, -10, 14, -12)[j])
            at = np.array((.46, 0., .10) if j == 0 else (.435, -.055, .15) if j < 4 else (.39, 0., .135))
            distance = (1.48, 1.12, 1.12, 1.12, 1.15, 1.15)[j]
            eye = at + distance * unit(np.array([np.cos(theta), np.sin(theta), .68]))
            image = render(ds, eye, at, width * 2, height * 2).resize((width, height), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(image)
            label = f"{spec.task_id.value}   {sample}    /    {('XHand', 'Shadow')[i]}"
            draw.rounded_rectangle((10, height-34, 29+draw.textlength(label,font), height-9), 4, fill="#23383F")
            draw.text((19, height-31), label, font=font, fill="#EFF8F9")
            sheet.paste(image, ((j % 2 * 2 + i) * width, j // 2 * height))
    sheet.save(args.out)


if __name__ == "__main__":
    main()

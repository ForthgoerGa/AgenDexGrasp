"""Loopback Viser replay of the frozen policy on a user-supplied object."""

import argparse
import io
import threading
import time
from functools import lru_cache

import numpy as np
import trimesh as tm
import viser
from scipy.spatial.transform import Rotation

from cloud_grasp.clouds import bench, world_object
from simulation import rigs

from .candidate4 import PROFILES
from .episode import run
from .evaluate import indices, load_object
from .scene import HZ, SCENES, deck, environment, sample_layout


def visuals(hand):
    for j, name in enumerate(rigs.chain("xArm7")[0]):
        yield (
            ("base" if j == 0 else f"arm{j - 1}"),
            rigs.visual("xArm7", name),
            (208, 224, 238),
        )
    mount = rigs.visual("XHand", "xhand_xarm_90_degree_mount")
    transform = rigs.origin(rigs.joint("XHand", "xhand_xarm_mount_base_joint"))
    yield "arm6", mount.copy().apply_transform(transform), (239, 180, 95)
    if hand != "XHand":
        length = rigs.palm_offset(hand)[2, 3]
        yield (
            "socket",
            tm.creation.cylinder(0.019, length).apply_translation([0, 0, length / 2]),
            (239, 180, 95),
        )
    for j, name in enumerate(rigs.open_hand(hand)[0]):
        mesh = rigs.visual(hand, name)
        if mesh is not None:
            yield f"digit{j}", mesh, (46, 208, 175)


@lru_cache(3)
def meshes(hand):
    result = []
    for body, mesh, color in visuals(hand):
        if mesh is None:
            continue
        mesh = mesh.copy()
        mesh.merge_vertices()
        if len(mesh.faces) > 4200:
            mesh = mesh.simplify_quadric_decimation(face_count=4200)
        result.append((body, mesh, color))
    return result


@lru_cache(6)
def replay(hand, kind, index, path, seed):
    obj = load_object(path, index)
    layout = sample_layout(seed)
    names = ["target"] + [name for name, _, _ in meshes(hand)]
    ids = []
    frames = []

    def record(scene):
        if not ids:
            ids.extend(scene.m.body(name).id for name in names)
        frames.append(np.column_stack((scene.d.xpos[ids], scene.d.xquat[ids])))

    result = run(hand, kind, obj, layout, record)
    return result, np.stack(frames), obj["cloud"], environment(kind, layout)


def connect(client, paths, initial, stopped):
    gui, sc = client.gui, client.scene
    gui.add_markdown("### Dynamic grasping / xArm7 · candidate4")
    hand = gui.add_dropdown("Right hand", tuple(PROFILES))
    kind = gui.add_dropdown("Scene", SCENES)
    item = gui.add_dropdown("Object ID", tuple(map(str, paths)))
    seed = gui.add_number("Scene seed", initial_value=initial, min=0, step=1)
    change = gui.add_button("Resample scene parameters")
    mode = gui.add_dropdown(
        "Display", ("Robot + clouds", "Clouds only", "Object cloud", "Environment cloud", "Support model")
    )
    play = gui.add_checkbox("Loop", True)
    frame = gui.add_slider("Frame at 120 Hz", min=0, max=480, step=1, initial_value=0)
    download = gui.add_button("Download frame clouds (NPZ)")
    info = gui.add_markdown("Computing trajectory...")
    gui.add_markdown("Orange points show the object and blue points show the support. The clouds exclude the table and robot.")
    client.camera.up_direction = (0, 0, 1)
    client.camera.position = (1.68, -1.27, 1.08)
    client.camera.look_at = (0.32, 0, 0.27)
    client.camera.fov = np.deg2rad(40)
    lock = threading.Lock()
    nodes = []
    active = None
    last = -1

    @change.on_click
    def reroll(_):
        seed.value = int(seed.value) + 1

    def key():
        index = int(item.value)
        return hand.value, kind.value, index, paths[index], int(seed.value)

    @download.on_click
    def export(_):
        with lock:
            if active != key() or last < 0:
                return
            _result, poses, local, env = replay(*active)
            p = poses[last, 0]
            points = world_object(
                local, Rotation.from_quat(np.roll(p[3:], -1)).as_matrix(), p[:3]
            )
            buf = io.BytesIO()
            np.savez_compressed(buf, object_xyz=points, environment_xyz=env)
            client.send_file_download(
                f"{active[0]}_{active[1]}_{active[2]}_{active[4]}_{last}.npz",
                buf.getvalue(),
                save_immediately=True,
            )

    def animate():
        nonlocal active, last
        style = None
        while not stopped.wait(0.032):
            selected = key()
            view = mode.value
            if selected != active or view != style:
                info.content = "Computing trajectory..."
                download.disabled = True
                try:
                    result, poses, local, env = replay(*selected)
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    AssertionError,
                ) as exc:
                    info.content = f"Simulation failed {type(exc).__name__}"
                    while selected == key() and not stopped.wait(0.25):
                        pass
                    continue
                if stopped.is_set() or selected != key():
                    continue
                h, k, _i, _, sd = selected
                g = sample_layout(sd)
                with lock, client.atomic():
                    for node in nodes:
                        node.remove()
                    nodes.clear()
                    moving = []
                    if view != "Environment cloud":
                        target = sc.add_point_cloud(
                            "/object",
                            local,
                            (255, 150, 41),
                            point_size=0.0025,
                            precision="float32",
                        )
                        moving.append((target, 0))
                        nodes.append(target)
                    if view in ("Robot + clouds", "Support model"):
                        for j, (_, mesh, color) in enumerate(meshes(h), 1):
                            link = sc.add_mesh_simple(
                                f"/robot/{j}",
                                mesh.vertices,
                                mesh.faces,
                                color=color,
                                side="double",
                            )
                            moving.append((link, j))
                            nodes.append(link)
                    if view == "Support model":
                        for name, mesh, color in [
                            ("table", bench("Table")[0], (81, 103, 127)),
                            ("support", deck(k, g), (79, 146, 186)),
                        ]:
                            nodes.append(
                                sc.add_mesh_simple(
                                    "/" + name,
                                    mesh.vertices,
                                    mesh.faces,
                                    color=color,
                                    side="double",
                                )
                            )
                    elif view != "Object cloud":
                        nodes.append(
                            sc.add_point_cloud(
                                "/support",
                                env,
                                (97, 178, 239),
                                point_size=0.003,
                                precision="float32",
                            )
                        )
                    if selected != active:
                        frame.value = 0
                    frame.max = len(poses) - 1
                    active, style, last = selected, view, -1
                    status = (
                        "Wait timed out"
                        if result.timeout
                        else "Success"
                        if result.success
                        else "Failed"
                    )
                    description = (
                        f"{g.speed:.3f} m/s · {100 * g.width:.0f} × {200 * g.half:.0f} cm"
                        if k == "belt"
                        else f"Diameter {200 * g.radius:.0f} cm · Depth {100 * g.depth:.1f} cm"
                    )
                    info.content = f"**{status}** Wait {result.wait_frames / HZ:.2f} s Continuous lift with contact {result.longest_hold} frames  \n{description}"
                    download.disabled = False
                stamp = time.monotonic()
                remainder = 0.0
            with lock, client.atomic():
                now = time.monotonic()
                t = min(int(frame.value), len(poses) - 1)
                if play.value and t == last:
                    remainder += (now - stamp) * HZ
                    t = (t + int(remainder)) % len(poses)
                    remainder %= 1
                    frame.value = t
                stamp = now
                if t != last:
                    for node, j in moving:
                        node.position = poses[t, j, :3]
                        node.wxyz = poses[t, j, 3:]
                    last = t

    threading.Thread(target=animate, daemon=True).start()


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--object", type=Path)
    src.add_argument("--bank", type=Path)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--seed", type=int, default=1219)
    parser.add_argument("--port", type=int, default=8367)
    args = parser.parse_args()
    if bool(args.bank) != bool(args.ids) or bool(args.object) != (
        args.index is not None
    ):
        parser.error("Use --object with --index or --bank with --ids")
    paths = (
        {i: args.bank / f"{i}.npz" for i in indices(args.ids)}
        if args.bank
        else {args.index: args.object}
    )
    server = viser.ViserServer(
        host="127.0.0.1", port=args.port, label="Dynamic grasping · xArm7"
    )
    server.gui.configure_theme(
        dark_mode=True, brand_color=(49, 203, 175), show_share_button=False
    )
    server.scene.set_up_direction("+z")
    server.scene.configure_environment_map("studio", environment_intensity=0.6)
    server.scene.configure_default_lights(enabled=True, cast_shadow=True)
    sessions = {}

    @server.on_client_connect
    def start(client):
        stopped = sessions[client.client_id] = threading.Event()
        connect(client, paths, args.seed, stopped)

    @server.on_client_disconnect
    def stop(client):
        stopped = sessions.pop(client.client_id, None)
        if stopped:
            stopped.set()

    server.sleep_forever()


if __name__ == "__main__":
    main()

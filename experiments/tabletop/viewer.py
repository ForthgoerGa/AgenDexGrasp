"""Inspect tabletop geometry and an isolated single-view PC0 observation."""

import io
import json
import os
import secrets
import threading

import numpy as np
import viser
from scipy.spatial.transform import Rotation

from capture import (
    COUNT,
    FOV_Y,
    HEIGHT,
    WIDTH,
    K,
    TabletopProjector,
    build_scene,
    hands,
    objects,
    settled_snapshot,
)
from scene import PALMS
from layouts import MULTI
from tabletop_spec import ENVIRONMENT_ID, ENVIRONMENT_SHA256, PC0, SPEC, SURFACE

SURFACE_Z = SPEC["work_surface_z_m"]
FLOOR_X, FLOOR_Y, FLOOR_Z = SPEC["physics"]["floor_center_m"]
BANDS = PC0["tilt_deg_height_m"]
HEIGHT_MIN_CM = 100 * min(height[0] for _, height in BANDS)
HEIGHT_MAX_CM = 100 * max(height[1] for _, height in BANDS)
TILT_LABEL = ", ".join(f"{lo:g} to {hi:g}°" for (lo, hi), _ in BANDS)

SAMPLES = {
    "T3 · 12 objects in clutter": "clutter12",
    "T3 · 20 objects in clutter": "clutter20",
    **{f"T5 · One hand, {n} objects": k for k, n in MULTI.items()},
    "T6A · Two hands, with handles": "carrier",
    "T6B · Two hands, no handles": "handle_free",
    **{"T1 · " + k: v for k, v in objects.items()},
}
PORT = int(os.getenv("VISER_PORT", "8128"))
server = viser.ViserServer(host="127.0.0.1", port=PORT, label="AgenDexGrasp · PC0")
assert server.get_port() == PORT
server.gui.configure_theme(
    dark_mode=True,
    control_width="medium",
    brand_color=(40, 186, 167),
    show_logo=False,
    show_share_button=False,
)
server.gui.main_panel.dock_right()
server.scene.set_up_direction("+z")
server.scene.set_background_image(
    np.tile(
        np.linspace([200, 210, 213], [241, 243, 241], 256, dtype=np.uint8)[:, None, :],
        (1, 8, 1),
    ),
    format="png",
)
server.scene.configure_environment_map("studio", environment_intensity=0.49)
server.scene.configure_default_lights(enabled=True, cast_shadow=True)
OVERVIEW = ((1.47, -0.83, 0.92), (0.36, 0, 0.16))
server.initial_camera.position, server.initial_camera.look_at = OVERVIEW
server.initial_camera.up_direction = (0.0, 0.0, 1.0)
server.initial_camera.fov = np.deg2rad(42.0)
CHOICES = ("Follow policy",) + tuple(f"C{i + 1:02}" for i in range(COUNT))


def overlay(values, domain):
    stops = np.array(
        [
            [39, 116, 181],
            [36, 210, 197],
            [243, 208, 92],
            [251, 108, 68],
            [144, 215, 239],
        ]
    )
    xp = np.linspace(*domain, len(stops))
    return np.stack([np.interp(values, xp, s) for s in stops.T], axis=-1).astype(
        "uint8"
    )


def f3(x):
    return ", ".join(f"{v:.3f}" for v in x)


@server.on_client_connect
def connect(client):
    scene = client.scene
    gui = client.gui
    lock = threading.RLock()
    gui.add_markdown("### Initial point clouds · PC0")
    hand = gui.add_dropdown("Right hand", tuple(hands))
    sample = gui.add_dropdown("Scene", tuple(SAMPLES))
    mode = gui.add_dropdown(
        "Display", ("Scene only", "Clouds only", "Target only", "Environment only", "Scene + clouds")
    )
    view = gui.add_button_group("View", ("Overview", "Table", "Top", "Palm", "Camera"))
    result = gui.add_markdown("Generating single-view point clouds...")
    pick = gui.add_dropdown("Inspect camera", CHOICES)
    resample = gui.add_button("New episode and camera poses")
    preview = gui.add_image(np.zeros((HEIGHT, WIDTH, 3), np.uint8), format="png")
    shading = gui.add_dropdown("Image", ("Target and environment", "Single-view depth", "Visible surfaces"))
    showcams = gui.add_checkbox("Show cameras and IDs", True)
    gui.add_markdown("**Far side** C01 to C06 **-Y side** C07 to C09 **+Y side** C10 to C12")
    with gui.add_folder("Camera settings and replay", expand_by_default=False):
        seed = gui.add_number(
            "Episode seed", secrets.randbits(31), min=0, max=2147483647, step=1
        )
        camera_text = gui.add_markdown("")
        gui.add_markdown(
            f"**Pinhole camera** {WIDTH} × {HEIGHT}, vertical field of view {np.rad2deg(FOV_Y):.0f}°  \n"
            "World +Z points up. Camera +X points right, +Y down and +Z forward. "
            f"Cameras sit {HEIGHT_MIN_CM:g} to {HEIGHT_MAX_CM:g} cm above the table. "
            f"Tilt angles run down from horizontal, with {COUNT // len(BANDS)} cameras per band ({TILT_LABEL}). "
            "Depth uses the nearest visible surface. The filter removes robot and below-table points but preserves occlusion."
        )
    with gui.add_folder("Point clouds and export", expand_by_default=False):
        color = gui.add_dropdown(
            "Color by", ("Target and environment", "Height", "Depth", "Surface color", "Single color")
        )
        size = gui.add_slider("Point diameter (mm)", 1.0, 10.0, 0.5, 2.5)
        axes = gui.add_checkbox("World, palm and camera axes", False)
        save = gui.add_button("Download inspected view (NPZ)")
        gui.add_markdown(
            "At reset, the policy receives separate target and environment XYZ arrays. The environment includes the table and all other objects. The NPZ contains both clouds, pixel indices, filtered depth, intrinsics and extrinsics."
        )
    with gui.add_folder("Workbench, joints and objects", expand_by_default=False):
        export = gui.add_button("Download scene and cameras (JSON)")
        details = gui.add_markdown("")
    gui.add_markdown(
        "Green marks the policy camera. Orange marks the inspection camera. Changing the inspection camera leaves the policy input unchanged."
    )
    root = scene.add_frame("/scene", show_axes=False)
    scene.add_grid(
        "/scene/floor",
        width=6,
        height=6,
        cell_size=0.1,
        section_size=0.5,
        cell_color=(87, 105, 120),
        section_color=(106, 128, 148),
        plane_opacity=0.55,
        plane_color=(69, 88, 105),
        position=(FLOOR_X, FLOOR_Y, FLOOR_Z + SPEC["physics"]["floor_size_m"][2] / 2),
        fade_distance=3.7,
    )
    origin = scene.add_frame(
        "/world", axes_length=0.16, axes_radius=0.003, visible=False
    )
    cameras = scene.add_frame("/cameras", show_axes=False)
    state = {"view": "Overview", "nodes": [], "draw": [], "cloud": None, "palm": None}

    def focus():
        v = state["view"]
        cc = state["capture"].camera
        if v == "Camera":
            eye = cc.pose[:3, 3]
            at = eye + cc.pose[:3, 2]
            up = -cc.pose[:3, 1]
            fov = FOV_Y
        else:
            eye, at = {
                "Overview": OVERVIEW,
                "Table": ((1.36, -1.84, 1.15), (0.36, 0, 0.14)),
                "Palm": ((0.37, -1.24, 0.32), (0.30, -0.13, 0.24)),
                "Top": ((0.50, -0.001, 4.65), (0.50, 0, SURFACE_Z))
                if showcams.value
                else ((0.36, -0.001, 2.10), (0.36, 0, SURFACE_Z)),
            }[v]
            up = (0, 1, 0) if v == "Top" else (0, 0, 1)
            fov = np.deg2rad(25.0 if v == "Top" and showcams.value else 42.0)
        client.camera.up_direction = up
        client.camera.position = eye
        client.camera.look_at = at
        client.camera.fov = fov

    def display(event=None):
        with lock, client.atomic():
            if "capture" not in state:
                return
            cap = state["capture"]
            c = cap.camera
            if (
                event is not None
                and event.target is showcams
                and state["view"] == "Top"
            ):
                focus()
            root.visible = mode.value in ("Scene + clouds", "Scene only")
            cameras.visible = showcams.value and state["view"] not in ("Camera", "Palm")
            origin.visible = axes.value
            state["palm"].visible = axes.value
            for node in state["cam_axes"]:
                node.visible = axes.value
            indices = cap.pixel_ids
            d = cap.depth.ravel()[indices]
            depth_rgb = overlay(d, (max(0, d.min() - 0.01), d.max() + 0.01))
            height = np.clip((cap.xyz[:, 2:3] - SURFACE_Z) / 0.15, 0.0, 1.0)
            split_rgb = np.where(
                cap.is_target[:, None],
                [255, 98, 31] + height * [0, 100, 40],
                [49, 118, 182] + height * [60, 110, 52],
            ).astype(np.uint8)
            selected = np.ones(len(indices), dtype=bool)
            if mode.value == "Target only":
                selected = cap.is_target
            elif mode.value == "Environment only":
                selected = ~cap.is_target
            palette = {
                "Target and environment": split_rgb,
                "Height": overlay(cap.xyz[:, 2] - SURFACE_Z, (0.0, 0.24)),
                "Depth": depth_rgb,
                "Surface color": cap.rgb.reshape(-1, 3)[indices],
                "Single color": np.broadcast_to(
                    np.array([59, 225, 208], np.uint8), cap.xyz.shape
                ),
            }
            preview_key = {
                "Target and environment": "Target and environment",
                "Single-view depth": "Depth",
                "Visible surfaces": "Surface color",
            }[shading.value]
            image = np.full((HEIGHT * WIDTH, 3), [21, 32, 45], np.uint8)
            image[indices[selected]] = palette[preview_key][selected]
            preview.image = image.reshape(HEIGHT, WIDTH, 3)
            if state["cloud"] is not None:
                state["cloud"].remove()
                state["cloud"] = None
            if selected.any() and mode.value != "Scene only":
                state["cloud"] = scene.add_point_cloud(
                    "/cloud",
                    cap.xyz[selected],
                    palette[color.value][selected],
                    point_size=size.value * 0.001,
                    point_shape="circle",
                    point_shading="flat",
                    precision="float32",
                )
            p = state["projector"]
            sensor = state["obs"].sensors[0]
            nt = int(cap.is_target.sum())
            result.content = (
                f"**Policy {sensor.camera_id}** Target {len(sensor.target_xyz_f32le) // 12:,} Environment {len(sensor.environment_xyz_f32le) // 12:,} points  \n"
                f"**Inspection {c.name}** Target {nt:,} Environment {len(indices) - nt:,} points  \n"
                f"Tilt {c.tilt_deg:.1f}° · Height {c.pose[2, 3] * 100:.0f} cm  \n"
                "Orange marks the target and blue marks the environment by default."
            )
            T = c.pose
            angles = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
            camera_text.content = (
                f"**{c.name}** Depth {d.min():.2f} to {d.max():.2f} m  \nPosition (m) ({f3(T[:3, 3])})  \nRPY ° ({f3(angles)})  \nfx = fy = {K[0, 0]:.2f} px · Principal point ({K[0, 2]:.1f}, {K[1, 2]:.1f})  \n\n**Camera tilts and positions (m)**  \n"
                + "  \n".join(
                    f"{cam.name} {cam.tilt_deg:.1f}° {f3(cam.pose[:3, 3])}"
                    for cam in p.cameras
                )
            )

    def inspect(event=None):
        with lock, client.atomic():
            p = state["projector"]
            k = (
                p.selected
                if pick.value == CHOICES[0]
                else CHOICES.index(pick.value) - 1
            )
            if k not in state["captures"]:
                state["captures"][k] = p.depth_scene.capture(p.cameras[k])
            state["capture"] = state["captures"][k]
            for node in state["draw"]:
                node.remove()
            state["draw"] = []
            state["cam_axes"] = []
            for cam in p.cameras:
                tint = (
                    (47, 246, 169)
                    if cam.index == p.selected
                    else ((255, 162, 55) if cam.index == k else (129, 174, 211))
                )
                pose = cam.pose
                name = "/cameras/" + cam.name
                q = np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1)
                frame = scene.add_frame(
                    name + "/frame",
                    position=pose[:3, 3],
                    wxyz=q,
                    axes_length=0.09,
                    axes_radius=0.002,
                    visible=axes.value,
                )
                state["cam_axes"].append(frame)
                state["draw"].extend(
                    [
                        frame,
                        scene.add_camera_frustum(
                            name + "/frustum",
                            fov=FOV_Y,
                            aspect=WIDTH / HEIGHT,
                            scale=0.032,
                            color=tint,
                            thickness=0.0025,
                            position=pose[:3, 3],
                            wxyz=q,
                            cast_shadow=False,
                            receive_shadow=False,
                        ),
                        scene.add_label(
                            name + "/id",
                            cam.name + (" · Policy" if cam.index == p.selected else ""),
                            position=pose[:3, 3] + [0, 0, 0.055],
                            anchor="bottom-center",
                            font_screen_scale=0.82,
                        ),
                    ]
                )
            display()
            if state["view"] == "Camera":
                focus()

    def reset(event=None):
        with lock:
            h = hands[hand.value]
            s = build_scene(h, SAMPLES[sample.value])
            snap = settled_snapshot(s)
            p = TabletopProjector(int(seed.value))
            p.bind_episode(s, int(seed.value))
            obs = p.project(s, snap, 0, s.budget)
            sensor = obs.sensors[0]
            assert sensor == p.capture0.sensor() and not obs.objects
            with client.atomic():
                for old in state["nodes"]:
                    old.remove()
                state.update(
                    spec=s,
                    snapshot=snap,
                    projector=p,
                    obs=obs,
                    captures={p.selected: p.capture0},
                    nodes=[],
                )
                for name, (g, c) in p.depth_scene.meshes.items():
                    state["nodes"].append(
                        scene.add_mesh_simple(
                            "/scene/" + name,
                            g.vertices,
                            g.faces,
                            color=c,
                            side="double",
                            flat_shading=name.startswith("objects/"),
                        )
                    )
                palm = p.depth_scene.fk[PALMS[h]]
                state["palm"] = scene.add_frame(
                    "/palm",
                    position=palm[:3, 3],
                    wxyz=np.roll(Rotation.from_matrix(palm[:3, :3]).as_quat(), 1),
                    axes_length=0.1,
                    axes_radius=0.002,
                    visible=axes.value,
                )
                state["nodes"].append(state["palm"])
                bases = " / ".join(f3(e.base_pose_world.xyz_m) for e in s.embodiments)
                size_mm = (np.subtract(SURFACE[1], SURFACE[0]) * 1000).round().astype(int)
                details.content = (
                    f"**{s.task_id.value} · {hand.value}** {len(s.objects)} objects · {s.hz:g} Hz × {s.task_metadata['settle_steps']} settling frames  \n"
                    f"Work surface {size_mm[0]} × {size_mm[1]} mm · Bases (m) {bases}  \n"
                    f"Right palm origin (m) ({f3(palm[:3, 3])})  \nPalm faces down · Normal −Z  \n\n"
                    f"**Arm joints (rad)** {f3(s.initial_robot_q[0][:7])}  \n"
                    f"**Hand joints (rad)** {f3(s.initial_robot_q[0][7:])}  \n\n**Object origins after settling (m)**  \n"
                    + "  \n".join(
                        f"{i + 1}. {o['family_id']} {f3(a.xyz_m)} {1000 * o['hidden_props']['mass_kg']:.0f} g"
                        for i, (o, a) in enumerate(zip(s.objects, snap.object_poses))
                    )
                )
                inspect()
                print(
                    "ready",
                    client.client_id,
                    s.episode_id,
                    p.draw_seed,
                    sensor.camera_id,
                    len(p.capture0.xyz),
                    flush=True,
                )

    @resample.on_click
    def new_episode(e):
        pick.value = CHOICES[0]
        seed.value = secrets.randbelow(2**31)

    @view.on_click
    def set_view(e):
        with lock, client.atomic():
            state["view"] = e.target.value
            focus()
            cameras.visible = showcams.value and state["view"] not in ("Camera", "Palm")

    @export.on_click
    def settings(e):
        with lock:
            s, snap = state["spec"], state["snapshot"]
            proj = state["projector"]
            emb = s.embodiments[0]
            data = {
                "scene": s.episode_id,
                "environment_id": ENVIRONMENT_ID,
                "environment_sha256": ENVIRONMENT_SHA256,
                "scene_sha256": s.task_metadata["scene_sha256"],
                "task": s.task_id.value,
                "hz": s.hz,
                "settle_steps": s.task_metadata["settle_steps"],
                "table_bounds_xy_m": SURFACE,
                "table_z_m": s.table_height_m,
                "base_xyz_wxyz": emb.base_pose_world.to_tuple(),
                "joints": emb.joint_names,
                "home_rad": s.initial_robot_q[0],
                "settled_rad": snap.q_robots[0],
                "T_world_palm": proj.depth_scene.fk[emb.palm_link].tolist(),
                "robots": [
                    dict(side=e.side, model=e.embodiment_id, base=e.base_pose_world.to_tuple(),
                         home_rad=s.initial_robot_q[j], settled_rad=snap.q_robots[j],
                         T_world_palm=proj.depth_scene.fk[("" if j == 0 else e.side + "/") + e.palm_link].tolist())
                    for j, e in enumerate(s.embodiments)
                ],
                "objects": [
                    {
                        "family": o["family_id"],
                        "role": o["role"],
                        "mass_kg": o["hidden_props"]["mass_kg"],
                        "initial_xyz_wxyz": o["spawn_pose"],
                        "settled_xyz_wxyz": a.to_tuple(),
                    }
                    for o, a in zip(s.objects, snap.object_poses, strict=True)
                ],
                "camera_seed": proj.draw_seed,
                "policy_camera": state["obs"].sensors[0].camera_id,
                "downward_tilt_deg": {cam.name: cam.tilt_deg for cam in proj.cameras},
                "image_size_wh": [WIDTH, HEIGHT],
                "K": K.tolist(),
                "T_world_camera": {cam.name: cam.pose.tolist() for cam in proj.cameras},
            }
            client.send_file_download(
                f"{s.episode_id}_{proj.draw_seed}.json",
                json.dumps(data, indent=2).encode(),
                save_immediately=True,
            )

    @save.on_click
    def download(e):
        with lock:
            cap = state["capture"]
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                environment_id=ENVIRONMENT_ID,
                environment_sha256=ENVIRONMENT_SHA256,
                scene_sha256=state["spec"].task_metadata["scene_sha256"],
                target_xyz_world_m=cap.target_xyz,
                environment_xyz_world_m=cap.environment_xyz,
                target_pixel_ids=cap.pixel_ids[cap.is_target],
                environment_pixel_ids=cap.pixel_ids[~cap.is_target],
                depth_m=cap.depth,
                K=K,
                T_world_camera=cap.camera.pose,
                camera=cap.camera.name,
                downward_tilt_deg=cap.camera.tilt_deg,
                policy_camera=state["obs"].sensors[0].camera_id,
                seed=state["projector"].draw_seed,
            )
            client.send_file_download(
                f"{state['spec'].episode_id}_{cap.camera.name}.npz",
                buf.getvalue(),
                save_immediately=True,
            )

    reset()
    for ctrl in (hand, sample, seed):
        ctrl.on_update(reset)
    pick.on_update(inspect)
    for ctrl in (mode, showcams, shading, axes, size, color):
        ctrl.on_update(display)


print("Listening", PORT, flush=True)
server.sleep_forever()

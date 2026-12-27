"""Check pose, visibility, depth, transport and isolation for tabletop PC0."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from dg_contracts import (
    BoundaryViolationError,
    ExecutionMode,
    ObservationTrack,
    observation_from_dict,
    to_json_dict,
)
from dg_gateway import GatewaySession
from dg_runner import SubprocessPolicySandbox

from capture import (
    COUNT,
    HEIGHT,
    WIDTH,
    K,
    TabletopCompiler,
    TabletopProjector,
    rays,
    make_projector,
    sample_cameras,
    settled_snapshot,
)
from scene import FINGERS, KEYS, PALMS, build_scene, furniture
from identity import validate_preview_record
from tabletop_spec import ENVIRONMENT_ID, ENVIRONMENT_SHA256, LOCK, PC0, SPEC, SURFACE, digest


def check_sandbox(s, snapshot, projector, spec, frame):
    base = Path(__file__).resolve().parents[2]
    roots = [base / "packages" / pkg / "src" for pkg in ("dg_contracts", "dg_sdk")]
    worker = SubprocessPolicySandbox(
        [*roots, Path(__file__).parent / "probe"], "entries.inspect_pc0:run_episode"
    )
    session = GatewaySession(
        spec,
        "train-preview",
        lambda seq, b: projector.project(s, snapshot, seq, b),
        None,
        lambda reason: None,
    )
    worker.run(session)
    camera = frame.sensors[0]
    expected = f"PC0 {camera.camera_id} {len(camera.target_xyz_f32le) // 12} {len(camera.environment_xyz_f32le) // 12} {camera.digest}"
    assert expected in session.export_audit()[2]
    print("Sandbox policy received", expected)


def verify():
    surface_z = SPEC["work_surface_z_m"]
    xs, ys = zip(*SURFACE)
    corners = np.array([[x, y, surface_z] for x in xs for y in ys])
    zones = PC0["mount_xy_ranges_m"]
    bands = PC0["tilt_deg_height_m"]
    margin = PC0["margin_px"]
    np.testing.assert_allclose(
        furniture()["Worktop"].bounds,
        [[-0.16, ys[0], surface_z - 0.134], [xs[1], ys[1], surface_z]],
        atol=1e-9,
    )
    selected = set()
    for seed in range(256):
        cams, choice = sample_cameras(seed)
        if str(seed) in LOCK["camera_sha256"]:
            assert digest([choice, np.round([c.pose for c in cams], 10).tolist()]) == LOCK["camera_sha256"][str(seed)]
        selected.add(choice)
        assert len(cams) == len(zones)
        for start in range(0, len(cams), len(bands)):
            group = sorted(cams[start : start + len(bands)], key=lambda c: c.tilt_deg)
            for cam, (tilt, height) in zip(group, bands, strict=True):
                assert tilt[0] <= cam.tilt_deg <= tilt[1]
                assert height[0] <= cam.pose[2, 3] <= height[1]
        for cam in cams:
            x, y = cam.pose[:2, 3]
            x_range, y_range = zones[cam.index]
            assert x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]
            assert cam.pose[0, 2] < 0
            uvw = (corners - cam.pose[:3, 3]) @ cam.pose[:3, :3] @ K.T
            assert (uvw[:, 2] > 0).all()
            uv = uvw[:, :2] / uvw[:, 2:]
            assert (uv > margin).all() and (uv < [WIDTH - margin - 1, HEIGHT - margin - 1]).all()
    assert selected == set(range(COUNT))
    print(
        "PASS 256 rigs with 6 far, 3 negative Y and 3 positive Y cameras across 3 tilt bands"
    )
    count = 0
    max_pixel_error = 0.0
    sizes = []
    blocked = 0
    verified = set()
    for hand in FINGERS:
        reference = build_scene(hand, "bottle")
        for k in KEYS:
            compiler = TabletopCompiler(hand, k)
            s = compiler.compile_episode(
                build_scene(hand, k).task_id,
                "train",
                42,
                ObservationTrack.PC0,
                ExecutionMode.SINGLE_TURN_CODING,
            )
            assert s.workbench_meshes is reference.workbench_meshes
            if not s.task_metadata["bimanual"]:
                assert s.installation is reference.installation
                assert s.embodiments[0].base_pose_world.xyz_m == (0., 0., -0.1)
            verified.add(s.episode_id)
            assert s.task_metadata["environment_id"] == ENVIRONMENT_ID
            assert s.task_metadata["environment_sha256"] == ENVIRONMENT_SHA256
            snapshot = settled_snapshot(s)
            assert s.task_metadata["scene_sha256"] == s.fingerprint()
            with np.testing.assert_raises_regex(ValueError, "physical inputs changed"):
                settled_snapshot(replace(s, hz=s.hz / 2))
            with np.testing.assert_raises_regex(ValueError, "contract changed"):
                replace(s, task_metadata=dict(s.task_metadata, min_lift_m=0.0)).validate_environment()
            with np.testing.assert_raises_regex(ValueError, "environment mismatch"):
                replace(s, split_name="tier0").validate_environment()
            with np.testing.assert_raises_regex(ValueError, "preview version mismatch"):
                validate_preview_record(s, dict(s.task_metadata, environment_sha256="wrong"))
            with np.testing.assert_raises_regex(ValueError, "physical inputs changed"):
                obj = dict(s.objects[0], train_fold=-1)
                changed = replace(s, objects=(obj, *s.objects[1:]))
                replace(changed, task_metadata=dict(s.task_metadata, scene_sha256=changed.fingerprint())).validate_environment()
            for track in (ObservationTrack.G0, ObservationTrack.G1):
                same = compiler.compile_episode(s.task_id, "train", 42, track, s.mode)
                assert same.objects == s.objects and same.installation is s.installation
                assert same.fingerprint() == s.fingerprint()
                assert same.split_digest == s.split_digest
                assert same.seed_commitment == s.seed_commitment
                other = make_projector(track)
                bound = other.bind_episode(same, 42)
                assert len(bound.target_handles) == len(s.target_indices)
                first = other.project(same, snapshot, 0, s.budget)
                assert len(first.objects) == len(s.objects) and not first.sensors
                last = other.project(same, replace(snapshot, tick=1), 1, s.budget)
                assert all((o.pose_world is not None) == (track == ObservationTrack.G1) for o in last.objects)
            projector = TabletopProjector(42)
            public = projector.bind_episode(s, 42)
            with np.testing.assert_raises(BoundaryViolationError):
                projector.project(replace(s, hz=s.hz / 2), snapshot, 0, s.budget)
            assert projector.capture0 is None
            frame = projector.project(s, snapshot, 0, s.budget)
            assert not frame.objects and len(frame.sensors) == 1 and frame.robot_joints
            assert not public.forbidden_handles and not public.protected_handles
            assert (
                frame.sensors[0].camera_id == projector.cameras[projector.selected].name
            )
            assert (
                frame.sensors[0].target_xyz_f32le
                == projector.capture0.target_xyz.tobytes()
            )
            assert (
                frame.sensors[0].environment_xyz_f32le
                == projector.capture0.environment_xyz.tobytes()
            )
            assert "xyz_f32le" not in to_json_dict(frame.sensors[0])
            assert projector.project(s, snapshot, 0, s.budget) == frame
            later = projector.project(s, replace(snapshot, tick=1), 1, s.budget)
            assert not later.objects and not later.sensors and later.robot_joints
            assert (
                observation_from_dict(json.loads(json.dumps(to_json_dict(frame))))
                == frame
            )
            if k in ("clutter12", "multi2", "multi6", "carrier", "handle_free"):
                check_sandbox(s, snapshot, projector, public, frame)
            ds = projector.depth_scene
            normal = ds.fk[PALMS[hand]][:3, :3] @ (
                [1, 0, 0] if hand == "xhand" else [0, -1, 0]
            )
            np.testing.assert_allclose(normal, [0.0, 0.0, -1.0], atol=1.0e-5)
            assert len(frame.robot_joints) == len(s.embodiments)
            if len(s.embodiments) == 2:
                left = ds.fk["left/" + s.embodiments[1].palm_link]
                np.testing.assert_allclose(left[:3, 0], [0., 0., -1.], atol=1.e-5)
                assert left[1, 3] > 0 and ds.fk[PALMS[hand]][1, 3] < 0
                assert ds.meshes["robot/left/hand"][0].bounds[0, 1] > ds.meshes["robot/hand"][0].bounds[1, 1]
            boxes = [ds.meshes[f"objects/{i}"][0].bounds for i in range(len(s.objects))]
            for i, (lo, hi) in enumerate(boxes):
                assert (lo[:2] > SURFACE[0]).all() and (hi[:2] < SURFACE[1]).all()
                assert hi[2] < ds.meshes["robot/hand"][0].bounds[0, 2]
                for a, b in boxes[:i]:
                    assert np.any((lo > b) | (hi < a))
            for cam in projector.cameras:
                cap = ds.capture(cam)
                dirs = np.ascontiguousarray(rays() @ cam.pose[:3, :3].astype("f").T)
                origins = np.broadcast_to(cam.pose[:3, 3], dirs.shape).astype("f")
                raw = ds.scene.run(origins, dirs, query="INTERSECT", output=1)
                ids = raw["geomID"]
                names = list(ds.meshes)
                robot = np.isin(
                    ids, [i for i, n in enumerate(names) if n.startswith("robot/")]
                )
                assert np.all(cap.depth.ravel()[robot] == 0)
                assert not robot[cap.pixel_ids].any()
                blocked += int(robot.sum())
                kept_ids = set(ids[cap.pixel_ids])
                assert names.index("table/Worktop") in kept_ids
                assert names.index("objects/0") in kept_ids
                target_ids = [names.index(f"objects/{j}") for j in s.target_indices]
                target = np.isin(ids[cap.pixel_ids], target_ids)
                np.testing.assert_array_equal(cap.is_target, target)
                sensor = cap.sensor()
                assert sensor.target_xyz_f32le == cap.xyz[target].tobytes()
                assert sensor.environment_xyz_f32le == cap.xyz[~target].tobytes()
                assert len(cap.target_xyz) + len(cap.environment_xyz) == len(cap.xyz)
                assert all(
                    i >= 0
                    and (names[i] == "table/Worktop" or names[i].startswith("objects/"))
                    for i in kept_ids
                )
                if len(s.objects) > 1:
                    assert len(kept_ids) > 2
                np.testing.assert_array_equal(np.flatnonzero(cap.depth), cap.pixel_ids)
                assert len(cap.xyz) > 1000 and len(np.unique(cap.pixel_ids)) == len(
                    cap.xyz
                )
                assert (
                    np.isfinite(cap.xyz).all()
                    and cap.xyz[:, 2].min() >= surface_z
                    and np.any(cap.xyz[:, 2] == surface_z)
                )
                if cam.index == projector.selected:
                    np.testing.assert_array_equal(projector.capture0.xyz, cap.xyz)
                pc = (cap.xyz - cam.pose[:3, 3]) @ cam.pose[:3, :3]
                np.testing.assert_allclose(
                    pc[:, 2], cap.depth.ravel()[cap.pixel_ids], atol=3.0e-6
                )
                uv = pc @ K.T
                err = np.abs(
                    uv[:, :2] / uv[:, 2:]
                    - np.column_stack((cap.pixel_ids % WIDTH, cap.pixel_ids // WIDTH))
                ).max()
                assert err < 0.005, err
                max_pixel_error = max(err, max_pixel_error)
                sizes.append(len(pc))
                count += 1
            print(
                s.episode_id,
                len(s.objects),
                "normal",
                normal,
                "target / environment",
                len(projector.capture0.target_xyz),
                len(projector.capture0.environment_xyz),
                flush=True,
            )
    assert verified == set(LOCK["scenes"])
    print("PASS", ENVIRONMENT_ID, ENVIRONMENT_SHA256, len(verified), "locked scenes")
    assert blocked > 0
    print("PASS excluded", blocked, "first-hit robot pixels with no fill")
    print(
        "PASS",
        count,
        "views",
        min(sizes),
        max(sizes),
        "max reprojection px",
        max_pixel_error,
    )


if __name__ == "__main__":
    verify()

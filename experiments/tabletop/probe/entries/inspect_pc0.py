"""Minimal policy-side observation probe. No simulator or asset access."""

import hashlib


def run_episode(client):
    frame = client.read_observation()
    assert frame.obs_seq == 0 and not frame.objects and len(frame.sensors) == 1
    camera = frame.sensors[0]
    target = camera.target_points_world_m
    environment = camera.environment_points_world_m
    assert target and environment
    assert min(p[2] for p in target) >= 0
    assert min(p[2] for p in environment) == 0
    digest = hashlib.sha256(len(camera.target_xyz_f32le).to_bytes(8, "little"))
    digest.update(camera.target_xyz_f32le)
    digest.update(camera.environment_xyz_f32le)
    assert digest.hexdigest() == camera.digest
    return client.give_up(
        f"PC0 {camera.camera_id} {len(target)} {len(environment)} {camera.digest}"
    )

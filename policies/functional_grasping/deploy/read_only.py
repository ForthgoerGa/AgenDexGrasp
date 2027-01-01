"""Read-only entry points for an existing acquisition pipeline. No SDK import."""

from fg427 import load_json
from fg427.recording import capture, survey
from fg427.bridge import run
from fg427.xarm7 import XArm7IO, Target
from fg427.depth import masked_xyz


def from_depth(depth, mask, intrinsics, metres_per_unit, capture_time, track_id, valid):
    """One rectified depth frame with its target mask in camera coordinates."""
    points = masked_xyz(depth, mask, intrinsics, metres_per_unit=metres_per_unit)
    return Target(points, capture_time, track_id, valid, frame="camera")


def from_fused(object_xyz_m, capture_time, track_id, valid):
    """Use the object cloud returned by real_world.pointcloud_fusion.fuse_multiview_frame."""
    return Target(object_xyz_m, capture_time, track_id, valid, frame="world")


def reader(site_file, arm, read_target, read_hand):
    """Bind an existing xArmAPI instance and two read callbacks to the adapter."""
    cfg = load_json(site_file)
    return XArm7IO(
        cfg,
        arm,
        read_target=read_target,
        read_hand=read_hand,
        allow_output=False,
        permitted=lambda: False,
        send_hand=None,
        takeover=None,
        stop=None,
    )


def check_inputs(io, new_directory):
    """Profile camera and joint readback at rest, then take a fresh snapshot."""
    cfg = io.site.cfg
    return survey(io, cfg, samples=120), capture(io, cfg, new_directory)


def preview(io, request_file):
    """Read the latest observation once, then run both physics previews."""
    return run(
        io, io.site.cfg, **load_json(request_file), screen="under", enable_output=False
    )

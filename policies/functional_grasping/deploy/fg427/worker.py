"""Private CPU PhysX worker. All data comes from the parent over a local socket."""

import os
import sys
import socket
import time
import traceback
from pathlib import Path
from contextlib import contextmanager
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wire import send, receive
from gates import ensure_screen, validate_pair, sha
from configuration import request as directive, HANDS


@contextmanager
def observe_targets():
    """Record copies of existing preflight targets. Do not add any search calls."""
    from v427 import combine, pressure

    probe, physics = combine.probe, pressure.step
    trials = []

    def observe(*args, **kwargs):
        targets = []

        def step(stage, command):
            targets.append(command.copy())
            return physics(stage, command)

        pressure.step = step
        try:
            outcome, obs = probe(*args, **kwargs)
        finally:
            pressure.step = physics
        trials.append(
            np.asarray(targets, dtype="<f8")
            if len(targets) == 480 and outcome.get("ok")
            else None
        )
        return outcome, obs

    combine.probe = observe
    try:
        yield trials
    finally:
        combine.probe = probe
        pressure.step = physics


def plan(data, cloud):
    import rig, motor, setup424, v427
    from v426.staged import Staged

    hand = data["hand"]
    mode = data["screen"]
    ensure_screen(mode)
    cfg = data["site"]
    q = np.asarray(cfg["q0"], dtype=float)
    setup424.site = cfg
    spec, digits = rig.load(hand)
    motor.clean()
    controller = v427.Planner(hand, spec, motor.construct(spec, digits), screen=mode)
    req = dict(text=data["text"], command=data["command"])
    task = controller.policy.task(cloud, **req)
    start = time.monotonic()
    details = dict(
        hand=hand,
        version=427,
        task=task,
        screen=mode,
        xyz_sha256=sha(cloud),
        q_sha256=sha(q),
        verified_grasp=None,
        output=False,
    )

    def reject(reason):
        return (
            None,
            dict(
                details,
                status="no_plan",
                withheld=reason,
                qualified_preview=False,
                seconds=time.monotonic() - start,
            ),
            b"",
        )

    confidence = float(task["confidence"])
    if not np.isfinite(confidence) or confidence < cfg["min_confidence"]:
        return reject("region_confidence")
    with observe_targets() as paths:
        control, log = controller.choose(cloud, None, q, **req)
    motor.clean()
    selection = log["selection"]
    rows = selection["checks"]
    k = selection["picked"]
    pair = rows[k]["pair"]
    rank = selection["rank"]
    if (
        sum(len(x["pair"]) for x in rows) != len(paths)
        or len(paths) != selection["calls"]
    ):
        raise ValueError("inconsistent search trace")
    details.update(
        candidate=selection["name"],
        rank=rank,
        previews=pair,
        calls=log["calls"],
        parent_calls=log["parent_calls"],
        additional_trials=len(paths),
        parent_s=log["parent_seconds"],
        extra_s=log["extra_seconds"],
        changed=selection["changed"],
        model_masses_kg=[0.15, 0.495],
    )
    if control is None:
        return reject(log.get("withheld", "no_plan"))
    if not isinstance(control.body, Staged):
        raise ValueError("expected lift feedback")
    offset = sum(len(x["pair"]) for x in rows[:k])
    validate_pair(mode, rank, pair, region=task["region"])
    a, b = paths[offset : offset + 2]
    if a is None or b is None:
        raise ValueError("unavailable previews")
    bundle = np.stack((a, b)).astype("<f8", copy=False)
    if bundle.shape != (2, 480, len(q)) or not np.isfinite(bundle).all():
        raise ValueError("preview shape")
    details.update(
        status="ready",
        withheld=None,
        qualified_preview=True,
        seconds=time.monotonic() - start,
        ticks=480,
        rate_hz=120,
        previews_sha256=sha(bundle),
    )
    return control, details, bundle.tobytes()


def serve(channel):
    request, payload = receive(channel)
    if request.get("op") != "plan" or request["hand"] not in HANDS:
        raise ValueError("invalid plan request")
    ensure_screen(request["screen"])
    directive(request["text"], request["command"])
    if (
        len(payload) != 8192 * 3 * 4
        or not np.isfinite(np.frombuffer(payload, dtype="<f4")).all()
    ):
        raise ValueError("bad initial cloud")
    sys.argv = [str(HERE / "worker.py"), request["hand"]]
    engine = HERE / "_engine"
    os.chdir(engine)
    sys.path.insert(0, str(engine))
    import physics_start

    try:
        cloud = np.frombuffer(payload, dtype="<f4").reshape(8192, 3).copy()
        control, record, bundle = plan(request, cloud)
        send(channel, record, bundle)
        if control is None:
            return
        from v426.staged import floor_height

        bundle_dof = len(request["site"]["q0"])
        floor0 = floor_height(cloud)
        floors = []
        fresh_count = 0
        previous = None
        for t in range(481):
            m, buf = receive(channel)
            if m.get("op") == "close":
                return
            if (
                m.get("op") != "step"
                or m.get("tick") != t
                or type(m.get("fresh_cloud")) is not bool
            ):
                raise ValueError("out of sequence")
            if buf:
                if not m["fresh_cloud"]:
                    raise ValueError("changed stale frame")
                pc = np.frombuffer(buf, dtype="<f4").reshape(8192, 3).copy()
            elif not m["fresh_cloud"] and previous is not None:
                pc = previous
            else:
                raise ValueError("missing image")
            previous = pc
            q = np.asarray(m["q"], float)
            if (
                q.shape != (bundle_dof,)
                or not np.isfinite(q).all()
                or not np.isfinite(pc).all()
            ):
                raise ValueError("invalid observation")
            if t >= 360 and m["fresh_cloud"]:
                floors.append(floor_height(pc))
            fresh_count += int(m["fresh_cloud"])
            if t < 480:
                value = control.step(t, pc, None, q, fresh_cloud=m["fresh_cloud"])
                send(
                    channel,
                    dict(status="ok", tick=t, feedback_onset_tick=control.body.onset),
                    np.asarray(value, dtype="<f8").tobytes(),
                )
        send(
            channel,
            dict(
                status="finished",
                automatic_recovery=False,
                verified_grasp=None,
                feedback_onset_tick=control.body.onset,
                measurements=fresh_count,
                hold_clouds=len(floors),
                observed_floor_rise_min_m=min(floors) - floor0 if floors else None,
                contact_evidence="unavailable_on_xyz_and_encoders",
            ),
        )
    finally:
        physics_start.app.shutdown()


if __name__ == "__main__":
    channel = socket.socket(fileno=int(sys.argv[1]))
    try:
        serve(channel)
    except (BrokenPipeError, ConnectionResetError, EOFError):
        pass
    except BaseException as exc:
        traceback.print_exc()
        try:
            send(channel, dict(status="error", detail=str(exc)))
        except OSError:
            pass
        sys.exit(1)
    finally:
        channel.close()

"""Offline planner and stateful step API. No robot driver is imported here."""

from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
from .configuration import HERE, Site, check, request
from .wire import receive, send
from .gates import ensure_screen, validate_pair
from .checks import verify_runtime


class NoPlan(RuntimeError):
    def __init__(self, result):
        super().__init__(f"No feasible grasp: {result['withheld']}")
        self.result = result


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Plan:
    """One independent worker per attempt. q and return values use policy order."""

    def __init__(
        self,
        site: Site,
        xyz,
        q,
        *,
        frame,
        text,
        command,
        screen="under",
        python=None,
        timeout=900.0,
        log=None,
    ):
        ensure_screen(screen)
        self._previous = None
        req = request(text, command)
        verify_runtime()
        self.onset = None
        self.site = site
        self.frame = frame
        self.initial = site.cloud(xyz, frame=frame, initial=True)
        self.q0 = site.check_q(q, initial=True)
        self.tick = 0
        self.failed = False
        self.process = None
        self.channel = None
        self.summary = None
        check(
            type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0,
            "timeout",
        )
        exe = python or os.environ.get("FG427_PYTHON") or sys.executable
        # Keep the Kit process separate from ROS, vendor SDKs and host BLAS settings.
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PXR_WORK_THREAD_LIMIT="2",
            CUDA_VISIBLE_DEVICES="",
        )
        for k in (
            "PYTHONPATH",
            "PYTHONHOME",
            "FG_BANK",
            "ISAAC_PATH",
            "CARB_APP_PATH",
            "EXP_PATH",
            "PYTHONEXE",
        ):
            env.pop(k, None)
        if log is None:
            with tempfile.NamedTemporaryFile(
                prefix="fg427-", suffix=".log", delete=False
            ) as stream:
                self.log = Path(stream.name)
        else:
            self.log = Path(log).resolve()
        started = time.monotonic()
        try:
            self.channel, child = socket.socketpair()
            with (
                child,
                (
                    self.log.open("xb") if log is not None else self.log.open("ab")
                ) as stream,
            ):
                self.process = subprocess.Popen(
                    [
                        str(exe),
                        "-B",
                        "-u",
                        str(HERE / "worker.py"),
                        str(child.fileno()),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                    cwd=HERE,
                    env=env,
                )
            self.channel.settimeout(timeout)
            send(
                self.channel,
                dict(
                    op="plan",
                    hand=site.hand,
                    site=site.worker_setup(self.q0),
                    screen=screen,
                    **req,
                ),
                self.initial.tobytes(),
            )
            data, buf = self._reply()
            check(
                data["hand"] == site.hand
                and data["version"] == 427
                and data["screen"] == screen
                and data["q_sha256"] == digest(self.q0)
                and data["xyz_sha256"] == digest(self.initial),
                "unexpected plan",
            )
            check(
                data["task"]["region"] == command["intent"]["region"]
                and data["task"]["mode"] == command["mode"],
                "wrong intent",
            )
            if data["status"] == "no_plan":
                check(
                    not buf
                    and data.get("qualified_preview") is False
                    and data.get("withheld"),
                    "invalid rejection",
                )
                raise NoPlan(dict(data, request=req, kit_log=str(self.log)))
            check(
                data["status"] == "ready"
                and data["qualified_preview"] is True
                and data.get("withheld") is None
                and data.get("verified_grasp") is None
                and data.get("ticks") == 480
                and data.get("rate_hz") == 120
                and data.get("model_masses_kg") == [0.15, 0.495]
                and data["task"]["confidence"] >= site.cfg["min_confidence"],
                "invalid permission",
            )
            validate_pair(
                screen, data["rank"], data["previews"], region=data["task"]["region"]
            )
            self.previews = (
                np.frombuffer(buf, dtype="<f8").reshape(2, 480, site.n).copy()
            )
            check(
                np.isfinite(self.previews).all()
                and digest(self.previews) == data["previews_sha256"],
                "corrupt preview",
            )
            self.previews.flags.writeable = False
            self.preview = self.previews[0]
            self.planned_at = time.monotonic()
            self.summary = dict(data, request=req, wall_s=self.planned_at - started)
            self.channel.settimeout(1.0)
        except BaseException:
            self.close()
            raise

    def _reply(self):
        try:
            msg, payload = receive(self.channel)
        except (OSError, EOFError) as e:
            raise RuntimeError(f"planner connection failed, see {self.log}") from e
        if msg.get("status") == "error":
            raise RuntimeError(f"{msg['detail']} (see {self.log})")
        return msg, payload

    def step(self, xyz, q, *, encoder_slack=0.0, fresh_cloud=True):
        """Returns the next absolute reference, or lift diagnostics at observation 480."""
        check(
            self.channel is not None and not self.failed and self.tick <= 480,
            "inactive plan",
        )
        self.failed = True
        check(type(fresh_cloud) is bool, "fresh_cloud must be boolean")
        if fresh_cloud:
            self._previous = self.site.cloud(xyz, frame=self.frame)
            payload = self._previous.tobytes()
        else:
            check(self._previous is not None, "first observation must be fresh")
            payload = b""
        current = self.site.check_q(q, encoder_slack=encoder_slack)
        if self.tick == 480:
            self.channel.settimeout(5.0)
        send(
            self.channel,
            dict(
                op="step", tick=self.tick, q=current.tolist(), fresh_cloud=fresh_cloud
            ),
            payload,
        )
        msg, payload = self._reply()
        if self.tick == 480:
            check(
                msg["status"] == "finished"
                and msg["verified_grasp"] is None
                and msg["feedback_onset_tick"] == self.onset
                and not payload,
                "invalid lift report",
            )
            value = msg
        else:
            check(msg["status"] == "ok" and msg["tick"] == self.tick, "bad sequence")
            onset = msg["feedback_onset_tick"]
            check(
                (onset is None or (type(onset) is int and 0 < onset <= self.tick))
                and (
                    onset == self.onset or (self.onset is None and onset == self.tick)
                ),
                "inconsistent lift trigger",
            )
            self.onset = onset
            value = self.site.check_q(np.frombuffer(payload, dtype="<f8"))
        self.tick += 1
        self.failed = False
        return value

    def _terminate(self, signal_number):
        # A vendor Python shell wrapper may own the Kit child process.
        try:
            os.killpg(self.process.pid, signal_number)
        except ProcessLookupError:
            pass

    def close(self):
        if self.channel is not None:
            try:
                send(self.channel, dict(op="close"))
            except OSError:
                pass
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._terminate(15)
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._terminate(9)
                    self.process.wait()
            self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

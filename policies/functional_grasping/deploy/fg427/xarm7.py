"""Optional adapter for an already configured xArmAPI instance and a named hand driver."""

from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Callable
from .bridge import Observation
from .configuration import Site, check, number


@dataclass(frozen=True)
class Target:
    xyz: object
    captured_at: float
    track_id: str
    valid: bool
    frame: str = "camera"


class XArm7IO:
    """Arm uses radians in joint1..joint7 order. Hand callbacks use driver names.

    Pass an existing xArmAPI object. Mode, watchdog and fault handling remain
    with the site's controller. The controller must stop both devices on fault.
    """

    def __init__(
        self,
        config,
        arm,
        *,
        read_target: Callable,
        read_hand: Callable,
        send_hand: Callable,
        permitted: Callable,
        takeover: Callable,
        stop: Callable,
        allow_output: bool = False,
        approve_preview: Callable | None = None,
    ):
        check(type(allow_output) is bool, "allow_output must be boolean")
        self.allow_output = allow_output
        self.site = Site(config, hardware=allow_output)
        if allow_output:
            check(
                all(
                    callable(fn)
                    for fn in (send_hand, permitted, takeover, stop, approve_preview)
                ),
                "missing driver safety callbacks",
            )
        self.approve_preview = approve_preview
        self.arm = arm
        self.read_target, self.read_hand = read_target, read_hand
        self.send_hand = send_hand
        self.permitted, self._takeover, self.stop = permitted, takeover, stop

    def read(self):
        target = self.read_target()
        # Timestamp before a synchronous query bounds the measured sample age.
        stamp = time.monotonic()
        code, arm_q = self.arm.get_servo_angle(is_radian=True, is_real=True)
        check(type(code) is int and code == 0 and len(arm_q) == 7, "xArm7 read failed")
        hand_q, hand_time = self.read_hand()
        check(
            isinstance(hand_q, dict) and set(hand_q) == set(self.site.drivers[7:]),
            "wrong hand feedback names",
        )
        hand_time = number(hand_time, "hand sample time")
        check(hand_time <= time.monotonic(), "future hand sample")
        check(
            not hasattr(self, "_hand_time") or hand_time > self._hand_time,
            "old hand sample",
        )
        self._hand_time = hand_time
        positions = dict(zip(self.site.drivers[:7], arm_q))
        positions.update(hand_q)
        return Observation(
            target.xyz,
            positions,
            target.captured_at,
            min(hand_time, stamp),
            target.track_id,
            target.valid,
            target.frame,
        )

    def _enabled(self, deadline):
        if (
            not self.allow_output
            or not self.site.hardware
            or not self.site.cfg["commissioned"]
        ):
            return False
        number(deadline, "deadline")
        return self.permitted() is True and time.monotonic() < deadline

    def hold(self, positions, deadline):
        if not self._enabled(deadline):
            return False
        self.site.from_driver(positions)
        return (
            self._enabled(deadline)
            and self._takeover(positions, deadline) is True
            and time.monotonic() <= deadline
        )

    def send(self, positions, deadline):
        if not self._enabled(deadline):
            return False
        self.site.from_driver(positions)
        arm = [positions[k] for k in self.site.drivers[:7]]
        hand = {k: positions[k] for k in self.site.drivers[7:]}
        if self.permitted() is not True or time.monotonic() >= deadline:
            return False
        code = self.arm.set_servo_angle_j(arm, is_radian=True)
        if type(code) is not int or code != 0 or time.monotonic() >= deadline:
            return False
        return (
            self.permitted() is True
            and self.send_hand(hand, deadline) is True
            and time.monotonic() <= deadline
        )

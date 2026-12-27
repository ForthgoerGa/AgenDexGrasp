"""Experimental joint-space retargeting for one or two xArm7 ShadowHands."""

from dataclasses import replace

from dg_contracts import (
    ActionChunk, ActionReceipt, EpisodeVerdictSummary, JointState, ObservationFrame,
    TaskId, TaskPublicSpec,
)
from dg_primitives import default_xarm7_xhand_chain
from dg_sdk import PolicyClient

from ._episode import execute


_SHADOW = tuple(f"joint{i}" for i in range(1, 8)) + tuple(
    f"{digit}J{i}" for digit, count in (("FF", 4), ("MF", 4), ("RF", 4), ("LF", 5), ("TH", 5))
    for i in range(count, 0, -1)
)
_XHAND_LIMITS_RAD = (
    (0., 1.8326), (-.7, 1.5708), (0., 1.5708), (-.1745, .1745),
) + ((0., 1.9199),) * 8


def _shadow_targets(q_rad: tuple[float, ...]) -> tuple[float, ...]:
    """Couple each distal finger to its middle joint and oppose the thumb."""
    thumb, bend, tip, spread, *flex = q_rad[7:]
    fingers = []
    for i in range(4):
        if i == 3:
            fingers.append(0.)
        base, middle = flex[2*i:2*i+2]
        fingers.extend((spread if i == 0 else 0., base, middle, middle * 2 / 3))
    return q_rad[:7] + tuple(fingers) + (thumb, bend, 0., 0., -tip)


def _xhand_positions(q_rad: tuple[float, ...]) -> tuple[float, ...]:
    ff, mf, rf, lf, th = q_rad[7:11], q_rad[11:15], q_rad[15:19], q_rad[19:24], q_rad[24:]
    return q_rad[:7] + (th[0], th[1], -th[4], ff[0]) + ff[1:3] + mf[1:3] + rf[1:3] + lf[2:4]


class _ShadowEndpoint:
    def __init__(self, client: PolicyClient, spec: TaskPublicSpec) -> None:
        self.client = client
        self.spec = spec
        if spec.task_id == TaskId.T6:
            if spec.robot_names not in (("left", "right"), ("right", "left")):
                raise ValueError("expected left and right Shadow hands")
        elif spec.task_id not in (TaskId.T3, TaskId.T5, TaskId.T7) or spec.robot_names != ("right",):
            raise ValueError("expected T3, T5, or T7 with right Shadow, or T6")
        width = len(_SHADOW) * len(spec.robot_names)
        if len(spec.joint_names) != width or len(spec.joint_limits_rad) != width:
            raise ValueError("expected 29 joints per Shadow hand")
        self.names = {}
        self.virtual_names = {}
        virtual_limits = {}
        for i, side in enumerate(spec.robot_names):
            start = i * len(_SHADOW)
            names = spec.joint_names[start:start + len(_SHADOW)]
            prefix = side + "_" if side == "left" or names[0].startswith("right_") else ""
            if names != tuple(prefix + n for n in _SHADOW):
                raise ValueError(f"invalid {side} Shadow joint layout")
            self.names[side] = names
            chain = default_xarm7_xhand_chain(side)
            self.virtual_names[side] = tuple(prefix + n for n in chain.joint_names)
            virtual_limits[side] = spec.joint_limits_rad[start:start + 7] + _XHAND_LIMITS_RAD
        if spec.embodiments and (
            {body.side for body in spec.embodiments} != set(spec.robot_names)
            or any(body.joint_names != self.names[body.side] or (body.arm_dof, body.hand_dof) != (7, 22)
                   for body in spec.embodiments)
        ):
            raise ValueError("invalid Shadow embodiment")
        bodies = tuple(
            replace(body, joint_names=self.virtual_names[body.side],
                    joint_limits_rad=virtual_limits[body.side], hand_dof=12)
            for body in spec.embodiments
        )
        self.virtual_spec = replace(
            spec, embodiments=bodies,
            joint_names=tuple(n for side in spec.robot_names for n in self.virtual_names[side]),
            joint_limits_rad=tuple(v for side in spec.robot_names for v in virtual_limits[side]),
        )

    def describe_task(self) -> TaskPublicSpec:
        return self.virtual_spec

    def read_observation(self) -> ObservationFrame:
        obs = self.client.read_observation()
        states = []
        for state in obs.robot_joints:
            side = state.robot_id
            if state.joint_names != self.names.get(side) or len(state.positions_rad) != len(_SHADOW):
                raise ValueError(f"invalid {side} Shadow state")
            states.append(JointState(side, self.virtual_names[side], _xhand_positions(state.positions_rad)))
        return replace(obs, robot_joints=tuple(states))

    def _retarget(self, row: tuple[float, ...]) -> tuple[float, ...]:
        if len(row) != len(self.virtual_spec.joint_names):
            raise ValueError("invalid planner target width")
        targets = (
            q for start in range(0, len(row), 19)
            for q in _shadow_targets(row[start:start + 19])
        )
        return tuple(max(lo, min(hi, q)) for q, (lo, hi) in zip(targets, self.spec.joint_limits_rad, strict=True))

    def submit_action(self, chunk: ActionChunk) -> ActionReceipt:
        action = replace(chunk, joint_names=self.spec.joint_names,
                         targets_rad=tuple(self._retarget(row) for row in chunk.targets_rad))
        return self.client.submit_action(action)

    def give_up(self, reason: str) -> EpisodeVerdictSummary:
        return self.client.give_up(reason)


def run_episode(client: PolicyClient) -> EpisodeVerdictSummary:
    spec = client.describe_task()
    try:
        if spec.embodiments and all(body.kinematic_joints for body in spec.embodiments):
            if spec.task_id == TaskId.T6:
                if spec.robot_names not in (("left", "right"), ("right", "left")):
                    raise ValueError("expected left and right Shadow hands")
            elif spec.task_id not in (TaskId.T3, TaskId.T5, TaskId.T7) or spec.robot_names != ("right",):
                raise ValueError("expected T3, T5, or T7 with right Shadow, or T6")
            if any((body.arm_dof, body.hand_dof) != (7, 22) for body in spec.embodiments):
                raise ValueError("invalid Shadow embodiment")
            return execute(client, spec.task_id)
        endpoint = _ShadowEndpoint(client, spec)
        return execute(PolicyClient(endpoint), spec.task_id)
    except ValueError as exc:
        return client.give_up(str(exc))

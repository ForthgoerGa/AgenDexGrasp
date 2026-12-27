"""Validate one owner's precommitted cloud evaluation schedule."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from cap_scene_shared import check_t5_case
from dg_contracts import BoundaryViolationError


PROTOCOL = "706f907fe47cabd07aa21e154772afa294c9652463bd30daf9410ed308685834"
SAMPLER = "4955049e22896f785252aece50a76b0ee802db8634ce6be4584aa0ab414cb55d"
PROFILES = {
    "T3": "task-general-v1",
    "T5": "task-general-v1",
    "T6": "t6b-side20-v1",
    "T7_in_box": "box-min20-v1",
    "T7_in_cabinet": "cabinet-front-half-v3",
}
HANDS = ("xhand", "shadow", "wuji")
SLOTS = 1000


def require(value: bool, message: str) -> None:
    if not value:
        raise BoundaryViolationError(message)


def pinned(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None and value != "0" * 64


def layout(task: str, seed: int) -> str:
    require(type(seed) is int and 0 <= seed < 2 ** 63, "invalid episode seed")
    if task == "T3":
        return ("dense", "ultra")[seed % 2]
    if task == "T5":
        check_t5_case(task, seed, "t5-pair-v1")
        return "pair"
    if task == "T6":
        return ("6A_handled", "6B_handle_free")[seed % 2]
    if task == "T7_in_box" and seed % 3 == 2:
        return ("box_standard", "box_deep")[seed % 2]
    if task == "T7_in_cabinet" and seed % 3 == 1:
        return ("cabinet_standard", "cabinet_clutter")[(seed // 3) % 2]
    raise BoundaryViolationError("invalid confined task or seed")


@dataclass(frozen=True)
class Slot:
    slot: int
    seed: int
    asset_id: str
    variant: str


@dataclass(frozen=True)
class Plan:
    task: str
    hand: str
    split: str
    controller: str
    policy_sha256: str
    screening_sha256: str
    schedule_sha256: str
    slots: tuple[Slot, ...]

    def partition(self, index: int, count: int) -> tuple[Slot, ...]:
        require(type(index) is int and type(count) is int and 0 <= index < count <= SLOTS,
                "invalid worker partition")
        return self.slots[index::count]

    def receipt(self, slot: Slot) -> str:
        require(1 <= slot.slot <= SLOTS and self.slots[slot.slot - 1] == slot, "unbound slot")
        return sha256(f"{self.schedule_sha256}/{slot.slot}".encode()).hexdigest()


def unique_fields(pairs: list) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def parse_plan(raw: bytes, expected: str, *, allow_sealed_test: bool = False) -> Plan:
    require(pinned(expected) and sha256(raw).hexdigest() == expected, "schedule digest mismatch")
    doc = json.loads(raw, object_pairs_hook=unique_fields)
    fields = {"task", "hand", "split", "controller", "policy_sha256", "protocol_sha256", "sampler_sha256",
              "profile", "screening_sha256", "slots"}
    require(type(doc) is dict and doc.keys() == fields, "unknown schedule format")
    task, hand, split = doc["task"], doc["hand"], doc["split"]
    require(task in PROFILES and hand in HANDS and doc["profile"] == PROFILES[task], "unexpected task profile")
    require(split == "train" or (split == "sealed-test" and allow_sealed_test is True), "unapproved split")
    require(doc["controller"] in ("incumbent", "candidate") and pinned(doc["policy_sha256"])
            and pinned(doc["screening_sha256"]), "missing policy or eligibility evidence")
    require(doc["protocol_sha256"] == PROTOCOL and doc["sampler_sha256"] == SAMPLER,
            "point cloud contract mismatch")
    require(type(doc["slots"]) is list and len(doc["slots"]) == SLOTS, "require 1000 prelocked slots")
    slots = []
    for i, row in enumerate(doc["slots"], 1):
        require(type(row) is dict and row.keys() == {"slot", "seed", "asset_id", "variant"},
                "invalid slot fields")
        slot = Slot(**row)
        require(type(slot.slot) is int and slot.slot == i and type(slot.asset_id) is str and bool(slot.asset_id)
                and slot.variant == layout(task, slot.seed), "slot order or layout mismatch")
        slots.append(slot)
    require(len({s.seed for s in slots}) == SLOTS, "repeated seed")
    quotas = sorted(Counter(s.variant for s in slots).values())
    require(quotas == ([SLOTS] if task == "T5" else [SLOTS // 2] * 2), "unbalanced task variants")
    return Plan(task, hand, split, doc["controller"], doc["policy_sha256"], doc["screening_sha256"],
                expected, tuple(slots))


def read_plan(path: Path, expected: str, evidence: Path, *, allow_sealed_test: bool) -> Plan:
    plan = parse_plan(path.read_bytes(), expected, allow_sealed_test=allow_sealed_test)
    require(sha256(evidence.read_bytes()).hexdigest() == plan.screening_sha256, "screening digest mismatch")
    return plan

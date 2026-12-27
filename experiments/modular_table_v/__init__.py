"""Verify the public Table V settings and combine audited variant counts."""

import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

SETTINGS = Path(__file__).with_name("settings.json")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: object) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def load_settings(expected_sha256: str) -> dict:
    """Verify the exact settings file from the run lock and its repository inputs."""
    raw = SETTINGS.read_bytes()
    if _sha(raw) != expected_sha256:
        raise ValueError("settings digest mismatch")
    config = json.loads(raw)
    root = SETTINGS.parents[2]
    lock = root / "protocols/environments/tabletop_v1.lock.json"
    if _sha(lock.read_bytes()) != config["environment_lock_sha256"]:
        raise ValueError("environment lock mismatch")
    for profile, pin in config["manifests"].items():
        path = root / "experiments/task_objects" / profile / "manifest.json"
        if _sha(path.read_bytes()) != pin:
            raise ValueError("task manifest mismatch")
    if sum(quotas(config).values()) != config["planned"]:
        raise ValueError("incorrect total")
    return config


def quotas(config: dict) -> dict[tuple[str, str, str], int]:
    result = {}
    for task, spec in config["tasks"].items():
        variants = spec["variants"]
        for tier, (_, size) in config["tiers"].items():
            share, remainder = divmod(size, len(variants))
            if remainder:
                raise ValueError("indivisible variant quota")
            for variant in variants:
                result[task, variant, tier] = share
    return result


def validate_schedule(config: dict, task: str, slots: list[dict]) -> None:
    """Check the operator's ordered projection of modular_eval.schedule before asset binding."""
    spec = config["tasks"][task]
    expected = {key: size for key, size in quotas(config).items() if key[0] == task}
    initial = config["initial_scenes"]
    paired = config["paired_with_seen"]
    if Counter((task, r["variant"], r["tier"]) for r in slots) != expected:
        raise ValueError("tier or variant quota mismatch")
    if len({r["seed"] for r in slots[:initial]}) != initial:
        raise ValueError("repeated initial seed")
    controls = {k: set() for k in paired}
    for pos, row in enumerate(slots):
        index, tier = row["index"], row["tier"]
        if row["position"] != pos or not 0 <= index < initial:
            raise ValueError("invalid slot order")
        if pos < initial:
            if index != pos or tier in paired:
                raise ValueError("invalid initial scene")
        else:
            ref = slots[index]
            if (tier not in paired or ref["tier"] != "seen" or index in controls[tier]
                    or (row["seed"], row["variant"]) != (ref["seed"], ref["variant"])):
                raise ValueError("invalid paired scene")
            controls[tier].add(index)
    if any(group != controls[paired[0]] for group in controls.values()):
        raise ValueError("different paired controls")
    if _digest(slots) != spec["schedule_sha256"]:
        raise ValueError("ordered schedule digest mismatch")


def verify_binding(config: dict, task: str, binding: dict, slots: list[dict]) -> None:
    """Verify the controller's settings projection. Runtime and private inputs need separate proofs."""
    spec = config["tasks"][task]
    roster = spec["roster"]
    expected = dict(task=task, track=config["track"], engine=config["engine"], partition=config["split"],
                    profile=spec["profile"], recipe=spec.get("recipe"), hold_s=config["hold_s"],
                    attempt_limit=config["attempt_limit"], wall_s=config["episode_timeout_s"],
                    screening=config["screening_sha256"][roster], split=config["split_sha256"],
                    roster=config["rosters"][roster][1], schedule_sha256=spec["schedule_sha256"])
    for key, value in expected.items():
        if key not in binding or isinstance(binding[key], bool) or value != binding[key]:
            raise ValueError(f"binding mismatch for {key}")
    validate_schedule(config, task, slots)


def combine(config: dict, cells: list[dict], policies: dict[str, str]) -> dict:
    """Pool one reconciled batch of integer counts. Keep gaps visible and never fill empty rates."""
    remaining = quotas(config)
    values = {}
    for cell in cells:
        task, variant, tier = key = cell["task"], cell["variant"], cell["tier"]
        scheduled, valid, wins = (cell[k] for k in ("scheduled", "valid", "wins"))
        if (any(type(x) is not int for x in (scheduled, valid, wins))
                or remaining.pop(key, None) != scheduled or not 0 <= wins <= valid <= scheduled):
            raise ValueError("invalid or duplicate cell")
        pin = policies[task]
        if not re.fullmatch("[0-9a-f]{64}", pin) or pin == "0" * 64 or pin != cell["policy_sha256"]:
            raise ValueError("policy mismatch")
        values[key] = (scheduled, valid, wins)
    if remaining:
        raise ValueError("missing cells")
    columns = {k: [k] for k in config["tiers"]}
    columns.update({k: config["report"][k] for k in ("All-3", "All-5")})
    results = {}
    for task, spec in config["tasks"].items():
        results[task] = {}
        for column, tiers in columns.items():
            rows = [values[task, variant, tier] for variant in spec["variants"] for tier in tiers]
            scheduled, valid, wins = map(sum, zip(*rows, strict=True))
            results[task][column] = dict(scheduled=scheduled, valid=valid, wins=wins, gap=scheduled - valid,
                                         rate=Fraction(wins, valid) if valid else None)
    means = {}
    for column in columns:
        rates = [row[column]["rate"] for row in results.values()]
        means[column] = None if None in rates else sum(rates) / len(rates)
    return dict(tasks=results, mean=means)

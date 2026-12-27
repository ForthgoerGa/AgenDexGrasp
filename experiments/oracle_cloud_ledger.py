"""Owner-side verification and atomic publication of frozen cloud results."""

import fcntl
import hmac
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import oracle_cloud_eval as ev
from oracle_cloud_plan import Plan, Slot, require, unique_fields


def encode(row: dict) -> bytes:
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(not path.is_symlink() and path.read_bytes() == data, "conflicting owner record")
        return
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            require(not path.is_symlink() and path.read_bytes() == data, "conflicting owner record")


class Ledger:
    def __init__(self, output: Path, plan: Plan, dev_local: bool = False):
        require(not dev_local or plan.split == "train", "development ledger is train-only")
        self.plan, self.dev_local = plan, dev_local
        self.root = (output / "train-dev" if dev_local else output) / plan.schedule_sha256
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / "key.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            key = self.root / ".signing-key"
            require(key.exists() or not any(self.root.glob("*/started.json")), "missing owner key")
            self.key = ev.cap.signing_key(self.root)
            require(len(self.key) == 32, "invalid signing key")

    def episode(self, slot: Slot) -> Path:
        path = self.root / self.plan.receipt(slot)
        require(not path.is_symlink(), "linked episode")
        return path

    def started(self, slot: Slot) -> bool:
        path = self.episode(slot) / "started.json"
        return (path.is_file() and not path.is_symlink()
                and json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
                == ev.identity(self.plan, slot, dev_local=self.dev_local))

    def exclude(self, slot: Slot) -> None:
        directory = self.episode(slot)
        require(self.started(slot) and not (directory / "bundle").exists()
                and not (directory / "receipt.json").exists(), "ambiguous pre-control exclusion")
        row = ev.identity(self.plan, slot, dev_local=self.dev_local) | dict(status="unsettled", tick=0)
        publish(directory / ".skipped_unsettled", encode(row | dict(hmac_sha256=ev.seal(row, self.key))))

    def harvest(self, slot: Slot) -> dict | None:
        directory = self.episode(slot)
        receipt, skipped = directory / "receipt.json", directory / ".skipped_unsettled"
        target = self.root / "harvest" / f"{slot.slot:04d}.json"
        require(not receipt.is_symlink() and not skipped.is_symlink(), "linked receipt")
        if not receipt.exists() and not skipped.exists():
            require(not target.exists() and not (directory / "started.json").exists()
                    and not (directory / "bundle").exists(), "reconcile incomplete episode")
            return None
        require(receipt.exists() != skipped.exists(), "conflicting episode records")
        row = json.loads((receipt if receipt.exists() else skipped).read_bytes(), object_pairs_hook=unique_fields)
        signature = row.pop("hmac_sha256")
        require(hmac.compare_digest(signature, ev.seal(row, self.key)), "bad receipt signature")
        expected = ev.identity(self.plan, slot, dev_local=self.dev_local)
        require(expected.items() <= row.items(), "incorrect episode identity")
        if skipped.exists():
            require(row == expected | dict(status="unsettled", tick=0) and not (directory / "bundle").exists()
                    and self.started(slot), "invalid exclusion")
        else:
            require(row["status"] in ("policy_error", "win", "loss")
                    and row["bundle_sha256"] == ev.check_bundle(directory / "bundle", self.key, row),
                    "invalid bundle digest")
        signed = row | dict(hmac_sha256=signature)
        publish(target, encode(signed))
        return signed

    def collect(self, slots: tuple[Slot, ...]) -> dict[int, dict]:
        return {slot.slot: row for slot in slots if (row := self.harvest(slot)) is not None}

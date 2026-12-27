import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dg_contracts import InvalidContractError

from .audit import GENESIS_DIGEST, AuditEvent, AuditTrail
from .cost import CostRecord
from .interfaces import AttemptValidity, IsolationReport, TokenUsageRecord

_TELEMETRY_FILES = ("cost.json", "isolation.json", "validity.json", "token_turns.json")
_EPISODE_FILES = ("scene.json", "trace.npz", "audit.json")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InvalidContractError("duplicate JSON field in bundle")
    return fields


def _audit_summary(data: bytes) -> tuple[int, str]:
    audit = json.loads(data, object_pairs_hook=_unique_fields)
    rows = audit["events"] if isinstance(audit, dict) else audit
    if not isinstance(rows, list):
        raise InvalidContractError("audit events must be a list")
    events = tuple(AuditEvent(**row) for row in rows)
    if not AuditTrail.verify_chain(events):
        raise InvalidContractError("invalid audit chain")
    return len(events), events[-1].digest if events else GENESIS_DIGEST


def _manifest_body(root: Path, attempt_id: str) -> dict[str, Any]:
    files: dict[str, str] = {}
    count = 0
    tail = None
    for name in sorted(_TELEMETRY_FILES + _EPISODE_FILES):
        path = root / name
        if path.is_symlink():
            raise InvalidContractError(f"symlink in bundle: {name}")
        if name in _EPISODE_FILES and not path.exists():
            continue
        if not path.is_file():
            raise InvalidContractError(f"expected regular bundle file: {name}")
        if name == "audit.json":
            data = path.read_bytes()
            count, tail = _audit_summary(data)
            files[name] = hashlib.sha256(data).hexdigest()
        else:
            with path.open("rb") as stream:
                files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "files": files,
        "audit_event_count": count,
        "audit_tail_digest": tail,
    }


def _atomic_write(path: Path, content: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_telemetry_bundle(
    directory: Path | str,
    *,
    attempt_id: str,
    cost_record: CostRecord,
    isolation_report: IsolationReport,
    validity: AttemptValidity,
    token_turns: tuple[TokenUsageRecord, ...] = (),
    signing_key: bytes | None = None,
) -> dict[str, Any]:
    if signing_key is not None and not signing_key:
        raise InvalidContractError("signing_key must be non-empty when provided")
    root = Path(directory)
    documents = {
        "cost.json": _canonical_json(asdict(cost_record)),
        "isolation.json": _canonical_json(asdict(isolation_report)),
        "validity.json": _canonical_json(asdict(validity)),
        "token_turns.json": _canonical_json([asdict(turn) for turn in token_turns]),
    }
    root.mkdir(parents=True, exist_ok=True)
    for name in (*documents, "manifest.json"):
        path = root / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise InvalidContractError(f"expected regular bundle file: {name}")
    for name, content in documents.items():
        _atomic_write(root / name, content)
    manifest = _manifest_body(root, attempt_id)
    manifest["hmac_sha256"] = (
        hmac.new(signing_key, _canonical_json(manifest), "sha256").hexdigest()
        if signing_key is not None else None
    )
    _atomic_write(root / "manifest.json", _canonical_json(manifest))
    return manifest


def verify_bundle_manifest(directory: Path | str, *, signing_key: bytes | None = None) -> bool:
    root = Path(directory)
    try:
        if signing_key is not None and not signing_key:
            return False
        path = root / "manifest.json"
        if path.is_symlink() or not path.is_file():
            return False
        body = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
        if not isinstance(body, dict) or not isinstance(body.get("attempt_id"), str):
            return False
        signature = body.pop("hmac_sha256")
        encoded = _canonical_json(body)
        if signing_key is not None:
            expected = hmac.new(signing_key, encoded, "sha256").hexdigest()
            if not isinstance(signature, str) or not hmac.compare_digest(expected, signature):
                return False
        elif signature is not None:
            return False
        return encoded == _canonical_json(_manifest_body(root, body["attempt_id"]))
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return False


def load_cost_record(directory: Path | str) -> CostRecord:
    path = Path(directory) / "cost.json"
    if path.is_symlink() or not path.is_file():
        raise InvalidContractError("expected regular cost.json file")
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
    if not isinstance(data, dict):
        raise InvalidContractError("cost.json must be a JSON object")
    raw_tiers = data.get("license_tiers", ())
    if not isinstance(raw_tiers, (list, tuple)) or not all(isinstance(t, str) for t in raw_tiers):
        raise InvalidContractError("license_tiers must be a sequence of strings")
    data["license_tiers"] = tuple(raw_tiers)
    return CostRecord(**data)

import hashlib
import hmac
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from dg_contracts import (
    BoundaryViolationError,
    ExecutionMode,
    InvalidContractError,
    ObservationTrack,
    Pose7D,
    TaskId,
)
from dg_records import (
    AUDIT_EVENT_KINDS,
    GENESIS_DIGEST,
    AttemptValidity,
    AuditTrail,
    CostLedger,
    CostRecord,
    EnforcementMode,
    IsolationReport,
    IsolationTier,
    MeteringProvenance,
    TokenUsageRecord,
    TrainingExportGate,
    TrustedEpisodeRecord,
    TrustedMcpBroker,
    TrustedMcpServer,
    compute_event_digest,
    load_cost_record,
    save_telemetry_bundle,
    verify_bundle_manifest,
)


def _sample_record(split_name: str = "train", track: ObservationTrack = ObservationTrack.V_M) -> TrustedEpisodeRecord:
    t_steps = 10
    q = np.zeros((t_steps, 1, 4), dtype=np.float64)
    poses = np.zeros((t_steps, 1, 7), dtype=np.float64)
    poses[:, :, 3] = 1.0
    poses[:, 0, 2] = np.linspace(0.05, 0.22, t_steps)
    forces = np.zeros((t_steps, 2, 3), dtype=np.float64)
    forces[:, :, 2] = 2.0
    spawn = poses[0].copy()
    verts = (np.array([[-0.02, -0.02, -0.02], [0.02, 0.02, 0.02]], dtype=np.float64),)
    trail = AuditTrail("camp_1", "sub_1", "ep_1")
    trail.append(0, "reset", {"ok": True})
    trail.append(9, "end", {"reason": "done"})
    return TrustedEpisodeRecord(
        episode_id="ep_1",
        task_id=TaskId.T1,
        track=track,
        mode=ExecutionMode.FROZEN_POLICY,
        split_name=split_name,
        split_digest="sha256_split",
        seed_commitment="sha256_seed",
        asset_ids=("tier0_cube_01",),
        family_ids=("fam_cube",),
        embodiment_ids=("xarm7_xhand_2camfe_right",),
        urdf_sha256s=("ff90e92654",),
        target_indices=(0,),
        forbidden_indices=(),
        protected_indices=(),
        table_height_m=0.0,
        hz=120.0,
        hold_s=0.05,
        q=q,
        object_poses=poses,
        link_forces_n=forces,
        link_names=("right_hand_thumb_link", "right_hand_index_link"),
        object_vertices_local=verts,
        spawn_poses=spawn,
        observations_sent=({"obs_seq": 0},),
        actions_applied=({"action_id": "a0"},),
        termination_reason="horizon_reached",
        robot_base_poses=(Pose7D((0.0, -0.5, 0.0), (1.0, 0.0, 0.0, 0.0)),),
        robot_joint_names=(("j1", "j2", "j3", "j4"),),
        object_names=("cube",),
        events=trail.events,
    )


class RecordsTest(unittest.TestCase):
    def test_audit_kinds_and_nested_payload_snapshot(self) -> None:
        self.assertIsInstance(AUDIT_EVENT_KINDS, frozenset)
        self.assertEqual(AUDIT_EVENT_KINDS, {
            "reset", "observation", "action", "give_up", "termination", "tool_call",
            "tool_denied", "llm_usage", "agent_behavior", "sandbox_violation", "lifecycle",
        })
        trail = AuditTrail("camp", "sub", "ep")
        payload = {"turns": [{"cost": 1.0}]}
        event = trail.append(0, "llm_usage", payload)
        payload["turns"][0]["cost"] = 2.0
        self.assertEqual(event.payload, {"turns": [{"cost": 1.0}]})
        self.assertTrue(AuditTrail.verify_chain(trail.events))

    def test_nonfinite_audit_payload_does_not_advance_chain(self) -> None:
        trail = AuditTrail("camp", "sub", "ep")
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(InvalidContractError):
                trail.append(0, "action", {"args": [value]})
        self.assertEqual(trail.events, ())

    def test_audit_chain_integrity(self):
        trail = AuditTrail("camp", "sub", "ep")
        e0 = trail.append(0, "reset", {"x": 1})
        e1 = trail.append(5, "action", {"a": "ok"})
        self.assertTrue(AuditTrail.verify_chain((e0, e1)))
        with self.assertRaises(InvalidContractError):
            trail.append(3, "backwards", {})
        bad_events = (e1, e0)
        self.assertFalse(AuditTrail.verify_chain(bad_events))

    def test_boolean_timing_in_saved_bundle_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _sample_record().save_bundle(tmp)
            path = root / "scene.json"
            scene = json.loads(path.read_text(encoding="utf-8"))
            for key in ("fps", "hold_s"):
                with self.subTest(key=key):
                    path.write_text(json.dumps({**scene, key: True}), encoding="utf-8")
                    with self.assertRaises(InvalidContractError):
                        TrustedEpisodeRecord.load_bundle(root)

    def test_episode_bundle_roundtrip(self):
        rec = _sample_record()
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = rec.save_bundle(Path(tmp) / "ep_1")
            loaded = TrustedEpisodeRecord.load_bundle(bundle_dir)
            self.assertEqual(loaded.episode_id, rec.episode_id)
            self.assertEqual(loaded.target_indices, rec.target_indices)
            self.assertTrue(np.allclose(loaded.q, rec.q))
            self.assertTrue(np.allclose(loaded.object_poses, rec.object_poses))
            self.assertEqual(len(loaded.events), 2)

    def test_load_legacy_pilot_bundle_synthetics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "legacy_t5"
            root.mkdir()
            (root / "scene.json").write_text(
                '{"task": 5, "fps": 120, "table_z": 0.0, "objects": [{"name": "a", "parts": [{"shape": "box", "size": [0.04, 0.04, 0.04], "pose": [0, 0, 0, 1, 0, 0, 0]}]}, {"name": "b", "parts": [{"shape": "box", "size": [0.04, 0.04, 0.04], "pose": [0, 0, 0, 1, 0, 0, 0]}]}]}',
                encoding="utf-8",
            )
            (root / "metrics.json").write_text('{"success": true, "hold_s": 0.1}', encoding="utf-8")
            poses = np.zeros((20, 2, 7), dtype=np.float64)
            poses[:, :, 3] = 1.0
            poses[:, :, 0] = 0.4
            poses[:, :, 2] = 0.2
            cf = np.zeros((20, 2, 3, 3), dtype=np.float64)
            cf[:, :, :2, 2] = 1.5
            np.savez(
                root / "trace.npz",
                q=np.zeros((20, 1, 19), dtype=np.float64),
                objects=poses,
                contact_forces_N=cf,
                pair_forces_N=np.zeros((20, 2, 2, 3), dtype=np.float64),
                contact_links=np.asarray(["right_hand_thumb_tip", "right_hand_palm_link", "other_block"]),
            )
            rec = TrustedEpisodeRecord.load_legacy_pilot_bundle(root)
            self.assertEqual(rec.task_id, TaskId.T5)
            self.assertEqual(rec.target_indices, (0, 1))
            self.assertEqual(rec.link_names, ("right_hand_thumb_tip", "right_hand_palm_link"))
            self.assertIn("t5_body_hand_contact_n", rec.task_metadata)

    def test_cost_ledger_and_training_export_gate(self):
        ledger = CostLedger()
        c1 = CostRecord(1, 120, 0.01, "RTX_4080", 100, 50, 20, 0.02, 1.5, 0, 0.0, train_eligible=True, license_tiers=("tier0",))
        c2 = CostRecord(2, 240, 0.02, "RTX_4080", 200, 100, 0, 0.04, 3.0, 1, 2.0, train_eligible=False, license_tiers=("tier0",))
        ledger.record(c1)
        ledger.record(c2)
        summary = ledger.summarize()
        self.assertEqual(summary["simulator_episodes"], 3)
        self.assertEqual(summary["human_interventions"], 1)

        rec_ok = _sample_record("train", ObservationTrack.V_M)
        exported = TrainingExportGate.authorize_export(rec_ok, c1, {"tier0", "tier1"})
        self.assertFalse(exported["privileged_distillation_only"])

        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(rec_ok, c2, {"tier0"})
        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(_sample_record("sealed-test", ObservationTrack.V_M), c1, {"tier0"})
        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(_sample_record("train", ObservationTrack.G1), c1, {"tier0"}, allow_privileged=False)
        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(rec_ok, c1, {"tier1"})
        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(_sample_record("train", ObservationTrack.ORACLE_CLOUD), c1, {"tier0"})
        refused = replace(c1, isolation_tier=IsolationTier.REFUSED.value)
        with self.assertRaises(BoundaryViolationError):
            TrainingExportGate.authorize_export(rec_ok, refused, {"tier0"}, allow_privileged=True)


class TelemetryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cost = CostRecord(
            1, 120, 0.01, "GPU", 100, 50, 20, 0.02, 1.5, 0, 0.0, None, None, True, ("tier0",),
            llm_tokens_reasoning=12, llm_tokens_cache_write=4, tool_calls_total=3,
            tool_calls_denied=1, attempt_id="a1", isolation_tier="namespace_strict",
            metering_provenance="trusted_proxy", enforcement_mode="hard_cap",
        )
        self.report = IsolationReport(
            IsolationTier.NAMESPACE_STRICT, True, True, True, True, True, 5, True,
            capabilities={"namespaces": ["net", "pid"]},
        )
        self.validity = AttemptValidity("a1", True, "", self.report.tier, MeteringProvenance.TRUSTED_PROXY)
        self.turn = TokenUsageRecord(
            0, "proxy", "model", 100, 50, 20, 4, 12, 0.02, 80.0,
            MeteringProvenance.TRUSTED_PROXY, EnforcementMode.HARD_CAP,
        )

    def _save(self, root: Path, key: bytes | None = None) -> dict[str, Any]:
        return save_telemetry_bundle(
            root, attempt_id="a1", cost_record=self.cost, isolation_report=self.report,
            validity=self.validity, token_turns=(self.turn,), signing_key=key,
        )

    def test_mcp_protocols_are_runtime_checkable(self) -> None:
        class Server:
            def call_tool(self, name: str, arguments: dict[str, Any], token: str) -> Any:
                return arguments

            def handle(self, request: dict[str, Any], token: str | None = None) -> dict[str, Any] | None:
                return request

        class Broker:
            socket_path = Path("broker.sock")

            def start(self) -> Path:
                return self.socket_path

            def close(self) -> None:
                pass

        server = Server()
        broker = Broker()
        self.assertIsInstance(server, TrustedMcpServer)
        self.assertIsInstance(broker, TrustedMcpBroker)
        self.assertNotIsInstance(server, TrustedMcpBroker)
        self.assertNotIsInstance(broker, TrustedMcpServer)

    def test_turn_and_cost_counts_reject_negative_fractional_and_boolean_values(self) -> None:
        for record, names in (
            (self.turn, ("turn_id", "input_tokens", "output_tokens", "cached_read_tokens",
                         "cache_write_tokens", "reasoning_tokens")),
            (self.cost, ("llm_tokens_reasoning", "llm_tokens_cache_write", "tool_calls_total",
                         "tool_calls_denied", "token_discrepancy")),
        ):
            for name in names:
                for value in (-1, 0.5, True):
                    with self.subTest(name=name, value=value), self.assertRaises(InvalidContractError):
                        replace(record, **{name: value})

    def test_turn_backend_cost_and_latency_validation(self) -> None:
        turn = TokenUsageRecord(0, "cli", "model", 0, 0)
        self.assertIsNone(turn.cost_usd)
        self.assertEqual(turn.provenance, MeteringProvenance.NONE)
        self.assertEqual(turn.enforcement, EnforcementMode.NONE)
        with self.assertRaises(InvalidContractError):
            replace(turn, backend="")
        with self.assertRaises(InvalidContractError):
            replace(turn, latency_ms=None)
        for name in ("cost_usd", "latency_ms"):
            for value in (-0.1, float("inf"), float("-inf"), float("nan"), True, "1"):
                with self.subTest(name=name, value=value), self.assertRaises(InvalidContractError):
                    replace(turn, **{name: value})

    def test_ledger_reports_breakdowns_and_unknown_cost(self) -> None:
        ledger = CostLedger()
        ledger.record(self.cost)
        self.assertIs(ledger.summarize()["llm_cost_all_known"], True)
        ledger.record(replace(self.cost, llm_cost_known=False, llm_cost_usd=0.0))
        summary = ledger.summarize()
        self.assertEqual(summary["llm_tokens_reasoning"], 24)
        self.assertEqual(summary["llm_tokens_cache_write"], 8)
        self.assertEqual(summary["tool_calls_total"], 6)
        self.assertEqual(summary["tool_calls_denied"], 2)
        self.assertEqual(summary["llm_cost_usd"], 0.02)
        self.assertIs(summary["llm_cost_all_known"], False)

    def test_signed_episode_bundle_matches_independent_digests_and_hmac(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = _sample_record()
            root = record.save_bundle(Path(tmp) / "ep_1")
            manifest = self._save(root, b"test-key")
            self.assertEqual(json.loads((root / "manifest.json").read_bytes()), manifest)
            names = sorted(("scene.json", "trace.npz", "audit.json", "cost.json",
                            "isolation.json", "validity.json", "token_turns.json"))
            self.assertEqual(list(manifest["files"]), names)
            for name in names:
                digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
                self.assertEqual(manifest["files"][name], digest)
            self.assertEqual(manifest["attempt_id"], "a1")
            self.assertEqual(manifest["audit_event_count"], 2)
            self.assertEqual(manifest["audit_tail_digest"], record.events[-1].digest)
            signature = manifest.pop("hmac_sha256")
            body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(signature, hmac.digest(b"test-key", body, "sha256").hex())
            self.assertTrue(verify_bundle_manifest(str(root), signing_key=b"test-key"))
            self.assertFalse(verify_bundle_manifest(root, signing_key=b"wrong"))
            self.assertEqual(load_cost_record(str(root)), self.cost)
            self.assertEqual(json.loads((root / "isolation.json").read_bytes())["tier"], "namespace_strict")
            self.assertEqual(json.loads((root / "validity.json").read_bytes())["metering_provenance"], "trusted_proxy")
            self.assertEqual(json.loads((root / "token_turns.json").read_bytes()), [asdict(self.turn)])
            path = root / "manifest.json"
            path.write_bytes(b'{"attempt_id":"other",' + path.read_bytes()[1:])
            self.assertFalse(verify_bundle_manifest(root, signing_key=b"test-key"))
            path.write_bytes(body)
            self.assertFalse(verify_bundle_manifest(root, signing_key=b"test-key"))

    def test_unsigned_telemetry_only_and_empty_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "telemetry"
            self.assertFalse(verify_bundle_manifest(root))
            manifest = save_telemetry_bundle(
                str(root), attempt_id="a1", cost_record=self.cost,
                isolation_report=self.report, validity=self.validity,
            )
            self.assertIsNone(manifest["hmac_sha256"])
            self.assertEqual(json.loads((root / "token_turns.json").read_bytes()), [])
            self.assertTrue(verify_bundle_manifest(root))
            self.assertFalse(verify_bundle_manifest(root, signing_key=b"test-key"))
            (root / "audit.json").write_bytes(b'{"events":[]}')
            self.assertFalse(verify_bundle_manifest(root))
            manifest = self._save(root)
            self.assertEqual(manifest["audit_event_count"], 0)
            self.assertEqual(manifest["audit_tail_digest"], GENESIS_DIGEST)
            self.assertTrue(verify_bundle_manifest(root))

    def test_nonfinite_raw_usage_is_rejected_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.turn = replace(self.turn, raw_usage={"provider": [float("nan")]})
            with self.assertRaises(ValueError):
                self._save(Path(tmp))
            self.assertFalse(verify_bundle_manifest(tmp))

    def test_missing_modified_or_unlisted_files_fail_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _sample_record().save_bundle(Path(tmp) / "ep_1")
            manifest = self._save(root)
            for name in manifest["files"]:
                with self.subTest(name=name):
                    path = root / name
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    self.assertFalse(verify_bundle_manifest(root))
                    path.unlink()
                    self.assertFalse(verify_bundle_manifest(root))
                    path.write_bytes(original)
            manifest["files"].pop("audit.json")
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertFalse(verify_bundle_manifest(root))

    def test_malformed_manifest_and_audit_metadata_fail_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _sample_record().save_bundle(Path(tmp) / "ep_1")
            manifest = self._save(root)
            for body in (
                b"{", b"[]", b"{}", b"null", b"\xff",
                json.dumps(dict(manifest, audit_event_count=1)).encode(),
                json.dumps(dict(manifest, audit_tail_digest=GENESIS_DIGEST)).encode(),
            ):
                with self.subTest(body=body):
                    (root / "manifest.json").write_bytes(body)
                    self.assertFalse(verify_bundle_manifest(root))

    def test_rehashed_audit_with_disconnected_events_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _sample_record().save_bundle(Path(tmp) / "ep_1")
            manifest = self._save(root)
            audit_path = root / "audit.json"
            audit = json.loads(audit_path.read_bytes())
            last = audit["events"][-1]
            last.pop("digest")
            last["prev_digest"] = GENESIS_DIGEST
            last["digest"] = compute_event_digest(**last)
            manifest["audit_tail_digest"] = last["digest"]
            for data in (json.dumps(audit).encode(), b'{"events":[{}]}', b"invalid"):
                with self.subTest(data=data):
                    audit_path.write_bytes(data)
                    manifest["files"]["audit.json"] = hashlib.sha256(data).hexdigest()
                    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    self.assertFalse(verify_bundle_manifest(root))

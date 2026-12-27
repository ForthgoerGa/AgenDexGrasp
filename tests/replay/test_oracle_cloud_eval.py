"""Exercise split, reset and interrupted receipt checks with synthetic objects."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import oracle_cloud_eval as ev
from dg_contracts import BoundaryViolationError
from test_oracle_cloud_plan import parse, schedule


class FrozenCloudChecks(unittest.TestCase):
    def test_sealed_catalog_needs_owner_permission_even_after_manifest_validation(self):
        plan = parse(schedule(split="sealed-test"), allow_sealed_test=True)
        with patch.object(ev, "load_sealed_registry") as load, self.assertRaises(BoundaryViolationError):
            ev.owned_catalog(plan, allow_sealed_test=False)
        load.assert_not_called()

    def test_training_pool_rejects_development_and_cross_partition_companions(self):
        with patch.object(ev, "compute_cap_train_fold", return_value=2):
            self.assertFalse(ev.in_partition(SimpleNamespace(group_id="fixture", split_name="train"), "train"))
        with patch.object(ev, "compute_cap_train_fold", return_value=3):
            asset = SimpleNamespace(group_id="fixture", split_name="train")
            self.assertTrue(ev.in_partition(asset, "train"))
            self.assertFalse(ev.in_partition(asset, "sealed-test"))

    def test_box_and_dense_keep_exact_threshold_and_reject_layout_drift(self):
        scene = SimpleNamespace(target_indices=(0,), task_metadata={"tier": "dense", "variant": "box_standard"})
        for task, variant in (("T3", "dense"), ("T7_in_box", "box_standard")):
            for x, allowed in ((.01999, False), (.02, True)):
                scene.objects = ({"bbox_extents_m": (x, .03, .06)},)
                self.assertEqual(ev.eligible(task, variant, scene, None), allowed)
            with self.assertRaises(BoundaryViolationError):
                ev.eligible(task, "wrong", scene, None)

    def test_frozen_projection_rechecks_settled_scene_before_reading_surfaces(self):
        plan = parse(schedule("T7_in_cabinet"))
        bound = ev.FrozenScene(plan, plan.slots[0], None, (), None)
        bound.scene = SimpleNamespace(track=ev.CLOUD, mode=ev.MODE, split_name="train")
        sim = Mock()
        sim.get_state.return_value.tick = 0
        projector = ev.FrozenSurface(bound, sim)
        with patch.object(ev, "eligible", return_value=False) as check, self.assertRaises(BoundaryViolationError):
            projector.bind_episode(bound.scene, bound.slot.seed)
        check.assert_called_once()
        self.assertIsNone(projector.scene)

    def test_training_endpoint_still_denies_sealed_cloud(self):
        projection = ev.SurfaceProjector(Mock())
        with self.assertRaises(BoundaryViolationError):
            projection.bind_episode(SimpleNamespace(track=ev.CLOUD, split_name="sealed-test"), 1)

    def test_uncertain_delivery_requires_reconciliation(self):
        plan = parse(schedule())
        run = Mock(side_effect=TimeoutError())
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(TimeoutError):
                ev.run_slot(Path(root), plan, plan.slots[0], run, b"fixture")
            with self.assertRaises(FileExistsError):
                ev.run_slot(Path(root), plan, plan.slots[0], run, b"fixture")
            self.assertEqual(run.call_count, 1)

    def test_policy_failure_is_retained_and_never_reattempted(self):
        plan = parse(schedule())
        slot = plan.slots[0]

        def fail(directory):
            directory.mkdir()
            return {"status": "policy_error"}

        with tempfile.TemporaryDirectory() as root, patch.object(ev, "check_bundle", return_value="1" * 64):
            folder = Path(root)
            ev.run_slot(folder, plan, slot, fail, b"fixture")
            ev.run_slot(folder, plan, slot, self.fail, b"fixture")
            path = folder / plan.receipt(slot) / "receipt.json"
            receipt = json.loads(path.read_bytes())
            self.assertEqual(receipt["status"], "policy_error")
            self.assertNotIn(slot.asset_id, path.read_text())
            path.write_text(json.dumps(receipt | {"status": "win"}))
            with self.assertRaises(BoundaryViolationError):
                ev.run_slot(folder, plan, slot, self.fail, b"fixture")

    def test_wrong_bundle_or_missing_signature_cannot_resume(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "manifest.json").write_text("{}")
            with self.assertRaises(BoundaryViolationError):
                ev.check_bundle(path, b"fixture", {"attempt_id": "one"})
            (path / "manifest.json").write_text('{"attempt_id":"two","audit_event_count":17}')
            with patch.object(ev, "verify_bundle_manifest", return_value=True), self.assertRaises(BoundaryViolationError):
                ev.check_bundle(path, b"fixture", {"attempt_id": "one"})

    def test_tier0_surface_parity_at_reset_and_after_motion(self):
        from dataclasses import replace
        import trimesh as tm
        from dg_assets import AssetRegistry
        from dg_sim import DeterministicCpuSimBackend
        from dg_tasks import TaskCompiler

        source = TaskCompiler(AssetRegistry.load_tier0_catalog()).compile_episode(
            ev.TaskId.T5, "tier0", 0, ev.CLOUD, ev.MODE)
        sim = DeterministicCpuSimBackend()
        initial = sim.cold_reset(source)
        table = tm.creation.box((1.6, 1.6, .07)).apply_translation((0., 0., source.table_height_m - .035))
        scene = SimpleNamespace(**vars(source), workbench_meshes={"Worktop": table})
        surface = lambda obj: tm.creation.box(obj["bbox_extents_m"])
        reference = ev.SurfaceProjector(surface)
        spec = reference.bind_episode(scene, 0)
        binding = SimpleNamespace(scene=scene, surface=surface, slot=SimpleNamespace(seed=0, variant="pair"),
                                  plan=SimpleNamespace(split="tier0", task="T5"))
        worker = ev.FrozenSurface(binding, sim)
        with patch.object(ev, "eligible", return_value=True):
            self.assertEqual(worker.bind_episode(scene, 0), spec)
        poses = list(initial.object_poses)
        idx = scene.target_indices[0]
        poses[idx] = replace(poses[idx], xyz_m=(.1, .1, .35))
        moved = replace(initial, tick=4, object_poses=tuple(poses))
        frames = []
        for seq, state in enumerate((initial, moved)):
            expected = reference.project(scene, state, seq, spec.budget)
            observed = worker.project(scene, state, seq, spec.budget)
            self.assertEqual(expected.sensors, observed.sensors)
            self.assertFalse(observed.objects or observed.uncertainty)
            frames.append(observed)
        self.assertNotEqual(frames[0].sensors[0].digest, frames[1].sensors[0].digest)

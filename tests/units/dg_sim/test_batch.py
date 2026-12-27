import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

from dg_assets import AssetRegistry
from dg_contracts import BoundaryViolationError, InvalidContractError
from dg_records import TrustedSimBackend
from dg_sim import BatchSimBackend, DeterministicCpuSimBackend, IsolatedBatchBackend
from dg_sim.batch import _isaac
from test_sim import _build_scene


class _RestrictedMass:
    def __float__(self) -> float:
        raise BoundaryViolationError("restricted mass")


class BatchTest(unittest.TestCase):
    def test_slot_order_single_sim_parity_and_independent_histories(self) -> None:
        registry = AssetRegistry.load_tier0_catalog()
        first = _build_scene(registry, episode_id="first")
        second = _build_scene(registry, episode_id="second", bimanual=True)
        scenes = (first, second)
        targets = tuple(scene.initial_robot_q for scene in scenes)
        refs = (DeterministicCpuSimBackend(), DeterministicCpuSimBackend())
        with IsolatedBatchBackend("cpu", 2) as batch:
            self.assertIsInstance(batch, BatchSimBackend)
            a, b = batch.slot(0), batch.slot(1)
            self.assertIsInstance(a, TrustedSimBackend)
            self.assertEqual(batch.reset_batch(scenes), tuple(r.cold_reset(s) for r, s in zip(refs, scenes)))
            states = batch.step_batch(targets, 4)
            self.assertEqual(states, tuple(r.step(q, 4) for r, q in zip(refs, targets)))
            self.assertEqual(batch.get_states(), states)
            with ThreadPoolExecutor(max_workers=2) as threads:
                reset = threads.submit(a.cold_reset, first)
                step = threads.submit(b.step, targets[1], 2)
                self.assertEqual(reset.result().tick, 0)
                self.assertEqual(step.result().tick, 6)
            self.assertEqual(a.get_state().tick, 0)
            self.assertEqual(a.export_record(first, (), (), "done").q.shape[0], 1)
            record = b.export_record(second, (), (), "done")
            record.validate()
            self.assertEqual(record.episode_id, second.episode_id)
            self.assertEqual(record.q.shape[0], 7)
        batch.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            a.get_state()

    def test_bad_inputs_and_slot_failure_do_not_mix_responses(self) -> None:
        for engine, size in (("newton", 1), ("cpu", 0), ("cpu", True)):
            with self.assertRaises(ValueError):
                IsolatedBatchBackend(engine, size)
        scene = _build_scene(AssetRegistry.load_tier0_catalog())
        with IsolatedBatchBackend("cpu", 2) as batch:
            for index in (-1, 2, True):
                with self.assertRaises(IndexError):
                    batch.slot(index)
            with self.assertRaises(ValueError):
                batch.reset_batch((scene,))
            with self.assertRaisesRegex(InvalidContractError, "slot 0"):
                batch.get_states()
            with self.assertRaisesRegex(InvalidContractError, "slot 1"):
                batch.reset_batch((scene, replace(scene, objects=())))
            self.assertEqual(batch.slot(0).get_state().tick, 0)
            batch.slot(1).cold_reset(scene)
            with self.assertRaises(ValueError):
                batch.step_batch((scene.initial_robot_q,), 3)
            self.assertEqual([s.tick for s in batch.get_states()], [0, 0])
            with self.assertRaisesRegex(InvalidContractError, "slot 0"):
                batch.step_batch(((), scene.initial_robot_q), 1)
            self.assertEqual([s.tick for s in batch.get_states()], [0, 1])

    def test_worker_errors_keep_their_types_and_slot_close_is_idempotent(self) -> None:
        scene = _build_scene(AssetRegistry.load_tier0_catalog())
        with IsolatedBatchBackend("cpu", 1) as batch:
            slot = batch.slot(0)
            for mass, error in ((_RestrictedMass(), BoundaryViolationError), ("invalid", ValueError)):
                obj = dict(scene.objects[0], hidden_props={"mass_kg": mass})
                with self.assertRaisesRegex(error, "slot 0 cold_reset") as caught:
                    slot.cold_reset(replace(scene, objects=(obj, *scene.objects[1:])))
                self.assertIs(type(caught.exception), error)
            self.assertEqual(slot.cold_reset(scene).tick, 0)
            slot.close()
            slot.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                slot.get_state()

    def test_worker_exit_does_not_stop_other_slots(self) -> None:
        scene = _build_scene(AssetRegistry.load_tier0_catalog())
        with IsolatedBatchBackend("cpu", 2) as batch:
            batch.reset_batch((scene, scene))
            first, second = batch._slots
            self.assertNotEqual(first._process.pid, second._process.pid)
            first._process.terminate()
            first._process.join(timeout=5)
            with self.assertRaisesRegex(RuntimeError, "slot 0 disconnected"):
                batch.get_states()
            self.assertEqual(batch.slot(1).step(scene.initial_robot_q, 1).tick, 1)

    def test_isaac_factory_closes_rig_before_app_on_failure(self) -> None:
        with patch("dg_sim.batch.launch_headless_app") as launch, patch("dg_sim.batch.IsaacPhysxBackend") as driver:
            order = []
            launch.return_value.close.side_effect = lambda: order.append("app")
            driver.return_value.close.side_effect = lambda: order.append("rig")
            with self.assertRaisesRegex(RuntimeError, "failed"), ExitStack() as resources:
                _isaac(resources)
                raise RuntimeError("failed")
            launch.assert_called_once_with()
            driver.assert_called_once_with(app=launch.return_value)
            self.assertEqual(order, ["rig", "app"])

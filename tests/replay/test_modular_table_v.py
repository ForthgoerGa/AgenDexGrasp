import hashlib
import sys
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "experiments"), str(Path(__file__).resolve().parent)]
import modular_eval as m
import modular_table_v as table
from test_modular_eval import fixture


def projection(config, task):
    spec = config["tasks"][task]
    freeze, split, screen, roster = fixture(spec["task"])
    if spec.get("strict_box_seen"):
        screen["strict_box_seen"] = True
    freeze = replace(freeze, screening_sha256=m.digest(screen), t5_recipe=spec.get("recipe"))
    rows = m.schedule(freeze, split, screen, roster)
    variants = {v: k for k, v in spec["variants"].items()}
    tiers = {v[0]: k for k, v in config["tiers"].items()}
    return [dict(position=i, index=r.index, rig=r.rig, seed=r.seed, tier=tiers[r.tier],
                 variant=variants[r.bucket]) for i, r in enumerate(rows)]


class TableVTest(unittest.TestCase):
    def setUp(self):
        self.config = table.load_settings(hashlib.sha256(table.SETTINGS.read_bytes()).hexdigest())
        self.policies = {t: m.digest(t) for t in self.config["tasks"]}
        self.cells = [dict(task=t, variant=v, tier=k, scheduled=n, valid=n, wins=n,
                           policy_sha256=self.policies[t]) for (t, v, k), n in table.quotas(self.config).items()]

    def test_all_five_synthetic_schedules_preserve_the_45_cell_budget(self):
        self.assertEqual(len(self.cells), 45)
        self.assertEqual(sum(c["scheduled"] for c in self.cells), 7500)
        for task, spec in self.config["tasks"].items():
            rows = projection(self.config, task)
            self.assertEqual(len(rows), 1500)
            with self.assertRaisesRegex(ValueError, "schedule digest"):
                table.validate_schedule(self.config, task, rows)
            spec["schedule_sha256"] = m.digest(rows)
            table.validate_schedule(self.config, task, rows)

    def test_schedule_rejects_duplicate_initial_seeds_and_unpaired_extensions(self):
        rows = projection(self.config, "Cabinet")
        rows[1000]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "paired scene"):
            table.validate_schedule(self.config, "Cabinet", rows)
        rows[1]["seed"] = rows[0]["seed"]
        with self.assertRaisesRegex(ValueError, "initial seed"):
            table.validate_schedule(self.config, "Cabinet", rows)

    def test_binding_rejects_profile_and_roster_drift(self):
        config = self.config
        task = "Cabinet"
        spec = config["tasks"][task]
        rows = projection(config, task)
        spec["schedule_sha256"] = m.digest(rows)
        binding = dict(task=task, track="G1", engine="isaac", partition="sealed-test",
                       profile="cabinet-front-half-v3", recipe=None, hold_s=1, wall_s=240,
                       attempt_limit=m.LIMIT, roster=config["rosters"]["full"][1],
                       screening=config["screening_sha256"]["full"], split=config["split_sha256"],
                       schedule_sha256=m.digest(rows))
        table.verify_binding(config, task, binding, rows)
        for field, value in (("profile", "cabinet-clearance60-v2"), ("roster", "f" * 64),
                             ("recipe", "t5-pair-v1"), ("partition", "train"), ("task", "Box")):
            with self.assertRaisesRegex(ValueError, field):
                table.verify_binding(config, task, dict(binding, **{field: value}), rows)

    def test_pin_is_checked_before_loading(self):
        with self.assertRaisesRegex(ValueError, "settings digest"):
            table.load_settings("0" * 64)

    def test_combined_rates_use_valid_counts_then_equal_task_weights(self):
        cell = next(r for r in self.cells if (r["task"], r["variant"], r["tier"]) == ("T3", "ultra", "seen"))
        cell.update(wins=0, valid=100)
        report = table.combine(self.config, self.cells, self.policies)
        row = report["tasks"]["T3"]
        self.assertEqual(row["seen"]["gap"], 150)
        self.assertEqual(row["seen"]["rate"], Fraction(250, 350))
        self.assertEqual(row["All-3"]["rate"], Fraction(750, 850))
        self.assertEqual(row["All-5"]["rate"], Fraction(1250, 1350))
        self.assertEqual(report["mean"]["seen"], (4 + Fraction(250, 350)) / 5)

    def test_empty_rates_stay_empty_and_invalid_inputs_fail(self):
        for cell in self.cells:
            cell.update(wins=0, valid=0)
        report = table.combine(self.config, self.cells, self.policies)
        self.assertIsNone(report["mean"]["All-5"])
        self.assertIsNone(report["tasks"]["Box"]["seen"]["rate"])
        for cells in (self.cells[:-1], self.cells * 2,
                      [dict(self.cells[0], wins=True), *self.cells[1:]],
                      [dict(self.cells[0], policy_sha256="a" * 64), *self.cells[1:]]):
            with self.assertRaises(ValueError):
                table.combine(self.config, cells, self.policies)


if __name__ == "__main__":
    unittest.main()

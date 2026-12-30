"""Calibration of the observation and contact evidence interfaces."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from test_wrap import evidence
from v426 import contact, evaluate
from v426.evidence import engagement, grade_capture


class CaptureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "last.npz"

    def samples(self, hand="XHand", steps=480):
        name, loads, table, bottom, q, reference, _ = evidence(hand, steps)
        values = np.zeros((121, 9))
        values[:, :2] = [0.14, 1.0]
        values[:, [2, 3, 5, 6, 7]] = [8.0, 8.0, 45.0, 8.0, 8.0]
        return dict(
            metrics=values,
            loads=loads,
            bottom=bottom,
            table=table,
            q=q,
            reference=reference,
            xyz=np.tile([0.0, 0.0, 0.14], (steps + 1, 1)),
            rot=np.tile(np.eye(3), (steps + 1, 1, 1)),
            clearance=np.full((121, 2), 0.14),
        )

    def score(self, hand="XHand", **record):
        np.savez(self.path, **record)
        return grade_capture(hand, self.path)

    def test_both_grades_and_visible_new_contact(self):
        for hand in ("XHand", "Shadow", "Wuji"):
            a = self.samples(hand, 620)
            r = self.score(hand, **a)
            self.assertTrue(r["ok"] and r["legacy"]["ok"])
            self.assertEqual(r["engagement"], dict(visible=[2], first_contact=[2]))
            # A brief touch before separation rules out a first contact.
            a["loads"][262, 2, 0] = 0.55
            changed = self.score(hand, **a)
            self.assertTrue(changed["ok"])
            self.assertEqual(changed["engagement"], dict(visible=[2], first_contact=[]))

    def test_retry_uses_only_its_own_observations_and_commands(self):
        a = self.samples()
        baseline = self.score(**a)
        a["retry_start"] = np.int64(1123)
        a["reference"] = np.vstack([np.full((1123, 19), 0.9), a["reference"]])
        self.assertEqual(self.score(**a), baseline)
        for marker in (np.float64(1123), np.int64(-1), np.int64(1122), np.array([1123]), np.int64(0)):
            a["retry_start"] = marker
            with self.assertRaises(ValueError):
                self.score(**a)

    def test_same_assisting_finger_has_to_stay_loaded(self):
        a = self.samples()
        a["extra_loads"] = np.repeat(a["loads"][-1:], 240, axis=0)
        self.assertEqual(self.score(**a)["retained"]["recruited"], [2])
        # A substitute in the pulse window does not retain the original brace.
        a["extra_loads"][120:, 3] = a["extra_loads"][120:, 2]
        a["extra_loads"][120:, 2] = 0.0
        self.assertEqual(self.score(**a)["retained"]["recruited"], [])
        a["extra_loads"] = a["extra_loads"][:-1]
        with self.assertRaises(ValueError):
            self.score(**a)

    def test_extra_and_pulse_are_separate_contiguous_holds(self):
        a = self.samples()
        a["extra_loads"] = np.repeat(a["loads"][-1:], 240, axis=0)
        for k in ("metrics", "clearance", "xyz", "rot"):
            a["later_" + k] = np.stack([a[k][-121:]] * 2)
        self.assertTrue(self.score(**a)["stress"])
        a["later_xyz"][1, 115, 1] += 0.015
        shifted = self.score(**a)
        self.assertTrue(shifted["ok"] and shifted["extra"]["ok"])
        self.assertFalse(shifted["stress"] or shifted["pulse"]["ok"])
        a["later_xyz"][1, 0, 0] += 0.001
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            self.score(**a)
        del a["later_rot"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.score(**a)

    def test_extra_keepout_does_not_require_handle_contacts(self):
        from v426.trial import _clear_end, _validate_role

        for role in (None, {}, dict(status="unscored_role")):
            with self.assertRaisesRegex(ValueError, "annotated"):
                _validate_role(role)
        hi = np.array([0.1, 0.03, 0.03])
        for sign in (1, -1):
            role = dict(status="test", axis=[sign, 0, 0], grip_min_m=0.056, protected_max_m=-0.043)
            _validate_role(role)
            center = [(2, 0.0, 2.0, 0.0)]
            links = np.array([[0.0, 0.04, 0.0]])
            self.assertTrue(_clear_end(center, links, role, -hi, hi))
            self.assertFalse(_clear_end(center + [(1, -sign * 0.044, 0.0, -0.01)], links, role, -hi, hi))
            self.assertFalse(_clear_end(center, np.array([[-sign * 0.048, 0.02, 0.0]]), role, -hi, hi))
            self.assertTrue(_clear_end(center, np.array([[-sign * 0.048, 0.042, 0.0]]), role, -hi, hi))

    def test_exact_off_frame_excludes_preclosure(self):
        from v426.quality import FLEX

        a = self.samples()
        regular = self.score(**a)
        self.assertEqual(regular["after"]["fresh"], [2])
        ix = 7 + np.asarray(FLEX["XHand"][1])
        off = regular["wrap"]["off"]
        a["q"][off:, ix] = a["q"][-1, ix]
        before = self.score(**a)
        self.assertTrue(before["ok"])
        self.assertFalse(before["after"]["fresh"])
        a["reference"][off - 1 :, ix] = a["reference"][-1, ix]
        self.assertFalse(self.score(**a)["after"]["assist"])

    def test_single_bad_hold_sample_rejects(self):
        for key in ("height", "rotation", "drift", "region", "clearance", "original_start"):
            with self.subTest(key=key):
                a = self.samples()
                if key == "height":
                    a["metrics"][-73, 0] = 0.09999
                elif key == "rotation":
                    a["rot"][-41] = Rotation.from_rotvec([0.0, 0.2201, 0.0]).as_matrix()
                elif key == "drift":
                    a["xyz"][-2, 1] = 0.015
                elif key == "region":
                    a["metrics"][-87, 1] = 0.0
                else:
                    a["clearance"][-64, int(key == "original_start")] = 0.099
                r = self.score(**a)
                self.assertFalse(r["legacy"]["ok"] or r["ok"])
                self.assertEqual(r["engagement"]["visible"], [])

    def test_tip_only_is_not_a_wrap(self):
        a = self.samples()
        a["metrics"][:, [3, 7]] = 0.0
        a["metrics"][:, [2, 6]] = 10.0
        a["metrics"][:, [4, 8]] = 9.50
        r = self.score(**a)
        self.assertTrue(r["legacy"]["ok"])
        self.assertFalse(r["ok"])

    def test_missing_and_malformed_evidence(self):
        for key in self.samples():
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = self.samples()
                del data[key]
                self.score(**data)
        for key, ix, val in (
            ("metrics", (0, 1), 0.6),
            ("metrics", (1, 3), -1.0),
            ("rot", (-11, 0, 0), -1.0),
            ("clearance", (2, 0), np.nan),
            ("xyz", (-1, 2), np.inf),
            ("table", (54,), -0.2),
        ):
            a = self.samples()
            a[key][ix] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.score(**a)
        with self.assertRaises(ValueError):
            self.score("Wuji", **self.samples())

    def test_static_force_gain_does_not_count_as_visible(self):
        a = evidence("XHand")
        a[4][:, 13:15] *= 0.10
        r = evaluate(*a)
        self.assertTrue(r["ok"])
        self.assertEqual(engagement(r, a[1])["visible"], [])


class ContactTests(unittest.TestCase):
    def test_contact_sign_zone_and_table(self):
        target = "/World/Target"

        def report(a, b, z, f=1.0, x=0.0):
            header = SimpleNamespace(actor0=a, actor1=b, num_contact_data=1, contact_data_offset=len(data))
            headers.append(header)
            data.append(
                SimpleNamespace(
                    normal=[0.0, 0.0, z], impulse=[0.0, 0.0, f * z * 0.01], position=[x, 0.0, 0.0]
                )
            )

        headers, data = [], []
        report(target, "index", 1.0, 2.0)
        report("middle", target, -1.0, 3.0)
        report("thumb", target, 1.0, 4.0)
        report(target, "index", 1.0, 6.0, 0.093)
        report("index", "thumb", -1.0, 8.0)
        report(target, "/World/bench0", 1.0, 5.0)
        report(target, "index", 1.0, 0.008)
        scene = SimpleNamespace(
            target=target,
            path=lambda p: p,
            DT=0.01,
            sim=SimpleNamespace(get_contact_report=lambda: (headers, data)),
        )
        stage = SimpleNamespace(tags={"thumb": 0, "index": 1, "middle": 2})
        score = SimpleNamespace(axis=np.array([1.0, 0.0, 0.0]), lo=-0.04, hi=0.04)
        with patch.dict(sys.modules, scene=scene):
            f, t = contact.sample(stage, np.zeros(3), np.eye(3), score)
        np.testing.assert_allclose(f[:, 0], [4.0, 2.0, 3.0, 0.0, 0.0])
        np.testing.assert_allclose(f[:, 3], [-4.0, 2.0, 3.0, 0.0, 0.0])
        np.testing.assert_allclose(f[:, 7], [0.0, 2.0, 3.0, 0.0, 0.0])
        self.assertAlmostEqual(t, 5.0)


if __name__ == "__main__":
    unittest.main()


class SustainedTests(unittest.TestCase):
    def test_keep_the_same_finger_in_both_windows(self):
        from v426.evidence import retained

        a = evidence("Wuji")
        verdict = evaluate(*a)
        extra = np.repeat(a[1][-1:], 240, axis=0)
        self.assertEqual(retained(verdict, extra)["recruited"], [2])
        extra[120:133, 3, :] = extra[120:133, 2, :]
        extra[120:133, 2, :] = 0.0
        self.assertEqual(retained(verdict, extra)["assist"], [])
        extra[132, 2, :] = extra[-1, 2, :]
        self.assertEqual(retained(verdict, extra)["assist"], [2])
        extra[100:120, 0, :] = 0.0
        self.assertEqual(retained(verdict, extra)["assist"], [])
        with self.assertRaises(ValueError):
            retained(verdict, extra[1:])

import hashlib
import json
import sqlite3
import sys
import unittest
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "tabletop"))
import environment
import test_arm_intake
from embodiments import ARMS, HANDS, canonical_id, matrix
from rig_catalog import Catalog, Deployment, Snapshot
from rig_loader import job_installation
import test_rig_catalog


class JobInstallationTest(unittest.TestCase):
    def setUp(self):
        self.stage = test_arm_intake.CandidateArmTest()
        self.stage.setUp()
        self.addCleanup(self.stage.doCleanups)
        self.root = self.stage.folder
        hand = self.stage.base / "hand_ability.urdf"
        tree = ET.parse(hand)
        for i, tip in enumerate(HANDS["ability"].fingertip_links):
            ET.SubElement(tree.getroot(), "link", name=tip)
            joint = ET.SubElement(tree.getroot(), "joint", name=f"fixed{i}", type="fixed")
            ET.SubElement(joint, "parent", link=f"finger{i}")
            ET.SubElement(joint, "child", link=tip)
        tree.write(hand)
        manifest = self.stage.base / "manifest.json"
        manifest.write_text(json.dumps({"sha256": {hand.name: hashlib.sha256(hand.read_bytes()).hexdigest()}}))
        self.db = self.root / "catalog.sqlite"
        self.deployment = Deployment("test", hashlib.sha256(manifest.read_bytes()).hexdigest(), "b"*64, "c"*64)
        self.catalog = Catalog(self.db, self.deployment)
        self.enterContext(patch.object(environment, "_workbench", return_value={"Worktop": object()}))

    def publish(self, version, task="T6"):
        self.stage.profile.update(home_rad=[.1 * version], dual_home_rad=[-.1 * version],
                                  flange_align_xyz_m=[0., 0., .01 * version])
        self.candidate = self.stage.dest = self.root / f"candidate{version}"
        self.item, = self.stage.stage()["outcomes"]
        self.rig = self.item["key"]
        evidence = test_rig_catalog.RigCatalogTest.evidence(self, task, version)
        return test_rig_catalog.RigCatalogTest.publish(self, evidence, task)

    def open(self, pin, task="T6"):
        return job_installation(self.catalog, pin, self.rig, task, workspace=self.root)

    def test_two_live_versions_and_retries_keep_their_own_geometry_until_exit(self):
        original = matrix()
        cache = environment.installation.cache_info()
        first = self.publish(1)
        with self.open(first) as old:
            self.assertIsInstance(old, environment.Installation)
            self.assertEqual([b.side for b in old.embodiments], ["right", "left"])
            self.assertTrue(all(b.kinematic_joints and b.link_collision_spheres for b in old.embodiments))
            second = self.publish(2)
            with self.open(second) as new:
                self.assertNotEqual(new.digests, old.digests)
                self.assertEqual((old.homes[0][0], new.homes[0][0]), (-.1, -.2))
                self.assertEqual(self.catalog.rollback(second), first)
                for pin, live in ((second, new), (first, old)):
                    with self.open(pin) as retry:
                        self.assertEqual(live.digests, retry.digests)
                        self.assertEqual(live.homes, retry.homes)
                        self.assertNotEqual(live.paths, retry.paths)
                        self.assertEqual(live.embodiments, retry.embodiments)
                    self.assertFalse(any(p.exists() for p in retry.paths))
                    self.assertTrue(all(p.is_file() for p in old.paths + new.paths))
            self.assertFalse(any(p.exists() for p in new.paths))
            self.assertTrue(all(p.is_file() for p in old.paths))
        self.assertFalse(any(p.exists() for p in old.paths))
        self.assertEqual(cache, environment.installation.cache_info())
        self.assertEqual(matrix(), original)
        self.assertNotIn("trial", ARMS)
        self.assertEqual(canonical_id("xhand"), "xhand")
        with self.assertRaises(ValueError):
            environment.installation(self.root, self.rig, True)

    def test_single_arm_home_and_exception_cleanup_with_task_binding(self):
        pin = self.publish(1, "T3")
        with self.assertRaises(ValueError):
            with self.open(pin):
                self.fail("wrong task installed")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.open(pin, "T3") as job:
                self.assertEqual(len(job.paths), 1)
                self.assertEqual(job.homes[0][0], .1)
                self.assertEqual(job.embodiments[0].side, "right")
                raise RuntimeError("interrupted")
        self.assertFalse(job.paths[0].exists())

    def test_corrupt_catalog_rejected_even_when_same_pin_is_live(self):
        pin = self.publish(1)
        with self.open(pin) as live:
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE content SET data=? WHERE digest=?", (b"damaged", live.digests[1]))
            with self.assertRaisesRegex(ValueError, "corrupt"):
                with self.open(pin):
                    self.fail("corrupt model installed")
            self.assertEqual(hashlib.sha256(live.paths[1].read_bytes()).hexdigest(), live.digests[1])

    def test_changed_materialized_urdf_rejected_before_yield(self):
        pin = self.publish(1)
        materialize = Snapshot.materialize

        def alter(snapshot, directory):
            materialize(snapshot, directory)
            path = directory / f"{self.rig}_left.urdf"
            path.write_bytes(path.read_bytes() + b" ")

        with patch.object(Snapshot, "materialize", alter), self.assertRaises(ValueError):
            with self.open(pin):
                self.fail("modified assembly installed")
        self.assertEqual(list(self.root.glob("rig-*")), [])

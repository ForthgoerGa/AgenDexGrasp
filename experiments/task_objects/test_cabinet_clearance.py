"""Cabinet General boundary and settled scene regressions."""

import itertools
import math
import unittest
from types import SimpleNamespace

import runpy
from pathlib import Path


gate = runpy.run_path(str(Path(__file__).with_name("cabinet_clearance.py")))
accept = gate["accept"]
general_object = gate["general_object"]
measure = gate["measure"]
world_bounds = gate["world_bounds"]


def block(role, width_m=0.04):
    half = width_m / 2
    return dict(role=role, vertices_local_m=list(itertools.product((-.02, .02), (-half, half), (-.01, .01))))


def pose(x_m, y_m):
    return x_m, y_m, .03, 1., 0., 0., 0.


class CabinetClearanceTests(unittest.TestCase):
    def test_inclusive_shape_limit(self):
        self.assertTrue(general_object([.09, .072, .04]))
        self.assertFalse(general_object([.04, math.nextafter(.072, 1.), .09]))
        self.assertFalse(general_object([.03, .04, .08]))

    def test_strict_gap_on_each_side(self):
        for sign in (-1, 1):
            for offset, ok in [(.099, False), (.1, False), (.100001, True)]:
                dims = measure([block("target"), block("protected")],
                               [pose(.65, 0), pose(.50, sign * offset)], .46, -.24, .24)
                self.assertEqual(accept(*dims), ok)
        self.assertFalse(accept(.02, .06, .11))
        self.assertTrue(accept(.02, math.nextafter(.06, 1.), .11))
        self.assertFalse(accept(.0199, .11, .11))

    def test_swept_exit_and_walls(self):
        objects = [block("forbidden"), block("target"), block("distractor")]
        poses = [pose(.54, -.16), pose(.65, 0), pose(.71, 0)]
        self.assertTrue(accept(*measure(objects, poses, .46, -.24, .24)))
        poses[2] = pose(.55, 0)
        self.assertFalse(accept(*measure(objects, poses, .46, -.24, .24)))
        self.assertFalse(accept(*measure([block("target")], [pose(.55, .17)], .46, -.24, .24)))

    def test_settled_rotation_and_offset(self):
        u = math.sqrt(.5)
        vertices = itertools.product((.01, .04), (-.02, .02), (0., .05))
        bounds = world_bounds(vertices, (.65, .1, .02, u, 0, 0, u))
        self.assertAlmostEqual(bounds[2], .11)
        self.assertAlmostEqual(bounds[3], .14)

    def test_reset_scene(self):
        target = dict(block("target"), bbox_extents_m=(.04, .06, .09))
        scene = SimpleNamespace(objects=[target], task_metadata={
            "extraction_box_aabb_m": ((.46, -.24, .02), (.8, .24, .28))})
        center = SimpleNamespace(xyz_m=(.65, 0., .03), quat_wxyz=(1., 0., 0., 0.))
        initial = SimpleNamespace(object_poses=[center])
        self.assertTrue(gate["general_scene"](scene, initial))
        scene.objects.append(block("distractor"))
        initial.object_poses.append(SimpleNamespace(xyz_m=(.52, .1, .03), quat_wxyz=(1., 0., 0., 0.)))
        self.assertFalse(gate["general_scene"](scene, initial))
        initial.object_poses[1].xyz_m = (.52, .13, .03)
        self.assertTrue(gate["general_scene"](scene, initial))
        target["bbox_extents_m"] = (.04, .075, .09)
        self.assertFalse(gate["general_scene"](scene, initial))

    def test_missing_pose_or_empty_mesh(self):
        with self.assertRaises(ValueError):
            measure([block("target")], [], .46, -.24, .24)
        with self.assertRaises(ValueError):
            world_bounds([], pose(.55, 0))


if __name__ == "__main__":
    unittest.main()

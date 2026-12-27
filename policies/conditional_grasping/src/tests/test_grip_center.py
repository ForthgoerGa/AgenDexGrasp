import unittest
import numpy as np

from cloud_grasp.grip_center import displacement


class TestGripCenter(unittest.TestCase):
    def test_missing_contact_moves_its_pad_toward_the_object(self):
        pads = np.array([[-0.04,0,0],[0.04,0,0],[0.04,0,0],[0.04,0,0]])
        for hand in ("XHand", "Shadow", "Wuji"):
            for thumb, fingers, sign in [(None, 215, 1), (210, None, -1)]:
                sample = {"thumb": thumb, "fingers": fingers}
                shift = displacement(pads, np.zeros(3), sample, hand)
                self.assertGreater(sign * shift[0], 0)
                self.assertLessEqual(np.linalg.norm(shift), 0.019)
                translation = np.array([1.2, -0.4, 0.2])
                np.testing.assert_allclose(
                    displacement(pads + translation, translation, sample, hand), shift, atol=1e-10
                )

    def test_coincident_pads_have_no_opposition_axis(self):
        self.assertIsNone(displacement(np.zeros((4,3)), np.ones(3), {}, "Wuji"))

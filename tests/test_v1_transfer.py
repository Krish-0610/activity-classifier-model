import unittest

import numpy as np

from emg_activitynet.train_v1_transfer import select_blend


class V1TransferTests(unittest.TestCase):
    def test_blend_selection_uses_validation_recordings(self):
        labels = np.array([0, 0, 1, 1])
        ids = np.array(["first", "first", "second", "second"])
        ml = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
        dl = 1 - ml
        weight, search = select_blend(ml, dl, labels, ids, ["a", "b"])
        self.assertEqual(weight, 1.0)
        self.assertEqual(len(search), 11)
        self.assertEqual(search[-1]["recording_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()

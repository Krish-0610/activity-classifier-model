import unittest

import numpy as np


class ReplayContractTests(unittest.TestCase):
    def test_unknown_decision_contract(self):
        """Confidence threshold behavior is deterministic independent of model backend."""
        probabilities = np.array([[0.95, 0.05], [0.51, 0.49]])
        labels = np.array(["walking", "cycling"])[probabilities.argmax(axis=1)]
        accepted = probabilities.max(axis=1) >= 0.75
        output = np.where(accepted, labels, "low_confidence/unknown")
        self.assertEqual(output.tolist(), ["walking", "low_confidence/unknown"])


if __name__ == "__main__":
    unittest.main()

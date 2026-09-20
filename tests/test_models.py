import io
import importlib.util
import unittest

import numpy as np


SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None and importlib.util.find_spec("joblib") is not None
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(SKLEARN_AVAILABLE, "scikit-learn and joblib are optional training dependencies")
class ModelArtifactTests(unittest.TestCase):
    def test_random_forest_artifact_round_trip_preserves_probabilities(self):
        import joblib
        from emg_activitynet.models import make_random_forest

        features = np.vstack([np.zeros((4, 3)), np.ones((4, 3))])
        labels = np.array([0] * 4 + [1] * 4)
        model = make_random_forest(seed=7, n_estimators=10).fit(features, labels)
        before = model.predict_proba(features)
        buffer = io.BytesIO()
        joblib.dump({"model": model}, buffer)
        buffer.seek(0)
        after = joblib.load(buffer)["model"].predict_proba(features)
        np.testing.assert_allclose(before, after)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is an optional training dependency")
class CNNShapeTests(unittest.TestCase):
    def test_cnn_accepts_four_channel_windows(self):
        import torch
        from emg_activitynet.models import build_cnn

        logits = build_cnn(9)(torch.zeros((2, 4, 1000)))
        self.assertEqual(tuple(logits.shape), (2, 9))


if __name__ == "__main__":
    unittest.main()

import importlib.util
import io
import unittest
from unittest.mock import patch

import numpy as np

SKLEARN_AVAILABLE = (
    importlib.util.find_spec("sklearn") is not None
    and importlib.util.find_spec("joblib") is not None
)
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(
    SKLEARN_AVAILABLE, "scikit-learn and joblib are optional training dependencies"
)
class ModelArtifactTests(unittest.TestCase):
    def test_legacy_cnn_bundle_import_path_remains_loadable(self):
        import joblib

        from emg_activitynet.models.classifiers import CNNBundle

        bundle = CNNBundle(
            state_dict={},
            mean=np.zeros((1, 4, 1), dtype=np.float32),
            std=np.ones((1, 4, 1), dtype=np.float32),
            n_classes=2,
        )
        buffer = io.BytesIO()
        # Earlier artifacts store this module path in their pickle payload.
        with patch.object(CNNBundle, "__module__", "emg_activitynet.models"):
            joblib.dump({"cnn_bundle": bundle}, buffer)
        buffer.seek(0)
        loaded = joblib.load(buffer)["cnn_bundle"]
        self.assertIsInstance(loaded, CNNBundle)
        self.assertEqual(loaded.n_classes, 2)
        np.testing.assert_array_equal(loaded.mean, bundle.mean)
        np.testing.assert_array_equal(loaded.std, bundle.std)

    def test_random_forest_artifact_round_trip_preserves_probabilities(self):
        import joblib

        from emg_activitynet.models.classifiers import make_random_forest

        features = np.vstack([np.zeros((4, 3)), np.ones((4, 3))])
        labels = np.array([0] * 4 + [1] * 4)
        model = make_random_forest(seed=7, n_estimators=10).fit(features, labels)
        before = model.predict_proba(features)
        buffer = io.BytesIO()
        joblib.dump({"model": model}, buffer)
        buffer.seek(0)
        after = joblib.load(buffer)["model"].predict_proba(features)
        np.testing.assert_allclose(before, after)

    def test_extra_trees_returns_normalized_probabilities(self):
        from emg_activitynet.models.classifiers import make_extra_trees

        features = np.vstack([np.zeros((4, 5)), np.ones((4, 5))])
        labels = np.array([0] * 4 + [1] * 4)
        probabilities = (
            make_extra_trees(seed=7, n_estimators=10)
            .fit(features, labels)
            .predict_proba(features)
        )
        self.assertEqual(probabilities.shape, (8, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is an optional training dependency")
class CNNShapeTests(unittest.TestCase):
    def test_cnn_accepts_four_channel_windows(self):
        import torch

        from emg_activitynet.models.classifiers import build_cnn

        logits = build_cnn(9)(torch.zeros((2, 4, 1000)))
        self.assertEqual(tuple(logits.shape), (2, 9))


if __name__ == "__main__":
    unittest.main()

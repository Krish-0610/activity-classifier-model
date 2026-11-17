import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from emg_activitynet.data.features import extract_enhanced_features
from emg_activitynet.inference.replay import predict_probabilities
from emg_activitynet.models.artifacts import load_artifact
from emg_activitynet.train_v2 import (
    adoption_decision,
    collect_recordings,
    equal_recording_weights,
    fit_candidate,
    source_fold_indices,
    split_indices,
)


class V2SplitTests(unittest.TestCase):
    def test_added_patients_have_the_same_nine_canonical_activities(self):
        records, classes = collect_recordings(Path("data"))
        self.assertEqual(len(records), 81)
        self.assertEqual(len(classes), 9)
        self.assertIn("calf_raise", classes)
        self.assertNotIn("calf_raises", classes)

    def test_p004_validation_and_test_recordings_are_disjoint(self):
        participants = np.array(["P002", "P003", "P004", "P004", "P004"])
        trials = np.array([1, 2, 1, 2, 3])
        ids = np.array(["a", "b", "c", "d", "e"])
        train, validation, test = split_indices(participants, trials, ids)
        self.assertEqual(train.tolist(), [0, 1])
        self.assertEqual(validation.tolist(), [2])
        self.assertEqual(test.tolist(), [3, 4])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            split_indices(participants, trials, np.array(["a", "b", "c", "c", "e"]))

    def test_source_folds_never_use_p004_or_overlap_recordings(self):
        participants = np.array(["P002", "P002", "P003", "P003", "P004"])
        ids = np.array(["a", "a", "b", "b", "c"])
        folds = source_fold_indices(participants, ids)
        self.assertEqual(len(folds), 2)
        for held_out, train, validation in folds:
            self.assertNotIn("P004", participants[train])
            self.assertNotIn("P004", participants[validation])
            self.assertEqual(set(participants[validation]), {held_out})
            self.assertFalse(set(ids[train]) & set(ids[validation]))

    def test_equal_recording_weights_and_saved_feature_selection(self):
        ids = np.array(["short"] * 2 + ["long"] * 4)
        weights = equal_recording_weights(ids)
        self.assertAlmostEqual(weights[:2].sum(), weights[2:].sum())
        self.assertAlmostEqual(weights.mean(), 1.0)

        rng = np.random.default_rng(7)
        windows = rng.normal(size=(6, 4, 1000)).astype(np.float32)
        windows[3:] *= 3
        features = extract_enhanced_features(windows, 1000)
        labels = np.array([0, 0, 0, 1, 1, 1])
        candidate = {
            "model_type": "enhanced_logistic_regression",
            "feature_count": 40,
            "C": 0.1,
            "weight_mode": "recording",
        }
        model = fit_candidate(features, labels, ids, np.arange(6), candidate)
        artifact = {
            "format_version": 2,
            "model_type": candidate["model_type"],
            "model": model,
            "class_names": ["a", "b"],
            "sample_rate_hz": 1000.0,
            "window_seconds": 1.0,
            "hop_seconds": 0.5,
            "confidence_threshold": 0.5,
            "feature_count": 40,
            "feature_indices": list(range(40)),
        }
        before = predict_probabilities(artifact, windows)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "selected_model.joblib"
            joblib.dump(artifact, path)
            after = predict_probabilities(load_artifact(path), windows)
        np.testing.assert_allclose(before, after)

    def test_adoption_requires_all_three_gates(self):
        self.assertTrue(adoption_decision(0.4, 0.3, 12, 0.44, 0.436)["adopted"])
        self.assertFalse(adoption_decision(0.3, 0.3, 12, 0.44, 0.436)["adopted"])
        self.assertFalse(adoption_decision(0.4, 0.3, 11, 0.44, 0.436)["adopted"])
        self.assertFalse(adoption_decision(0.4, 0.3, 12, 0.43, 0.436)["adopted"])


if __name__ == "__main__":
    unittest.main()

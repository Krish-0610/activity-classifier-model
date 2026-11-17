import unittest
from pathlib import Path

import numpy as np

from emg_activitynet.data.features import (
    ENHANCED_FEATURE_NAMES,
    FEATURE_NAMES,
    extract_enhanced_features,
    extract_features,
)
from emg_activitynet.data.recordings import load_recording, make_windows, parse_metadata


class DataPipelineTests(unittest.TestCase):
    def test_metadata_and_windows_have_expected_provenance(self):
        path = Path("data/P002/emg_P002_trial1_calf_raise_filtered.csv")
        self.assertEqual(parse_metadata(path)["exercise"], "calf_raise")
        recording = load_recording(path)
        windows = make_windows(recording, window_seconds=1.0, hop_seconds=0.5)
        self.assertEqual(round(recording.sample_rate_hz), 1000)
        self.assertEqual(windows.samples.shape[1:], (4, 1000))
        self.assertGreater(len(windows.samples), 1)
        self.assertTrue(np.all(windows.labels == "calf_raise"))
        self.assertTrue(np.all(windows.trials == 1))
        self.assertEqual(len(set(windows.recording_ids)), 1)

    def test_feature_shape_and_finite_values(self):
        windows = np.tile(np.arange(10, dtype=np.float32), (3, 4, 1))
        features = extract_features(windows, sample_rate_hz=10.0)
        self.assertEqual(features.shape, (3, 4 * len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features).all())

    def test_enhanced_feature_schema_is_stable_and_finite(self):
        rng = np.random.default_rng(7)
        windows = rng.normal(size=(2, 4, 100)).astype(np.float32)
        features = extract_enhanced_features(windows, sample_rate_hz=1000.0)
        self.assertEqual(features.shape, (2, 156))
        self.assertEqual(features.shape[1], len(ENHANCED_FEATURE_NAMES))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()

"""Unlabelled inference inputs must not loosen labelled training validation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from emg_activitynet.data.recordings import (
    MUSCLE_COLUMNS,
    load_prediction_recording,
    load_recording,
)


class PredictionInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "new_recording.csv"
        self.frame = pd.DataFrame(np.ones((1500, 4)), columns=MUSCLE_COLUMNS)

    def test_unlabelled_channels_use_explicit_sample_rate(self):
        self.frame.to_csv(self.path, index=False)
        recording = load_prediction_recording(self.path, 1000)
        self.assertEqual(recording.exercise, "unlabelled")
        self.assertAlmostEqual(recording.sample_rate_hz, 1000)
        self.assertEqual(recording.samples.shape, (1500, 4))
        with self.assertRaisesRegex(ValueError, "missing metadata"):
            load_recording(self.path)

    def test_unlabelled_timestamped_csv_uses_measured_rate(self):
        self.frame["datetime_local"] = pd.date_range(
            "2026-01-01", periods=len(self.frame), freq="2ms"
        )
        self.frame.to_csv(self.path, index=False)
        recording = load_prediction_recording(self.path, 1000)
        self.assertAlmostEqual(recording.sample_rate_hz, 500)

    def test_training_still_requires_timestamps(self):
        self.frame.to_csv(self.path, index=False)
        with (
            patch(
                "emg_activitynet.data.recordings.parse_metadata",
                return_value={"exercise": "walking", "trial_no": "1"},
            ),
            self.assertRaisesRegex(ValueError, "datetime_local"),
        ):
            load_recording(self.path)

    def test_missing_rate_channels_and_nonfinite_values_are_rejected(self):
        self.frame.to_csv(self.path, index=False)
        for rate in (None, 0, -1, float("nan")):
            with (
                self.subTest(rate=rate),
                self.assertRaisesRegex(ValueError, "sample rate"),
            ):
                load_prediction_recording(self.path, rate)
        self.frame.drop(columns=MUSCLE_COLUMNS[-1]).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            load_prediction_recording(self.path, 1000)
        self.frame.iloc[0, 0] = float("inf")
        self.frame.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_prediction_recording(self.path, 1000)

    def test_unlabelled_file_runs_through_saved_model(self):
        from emg_activitynet.inference.replay import predict_recording
        from emg_activitynet.models.artifacts import load_artifact

        model_path = Path("artifacts_v1/emg_activitynet_model.joblib")
        if not model_path.exists():
            self.skipTest("Train a model first: python -m emg_activitynet.train")
        self.frame.to_csv(self.path, index=False)
        result = predict_recording(
            self.path, load_artifact(model_path), sample_rate_hz=1000
        )
        self.assertEqual(result.summary["windows"], 2)
        self.assertIn(
            result.summary["trial_prediction"],
            result.frame.filter(regex="^probability_").columns.str.replace(
                "probability_", ""
            ),
        )

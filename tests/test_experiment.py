"""Integration tests for leakage boundaries, artifacts, repair, and cancellation."""

import io
import json
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from emg_activitynet.data.features import extract_enhanced_features
from emg_activitynet.data.recordings import (
    load_recording,
    make_windows,
    resample_recording,
)
from emg_activitynet.inference.replay import predict_probabilities, predict_recording
from emg_activitynet.models.artifacts import load_artifact
from emg_activitynet.models.classifiers import fit_cnn, predict_cnn_proba, require_torch
from emg_activitynet.paths import PROJECT_ROOT
from emg_activitynet.training.experiment import (
    CancelToken,
    ExperimentCancelled,
    ExperimentConfig,
    checkpoint_keys,
    prepare_data,
    run_experiment,
)


def write_recording(path, activity="a", trial=1, fs=500):
    t = np.arange(fs * 2) / fs
    rng = np.random.default_rng(trial + (0 if activity == "a" else 100))
    frequency = 20 if activity == "a" else 90
    samples = np.column_stack(
        [
            (i + 1) * np.sin(2 * np.pi * frequency * t) + rng.normal(0, 0.03, len(t))
            for i in range(4)
        ]
    )
    frame = pd.DataFrame(
        samples, columns=[f"muscle{i}_filtered_mV" for i in range(1, 5)]
    )
    frame.insert(
        0, "datetime_local", pd.Timestamp("2026-01-01") + pd.to_timedelta(t, unit="s")
    )
    path.write_text(
        f"# exercise={activity} | trial_no={trial}\n" + frame.to_csv(index=False),
        encoding="utf-8",
    )


class ExperimentIntegrationTests(unittest.TestCase):
    def test_resume_recognizes_repository_relative_paths_from_another_directory(self):
        config = ExperimentConfig(data_dir="data")
        with chdir(PROJECT_ROOT):
            relative_keys = checkpoint_keys(config, "same-dataset")
        absolute_config = replace(config, data_dir=str(PROJECT_ROOT / "data"))
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            absolute_keys = checkpoint_keys(absolute_config, "same-dataset")
        self.assertIn(relative_keys[1], absolute_keys)

    def test_resampling_and_artifact_inference_are_consistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for activity in ("a", "b"):
                for trial in (1, 2, 3):
                    write_recording(
                        root / f"{activity}{trial}_filtered.csv", activity, trial
                    )
            config = ExperimentConfig(
                data_dir=str(root),
                output_dir=str(root / "result"),
                profile="quick",
                rf_trees=10,
                extra_trees=10,
                epochs=1,
                baseline_epochs=1,
                models=("feature_random_forest", "enhanced_extra_trees"),
            )
            progress = []
            result = run_experiment(config, progress.append)
            self.assertEqual(result.report["dataset"]["recordings"], 6)
            self.assertEqual(result.report["dataset"]["sample_rate_hz"], 1000)
            for fold in result.report["fold_assignments"]:
                self.assertFalse(
                    set(fold["train_recordings"]) & set(fold["test_recordings"])
                )
                for inner in fold["inner_splits"]:
                    self.assertFalse(
                        set(inner["train_recordings"])
                        & set(inner["validation_recordings"])
                    )
                    self.assertFalse(
                        set(inner["train_recordings"]) & set(fold["test_recordings"])
                    )
                    self.assertFalse(
                        set(inner["validation_recordings"])
                        & set(fold["test_recordings"])
                    )
            artifact = load_artifact(result.artifact_path)
            recording = resample_recording(
                load_recording(root / "a1_filtered.csv"), artifact["sample_rate_hz"]
            )
            windows = make_windows(recording).samples
            before = predict_probabilities(artifact, windows)
            after = predict_probabilities(load_artifact(result.artifact_path), windows)
            np.testing.assert_allclose(before, after)
            replay = predict_recording(root / "a1_filtered.csv", artifact)
            self.assertEqual(len(replay.frame), 3)
            self.assertTrue(
                {"window_end_s", "smoothed_activity", "accepted"} <= set(replay.frame)
            )
            self.assertEqual(replay.summary["sample_rate_hz"], 1000)
            self.assertTrue((root / "result/report/confusion_matrix.png").exists())
            self.assertEqual(progress[-1]["percent"], 100)
            original_bytes = result.artifact_path.read_bytes()
            token = CancelToken()
            token.cancel()
            with self.assertRaises(ExperimentCancelled):
                run_experiment(config, cancel_token=token)
            self.assertEqual(original_bytes, result.artifact_path.read_bytes())
            resumed = []
            run_experiment(config, resumed.append)
            self.assertTrue(any("Resuming 3" in event["message"] for event in resumed))

    def test_dataset_rejects_duplicate_records_and_missing_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for activity in ("a", "b"):
                for trial in (1, 2, 3):
                    write_recording(
                        root / f"{activity}{trial}_filtered.csv", activity, trial
                    )
            duplicate = root / "copy_filtered.csv"
            duplicate.write_bytes((root / "a1_filtered.csv").read_bytes())
            config = ExperimentConfig(data_dir=str(root))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                prepare_data(config)
            duplicate.unlink()
            (root / "a3_filtered.csv").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                prepare_data(config)

    def test_temporal_model_uses_training_only_scalers_and_serializes(self):
        torch, _ = require_torch()
        torch.set_num_threads(1)
        rng = np.random.default_rng(6)
        x = rng.normal(size=(8, 4, 100)).astype(np.float32)
        f = extract_enhanced_features(x, 1000)
        y = np.array([0, 1] * 4)
        bundle = fit_cnn(
            x[:6],
            y[:6],
            2,
            features=f[:6],
            validation=(x[6:] + 20, f[6:], y[6:]),
            epochs=2,
            batch_size=3,
            seed=42,
        )
        np.testing.assert_allclose(bundle.mean, x[:6].mean(axis=(0, 2), keepdims=True))
        np.testing.assert_allclose(
            bundle.feature_mean, f[:6].mean(axis=0, keepdims=True)
        )
        self.assertTrue(bundle.history)
        self.assertTrue(all("validation_macro_f1" in epoch for epoch in bundle.history))
        proba = predict_cnn_proba(bundle, x[6:], f[6:])
        np.testing.assert_allclose(proba.sum(1), 1, atol=1e-6)
        import joblib

        buffer = io.BytesIO()
        joblib.dump(bundle, buffer)
        buffer.seek(0)
        loaded = joblib.load(buffer)
        np.testing.assert_allclose(proba, predict_cnn_proba(loaded, x[6:], f[6:]))

    def test_recording_reports_packet_timing_repairs(self):
        path = Path("data/P002/emg_P002_trial1_calf_raise_filtered.csv")
        recording = load_recording(path)
        self.assertGreater(recording.timing_reversals, 0)
        self.assertGreater(recording.interior_rows_removed, 0)
        self.assertTrue(np.all(np.diff(recording.times_s) > 0))


@unittest.skipUnless(
    __import__("os").environ.get("EMG_RUN_SUBMISSION_TEST") == "1",
    "Slow acceptance check; set EMG_RUN_SUBMISSION_TEST=1 after training",
)
class SubmissionAcceptanceTests(unittest.TestCase):
    def test_saved_submission_passes_gate_and_replays(self):
        report = json.loads(Path("artifacts_v1/metrics.json").read_text())
        self.assertTrue(report["acceptance"]["passed"])
        self.assertTrue(report["acceptance"]["submission_profile"])
        self.assertEqual(len(report["fold_assignments"]), 3)
        score = report["models"][report["selected_model"]]["overall"]["macro_f1"]
        self.assertGreaterEqual(score, 0.8)
        for name in ("cnn", "feature_random_forest"):
            self.assertGreater(score, report["models"][name]["overall"]["macro_f1"])
        artifact = load_artifact("artifacts_v1/emg_activitynet_model.joblib")
        self.assertEqual(artifact["run_id"], report["run_id"])
        replay = predict_recording(
            "data/P002/emg_P002_trial3_walking_filtered.csv", artifact
        )
        self.assertEqual(replay.summary["trial_prediction"], "walking")

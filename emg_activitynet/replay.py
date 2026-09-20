"""Replay a filtered EMG CSV as rolling EMG-ActivityNet predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_recording, make_windows
from .features import extract_features
from .models import predict_cnn_proba


def predict_probabilities(artifact: dict, windows: np.ndarray) -> np.ndarray:
    if artifact["model_type"] == "feature_random_forest":
        features = extract_features(windows, artifact["sample_rate_hz"])
        return artifact["model"].predict_proba(features)
    if artifact["model_type"] == "cnn":
        return predict_cnn_proba(artifact["cnn_bundle"], windows)
    raise ValueError(f"Unsupported artifact model type: {artifact['model_type']}")


def replay(input_csv: str | Path, artifact_path: str | Path) -> tuple[pd.DataFrame, dict]:
    try:
        import joblib
    except ImportError as error:
        raise ImportError("Install project dependencies first: python -m pip install -r requirements.txt") from error
    artifact = joblib.load(artifact_path)
    recording = load_recording(input_csv)
    window_set = make_windows(recording, artifact["window_seconds"], artifact["hop_seconds"])
    probabilities = predict_probabilities(artifact, window_set.samples)
    indices = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    class_names = np.asarray(artifact["class_names"])
    accepted = confidence >= artifact["confidence_threshold"]
    labels = np.where(accepted, class_names[indices], "low_confidence/unknown")
    frame = pd.DataFrame({
        "window_start_s": window_set.start_times_s,
        "predicted_activity": labels,
        "most_likely_activity": class_names[indices],
        "confidence": confidence,
        "accepted": accepted,
    })
    for class_index, class_name in enumerate(class_names):
        frame[f"probability_{class_name}"] = probabilities[:, class_index]
    mean_probability = probabilities.mean(axis=0)
    final_index = int(np.argmax(mean_probability))
    final_confidence = float(mean_probability[final_index])
    summary = {
        "input_csv": str(input_csv),
        "model_type": artifact["model_type"],
        "windows": len(frame),
        "trial_prediction": str(class_names[final_index]),
        "trial_confidence": final_confidence,
        "trial_accepted": final_confidence >= artifact["confidence_threshold"],
        "confidence_threshold": artifact["confidence_threshold"],
        "note": "low_confidence/unknown is a confidence rejection, not a verified unseen-activity label.",
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a filtered EMG CSV with a saved EMG-ActivityNet model.")
    parser.add_argument("input_csv")
    parser.add_argument("--model", default="artifacts/emg_activitynet_model.joblib")
    parser.add_argument("--output", default="artifacts/replay_predictions.csv")
    parser.add_argument("--summary", default="artifacts/replay_summary.json")
    args = parser.parse_args()
    frame, summary = replay(args.input_csv, args.model)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

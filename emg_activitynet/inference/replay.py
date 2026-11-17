"""Replay a filtered EMG CSV as rolling EMG-ActivityNet predictions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.features import extract_enhanced_features, extract_features
from ..data.recordings import (
    Recording,
    load_prediction_recording,
    make_windows,
    resample_recording,
)
from ..models.artifacts import load_artifact
from ..models.classifiers import predict_cnn_proba, temperature_scale
from ..evaluation.metrics import causal_smooth


def predict_probabilities(artifact: dict, windows: np.ndarray) -> np.ndarray:
    if artifact["model_type"] == "feature_random_forest":
        features = extract_features(windows, artifact["sample_rate_hz"])
        return artifact["model"].predict_proba(features)
    if artifact["model_type"] in ("enhanced_extra_trees", "enhanced_logistic_regression"):
        features = extract_enhanced_features(windows, artifact["sample_rate_hz"])
        if "feature_indices" in artifact:
            features = features[:, artifact["feature_indices"]]
        return temperature_scale(
            artifact["model"].predict_proba(features),
            artifact.get("ml_temperature", 1.0),
        )
    if artifact["model_type"] == "cnn":
        return predict_cnn_proba(artifact["cnn_bundle"], windows)
    if artifact["model_type"] in ("hybrid_ensemble", "temporal_feature_net"):
        features = extract_enhanced_features(windows, artifact["sample_rate_hz"])
        bundles = artifact.get("cnn_bundles", [artifact.get("cnn_bundle")])
        cnn_probability = np.mean(
            [predict_cnn_proba(bundle, windows, features) for bundle in bundles], axis=0
        )
        cnn_probability = temperature_scale(
            cnn_probability, artifact.get("dl_temperature", 1.0)
        )
        if artifact["model_type"] == "temporal_feature_net":
            return cnn_probability
        ml_probability = temperature_scale(
            artifact["model"].predict_proba(features),
            artifact.get("ml_temperature", 1.0),
        )
        weight = float(artifact.get("ml_weight", 0.85))
        return weight * ml_probability + (1.0 - weight) * cnn_probability
    raise ValueError(f"Unsupported artifact model type: {artifact['model_type']}")


@dataclass
class ReplayResult:
    frame: pd.DataFrame
    summary: dict
    recording: Recording


def reject_raw_input(input_csv):
    """Refuse raw-only CSVs before any model work; filtering is not implemented."""
    columns = pd.read_csv(input_csv, comment="#", nrows=0).columns
    if all(f"muscle{i}_raw_mV" in columns for i in range(1, 5)) and not all(
        f"muscle{i}_filtered_mV" in columns for i in range(1, 5)
    ):
        raise ValueError(
            "Raw EMG is not supported yet. Choose a filtered recording; filtering will be added later."
        )


def predict_recording(
    input_csv,
    artifact,
    progress_callback=None,
    cancel_token=None,
    *,
    sample_rate_hz=None,
):
    try:
        import torch

        torch.set_num_threads(int(artifact.get("config", {}).get("cpu_threads", 2)))
    except ImportError:
        pass  # tree-only artifacts do not need torch
    if cancel_token:
        cancel_token.check()
    recording = resample_recording(
        load_prediction_recording(input_csv, sample_rate_hz), artifact["sample_rate_hz"]
    )
    window_set = make_windows(
        recording, artifact["window_seconds"], artifact["hop_seconds"]
    )
    parts = []
    for offset in range(0, len(window_set.samples), 64):
        if cancel_token:
            cancel_token.check()
        parts.append(
            predict_probabilities(artifact, window_set.samples[offset : offset + 64])
        )
        if progress_callback:
            progress_callback(
                {
                    "message": "Preparing replay predictions",
                    "percent": min(100, 100 * (offset + 64) / len(window_set.samples)),
                }
            )
    probabilities = np.vstack(parts)
    indices = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    class_names = np.asarray(artifact["class_names"])
    accepted = confidence >= artifact["confidence_threshold"]
    labels = np.where(accepted, class_names[indices], "low_confidence/unknown")
    frame = pd.DataFrame(
        {
            "window_start_s": window_set.start_times_s,
            "window_end_s": window_set.start_times_s + artifact["window_seconds"],
            "predicted_activity": labels,
            "most_likely_activity": class_names[indices],
            "confidence": confidence,
            "accepted": accepted,
        }
    )
    for class_index, class_name in enumerate(class_names):
        frame[f"probability_{class_name}"] = probabilities[:, class_index]
    smoothed = causal_smooth(probabilities, window_set.recording_ids)
    frame["smoothed_activity"] = class_names[smoothed.argmax(1)]
    frame["smoothed_confidence"] = smoothed.max(1)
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
        "sample_rate_hz": recording.sample_rate_hz,
        "timing_note": "Replay time follows acquisition row order at the measured sample rate",
        "note": "low_confidence/unknown is a confidence rejection, not a verified unseen-activity label.",
    }
    return ReplayResult(frame, summary, recording)


def replay(
    input_csv: str | Path, artifact_path: str | Path
) -> tuple[pd.DataFrame, dict]:
    result = predict_recording(input_csv, load_artifact(artifact_path))
    return result.frame, result.summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a filtered EMG CSV with a saved EMG-ActivityNet model."
    )
    parser.add_argument("input_csv")
    parser.add_argument("--model", default="artifacts_v1/emg_activitynet_model.joblib")
    parser.add_argument("--output", default="artifacts_v1/replay_predictions.csv")
    parser.add_argument("--summary", default="artifacts_v1/replay_summary.json")
    args = parser.parse_args()
    frame, summary = replay(args.input_csv, args.model)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

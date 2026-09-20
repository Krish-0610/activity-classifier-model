"""Train and evaluate EMG-ActivityNet with leakage-safe trial folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np

from .data import combine_windows, load_dataset, make_windows
from .features import extract_features
from .models import CNNBundle, fit_cnn, make_random_forest, predict_cnn_proba, set_seed


def _sklearn_metrics():
    try:
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    except ImportError as error:
        raise ImportError("Install project dependencies first: python -m pip install -r requirements.txt") from error
    return accuracy_score, classification_report, confusion_matrix, f1_score


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def prepare_windows(data_dir: str | Path, window_seconds: float, hop_seconds: float):
    recordings = load_dataset(data_dir)
    sample_rates = np.array([recording.sample_rate_hz for recording in recordings])
    if not np.allclose(sample_rates, sample_rates[0], rtol=0.01):
        raise ValueError("Recordings have inconsistent sample rates; resampling is required before training")
    windows = combine_windows([make_windows(item, window_seconds, hop_seconds) for item in recordings])
    return recordings, windows, float(np.median(sample_rates))


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    accuracy_score, classification_report, confusion_matrix, f1_score = _sklearn_metrics()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names))).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=np.arange(len(class_names)), target_names=class_names,
            output_dict=True, zero_division=0,
        ),
    }


def evaluate_feature_model(features, labels, trials, class_names, *, seed: int, trees: int):
    """Leave-one-trial-out evaluation for the engineered-feature model."""
    fold_results, probabilities, actual = [], [], []
    for held_out_trial in sorted(np.unique(trials)):
        train_mask, test_mask = trials != held_out_trial, trials == held_out_trial
        model = make_random_forest(seed + int(held_out_trial), trees)
        model.fit(features[train_mask], labels[train_mask])
        proba = model.predict_proba(features[test_mask])
        prediction = np.argmax(proba, axis=1)
        result = _metrics(labels[test_mask], prediction, class_names)
        result.update({"held_out_trial": int(held_out_trial), "train_windows": int(train_mask.sum()), "test_windows": int(test_mask.sum())})
        fold_results.append(result)
        probabilities.append(proba)
        actual.append(labels[test_mask])
    combined_y = np.concatenate(actual)
    combined_p = np.vstack(probabilities)
    return {"folds": fold_results, "overall": _metrics(combined_y, np.argmax(combined_p, axis=1), class_names), "probabilities": combined_p, "actual": combined_y}


def evaluate_cnn_model(windows, labels, trials, class_names, *, epochs: int, batch_size: int, seed: int):
    """Leave-one-trial-out evaluation for the compact 1D CNN."""
    fold_results, probabilities, actual = [], [], []
    for held_out_trial in sorted(np.unique(trials)):
        train_mask, test_mask = trials != held_out_trial, trials == held_out_trial
        bundle = fit_cnn(windows[train_mask], labels[train_mask], len(class_names), epochs=epochs, batch_size=batch_size, seed=seed + int(held_out_trial))
        proba = predict_cnn_proba(bundle, windows[test_mask])
        prediction = np.argmax(proba, axis=1)
        result = _metrics(labels[test_mask], prediction, class_names)
        result.update({"held_out_trial": int(held_out_trial), "train_windows": int(train_mask.sum()), "test_windows": int(test_mask.sum())})
        fold_results.append(result)
        probabilities.append(proba)
        actual.append(labels[test_mask])
    combined_y = np.concatenate(actual)
    combined_p = np.vstack(probabilities)
    return {"folds": fold_results, "overall": _metrics(combined_y, np.argmax(combined_p, axis=1), class_names), "probabilities": combined_p, "actual": combined_y}


def calibrate_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Set low-confidence rejection from out-of-fold known-class predictions."""
    confidence = probabilities.max(axis=1)
    correct = confidence[np.argmax(probabilities, axis=1) == labels]
    source = correct if len(correct) else confidence
    # A conservative fifth percentile keeps ordinary known windows accepted while
    # exposing ambiguous windows. It is not an unseen-activity detector.
    return float(np.quantile(source, 0.05))


def _compact_report(result: dict) -> dict:
    return {"folds": result["folds"], "overall": result["overall"]}


def train(args: argparse.Namespace) -> dict:
    try:
        import joblib
    except ImportError as error:
        raise ImportError("Install project dependencies first: python -m pip install -r requirements.txt") from error
    set_seed(args.seed)
    recordings, window_set, sample_rate_hz = prepare_windows(args.data_dir, args.window_seconds, args.hop_seconds)
    class_names = sorted({recording.exercise for recording in recordings})
    label_to_index = {name: index for index, name in enumerate(class_names)}
    labels = np.array([label_to_index[label] for label in window_set.labels], dtype=np.int64)
    features = extract_features(window_set.samples, sample_rate_hz)

    feature_result = evaluate_feature_model(features, labels, window_set.trials, class_names, seed=args.seed, trees=args.rf_trees)
    cnn_result = evaluate_cnn_model(window_set.samples, labels, window_set.trials, class_names, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    selected_name, selected_result = max(
        [("feature_random_forest", feature_result), ("cnn", cnn_result)],
        key=lambda item: item[1]["overall"]["macro_f1"],
    )
    threshold = calibrate_threshold(selected_result["probabilities"], selected_result["actual"])

    if selected_name == "feature_random_forest":
        final_model = make_random_forest(args.seed, args.rf_trees)
        final_model.fit(features, labels)
        model_payload = {"model": final_model}
    else:
        model_payload = {"cnn_bundle": fit_cnn(window_set.samples, labels, len(class_names), epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)}

    artifact = {
        "format_version": 1,
        "model_type": selected_name,
        "class_names": class_names,
        "sample_rate_hz": sample_rate_hz,
        "window_seconds": args.window_seconds,
        "hop_seconds": args.hop_seconds,
        "feature_count": int(features.shape[1]),
        "confidence_threshold": threshold,
        **model_payload,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "emg_activitynet_model.joblib"
    joblib.dump(artifact, artifact_path)

    report = {
        "dataset": {"recordings": len(recordings), "windows": len(labels), "classes": class_names, "sample_rate_hz": sample_rate_hz},
        "windowing": {"window_seconds": args.window_seconds, "hop_seconds": args.hop_seconds},
        "split": "leave-one-trial-out; complete recordings are held out before windowing/model fitting",
        "models": {"feature_random_forest": _compact_report(feature_result), "cnn": _compact_report(cnn_result)},
        "selected_model": selected_name,
        "confidence_threshold": threshold,
        "artifact": str(artifact_path),
        "warning": "Confidence rejection is calibrated only on known P002 activities; it is not validation for truly unknown activities.",
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EMG-ActivityNet on filtered P002 CSV files.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--hop-seconds", type=float, default=0.5)
    parser.add_argument("--rf-trees", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    report = train(build_parser().parse_args())
    print(f"Selected model: {report['selected_model']}")
    print(f"Macro F1: {report['models'][report['selected_model']]['overall']['macro_f1']:.3f}")
    print(f"Saved artifact: {report['artifact']}")


if __name__ == "__main__":
    main()

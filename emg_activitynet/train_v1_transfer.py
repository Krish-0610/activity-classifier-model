"""Retrain the v1 hybrid on P002/P003; validate and test on disjoint P004 trials."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data.features import ENHANCED_FEATURE_NAMES, extract_enhanced_features
from .data.recordings import make_windows, resample_recording
from .models.artifacts import load_artifact
from .models.classifiers import (
    fit_cnn,
    fit_temperature,
    make_extra_trees,
    predict_cnn_proba,
    temperature_scale,
)
from .paths import PROJECT_ROOT
from .train_v2 import (
    ACTIVITY_ALIASES,
    EVALUATION_PARTICIPANT,
    TEST_TRIALS,
    TRAIN_PARTICIPANTS,
    collect_recordings,
    recording_report,
    split_indices,
)
from .training.experiment import atomic_joblib, atomic_json, fingerprint, metrics, rejection_threshold


def prepare_transfer_data(data_dir: Path):
    records, classes = collect_recordings(data_dir)
    windows, features, labels, participants, trials, ids, starts = [], [], [], [], [], [], []
    label_index = {name: i for i, name in enumerate(classes)}
    for person, record in records:
        batch = make_windows(resample_recording(record, 1000.0))
        windows.append(batch.samples)
        features.append(np.vstack([
            extract_enhanced_features(batch.samples[start : start + 128], 1000.0)
            for start in range(0, len(batch.samples), 128)
        ]))
        count = len(batch.samples)
        labels.extend([label_index[record.exercise]] * count)
        participants.extend([person] * count)
        trials.extend([record.trial_no] * count)
        ids.extend([str(record.path.resolve())] * count)
        starts.extend(batch.start_times_s)
    return (
        np.concatenate(windows), np.vstack(features), np.asarray(labels),
        np.asarray(participants), np.asarray(trials), np.asarray(ids),
        np.asarray(starts), classes, records,
    )


def select_blend(ml_probabilities, dl_probabilities, labels, recording_ids, classes):
    """Use P004 validation recordings only; ties favor the simpler tree branch."""
    choices = []
    for weight in np.linspace(0, 1, 11):
        probability = weight * ml_probabilities + (1 - weight) * dl_probabilities
        recording = recording_report(labels, probability, recording_ids, classes)
        window = metrics(labels, probability, classes)
        choices.append({
            "ml_weight": float(weight),
            "recording_accuracy": recording["accuracy"],
            "window_macro_f1": window["macro_f1"],
        })
    selected = max(choices, key=lambda row: (
        row["recording_accuracy"], row["window_macro_f1"], row["ml_weight"]
    ))
    return selected["ml_weight"], choices


def evaluate_branch(y, p, ids, classes):
    return {
        "windows": len(y),
        "window_metrics": metrics(y, p, classes),
        "recording_metrics": recording_report(y, p, ids, classes),
    }


def run(data_dir: Path, output_dir: Path, template_model: Path):
    import torch

    torch.set_num_threads(2)
    template = load_artifact(template_model)
    if template["model_type"] != "hybrid_ensemble":
        raise ValueError("Template model must be the v1 hybrid ensemble")
    signals, features, y, participants, trials, ids, starts, classes, records = (
        prepare_transfer_data(Path(data_dir))
    )
    if classes != template["class_names"]:
        raise ValueError("Activity classes differ from the v1 template")
    train, validation, test = split_indices(participants, trials, ids)
    print(f"Windows: train={len(train)}, validation={len(validation)}, test={len(test)}", flush=True)
    tree_parameters = template["tree_parameters"]
    tree = make_extra_trees(42, **tree_parameters).fit(features[train], y[train])
    ml_validation_raw = tree.predict_proba(features[validation])
    ml_test_raw = tree.predict_proba(features[test])
    print("Fitted v1 ExtraTrees branch", flush=True)

    seeds = tuple(template["config"]["seeds"])
    epochs = int(template["temporal_epochs"])
    bundles, dl_validation_parts, dl_test_parts = [], [], []
    for seed in seeds:
        bundle = fit_cnn(
            signals[train], y[train], len(classes),
            epochs=epochs,
            batch_size=int(template["config"]["batch_size"]),
            seed=seed,
            features=features[train],
            progress=lambda entry, s=seed: print(
                f"Temporal seed {s}: epoch {entry['epoch']}/{epochs}",
                flush=True,
            ) if entry["epoch"] == 1 or entry["epoch"] % 5 == 0 or entry["epoch"] == epochs else None,
        )
        bundles.append(bundle)
        dl_validation_parts.append(predict_cnn_proba(bundle, signals[validation], features[validation]))
        dl_test_parts.append(predict_cnn_proba(bundle, signals[test], features[test]))
        print(f"Completed temporal seed {seed}", flush=True)
    dl_validation_raw = np.mean(dl_validation_parts, axis=0)
    dl_test_raw = np.mean(dl_test_parts, axis=0)

    ml_temperature = fit_temperature(ml_validation_raw, y[validation])
    dl_temperature = fit_temperature(dl_validation_raw, y[validation])
    ml_validation = temperature_scale(ml_validation_raw, ml_temperature)
    dl_validation = temperature_scale(dl_validation_raw, dl_temperature)
    ml_test = temperature_scale(ml_test_raw, ml_temperature)
    dl_test = temperature_scale(dl_test_raw, dl_temperature)
    ml_weight, blend_search = select_blend(
        ml_validation, dl_validation, y[validation], ids[validation], classes
    )
    ensemble_validation = ml_weight * ml_validation + (1 - ml_weight) * dl_validation
    ensemble_test = ml_weight * ml_test + (1 - ml_weight) * dl_test
    threshold = rejection_threshold(ensemble_validation, y[validation])

    artifact = {
        "format_version": 2,
        "project_version": "1.1.0-transfer",
        "evaluation_protocol": "P002+P003 fit; P004 trial 1 calibration/blend; P004 trials 2-3 test",
        "model_type": "hybrid_ensemble",
        "model": tree,
        "cnn_bundles": bundles,
        "class_names": classes,
        "sample_rate_hz": 1000.0,
        "window_seconds": 1.0,
        "hop_seconds": 0.5,
        "feature_count": len(ENHANCED_FEATURE_NAMES),
        "feature_names": list(ENHANCED_FEATURE_NAMES),
        "confidence_threshold": threshold,
        "preprocessing": template.get("preprocessing"),
        "dataset_fingerprint": fingerprint([record for person, record in records if person in TRAIN_PARTICIPANTS]),
        "tree_parameters": tree_parameters,
        "temporal_epochs": epochs,
        "seeds": list(seeds),
        "ml_temperature": ml_temperature,
        "dl_temperature": dl_temperature,
        "ml_weight": ml_weight,
        "config": {"cpu_threads": 2, "batch_size": int(template["config"]["batch_size"])},
        "train_participants": list(TRAIN_PARTICIPANTS),
        "validation_participant": EVALUATION_PARTICIPANT,
    }
    branch_probabilities = {
        "extra_trees": (ml_validation, ml_test),
        "temporal_network": (dl_validation, dl_test),
        "hybrid_ensemble": (ensemble_validation, ensemble_test),
    }
    report = {
        "project_version": "1.1.0-transfer",
        "template_artifact": str(Path(template_model).resolve()),
        "classes": classes,
        "activity_aliases": ACTIVITY_ALIASES,
        "split": {
            "train_participants": list(TRAIN_PARTICIPANTS),
            "validation_participant": EVALUATION_PARTICIPANT,
            "validation_trials": [1],
            "test_participant": EVALUATION_PARTICIPANT,
            "test_trials": list(TEST_TRIALS),
            "train_recordings": sorted(set(ids[train])),
            "validation_recordings": sorted(set(ids[validation])),
            "test_recordings": sorted(set(ids[test])),
        },
        "window_counts": {"train": len(train), "validation": len(validation), "test": len(test)},
        "training": {"tree_parameters": tree_parameters, "temporal_epochs": epochs, "seeds": list(seeds)},
        "calibration": {
            "ml_temperature": ml_temperature,
            "dl_temperature": dl_temperature,
            "ml_weight": ml_weight,
            "confidence_threshold": threshold,
            "blend_search": blend_search,
        },
        "branches": {
            name: {
                "validation": evaluate_branch(y[validation], val, ids[validation], classes),
                "test": evaluate_branch(y[test], tst, ids[test], classes),
            }
            for name, (val, tst) in branch_probabilities.items()
        },
        "warning": "P004 validation and test are different recordings from the same collection day. Calibration and blend selection use P004 trial 1, so this is a patient-adapted same-day test, not unseen-patient generalization.",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_joblib(output_dir / "emg_activitynet_model.joblib", artifact)
    atomic_json(output_dir / "metrics.json", report)
    pd.DataFrame({
        "recording": ids[test],
        "trial": trials[test],
        "window_start_s": starts[test],
        "actual": np.asarray(classes)[y[test]],
        "predicted": np.asarray(classes)[ensemble_test.argmax(1)],
        "confidence": ensemble_test.max(1),
        "accepted": ensemble_test.max(1) >= threshold,
    }).to_csv(output_dir / "test_predictions.csv", index=False)
    for name, branch in report["branches"].items():
        test_report = branch["test"]
        print(
            f"{name}: P004 test macro F1={test_report['window_metrics']['macro_f1']:.3f}, "
            f"recordings={test_report['recording_metrics']['correct_count']}/18",
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--template-model", type=Path,
        default=PROJECT_ROOT / "artifacts_v1" / "emg_activitynet_model.joblib",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "artifacts_v1" / "p002_p003_transfer",
    )
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.template_model)


if __name__ == "__main__":
    main()

"""Train on P002/P003 and evaluate on disjoint P004 recordings."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from .data.features import ENHANCED_FEATURE_NAMES, extract_enhanced_features
from .data.recordings import (
    MUSCLE_COLUMNS,
    discover_filtered_files,
    load_recording,
    make_windows,
    parse_metadata,
    resample_recording,
)
from .models.classifiers import make_extra_trees
from .paths import PROJECT_ROOT
from .training.experiment import atomic_joblib, atomic_json, metrics, recording_metrics, rejection_threshold


TRAIN_PARTICIPANTS = ("P002", "P003")
EVALUATION_PARTICIPANT = "P004"
VALIDATION_TRIALS = (1,)
TEST_TRIALS = (2, 3)
TREE_REFERENCE = {"n_estimators": 700, "max_features": 0.5, "min_samples_leaf": 2}
FEATURE_COUNTS = (40, 156)
REGULARIZATION_VALUES = (0.01, 0.1, 1.0)
WEIGHT_MODES = ("window", "recording")
ACTIVITY_ALIASES = {"calf_raises": "calf_raise"}


def collect_recordings(data_dir: Path):
    """Check participant provenance and complete class/trial coverage."""
    records = []
    for participant in (*TRAIN_PARTICIPANTS, EVALUATION_PARTICIPANT):
        folder = data_dir / participant
        paths = discover_filtered_files(folder)
        if not paths:
            raise FileNotFoundError(f"No wide filtered CSVs found in {folder}")
        for path in paths:
            metadata = parse_metadata(path)
            if metadata.get("participant") != participant:
                raise ValueError(f"Participant metadata does not match folder: {path}")
            record = load_recording(path)
            records.append(
                (participant, replace(record, exercise=ACTIVITY_ALIASES.get(record.exercise, record.exercise)))
            )
    classes = sorted({record.exercise for _, record in records})
    if len(classes) < 2:
        raise ValueError("At least two activities are required")
    counts = Counter((person, record.exercise, record.trial_no) for person, record in records)
    expected = {
        (person, activity, trial)
        for person in (*TRAIN_PARTICIPANTS, EVALUATION_PARTICIPANT)
        for activity in classes
        for trial in (1, 2, 3)
    }
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        missing = sorted(expected - set(counts))
        duplicates = sorted(key for key, count in counts.items() if count != 1)
        extra = sorted(set(counts) - expected)
        raise ValueError(f"Incomplete dataset; missing={missing}, duplicates={duplicates}, extra={extra}")
    return records, classes


def prepare_windows(data_dir: Path):
    records, classes = collect_recordings(data_dir)
    features, labels, participants, trials, recording_ids = [], [], [], [], []
    for person, record in records:
        windows = make_windows(resample_recording(record, 1000.0))
        feature_parts = [
            extract_enhanced_features(windows.samples[i : i + 128], 1000.0)
            for i in range(0, len(windows.samples), 128)
        ]
        features.append(np.vstack(feature_parts))
        labels.extend([classes.index(record.exercise)] * len(windows.samples))
        participants.extend([person] * len(windows.samples))
        trials.extend([record.trial_no] * len(windows.samples))
        recording_ids.extend([str(record.path.resolve())] * len(windows.samples))
    return (
        np.vstack(features),
        np.asarray(labels),
        np.asarray(participants),
        np.asarray(trials),
        np.asarray(recording_ids),
        classes,
        records,
    )


def split_indices(participants, trials, recording_ids):
    train = np.flatnonzero(np.isin(participants, TRAIN_PARTICIPANTS))
    validation = np.flatnonzero(
        (participants == EVALUATION_PARTICIPANT) & np.isin(trials, VALIDATION_TRIALS)
    )
    test = np.flatnonzero(
        (participants == EVALUATION_PARTICIPANT) & np.isin(trials, TEST_TRIALS)
    )
    for left, right in ((train, validation), (train, test), (validation, test)):
        if not len(left) or not len(right) or set(recording_ids[left]) & set(recording_ids[right]):
            raise ValueError("Empty or overlapping recording split")
    return train, validation, test


def equal_recording_weights(recording_ids):
    """Give every recording the same total weight and keep mean weight at one."""
    _, inverse, counts = np.unique(recording_ids, return_inverse=True, return_counts=True)
    return len(recording_ids) / (len(counts) * counts[inverse])


def fit_candidate(x, y, ids, indices, candidate):
    columns = np.arange(candidate["feature_count"])
    x_train = x[indices][:, columns]
    y_train = y[indices]
    if candidate["model_type"] == "enhanced_extra_trees":
        return make_extra_trees(42, **TREE_REFERENCE).fit(x_train, y_train)
    equal_recordings = candidate["weight_mode"] == "recording"
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=candidate["C"],
            class_weight=None if equal_recordings else "balanced",
            max_iter=2000,
            random_state=42,
        ),
    )
    if equal_recordings:
        weights = equal_recording_weights(ids[indices])
        model.fit(
            x_train,
            y_train,
            standardscaler__sample_weight=weights,
            logisticregression__sample_weight=weights,
        )
    else:
        model.fit(x_train, y_train)
    return model


def predict_candidate(model, x, indices, candidate):
    return model.predict_proba(x[indices, : candidate["feature_count"]])


def recording_report(y, probabilities, ids, classes):
    result = recording_metrics(y, probabilities, ids, classes)
    rows = result["recordings"]
    result["confusion_matrix"] = confusion_matrix(
        [classes.index(row["actual"]) for row in rows],
        [classes.index(row["predicted"]) for row in rows],
        labels=np.arange(len(classes)),
    ).tolist()
    result["errors"] = [row for row in rows if not row["correct"]]
    result["correct_count"] = int(sum(row["correct"] for row in rows))
    result["count"] = len(rows)
    return result


def signal_audit(records):
    """Summarize observable file, timing, and signal properties without relabeling."""
    rows = []
    for person, record in records:
        metadata = parse_metadata(record.path)
        columns = pd.read_csv(record.path, comment="#", nrows=0).columns.tolist()
        raw_exercise = metadata.get("exercise", "")
        raw_label = metadata.get("label", raw_exercise)
        row = {
            "participant": person,
            "activity": record.exercise,
            "trial": record.trial_no,
            "recording": str(record.path.resolve()),
            "date": metadata.get("session", "")[:10],
            "metadata_label_consistent": (
                ACTIVITY_ALIASES.get(raw_label, raw_label) == record.exercise
            ),
            "channel_header_order_matches": (
                [column for column in columns if column in MUSCLE_COLUMNS] == MUSCLE_COLUMNS
            ),
            "filtered_mV_headers_present": all(column in columns for column in MUSCLE_COLUMNS),
            "sample_rate_hz": record.sample_rate_hz,
            "samples": len(record.samples),
            "interior_rows_removed": record.interior_rows_removed,
            "edge_rows_removed": record.edge_rows_removed,
            "timing_reversals": record.timing_reversals,
            "timing_duplicates": record.timing_duplicates,
        }
        rms = np.sqrt(np.mean(record.samples.astype(np.float64) ** 2, axis=0))
        for channel, value in enumerate(rms, 1):
            row[f"muscle{channel}_rms_mV"] = float(value)
        rows.append(row)
    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby(["participant", "activity"], as_index=False)
        .agg(
            recordings=("recording", "size"),
            **{
                f"muscle{channel}_median_rms_mV": (f"muscle{channel}_rms_mV", "median")
                for channel in range(1, 5)
            },
        )
    )
    return detailed, summary


def source_fold_indices(participants, ids):
    folds = []
    for held_out in TRAIN_PARTICIPANTS:
        train = np.flatnonzero((participants != held_out) & np.isin(participants, TRAIN_PARTICIPANTS))
        validation = np.flatnonzero(participants == held_out)
        if not len(train) or not len(validation) or set(ids[train]) & set(ids[validation]):
            raise ValueError("Source-patient folds must be nonempty and recording-disjoint")
        folds.append((held_out, train, validation))
    return folds


def evaluate_source_candidate(candidate, x, y, ids, classes, folds):
    reports = []
    held_out_probabilities = []
    held_out_labels = []
    for held_out, train, validation in folds:
        model = fit_candidate(x, y, ids, train, candidate)
        probabilities = predict_candidate(model, x, validation, candidate)
        window = metrics(y[validation], probabilities, classes)
        recording = recording_report(y[validation], probabilities, ids[validation], classes)
        reports.append({
            "held_out_participant": held_out,
            "train_recordings": sorted(set(ids[train])),
            "validation_recordings": sorted(set(ids[validation])),
            "window_macro_f1": window["macro_f1"],
            "recording_accuracy": recording["accuracy"],
            "recording_confusion_matrix": recording["confusion_matrix"],
        })
        held_out_probabilities.append(probabilities)
        held_out_labels.append(y[validation])
    return {
        "candidate": candidate,
        "folds": reports,
        "mean_recording_accuracy": float(np.mean([r["recording_accuracy"] for r in reports])),
        "mean_window_macro_f1": float(np.mean([r["window_macro_f1"] for r in reports])),
    }, np.vstack(held_out_probabilities), np.concatenate(held_out_labels)


def candidate_rank(result):
    candidate = result["candidate"]
    return (
        result["mean_recording_accuracy"],
        result["mean_window_macro_f1"],
        -candidate.get("C", float("inf")),
        -candidate["feature_count"],
        candidate.get("weight_mode") == "recording",
    )


def adoption_decision(source_accuracy, baseline_source_accuracy, correct_count, window_f1, baseline_window_f1):
    result = {
        "source_recording_accuracy_improved": source_accuracy > baseline_source_accuracy + 1e-12,
        "p004_at_least_12_of_18": correct_count >= 12,
        "p004_window_f1_not_lower": window_f1 + 1e-12 >= baseline_window_f1,
        "baseline_source_recording_accuracy": baseline_source_accuracy,
        "baseline_p004_window_macro_f1": baseline_window_f1,
    }
    result["adopted"] = all(result[key] for key in (
        "source_recording_accuracy_improved", "p004_at_least_12_of_18", "p004_window_f1_not_lower"
    ))
    return result


def run(data_dir: Path, output_dir: Path, baseline_dir: Path | None = None):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    baseline_dir = Path(baseline_dir) if baseline_dir is not None else output_dir.parent
    baseline_path = baseline_dir / "metrics.json"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Existing v2 baseline metrics not found: {baseline_path}")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    x, y, participants, trials, ids, classes, records = prepare_windows(data_dir)
    train, validation, test = split_indices(participants, trials, ids)
    folds = source_fold_indices(participants, ids)
    audit, activity_summary = signal_audit(records)
    print(f"Windows: source={len(train)}, P004 trial 1={len(validation)}, trials 2-3={len(test)}", flush=True)
    candidates = [
        {"model_type": "enhanced_logistic_regression", "feature_count": count, "C": c, "weight_mode": weight}
        for count, c, weight in product(FEATURE_COUNTS, REGULARIZATION_VALUES, WEIGHT_MODES)
    ]
    reference = {"model_type": "enhanced_extra_trees", "feature_count": 156, "parameters": TREE_REFERENCE}
    baseline_recipe = {"model_type": "enhanced_logistic_regression", "feature_count": 156, "C": 0.1, "weight_mode": "window"}
    results = []
    source_outputs = {}
    for candidate in [*candidates, reference]:
        result, oof_probabilities, oof_labels = evaluate_source_candidate(
            candidate, x, y, ids, classes, folds
        )
        results.append(result)
        source_outputs[json.dumps(candidate, sort_keys=True)] = (oof_probabilities, oof_labels)
        print(
            f"Source CV recording={result['mean_recording_accuracy']:.3f} "
            f"window F1={result['mean_window_macro_f1']:.3f} / {candidate}",
            flush=True,
        )
    selected = max(results, key=candidate_rank)
    incumbent_source = next(r for r in results if r["candidate"] == baseline_recipe)
    candidate = selected["candidate"]
    model = fit_candidate(x, y, ids, train, candidate)
    p004_probabilities = predict_candidate(model, x, np.flatnonzero(participants == EVALUATION_PARTICIPANT), candidate)
    p004_indices = np.flatnonzero(participants == EVALUATION_PARTICIPANT)
    oof_probabilities, oof_labels = source_outputs[json.dumps(candidate, sort_keys=True)]
    threshold = rejection_threshold(oof_probabilities, oof_labels)
    artifact = {
        "format_version": 2,
        "project_version": "2.1.0-experiment",
        "evaluation_protocol": "P002/P003 source-patient CV selects model; fit P002+P003; P004 exploratory target",
        "model_type": candidate["model_type"],
        "model": model,
        "class_names": classes,
        "sample_rate_hz": 1000.0,
        "window_seconds": 1.0,
        "hop_seconds": 0.5,
        "feature_count": candidate["feature_count"],
        "feature_indices": list(range(candidate["feature_count"])),
        "feature_names": list(ENHANCED_FEATURE_NAMES[: candidate["feature_count"]]),
        "confidence_threshold": threshold,
        "ml_temperature": 1.0,
        "model_parameters": candidate,
        "train_participants": list(TRAIN_PARTICIPANTS),
        "target_participant": EVALUATION_PARTICIPANT,
    }
    p004_reports = {}
    for name, subset in (
        ("trial_1", trials[p004_indices] == 1),
        ("trials_2_3", np.isin(trials[p004_indices], TEST_TRIALS)),
        ("all_trials", np.ones(len(p004_indices), dtype=bool)),
    ):
        indices, probabilities = p004_indices[subset], p004_probabilities[subset]
        p004_reports[name] = {
            "windows": len(indices),
            "window_metrics": metrics(y[indices], probabilities, classes),
            "recording_metrics": recording_report(y[indices], probabilities, ids[indices], classes),
        }
    p004_test = p004_reports["trials_2_3"]
    baseline_test_accuracy = baseline["test_recording_level"]["accuracy"]
    baseline_test_f1 = baseline["test"]["macro_f1"]
    acceptance = adoption_decision(
        selected["mean_recording_accuracy"],
        incumbent_source["mean_recording_accuracy"],
        p004_test["recording_metrics"]["correct_count"],
        p004_test["window_metrics"]["macro_f1"],
        baseline_test_f1,
    )
    acceptance["baseline_p004_recording_accuracy"] = baseline_test_accuracy
    report = {
        "project_version": "2.1.0-experiment",
        "classes": classes,
        "train_participants": list(TRAIN_PARTICIPANTS),
        "target_participant": EVALUATION_PARTICIPANT,
        "activity_aliases": ACTIVITY_ALIASES,
        "source_candidate_results": results,
        "selected_candidate": candidate,
        "selected_source_scores": {
            "mean_recording_accuracy": selected["mean_recording_accuracy"],
            "mean_window_macro_f1": selected["mean_window_macro_f1"],
        },
        "p004": p004_reports,
        "acceptance": acceptance,
        "confidence_threshold": threshold,
        "signal_audit": {
            "recordings": len(audit),
            "metadata_label_mismatches": int((~audit["metadata_label_consistent"]).sum()),
            "channel_header_order_mismatches": int((~audit["channel_header_order_matches"]).sum()),
            "note": "CSV headers confirm column names and order, not anatomical electrode placement or physical unit calibration.",
        },
        "warning": "P004 was inspected in earlier experiments and all trials are from one day; this target score is exploratory, not an independent test of new-patient generalization.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_dir / "signal_audit.csv", index=False)
    activity_summary.to_csv(output_dir / "activity_signal_summary.csv", index=False)
    p004_predictions = pd.DataFrame({
        "recording": ids[p004_indices],
        "trial": trials[p004_indices],
        "actual": np.asarray(classes)[y[p004_indices]],
        "predicted": np.asarray(classes)[p004_probabilities.argmax(axis=1)],
        "confidence": p004_probabilities.max(axis=1),
    })
    p004_predictions.to_csv(output_dir / "p004_predictions.csv", index=False)
    atomic_joblib(output_dir / "emg_activitynet_model.joblib", artifact)
    atomic_json(output_dir / "metrics.json", report)
    if acceptance["adopted"]:
        shutil.copy2(baseline_dir / "emg_activitynet_model.joblib", baseline_dir / "previous_model.joblib")
        shutil.copy2(baseline_path, baseline_dir / "previous_metrics.json")
        atomic_joblib(baseline_dir / "emg_activitynet_model.joblib", artifact)
        atomic_json(baseline_path, report)
    print(
        f"P004 trials 2-3: {p004_test['recording_metrics']['correct_count']}/18 recordings, "
        f"window macro F1={p004_test['window_metrics']['macro_f1']:.3f}; "
        f"adopted={acceptance['adopted']}",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts_v2" / "accuracy_experiment")
    parser.add_argument("--baseline-dir", type=Path, default=PROJECT_ROOT / "artifacts_v2")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.baseline_dir)


if __name__ == "__main__":
    main()

"""Nested trial validation, progress/cancellation, and reproducible v1 runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from ..data.features import ENHANCED_FEATURE_NAMES, extract_enhanced_features
from ..data.recordings import (
    combine_windows,
    load_dataset,
    make_windows,
    resample_recording,
)
from ..models.classifiers import (
    fit_cnn,
    fit_temperature,
    make_extra_trees,
    make_random_forest,
    predict_cnn_proba,
    require_torch,
    temperature_scale,
)
from ..paths import PROJECT_ROOT

MODEL_NAMES = (
    "feature_random_forest",
    "cnn",
    "enhanced_extra_trees",
    "temporal_feature_net",
    "hybrid_ensemble",
)


@dataclass(frozen=True)
class ExperimentConfig:
    data_dir: str = "data"
    output_dir: str = "artifacts_v1"
    window_seconds: float = 1.0
    hop_seconds: float = 0.5
    target_sample_rate_hz: float = 1000.0
    rf_trees: int = 300
    extra_trees: int = 700
    baseline_epochs: int = 15
    epochs: int = 80
    batch_size: int = 32
    seeds: tuple[int, ...] = (42, 43, 44)
    cpu_threads: int = 2
    patience: int = 10
    profile: str = "submission"
    models: tuple[str, ...] = MODEL_NAMES
    resume: bool = True

    def validate(self):
        for key in ("window_seconds", "hop_seconds", "target_sample_rate_hz"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in (
            "rf_trees",
            "extra_trees",
            "baseline_epochs",
            "epochs",
            "batch_size",
            "cpu_threads",
            "patience",
        ):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if not self.seeds or self.profile not in ("submission", "quick"):
            raise ValueError("Choose submission/quick profile and at least one seed")
        if not self.models or set(self.models) - set(MODEL_NAMES):
            raise ValueError("Unknown or empty model selection")
        if "hybrid_ensemble" in self.models and not {
            "enhanced_extra_trees",
            "temporal_feature_net",
        } <= set(self.models):
            raise ValueError(
                "Ensemble requires ExtraTrees and the temporal-feature model"
            )

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("seeds", "models"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


class ExperimentCancelled(Exception):
    pass


class CancelToken:
    def __init__(self):
        self.event = threading.Event()

    def cancel(self):
        self.event.set()

    def check(self):
        if self.event.is_set():
            raise ExperimentCancelled(
                "Training cancelled; completed folds are available for resume"
            )


@dataclass
class ExperimentResult:
    report: dict
    artifact_path: Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_joblib(path, value):
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        joblib.dump(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(recordings):
    digest = hashlib.sha256()
    for recording in sorted(recordings, key=lambda r: r.path.name):
        digest.update(recording.path.name.encode())
        with recording.path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def checkpoint_keys(config, dataset_hash):
    """Canonical identity plus v1 relative-path aliases for CLI/GUI resume."""
    settings = {
        key: value
        for key, value in asdict(config).items()
        if key not in ("resume", "output_dir")
    }
    resolved = Path(config.data_dir).resolve()
    aliases = [str(resolved), config.data_dir]
    try:
        aliases.append(str(resolved.relative_to(PROJECT_ROOT)))
    except ValueError:
        pass
    keys = []
    for data_dir in aliases:
        values = {**settings, "data_dir": data_dir}
        keys.append(
            hashlib.sha256(
                json.dumps(
                    [dataset_hash, values, "nested-v1.1"], sort_keys=True
                ).encode()
            ).hexdigest()
        )
    return keys


def prepare_data(config):
    recordings = load_dataset(config.data_dir)
    seen, hashes = set(), set()
    classes = sorted({r.exercise for r in recordings})
    trials = sorted({r.trial_no for r in recordings})
    if len(classes) < 2 or len(trials) < 3:
        raise ValueError(
            "Nested trial evaluation needs at least two activities and three trials"
        )
    for r in recordings:
        key = (r.exercise, r.trial_no)
        signal_hash = hashlib.sha256(r.samples.tobytes()).hexdigest()
        if key in seen or signal_hash in hashes:
            raise ValueError(f"Duplicate activity/trial or signal: {r.path.name}")
        seen.add(key)
        hashes.add(signal_hash)
    missing = set(product(classes, trials)) - seen
    if missing:
        raise ValueError(
            f"Every activity must appear in every trial; missing {sorted(missing)}"
        )
    aligned = [resample_recording(r, config.target_sample_rate_hz) for r in recordings]
    windows = combine_windows(
        [make_windows(r, config.window_seconds, config.hop_seconds) for r in aligned]
    )
    mapping = {name: index for index, name in enumerate(classes)}
    labels = np.array([mapping[name] for name in windows.labels], dtype=np.int64)
    return recordings, windows, labels, classes, trials


def calibration_metrics(y, probabilities):
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == y
    ece, bins = 0.0, []
    for low in np.arange(0, 1, 0.1):
        high = low + 0.1
        mask = (confidence >= low) & (
            (confidence < high) if high < 0.999 else (confidence <= 1)
        )
        if mask.any():
            accuracy, mean = float(correct[mask].mean()), float(confidence[mask].mean())
            ece += float(mask.mean()) * abs(accuracy - mean)
            bins.append(
                {"confidence": mean, "accuracy": accuracy, "count": int(mask.sum())}
            )
    return {
        "ece": float(ece),
        "bins": bins,
        "negative_log_likelihood": float(
            -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1)).mean()
        ),
    }


def metrics(y, probabilities, classes):
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        recall_score,
    )

    prediction = probabilities.argmax(1)
    indices = np.arange(len(classes))
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(
            f1_score(y, prediction, labels=indices, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(
            recall_score(
                y, prediction, labels=indices, average="macro", zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(y, prediction, labels=indices).tolist(),
        "classification_report": classification_report(
            y,
            prediction,
            labels=indices,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "calibration": calibration_metrics(y, probabilities),
    }


def causal_smooth(probabilities, recording_ids, alpha=0.5):
    result = np.empty_like(probabilities)
    for name in dict.fromkeys(recording_ids.tolist()):
        indices = np.flatnonzero(recording_ids == name)
        result[indices[0]] = probabilities[indices[0]]
        for previous, current in pairwise(indices):
            result[current] = (
                alpha * probabilities[current] + (1 - alpha) * result[previous]
            )
    return result


def recording_metrics(y, p, ids, classes):
    rows = []
    for recording_id in dict.fromkeys(ids.tolist()):
        mask = ids == recording_id
        average = p[mask].mean(0)
        actual = int(y[mask][0])
        predicted = int(average.argmax())
        rows.append(
            {
                "recording": recording_id,
                "actual": classes[actual],
                "predicted": classes[predicted],
                "confidence": float(average[predicted]),
                "correct": actual == predicted,
            }
        )
    return {
        "accuracy": float(np.mean([row["correct"] for row in rows])),
        "recordings": rows,
    }


def rejection_threshold(probabilities, labels):
    confidence = probabilities.max(1)
    correct = confidence[probabilities.argmax(1) == labels]
    return float(np.quantile(correct if len(correct) else confidence, 0.05))


def _fit_tree_cancellable(x, y, parameters, seed, token):
    model = make_extra_trees(
        seed,
        1,
        max_features=parameters["max_features"],
        min_samples_leaf=parameters["min_samples_leaf"],
    )
    values, counts = np.unique(y, return_counts=True)
    model.set_params(
        warm_start=True,
        class_weight={
            int(label): len(y) / (len(values) * count)
            for label, count in zip(values, counts)
        },
    )
    for count in range(50, parameters["n_estimators"] + 50, 50):
        token.check()
        model.set_params(n_estimators=min(count, parameters["n_estimators"]))
        model.fit(x, y)
    model.set_params(warm_start=False)
    return model


def run_experiment(
    config: ExperimentConfig, progress_callback=None, cancel_token=None
) -> ExperimentResult:
    config.validate()
    token = cancel_token or CancelToken()
    start = time.monotonic()

    def emit(message, **details):
        token.check()
        if progress_callback:
            progress_callback(
                {"message": message, "elapsed_s": time.monotonic() - start, **details}
            )

    torch, _ = require_torch()
    torch.set_num_threads(config.cpu_threads)
    seeds = config.seeds if config.profile == "submission" else config.seeds[:1]
    emit("Validating recordings and preparing windows", percent=0)
    recordings, windows, y, classes, trials = prepare_data(config)
    dataset_hash = fingerprint(recordings)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = asdict(config)
    compatible_keys = checkpoint_keys(config, dataset_hash)
    run_key = compatible_keys[0]
    checkpoint_path = output / "checkpoint.json"
    checkpoint = {"key": run_key, "folds": []}
    if config.resume and checkpoint_path.exists():
        previous = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if previous.get("key") in compatible_keys:
            checkpoint = previous
            run_key = previous["key"]
            emit(f"Resuming {len(checkpoint['folds'])} completed outer folds")
    emit("Extracting 156 time, frequency, and cross-channel features", percent=2)
    feature_parts = []
    for start_index in range(0, len(y), 128):
        token.check()
        feature_parts.append(
            extract_enhanced_features(
                windows.samples[start_index : start_index + 128],
                config.target_sample_rate_hz,
            )
        )
    features = np.vstack(feature_parts)
    base_features = features[:, :40]
    emit(f"Dataset ready: {len(recordings)} recordings, {len(y)} windows", percent=5)
    tree_counts = (
        [config.extra_trees]
        if config.profile == "quick"
        else sorted({config.extra_trees, max(config.extra_trees, 1000)})
    )
    grid = [
        {"n_estimators": count, "max_features": fraction, "min_samples_leaf": leaf}
        for fraction, leaf, count in product(
            ([0.8] if config.profile == "quick" else [0.8, 0.5, 1.0]),
            ([1] if config.profile == "quick" else [1, 2]),
            tree_counts,
        )
    ]
    for outer_index, held_out in enumerate(trials):
        if any(fold["held_out_trial"] == held_out for fold in checkpoint["folds"]):
            continue
        outer_train = np.flatnonzero(windows.trials != held_out)
        outer_test = np.flatnonzero(windows.trials == held_out)
        assert not set(windows.recording_ids[outer_train]) & set(
            windows.recording_ids[outer_test]
        )
        inner_splits = []
        for validation_trial in [t for t in trials if t != held_out]:
            itrain = outer_train[windows.trials[outer_train] != validation_trial]
            ival = outer_train[windows.trials[outer_train] == validation_trial]
            assert not set(windows.recording_ids[itrain]) & set(
                windows.recording_ids[ival]
            )
            inner_splits.append((itrain, ival, validation_trial))
        fold = {
            "held_out_trial": held_out,
            "test_indices": outer_test.tolist(),
            "probabilities": {},
            "train_recordings": sorted(set(windows.recording_ids[outer_train])),
            "test_recordings": sorted(set(windows.recording_ids[outer_test])),
            "inner_splits": [
                {
                    "validation_trial": v,
                    "train_recordings": sorted(set(windows.recording_ids[tr])),
                    "validation_recordings": sorted(set(windows.recording_ids[va])),
                }
                for tr, va, v in inner_splits
            ],
            "histories": {},
            "configuration": {},
        }
        emit(
            f"Outer trial {held_out}: training fixed baselines",
            percent=5 + 85 * outer_index / len(trials),
            outer_trial=held_out,
        )
        if "feature_random_forest" in config.models:
            baseline = make_random_forest(config.seeds[0] + held_out, config.rf_trees)
            baseline.fit(base_features[outer_train], y[outer_train])
            fold["probabilities"]["feature_random_forest"] = baseline.predict_proba(
                base_features[outer_test]
            ).tolist()
        if "cnn" in config.models:
            bundle = fit_cnn(
                windows.samples[outer_train],
                y[outer_train],
                len(classes),
                epochs=config.baseline_epochs,
                batch_size=64,
                seed=config.seeds[0] + held_out,
                check_cancel=token.check,
                progress=lambda e, h=held_out: emit(
                    f"Trial {h} / baseline CNN / epoch {e['epoch']}", **e
                ),
            )
            fold["probabilities"]["cnn"] = predict_cnn_proba(
                bundle, windows.samples[outer_test]
            ).tolist()
            fold["histories"]["cnn"] = bundle.history
        inner_ml = []
        if "enhanced_extra_trees" in config.models:
            scores, candidates = [], []
            for parameters in grid:
                emit(
                    f"Trial {held_out}: inner ExtraTrees search {len(scores) + 1}/{len(grid)}"
                )
                parts, fold_scores = [], []
                for itr, iv, _ in inner_splits:
                    model = _fit_tree_cancellable(
                        features[itr], y[itr], parameters, config.seeds[0], token
                    )
                    p = model.predict_proba(features[iv])
                    parts.append(p)
                    fold_scores.append(metrics(y[iv], p, classes)["macro_f1"])
                scores.append(float(np.mean(fold_scores)))
                candidates.append(parts)
            best = int(np.argmax(scores))
            parameters = grid[best]
            inner_ml = candidates[best]
            fold["configuration"]["extra_trees"] = parameters
            fold["configuration"]["tree_search"] = [
                {**p, "inner_macro_f1": score} for p, score in zip(grid, scores)
            ]
            tree = _fit_tree_cancellable(
                features[outer_train],
                y[outer_train],
                parameters,
                config.seeds[0] + held_out,
                token,
            )
            outer_ml = tree.predict_proba(features[outer_test])
        inner_dl, best_epochs = [], []
        if "temporal_feature_net" in config.models:
            for itr, iv, validation_trial in inner_splits:
                probabilities = []
                for seed in seeds:
                    bundle = fit_cnn(
                        windows.samples[itr],
                        y[itr],
                        len(classes),
                        epochs=config.epochs,
                        batch_size=config.batch_size,
                        seed=seed,
                        features=features[itr],
                        validation=(windows.samples[iv], features[iv], y[iv]),
                        patience=config.patience,
                        check_cancel=token.check,
                        progress=lambda e, v=validation_trial, s=seed, h=held_out: emit(
                            f"Trial {h} / inner {v} / temporal seed {s} / epoch {e['epoch']}",
                            **e,
                        ),
                    )
                    best_epochs.append(bundle.best_epoch)
                    fold["histories"][f"inner_{validation_trial}_seed_{seed}"] = (
                        bundle.history
                    )
                    probabilities.append(
                        predict_cnn_proba(bundle, windows.samples[iv], features[iv])
                    )
                inner_dl.append(np.mean(probabilities, axis=0))
            selected_epochs = max(1, int(np.median(best_epochs)))
            fold["configuration"]["temporal_epochs"] = selected_epochs
            outer_dl_parts = []
            for seed in seeds:
                bundle = fit_cnn(
                    windows.samples[outer_train],
                    y[outer_train],
                    len(classes),
                    epochs=selected_epochs,
                    batch_size=config.batch_size,
                    seed=seed,
                    features=features[outer_train],
                    check_cancel=token.check,
                    progress=lambda e, s=seed, h=held_out: emit(
                        f"Trial {h} / outer temporal seed {s} / epoch {e['epoch']}", **e
                    ),
                )
                fold["histories"][f"outer_seed_{seed}"] = bundle.history
                outer_dl_parts.append(
                    predict_cnn_proba(
                        bundle, windows.samples[outer_test], features[outer_test]
                    )
                )
            outer_dl = np.mean(outer_dl_parts, axis=0)
        inner_labels = np.concatenate([y[iv] for _, iv, _ in inner_splits])
        calibrated_ml = calibrated_dl = None
        if inner_ml:
            temp = fit_temperature(np.vstack(inner_ml), inner_labels)
            fold["configuration"]["ml_temperature"] = temp
            calibrated_ml = temperature_scale(np.vstack(inner_ml), temp)
            fold["probabilities"]["enhanced_extra_trees"] = temperature_scale(
                outer_ml, temp
            ).tolist()
        if inner_dl:
            temp = fit_temperature(np.vstack(inner_dl), inner_labels)
            fold["configuration"]["dl_temperature"] = temp
            calibrated_dl = temperature_scale(np.vstack(inner_dl), temp)
            fold["probabilities"]["temporal_feature_net"] = temperature_scale(
                outer_dl, temp
            ).tolist()
        if "hybrid_ensemble" in config.models:
            # Ties favor ML, appropriate to this small dataset. Outer labels are
            # unavailable to weight selection and temperature calibration.
            weights = np.arange(1.0, -0.01, -0.1)
            blend_scores = [
                metrics(
                    inner_labels, w * calibrated_ml + (1 - w) * calibrated_dl, classes
                )["macro_f1"]
                for w in weights
            ]
            weight = float(weights[int(np.argmax(blend_scores))])
            fold["configuration"]["ml_weight"] = weight
            fold["probabilities"]["hybrid_ensemble"] = (
                weight * np.asarray(fold["probabilities"]["enhanced_extra_trees"])
                + (1 - weight)
                * np.asarray(fold["probabilities"]["temporal_feature_net"])
            ).tolist()
        checkpoint["folds"].append(fold)
        atomic_json(checkpoint_path, checkpoint)
        scores = {
            name: round(metrics(y[outer_test], np.asarray(p), classes)["macro_f1"], 3)
            for name, p in fold["probabilities"].items()
        }
        emit(
            f"Completed held-out trial {held_out}: {scores}",
            percent=5 + 85 * (outer_index + 1) / len(trials),
        )
    folds = sorted(checkpoint["folds"], key=lambda f: f["held_out_trial"])
    models, oof = {}, {}
    for name in config.models:
        probabilities = np.empty((len(y), len(classes)))
        fold_reports = []
        for fold in folds:
            indices = np.array(fold["test_indices"])
            p = np.asarray(fold["probabilities"][name])
            probabilities[indices] = p
            fold_reports.append(
                {
                    **metrics(y[indices], p, classes),
                    "held_out_trial": fold["held_out_trial"],
                    "train_windows": len(y) - len(indices),
                    "test_windows": len(indices),
                }
            )
        models[name] = {
            "folds": fold_reports,
            "overall": metrics(y, probabilities, classes),
            "mean_fold_macro_f1": float(np.mean([f["macro_f1"] for f in fold_reports])),
            "std_fold_macro_f1": float(np.std([f["macro_f1"] for f in fold_reports])),
            "recording_level": recording_metrics(
                y, probabilities, windows.recording_ids, classes
            ),
            "smoothed": metrics(
                y, causal_smooth(probabilities, windows.recording_ids), classes
            ),
        }
        oof[name] = probabilities
    candidate_names = [
        name for name in config.models if name not in ("feature_random_forest", "cnn")
    ]
    selected = max(
        candidate_names or list(config.models),
        key=lambda name: models[name]["overall"]["macro_f1"],
    )
    score = models[selected]["overall"]["macro_f1"]
    baselines = {
        name: models[name]["overall"]["macro_f1"]
        for name in ("feature_random_forest", "cnn")
        if name in models
    }
    passed = (
        config.profile == "submission"
        and score >= 0.8
        and len(baselines) == 2
        and all(score > value for value in baselines.values())
    )
    emit(
        f"Selected {selected}, macro-F1 {score:.3f}; fitting deployment artifact",
        percent=92,
    )
    configurations = [f["configuration"] for f in folds]
    artifact = {
        "format_version": 2,
        "project_version": "1.0.0",
        "evaluation_protocol": "nested_leave_one_trial_out",
        "model_type": selected,
        "class_names": classes,
        "sample_rate_hz": config.target_sample_rate_hz,
        "window_seconds": config.window_seconds,
        "hop_seconds": config.hop_seconds,
        "feature_count": len(ENHANCED_FEATURE_NAMES),
        "feature_names": list(ENHANCED_FEATURE_NAMES),
        "confidence_threshold": rejection_threshold(oof[selected], y),
        "dataset_fingerprint": dataset_hash,
        "preprocessing": {
            "channel_order": [f"muscle{i}_filtered_mV" for i in range(1, 5)],
            "resampling": "polyphase",
            "row_policy": "complete_rows",
            "clock": "acquisition_row_order_at_median_positive_timestamp_rate",
        },
        "config": settings,
        "run_id": run_key,
    }
    if selected in ("enhanced_extra_trees", "hybrid_ensemble"):
        votes = Counter(
            json.dumps(c["extra_trees"], sort_keys=True) for c in configurations
        )
        parameters = json.loads(votes.most_common(1)[0][0])
        artifact["model"] = _fit_tree_cancellable(
            features, y, parameters, config.seeds[0], token
        )
        artifact["ml_temperature"] = float(
            np.median([c["ml_temperature"] for c in configurations])
        )
        artifact["tree_parameters"] = parameters
        importance = artifact["model"].feature_importances_
    else:
        importance = None
    if selected in ("temporal_feature_net", "hybrid_ensemble"):
        epochs = max(1, int(np.median([c["temporal_epochs"] for c in configurations])))
        artifact["cnn_bundles"] = [
            fit_cnn(
                windows.samples,
                y,
                len(classes),
                epochs=epochs,
                batch_size=config.batch_size,
                seed=seed,
                features=features,
                check_cancel=token.check,
                progress=lambda e, s=seed: emit(
                    f"Deployment temporal seed {s} / epoch {e['epoch']}", **e
                ),
            )
            for seed in seeds
        ]
        artifact["dl_temperature"] = float(
            np.median([c["dl_temperature"] for c in configurations])
        )
        artifact["temporal_epochs"] = epochs
    if selected == "hybrid_ensemble":
        artifact["ml_weight"] = float(
            np.median([c["ml_weight"] for c in configurations])
        )
    if selected == "feature_random_forest":
        artifact["model"] = make_random_forest(config.seeds[0], config.rf_trees).fit(
            base_features, y
        )
    if selected == "cnn":
        artifact["cnn_bundle"] = fit_cnn(
            windows.samples,
            y,
            len(classes),
            epochs=config.baseline_epochs,
            batch_size=64,
            seed=config.seeds[0],
            check_cancel=token.check,
        )
    versions = {
        package: importlib.metadata.version(package)
        for package in (
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "torch",
            "joblib",
            "PyQt6",
        )
    }
    artifact["dependency_versions"] = versions
    artifact_path = output / "emg_activitynet_model.joblib"
    report = {
        "project_version": "1.0.0",
        "run_id": run_key,
        "config": settings,
        "dataset": {
            "recordings": len(recordings),
            "windows": len(y),
            "classes": classes,
            "sample_rate_hz": config.target_sample_rate_hz,
            "fingerprint": dataset_hash,
            "files": [
                {
                    "file": r.path.name,
                    "activity": r.exercise,
                    "trial": r.trial_no,
                    "source_sample_rate_hz": r.sample_rate_hz,
                    "edge_rows_removed": r.edge_rows_removed,
                    "interior_rows_removed": r.interior_rows_removed,
                    "timing_reversals": r.timing_reversals,
                    "timing_duplicates": r.timing_duplicates,
                }
                for r in recordings
            ],
        },
        "windowing": {
            "window_seconds": config.window_seconds,
            "hop_seconds": config.hop_seconds,
        },
        "split": "Nested leave-one-trial-out; tuning, early stopping, temperatures, and weights use inner trials only",
        "models": models,
        "selected_model": selected,
        "confidence_threshold": artifact["confidence_threshold"],
        "artifact": str(artifact_path.resolve()),
        "dependency_versions": versions,
        "fold_assignments": [
            {
                k: v
                for k, v in f.items()
                if k not in ("probabilities", "histories", "test_indices")
            }
            for f in folds
        ],
        "learning_histories": {str(f["held_out_trial"]): f["histories"] for f in folds},
        "feature_importance": (
            {"names": list(ENHANCED_FEATURE_NAMES), "values": importance.tolist()}
            if importance is not None
            else None
        ),
        "acceptance": {
            "passed": passed,
            "target_macro_f1": 0.8,
            "achieved_macro_f1": score,
            "beats_baselines": all(score > value for value in baselines.values()),
            "baselines": baselines,
            "submission_profile": config.profile == "submission",
        },
        "elapsed_s": time.monotonic() - start,
        "warning": "One participant and three trials per activity. Model-family selection uses outer CV; an independent future session is needed for confirmation. Confidence rejection is not unseen-activity validation.",
    }
    # Check cancellation before the publish stage. A completed deployment model
    # and its report each replace their target atomically.
    token.check()
    atomic_joblib(artifact_path, artifact)
    atomic_json(output / "metrics.json", report)
    atomic_json(output / "experiment_config.json", settings)
    import pandas as pd

    prediction_frame = pd.DataFrame(
        {
            "recording": windows.recording_ids,
            "trial": windows.trials,
            "window_start_s": windows.start_times_s,
            "actual": windows.labels,
        }
    )
    for name, p in oof.items():
        prediction_frame[f"prediction_{name}"] = np.asarray(classes)[p.argmax(1)]
        prediction_frame[f"confidence_{name}"] = p.max(1)
    prediction_frame.to_csv(output / "out_of_fold_predictions.csv", index=False)
    from ..evaluation.reporting import export_report

    export_report(report, output / "report")
    emit(
        f"Completed: {selected} / macro-F1 {score:.3f} / acceptance {'PASS' if passed else 'FAIL'}",
        percent=100,
    )
    return ExperimentResult(report, artifact_path)

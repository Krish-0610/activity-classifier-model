"""Nested leave-one-trial-out experiment: configure, train folds, select, deploy.

run_experiment() is the entry point. It reads top to bottom as five stages:
prepare_data -> one _train_fold per held-out trial -> _summarize_models ->
_fit_deployment -> _build_report. Completed folds are checkpointed so an
interrupted run resumes.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from ..common import CancelToken, ExperimentCancelled, atomic_joblib, atomic_json
from ..data.features import ENHANCED_FEATURE_NAMES, extract_enhanced_features
from ..data.recordings import (
    Recording,
    WindowSet,
    combine_windows,
    load_dataset,
    make_windows,
    resample_recording,
)
from ..evaluation.metrics import (
    causal_smooth,
    metrics,
    recording_metrics,
    rejection_threshold,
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

__all__ = [
    "CancelToken",
    "ExperimentCancelled",
    "ExperimentConfig",
    "ExperimentResult",
    "MODEL_NAMES",
    "PreparedData",
    "checkpoint_keys",
    "prepare_data",
    "run_experiment",
]

MODEL_NAMES = (
    "feature_random_forest",
    "cnn",
    "enhanced_extra_trees",
    "temporal_feature_net",
    "hybrid_ensemble",
)
BASELINES = ("feature_random_forest", "cnn")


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


@dataclass
class ExperimentResult:
    report: dict
    artifact_path: Path


@dataclass(frozen=True)
class PreparedData:
    """Validated recordings, their windows, and integer labels."""

    recordings: list[Recording]
    windows: WindowSet
    labels: np.ndarray
    classes: list[str]
    trials: list[int]
    fingerprint: str


# ---- identity and resume ------------------------------------------------------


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


# ---- stage 1: data --------------------------------------------------------------


def prepare_data(config) -> PreparedData:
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
    return PreparedData(recordings, windows, labels, classes, trials, fingerprint(recordings))


def _extract_features(samples, sample_rate_hz, token):
    """156 features in cancellable batches of 128 windows."""
    parts = []
    for start in range(0, len(samples), 128):
        token.check()
        parts.append(extract_enhanced_features(samples[start : start + 128], sample_rate_hz))
    return np.vstack(parts)


def _tree_grid(config):
    """ExtraTrees search space; the quick profile tries a single configuration."""
    quick = config.profile == "quick"
    tree_counts = [config.extra_trees] if quick else sorted({config.extra_trees, max(config.extra_trees, 1000)})
    return [
        {"n_estimators": count, "max_features": fraction, "min_samples_leaf": leaf}
        for fraction, leaf, count in product(
            [0.8] if quick else [0.8, 0.5, 1.0],
            [1] if quick else [1, 2],
            tree_counts,
        )
    ]


def _fit_tree_cancellable(x, y, parameters, seed, token):
    """Grow ExtraTrees 50 at a time so a cancel request is honoured mid-fit."""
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


# ---- stage 2: one outer fold --------------------------------------------------


def _train_fold(config, data, features, held_out, grid, seeds, token, emit):
    """Train every selected model with trial `held_out` reserved for scoring.

    Inner trials tune ExtraTrees, pick temporal epochs, fit temperatures, and
    choose the blend weight. Outer labels are never used for any of those.
    """
    windows, y, classes, trials = data.windows, data.labels, data.classes, data.trials
    base_features = features[:, :40]
    outer_train = np.flatnonzero(windows.trials != held_out)
    outer_test = np.flatnonzero(windows.trials == held_out)
    assert not set(windows.recording_ids[outer_train]) & set(windows.recording_ids[outer_test])
    inner_splits = []
    for validation_trial in [t for t in trials if t != held_out]:
        itrain = outer_train[windows.trials[outer_train] != validation_trial]
        ival = outer_train[windows.trials[outer_train] == validation_trial]
        assert not set(windows.recording_ids[itrain]) & set(windows.recording_ids[ival])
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

    # Fixed baselines: no tuning, trained once on the outer training trials.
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

    # Enhanced ML: grid-search ExtraTrees on inner splits, refit on outer train.
    inner_ml = []
    if "enhanced_extra_trees" in config.models:
        scores, candidates = [], []
        for parameters in grid:
            emit(f"Trial {held_out}: inner ExtraTrees search {len(scores) + 1}/{len(grid)}")
            parts, fold_scores = [], []
            for itr, iv, _ in inner_splits:
                model = _fit_tree_cancellable(features[itr], y[itr], parameters, config.seeds[0], token)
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
            features[outer_train], y[outer_train], parameters, config.seeds[0] + held_out, token
        )
        outer_ml = tree.predict_proba(features[outer_test])

    # Temporal DL: early-stop on inner splits, median epochs for the outer refit.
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
                fold["histories"][f"inner_{validation_trial}_seed_{seed}"] = bundle.history
                probabilities.append(predict_cnn_proba(bundle, windows.samples[iv], features[iv]))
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
                predict_cnn_proba(bundle, windows.samples[outer_test], features[outer_test])
            )
        outer_dl = np.mean(outer_dl_parts, axis=0)

    # Calibration and blend weight come from inner predictions only.
    inner_labels = np.concatenate([y[iv] for _, iv, _ in inner_splits])
    calibrated_ml = calibrated_dl = None
    if inner_ml:
        temp = fit_temperature(np.vstack(inner_ml), inner_labels)
        fold["configuration"]["ml_temperature"] = temp
        calibrated_ml = temperature_scale(np.vstack(inner_ml), temp)
        fold["probabilities"]["enhanced_extra_trees"] = temperature_scale(outer_ml, temp).tolist()
    if inner_dl:
        temp = fit_temperature(np.vstack(inner_dl), inner_labels)
        fold["configuration"]["dl_temperature"] = temp
        calibrated_dl = temperature_scale(np.vstack(inner_dl), temp)
        fold["probabilities"]["temporal_feature_net"] = temperature_scale(outer_dl, temp).tolist()
    if "hybrid_ensemble" in config.models:
        # Ties favor ML, appropriate to this small dataset.
        weights = np.arange(1.0, -0.01, -0.1)
        blend_scores = [
            metrics(inner_labels, w * calibrated_ml + (1 - w) * calibrated_dl, classes)["macro_f1"]
            for w in weights
        ]
        weight = float(weights[int(np.argmax(blend_scores))])
        fold["configuration"]["ml_weight"] = weight
        fold["probabilities"]["hybrid_ensemble"] = (
            weight * np.asarray(fold["probabilities"]["enhanced_extra_trees"])
            + (1 - weight) * np.asarray(fold["probabilities"]["temporal_feature_net"])
        ).tolist()
    return fold


# ---- stage 3: aggregate folds -------------------------------------------------


def _summarize_models(config, data, folds):
    """Stitch out-of-fold probabilities per model and score them every way we report."""
    y, classes, ids = data.labels, data.classes, data.windows.recording_ids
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
            "recording_level": recording_metrics(y, probabilities, ids, classes),
            "smoothed": metrics(y, causal_smooth(probabilities, ids), classes),
        }
        oof[name] = probabilities
    return models, oof


# ---- stage 4: deployment model --------------------------------------------------


def _fit_deployment(artifact, config, data, features, folds, seeds, token, emit):
    """Refit the selected model on all recordings using fold-voted settings.

    Returns the tree feature importances when the deployed model has a tree.
    """
    selected = artifact["model_type"]
    windows, y, classes = data.windows, data.labels, data.classes
    configurations = [f["configuration"] for f in folds]
    importance = None
    if selected in ("enhanced_extra_trees", "hybrid_ensemble"):
        votes = Counter(json.dumps(c["extra_trees"], sort_keys=True) for c in configurations)
        parameters = json.loads(votes.most_common(1)[0][0])
        artifact["model"] = _fit_tree_cancellable(features, y, parameters, config.seeds[0], token)
        artifact["ml_temperature"] = float(np.median([c["ml_temperature"] for c in configurations]))
        artifact["tree_parameters"] = parameters
        importance = artifact["model"].feature_importances_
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
                progress=lambda e, s=seed: emit(f"Deployment temporal seed {s} / epoch {e['epoch']}", **e),
            )
            for seed in seeds
        ]
        artifact["dl_temperature"] = float(np.median([c["dl_temperature"] for c in configurations]))
        artifact["temporal_epochs"] = epochs
    if selected == "hybrid_ensemble":
        artifact["ml_weight"] = float(np.median([c["ml_weight"] for c in configurations]))
    if selected == "feature_random_forest":
        artifact["model"] = make_random_forest(config.seeds[0], config.rf_trees).fit(features[:, :40], y)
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
    return importance


def _dependency_versions():
    return {
        package: importlib.metadata.version(package)
        for package in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "joblib")
    }


# ---- stage 5: report ------------------------------------------------------------


def _build_report(config, run_key, data, models, selected, baselines, passed, artifact, artifact_path, folds, importance, elapsed_s):
    score = models[selected]["overall"]["macro_f1"]
    return {
        "project_version": "1.0.0",
        "run_id": run_key,
        "config": asdict(config),
        "dataset": {
            "recordings": len(data.recordings),
            "windows": len(data.labels),
            "classes": data.classes,
            "sample_rate_hz": config.target_sample_rate_hz,
            "fingerprint": data.fingerprint,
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
                for r in data.recordings
            ],
        },
        "windowing": {"window_seconds": config.window_seconds, "hop_seconds": config.hop_seconds},
        "split": "Nested leave-one-trial-out; tuning, early stopping, temperatures, and weights use inner trials only",
        "models": models,
        "selected_model": selected,
        "confidence_threshold": artifact["confidence_threshold"],
        "artifact": str(artifact_path.resolve()),
        "dependency_versions": artifact["dependency_versions"],
        "fold_assignments": [
            {k: v for k, v in f.items() if k not in ("probabilities", "histories", "test_indices")}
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
        "elapsed_s": elapsed_s,
        "warning": "One participant and three trials per activity. Model-family selection uses outer CV; an independent future session is needed for confirmation. Confidence rejection is not unseen-activity validation.",
    }


# ---- orchestration --------------------------------------------------------------


def run_experiment(
    config: ExperimentConfig, progress_callback=None, cancel_token=None
) -> ExperimentResult:
    config.validate()
    token = cancel_token or CancelToken()
    start = time.monotonic()

    def emit(message, **details):
        token.check()
        if progress_callback:
            progress_callback({"message": message, "elapsed_s": time.monotonic() - start, **details})

    torch, _ = require_torch()
    torch.set_num_threads(config.cpu_threads)
    seeds = config.seeds if config.profile == "submission" else config.seeds[:1]

    # 1. Data, identity, and resume state.
    emit("Validating recordings and preparing windows", percent=0)
    data = prepare_data(config)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    compatible_keys = checkpoint_keys(config, data.fingerprint)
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
    features = _extract_features(data.windows.samples, config.target_sample_rate_hz, token)
    emit(f"Dataset ready: {len(data.recordings)} recordings, {len(data.labels)} windows", percent=5)

    # 2. One outer fold per held-out trial, checkpointed as each completes.
    grid = _tree_grid(config)
    for outer_index, held_out in enumerate(data.trials):
        if any(fold["held_out_trial"] == held_out for fold in checkpoint["folds"]):
            continue
        emit(
            f"Outer trial {held_out}: training fixed baselines",
            percent=5 + 85 * outer_index / len(data.trials),
            outer_trial=held_out,
        )
        fold = _train_fold(config, data, features, held_out, grid, seeds, token, emit)
        checkpoint["folds"].append(fold)
        atomic_json(checkpoint_path, checkpoint)
        scores = {
            name: round(metrics(data.labels[fold["test_indices"]], np.asarray(p), data.classes)["macro_f1"], 3)
            for name, p in fold["probabilities"].items()
        }
        emit(
            f"Completed held-out trial {held_out}: {scores}",
            percent=5 + 85 * (outer_index + 1) / len(data.trials),
        )
    folds = sorted(checkpoint["folds"], key=lambda f: f["held_out_trial"])

    # 3. Aggregate out-of-fold scores and pick the best non-baseline candidate.
    models, oof = _summarize_models(config, data, folds)
    candidates = [name for name in config.models if name not in BASELINES]
    selected = max(candidates or list(config.models), key=lambda name: models[name]["overall"]["macro_f1"])
    score = models[selected]["overall"]["macro_f1"]
    baselines = {name: models[name]["overall"]["macro_f1"] for name in BASELINES if name in models}
    passed = (
        config.profile == "submission"
        and score >= 0.8
        and len(baselines) == 2
        and all(score > value for value in baselines.values())
    )
    emit(f"Selected {selected}, macro-F1 {score:.3f}; fitting deployment artifact", percent=92)

    # 4. Deployment artifact fitted on every recording.
    artifact = {
        "format_version": 2,
        "project_version": "1.0.0",
        "evaluation_protocol": "nested_leave_one_trial_out",
        "model_type": selected,
        "class_names": data.classes,
        "sample_rate_hz": config.target_sample_rate_hz,
        "window_seconds": config.window_seconds,
        "hop_seconds": config.hop_seconds,
        "feature_count": len(ENHANCED_FEATURE_NAMES),
        "feature_names": list(ENHANCED_FEATURE_NAMES),
        "confidence_threshold": rejection_threshold(oof[selected], data.labels),
        "dataset_fingerprint": data.fingerprint,
        "preprocessing": {
            "channel_order": [f"muscle{i}_filtered_mV" for i in range(1, 5)],
            "resampling": "polyphase",
            "row_policy": "complete_rows",
            "clock": "acquisition_row_order_at_median_positive_timestamp_rate",
        },
        "config": asdict(config),
        "run_id": run_key,
    }
    importance = _fit_deployment(artifact, config, data, features, folds, seeds, token, emit)
    artifact["dependency_versions"] = _dependency_versions()
    artifact_path = output / "emg_activitynet_model.joblib"
    report = _build_report(
        config, run_key, data, models, selected, baselines, passed,
        artifact, artifact_path, folds, importance, time.monotonic() - start,
    )

    # 5. Publish atomically; a cancel before this point leaves previous outputs intact.
    token.check()
    atomic_joblib(artifact_path, artifact)
    atomic_json(output / "metrics.json", report)
    atomic_json(output / "experiment_config.json", asdict(config))
    import pandas as pd

    frame = pd.DataFrame(
        {
            "recording": data.windows.recording_ids,
            "trial": data.windows.trials,
            "window_start_s": data.windows.start_times_s,
            "actual": data.windows.labels,
        }
    )
    for name, p in oof.items():
        frame[f"prediction_{name}"] = np.asarray(data.classes)[p.argmax(1)]
        frame[f"confidence_{name}"] = p.max(1)
    frame.to_csv(output / "out_of_fold_predictions.csv", index=False)
    from ..evaluation.reporting import export_report

    export_report(report, output / "report")
    emit(
        f"Completed: {selected} / macro-F1 {score:.3f} / acceptance {'PASS' if passed else 'FAIL'}",
        percent=100,
    )
    return ExperimentResult(report, artifact_path)

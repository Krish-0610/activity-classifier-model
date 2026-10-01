"""Export the same experiment evidence displayed by the desktop application."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

MODEL_TITLES = {
    "feature_random_forest": "Random Forest",
    "cnn": "CNN baseline",
    "enhanced_extra_trees": "Enhanced ML",
    "temporal_feature_net": "Temporal DL",
    "hybrid_ensemble": "Hybrid ensemble",
}
MODEL_COLORS = {
    "feature_random_forest": "#94a3b8",
    "cnn": "#b4a3db",
    "enhanced_extra_trees": "#6366f1",
    "temporal_feature_net": "#0891b2",
    "hybrid_ensemble": "#0f766e",
}


def comparison_figure(report):
    figure = Figure(figsize=(10, 4), layout="constrained")
    axis = figure.subplots()
    names = list(report["models"])
    scores = [report["models"][n]["overall"]["macro_f1"] for n in names]
    error = [report["models"][n].get("std_fold_macro_f1", 0) for n in names]
    axis.bar(
        range(len(names)),
        scores,
        yerr=error,
        color=[MODEL_COLORS.get(n, "#6366f1") for n in names],
        capsize=5,
    )
    axis.axhline(0.8, linestyle="--", color="#a34d34", label="Acceptance target")
    axis.set_xticks(
        range(len(names)),
        [MODEL_TITLES.get(n, n.replace("_", " ")) for n in names],
        rotation=0,
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Macro-F1")
    axis.set_title(
        "Trial-held-out model comparison (error bars: fold standard deviation)"
    )
    axis.legend()
    return figure


def confusion_figure(report, model_name=None):
    name = model_name or report["selected_model"]
    classes = report["dataset"]["classes"]
    matrix = np.asarray(report["models"][name]["overall"]["confusion_matrix"])
    figure = Figure(figsize=(9, 7), layout="constrained")
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    axis.set_xlabel("Predicted activity")
    axis.set_ylabel("Actual activity")
    axis.set_title(f"{name.replace('_', ' ')} — held-out windows")
    for i, j in np.ndindex(matrix.shape):
        axis.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=8,
            color="white" if matrix[i, j] > matrix.max() / 2 else "black",
        )
    figure.colorbar(image, ax=axis, label="Windows")
    return figure


def calibration_figure(report, model_name=None):
    name = model_name or report["selected_model"]
    figure = Figure(figsize=(6, 4), layout="constrained")
    axis = figure.subplots()
    calibration = report["models"][name]["overall"].get("calibration", {})
    bins = calibration.get("bins", [])
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.plot(
        [b["confidence"] for b in bins],
        [b["accuracy"] for b in bins],
        "o-",
        color="#2457a7",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean confidence")
    axis.set_ylabel("Observed accuracy")
    axis.set_title(f"Reliability diagram · ECE {calibration.get('ece', 0):.3f}")
    return figure


def learning_figure(report):
    figure = Figure(figsize=(9, 4), layout="constrained")
    loss_axis, score_axis = figure.subplots(1, 2)
    for trial, histories in report.get("learning_histories", {}).items():
        for name, history in histories.items():
            if name.startswith("inner_"):
                label = f"trial {trial} / {name}"
                loss_axis.plot(
                    [e["epoch"] for e in history],
                    [e["loss"] for e in history],
                    alpha=0.55,
                )
                score_axis.plot(
                    [e["epoch"] for e in history],
                    [e["validation_macro_f1"] for e in history],
                    alpha=0.55,
                    label=label,
                )
    loss_axis.set_title("Temporal-network training loss")
    score_axis.set_title("Inner validation macro-F1")
    for axis in (loss_axis, score_axis):
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    return figure


def importance_figure(report):
    figure = Figure(figsize=(9, 6), layout="constrained")
    axis = figure.subplots()
    importance = report.get("feature_importance")
    if importance:
        values = np.asarray(importance["values"])
        indices = np.argsort(values)[-15:]
        axis.barh(
            [importance["names"][i] for i in indices], values[indices], color="#2457a7"
        )
        axis.set_xlabel("Impurity-based importance")
    else:
        axis.text(
            0.5,
            0.5,
            "Feature importance is available for deployed tree models",
            ha="center",
        )
    axis.set_title("Top EMG features")
    return figure


def export_report(report, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    lines = [
        "# EMG-ActivityNet v1 results",
        "",
        f"Selected model: **{report['selected_model']}**",
        "",
        "| Model | Accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    for name, model in report["models"].items():
        lines.append(
            f"| {name} | {model['overall']['accuracy']:.4f} | {model['overall']['macro_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            report.get("split", "Trial-held-out evaluation"),
            "",
            report.get("warning", ""),
            "",
            "Primary scores are unsmoothed window predictions. Recording-level and causal smoothing scores are reported separately in metrics.json.",
            "",
            "The deployed artifact is fitted on all recordings; a replay of a training recording is a demonstration, not an independent performance estimate.",
        ]
    )
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    with (directory / "model_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "accuracy",
                "macro_f1",
                "mean_fold_macro_f1",
                "std_fold_macro_f1",
                "recording_accuracy",
            ]
        )
        for name, model in report["models"].items():
            writer.writerow(
                [
                    name,
                    model["overall"]["accuracy"],
                    model["overall"]["macro_f1"],
                    model.get("mean_fold_macro_f1", ""),
                    model.get("std_fold_macro_f1", ""),
                    model.get("recording_level", {}).get("accuracy", ""),
                ]
            )
    with (directory / "per_class.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "activity", "precision", "recall", "f1", "support"])
        for name, model in report["models"].items():
            for activity in report["dataset"]["classes"]:
                entry = model["overall"]["classification_report"][activity]
                writer.writerow(
                    [
                        name,
                        activity,
                        entry["precision"],
                        entry["recall"],
                        entry["f1-score"],
                        entry["support"],
                    ]
                )
    for name, factory in (
        ("model_comparison", comparison_figure),
        ("confusion_matrix", confusion_figure),
        ("calibration", calibration_figure),
        ("learning_curves", learning_figure),
        ("feature_importance", importance_figure),
    ):
        figure = factory(report)
        figure.savefig(directory / f"{name}.png", dpi=160)
        figure.clear()

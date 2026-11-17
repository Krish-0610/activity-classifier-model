"""Window, recording, calibration, and smoothing metrics used by every experiment."""

from __future__ import annotations

from itertools import pairwise

import numpy as np


def calibration_metrics(y, probabilities):
    """Expected calibration error over ten confidence bins, plus log loss."""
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
    """Accuracy, macro-F1, balanced accuracy, confusion matrix, per-class report."""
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
    """Exponential moving average within each recording; never looks ahead."""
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
    """Average window probabilities per recording and score the recording vote."""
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


def recording_report(y, probabilities, ids, classes):
    """recording_metrics plus a recording-level confusion matrix and error list."""
    from sklearn.metrics import confusion_matrix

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


def rejection_threshold(probabilities, labels):
    """Fifth percentile of confidence among correct predictions."""
    confidence = probabilities.max(1)
    correct = confidence[probabilities.argmax(1) == labels]
    return float(np.quantile(correct if len(correct) else confidence, 0.05))

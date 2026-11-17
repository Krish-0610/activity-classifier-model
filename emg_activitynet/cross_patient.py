"""Shared loading and splitting for the cross-participant experiments.

Both train_v2 (logistic pilot) and train_v1_transfer (hybrid refit) train on
P002 and P003 and look at P004, so the participant constants, the label alias,
the coverage check, the windowing loop, and the split live here once.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .data.features import extract_enhanced_features
from .data.recordings import (
    Recording,
    discover_filtered_files,
    load_recording,
    make_windows,
    parse_metadata,
    resample_recording,
)

TRAIN_PARTICIPANTS = ("P002", "P003")
EVALUATION_PARTICIPANT = "P004"
VALIDATION_TRIALS = (1,)
TEST_TRIALS = (2, 3)
ACTIVITY_ALIASES = {"calf_raises": "calf_raise"}


def collect_recordings(data_dir: Path) -> tuple[list[tuple[str, Recording]], list[str]]:
    """Load every participant folder and require full activity/trial coverage."""
    records = []
    for participant in (*TRAIN_PARTICIPANTS, EVALUATION_PARTICIPANT):
        folder = Path(data_dir) / participant
        paths = discover_filtered_files(folder)
        if not paths:
            raise FileNotFoundError(f"No wide filtered CSVs found in {folder}")
        for path in paths:
            if parse_metadata(path).get("participant") != participant:
                raise ValueError(f"Participant metadata does not match folder: {path}")
            record = load_recording(path)
            exercise = ACTIVITY_ALIASES.get(record.exercise, record.exercise)
            records.append((participant, replace(record, exercise=exercise)))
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


@dataclass(frozen=True)
class ParticipantWindows:
    """All participants' windows with the provenance arrays the splits need."""

    signals: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    participants: np.ndarray
    trials: np.ndarray
    recording_ids: np.ndarray
    start_times: np.ndarray
    classes: list[str]
    records: list[tuple[str, Recording]]


def prepare_participant_windows(data_dir: Path) -> ParticipantWindows:
    records, classes = collect_recordings(data_dir)
    signals, features, labels, participants, trials, ids, starts = ([] for _ in range(7))
    for person, record in records:
        batch = make_windows(resample_recording(record, 1000.0))
        count = len(batch.samples)
        signals.append(batch.samples)
        features.append(np.vstack([
            extract_enhanced_features(batch.samples[i : i + 128], 1000.0)
            for i in range(0, count, 128)
        ]))
        labels.extend([classes.index(record.exercise)] * count)
        participants.extend([person] * count)
        trials.extend([record.trial_no] * count)
        ids.extend([str(record.path.resolve())] * count)
        starts.extend(batch.start_times_s)
    return ParticipantWindows(
        np.concatenate(signals), np.vstack(features), np.asarray(labels),
        np.asarray(participants), np.asarray(trials), np.asarray(ids),
        np.asarray(starts), classes, records,
    )


def split_indices(participants, trials, recording_ids):
    """Train on source participants; P004 trial 1 validates, trials 2-3 test."""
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

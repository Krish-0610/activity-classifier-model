"""Dataset discovery, validation, and leakage-safe EMG windowing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import re

import numpy as np
import pandas as pd


MUSCLE_COLUMNS = [f"muscle{i}_filtered_mV" for i in range(1, 5)]


@dataclass(frozen=True)
class Recording:
    """One aligned four-channel filtered EMG recording."""

    path: Path
    exercise: str
    trial_no: int
    sample_rate_hz: float
    times_s: np.ndarray
    samples: np.ndarray  # (samples, channels)


@dataclass(frozen=True)
class WindowSet:
    """Fixed-duration windows together with provenance needed for grouped splits."""

    samples: np.ndarray  # (windows, channels, time)
    start_times_s: np.ndarray
    labels: np.ndarray
    trials: np.ndarray
    recording_ids: np.ndarray


def parse_metadata(path: str | Path) -> dict[str, str]:
    """Read the pipe-separated metadata comments at the top of a CSV."""
    metadata: dict[str, str] = {}
    with Path(path).open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            for key, value in re.findall(r"([\w_]+)=([^|\n]+)", line.lstrip("#")):
                metadata[key.strip()] = value.strip()
    return metadata


def discover_filtered_files(data_dir: str | Path) -> list[Path]:
    """Return only wide filtered CSVs, never raw or long-format duplicates."""
    paths = sorted(Path(data_dir).glob("*_filtered.csv"))
    return [path for path in paths if not path.name.endswith("_long_filtered.csv")]


def load_recording(path: str | Path) -> Recording:
    """Load a wide filtered CSV, align channels, and derive its sample rate."""
    path = Path(path)
    metadata = parse_metadata(path)
    missing = {"exercise", "trial_no"} - metadata.keys()
    if missing:
        raise ValueError(f"{path.name} is missing metadata: {sorted(missing)}")

    frame = pd.read_csv(path, comment="#")
    required = ["datetime_local", *MUSCLE_COLUMNS]
    missing_columns = set(required) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")

    frame["datetime_local"] = pd.to_datetime(frame["datetime_local"], errors="coerce")
    # Wide recordings contain a few channel-edge NaNs. Keeping only complete rows
    # gives every feature/model exactly the same four-channel time grid.
    aligned = frame.dropna(subset=required).copy()
    if len(aligned) < 3:
        raise ValueError(f"{path.name} has too few complete, timestamped samples")

    relative_times_s = (aligned["datetime_local"] - aligned["datetime_local"].iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
    deltas = np.diff(relative_times_s)
    positive_deltas = deltas[deltas > 0]
    if len(positive_deltas) == 0:
        raise ValueError(f"{path.name} has no increasing timestamps")
    sample_rate_hz = float(1.0 / np.median(positive_deltas))
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError(f"Could not derive sample rate for {path.name}")

    samples = aligned[MUSCLE_COLUMNS].to_numpy(dtype=np.float32)
    return Recording(
        path=path,
        exercise=metadata["exercise"],
        trial_no=int(metadata["trial_no"]),
        sample_rate_hz=sample_rate_hz,
        times_s=relative_times_s,
        samples=samples,
    )


def load_dataset(data_dir: str | Path) -> list[Recording]:
    """Load all wide filtered recordings and fail if the expected set is absent."""
    paths = discover_filtered_files(data_dir)
    if not paths:
        raise FileNotFoundError(f"No wide filtered CSV files found in {data_dir}")
    return [load_recording(path) for path in paths]


def make_windows(
    recording: Recording,
    window_seconds: float = 1.0,
    hop_seconds: float = 0.5,
) -> WindowSet:
    """Create channels-first rolling windows from one complete recording."""
    if window_seconds <= 0 or hop_seconds <= 0:
        raise ValueError("window_seconds and hop_seconds must both be positive")
    window_size = int(round(window_seconds * recording.sample_rate_hz))
    hop_size = int(round(hop_seconds * recording.sample_rate_hz))
    if window_size < 2 or hop_size < 1:
        raise ValueError("window/hop size is too small for this sample rate")
    if len(recording.samples) < window_size:
        raise ValueError(f"{recording.path.name} is shorter than one window")

    starts = np.arange(0, len(recording.samples) - window_size + 1, hop_size)
    windows = np.stack(
        [recording.samples[start : start + window_size].T for start in starts]
    ).astype(np.float32)
    recording_id = str(recording.path.resolve())
    return WindowSet(
        samples=windows,
        start_times_s=recording.times_s[starts],
        labels=np.repeat(recording.exercise, len(starts)),
        trials=np.repeat(recording.trial_no, len(starts)),
        recording_ids=np.repeat(recording_id, len(starts)),
    )


def combine_windows(window_sets: Iterable[WindowSet]) -> WindowSet:
    """Concatenate window sets while retaining label and trial provenance."""
    sets = list(window_sets)
    if not sets:
        raise ValueError("No window sets were supplied")
    return WindowSet(
        samples=np.concatenate([item.samples for item in sets]),
        start_times_s=np.concatenate([item.start_times_s for item in sets]),
        labels=np.concatenate([item.labels for item in sets]),
        trials=np.concatenate([item.trials for item in sets]),
        recording_ids=np.concatenate([item.recording_ids for item in sets]),
    )

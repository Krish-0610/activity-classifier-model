"""Dataset discovery, validation, and leakage-safe EMG windowing."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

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
    edge_rows_removed: int = 0
    source_sample_rate_hz: float | None = None
    timing_reversals: int = 0
    timing_duplicates: int = 0
    interior_rows_removed: int = 0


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
    return _load_recording(path)


def load_prediction_recording(
    path: str | Path, sample_rate_hz: float | None = None
) -> Recording:
    """Read an unlabelled input; a supplied rate is used only without timestamps.

    Input channels must already be filtered and expressed in mV. Activity/trial
    metadata are optional for inference, but remain mandatory during training.
    """
    return _load_recording(path, prediction=True, sample_rate_hz=sample_rate_hz)


def _load_recording(path, *, prediction=False, sample_rate_hz=None):
    path = Path(path)
    metadata = parse_metadata(path)
    if prediction:
        metadata.setdefault("exercise", "unlabelled")
        metadata.setdefault("trial_no", "1")
    missing = {"exercise", "trial_no"} - metadata.keys()
    if missing:
        raise ValueError(f"{path.name} is missing metadata: {sorted(missing)}")

    frame = pd.read_csv(path, comment="#")
    has_timestamps = "datetime_local" in frame.columns
    required = [*MUSCLE_COLUMNS]
    if has_timestamps or not prediction:
        required.insert(0, "datetime_local")
    missing_columns = set(required) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")

    if not metadata["exercise"].strip():
        raise ValueError(f"{path.name} has an empty exercise label")
    try:
        trial_no = int(metadata["trial_no"])
        if trial_no < 1:
            raise ValueError
    except ValueError as error:
        raise ValueError(f"{path.name} trial_no must be a positive integer") from error
    if has_timestamps:
        frame["datetime_local"] = pd.to_datetime(
            frame["datetime_local"], errors="coerce"
        )
        if frame["datetime_local"].isna().any():
            raise ValueError(f"{path.name} contains invalid timestamps")
    elif (
        sample_rate_hz is None or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0
    ):
        raise ValueError(
            "CSV without datetime_local requires a positive sample rate in Hz"
        )
    for column in MUSCLE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    # Wide recordings contain a few channel-edge NaNs. Keeping only complete rows
    # gives every feature/model exactly the same four-channel time grid.
    aligned = frame.dropna(subset=required).copy()
    if len(aligned) < 3:
        raise ValueError(f"{path.name} has too few complete, timestamped samples")
    interior_rows_removed = int(
        frame.loc[aligned.index[0] : aligned.index[-1], MUSCLE_COLUMNS]
        .isna()
        .any(axis=1)
        .sum()
    )
    if len(aligned) < len(frame) / 2:
        raise ValueError(f"{path.name} has fewer than 50% complete channel rows")

    relative_times_s = (
        (aligned["datetime_local"] - aligned["datetime_local"].iloc[0])
        .dt.total_seconds()
        .to_numpy(dtype=np.float64)
        if has_timestamps
        else np.arange(len(aligned), dtype=np.float64) / sample_rate_hz
    )
    deltas = np.diff(relative_times_s)
    positive_deltas = deltas[deltas > 0]
    if not len(positive_deltas):
        raise ValueError(f"{path.name} has no increasing timestamps")
    median_delta = float(np.median(positive_deltas))
    sample_rate_hz = float(1.0 / median_delta)
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError(f"Could not derive sample rate for {path.name}")

    samples = aligned[MUSCLE_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(samples).all():
        raise ValueError(f"{path.name} contains non-finite channel values")
    return Recording(
        path=path,
        exercise=metadata["exercise"],
        trial_no=trial_no,
        sample_rate_hz=sample_rate_hz,
        # Local timestamps reflect packet arrival and can overlap/reverse at
        # packet boundaries in P002. Preserve acquisition row order; sorting by
        # these timestamps would scramble the measured waveform.
        times_s=np.arange(len(samples), dtype=np.float64) / sample_rate_hz,
        samples=samples,
        edge_rows_removed=len(frame) - len(aligned) - interior_rows_removed,
        source_sample_rate_hz=sample_rate_hz,
        timing_reversals=int(np.sum(deltas < 0)),
        timing_duplicates=int(np.sum(deltas == 0)),
        interior_rows_removed=interior_rows_removed,
    )


def resample_recording(recording: Recording, target_hz: float = 1000.0) -> Recording:
    """Anti-alias before downsampling and put channels on a regular time grid."""
    from scipy.signal import resample_poly

    if not np.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("target_hz must be finite and positive")
    if np.isclose(recording.sample_rate_hz, target_hz, rtol=1e-6):
        return replace(recording, sample_rate_hz=float(target_hz))
    ratio = Fraction(target_hz / recording.sample_rate_hz).limit_denominator(10000)
    samples = resample_poly(
        recording.samples, ratio.numerator, ratio.denominator, axis=0
    ).astype(np.float32)
    return replace(
        recording,
        samples=samples,
        times_s=np.arange(len(samples)) / target_hz,
        sample_rate_hz=float(target_hz),
    )


def catalog_dataset(data_dir: str | Path) -> dict:
    """Collect usable recordings and exclusions without hiding validation errors."""
    recordings, files = [], []
    filtered = set(discover_filtered_files(data_dir))
    for path in sorted(Path(data_dir).glob("*.csv")):
        entry = {"file": path.name, "path": str(path.resolve())}
        if path not in filtered:
            metadata = parse_metadata(path)
            entry.update(
                status="excluded",
                activity=metadata.get("exercise", "—"),
                trial=metadata.get("trial_no", "—"),
                reason="Raw or long-format companion; exploration only",
            )
        else:
            try:
                recording = load_recording(path)
                recordings.append(recording)
                entry.update(
                    status="usable",
                    activity=recording.exercise,
                    trial=recording.trial_no,
                    sample_rate_hz=recording.sample_rate_hz,
                    samples=len(recording.samples),
                    duration_s=len(recording.samples) / recording.sample_rate_hz,
                    edge_rows_removed=recording.edge_rows_removed,
                    interior_rows_removed=recording.interior_rows_removed,
                    timing_reversals=recording.timing_reversals,
                    timing_duplicates=recording.timing_duplicates,
                )
            except (ValueError, OSError, KeyError) as error:
                entry.update(status="invalid", reason=str(error))
        files.append(entry)
    return {"recordings": recordings, "files": files}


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
    window_size = round(window_seconds * recording.sample_rate_hz)
    hop_size = round(hop_seconds * recording.sample_rate_hz)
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

"""EMG feature extraction for the classical baseline."""

from __future__ import annotations

import numpy as np


FEATURE_NAMES = (
    "rms", "mean_abs", "variance", "waveform_length", "zero_crossings",
    "peak_to_peak", "total_power", "mean_frequency", "median_frequency",
    "dominant_frequency",
)


def _channel_features(signal: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    centered = signal - np.mean(signal)
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(len(centered), d=1.0 / sample_rate_hz)
    total_power = float(np.sum(spectrum))
    if total_power > 0:
        mean_frequency = float(np.sum(frequencies * spectrum) / total_power)
        median_frequency = float(frequencies[np.searchsorted(np.cumsum(spectrum), total_power / 2)])
        dominant_frequency = float(frequencies[np.argmax(spectrum[1:]) + 1]) if len(spectrum) > 1 else 0.0
    else:
        mean_frequency = median_frequency = dominant_frequency = 0.0
    threshold = max(float(np.std(centered)) * 0.01, 1e-8)
    signs = np.sign(centered)
    zero_crossings = float(np.sum((signs[:-1] * signs[1:] < 0) & (np.abs(np.diff(centered)) >= threshold)))
    return np.array([
        np.sqrt(np.mean(signal ** 2)), np.mean(np.abs(signal)), np.var(signal),
        np.sum(np.abs(np.diff(signal))), zero_crossings, np.ptp(signal), total_power,
        mean_frequency, median_frequency, dominant_frequency,
    ], dtype=np.float32)


def extract_features(windows: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Return time/frequency features for (window, channel, time) input."""
    if windows.ndim != 3 or windows.shape[1] != 4:
        raise ValueError("windows must have shape (n_windows, 4, n_samples)")
    return np.stack([
        np.concatenate([_channel_features(channel, sample_rate_hz) for channel in window])
        for window in windows
    ]).astype(np.float32)

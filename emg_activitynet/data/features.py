"""EMG feature extraction for the classical and enhanced ML models."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

FEATURE_NAMES = (
    "rms",
    "mean_abs",
    "variance",
    "waveform_length",
    "zero_crossings",
    "peak_to_peak",
    "total_power",
    "mean_frequency",
    "median_frequency",
    "dominant_frequency",
)

ENHANCED_CHANNEL_FEATURE_NAMES = (
    "std",
    "skewness",
    "kurtosis",
    "integrated_emg",
    "signal_energy",
    "mean_abs_derivative",
    "std_derivative",
    "slope_sign_changes",
    "willison_amplitude",
    "hjorth_mobility",
    "hjorth_complexity",
    "spectral_entropy",
    "spectral_edge_25",
    "spectral_edge_75",
    "band_power_0_20",
    "band_power_20_60",
    "band_power_60_120",
    "band_power_120_250",
    "band_power_250_nyquist",
    "percentile_05",
    "percentile_10",
    "percentile_25",
    "percentile_50",
    "percentile_75",
    "percentile_90",
    "percentile_95",
)

ENHANCED_FEATURE_NAMES = tuple(
    [f"muscle{channel}_{name}" for channel in range(1, 5) for name in FEATURE_NAMES]
    + [
        f"muscle{channel}_{name}"
        for channel in range(1, 5)
        for name in ENHANCED_CHANNEL_FEATURE_NAMES
    ]
    + [
        f"correlation_muscle{left}_muscle{right}"
        for left in range(1, 5)
        for right in range(left + 1, 5)
    ]
    + [
        f"log_rms_ratio_muscle{left}_muscle{right}"
        for left in range(1, 5)
        for right in range(left + 1, 5)
    ]
)


def _channel_features(signal: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    centered = signal - np.mean(signal)
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(len(centered), d=1.0 / sample_rate_hz)
    total_power = float(np.sum(spectrum))
    if total_power > 0:
        mean_frequency = float(np.sum(frequencies * spectrum) / total_power)
        median_frequency = float(
            frequencies[np.searchsorted(np.cumsum(spectrum), total_power / 2)]
        )
        dominant_frequency = (
            float(frequencies[np.argmax(spectrum[1:]) + 1])
            if len(spectrum) > 1
            else 0.0
        )
    else:
        mean_frequency = median_frequency = dominant_frequency = 0.0
    threshold = max(float(np.std(centered)) * 0.01, 1e-8)
    signs = np.sign(centered)
    zero_crossings = float(
        np.sum((signs[:-1] * signs[1:] < 0) & (np.abs(np.diff(centered)) >= threshold))
    )
    return np.array(
        [
            np.sqrt(np.mean(signal**2)),
            np.mean(np.abs(signal)),
            np.var(signal),
            np.sum(np.abs(np.diff(signal))),
            zero_crossings,
            np.ptp(signal),
            total_power,
            mean_frequency,
            median_frequency,
            dominant_frequency,
        ],
        dtype=np.float32,
    )


def extract_features(windows: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Return time/frequency features for (window, channel, time) input."""
    if windows.ndim != 3 or windows.shape[1] != 4:
        raise ValueError("windows must have shape (n_windows, 4, n_samples)")
    return np.stack(
        [
            np.concatenate(
                [_channel_features(channel, sample_rate_hz) for channel in window]
            )
            for window in windows
        ]
    ).astype(np.float32)


def _enhanced_channel_features(signal: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Return additional robust time/frequency features for one channel."""
    centered = signal.astype(np.float64) - float(np.mean(signal))
    epsilon = 1e-12
    standard_deviation = float(np.std(centered))
    derivative = np.diff(centered)
    second_derivative = np.diff(derivative)
    derivative_threshold = max(0.01 * standard_deviation, 1e-8)

    variance = float(np.var(centered))
    derivative_variance = float(np.var(derivative)) if len(derivative) else 0.0
    mobility = np.sqrt(derivative_variance / (variance + epsilon))
    second_mobility = np.sqrt(
        (float(np.var(second_derivative)) if len(second_derivative) else 0.0)
        / (derivative_variance + epsilon)
    )
    complexity = second_mobility / (mobility + epsilon)

    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    frequencies = np.fft.rfftfreq(len(centered), d=1.0 / sample_rate_hz)
    normalized_power = spectrum / (float(np.sum(spectrum)) + epsilon)
    cumulative_power = np.cumsum(normalized_power)

    def spectral_edge(quantile: float) -> float:
        if np.sum(spectrum) < epsilon:
            return 0.0
        index = min(
            int(np.searchsorted(cumulative_power, quantile)), len(frequencies) - 1
        )
        return float(frequencies[index])

    nyquist = sample_rate_hz / 2.0
    bands = ((0, 20), (20, 60), (60, 120), (120, 250), (250, nyquist + epsilon))
    band_power = [
        float(np.sum(normalized_power[(frequencies >= low) & (frequencies < high)]))
        for low, high in bands
    ]
    slope_sign_changes = (
        float(
            np.sum(
                (derivative[:-1] * derivative[1:] < 0)
                & (np.abs(derivative[:-1] - derivative[1:]) >= derivative_threshold)
            )
        )
        if len(derivative) > 1
        else 0.0
    )
    willison_amplitude = float(
        np.sum(np.abs(derivative) >= max(0.05 * standard_deviation, 1e-8))
    )
    percentiles = np.percentile(centered, [5, 10, 25, 50, 75, 90, 95])
    result = np.array(
        [
            standard_deviation,
            float(skew(centered, bias=False)) if standard_deviation > 1e-8 else 0.0,
            float(kurtosis(centered, bias=False)) if standard_deviation > 1e-8 else 0.0,
            float(np.sum(np.abs(centered))),
            float(np.sum(centered**2)),
            float(np.mean(np.abs(derivative))) if len(derivative) else 0.0,
            float(np.std(derivative)) if len(derivative) else 0.0,
            slope_sign_changes,
            willison_amplitude,
            mobility,
            complexity,
            float(-np.sum(normalized_power * np.log(normalized_power + epsilon))),
            spectral_edge(0.25),
            spectral_edge(0.75),
            *band_power,
            *percentiles,
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_enhanced_features(windows: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    """Return the version-1 156-feature EMG representation.

    The first 40 columns retain the original feature schema. The remaining
    columns add distributional, derivative, spectral-band, and cross-channel
    information. This ordering is persisted in model artifacts.
    """
    if windows.ndim != 3 or windows.shape[1] != 4:
        raise ValueError("windows must have shape (n_windows, 4, n_samples)")
    original = extract_features(windows, sample_rate_hz)
    rows = []
    for window in windows:
        channel_features = np.concatenate(
            [_enhanced_channel_features(channel, sample_rate_hz) for channel in window]
        )
        centered = window.astype(np.float64)
        centered -= centered.mean(axis=1, keepdims=True)
        magnitude = np.sqrt(np.sum(centered**2, axis=1))
        denominator = magnitude[:, None] * magnitude[None, :]
        correlation = np.divide(
            centered @ centered.T,
            denominator,
            out=np.zeros((4, 4)),
            where=denominator > 1e-12,
        )
        rms = np.sqrt(np.mean(window.astype(np.float64) ** 2, axis=1)) + 1e-12
        cross_channel = [
            float(correlation[left, right])
            for left in range(4)
            for right in range(left + 1, 4)
        ] + [
            float(np.log(rms[left] / rms[right]))
            for left in range(4)
            for right in range(left + 1, 4)
        ]
        rows.append(np.concatenate([channel_features, cross_channel]))
    enhanced = np.column_stack([original, np.stack(rows)]).astype(np.float32)
    if enhanced.shape[1] != len(ENHANCED_FEATURE_NAMES):
        raise RuntimeError("Enhanced feature schema and output width are inconsistent")
    return enhanced

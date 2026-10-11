"""Prediction charts, using only the loaded recording and its model outputs."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from PyQt6.QtWidgets import QSizePolicy
from scipy.signal import welch

from .theme import CHANNEL_COLORS


def display_trace(times, values, max_points=2400):
    """Keep local extrema when reducing display density; never alter inference."""
    if len(times) <= max_points:
        return times, values
    block = int(np.ceil(len(times) / (max_points / 2)))
    indices = [0, len(times) - 1]
    for start in range(0, len(times), block):
        segment = values[start : start + block]
        indices.extend((start + int(segment.argmin()), start + int(segment.argmax())))
    indices = np.unique(indices)
    return times[indices], values[indices]


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, rows=1):
        figure = Figure(figsize=(8, 4), layout="constrained", facecolor="white")
        super().__init__(figure)
        # Matplotlib's size hint follows the resized figure. Ignoring that hint
        # prevents a tab/scroll-area layout feedback loop on Windows Qt.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.axes = np.asarray(figure.subplots(rows, 1, squeeze=False)).ravel()
        self.setMinimumHeight(240)

    def reset_axes(self, rows=1, height_ratios=None):
        self.figure.clear()
        self.axes = np.asarray(
            self.figure.subplots(
                rows,
                1,
                squeeze=False,
                gridspec_kw={"height_ratios": height_ratios} if height_ratios else None,
            )
        ).ravel()
        for axis in self.axes:
            axis.set_facecolor("white")
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#d5deeb")
            axis.tick_params(colors="#596982", labelsize=9)
            axis.grid(alpha=0.14, color="#65728a")
        return self.axes

    def show_placeholder(self, text):
        self.figure.clear()
        axis = self.figure.subplots()
        axis.set_axis_off()
        self.axes = np.asarray([axis])
        axis.text(
            0.5,
            0.5,
            text,
            ha="center",
            va="center",
            transform=axis.transAxes,
            color="#69768c",
            fontsize=11,
            linespacing=1.8,
            wrap=True,
        )
        self.draw_idle()

    def plot_signals(self, recording, seconds=None):
        axes = self.reset_axes(4)
        times = recording.times_s
        mask = (
            np.ones(len(times), dtype=bool)
            if seconds is None
            else ((times <= seconds) & (times >= max(0, seconds - 10)))
        )
        for channel, axis in enumerate(axes):
            x, y = display_trace(times[mask], recording.samples[mask, channel])
            axis.plot(x, y, color=CHANNEL_COLORS[channel], linewidth=0.85)
            axis.set_ylabel(f"M{channel + 1}\n(mV)", fontsize=9, color="#596982")
            axis.tick_params(labelbottom=channel == 3)
            if seconds is not None:
                axis.set_xlim(max(0, seconds - 10), max(10, seconds))
            elif len(times) > 1:
                axis.set_xlim(times[0], times[-1])
        axes[-1].set_xlabel("Acquisition time (seconds)", fontsize=10, color="#596982")
        self.draw_idle()

    def plot_probabilities(
        self, classes, probabilities, title="Recording probabilities"
    ):
        axis = self.reset_axes()[0]
        order = np.argsort(-np.asarray(probabilities), kind="stable")
        values = np.asarray(probabilities)[order] * 100
        names = [classes[i].replace("_", " ").title() for i in order]
        bars = axis.barh(
            names,
            values,
            color=["#087e7b", *(["#8692e7"] * (len(names) - 1))],
            height=0.62,
        )
        axis.invert_yaxis()
        axis.set_xlim(0, 100)
        axis.xaxis.set_major_formatter(PercentFormatter(100))
        axis.set_xticks([0, 50, 100])
        axis.grid(axis="y", visible=False)
        axis.set_title(title, fontsize=11, color="#3c4b67", pad=14)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                value - 2 if value > 85 else value + 2,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                ha="right" if value > 85 else "left",
                fontsize=9,
                color="white" if value > 85 else "#52617c",
            )
        self.draw_idle()

    def plot_spectrum(self, recording):
        axis = self.reset_axes()[0]
        frequencies, power = welch(
            recording.samples,
            fs=recording.sample_rate_hz,
            nperseg=min(2048, len(recording.samples)),
            axis=0,
        )
        if not np.any(power > 0):
            self.show_placeholder("No varying signal: spectral power is zero.")
            return
        for channel in range(4):
            positive = power[:, channel] > 0
            axis.semilogy(
                frequencies[positive],
                power[positive, channel],
                color=CHANNEL_COLORS[channel],
                linewidth=1.2,
                label=f"M{channel + 1}",
            )
        axis.set_xlim(0, recording.sample_rate_hz / 2)
        axis.set_xlabel("Frequency (Hz)", fontsize=10)
        axis.set_ylabel("Power density (mV² / Hz)", fontsize=10)
        axis.legend(loc="upper right", ncol=4, frameon=False, fontsize=9)
        self.draw_idle()

    def plot_timeline(self, frame, classes, threshold):
        confidence, activity = self.reset_axes(2, [1, 2])
        confidence.plot(
            frame.window_end_s,
            frame.confidence * 100,
            color="#5765db",
            linewidth=1.4,
            marker="o" if len(frame) == 1 else None,
            markersize=4,
        )
        confidence.axhline(
            threshold * 100,
            color="#a57019",
            linestyle="--",
            linewidth=1,
            label="Rejection threshold",
        )
        confidence.set_ylim(0, 105)
        confidence.set_ylabel("Confidence (%)", fontsize=10)
        confidence.legend(loc="lower right", frameon=False, fontsize=9)
        mapping = {name: index for index, name in enumerate(classes)}
        mapping["low_confidence/unknown"] = len(mapping)
        for column, color, style, text in (
            ("predicted_activity", "#5765db", "-", "Window decision"),
            ("smoothed_activity", "#087e7b", "--", "Smoothed estimate"),
        ):
            activity.step(
                frame.window_end_s,
                [mapping[name] for name in frame[column]],
                where="post",
                color=color,
                linestyle=style,
                linewidth=1.25,
                marker="o" if len(frame) == 1 else None,
                markersize=4,
                label=text,
            )
        activity.set_yticks(
            list(mapping.values()),
            [
                name.replace("_", " ").title()
                if name != "low_confidence/unknown"
                else "Low confidence"
                for name in mapping
            ],
        )
        activity.set_ylim(-0.5, len(mapping) - 0.5)
        activity.set_xlabel("Window end (seconds)", fontsize=10)
        activity.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            ncol=2,
            frameon=False,
            fontsize=8,
        )
        if len(frame) > 1:
            for axis in (confidence, activity):
                axis.set_xlim(frame.window_end_s.iloc[0], frame.window_end_s.iloc[-1])
        self.draw_idle()

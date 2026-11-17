"""Verify chart units and that display reduction does not modify model input."""

import tkinter as tk
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd


class PredictionChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as error:
            raise unittest.SkipTest(f"No display for Tk: {error}") from error
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        from emg_activitynet.ui.application import TkPlotCanvas

        self.canvas = TkPlotCanvas(self.root)
        times = np.arange(4000) / 1000
        samples = np.column_stack(
            [np.sin(2 * np.pi * f * times) for f in (20, 40, 60, 80)]
        )
        self.recording = SimpleNamespace(
            times_s=times, samples=samples, sample_rate_hz=1000
        )

    def tearDown(self):
        self.canvas.get_tk_widget().destroy()

    def test_display_reduction_preserves_extrema_and_original_samples(self):
        from emg_activitynet.ui.plotting import display_trace

        times = np.arange(10000)
        values = np.zeros(10000)
        values[341] = 30
        values[755] = -25
        original = values.copy()
        x, y = display_trace(times, values)
        self.assertLess(len(x), 2500)
        self.assertEqual((x[0], x[-1]), (0, 9999))
        self.assertEqual((y.min(), y.max()), (-25, 30))
        np.testing.assert_array_equal(values, original)

    def test_probabilities_are_sorted_and_percent_scaled_from_zero(self):
        self.canvas.plot_probabilities(
            ["walking", "sitting", "standing"], [0.2, 0.7, 0.1]
        )
        axis = self.canvas.axes[0]
        self.assertEqual(axis.get_xlim(), (0, 100))
        np.testing.assert_allclose(
            [bar.get_width() for bar in axis.patches], [70, 20, 10]
        )
        self.assertEqual(
            [tick.get_text() for tick in axis.get_yticklabels()],
            ["Sitting", "Walking", "Standing"],
        )

    def test_signals_use_four_independently_labelled_millivolt_axes(self):
        before = self.recording.samples.copy()
        self.canvas.plot_signals(self.recording)
        self.assertEqual(len(self.canvas.axes), 4)
        for index, axis in enumerate(self.canvas.axes):
            self.assertEqual(axis.get_ylabel(), f"M{index + 1}\n(mV)")
            self.assertEqual(axis.get_xlim(), (0, 3.999))
        np.testing.assert_array_equal(self.recording.samples, before)

    def test_spectrum_uses_recording_rate_and_known_signal_peaks(self):
        self.canvas.plot_spectrum(self.recording)
        axis = self.canvas.axes[0]
        self.assertEqual(axis.get_xlim(), (0, 500))
        self.assertIn("mV²", axis.get_ylabel())
        for line, frequency in zip(axis.lines, (20, 40, 60, 80), strict=True):
            peak = line.get_xdata()[line.get_ydata().argmax()]
            self.assertAlmostEqual(peak, frequency, delta=0.5)

    def test_timeline_confidence_threshold_and_low_confidence_category(self):
        frame = pd.DataFrame(
            {
                "window_end_s": [1, 1.5],
                "confidence": [0.9, 0.3],
                "predicted_activity": ["walking", "low_confidence/unknown"],
                "smoothed_activity": ["walking", "walking"],
            }
        )
        self.canvas.plot_timeline(frame, ["walking"], 0.5)
        confidence, activity = self.canvas.axes
        np.testing.assert_allclose(confidence.lines[0].get_ydata(), [90, 30])
        np.testing.assert_allclose(confidence.lines[1].get_ydata(), [50, 50])
        self.assertEqual(activity.get_yticklabels()[-1].get_text(), "Low confidence")
        self.assertEqual(activity.lines[1].get_linestyle(), "--")

    def test_constant_signal_has_explicit_zero_power_empty_state(self):
        self.recording.samples[:] = 0
        self.canvas.plot_spectrum(self.recording)
        self.assertIn("spectral power is zero", self.canvas.axes[0].texts[0].get_text())

    def test_single_window_timeline_uses_visible_point_markers(self):
        frame = pd.DataFrame(
            {
                "window_end_s": [1],
                "confidence": [0.9],
                "predicted_activity": ["walking"],
                "smoothed_activity": ["walking"],
            }
        )
        self.canvas.plot_timeline(frame, ["walking"], 0.5)
        self.assertEqual(self.canvas.axes[0].lines[0].get_marker(), "o")
        self.assertEqual(self.canvas.axes[1].lines[0].get_marker(), "o")


if __name__ == "__main__":
    unittest.main()

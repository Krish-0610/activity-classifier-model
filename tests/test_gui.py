"""Check the prediction-only Qt workspace and its worker lifecycle."""

import importlib.util
import json
import os
import time
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipUnless(importlib.util.find_spec("PyQt6"), "Install PyQt6 for GUI tests")
class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication

        from emg_activitynet.paths import PROJECT_ROOT
        from emg_activitynet.ui.application import configure_application_font

        cls.app = QApplication.instance() or QApplication([])
        configure_application_font(cls.app)
        cls.root = PROJECT_ROOT
        cls.csv = cls.root / "data/P002/emg_P002_trial3_walking_filtered.csv"
        cls.model = cls.root / "artifacts/emg_activitynet_model.joblib"

    def setUp(self):
        from emg_activitynet.ui.application import MainWindow

        self.window = MainWindow(auto_load=False)

    def tearDown(self):
        self.window.close()
        self.pump_until(lambda: not self.window.jobs)
        self.app.processEvents()

    def pump_until(self, condition, timeout=25):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "Qt worker did not finish")

    def predict(self):
        if not self.csv.exists() or not self.model.exists():
            self.skipTest("Local demonstration recording/model not available")
        self.window.model_path = self.model
        self.window.input_csv.setText(str(self.csv))
        self.window._prepare_replay_if_ready()
        self.assertFalse(self.window.input_csv.isEnabled())
        self.assertFalse(self.window.predict_button.isEnabled())
        self.assertTrue(self.window.cancel_button.isEnabled())
        self.pump_until(lambda: not self.window.jobs)
        self.assertIsNotNone(self.window.replay_frame, self.window.input_status.text())

    def test_prediction_only_no_dataset_scan_or_training_controls(self):
        from PyQt6.QtWidgets import QTabWidget

        self.assertFalse(hasattr(self.window, "train_button"))
        self.assertFalse(hasattr(self.window, "dataset_table"))
        self.assertFalse(hasattr(self.window, "catalog"))
        self.assertEqual(len(self.window.findChildren(QTabWidget)), 1)
        tabs = self.window.analysis_tabs
        self.assertEqual(
            [tabs.tabText(i) for i in range(tabs.count())],
            ["Signals", "Spectrum", "Activity timeline", "Window results"],
        )
        self.assertFalse(self.window.jobs)
        self.assertFalse(self.window.predict_button.isEnabled())
        self.assertFalse(self.window.export_button.isEnabled())
        self.assertIsNone(self.window.replay_frame)

    def test_defaults_and_icons_independent_of_working_directory(self):
        from emg_activitynet.ui.application import MainWindow
        from emg_activitynet.ui.theme import STYLE

        with TemporaryDirectory() as temporary, chdir(temporary):
            other = MainWindow()
            try:
                self.assertEqual(
                    other.model_path,
                    self.root / "artifacts_v1/emg_activitynet_model.joblib",
                )
                self.assertEqual(other.data_dir, self.root / "data")
                for icon in ("down", "up"):
                    self.assertIn(
                        (
                            self.root / f"emg_activitynet/ui/assets/{icon}.svg"
                        ).as_posix(),
                        STYLE,
                    )
            finally:
                other.close()

    def test_theme_overrides_system_dark_palette(self):
        from PyQt6.QtGui import QColor, QPalette

        from emg_activitynet.ui.application import MainWindow

        dark = QPalette()
        dark.setColor(QPalette.ColorRole.Base, QColor("#202020"))
        dark.setColor(QPalette.ColorRole.Text, QColor("#202020"))
        self.app.setPalette(dark)
        other = MainWindow()
        try:
            self.assertEqual(
                self.app.palette().color(QPalette.ColorRole.Base).name(), "#ffffff"
            )
            self.assertNotEqual(
                self.app.palette().color(QPalette.ColorRole.Text),
                self.app.palette().color(QPalette.ColorRole.Base),
            )
            self.assertTrue(other.model_display.isReadOnly())
        finally:
            other.close()

    def test_prediction_and_input_change_invalidate_all_results(self):
        self.predict()
        self.assertTrue(self.window.input_csv.isEnabled())
        self.assertTrue(self.window.export_button.isEnabled())
        self.assertEqual(self.window.progress.value(), 100)
        self.assertEqual(len(self.window.probability_canvas.axes[0].patches), 9)
        self.assertEqual(len(self.window.signal_canvas.axes), 4)
        self.assertEqual(
            self.window.prediction_table.rowCount(), len(self.window.replay_frame)
        )
        self.window.input_rate.setValue(999)
        self.assertIsNone(self.window.replay_frame)
        self.assertEqual(self.window.prediction_table.rowCount(), 0)
        self.assertFalse(self.window.export_button.isEnabled())
        self.assertEqual(self.window.confidence_label.text(), "—")
        self.assertFalse(self.window.replay_timer.isActive())

    def test_small_window_scrolls_without_squeezing_signal_plot(self):
        from PyQt6.QtWidgets import QBoxLayout

        self.window.resize(920, 640)
        self.window.show()
        self.app.processEvents()
        self.assertGreater(self.window.scroll.verticalScrollBar().maximum(), 0)
        self.assertGreaterEqual(self.window.signal_canvas.height(), 380)
        self.assertEqual(
            self.window.plot_layout.direction(), QBoxLayout.Direction.TopToBottom
        )
        self.window.resize(1440, 980)
        self.app.processEvents()
        self.assertEqual(
            self.window.plot_layout.direction(), QBoxLayout.Direction.LeftToRight
        )

    def test_low_confidence_not_presented_as_accepted(self):
        self.predict()
        from emg_activitynet.inference.replay import ReplayResult

        summary = dict(
            self.window.replay_summary,
            trial_confidence=0.15,
            trial_accepted=False,
            confidence_threshold=0.75,
        )
        result = ReplayResult(
            self.window.replay_frame, summary, self.window.replay_recording
        )
        self.window._replay_ready(result)
        self.assertEqual(self.window.result_card.property("state"), "uncertain")
        self.assertIn("Low confidence", self.window.prediction_label.text())
        self.assertIn("not accepted", self.window.prediction_details.text())
        self.assertEqual(self.window.confidence_label.text(), "15.0%")

    def test_missing_input_and_raw_input_have_inline_errors(self):
        self.window._prepare_replay_if_ready()
        self.assertIn("existing filtered CSV", self.window.prediction_details.text())
        if not self.model.exists():
            self.skipTest("Local model not available")
        raw = self.root / "data/P002/emg_P002_trial3_walking_raw.csv"
        if not raw.exists():
            self.skipTest("Local raw companion not available")
        self.window.model_path = self.model
        self.window.input_csv.setText(str(raw))
        self.window._prepare_replay_if_ready()
        self.pump_until(lambda: not self.window.jobs)
        self.assertIsNone(self.window.replay_frame)
        self.assertIn(
            "Raw EMG is not supported yet", self.window.prediction_details.text()
        )
        self.assertTrue(self.window.predict_button.isEnabled())

    def test_worker_failure_restores_controls_and_shows_message(self):
        self.window.input_csv.setText(str(self.csv))

        def failing(progress, token):
            raise ValueError("Invalid recording")

        self.window._start_job("prediction", failing, lambda _: None)
        self.pump_until(lambda: not self.window.jobs)
        self.assertIn("Invalid recording", self.window.input_status.text())
        self.assertEqual(self.window.result_card.property("state"), "failed")
        self.assertTrue(self.window.predict_button.isEnabled())
        self.assertFalse(self.window.cancel_button.isEnabled())

    def test_failed_retry_clears_previous_results(self):
        self.predict()
        self.window.model_path = self.root / "missing_model.joblib"
        self.window._prepare_replay_if_ready()
        self.assertIsNone(self.window.replay_frame)
        self.assertFalse(self.window.export_button.isEnabled())
        self.assertIn("Saved model not found", self.window.prediction_details.text())

    def test_cancellation_and_close_wait_for_worker(self):
        completed = []

        def cancellable(progress, token):
            while True:
                time.sleep(0.01)
                token.check()

        self.window._start_job("prediction", cancellable, completed.append)
        self.window.close()
        self.assertTrue(self.window.close_when_idle)
        self.pump_until(lambda: not self.window.jobs)
        self.assertFalse(completed)
        self.assertIn("cancelled", self.window.input_status.text())

    def test_play_pause_and_full_recording_restore(self):
        self.predict()
        self.window._toggle_replay()
        self.assertTrue(self.window.replay_timer.isActive())
        self.assertEqual(self.window.replay_index, 0)
        self.window._advance_replay()
        self.assertEqual(self.window.replay_index, 1)
        self.assertFalse(self.window.prediction_table.isRowHidden(0))
        self.assertTrue(self.window.prediction_table.isRowHidden(1))
        self.window._toggle_replay()
        self.assertFalse(self.window.replay_timer.isActive())
        self.window._reset_replay()
        self.assertEqual(self.window.replay_index, len(self.window.replay_frame))
        self.assertFalse(self.window.prediction_table.isRowHidden(1))
        self.assertEqual(self.window.play_button.text(), "Play recording")
        self.window.analysis_tabs.setCurrentIndex(3)
        self.assertFalse(self.window.chart_button.isEnabled())

    def test_exports_match_current_recording(self):
        self.predict()
        with TemporaryDirectory() as temporary:
            csv = Path(temporary) / "predictions.csv"
            png = Path(temporary) / "signals.png"
            with patch(
                "emg_activitynet.ui.application.QFileDialog.getSaveFileName",
                return_value=(str(csv), "CSV"),
            ):
                self.window._export_predictions()
            self.assertEqual(
                json.loads(csv.with_suffix(".json").read_text())["input_csv"],
                str(self.csv),
            )
            self.assertEqual(
                len(csv.read_text().splitlines()) - 1, len(self.window.replay_frame)
            )
            with patch(
                "emg_activitynet.ui.application.QFileDialog.getSaveFileName",
                return_value=(str(png), "PNG"),
            ):
                self.window._save_chart()
            self.assertGreater(png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()

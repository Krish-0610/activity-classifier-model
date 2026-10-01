"""Exercise Qt workers and replay state transitions without opening windows."""

import importlib.util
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

        from emg_activitynet.ui.application import configure_application_font

        cls.app = QApplication.instance() or QApplication([])
        configure_application_font(cls.app)

    def setUp(self):
        from emg_activitynet.ui.application import MainWindow

        self.window = MainWindow(auto_load=False)

    def tearDown(self):
        self.window.close()
        self.pump_until(lambda: not self.window.jobs)

    def pump_until(self, condition, timeout=20):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "Qt worker did not finish")

    def test_background_dataset_validation_populates_table(self):
        self.window._load_dataset()
        self.pump_until(lambda: not self.window.jobs)
        self.assertEqual(len(self.window.catalog["recordings"]), 27)
        self.assertEqual(self.window.dataset_table.rowCount(), 27)
        self.assertEqual(len(self.window.catalog["files"]), 81)
        self.assertTrue(
            all(e["status"] == "usable" for e in self.window.usable_entries)
        )
        self.window._plot_recording(26)
        self.assertIn(
            self.window.usable_entries[26]["file"],
            self.window.validation_details.text(),
        )
        self.assertTrue(self.window.train_button.isEnabled())

    def test_default_paths_and_icons_work_from_another_directory(self):
        from emg_activitynet.paths import PROJECT_ROOT
        from emg_activitynet.ui.application import STYLE, MainWindow

        with TemporaryDirectory() as temporary, chdir(temporary):
            other = MainWindow(auto_load=False)
            try:
                self.assertEqual(other.data_dir, PROJECT_ROOT / "data")
                self.assertEqual(other.output_dir, PROJECT_ROOT / "artifacts_v1")
                for icon in ("check", "down", "up"):
                    path = PROJECT_ROOT / "emg_activitynet/ui/assets" / f"{icon}.svg"
                    self.assertTrue(path.is_file())
                    self.assertIn(path.as_posix(), STYLE)
            finally:
                other.close()

    def test_light_theme_overrides_dark_system_palette(self):
        from PyQt6.QtGui import QColor, QPalette

        from emg_activitynet.ui.application import MainWindow

        dark = QPalette()
        dark.setColor(QPalette.ColorRole.Base, QColor("#202020"))
        dark.setColor(QPalette.ColorRole.Text, QColor("#ffffff"))
        self.app.setPalette(dark)
        other = MainWindow(auto_load=False)
        other.show()
        self.app.processEvents()
        for widget in (
            other.input_csv,
            other.profile,
            other.train_log,
            other.dataset_table,
        ):
            palette = widget.palette()
            text = palette.color(QPalette.ColorRole.Text)
            base = palette.color(QPalette.ColorRole.Base)
            self.assertLess(text.lightness(), 100)
            self.assertGreater(base.lightness(), 220)
        other.close()

    def test_predict_input_runs_in_background_and_clears_stale_result(self):
        self.window.model_path = Path("artifacts/emg_activitynet_model.joblib")
        self.window.input_model.setText(str(self.window.model_path))
        self.window.input_csv.setText("data/emg_P002_trial3_walking_filtered.csv")
        self.window._prepare_replay_if_ready()
        self.assertFalse(self.window.predict_button.isEnabled())
        self.assertFalse(self.window.input_csv.isEnabled())
        self.pump_until(lambda: not self.window.jobs)
        self.assertEqual(self.window.prediction_label.text(), "Walking")
        self.assertIn("confidence", self.window.prediction_details.text())
        self.assertGreater(self.window.confidence_gauge.value(), 0)
        self.assertTrue(self.window.play_button.isEnabled())
        self.assertTrue(self.window.export_prediction_button.isEnabled())
        self.assertTrue(self.window.predict_button.isEnabled())
        self.assertEqual(len(self.window.probability_canvas.axes[0].patches), 9)
        self.window._toggle_replay()
        self.window.input_csv.setText("another_recording.csv")
        self.assertFalse(self.window.replay_timer.isActive())
        self.assertIsNone(self.window.replay_frame)
        self.assertFalse(self.window.play_button.isEnabled())
        self.assertFalse(self.window.export_prediction_button.isEnabled())
        self.assertEqual(self.window.prediction_label.text(), "Ready to predict")

    def test_prediction_page_scrolls_instead_of_clipping_small_screens(self):
        from PyQt6.QtWidgets import QScrollArea

        self.window.tabs.setCurrentIndex(4)
        self.window.resize(1080, 820)
        self.window.show()
        self.app.processEvents()
        page = self.window.tabs.currentWidget()
        self.assertIsInstance(page, QScrollArea)
        self.assertGreater(page.verticalScrollBar().maximum(), 0)
        self.assertGreaterEqual(self.window.replay_canvas.height(), 320)
        self.assertEqual(
            self.window.prediction_label.text(), "Waiting for your recording"
        )

    def test_low_confidence_result_is_not_presented_as_accepted(self):
        from emg_activitynet.inference.replay import predict_recording
        from emg_activitynet.models.artifacts import load_artifact

        artifact = load_artifact("artifacts/emg_activitynet_model.joblib")
        result = predict_recording(
            "data/emg_P002_trial3_walking_filtered.csv", artifact
        )
        result.summary.update(
            trial_accepted=False, trial_confidence=0.15, confidence_threshold=0.75
        )
        self.window.csv_path = Path("data/emg_P002_trial3_walking_filtered.csv")
        self.window._replay_ready((result, artifact["class_names"]))
        self.assertEqual(self.window.prediction_label.text(), "Low confidence")
        self.assertIn("not accepted", self.window.prediction_details.text())
        self.assertEqual(self.window.prediction_card.property("state"), "uncertain")

    def test_prediction_input_errors_are_actionable_and_recover(self):
        self.window._prepare_replay_if_ready()
        self.assertIn("Browse for a CSV", self.window.prediction_details.text())
        self.window.model_path = Path("artifacts/emg_activitynet_model.joblib")
        self.window.input_csv.setText("not_a_real_file.csv")
        self.window._prepare_replay_if_ready()
        self.assertIn("does not exist", self.window.prediction_details.text())
        self.assertFalse(self.window.jobs)
        self.window.input_csv.setText("data/emg_P002_trial3_walking_raw.csv")
        with patch("emg_activitynet.ui.application.QMessageBox.critical") as dialog:
            self.window._prepare_replay_if_ready()
            self.pump_until(lambda: not self.window.jobs)
            self.assertTrue(dialog.called)
        self.assertEqual(
            self.window.prediction_label.text(), "Could not read this input"
        )
        self.assertIn("missing columns", self.window.prediction_details.text())
        self.assertTrue(self.window.predict_button.isEnabled())
        self.assertFalse(self.window.export_prediction_button.isEnabled())

    def test_worker_failure_is_visible_and_buttons_recover(self):
        def fail(progress, token):
            raise ValueError("Invalid recording")

        with patch("emg_activitynet.ui.application.QMessageBox.critical") as dialog:
            self.window._start_job("validation", fail, lambda _: None)
            self.pump_until(lambda: not self.window.jobs)
            self.assertIn("Invalid recording", self.window.training_status.text())
            self.assertTrue(dialog.called)
        self.assertTrue(self.window.train_button.isEnabled())

    def test_cancelled_training_worker_and_safe_close(self):
        def training(progress, token):
            while True:
                token.check()
                time.sleep(0.01)

        self.window._start_job("training", training, lambda _: None)
        self.window._cancel_training()
        self.pump_until(lambda: not self.window.jobs)
        self.assertIn("Cancelled", self.window.training_status.text())

    def test_replay_play_pause_reset(self):
        from emg_activitynet.inference.replay import predict_recording
        from emg_activitynet.models.artifacts import load_artifact

        result = predict_recording(
            "data/emg_P002_trial3_walking_filtered.csv",
            load_artifact("artifacts/emg_activitynet_model.joblib"),
        )
        self.window.csv_path = Path("data/emg_P002_trial3_walking_filtered.csv")
        self.window._replay_ready(
            (
                result,
                list(
                    result.frame.filter(regex="^probability_").columns.str.replace(
                        "probability_", ""
                    )
                ),
            )
        )
        self.window._toggle_replay()
        self.assertTrue(self.window.replay_timer.isActive())
        self.window._toggle_replay()
        self.assertFalse(self.window.replay_timer.isActive())
        self.window._advance_replay()
        self.assertEqual(self.window.replay_index, 1)
        self.assertEqual(self.window.replay_table.rowCount(), 1)
        self.window._reset_replay()
        self.assertEqual(self.window.replay_index, 0)
        self.assertEqual(self.window.replay_table.rowCount(), 0)

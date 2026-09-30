"""Exercise Qt workers and replay state transitions without opening windows."""

import importlib.util
import os
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipUnless(importlib.util.find_spec("PyQt6"), "Install PyQt6 for GUI tests")
class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication

        from emg_activitynet.gui import configure_application_font

        cls.app = QApplication.instance() or QApplication([])
        configure_application_font(cls.app)

    def setUp(self):
        from emg_activitynet.gui import MainWindow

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
        self.assertEqual(self.window.dataset_table.rowCount(), 81)
        self.assertTrue(self.window.train_button.isEnabled())

    def test_worker_failure_is_visible_and_buttons_recover(self):
        def fail(progress, token):
            raise ValueError("Invalid recording")

        with patch("emg_activitynet.gui.QMessageBox.critical") as dialog:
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
        from emg_activitynet.artifacts import load_artifact
        from emg_activitynet.replay import predict_recording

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

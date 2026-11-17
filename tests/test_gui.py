"""The Tkinter workspace predicts through the same artifact contract as the Qt app."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from emg_activitynet.data.features import extract_features
from emg_activitynet.data.recordings import MUSCLE_COLUMNS
from emg_activitynet.models.classifiers import make_random_forest


class TkGuiTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root_probe = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"No display for Tk: {error}")
        self.root_probe.destroy()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        rng = np.random.default_rng(0)
        windows = rng.normal(size=(20, 4, 1000)).astype(np.float32)
        labels = np.arange(20) % 2
        model = make_random_forest(0, 5).fit(extract_features(windows, 1000.0), labels)
        self.model_path = Path(self.temp.name) / "model.joblib"
        joblib.dump(
            {
                "format_version": 1,
                "model_type": "feature_random_forest",
                "class_names": ["rest", "walking"],
                "sample_rate_hz": 1000.0,
                "window_seconds": 1.0,
                "hop_seconds": 0.5,
                "confidence_threshold": 0.0,
                "model": model,
            },
            self.model_path,
        )
        self.csv_path = Path(self.temp.name) / "recording.csv"
        pd.DataFrame(rng.normal(size=(3000, 4)), columns=MUSCLE_COLUMNS).to_csv(
            self.csv_path, index=False
        )

    def test_prediction_fills_result_table_and_playback(self):
        from emg_activitynet.ui.accounts import UserStore
        from emg_activitynet.ui.application import MainWindow

        store = UserStore(Path(self.temp.name) / "users.sqlite3")
        self.addCleanup(store.close)
        window = MainWindow()
        self.addCleanup(window.destroy)
        window.withdraw()
        from emg_activitynet.ui.application import LoginDialog

        dialog = LoginDialog(window, store)
        dialog.username.insert(0, "p002")
        dialog.password.insert(0, "secret")
        dialog._create_account()
        self.assertEqual(dialog.result[1], "p002")
        window.set_user(*dialog.result, store)
        self.assertEqual(len(window.history.get_children()), 0)
        window.model_path = self.model_path
        self.assertEqual(str(window.predict_button["state"]), "disabled")
        window.csv_var.set(str(self.csv_path))
        self.assertEqual(str(window.predict_button["state"]), "normal")
        window._start_prediction()
        window.job[0].join(timeout=60)
        window._poll()
        self.assertIsNone(window.job)
        self.assertIn(window.prediction_label["text"], ("Rest", "Walking"))
        self.assertEqual(len(window.table.get_children()), 5)
        self.assertEqual(window.stat_labels["windows"]["text"], "5")
        self.assertEqual(len(window.history.get_children()), 1)
        self.assertEqual(store.history(window.user_id)[0]["recording"], str(self.csv_path))
        window._toggle_replay()
        self.assertEqual(len(window.table.get_children()), 0)
        window._stop_replay_timer()
        window._advance_replay()
        self.assertEqual(len(window.table.get_children()), 1)
        window._reset_replay()
        self.assertEqual(len(window.table.get_children()), 5)
        window.csv_var.set("")
        self.assertIsNone(window.result)
        self.assertEqual(str(window.predict_button["state"]), "disabled")
        window.history.selection_set(window.history.get_children()[0])
        window._reload_from_history()
        self.assertEqual(window.csv_path(), self.csv_path)
        self.assertEqual(str(window.predict_button["state"]), "normal")


if __name__ == "__main__":
    unittest.main()

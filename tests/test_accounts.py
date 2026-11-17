"""User store: registration, login, and per-user history isolation."""

import tempfile
import unittest
from pathlib import Path

from emg_activitynet.ui.accounts import UserStore


class UserStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = UserStore(Path(self.temp.name) / "users.sqlite3")
        self.addCleanup(self.store.close)

    def test_register_login_and_isolated_history(self):
        alice = self.store.register("alice", "pw1")
        bob = self.store.register("bob", "pw2")
        self.assertEqual(self.store.authenticate("alice", "pw1"), alice)
        self.assertIsNone(self.store.authenticate("alice", "wrong"))
        self.assertIsNone(self.store.authenticate("nobody", "pw1"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.register("alice", "again")
        with self.assertRaisesRegex(ValueError, "required"):
            self.store.register("  ", "pw")
        summary = {
            "input_csv": "data/P002/walk.csv",
            "trial_prediction": "walking",
            "trial_confidence": 0.91,
            "trial_accepted": True,
        }
        self.store.add_prediction(alice, summary, "model.joblib")
        self.store.add_prediction(alice, {**summary, "trial_prediction": "squats"}, "model.joblib")
        history = self.store.history(alice)
        self.assertEqual([row["activity"] for row in history], ["squats", "walking"])
        self.assertEqual(history[0]["accepted"], 1)
        self.assertEqual(self.store.history(bob), [])


if __name__ == "__main__":
    unittest.main()

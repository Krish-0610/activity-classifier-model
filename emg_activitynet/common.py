"""Cancellation and crash-safe file writes shared by training, inference, and the GUI."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path


class ExperimentCancelled(Exception):
    """Raised from CancelToken.check() to unwind a long-running job."""


class CancelToken:
    """Thread-safe cancel flag: the GUI sets it, workers poll it between batches."""

    def __init__(self):
        self.event = threading.Event()

    def cancel(self):
        self.event.set()

    def check(self):
        if self.event.is_set():
            raise ExperimentCancelled(
                "Training cancelled; completed folds are available for resume"
            )


def _atomic_write(path, write):
    """Write to a temporary sibling, then rename, so a crash never leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    _atomic_write(
        path,
        lambda temporary: temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
        ),
    )


def atomic_joblib(path, value):
    import joblib

    _atomic_write(path, lambda temporary: joblib.dump(value, temporary))

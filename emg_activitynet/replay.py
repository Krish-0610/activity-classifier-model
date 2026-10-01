"""Preserve the ``python -m emg_activitynet.replay`` replay command."""

from .inference.replay import (
    ReplayResult,
    iter_replay_events,
    main,
    predict_probabilities,
    predict_recording,
    replay,
)

__all__ = [
    "ReplayResult",
    "iter_replay_events",
    "main",
    "predict_probabilities",
    "predict_recording",
    "replay",
]

if __name__ == "__main__":
    main()

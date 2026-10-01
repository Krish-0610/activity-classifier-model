"""Preserve the ``python -m emg_activitynet.train`` training command."""

from .training.cli import (
    build_parser,
    calibrate_threshold,
    config_from_arguments,
    main,
    prepare_windows,
    train,
)

__all__ = [
    "build_parser",
    "calibrate_threshold",
    "config_from_arguments",
    "main",
    "prepare_windows",
    "train",
]

if __name__ == "__main__":
    main()

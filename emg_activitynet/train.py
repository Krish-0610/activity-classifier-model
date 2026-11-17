"""Preserve the ``python -m emg_activitynet.train`` training command."""

from .training.cli import (
    build_parser,
    config_from_arguments,
    main,
    train,
)

__all__ = [
    "build_parser",
    "config_from_arguments",
    "main",
    "train",
]

if __name__ == "__main__":
    main()

"""EMG-ActivityNet: P002 EMG activity-recognition utilities."""

__version__ = "1.0.0"

from .data import Recording, discover_filtered_files, load_recording, make_windows

__all__ = ["Recording", "discover_filtered_files", "load_recording", "make_windows"]

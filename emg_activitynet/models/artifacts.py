"""Load trusted local artifacts and validate the inference contract."""

from pathlib import Path

import numpy as np


def load_artifact(path):
    import joblib

    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or artifact.get("format_version", 1) not in (
        1,
        2,
    ):
        raise ValueError("Unsupported model artifact format")
    required = {
        "model_type",
        "class_names",
        "sample_rate_hz",
        "window_seconds",
        "hop_seconds",
        "confidence_threshold",
    }
    if required - artifact.keys():
        raise ValueError(
            f"Artifact missing fields: {sorted(required - artifact.keys())}"
        )
    if not artifact["class_names"] or len(set(artifact["class_names"])) != len(
        artifact["class_names"]
    ):
        raise ValueError("Artifact classes must be nonempty and unique")
    for key in ("sample_rate_hz", "window_seconds", "hop_seconds"):
        if not np.isfinite(artifact[key]) or artifact[key] <= 0:
            raise ValueError(f"Invalid artifact {key}")
    if not 0 <= artifact["confidence_threshold"] <= 1:
        raise ValueError("Invalid confidence threshold")
    return artifact

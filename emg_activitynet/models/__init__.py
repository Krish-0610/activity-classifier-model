"""Classifier builders and portable model bundles.

CNNBundle stays available here so existing joblib artifacts can be loaded.
"""

from .classifiers import (
    CNNBundle,
    augment_batch,
    build_cnn,
    build_temporal,
    fit_cnn,
    fit_temperature,
    make_extra_trees,
    make_random_forest,
    predict_cnn_proba,
    require_sklearn,
    require_torch,
    set_seed,
    temperature_scale,
)

__all__ = [
    "CNNBundle",
    "augment_batch",
    "build_cnn",
    "build_temporal",
    "fit_cnn",
    "fit_temperature",
    "make_extra_trees",
    "make_random_forest",
    "predict_cnn_proba",
    "require_sklearn",
    "require_torch",
    "set_seed",
    "temperature_scale",
]

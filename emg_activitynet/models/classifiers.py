"""CPU classifiers, a dual-branch temporal network, and portable bundles."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np


def require_sklearn():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return RandomForestClassifier, Pipeline, StandardScaler


def require_torch():
    import torch
    from torch import nn

    return torch, nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch, _ = require_torch()
    torch.manual_seed(seed)


def make_random_forest(seed: int, n_estimators: int = 300):
    RF, Pipeline, StandardScaler = require_sklearn()
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RF(
                    n_estimators=n_estimators,
                    random_state=seed,
                    n_jobs=1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )


def make_extra_trees(
    seed: int, n_estimators: int = 700, *, max_features=0.8, min_samples_leaf=1
):
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )


def build_cnn(n_classes: int):
    """Original compact CNN, retained exactly for baseline/artifact compatibility."""
    _, nn = require_torch()

    class EMGCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(4, 32, 9, padding=4),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 7, padding=3),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, n_classes)
            )

        def forward(self, inputs):
            return self.classifier(self.features(inputs))

    return EMGCNN()


def build_temporal(n_classes: int, n_features: int = 156, *, interim: bool = False):
    torch, nn = require_torch()
    channels = 48 if interim else 32

    class ResidualBlock(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(
                    channels, channels, 5, padding=2 * dilation, dilation=dilation
                ),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Conv1d(channels, channels, 1),
                nn.BatchNorm1d(channels),
            )
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(channels, max(8, channels // 4), 1),
                nn.ReLU(),
                nn.Conv1d(max(8, channels // 4), channels, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            residual = self.net(x)
            return torch.nn.functional.gelu(x + residual * self.attention(residual))

    class TemporalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(4, channels, 9, stride=2 if interim else 4, padding=4),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                ResidualBlock(1),
                ResidualBlock(2),
                ResidualBlock(4),
            )
            if not interim:
                self.feature_branch = nn.Sequential(
                    nn.Linear(n_features, 64),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, 32),
                    nn.GELU(),
                )
            self.classifier = nn.Sequential(
                nn.Linear(96, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, n_classes)
            )

        def forward(self, x, features=None):
            x = self.features(x)
            pooled = torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1)
            if not interim:
                pooled = torch.cat((pooled, self.feature_branch(features)), dim=1)
            return self.classifier(pooled)

    return TemporalNet()


@dataclass
class CNNBundle:
    state_dict: dict
    mean: np.ndarray
    std: np.ndarray
    n_classes: int
    architecture: str = "legacy"
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    history: list = field(default_factory=list)
    best_epoch: int = 0
    seed: int = 42


def _normalization(values, axes):
    mean = values.mean(axis=axes, keepdims=True).astype(np.float32)
    std = values.std(axis=axes, keepdims=True).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def augment_batch(x):
    """Amplitude/jitter, bounded shift, and short masks; training batches only."""
    torch, _ = require_torch()
    x = x * (0.9 + 0.2 * torch.rand((len(x), 1, 1))) + 0.01 * torch.randn_like(x)
    shift = int(torch.randint(-25, 26, (1,)))
    x = torch.roll(x, shifts=shift, dims=2)
    if torch.rand(()) < 0.3:
        width = min(50, x.shape[2] // 10)
        start = int(torch.randint(0, x.shape[2] - width + 1, (1,)))
        x[:, :, start : start + width] = 0
    return x


def fit_cnn(
    train_x,
    train_y,
    n_classes,
    *,
    epochs,
    batch_size,
    seed,
    features=None,
    validation=None,
    patience=10,
    progress=None,
    check_cancel=None,
):
    """Train baseline or dual-branch model. Early stopping sees inner trials only."""
    from sklearn.metrics import f1_score

    torch, nn = require_torch()
    set_seed(seed)
    check_cancel = check_cancel or (lambda: None)
    enhanced = features is not None
    mean, std = _normalization(train_x, (0, 2))
    x = torch.from_numpy((train_x - mean) / std)
    y = torch.tensor(train_y, dtype=torch.long)
    feature_mean = feature_std = None
    if enhanced:
        feature_mean, feature_std = _normalization(features, (0,))
        f = torch.from_numpy((features - feature_mean) / feature_std)
        dataset = torch.utils.data.TensorDataset(x, f, y)
        model = build_temporal(n_classes, features.shape[1])
        counts = np.bincount(train_y, minlength=n_classes)
        weights = torch.tensor(
            len(train_y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32
        )
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    else:
        dataset = torch.utils.data.TensorDataset(x, y)
        model = build_cnn(n_classes)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    history, best_state, best_score, best_epoch, stale = [], None, -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        check_cancel()
        model.train()
        loss_sum = 0.0
        for batch in loader:
            check_cancel()
            bx, by = batch[0], batch[-1]
            logits = model(augment_batch(bx), batch[1]) if enhanced else model(bx)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(logits, by)
            loss.backward()
            if enhanced:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(bx)
        entry = {"epoch": epoch, "loss": loss_sum / len(dataset)}
        if validation is not None:
            vx, vf, vy = validation
            model.eval()
            predicted = []
            with torch.inference_mode():
                for offset in range(0, len(vx), batch_size):
                    bx = torch.from_numpy(
                        (vx[offset : offset + batch_size] - mean) / std
                    )
                    bf = torch.from_numpy(
                        (vf[offset : offset + batch_size] - feature_mean) / feature_std
                    )
                    predicted.extend(model(bx, bf).argmax(1).tolist())
            score = float(
                f1_score(
                    vy,
                    predicted,
                    labels=np.arange(n_classes),
                    average="macro",
                    zero_division=0,
                )
            )
            entry["validation_macro_f1"] = score
            if score > best_score + 1e-5:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                stale += 1
        else:
            best_epoch = epoch
        history.append(entry)
        if progress:
            progress(entry)
        if validation is not None and stale >= patience:
            break
    state = (
        best_state
        if best_state is not None
        else {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
    )
    return CNNBundle(
        state,
        mean,
        std,
        n_classes,
        "temporal_feature_v1" if enhanced else "legacy",
        feature_mean,
        feature_std,
        history,
        best_epoch,
        seed,
    )


def predict_cnn_proba(
    bundle: CNNBundle, windows: np.ndarray, features=None, batch_size=64
):
    torch, _ = require_torch()
    if "feature_branch.0.weight" in bundle.state_dict:
        if features is None:
            raise ValueError("Temporal-feature model requires enhanced features")
        model = build_temporal(bundle.n_classes, features.shape[1])
        enhanced = True
    elif "classifier.0.weight" in bundle.state_dict:
        model = build_temporal(bundle.n_classes, interim=True)
        enhanced = False
    else:
        model = build_cnn(bundle.n_classes)
        enhanced = False
    model.load_state_dict(bundle.state_dict)
    model.eval()
    results = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            x = torch.from_numpy(
                (
                    (windows[start : start + batch_size] - bundle.mean) / bundle.std
                ).astype(np.float32)
            )
            if enhanced:
                f = torch.from_numpy(
                    (
                        (features[start : start + batch_size] - bundle.feature_mean)
                        / bundle.feature_std
                    ).astype(np.float32)
                )
                logits = model(x, f)
            else:
                logits = model(x)
            results.append(torch.softmax(logits, 1).numpy())
    return np.vstack(results)


def temperature_scale(probabilities, temperature=1.0):
    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probabilities, labels):
    from scipy.optimize import minimize_scalar

    def nll(temperature):
        p = temperature_scale(probabilities, temperature)
        return float(
            -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean()
        )

    return float(minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded").x)

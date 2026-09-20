"""Classical and compact CNN classifiers plus portable model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np


def require_sklearn():
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:
        raise ImportError("Install project dependencies first: python -m pip install -r requirements.txt") from error
    return RandomForestClassifier, Pipeline, StandardScaler


def require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise ImportError("Install project dependencies first: python -m pip install -r requirements.txt") from error
    return torch, nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch, _ = require_torch()
        torch.manual_seed(seed)
    except ImportError:
        pass


def make_random_forest(seed: int, n_estimators: int = 300):
    RandomForestClassifier, Pipeline, StandardScaler = require_sklearn()
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators, random_state=seed, n_jobs=1,
            class_weight="balanced_subsample",
        )),
    ])


def build_cnn(n_classes: int):
    torch, nn = require_torch()

    class EMGCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(4, 32, kernel_size=9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, n_classes))

        def forward(self, inputs):
            return self.classifier(self.features(inputs))

    return EMGCNN()


@dataclass
class CNNBundle:
    state_dict: dict
    mean: np.ndarray
    std: np.ndarray
    n_classes: int


def fit_cnn(train_x: np.ndarray, train_y: np.ndarray, n_classes: int, *, epochs: int, batch_size: int, seed: int) -> CNNBundle:
    torch, nn = require_torch()
    set_seed(seed)
    mean = train_x.mean(axis=(0, 2), keepdims=True)
    std = train_x.std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    normalized = (train_x - mean) / std
    model = build_cnn(n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    dataset = torch.utils.data.TensorDataset(torch.tensor(normalized), torch.tensor(train_y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    return CNNBundle(
        state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
        mean=mean.astype(np.float32), std=std.astype(np.float32), n_classes=n_classes,
    )


def predict_cnn_proba(bundle: CNNBundle, windows: np.ndarray) -> np.ndarray:
    torch, _ = require_torch()
    model = build_cnn(bundle.n_classes)
    model.load_state_dict(bundle.state_dict)
    model.eval()
    normalized = (windows - bundle.mean) / bundle.std
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(normalized)), dim=1).cpu().numpy()

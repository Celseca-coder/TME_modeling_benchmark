"""Window composition and the linear readout for supervised CytoCommunity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from benchmark.data.dataset import RegionData
from benchmark.features.window_grid import iter_windows


def window_composition(region: RegionData, soft: np.ndarray) -> pd.DataFrame:
    """q_w is the mean of aligned soft rows inside the 100 µm window."""
    labels = np.asarray(soft, dtype=np.float64)
    if labels.shape[0] != len(region.coordinates):
        raise ValueError(
            f"soft assignment has {labels.shape[0]} rows, region has {len(region.coordinates)} cells."
        )
    n_communities = int(labels.shape[1])
    rows: list[dict[str, object]] = []
    for window in iter_windows(region):
        mask = np.asarray(window.inside, dtype=bool)
        count = int(mask.sum())
        if count == 0:
            continue
        composition = labels[mask].mean(axis=0)
        row: dict[str, object] = {
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
            "predicted_window_label": int(np.argmax(composition)),
        }
        for index, value in enumerate(composition):
            row[f"q_{index}"] = float(value)
        rows.append(row)
    columns = (
        ["window_id", "cx_um", "cy_um", "n_cells", "predicted_window_label"]
        + [f"q_{index}" for index in range(n_communities)]
    )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


class WindowReadout:
    """p_w = sigmoid(alpha^T q_w + b), fit by region-averaged BCE."""

    def __init__(self, lr: float = 1e-3, weight_decay: float = 0.0, epochs: int = 200, seed: int = 0) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.alpha: np.ndarray | None = None
        self.bias: float | None = None

    def fit(self, composition: np.ndarray, region_id: np.ndarray, label: np.ndarray) -> "WindowReadout":
        features = np.asarray(composition, dtype=np.float32)
        regions = np.asarray(region_id)
        target = np.asarray(label, dtype=np.float32)
        keep = np.isfinite(features).all(axis=1) & np.isin(target, (0.0, 1.0))
        features, regions, target = features[keep], regions[keep], target[keep]
        groups = []
        for region in pd.unique(regions):
            mask = regions == region
            groups.append((features[mask], target[mask]))
        if not groups:
            raise ValueError("Window readout received no labeled windows.")
        torch.manual_seed(self.seed)
        layer = nn.Linear(features.shape[1], 1)
        optimizer = torch.optim.Adam(layer.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        layer.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            total = 0.0
            for group_x, group_y in groups:
                logit = layer(torch.as_tensor(group_x)).squeeze(-1)
                loss = loss_fn(logit, torch.as_tensor(group_y)) / len(groups)
                loss.backward()
                total += float(loss.detach())
            optimizer.step()
        weight = layer.weight.detach().cpu().numpy().reshape(-1)
        self.alpha = weight.astype(np.float32)
        self.bias = float(layer.bias.detach().cpu())
        return self

    def predict(self, composition: np.ndarray) -> np.ndarray:
        if self.alpha is None or self.bias is None:
            raise RuntimeError("Call fit() before predict().")
        features = np.asarray(composition, dtype=np.float32)
        logit = features @ self.alpha + self.bias
        return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)

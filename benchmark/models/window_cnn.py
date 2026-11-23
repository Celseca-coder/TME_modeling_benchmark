"""CNN over a region's window grid.

The bag score is a linear head on the mean of the last convolutional map,
taken only over cells that contain a window:

.. math::

    z_{bag} = w^\\top \\Big(\\frac{1}{K}\\sum_w A_w\\Big) + b
    \\qquad
    p_{bag} = \\sigma(z_{bag})

The loss is BCE with the region label. Grad-CAM reads ``A``; it is not the
pooling rule. Convolution keeps the grid size, so each last-layer location
is one window. A mismatched map is bilinearly resized back to the window grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from benchmark.features.window_image import layout_window_image
from benchmark.models.window_gnn import _early_stop_indices, _resolve_device


class _WindowCNN(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        layers = []
        channels = int(in_channels)
        for _ in range(int(n_layers)):
            layers.append(nn.Conv2d(channels, int(hidden_dim), kernel_size=3, padding=1))
            channels = int(hidden_dim)
        self.convs = nn.ModuleList(layers)
        self.head = nn.Linear(int(hidden_dim), 1)

    def activations(self, image: torch.Tensor) -> torch.Tensor:
        """Last convolutional map, shape ``(hidden, height, width)``."""
        hidden = image.unsqueeze(0)
        for conv in self.convs:
            hidden = torch.relu(conv(hidden))
        return hidden.squeeze(0)

    def align(self, activation: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Resize a downsampled map to one location per grid cell."""
        if activation.shape[-2:] == mask.shape[-2:]:
            return activation
        restored = torch.nn.functional.interpolate(
            activation.unsqueeze(0),
            size=mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return restored.squeeze(0)

    def logit_from_activation(self, activation: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``w·mean(A_w)+b``. The mean runs over the ``K`` windows, not empty cells."""
        aligned = self.align(activation, mask)
        valid = mask.to(dtype=torch.bool)
        chosen = aligned[:, valid]
        if chosen.shape[1] == 0:
            pooled = aligned.new_zeros(aligned.shape[0])
        else:
            pooled = chosen.mean(dim=1)
        return self.head(pooled).reshape(())


class WindowCNNModel:
    """One CNN per patient fold. The caller passes the training regions."""

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        epochs: int = 80,
        patience: int = 15,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = _resolve_device(device)
        self._net: _WindowCNN | None = None
        self._median: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._input_dim: int | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, bags: pd.DataFrame, y_r: pd.Series) -> "WindowCNNModel":
        """Train on rows with ``features`` ``(K, D)``, ``cx_um``, and ``cy_um``."""
        valid = y_r.isin([0, 1, 0.0, 1.0])
        frame = bags.loc[valid]
        target = y_r.loc[valid].astype(float).to_numpy()
        windows = np.concatenate([np.asarray(block, dtype=np.float32) for block in frame["features"]], axis=0)
        self._input_dim = int(windows.shape[1])
        self.classes_ = np.array([0, 1])
        self._median = np.nanmedian(windows, axis=0)
        filled = np.where(np.isnan(windows), self._median, windows)
        self._mean = filled.mean(axis=0)
        self._std = filled.std(axis=0)
        self._std[self._std == 0] = 1.0
        train_idx, val_idx = _early_stop_indices(frame, target, self.seed)
        train_rows = [self._sample(frame.iloc[int(i)], float(target[int(i)])) for i in train_idx]
        val_rows = [self._sample(frame.iloc[int(i)], float(target[int(i)])) for i in val_idx]

        torch.manual_seed(self.seed)
        self._net = _WindowCNN(self._input_dim, self.hidden_dim, self.n_layers).to(self.device)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss = float("inf")
        stale = 0
        best_state = None
        for _epoch in range(self.epochs):
            self._net.train()
            np.random.shuffle(train_rows)
            for image, mask, label in train_rows:
                optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(self._logit(image, mask), label)
                loss.backward()
                optimizer.step()
            self._net.eval()
            total = 0.0
            with torch.no_grad():
                for image, mask, label in val_rows:
                    total += float(nn.functional.binary_cross_entropy_with_logits(self._logit(image, mask), label))
            total /= max(1, len(val_rows))
            if total < best_loss:
                best_loss = total
                stale = 0
                best_state = {key: value.detach().cpu() for key, value in self._net.state_dict().items()}
            else:
                stale += 1
            if stale >= self.patience:
                break
        if best_state is not None:
            self._net.load_state_dict(best_state)
            self._net.to(self.device)
        return self

    def layout(self, features: np.ndarray, cx_um: np.ndarray, cy_um: np.ndarray):
        """Scaled window image. Empty cells and a later leave-one-out ablation are the zero vector."""
        values = np.asarray(features, dtype=np.float32)
        values = np.where(np.isnan(values), self._median, values)
        values = (values - self._mean) / self._std
        return layout_window_image(cx_um, cy_um, values)

    def activation_and_logit(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Last-layer map and ``z_bag``. Gradients reach the map when it is retained."""
        activation = self._net.activations(image)
        activation = self._net.align(activation, mask)
        return activation, self._net.logit_from_activation(activation, mask)

    def _logit(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.activation_and_logit(image, mask)[1]

    def _sample(self, row: pd.Series, label: float):
        image, mask, _flat = self.layout(row["features"], row["cx_um"], row["cy_um"])
        image_t = torch.tensor(image, dtype=torch.float32, device=self.device)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=self.device)
        label_t = torch.tensor(label, dtype=torch.float32, device=self.device)
        return image_t, mask_t, label_t

    @classmethod
    def from_payload(cls, payload: dict) -> "WindowCNNModel":
        model = cls(
            hidden_dim=int(payload["hidden_dim"]),
            n_layers=int(payload["n_layers"]),
            lr=float(payload["lr"]),
            weight_decay=float(payload["weight_decay"]),
            seed=int(payload["seed"]),
        )
        model._input_dim = int(payload["input_dim"])
        model._median = np.asarray(payload["median"], dtype=float)
        model._mean = np.asarray(payload["mean"], dtype=float)
        model._std = np.asarray(payload["std"], dtype=float)
        model.classes_ = np.asarray(payload["classes"])
        model._net = _WindowCNN(model._input_dim, model.hidden_dim, model.n_layers).to(model.device)
        model._net.load_state_dict(payload["state_dict"])
        model._net.eval()
        return model

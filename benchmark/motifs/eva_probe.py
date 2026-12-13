"""Linear embedding probes trained on frozen EVA window embeddings.

For each probed layer ``k in K_probe`` independently, fits a binary linear
classifier with parameters ``w_k in R^{d_eva}`` and ``b_k in R`` while all EVA
parameters stay frozen (``stop_gradient``).

.. math::

    p_w^{(k)} &= \\sigma\\!\\left(w_k^{\\mathsf T} h_{w, k} + b_k\\right) \\\\
    \\mathcal{L}_k &= \\frac{1}{|\\mathcal{R}_{\\text{train}}|}
        \\sum_{r \\in \\mathcal{R}_{\\text{train}}}
        \\left(
            \\frac{1}{|\\mathcal{W}_r|}
            \\sum_{w \\in \\mathcal{W}_r}
            \\operatorname{BCE}\\!\\left(p_w^{(k)},\\; Y_r\\right)
        \\right)

At test time, the window importance score from layer ``k`` is ``s_w^{(k)} = p_w^{(k)}``.
Averaging BCE within each region first prevents large regions from dominating
the probe objective (same weighting rule as
``benchmark.motifs.cytocommunity_supervised.WindowReadout``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from benchmark.models.window_gnn import _early_stop_indices, _resolve_device

class LinearEmbeddingProbe:
    """Binary linear probe ``p_w = sigmoid(w^T h_w + b)`` fit by region-averaged BCE."""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 200,
        patience: int = 20,
        standardize: bool = True,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.standardize = bool(standardize)
        self.seed = int(seed)
        self.device = _resolve_device(device)

        self.weight: np.ndarray | None = None
        self.bias: float | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._embed_dim: int | None = None
        self.classes_: np.ndarray = np.array([0, 1])
    # z-score标准化
    def _fit_scaler(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit optional z-score standardization on training windows only."""
        x = np.asarray(embeddings, dtype=np.float32)
        self._embed_dim = int(x.shape[1])
        if self.standardize:
            self._mean = x.mean(axis=0).astype(np.float32)
            std = x.std(axis=0).astype(np.float32)
            std[std == 0] = 1.0
            self._std = std
        else:
            self._mean = np.zeros(self._embed_dim, dtype=np.float32)
            self._std = np.ones(self._embed_dim, dtype=np.float32)
        return ((x - self._mean) / self._std).astype(np.float32, copy=False)

    # 用训好的scaler去做标准化
    def _transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply the training-set scaler to new window embeddings."""
        if self._mean is None or self._std is None:
            raise RuntimeError("LinearEmbeddingProbe is not fitted yet.")
        x = np.asarray(embeddings, dtype=np.float32)
        return ((x - self._mean) / self._std).astype(np.float32, copy=False)

    @staticmethod
    def region_averaged_bce(
        layer: nn.Linear,
        region_groups: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute ``(1 / |R|) * sum_{r in R} (1 / |W_r|) * sum_{w in W_r} BCE(p_w, Y_r)``.

        # TODO: use ``nn.functional.binary_cross_entropy_with_logits(logit, y_group,
        #       reduction='mean')`` per region group, then average across all groups.
        # TODO: verify each region contributes equal weight 1/|R| regardless of |W_r|.
        """
        if not region_groups:
            raise ValueError("region_groups must not be empty.")
        per_region_losses = []
        for group_x, group_y in region_groups:
            logits = layer(group_x).squeeze(-1)
            per_region_losses.append(
                F.binary_cross_entropy_with_logits(logits, group_y, reduction="mean")
            )
        return torch.stack(per_region_losses).mean()
    def fit(
        self,
        embeddings: np.ndarray,
        region_ids: np.ndarray,
        y_r: np.ndarray,
        patient_ids: np.ndarray | None = None,
    ) -> "LinearEmbeddingProbe":
        """Fit ``(w_k, b_k)`` on training windows using region label ``Y_r`` only.

        Parameters
        ----------
        embeddings : np.ndarray
            Frozen window embeddings ``h_{w, k}`` of shape ``(M, d_eva)``.
        region_ids : np.ndarray
            Region ID for each window row, shape ``(M,)``.
        y_r : np.ndarray
            Region-level binary label ``Y_r in {0, 1}`` broadcast to each window row,
            shape ``(M,)``. Never pass ``y_w`` here.
        patient_ids : np.ndarray | None
            Optional patient ID per window row for patient-level early stopping
            inside the training fold (via ``benchmark.models.window_gnn._early_stop_indices``).

        # TODO: filter to rows with finite embeddings and ``y_r in {0, 1}``.
        # TODO: assert at least two classes are present among training regions.
        # TODO: fit scaler on training windows (before or inside early-stop train split).
        # TODO: group windows by ``region_id`` into ``(X_r, y_r)`` tensors.
        # TODO: optionally hold out 20% of training patients for early stopping when
        #       ``self.patience > 0`` and ``patient_ids`` is given.
        # TODO: instantiate ``nn.Linear(d_eva, 1)`` and optimize ONLY ``(w_k, b_k)``
        #       with Adam + ``region_averaged_bce``. Keep best validation checkpoint.
        # TODO: store ``self.weight`` (shape ``(d_eva,)``, float32) and ``self.bias`` (float).
        """
        x_raw = np.asarray(embeddings, dtype=np.float32)
        regions = np.asarray(region_ids).astype(str)
        target = np.asarray(y_r, dtype=np.float32)
        keep = np.isfinite(x_raw).all(axis=1) & np.isin(target, (0.0, 1.0))
        x_raw, regions, target = x_raw[keep], regions[keep], target[keep]
        patients = np.asarray(patient_ids).astype(str)[keep] if patient_ids is not None else None
        uniq_regions = list(pd.unique(regions))
        if len(uniq_regions) < 2:
            raise ValueError("LinearEmbeddingProbe requires at least two training regions.")
        # 构造 region 级表用于划分训练 / early-stop 验证集
        reg_rows = []
        for rid in uniq_regions:
            m = regions == rid
            row = {"region_id": rid, "y": float(target[m][0])}
            if patients is not None:
                row["patient_id"] = str(patients[m][0])
            reg_rows.append(row)
        reg_df = pd.DataFrame(reg_rows)
        if reg_df["y"].nunique() < 2:
            raise ValueError("LinearEmbeddingProbe requires both classes (0 and 1) in training regions.")
        use_val = self.patience > 0 and len(uniq_regions) >= 5
        if use_val:
            tr_idx, va_idx = _early_stop_indices(reg_df, reg_df["y"].to_numpy(float), self.seed)
            train_rids = {uniq_regions[int(i)] for i in tr_idx}
            val_rids = {uniq_regions[int(i)] for i in va_idx}
        else:
            train_rids = set(uniq_regions)
            val_rids = set()
        # 仅用训练子集的窗口统计量拟合 scaler，避免泄露到 early-stop 验证集
        tr_win_mask = np.isin(regions, list(train_rids))
        self._fit_scaler(x_raw[tr_win_mask])
        x_scaled = self._transform(x_raw)

        def _make_groups(rid_set: set[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
            groups = []
            for rid in uniq_regions:
                if rid not in rid_set:
                    continue
                m = regions == rid
                gx = torch.tensor(x_scaled[m], dtype=torch.float32, device=self.device)
                gy = torch.tensor(target[m], dtype=torch.float32, device=self.device)
                groups.append((gx, gy))
            return groups

        train_groups = _make_groups(train_rids)
        val_groups = _make_groups(val_rids) if val_rids else []

        torch.manual_seed(self.seed)
        layer = nn.Linear(int(self._embed_dim), 1).to(self.device)
        optimizer = torch.optim.Adam(layer.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_loss = float("inf")
        stale = 0
        best_state = None
        for _epoch in range(self.epochs):
            layer.train()
            optimizer.zero_grad()
            loss = self.region_averaged_bce(layer, train_groups)
            loss.backward()
            optimizer.step()

            if val_groups:
                layer.eval()
                with torch.no_grad():
                    val_loss = float(self.region_averaged_bce(layer, val_groups).detach().cpu())
                if val_loss < best_loss - 1e-7:
                    best_loss = val_loss
                    stale = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            layer.load_state_dict(best_state)
        self.weight = layer.weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.bias = float(layer.bias.detach().cpu().item())
        return self

    def predict_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Return window importance score ``s_w^{(k)} = sigmoid(w_k^T h_{w, k} + b_k)``.

        # TODO: raise RuntimeError if not fitted.
        # TODO: handle M == 0 -> empty float64 array of shape ``(0,)``.
        # TODO: transform ``embeddings``, compute numerically stable sigmoid of
        #       ``X @ self.weight + self.bias``, and return float64 array of shape ``(M,)``.
        """
        if self.weight is None or self.bias is None:
            raise RuntimeError("Call fit() before predict_scores().")
        x = np.asarray(embeddings, dtype=np.float32)
        if len(x) == 0:
            return np.zeros(0, dtype=np.float64)
        x_scaled = self._transform(x)
        logits = (x_scaled @ self.weight + self.bias).astype(np.float64)
        logits = np.clip(logits, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-logits))
    # 存盘和提取probe的信息
    def to_payload(self, layer: int) -> dict:
        """Serialize one fitted probe ``(w_k, b_k)`` and scaler for checkpointing.

        # TODO: return dict with layer, weight, bias, mean, std, embed_dim,
        #       standardize, lr, weight_decay, epochs, patience, seed, classes.
        """
        if self.weight is None or self.bias is None:
            raise RuntimeError("Cannot serialize an unfitted LinearEmbeddingProbe.")
        return {
            "layer": int(layer),
            "weight": np.asarray(self.weight, dtype=np.float32),
            "bias": float(self.bias),
            "mean": np.asarray(self._mean, dtype=np.float32),
            "std": np.asarray(self._std, dtype=np.float32),
            "embed_dim": int(self._embed_dim),
            "standardize": bool(self.standardize),
            "lr": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "epochs": int(self.epochs),
            "patience": int(self.patience),
            "seed": int(self.seed),
            "classes": np.asarray(self.classes_),
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "LinearEmbeddingProbe":
        """Restore a fitted ``LinearEmbeddingProbe`` from ``to_payload`` output.

        # TODO: reconstruct hyperparameters, scaler arrays, weight, and bias.
        """
        probe = cls(
            lr=float(payload["lr"]),
            weight_decay=float(payload["weight_decay"]),
            epochs=int(payload["epochs"]),
            patience=int(payload["patience"]),
            standardize=bool(payload["standardize"]),
            seed=int(payload["seed"]),
        )
        probe.weight = np.asarray(payload["weight"], dtype=np.float32)
        probe.bias = float(payload["bias"])
        probe._mean = np.asarray(payload["mean"], dtype=np.float32)
        probe._std = np.asarray(payload["std"], dtype=np.float32)
        probe._embed_dim = int(payload["embed_dim"])
        probe.classes_ = np.asarray(payload["classes"])
        return probe

def fit_layer_probes(
    embeddings_by_layer: dict[int, np.ndarray],
    region_ids: np.ndarray,
    y_r: np.ndarray,
    *,
    patient_ids: np.ndarray | None = None,
    probed_layers: Sequence[int] | None = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 200,
    patience: int = 20,
    standardize: bool = True,
    seed: int = 0,
    device: str = "auto",
) -> dict[int, LinearEmbeddingProbe]:
    """Fit one independent ``LinearEmbeddingProbe`` per probed layer ``k in K_probe``.

    # TODO: iterate over ``probed_layers`` (default: sorted keys of ``embeddings_by_layer``).
    # TODO: fit a fresh ``LinearEmbeddingProbe`` for each layer k independently.
    # TODO: return ``{k: probe_k}``.
    """
    layers = sorted(int(k) for k in (probed_layers if probed_layers is not None else embeddings_by_layer.keys()))
    probes: dict[int, LinearEmbeddingProbe] = {}
    for layer in layers:
        probe = LinearEmbeddingProbe(
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            standardize=standardize,
            seed=seed,
            device=device,
        )
        probes[layer] = probe.fit(
            embeddings_by_layer[layer],
            region_ids=region_ids,
            y_r=y_r,
            patient_ids=patient_ids,
        )
    return probes


def score_layer_probes(
    probes: dict[int, LinearEmbeddingProbe],
    embeddings_by_layer: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Score test windows independently at each probed layer ``k``.

    # TODO: return ``{k: probe.predict_scores(embeddings_by_layer[k])}`` for each layer k.
    """
    return {
        int(layer): probe.predict_scores(embeddings_by_layer[int(layer)])
        for layer, probe in probes.items()
    }
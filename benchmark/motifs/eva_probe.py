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
import torch
from torch import nn

from benchmark.models.window_gnn import _resolve_device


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

    def _fit_scaler(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit optional z-score standardization on training windows only.

        # TODO: if ``self.standardize`` is True, compute per-dimension mean/std on
        #       training embeddings (replace zero std with 1.0) and return scaled array.
        # TODO: if False, store mean=0, std=1 and return float32 embeddings as-is.
        """
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe._fit_scaler")

    def _transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply the training-set scaler to new window embeddings.

        # TODO: validate fitted state and return ``(embeddings - mean) / std`` float32.
        """
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe._transform")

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
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe.region_averaged_bce")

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
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe.fit")

    def predict_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Return window importance score ``s_w^{(k)} = sigmoid(w_k^T h_{w, k} + b_k)``.

        # TODO: raise RuntimeError if not fitted.
        # TODO: handle M == 0 -> empty float64 array of shape ``(0,)``.
        # TODO: transform ``embeddings``, compute numerically stable sigmoid of
        #       ``X @ self.weight + self.bias``, and return float64 array of shape ``(M,)``.
        """
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe.predict_scores")

    def to_payload(self, layer: int) -> dict:
        """Serialize one fitted probe ``(w_k, b_k)`` and scaler for checkpointing.

        # TODO: return dict with layer, weight, bias, mean, std, embed_dim,
        #       standardize, lr, weight_decay, epochs, patience, seed, classes.
        """
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe.to_payload")

    @classmethod
    def from_payload(cls, payload: dict) -> "LinearEmbeddingProbe":
        """Restore a fitted ``LinearEmbeddingProbe`` from ``to_payload`` output.

        # TODO: reconstruct hyperparameters, scaler arrays, weight, and bias.
        """
        raise NotImplementedError("TODO: implement LinearEmbeddingProbe.from_payload")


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
    raise NotImplementedError("TODO: implement fit_layer_probes")


def score_layer_probes(
    probes: dict[int, LinearEmbeddingProbe],
    embeddings_by_layer: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Score test windows independently at each probed layer ``k``.

    # TODO: return ``{k: probe.predict_scores(embeddings_by_layer[k])}`` for each layer k.
    """
    raise NotImplementedError("TODO: implement score_layer_probes")

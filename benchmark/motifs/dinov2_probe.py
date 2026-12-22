"""Linear embedding probes trained on frozen DINOv2 window embeddings.

The probe math is the same as EVA. For each probed layer
``k in K_probe = {3, 6, 9, 12}``, fit
``p_w^{(k)} = sigmoid(w_k^T h_{w, k} + b_k)`` with region-averaged BCE
while the DINOv2 ViT-B/14 backbone stays frozen. Only the embedding source
changes.

``LinearEmbeddingProbe`` already lives in ``benchmark.motifs.eva_probe``.
DINOv2 ViT-B uses embedding width ``d = 768``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from benchmark.motifs.eva_probe import LinearEmbeddingProbe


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
    """Fit one independent linear probe per probed DINOv2 layer ``k``."""
    layers = sorted(
        int(k) for k in (probed_layers if probed_layers is not None else embeddings_by_layer.keys())
    )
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
    """Score test windows independently at each probed layer ``k``."""
    return {
        int(layer): probe.predict_scores(embeddings_by_layer[int(layer)])
        for layer, probe in probes.items()
    }
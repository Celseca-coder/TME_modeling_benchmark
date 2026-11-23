"""Cell-feature mask for a frozen supervised CytoCommunity model.

The model is already trained on the region label. This step does not read
``Y_r`` or ``y_w``. It learns one scalar ``φ_i`` per cell so that masking the
cell features still reproduces the region's probability ``p_r``:

    m_i = σ(φ_i)
    x'_i = m_i x_i
    p'_r = CytoCommunity(x', A)
    L' = BCE(p'_r, p_r) + λ Σ_i m_i

``p_r`` is detached. The window score is the mean of ``φ_i`` over cells in
that window. A larger value means the explainer kept the cell.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from benchmark.data.dataset import RegionData
from benchmark.features.window_grid import iter_windows
from benchmark.models.cytocommunity import SupervisedCytoCommunity


def explain_cells(
    model: SupervisedCytoCommunity,
    features: np.ndarray,
    adjacency: np.ndarray,
    lam: float = 1e-2,
    steps: int = 200,
    lr: float = 1e-1,
    seed: int = 0,
) -> np.ndarray:
    """Return ``φ`` of shape ``(N,)`` for one region."""
    n_cells = int(features.shape[0])
    if n_cells == 0:
        return np.empty((0,), dtype=np.float32)

    modules = model._modules()
    frozen = []
    for module in modules:
        module.eval()
        for param in module.parameters():
            frozen.append((param, param.requires_grad))
            param.requires_grad_(False)
            param.grad = None

    torch.manual_seed(seed)
    with torch.no_grad():
        target = model.region_probability(features, adjacency).detach()
    phi = torch.randn(n_cells, dtype=torch.float32, device=model.device) * 0.01
    phi.requires_grad_(True)
    optimizer = torch.optim.Adam([phi], lr=lr)
    try:
        for _step in range(steps):
            optimizer.zero_grad()
            probability = model.region_probability(features, adjacency, mask=torch.sigmoid(phi))
            loss = F.binary_cross_entropy(probability, target) + lam * torch.sigmoid(phi).sum()
            loss.backward()
            for module in modules:
                for param in module.parameters():
                    if param.grad is not None:
                        raise RuntimeError("Frozen CytoCommunity parameters received gradients.")
            optimizer.step()
    finally:
        for param, requires in frozen:
            param.requires_grad_(requires)
    return phi.detach().cpu().numpy().astype(np.float32)


def window_importance(region: RegionData, cell_phi: np.ndarray) -> pd.DataFrame:
    """One row per window. ``score`` is the mean cell mask parameter in the window."""
    phi = np.asarray(cell_phi, dtype=float)
    n_total = len(region.coordinates)
    if phi.shape != (n_total,):
        raise ValueError(f"cell_phi must have shape ({n_total},), got {phi.shape}.")
    rows: list[dict[str, object]] = []
    for window in iter_windows(region):
        mask = np.asarray(window.inside, dtype=bool)
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append({
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
            "score": float(phi[mask].mean()),
        })
    return pd.DataFrame(rows, columns=["window_id", "cx_um", "cy_um", "n_cells", "score"])

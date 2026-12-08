"""Cell leave-one-out on a frozen supervised CytoCommunity run.

Sections 1–4 already train ``p_r``. This step does not fit anything and does
not use the Hungarian map: ``p_r`` does not depend on TCN column order.

For each of the ``T`` runs, cache ``p_r^{(t)}``. Removing cell ``i`` deletes
row ``i`` of ``X`` and row and column ``i`` of ``A``. The kNN graph is not
rebuilt. ``s_i^LOO`` is the mean over runs of ``p_r^{(t)} - p_r,-i^{(t)}``.
The window score is the mean of those cell scores inside the same 100 µm grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from benchmark.data.dataset import RegionData
from benchmark.models.cytocommunity import SupervisedCytoCommunity


def _loo_batch_size(n_cells: int, device: torch.device, requested: int | None) -> int:
    if requested is not None:
        if int(requested) < 1:
            raise ValueError("batch_size must be positive")
        return min(int(requested), n_cells)
    width = n_cells - 1
    # Sliced A, A+I, normalized A, and the matmul workspace.
    bytes_per = width * width * 4 * 4
    budget = 256 * 1024 * 1024
    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        budget = max(64 * 1024 * 1024, int(free * 0.25))
    count = max(1, budget // max(bytes_per, 1))
    return min(count, n_cells)


def _kept_index(n_cells: int, drop: torch.Tensor) -> torch.Tensor:
    """Rows kept after deleting one cell per batch item. Shape ``(B, N-1)``."""
    pos = torch.arange(n_cells - 1, device=drop.device)
    return pos.unsqueeze(0) + (pos.unsqueeze(0) >= drop.unsqueeze(1)).to(dtype=pos.dtype)


def _accumulate_drops(
    model: SupervisedCytoCommunity,
    features: torch.Tensor,
    adjacency: torch.Tensor,
    base: torch.Tensor,
    total: torch.Tensor,
    drop: torch.Tensor,
) -> None:
    try:
        src = _kept_index(int(features.shape[0]), drop)
        held = model.region_probability_from_tensors(
            features[src],
            adjacency[src.unsqueeze(2), src.unsqueeze(1)],
        )
    except RuntimeError as exc:
        if drop.numel() == 1 or "out of memory" not in str(exc).lower():
            raise
        if features.device.type == "cuda":
            torch.cuda.empty_cache()
        mid = int(drop.numel() // 2)
        _accumulate_drops(model, features, adjacency, base, total, drop[:mid])
        _accumulate_drops(model, features, adjacency, base, total, drop[mid:])
        return
    total[drop] += base.double() - held.double()


def cell_loo(
    models: list[SupervisedCytoCommunity],
    features: np.ndarray,
    adjacency: np.ndarray,
    batch_size: int | None = None,
) -> np.ndarray:
    """Return ``s_i^LOO`` of shape ``(N,)``.

    Each run uploads ``X`` and ``A`` once. Dropped cells are sliced on device
    and forwarded in batches. Every graph still builds its own ``A + I``.
    Scores stay on device until the region is finished.

    # TODO: each model is one finished run. Freeze all fourteen parameters.
    # TODO: N == 0 returns shape (0,). N == 1 still has a defined drop.
    # TODO: cache p_r^{(t)} on the full graph.
    # TODO: for cell i, form X_{-i} and A_{-i} by deleting row i and row/column i.
    #       Do not recompute the kNN graph. Self-loops stay out of A; the GCN
    #       adds them itself.
    # TODO: forward the frozen 2-layer GCN, assignment MLP, pooled GCN, and
    #       region head to get p_r,-i^{(t)}.
    # TODO: s_i = (1/T) * sum_t (p_r^{(t)} - p_r,-i^{(t)}).
    """
    n_cells = int(len(features))
    if n_cells == 0 or not models:
        return np.zeros(n_cells, dtype=np.float32)
    runs = len(models)
    total = torch.zeros(n_cells, dtype=torch.float64, device=models[0].device)
    with torch.inference_mode():
        for model in models:
            for module in model._modules():
                module.eval()
            x = torch.as_tensor(features, dtype=torch.float32, device=model.device)
            a = torch.as_tensor(adjacency, dtype=torch.float32, device=model.device)
            base = model.region_probability_from_tensors(x, a)
            if n_cells == 1:
                total[0] += (base.double() - 0.5).to(total.device)
                continue
            step = _loo_batch_size(n_cells, x.device, batch_size)
            for start in range(0, n_cells, step):
                drop = torch.arange(start, min(start + step, n_cells), device=x.device)
                _accumulate_drops(model, x, a, base, total, drop)
    return (total / runs).to(dtype=torch.float32).cpu().numpy()


def window_loo(region: RegionData, cell_loo_score: np.ndarray) -> pd.DataFrame:
    """One row per non-empty window. ``score_loo`` is the mean of ``s_i^LOO``.

    # TODO: use benchmark.features.window_grid.iter_windows (100 μm, step 50 μm).
    # TODO: skip a window with no cells.
    # TODO: columns are window_id, cx_um, cy_um, n_cells, score_loo.
    """
    from benchmark.features.window_grid import iter_windows
    values = np.asarray(cell_loo_score, dtype=float)
    rows = []
    for window in iter_windows(region):
        chosen = np.asarray(window.inside, dtype=bool)
        count = int(chosen.sum())
        if count == 0:
            continue
        rows.append({
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
            "score_loo": float(values[chosen].mean()),
        })
    return pd.DataFrame(rows, columns=["window_id", "cx_um", "cy_um", "n_cells", "score_loo"])

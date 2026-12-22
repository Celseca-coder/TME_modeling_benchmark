"""Per-cell feature mask on a frozen cell-level SPACE-GM model.

``θ_GNN`` and the MLP stay frozen. Each cell has one scalar ``φ_i``.
The same ``m_i = σ(φ_i)`` is used in every 3-hop subgraph that contains cell ``i``.
Adjacency is not masked.

.. math::

    e_k &= \\mathrm{Embedding}(c_{k,0}) + \\mathrm{Linear}(c_{k,1:}) \\\\
    e'_k &= m_k e_k \\\\
    z'_k &= \\mathrm{GNN}_{θ,last}(E'_i, A_i)_k \\\\
    h'_i &= \\tfrac{1}{|V_i|}\\sum_{k \\in V_i} z'_k \\\\
    \\ell'_i &= \\mathrm{MLP}(h'_i) \\\\
    \\ell'_{bag} &= \\tfrac{1}{N}\\sum_i \\ell'_i \\\\
    p'_{bag} &= \\sigma(\\ell'_{bag}) \\\\
    L' &= \\mathrm{BCE}(p'_{bag}, p_{bag}) + \\lambda \\sum_i m_i

``p_bag`` is the unmasked region probability, detached. The window score is
the mean of ``m_i`` over cells in the window, not the mean of ``φ_i``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from benchmark.data.dataset import RegionData
from benchmark.models.space_gm_cell import SpaceGMCellModel

def _region_subgraphs(graph: dict) -> list[dict]:
    prepared = graph.get("_prepared_subgraphs")
    if prepared is not None:
        return prepared
    if "neighborhood_cache" in graph:
        from benchmark.features.space_gm_cell_graph import materialize_three_hop_subgraphs

        prepared = materialize_three_hop_subgraphs(graph, graph["neighborhood_cache"])
        graph["_prepared_subgraphs"] = prepared
        return prepared
    from benchmark.features.space_gm_cell_graph import three_hop_subgraph

    return [three_hop_subgraph(graph, center) for center in range(int(graph["x"].shape[0]))]


def _masked_prediction_gradient(
    model: SpaceGMCellModel,
    subgraphs: list[dict],
    weight: torch.Tensor,
    target: torch.Tensor,
    lam: float,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        predicted = model.region_probability(subgraphs, mask=weight)
        coefficient = (predicted - target) / len(subgraphs)

    gradient = torch.zeros_like(weight)
    for start in range(0, len(subgraphs), chunk_size):
        logits = model._batch_subgraph_logits(
            subgraphs[start:start + chunk_size],
            mask=weight,
        )
        gradient += torch.autograd.grad(logits.sum(), weight)[0]
    gradient.mul_(coefficient).add_(lam)
    return predicted, gradient


def explain_cells(
    model: SpaceGMCellModel,
    graph: dict,
    lam: float = 1e-2,
    steps: int = 200,
    lr: float = 1e-1,
    seed: int = 0,
) -> np.ndarray:
    """Return ``m`` of shape ``(N,)`` for one region.

    # TODO: N == 0 returns shape (0,).
    # TODO: p_bag = model.region_probability(subgraphs) with no mask, then detach it.
    # TODO: φ_i is a parameter, initialized near 0 so m_i starts near 1/2.
    #       One φ per cell. Subgraphs share it.
    # TODO: each step multiplies the embedding by m = sigmoid(φ). A_i is unchanged.
    #       p'_bag = sigmoid(mean of the masked subgraph logits).
    # TODO: loss is BCE(p'_bag, p_bag) + lam * sum(m_i). Optimize φ only.
    # TODO: assert θ_GNN and the MLP receive no gradient.
    # TODO: return m, not φ. The window score below averages m, not φ.
    """
    n_cells = int(graph["x"].shape[0])
    if n_cells == 0:
        return np.zeros(0, dtype=np.float32)
    subgraphs = _region_subgraphs(graph)
    frozen = [(param, param.requires_grad) for param in model.parameters()]
    for param, _flag in frozen:
        param.requires_grad_(False)
        param.grad = None
    model.eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        target = model.region_probability(subgraphs).detach()
    phi = (torch.randn(n_cells, device=model.device) * 0.01).requires_grad_(True)
    optimizer = torch.optim.Adam([phi], lr=lr)
    try:
        for _step in range(steps):
            optimizer.zero_grad()
            weight = torch.sigmoid(phi)
            _predicted, gradient = _masked_prediction_gradient(
                model,
                subgraphs,
                weight,
                target,
                lam,
            )
            weight.backward(gradient)
            for param, _flag in frozen:
                if param.grad is not None:
                    raise RuntimeError("Frozen SPACE-GM parameters received gradients.")
            optimizer.step()
    finally:
        for param, flag in frozen:
            param.requires_grad_(flag)
    return torch.sigmoid(phi).detach().cpu().numpy().astype(np.float32)


def leave_one_out_cells(model: SpaceGMCellModel, graph: dict) -> np.ndarray:
    """Return ``s_i^LOO = p_bag - p_bag,-i`` of shape ``(N,)``.

    # TODO: freeze θ_GNN and the MLP. Dropout off.
    # TODO: cache every subgraph logit ell_u and ell_bag = mean_u ell_u,
    #       p_bag = sigmoid(ell_bag).
    # TODO: N_sub(i) is the set of 3-hop subgraphs that contain cell i.
    #       For those subgraphs only, replace cell i's looked-up type embedding
    #       with the zero vector (m_i = 0, m_k = 1 otherwise). A_u stays fixed.
    # TODO: ell_bag,-i = ell_bag + (1/N) * sum_{u in N_sub(i)} (ell_u^{(-i)} - ell_u).
    #       p_bag,-i = sigmoid(ell_bag,-i). s_i = p_bag - p_bag,-i.
    # TODO: N == 0 returns shape (0,).
    """
    n_cells = int(graph["x"].shape[0])
    if n_cells == 0:
        return np.zeros(0, dtype=np.float32)
    subgraphs = _region_subgraphs(graph)
    model.eval()
    cached = []
    with torch.no_grad():
        for graph_i in subgraphs:
            features = torch.tensor(graph_i["C"], dtype=torch.float32, device=model.device)
            edges = torch.tensor(graph_i["edge_index"], dtype=torch.int64, device=model.device)
            cached.append(model.subgraph_logit(features, edges).detach())
        bag = torch.stack(cached).mean()
        probability = torch.sigmoid(bag)
        owners = [set(np.asarray(graph_i["global_index"]).tolist()) for graph_i in subgraphs]
        scores = np.empty(n_cells, dtype=np.float64)
        for cell in range(n_cells):
            replaced = []
            for index, graph_i in enumerate(subgraphs):
                if cell not in owners[index]:
                    replaced.append(cached[index])
                    continue
                mask = torch.ones(n_cells, device=model.device)
                mask[cell] = 0
                local = mask[torch.as_tensor(graph_i["global_index"], device=model.device)]
                features = torch.tensor(graph_i["C"], dtype=torch.float32, device=model.device)
                edges = torch.tensor(graph_i["edge_index"], dtype=torch.int64, device=model.device)
                replaced.append(model.subgraph_logit(features, edges, local))
            held = bag + torch.stack([new - old for new, old in zip(replaced, cached)]).sum() / n_cells
            scores[cell] = float((probability - torch.sigmoid(held)).detach().cpu())
    return scores.astype(np.float32)


def window_scores(
    region: RegionData,
    cell_mask: np.ndarray,
    cell_loo_score: np.ndarray | None = None,
) -> pd.DataFrame:
    """One row per non-empty window. ``score`` is the mean of ``m_i`` in the window.

    # TODO: use benchmark.features.window_grid.iter_windows (100 μm, step 50 μm).
    # TODO: C_w is the cells whose centroids fall in the window. Skip an empty window.
    # TODO: score = mean(m_i for i in C_w). Columns are window_id, cx_um, cy_um,
    #       n_cells, score.
    # TODO: score_loo = mean(s_i^LOO for i in C_w), from leave_one_out_cells.
    #       Skip a window with no cells. Do not replace score with score_loo.
    """
    from benchmark.features.window_grid import iter_windows
    values = np.asarray(cell_mask, dtype=float)
    loo = None if cell_loo_score is None else np.asarray(cell_loo_score, dtype=float)
    rows = []
    for window in iter_windows(region):
        chosen = np.asarray(window.inside, dtype=bool)
        count = int(chosen.sum())
        if count == 0:
            continue
        row = {
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
            "score": float(values[chosen].mean()),
        }
        if loo is not None:
            row["score_loo"] = float(loo[chosen].mean())
        rows.append(row)
    columns = ["window_id", "cx_um", "cy_um", "n_cells", "score"]
    if loo is not None:
        columns.append("score_loo")
    return pd.DataFrame(rows, columns=columns)


def cell_embeddings(model: SpaceGMCellModel, graph: dict) -> np.ndarray:
    """Return unmasked 3-hop subgraph GNN embeddings ``h_i``, shape ``(N, emb_dim)``."""
    n_cells = int(graph["x"].shape[0])
    if n_cells == 0:
        return np.zeros((0, int(model.emb_dim)), dtype=np.float32)
    subgraphs = _region_subgraphs(graph)
    model.eval()
    rows = []
    with torch.no_grad():
        for subgraph in subgraphs:
            if subgraph["C"].shape[0] == 0:
                rows.append(np.full(int(model.emb_dim), np.nan, dtype=np.float32))
                continue
            features = torch.tensor(subgraph["C"], dtype=torch.float32, device=model.device)
            edges = torch.tensor(subgraph["edge_index"], dtype=torch.int64, device=model.device)
            emb = model.subgraph_embedding(features, edges)
            rows.append(emb.detach().cpu().numpy().astype(np.float32, copy=False))
    return np.vstack(rows)


def window_embeddings(
    region: RegionData,
    cell_emb: np.ndarray,
    cell_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Average per-cell GNN embeddings (and optional attribution mask) onto 100 µm windows."""
    from benchmark.features.window_grid import iter_windows

    emb = np.asarray(cell_emb, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"cell_emb must be 2D, got shape {emb.shape}")
    width = int(emb.shape[1])
    mask_vals = None if cell_mask is None else np.asarray(cell_mask, dtype=np.float64)
    emb_cols = [f"emb_{j}" for j in range(width)]
    rows = []
    for window in iter_windows(region):
        chosen = np.asarray(window.inside, dtype=bool)
        count = int(chosen.sum())
        if count == 0:
            continue
        mean_emb = np.nanmean(emb[chosen], axis=0)
        row: dict[str, object] = {
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
        }
        if mask_vals is not None:
            row["attribution"] = float(np.nanmean(mask_vals[chosen]))
        for col, val in zip(emb_cols, mean_emb.tolist()):
            row[col] = float(val)
        rows.append(row)
    columns = ["window_id", "cx_um", "cy_um", "n_cells"]
    if mask_vals is not None:
        columns.append("attribution")
    columns.extend(emb_cols)
    return pd.DataFrame(rows, columns=columns)

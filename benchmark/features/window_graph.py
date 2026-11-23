"""Adjacency of the four-family windows inside one region.

Nodes are the windows already stored in the panel, ordered by ``window_id``.
Centers are ``cx_um`` and ``cy_um``. The grid is a 100 µm square with a 50 µm
step, so two distinct windows are neighbors when the Chebyshev distance
between their centers is at most 50 µm. Edges are undirected and stored in
both directions. There is no self-loop. A region with fewer than two windows
has an empty edge list.

The node features themselves stay in the panel. This module only builds ``A``.
"""
from __future__ import annotations

import numpy as np

# 100 µm windows, 50 µm step. A center is adjacent to the eight surrounding
# grid points, and the farthest of those (the diagonal) is exactly 50 µm.
DEFAULT_CHEBYSHEV_UM = 50.0


def window_edge_index(
    cx_um: np.ndarray,
    cy_um: np.ndarray,
    radius_um: float = DEFAULT_CHEBYSHEV_UM,
) -> np.ndarray:
    """Edge index of shape ``(2, E)`` for one region, in ``window_id`` order.

    # TODO: finite centers only; drop a window with a missing center from the graph
    #       or raise, but keep the node order identical to the feature rows.
    # TODO: connect i—j when max(|cx_i-cx_j|, |cy_i-cy_j|) <= radius_um and i != j.
    # TODO: write both directions. K < 2 returns shape (2, 0), dtype int64.
    """
    K=len(cx_um)
    if(K<2):
        return np.empty((2,0),dtype=np.int64)
    valid_mask=np.isfinite(cx_um)&np.isfinite(cy_um)
    valid_indices=np.where(valid_mask)[0]
    if len(valid_indices) < 2:
        return np.empty((2, 0), dtype=np.int64)
    cx_valid=cx_um[valid_indices]
    cy_valid=cy_um[valid_indices]
    # 利用广播机制计算切比雪夫矩阵(窗x和窗y在x/y方向上分别隔了多少)
    dx=np.abs(cx_valid[:,None]-cx_valid[None,:])
    dy=np.abs(cy_valid[:,None]-cy_valid[None,:])
    dist=np.maximum(dx,dy)
    # 距离小于等于 radius_um 且不包含自身 (i != j)，则加一条边
    adj_matrix = dist <= radius_um
    np.fill_diagonal(adj_matrix, False)
    row_local, col_local = np.nonzero(adj_matrix)

    # 将局部索引映射回原始的全局节点索引 (keep the node order identical)
    row_global = valid_indices[row_local]
    col_global = valid_indices[col_local]

    # TODO: write both directions. np.nonzero 在对称矩阵上自然会返回双向边
    return np.stack([row_global, col_global], axis=0).astype(np.int64)

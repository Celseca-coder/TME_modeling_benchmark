"""k-nearest-neighbor graph for one region.

Cells are nodes. An edge means Euclidean nearest neighbor in microns.
The MinCut loss uses the symmetrized adjacency ``A`` and its degree ``D``.
The GCN separately uses ``A + I``. Do not put the self-loops into ``A``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# TODO: confirm k. The spec leaves the neighbor count free.
# Traverse k=10 or k=20
DEFAULT_KNN = 5


def knn_adjacency(
    coordinates_um: np.ndarray,
    k: int = DEFAULT_KNN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, D)`` for one region.

    ``coordinates_um`` has shape ``(N, 2)`` and is already in microns
    (``benchmark.motifs.detect.coordinates_um``).

    # TODO: for each cell, connect the k nearest other cells. Exclude self.
    #       A_ij = 1 when j is among those neighbors. Then A = max(A, A.T).
    #       D is the diagonal degree, D_ii = sum_j A_ij, using this A and not A+I.
    # TODO: N < 2 or k < 1 returns an empty adjacency of shape (N, N) and D = 0.
    # TODO: keep the cell order identical to ``coordinates_um``.
    Return ``(A, D)`` for one region.

    Parameters
    ----------
    coordinates_um : np.ndarray
        Cell coordinates with shape (N, 2), in microns.
        Cell order must be preserved.
    k : int
        Number of nearest neighbors for each cell, excluding itself.

    Returns
    -------
    A : np.ndarray
        Symmetrized binary adjacency matrix, shape (N, N).
        A[i, j] = 1 if either cell i selects j or cell j selects i.
        No self-loops are included.
    D : np.ndarray
        Diagonal degree matrix, shape (N, N).
        D[i, i] = sum_j A[i, j].

    Notes
    -----
    If N < 2 or k < 1, returns empty adjacency and degree matrices.
    If k >= N, uses all other cells as neighbors.
    """
    # 便于计算欧氏距离
    coordinates_um=np.asarray(coordinates_um,dtype=np.float64)
    # x y坐标都要有
    if(coordinates_um.ndim != 2 or coordinates_um.shape[1] != 2):
        raise ValueError("coordinates_um must be a 2D array with shape (N, 2)")
    # 不能有INF或NaN
    if not np.all(np.isfinite(coordinates_um)):
        raise ValueError("coordinates_um contains NaN or infinite values")
    
    N = coordinates_um.shape[0]

    # Empty graph for invalid neighbor count or insufficient cells.
    # A: 邻接矩阵   D: 度矩阵
    A = np.zeros((N, N), dtype=np.float32)
    D = np.zeros((N, N), dtype=np.float32)

    # k和N数目都要足够
    if N < 2 or k < 1:
        return A, D

    k=min(k,N-1)
    tree=cKDTree(coordinates_um)

    distance,indices=tree.query(coordinates_um,k=k+1) # k+1 to include self
    # Handle the k=1 case where query returns 1D arrays.

    indices = np.atleast_2d(indices)
    if indices.shape[0] != N:
        indices = indices.T

    # Construct directed adjacency, excluding self-loops.
    for i in range(N):
        neighbors = indices[i]

        # Exclude the current cell explicitly.
        neighbors = neighbors[neighbors != i][:k]

        A[i, neighbors] = 1.0

    # Symmetrize adjacency: A = max(A, A.T).
    A = np.maximum(A, A.T)

    # Compute degree matrix from the symmetrized adjacency.
    degrees = A.sum(axis=1)
    D[np.diag_indices(N)] = degrees

    return A, D

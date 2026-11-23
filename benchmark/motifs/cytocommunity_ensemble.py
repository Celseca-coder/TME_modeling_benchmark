"""T independent CytoCommunity fits and a majority label per cell.

Default T is 20. Each run is a fresh model on the same region. Cluster ids
are an arbitrary permutation in every run, so the mode is taken only after
the communities have been matched.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.models.cytocommunity import CytoCommunityModel

DEFAULT_RUNS = 20

def community_mapping(reference: np.ndarray, other: np.ndarray) -> dict[int, int]:
    """Map community ids in ``other`` onto ids in ``reference``.

    The Hungarian step maximises the number of cells that carry the same id
    after the map. Ids that never co-occur are omitted; the caller decides
    what to do with them.
    """
    ref = np.asarray(reference, dtype=int).ravel()
    oth = np.asarray(other, dtype=int).ravel()
    if ref.shape != oth.shape:
        raise ValueError("reference and other must have the same shape.")
    if ref.size == 0:
        return {}
    ref_ids = np.unique(ref)
    oth_ids = np.unique(oth)
    contingency = np.zeros((len(ref_ids), len(oth_ids)), dtype=np.int64)
    for i, r_id in enumerate(ref_ids):
        r_mask = ref == r_id
        for j, o_id in enumerate(oth_ids):
            contingency[i, j] = np.count_nonzero(r_mask & (oth == o_id))
    row_ind, col_ind = linear_sum_assignment(-contingency)
    mapping: dict[int, int] = {}
    for r_idx, c_idx in zip(row_ind, col_ind):
        if contingency[r_idx, c_idx] > 0:
            mapping[int(oth_ids[c_idx])] = int(ref_ids[r_idx])
    return mapping


def align_soft(
    soft: np.ndarray,
    mapping: dict[int, int],
    n_communities: int,
) -> np.ndarray:
    """Reorder columns of ``S`` with ``mapping``. Unmatched columns stay zero."""
    aligned = np.zeros((soft.shape[0], n_communities), dtype=np.float32)
    for src, dst in mapping.items():
        src_i, dst_i = int(src), int(dst)
        if 0 <= src_i < soft.shape[1] and 0 <= dst_i < n_communities:
            aligned[:, dst_i] = soft[:, src_i]
    return aligned


# 使用细胞重合度，用匈牙利匹配找出对应关系，给不同轮次中不同社区对齐编号
def align_labels(reference: np.ndarray, other: np.ndarray, n_communities: int) -> np.ndarray:
    """Permute ``other`` so its community ids agree with ``reference``.

    # TODO: match communities by co-occurrence (Hungarian on the contingency
    #       table). Return the relabeled ``other``. Unmatched ids keep a new
    #       id instead of colliding with a reference community.
    # TODO: do this before the mode. A mode of raw argmax ids mixes different
    #       TCNs across runs.
    """
    ref = np.asarray(reference, dtype=int)
    oth = np.asarray(other, dtype=int)
    if ref.shape != oth.shape:
        raise ValueError("reference and other must have the same shape.")
    if ref.size == 0:
        return oth.copy()

    mapping = community_mapping(ref, oth)
    oth_ids = np.unique(oth)
    ref_ids = np.unique(ref)
    # 未匹配到的社区（或共现为 0 的社区）分配新的不冲突编号，避免撞车
    next_id = max(int(n_communities), int(ref_ids.max()) + 1)
    for o_id in oth_ids:
        o_int = int(o_id)
        if o_int not in mapping:
            mapping[o_int] = next_id
            next_id += 1

    relabeled = np.empty_like(oth)
    for o_int, new_int in mapping.items():
        relabeled[oth == o_int] = new_int
    return relabeled

# 对细胞归属进行投票
def ensemble_labels(
    features: np.ndarray,
    adjacency: np.ndarray,
    degree: np.ndarray,
    n_communities: int,
    n_runs: int = DEFAULT_RUNS,
    seed: int = 0,
    epochs: int = 200,
) -> np.ndarray:
    """y_i^final = Mode(y_i^(1), ..., y_i^(T)) after alignment.

    # TODO: run t uses seed + t and a new CytoCommunityModel.
    # TODO: fit on this region only, then hard_assignment.
    # TODO: align every run to run 0, then take the mode along the run axis.
    # TODO: N == 0 returns shape (0,).
    """
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1.")

    n_cells = int(features.shape[0])
    if n_cells == 0:
        return np.empty((0,), dtype=int)

    runs: list[np.ndarray] = []
    for t in range(n_runs):
        model = CytoCommunityModel(
            n_communities=n_communities,
            epochs=epochs,
            seed=seed + t,
        )
        model.fit(features, adjacency, degree)
        runs.append(model.hard_assignment(features, adjacency))

    # 以第 0 轮为基准对齐所有轮次
    reference = runs[0]
    aligned = np.empty((n_runs, n_cells), dtype=int)
    aligned[0] = reference
    for t in range(1, n_runs):
        aligned[t] = align_labels(reference, runs[t], n_communities)

    # 沿 run 轴取众数（多数投票）；平票时 np.argmax 默认取最小编号，行为确定
    final_labels = np.empty((n_cells,), dtype=int)
    for i in range(n_cells):
        final_labels[i] = int(np.argmax(np.bincount(aligned[:, i])))
    return final_labels

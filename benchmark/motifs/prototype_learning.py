"""Prototype learning, as its own section from ProtoMIL training.

ProtoMIL training stays in ``benchmark.models.protomil``. This module asks
whether a method's prototypes or communities recover the real motifs on one
dataset. Motifs are not pooled across cohorts.

Status
------
* Sample pool: mixed high-activation and stratified draw, with optional
  shared constituent-cell support mapping and unit-size reporting.
  # 构造连续得分矩阵的方式
* Prototype / community score loaders: out-of-fold ProtoMIL similarities
  :math:`h_{i,k}`, Space-GM / CytoCommunity soft community scores, and
  per-window SHAP cluster responsibilities.
* Real motif scores: the existing continuous ``score_used``. Not recomputed.
* Overlap matrix, best-in-K, region-block permutation, Spearman, heatmap.
* Crossing interpretation remains pending until size-aware cross-method
  comparison on shared cell support is finalized.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from benchmark.motifs.source_select import TASK_TYPE, selected_motifs_for

TARGET_POOL_SIZE = 500
HIGH_ACTIVATION_CAP = 100
N_PROTOTYPES = 5
TOP_FRACTION = 0.20
N_PERMUTATIONS = 1000
CAPTURE_ALPHA = 0.05
DEFAULT_SEED = 0
N_DENSITY_BINS = 3
# Two independent top-20% sets: E[|A∩B|] / E[|A∪B|] = f / (2 - f) = 1/9.
CHANCE_JACCARD = TOP_FRACTION / (2.0 - TOP_FRACTION)
CROSSING_STATUS = "pending_shared_support"


@dataclass(frozen=True)
class UnitDefinition:
    """How one method's pool was drawn. Recorded with the sampling seed."""

    method: str
    native_unit: str
    seed: int
    target_size: int = TARGET_POOL_SIZE
    high_activation_cap: int = HIGH_ACTIVATION_CAP
    top_fraction: float = TOP_FRACTION


@dataclass(frozen=True)
class UnitCellSupport:
    """Constituent-cell mapping and unit-size summary for one method's units."""

    unit_ids: np.ndarray
    cells_by_unit: dict[object, tuple[str, ...]]
    unit_sizes: np.ndarray
    unique_cells: tuple[str, ...]
    mean_unit_size: float
    median_unit_size: float
    min_unit_size: int
    max_unit_size: int


@dataclass(frozen=True)
class SamplePool:
    """Units kept for one method. ``origin`` is ``high_activation`` or ``stratified``."""

    unit_ids: np.ndarray
    origin: np.ndarray
    definition: UnitDefinition
    n_high_activation_raw: int
    n_eligible: int
    # 细胞映射表(membership)
    cell_support: UnitCellSupport | None = None


@dataclass(frozen=True)
class PrototypeLearningResult:
    """One trained model against the motifs of the same dataset."""

    overlap: np.ndarray
    best_match: np.ndarray
    best_prototype: np.ndarray
    p_value: np.ndarray
    q_value: np.ndarray
    captured: np.ndarray
    spearman: np.ndarray
    entropy: np.ndarray
    purity: np.ndarray
    mean_entropy: float
    mean_purity: float
    mean_entropy_spatial: float
    mean_purity_spatial: float
    shared_prototypes: dict[int, tuple[str, ...]]
    crossing_status: str = CROSSING_STATUS


def dataset_motifs(dataset: str) -> tuple[str, ...]:
    """Selected motifs of one dataset. This is the column count :math:`M`."""
    return selected_motifs_for(dataset)


def spatial_motif_mask(motif_ids) -> np.ndarray:
    """True for spatial motifs. Composition controls stay in the full column set."""
    mask = []
    for motif_id in motif_ids:
        kind = TASK_TYPE[str(motif_id)]
        mask.append(not str(kind).startswith("composition"))
    return np.asarray(mask, dtype=bool)


def _tie_keys(unit_ids) -> np.ndarray:
    """Smaller key wins a tie. Numeric ids keep their order; other ids use rank."""
    ids = np.asarray(unit_ids)
    if np.issubdtype(ids.dtype, np.number):
        return ids.astype(np.float64)
    return np.argsort(np.argsort(ids.astype(str), kind="mergesort"), kind="mergesort").astype(np.float64)


def top_fraction_mask(scores, fraction: float = TOP_FRACTION, unit_ids=None) -> np.ndarray:
    """Units at or above the within-pool top fraction.

    The kept set has size ``floor(fraction * N)``. Ties at the cut are broken by
    unit id, so two calls on the same pool share a set size. Non-finite scores
    are never selected.
    """
    values = np.asarray(scores, dtype=float)
    count = int(values.shape[0])
    if unit_ids is None:
        unit_ids = np.arange(count)
    keys = _tie_keys(unit_ids)
    if len(keys) != count:
        raise ValueError("unit_ids must match scores")
    keep = int(np.floor(float(fraction) * count))
    mask = np.zeros(count, dtype=bool)
    if keep <= 0:
        return mask
    usable = np.isfinite(values)
    if not usable.any():
        return mask
    rank_score = np.where(usable, values, -np.inf)
    order = np.lexsort((keys, -rank_score))
    chosen = order[:keep]
    mask[chosen[np.isfinite(values[chosen])]] = True
    return mask


def jaccard(left, right) -> float:
    """:math:`|A \\cap B| / |A \\cup B|`. Both empty returns 0, not 1."""
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = int(np.logical_or(left, right).sum())
    if union == 0:
        return 0.0
    return float(np.logical_and(left, right).sum() / union)


def overlap_matrix(
    prototype_scores,
    motif_scores,
    fraction: float = TOP_FRACTION,
    unit_ids=None,
) -> np.ndarray:
    """:math:`K \\times M` Jaccard matrix. Rows are learned prototypes.

    An entry near ``CHANCE_JACCARD`` (about 0.11 at the top 20%) matches two
    independent sets of that size. It is not read as capture. :math:`P_k` is
    the top fraction of prototype score :math:`k`; :math:`S_m` is the top
    fraction of real motif score :math:`m`.
    """
    proto = np.asarray(prototype_scores, dtype=float)
    motif = np.asarray(motif_scores, dtype=float)
    if proto.ndim != 2 or motif.ndim != 2 or proto.shape[0] != motif.shape[0]:
        raise ValueError("prototype_scores and motif_scores must be (N, K) and (N, M)")
    rows = proto.shape[1]
    cols = motif.shape[1]
    out = np.zeros((rows, cols), dtype=float)
    proto_sets = [top_fraction_mask(proto[:, k], fraction, unit_ids) for k in range(rows)]
    motif_sets = [top_fraction_mask(motif[:, m], fraction, unit_ids) for m in range(cols)]
    for k in range(rows):
        for m in range(cols):
            out[k, m] = jaccard(proto_sets[k], motif_sets[m])
    return out


def best_match(overlap) -> tuple[np.ndarray, np.ndarray]:
    """``BestMatch(m) = max_k O_{k,m}`` and the winning prototype index.

    A tie keeps the smallest prototype index.
    """
    grid = np.asarray(overlap, dtype=float)
    filled = np.where(np.isfinite(grid), grid, -np.inf)
    index = np.argmax(filled, axis=0)
    value = grid[index, np.arange(grid.shape[1])]
    return value.astype(float), index.astype(int)


def normalize_overlap(overlap) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalize :math:`O`. A prototype that matches nothing is invalid.

    No stabilizer is added. A positive epsilon would make the row sum to less
    than 1, and the entropy would no longer be Shannon entropy.
    """
    grid = np.asarray(overlap, dtype=float)
    total = np.nansum(grid, axis=1)
    valid = total > 0
    tilde = np.zeros_like(grid, dtype=float)
    tilde[valid] = grid[valid] / total[valid, None]
    return tilde, valid


def prototype_entropy(overlap) -> np.ndarray:
    """Normalized Shannon entropy of each prototype's overlap row.

    0 is monosemantic, 1 is spread evenly over :math:`M` motifs. The row is
    missing when the prototype matches no motif, and the whole vector is
    missing when :math:`M < 2` (TNBC). ``0 log 0`` is 0.
    """
    grid = np.asarray(overlap, dtype=float)
    out = np.full(grid.shape[0], np.nan)
    if grid.shape[1] < 2:
        return out
    tilde, valid = normalize_overlap(grid)
    logged = np.zeros_like(tilde)
    positive = tilde > 0
    logged[positive] = np.log(tilde[positive])
    entropy = -(tilde * logged).sum(axis=1) / np.log(grid.shape[1])
    out[valid] = entropy[valid]
    return out


def prototype_purity(overlap) -> np.ndarray:
    """Largest normalized overlap. A prototype that matches nothing has purity 0."""
    tilde, valid = normalize_overlap(overlap)
    out = np.zeros(tilde.shape[0], dtype=float)
    if valid.any():
        out[valid] = tilde[valid].max(axis=1)
    return out


def spearman_matrix(prototype_scores, motif_scores) -> np.ndarray:
    """Rank correlation on the whole pool. It does not replace the Jaccard matrix."""
    proto = np.asarray(prototype_scores, dtype=float)
    motif = np.asarray(motif_scores, dtype=float)
    if proto.shape[0] != motif.shape[0]:
        raise ValueError("prototype scores and motif scores need the same units")
    out = np.full((proto.shape[1], motif.shape[1]), np.nan)
    for k in range(proto.shape[1]):
        for m in range(motif.shape[1]):
            x = proto[:, k]
            y = motif[:, m]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 3 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
                continue
            out[k, m] = float(spearmanr(x[ok], y[ok])[0])
    return out


def benjamini_hochberg(p_values) -> np.ndarray:
    """Benjamini–Hochberg q-values, clipped to ``[0, 1]``. Non-finite p stays missing."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    values = p[ok]
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    q = ranked * values.size / np.arange(1, values.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    placed = np.empty(values.size, dtype=float)
    placed[order] = q
    out[np.flatnonzero(ok)] = placed
    return out

# 整个region打分
def exchange_region_blocks(scores, region_ids, rng: np.random.Generator) -> np.ndarray:
    """Permute region score blocks without replacement across regions.

    Motif scores stay on their own units. Units from the same region stay
    together in their existing row order as one block. Blocks are shuffled into
    a random region order, concatenated without replacement, and mapped back
    into the destination region slots:

    * When all regions have equal size, this is an exact one-to-one block
      exchange between regions.
    * When region sizes differ, every row still appears exactly once (no
      with-replacement duplication), preserving each column's marginal
      distribution and exact top-fraction threshold while keeping within-region
      contiguity intact.
    """
    values = np.asarray(scores, dtype=float)
    regions = pd.unique(np.asarray(region_ids))
    groups = [np.flatnonzero(np.asarray(region_ids) == region) for region in regions]
    if not groups:
        return values.copy()
    dest_order = np.concatenate(groups)
    perm = rng.permutation(len(groups))
    src_order = np.concatenate([groups[int(i)] for i in perm])
    out = np.empty_like(values)
    out[dest_order] = values[src_order]
    return out


def best_match_test(
    prototype_scores,
    motif_scores,
    region_ids,
    fraction: float = TOP_FRACTION,
    unit_ids=None,
    n_perm: int = N_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Region-block null for ``BestMatch``. Returns overlap, best, index, p, q.

    The null keeps every :math:`S_m` fixed, exchanges prototype-score blocks by
    region, and rebuilds the top-fraction sets. The maximum is taken inside
    each permutation because the reported statistic is itself a maximum.

    .. math::

        p_m = (1 + \\#\\{r : \\mathrm{BestMatch}^{(r)}(m) \\ge \\mathrm{BestMatch}(m)\\}) / (1 + R)

    Capture of motif :math:`m` means :math:`p_m < 0.05`. ``q`` is the
    Benjamini–Hochberg adjustment across the :math:`M` motifs of this dataset.
    """
    if int(n_perm) < 0:
        raise ValueError("n_perm must be non-negative")
    overlap = overlap_matrix(prototype_scores, motif_scores, fraction, unit_ids)
    observed, index = best_match(overlap)
    exceed = np.zeros(observed.shape[0], dtype=int)
    rng = np.random.default_rng(seed)
    for _ in range(int(n_perm)):
        shuffled = exchange_region_blocks(prototype_scores, region_ids, rng)
        null_best, _ = best_match(overlap_matrix(shuffled, motif_scores, fraction, unit_ids))
        exceed += null_best >= observed
    p_value = (1.0 + exceed) / (1.0 + int(n_perm))
    return overlap, observed, index, p_value, benjamini_hochberg(p_value)


def motifs_sharing_a_prototype(best_prototype, motif_ids) -> dict[int, tuple[str, ...]]:
    """Motifs whose best prototype index is the same. That shared index is the crossing."""
    grouped: dict[int, list[str]] = {}
    for motif_id, prototype in zip(motif_ids, np.asarray(best_prototype, dtype=int)):
        grouped.setdefault(int(prototype), []).append(str(motif_id))
    return {k: tuple(names) for k, names in grouped.items() if len(names) > 1}


def _nanmean(values) -> float:
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).any():
        return float("nan")
    return float(np.nanmean(arr))


def score_prototypes_against_motifs(
    prototype_scores,
    motif_scores,
    region_ids,
    motif_ids,
    unit_ids=None,
    fraction: float = TOP_FRACTION,
    n_perm: int = N_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    alpha: float = CAPTURE_ALPHA,
) -> PrototypeLearningResult:
    """Best-in-K capture, Spearman, and the pending crossing summary for one model.

    The on-target column is the motif that trained the model. Other columns are
    crossing. ``crossing_status`` stays pending: do not read entropy or purity
    as a polysemanticity result until units share a cell support.
    """
    overlap, best, index, p_value, q_value = best_match_test(
        prototype_scores,
        motif_scores,
        region_ids,
        fraction=fraction,
        unit_ids=unit_ids,
        n_perm=n_perm,
        seed=seed,
    )
    spatial = spatial_motif_mask(motif_ids)
    if spatial.shape[0] != overlap.shape[1]:
        raise ValueError("motif_ids must match the motif-score columns")
    entropy = prototype_entropy(overlap)
    purity = prototype_purity(overlap)
    spatial_overlap = overlap[:, spatial] if spatial.any() else np.zeros((overlap.shape[0], 0))
    spatial_entropy = prototype_entropy(spatial_overlap) if spatial_overlap.shape[1] else np.full(overlap.shape[0], np.nan)
    spatial_purity = prototype_purity(spatial_overlap) if spatial_overlap.shape[1] else np.full(overlap.shape[0], np.nan)
    return PrototypeLearningResult(
        overlap=overlap,
        best_match=best,
        best_prototype=index,
        p_value=p_value,
        q_value=q_value,
        captured=p_value < float(alpha),
        spearman=spearman_matrix(prototype_scores, motif_scores),
        entropy=entropy,
        purity=purity,
        mean_entropy=_nanmean(entropy),
        mean_purity=_nanmean(purity),
        mean_entropy_spatial=_nanmean(spatial_entropy),
        mean_purity_spatial=_nanmean(spatial_purity),
        shared_prototypes=motifs_sharing_a_prototype(index, motif_ids),
    )


def save_overlap_heatmap(overlap, motif_ids, path, prototype_ids=None) -> str:
    """Draw :math:`O` as a :math:`K \\times M` heatmap. Rows keep the learned index.

    A diagonal shows up only when each motif's best prototype is a different
    row. Several motifs selecting the same prototype is a crossing result.
    Display does not sort rows to force a diagonal.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.asarray(overlap, dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * max(grid.shape[1], 1) + 2, 0.6 * max(grid.shape[0], 1) + 2))
    image = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(grid.shape[1]))
    ax.set_xticklabels(list(motif_ids), rotation=45, ha="right")
    if prototype_ids is None:
        prototype_ids = [str(k) for k in range(grid.shape[0])]
    ax.set_yticks(np.arange(grid.shape[0]))
    ax.set_yticklabels(list(prototype_ids))
    ax.set_xlabel("real motif")
    ax.set_ylabel("learned prototype")
    ax.set_title(f"Jaccard overlap (chance ≈ {CHANCE_JACCARD:.2f})")
    for k in range(grid.shape[0]):
        for m in range(grid.shape[1]):
            ax.text(m, k, f"{grid[k, m]:.2f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    dest = str(path)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def _density_bins(density, n_bins: int) -> np.ndarray:
    """Equal-count bins of finite density. Missing density is its own bin, ``-1``."""
    values = np.asarray(density, dtype=float)
    bins = np.full(values.shape[0], -1, dtype=int)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0 or int(n_bins) < 1:
        return bins
    order = np.argsort(values[finite], kind="mergesort")
    ranks = np.empty(finite.size, dtype=int)
    ranks[order] = np.arange(finite.size)
    width = finite.size / float(n_bins)
    binned = np.minimum((ranks / width).astype(int), int(n_bins) - 1)
    bins[finite] = binned
    return bins


def _even_allocation(sizes: dict, n_draw: int) -> dict:
    """Spread ``n_draw`` across strata without exceeding a stratum's size."""
    alloc = {key: 0 for key in sizes}
    left = int(n_draw)
    open_keys = [key for key, size in sizes.items() if size > 0]
    while left > 0 and open_keys:
        room = {key: sizes[key] - alloc[key] for key in open_keys}
        open_keys = [key for key in open_keys if room[key] > 0]
        if not open_keys:
            break
        share = max(left // len(open_keys), 1)
        for key in open_keys:
            give = min(share, room[key], left)
            alloc[key] += give
            left -= give
            if left == 0:
                break
    return alloc


def stratified_unit_ids(
    unit_ids,
    region_ids,
    density,
    n_draw: int,
    seed: int,
    eligible=None,
    n_bins: int = N_DENSITY_BINS,
) -> np.ndarray:
    """Fill remaining pool slots, stratified by region and cell-density bin.

    Fewer eligible units than ``n_draw`` returns every eligible unit. The seed
    only chooses which units leave a stratum; stratum sizes are deterministic.
    """
    ids = np.asarray(unit_ids)
    regions = np.asarray(region_ids)
    if ids.shape[0] != regions.shape[0] or ids.shape[0] != np.asarray(density).shape[0]:
        raise ValueError("unit_ids, region_ids, and density must have the same length")
    if eligible is None:
        mask = np.ones(ids.shape[0], dtype=bool)
    else:
        mask = np.asarray(eligible, dtype=bool)
    available = np.flatnonzero(mask)
    if int(n_draw) <= 0 or available.size == 0:
        return ids[:0]
    if available.size <= int(n_draw):
        return ids[available]
    bins = _density_bins(density, n_bins)
    groups: dict[tuple, list[int]] = {}
    for row in available.tolist():
        groups.setdefault((regions[row], int(bins[row])), []).append(row)
    strata = sorted(groups, key=lambda key: (str(key[0]), key[1]))
    alloc = _even_allocation({key: len(groups[key]) for key in strata}, int(n_draw))
    rng = np.random.default_rng(int(seed))
    chosen = []
    for key in strata:
        take = alloc[key]
        if take <= 0:
            continue
        pool = np.asarray(groups[key])
        chosen.extend(rng.choice(pool, size=take, replace=False).tolist())
    return ids[np.asarray(chosen, dtype=int)]


def high_activation_ids(activation, unit_ids, eligible, cap: int = HIGH_ACTIVATION_CAP):
    """Round-robin the per-prototype rankings, then drop duplicate units.

    For each prototype, eligible units are ranked by that prototype's
    activation. The walk takes the next-best unit of prototype 0, then of
    prototype 1, and so on. ``cap`` counts candidates before deduplication, so
    a unit that ranks first for several prototypes uses more than one slot and
    is kept once. Returns ``(unique_ids, n_raw)``.
    """
    scores = np.asarray(activation, dtype=float)
    ids = np.asarray(unit_ids)
    ok = np.asarray(eligible, dtype=bool)
    if scores.ndim != 2 or scores.shape[0] != ids.shape[0] or ok.shape[0] != ids.shape[0]:
        raise ValueError("activation must be (N, K) and match unit_ids and eligible")
    keys = _tie_keys(ids)
    rankings = []
    for k in range(scores.shape[1]):
        rank_score = np.where(ok & np.isfinite(scores[:, k]), scores[:, k], -np.inf)
        order = np.lexsort((keys, -rank_score))
        rankings.append([int(i) for i in order if ok[i] and np.isfinite(scores[i, k])])
    raw: list = []
    depth = 0
    budget = int(cap)
    while len(raw) < budget:
        progressed = False
        for ranking in rankings:
            if depth >= len(ranking):
                continue
            raw.append(ids[ranking[depth]])
            progressed = True
            if len(raw) >= budget:
                break
        if not progressed:
            break
        depth += 1
    unique = []
    seen = set()
    for unit_id in raw:
        key = unit_id.item() if isinstance(unit_id, np.generic) else unit_id
        if key in seen:
            continue
        seen.add(key)
        unique.append(unit_id)
    return np.asarray(unique), len(raw)


def construct_sample_pool(
    unit_ids,
    activation,
    eligible,
    region_ids,
    density,
    *,
    method: str,
    native_unit: str,
    target_size: int = TARGET_POOL_SIZE,
    high_activation_cap: int = HIGH_ACTIVATION_CAP,
    seed: int = DEFAULT_SEED,
    n_density_bins: int = N_DENSITY_BINS,
    membership=None,
) -> SamplePool:
    """Build one method's pool: high activation first, stratified random after.

    The native unit depends on the method (a ProtoMIL window, a Space-GM node
    or community). If fewer than ``target_size`` eligible units exist, the pool
    is all of them. The seed and the unit definition are stored on the pool.

    When ``membership`` is supplied, ``map_units_to_cells`` is called on the
    kept pool units and attached as ``pool.cell_support`` so unit sizes are
    recorded on the shared constituent-cell support.
    """
    ids = np.asarray(unit_ids)
    ok = np.asarray(eligible, dtype=bool)
    '''
    ids: 采样单元编号
    ok: 每个单元能否被采样
    单元编号有多少个，合格标记就必须放多少个
    '''
    if ids.shape[0] != ok.shape[0]:
        raise ValueError("eligible must match unit_ids")
    '''
    最多选100个high activate target
    '''
    high, n_raw = high_activation_ids(activation, ids, ok, cap=high_activation_cap)
    if high.shape[0] > int(target_size):
        high = high[: int(target_size)]
    high_keys = set(high.tolist())
    # 没被高激活采样且有资格的剩余采样单元
    still = np.asarray([unit not in high_keys and flag for unit, flag in zip(ids.tolist(), ok.tolist())], dtype=bool)
    # 还需要采多少个单元才能到样本大小
    need = int(target_size) - int(high.shape[0])
    extra = stratified_unit_ids(
        ids,
        region_ids,
        density,
        need,
        seed,
        eligible=still,
        n_bins=n_density_bins,
    )
    kept = np.concatenate([high, extra]) if extra.size else high
    origin = np.array(
        ["high_activation"] * int(high.shape[0]) + ["stratified"] * int(extra.shape[0]),
        dtype=object,
    )
    cell_support = map_units_to_cells(kept, membership) if membership is not None else None
    return SamplePool(
        unit_ids=kept,
        origin=origin,
        definition=UnitDefinition(
            method=str(method),
            native_unit=str(native_unit),
            seed=int(seed),
            target_size=int(target_size),
            high_activation_cap=int(high_activation_cap),
        ),
        n_high_activation_raw=int(n_raw),
        n_eligible=int(ok.sum()),
        cell_support=cell_support,
    )


def motif_scores_from_table(table: pd.DataFrame, motif_ids, unit_ids, score_column: str = "score_used") -> np.ndarray:
    """Align the existing motif ``score_used`` onto a pool. Does not rescore motifs.

    A long table has ``motif_id`` and ``score_used``. A wide table has
    ``<motif>_score_used``. Unit identity is ``unit_id``, or
    ``region_id::window_id`` when that pair is present.
    """
    motifs = [str(motif_id) for motif_id in motif_ids]
    units = np.asarray(unit_ids).astype(str)
    frame = table.copy()
    if "unit_id" not in frame.columns:
        if not {"region_id", "window_id"} <= set(frame.columns):
            raise ValueError("motif table needs unit_id or region_id and window_id")
        frame["unit_id"] = frame["region_id"].astype(str) + "::" + frame["window_id"].astype(str)
    frame["unit_id"] = frame["unit_id"].astype(str)
    out = np.full((units.shape[0], len(motifs)), np.nan)
    if "motif_id" in frame.columns:
        if score_column not in frame.columns:
            raise KeyError(score_column)
        for j, motif_id in enumerate(motifs):
            part = frame[frame["motif_id"].astype(str) == motif_id]
            lookup = dict(zip(part["unit_id"], pd.to_numeric(part[score_column], errors="coerce")))
            out[:, j] = [lookup.get(unit, np.nan) for unit in units]
        return out
    for j, motif_id in enumerate(motifs):
        column = f"{motif_id}_{score_column}"
        if column not in frame.columns and len(motifs) == 1 and score_column in frame.columns:
            column = score_column
        if column not in frame.columns:
            raise KeyError(column)
        lookup = dict(zip(frame["unit_id"], pd.to_numeric(frame[column], errors="coerce")))
        out[:, j] = [lookup.get(unit, np.nan) for unit in units]
    return out


_META_COLUMNS = frozenset({
    "unit_id",
    "region_id",
    "window_id",
    "patient_id",
    "row_id",
    "motif_id",
    "fold",
    "cx_um",
    "cy_um",
    "n_cells",
    "y_w",
    "Y_r",
    "score_used",
    "predicted_window_label",
    "dataset",
    "cell_id",
})
_FOLD_FILE_RE = re.compile(r"^fold(\d+)\.pt$")
_SOFT_PROB_RE = re.compile(r"^(q|prop)_(\d+)$")


def _unit_key(value):
    return value.item() if isinstance(value, np.generic) else value


def _frame_unit_ids(frame: pd.DataFrame) -> pd.Series:
    if "unit_id" in frame.columns:
        return frame["unit_id"].astype(str)
    if {"region_id", "window_id"} <= set(frame.columns):
        return frame["region_id"].astype(str) + "::" + frame["window_id"].astype(str)
    raise ValueError("DataFrame needs unit_id or both region_id and window_id")


def _align_frame_to_units(frame: pd.DataFrame, columns: list[str], unit_ids) -> np.ndarray:
    units = np.asarray(unit_ids).astype(str)
    indexed = frame.copy()
    indexed["_unit_id"] = _frame_unit_ids(indexed)
    indexed = indexed.drop_duplicates("_unit_id").set_index("_unit_id")
    aligned = indexed.reindex(units)[columns]
    return aligned.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def _soft_probability_columns(frame: pd.DataFrame) -> list[str]:
    matched: list[tuple[str, int, str]] = []
    for col in frame.columns:
        hit = _SOFT_PROB_RE.match(str(col))
        if hit is not None:
            matched.append((hit.group(1), int(hit.group(2)), str(col)))
    if not matched:
        return []
    prefixes = {prefix for prefix, _, _ in matched}
    chosen_prefix = "q" if "q" in prefixes else "prop"
    cols = [(idx, name) for prefix, idx, name in matched if prefix == chosen_prefix]
    cols.sort(key=lambda item: item[0])
    return [name for _, name in cols]


def _numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    cols = [
        str(col)
        for col in frame.columns
        if str(col) not in _META_COLUMNS and pd.api.types.is_numeric_dtype(frame[col])
    ]
    if not cols:
        raise ValueError("DataFrame has no numeric feature/attribution columns")
    return cols


def map_units_to_cells(unit_ids, membership) -> UnitCellSupport:
    """Map each native unit onto its constituent cells and report unit size.

    ``membership`` can be either:

    * a ``Mapping`` from unit id (native type or ``str``) to an iterable of
      constituent cell ids, or
    * a ``pd.DataFrame`` with ``cell_id`` and either ``unit_id`` or
      ``(region_id, window_id)`` (joined as ``region_id::window_id``).

    Duplicate cell ids within a unit are removed while preserving order. Units
    missing from ``membership`` receive an empty cell tuple (size 0).
    """
    ids = np.asarray(unit_ids)
    if isinstance(membership, pd.DataFrame):
        if "cell_id" not in membership.columns:
            raise ValueError("membership DataFrame must contain a 'cell_id' column")
        unit_series = _frame_unit_ids(membership)
        lookup: dict[object, list[str]] = {}
        for uid, cid in zip(unit_series.tolist(), membership["cell_id"].astype(str).tolist()):
            lookup.setdefault(uid, []).append(cid)
    elif isinstance(membership, Mapping):
        lookup = membership
    else:
        raise TypeError(
            "membership must be a Mapping or DataFrame, "
            f"got {type(membership).__name__}"
        )

    cells_by_unit: dict[object, tuple[str, ...]] = {}
    sizes = np.zeros(ids.shape[0], dtype=int)
    seen_global: dict[str, None] = {}
    for i, raw_id in enumerate(ids):
        key = _unit_key(raw_id)
        # lookup:统一格式后的查询词典
        if key in lookup:
            raw_cells = lookup[key]
        elif str(key) in lookup:
            raw_cells = lookup[str(key)]
        else:
            raw_cells = ()
        if isinstance(raw_cells, (str, bytes)):
            raw_cells = (raw_cells,)
        deduped = tuple(dict.fromkeys(str(cell) for cell in raw_cells))
        cells_by_unit[key] = deduped
        sizes[i] = len(deduped)
        for cell in deduped:
            seen_global.setdefault(cell, None)

    if sizes.size == 0:
        mean_size = float("nan")
        median_size = float("nan")
        min_size = 0
        max_size = 0
    else:
        mean_size = float(np.mean(sizes))
        median_size = float(np.median(sizes))
        min_size = int(np.min(sizes))
        max_size = int(np.max(sizes))

    return UnitCellSupport(
        unit_ids=ids,
        cells_by_unit=cells_by_unit,
        unit_sizes=sizes,
        unique_cells=tuple(seen_global.keys()),
        mean_unit_size=mean_size,
        median_unit_size=median_size,
        min_unit_size=min_size,
        max_unit_size=max_size,
    )

# 把一个region中的窗口映射到其包含的细胞
def window_cell_membership(region_id: str, region) -> dict[str, tuple[str, ...]]:
    """Build ``region_id::window_id -> tuple[region_id::cell_id, ...]`` on the 100 µm grid."""
    from benchmark.features.window_grid import iter_windows

    rid = str(region_id)
    cell_ids = np.asarray(
        [f"{rid}::{cid}" for cid in region.coordinates.index.astype(str)],
        dtype=object,
    )
    out: dict[str, tuple[str, ...]] = {}
    for window in iter_windows(region):
        mask = np.asarray(window.inside, dtype=bool)
        out[f"{rid}::{int(window.window_id)}"] = tuple(cell_ids[mask].tolist())
    return out

# 多个unit覆盖同一个cell时，将cell对unit分数取平均
def project_unit_scores_to_cells(
    unit_ids,
    scores,
    support: UnitCellSupport,
    cell_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project unit-level scores onto shared constituent cells by mean over covering units.

    Supports 1D ``(N_units,)`` or 2D ``(N_units, K)`` score arrays and returns
    ``(cell_ids_array, projected_scores)`` with matching trailing dimensions.
    Cells covered by no finite unit score receive ``NaN``.
    """
    units = np.asarray(unit_ids)
    values = np.asarray(scores, dtype=np.float64)
    if values.shape[0] != units.shape[0]:
        raise ValueError("scores must match unit_ids length")
    was_1d = values.ndim == 1
    grid = values[:, None] if was_1d else values
    if grid.ndim != 2:
        raise ValueError("scores must be 1D or 2D")

    target_cells = support.unique_cells if cell_ids is None else tuple(str(c) for c in cell_ids)
    cell_index = {cid: idx for idx, cid in enumerate(target_cells)}
    n_cells = len(target_cells)
    n_cols = grid.shape[1]
    sums = np.zeros((n_cells, n_cols), dtype=np.float64)
    counts = np.zeros((n_cells, n_cols), dtype=np.int64)

    for row_idx, raw_id in enumerate(units):
        key = _unit_key(raw_id)
        members = support.cells_by_unit.get(key)
        if members is None:
            members = support.cells_by_unit.get(str(key), ())
        if not members:
            continue
        row = grid[row_idx]
        finite = np.isfinite(row)
        if not finite.any():
            continue
        for cid in members:
            pos = cell_index.get(cid)
            if pos is None:
                continue
            sums[pos, finite] += row[finite]
            counts[pos, finite] += 1

    projected = np.full((n_cells, n_cols), np.nan, dtype=np.float64)
    valid = counts > 0
    projected[valid] = sums[valid] / counts[valid]
    cell_array = np.asarray(target_cells, dtype=object)
    return cell_array, projected[:, 0] if was_1d else projected


def _load_torch_payload(path: Path) -> dict:
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint payload in {path}")
    return payload


def _resolve_protomil_folds(
    windows: pd.DataFrame,
    payloads: Mapping[int, dict],
    region_to_fold: Mapping[str, int] | None,
    y_r: pd.Series | None,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Resolve strictly out-of-fold checkpoint index for each window row."""
    if "fold" in windows.columns:
        return pd.to_numeric(windows["fold"], errors="coerce").to_numpy(dtype=np.float64)

    if "region_id" not in windows.columns:
        raise ValueError(
            "windows needs a 'fold' column or 'region_id' to assign out-of-fold checkpoints"
        )
    regions = windows["region_id"].astype(str)

    if region_to_fold is not None:
        mapping = {str(k): int(v) for k, v in region_to_fold.items()}
        return regions.map(mapping).to_numpy(dtype=np.float64)

    ckpt_map: dict[str, int] = {}
    for fold_idx, payload in payloads.items():
        for rid in payload.get("val_regions", ()):
            ckpt_map[str(rid)] = int(fold_idx)
    if ckpt_map:
        return regions.map(ckpt_map).to_numpy(dtype=np.float64)

    if y_r is None and "Y_r" in windows.columns:
        y_series = pd.to_numeric(
            windows.drop_duplicates("region_id").set_index(windows.drop_duplicates("region_id")["region_id"].astype(str))["Y_r"],
            errors="coerce",
        )
    else:
        y_series = y_r

    if y_series is not None and "patient_id" in windows.columns:
        from benchmark.validation.splits import safe_patient_kfold

        y_indexed = pd.Series(y_series).copy()
        y_indexed.index = y_indexed.index.astype(str)
        meta = (
            windows[["region_id", "patient_id"]]
            .dropna(subset=["patient_id"])
            .drop_duplicates("region_id")
            .copy()
        )
        meta["region_id"] = meta["region_id"].astype(str)
        y_aligned = pd.to_numeric(y_indexed.reindex(meta["region_id"]), errors="coerce")
        meta = meta.loc[y_aligned.isin([0.0, 1.0]).to_numpy()].copy()
        meta["Y_r"] = y_aligned.loc[meta["region_id"]].to_numpy(dtype=float)
        folds = safe_patient_kfold(meta, int(n_splits), "patient_id", stratify_col="Y_r", seed=int(seed))
        rebuilt: dict[str, int] = {}
        for fold_idx, (_tr_regs, va_regs) in enumerate(folds):
            for rid in va_regs:
                rebuilt[str(rid)] = int(fold_idx)
        return regions.map(rebuilt).to_numpy(dtype=np.float64)

    raise ValueError(
        "Cannot assign out-of-fold ProtoMIL checkpoints: supply a 'fold' column, "
        "region_to_fold, checkpoint 'val_regions', or y_r with 'patient_id'."
    )


def load_protomil_similarities(
    checkpoint_dir: str | Path,
    windows: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    families: tuple[str, ...] | None = None,
    region_to_fold: Mapping[str, int] | None = None,
    y_r: pd.Series | None = None,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
    positive_only: bool = True,
) -> np.ndarray:
    """Out-of-fold positive-class similarities :math:`h_{i,k}` from ProtoMIL fold checkpoints.

    Fold :math:`f` scores only windows it did not train on. The score is
    :math:`h_{i,k} = \\max_z g(z, p_k)` for :math:`k` in the positive block
    :math:`P^1` (``N_PROTOTYPES`` columns when ``positive_only=True``). It is
    not the shared attention weight :math:`a_i`, and it is not the scalar
    logit-gap score :math:`s_i`.
    """
    from benchmark.models.protomil import ProtoMILModel
    from benchmark.motifs.window_extractor_eval import feature_columns

    ckpt_root = Path(checkpoint_dir)
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"ProtoMIL checkpoint directory not found: {ckpt_root}")

    payloads: dict[int, dict] = {}
    for path in sorted(ckpt_root.glob("fold*.pt")):
        match = _FOLD_FILE_RE.match(path.name)
        if match is None:
            continue
        payload = _load_torch_payload(path)
        if payload.get("kind") != "protomil":
            raise ValueError(f"Expected kind='protomil' in {path}, got {payload.get('kind')!r}")
        payloads[int(match.group(1))] = payload
    if not payloads:
        raise FileNotFoundError(f"No ProtoMIL fold*.pt checkpoints found in {ckpt_root}")

    models = {fold_idx: ProtoMILModel.from_payload(payload) for fold_idx, payload in payloads.items()}
    sample_model = next(iter(models.values()))
    width = sample_model._net.n_proto if positive_only else 2 * sample_model._net.n_proto
    if len(windows) == 0:
        return np.zeros((0, width), dtype=np.float64)

    if feature_cols is not None:
        cols = [str(c) for c in feature_cols]
    else:
        sample_payload = next(iter(payloads.values()))
        saved_cols = sample_payload.get("feature_cols") or sample_payload.get("columns")
        if saved_cols is not None:
            cols = [str(c) for c in saved_cols]
        else:
            cleaned = windows.drop(columns=[c for c in ("fold", "Y_r", "unit_id") if c in windows.columns])
            cols = feature_columns(cleaned, families=families)

    fold_assignments = _resolve_protomil_folds(
        windows,
        payloads,
        region_to_fold=region_to_fold,
        y_r=y_r,
        n_splits=n_splits,
        seed=seed,
    )
    out = np.full((len(windows), width), np.nan, dtype=np.float64)
    has_region = "region_id" in windows.columns
    has_window = "window_id" in windows.columns

    for fold_idx, model in sorted(models.items()):
        positions = np.flatnonzero(fold_assignments == float(fold_idx))
        if positions.size == 0:
            continue
        if len(cols) != model._input_dim:
            raise ValueError(
                f"Fold {fold_idx} ProtoMIL expects {model._input_dim} features, got {len(cols)}"
            )
        if has_region:
            sub = windows.iloc[positions]
            for _, group_pos in sub.groupby(sub["region_id"].astype(str), sort=False).indices.items():
                orig_pos = positions[group_pos]
                if has_window:
                    order = np.argsort(
                        pd.to_numeric(windows.iloc[orig_pos]["window_id"], errors="coerce").to_numpy(),
                        kind="mergesort",
                    )
                    orig_pos = orig_pos[order]
                bag = windows.iloc[orig_pos][cols].to_numpy(dtype=np.float32)
                out[orig_pos] = model.prototype_similarities(bag, positive_only=positive_only)
        else:
            bag = windows.iloc[positions][cols].to_numpy(dtype=np.float32)
            out[positions] = model.prototype_similarities(bag, positive_only=positive_only)
    return out


def _standardize_matrix(values: np.ndarray, fit_rows: np.ndarray, standardize: bool) -> np.ndarray:
    if not standardize:
        return values.astype(np.float64, copy=False)
    ref = values[fit_rows]
    mean = ref.mean(axis=0)
    std = ref.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (values - mean[None, :]) / std[None, :]


def _distance_to_soft_scores(
    scaled: np.ndarray,
    centroids: np.ndarray,
    temperature: float | None = None,
) -> np.ndarray:
    """Convert Euclidean distances to centroids into smooth row-normalized soft scores."""
    diff = scaled[:, None, :] - centroids[None, :, :]
    sq_dist = np.sum(diff * diff, axis=-1)
    if temperature is None:
        positive = sq_dist[sq_dist > 0]
        tau = float(np.median(positive)) if positive.size else 1.0
    else:
        tau = float(temperature)
    if tau <= 0:
        raise ValueError("temperature must be positive")
    logits = -sq_dist / tau
    logits = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    denom = np.sum(weights, axis=1, keepdims=True)
    return weights / np.where(denom > 0, denom, 1.0)

# 寻找簇中心(用于Space-GM的embedding)
def _soft_kmeans_scores(
    values: np.ndarray,
    n_clusters: int,
    fit_rows: np.ndarray,
    *,
    seed: int,
    standardize: bool = True,
    temperature: float | None = None,
) -> np.ndarray:
    finite = np.isfinite(values).all(axis=1)
    fit_mask = finite & fit_rows
    n_rows = values.shape[0]
    k_target = int(n_clusters)
    if k_target < 1:
        raise ValueError("n_clusters must be positive")
    if n_rows == 0:
        return np.zeros((0, k_target), dtype=np.float64)
    if not fit_mask.any():
        return np.full((n_rows, k_target), np.nan, dtype=np.float64)

    scaled = np.full_like(values, np.nan, dtype=np.float64)
    scaled[finite] = _standardize_matrix(values[finite], fit_mask[finite], standardize)
    fit_x = scaled[fit_mask]
    unique_fit = np.unique(fit_x, axis=0)
    k_eff = min(k_target, int(unique_fit.shape[0]))
    out = np.full((n_rows, k_eff), np.nan, dtype=np.float64)
    if k_eff == 1:
        out[finite, 0] = 1.0
        return out
    km = KMeans(n_clusters=k_eff, random_state=int(seed), n_init=10)
    km.fit(fit_x)
    out[finite] = _distance_to_soft_scores(scaled[finite], km.cluster_centers_, temperature=temperature)
    return out

# 拟合对角线协方差的高斯混合模型(用于SHAP的特征重要性)
def _soft_gmm_scores(
    values: np.ndarray,
    n_clusters: int,
    fit_rows: np.ndarray,
    *,
    seed: int,
    standardize: bool = True,
) -> np.ndarray:
    finite = np.isfinite(values).all(axis=1)
    fit_mask = finite & fit_rows
    n_rows = values.shape[0]
    k_target = int(n_clusters)
    if k_target < 1:
        raise ValueError("n_clusters must be positive")
    if n_rows == 0:
        return np.zeros((0, k_target), dtype=np.float64)
    if not fit_mask.any():
        return np.full((n_rows, k_target), np.nan, dtype=np.float64)

    scaled = np.full_like(values, np.nan, dtype=np.float64)
    scaled[finite] = _standardize_matrix(values[finite], fit_mask[finite], standardize)
    fit_x = scaled[fit_mask]
    unique_fit = np.unique(fit_x, axis=0)
    k_eff = min(k_target, int(unique_fit.shape[0]))
    out = np.full((n_rows, k_eff), np.nan, dtype=np.float64)
    if k_eff == 1:
        out[finite, 0] = 1.0
        return out
    gmm = GaussianMixture(
        n_components=k_eff,
        covariance_type="diag",
        random_state=int(seed),
        reg_covar=1e-5,
        n_init=3,
    )
    gmm.fit(fit_x)
    out[finite] = gmm.predict_proba(scaled[finite])
    return out

# 在Space-GM的embedding上找出K个社区，并输出每个单元对社区的软归属分数c_{i,k},从而使之和ProtoMIL的h{i,k}走同一套Jaccard (因为space-gm不涉及community)
def _soft_leiden_scores(
    values: np.ndarray,
    fit_rows: np.ndarray,
    *,
    seed: int,
    standardize: bool = True,
    knn: int = 15,
    resolution: float = 1.0,
    temperature: float | None = None,
) -> np.ndarray:
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        raise ImportError(
            "mode='leiden' requires 'igraph' and 'leidenalg'; "
            "install them or use mode='kmeans' / mode='gmm'."
        ) from exc

    from sklearn.neighbors import NearestNeighbors

    finite = np.isfinite(values).all(axis=1)
    fit_mask = finite & fit_rows
    n_rows = values.shape[0]
    if n_rows == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if not fit_mask.any():
        return np.full((n_rows, 1), np.nan, dtype=np.float64)

    scaled = np.full_like(values, np.nan, dtype=np.float64)
    scaled[finite] = _standardize_matrix(values[finite], fit_mask[finite], standardize)
    fit_x = scaled[fit_mask]
    # 拟合子集有多少个点
    n_fit = int(fit_x.shape[0])
    if n_fit < 2:
        out = np.full((n_rows, 1), np.nan, dtype=np.float64)
        out[finite, 0] = 1.0
        return out

    n_neighbors = min(max(int(knn), 1) + 1, n_fit)
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(fit_x)
    distances, indices = nbrs.kneighbors(fit_x)
    sigma = float(np.median(distances[:, 1:])) if distances.shape[1] > 1 else 1.0
    sigma = max(sigma, 1e-6)
    edge_weights: dict[tuple[int, int], float] = {}
    for src in range(n_fit):
        for dst_idx, dist in zip(indices[src, 1:], distances[src, 1:]):
            a, b = (src, int(dst_idx)) if src < int(dst_idx) else (int(dst_idx), src)
            if a == b:
                continue
            weight = float(np.exp(-(float(dist) ** 2) / (2.0 * sigma * sigma)))
            edge_weights[(a, b)] = max(edge_weights.get((a, b), 0.0), weight)

    graph = ig.Graph(n=n_fit, edges=list(edge_weights.keys()), directed=False)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=list(edge_weights.values()),
        resolution_parameter=float(resolution),
        seed=int(seed),
    )
    labels = np.asarray(partition.membership, dtype=int)
    communities = np.unique(labels)
    centroids = np.vstack([fit_x[labels == c].mean(axis=0) for c in communities])
    out = np.full((n_rows, len(communities)), np.nan, dtype=np.float64)
    out[finite] = _distance_to_soft_scores(scaled[finite], centroids, temperature=temperature)
    return out


def load_space_gm_community_scores(
    embeddings,
    *,
    n_communities: int = N_PROTOTYPES,
    mode: str = "auto",
    attribution_scores=None,
    fit_mask=None,
    high_attribution_fraction: float = TOP_FRACTION,
    unit_ids=None,
    standardize: bool = True,
    seed: int = DEFAULT_SEED,
    temperature: float | None = None,
    knn: int = 15,
    resolution: float = 1.0,
) -> np.ndarray:
    """Soft community scores :math:`c_{i,k}` for Space-GM or CytoCommunity.

    * ``mode="probabilities"`` (or ``"cytocommunity"``, or ``"auto"`` on a
      DataFrame containing ``q_*`` / ``prop_*`` columns): directly extracts and
      validates non-negative soft community assignment probabilities.
    * ``mode="kmeans"`` (default for 2D GNN embeddings), ``"gmm"``, or
      ``"leiden"``: fits communities on high-attribution embeddings (selected
      via ``fit_mask`` or top ``high_attribution_fraction`` of
      ``attribution_scores``; all finite rows if neither is given) and returns
      continuous soft assignment scores in ``[0, 1]`` for all units so the
      top-20% Jaccard rule produces size-matched sets.

    Hard 1D cluster label vectors are rejected so hard partitions do not enter
    the top-20% overlap matrix.
    """
    resolved_mode = str(mode).lower()
    if isinstance(embeddings, pd.DataFrame):
        #你甚至还能跑cytoCommunity版本的
        prob_cols = _soft_probability_columns(embeddings)
        if resolved_mode == "auto":
            resolved_mode = "probabilities" if prob_cols else "kmeans"
        if resolved_mode in {"probabilities", "cytocommunity", "soft"}:
            cols = prob_cols if prob_cols else _numeric_feature_columns(embeddings)
        else:
            cols = _numeric_feature_columns(embeddings)
        if unit_ids is not None:
            matrix = _align_frame_to_units(embeddings, cols, unit_ids)
        else:
            matrix = embeddings[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    else:
        raw = np.asarray(embeddings)
        if raw.ndim == 1:
            raise ValueError(
                "Hard 1D cluster labels cannot enter the top-20% overlap matrix; "
                "pass 2D GNN embeddings or 2D soft community probabilities."
            )
        if raw.ndim != 2:
            raise ValueError(f"embeddings must be 2D, got shape {raw.shape}")
        matrix = raw.astype(np.float64, copy=False)
        if resolved_mode == "auto":
            resolved_mode = "kmeans"

    if resolved_mode in {"probabilities", "cytocommunity", "soft"}:
        finite = np.isfinite(matrix)
        if finite.any() and float(np.min(matrix[finite])) < -1e-12:
            raise ValueError("Soft community probabilities must be non-negative")
        return np.where(finite, np.clip(matrix, 0.0, None), np.nan)

    n_rows = matrix.shape[0]
    # fit_mask: 用来拟合簇中心的行
    if fit_mask is not None:
        fit_rows = np.asarray(fit_mask, dtype=bool)
        if fit_rows.shape != (n_rows,):
            raise ValueError("fit_mask must match the number of rows in embeddings")
    elif attribution_scores is not None:
        attr = np.asarray(attribution_scores, dtype=float)
        if attr.shape != (n_rows,):
            raise ValueError("attribution_scores must match the number of rows in embeddings")
        fit_rows = top_fraction_mask(attr, fraction=high_attribution_fraction, unit_ids=unit_ids)
    else:
        fit_rows = np.ones(n_rows, dtype=bool)

    if resolved_mode == "kmeans":
        return _soft_kmeans_scores(
            matrix,
            n_clusters=n_communities,
            fit_rows=fit_rows,
            seed=seed,
            standardize=standardize,
            temperature=temperature,
        )
    if resolved_mode == "gmm":
        return _soft_gmm_scores(
            matrix,
            n_clusters=n_communities,
            fit_rows=fit_rows,
            seed=seed,
            standardize=standardize,
        )
    if resolved_mode == "leiden":
        return _soft_leiden_scores(
            matrix,
            fit_rows=fit_rows,
            seed=seed,
            standardize=standardize,
            knn=knn,
            resolution=resolution,
            temperature=temperature,
        )
    raise ValueError(f"Unknown Space-GM/CytoCommunity mode: {mode!r}")


def load_shap_cluster_scores(
    shap_vectors,
    *,
    n_clusters: int = N_PROTOTYPES,
    method: str = "gmm",
    fit_mask=None,
    unit_ids=None,
    standardize: bool = True,
    seed: int = DEFAULT_SEED,
    temperature: float | None = None,
) -> np.ndarray:
    """Soft cluster responsibilities :math:`c_{i,k}` from per-window SHAP vectors.

    ``shap_vectors`` must be a 2D ``(N, F)`` array or DataFrame of per-window
    attribution vectors :math:`\\phi_i`. A 1D Lasso model coefficient vector is
    rejected because Lasso does not produce one vector per window.
    """
    if isinstance(shap_vectors, pd.DataFrame):
        cols = _numeric_feature_columns(shap_vectors)
        if unit_ids is not None:
            matrix = _align_frame_to_units(shap_vectors, cols, unit_ids)
        else:
            matrix = shap_vectors[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    else:
        raw = np.asarray(shap_vectors, dtype=np.float64)
        if raw.ndim != 2:
            raise ValueError(
                "shap_vectors must be 2D per-window attribution vectors (N, F); "
                "a 1D Lasso coefficient vector cannot be clustered here."
            )
        matrix = raw

    n_rows = matrix.shape[0]
    if fit_mask is not None:
        fit_rows = np.asarray(fit_mask, dtype=bool)
        if fit_rows.shape != (n_rows,):
            raise ValueError("fit_mask must match the number of rows in shap_vectors")
    else:
        fit_rows = np.ones(n_rows, dtype=bool)

    resolved = str(method).lower()
    if resolved == "gmm":
        return _soft_gmm_scores(
            matrix,
            n_clusters=n_clusters,
            fit_rows=fit_rows,
            seed=seed,
            standardize=standardize,
        )
    if resolved == "kmeans":
        return _soft_kmeans_scores(
            matrix,
            n_clusters=n_clusters,
            fit_rows=fit_rows,
            seed=seed,
            standardize=standardize,
            temperature=temperature,
        )
    raise ValueError(f"Unknown SHAP clustering method: {method!r}")

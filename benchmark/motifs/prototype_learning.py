"""Prototype learning, as its own section from ProtoMIL training.

ProtoMIL training stays in ``benchmark.models.protomil``. This module asks
whether a method's prototypes or communities recover the real motifs on one
dataset. Motifs are not pooled across cohorts.

Status
------
* Sample pool: mixed high-activation and stratified draw, once the caller
  supplies method-native units and activation scores.
* Real motif scores: the existing continuous ``score_used``. Not recomputed.
* Overlap matrix, best-in-K, region-block permutation, Spearman, heatmap.
* TODO: load :math:`h_{i,k}` from ProtoMIL checkpoints, Space-GM / CytoCommunity
  community scores, and SHAP cluster responsibilities.
* TODO: map every method's native unit onto constituent cells. Prototype
  crossing is computed but not interpreted until that size comparison exists.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
class SamplePool:
    """Units kept for one method. ``origin`` is ``high_activation`` or ``stratified``."""

    unit_ids: np.ndarray
    origin: np.ndarray
    definition: UnitDefinition
    n_high_activation_raw: int
    n_eligible: int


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


def exchange_region_blocks(scores, region_ids, rng: np.random.Generator) -> np.ndarray:
    """Move each region's prototype-score block onto another region's rows.

    Motif scores stay on their own windows. Windows from the same region are
    not shuffled one by one. Regions of equal size exchange the block in its
    existing row order. A shorter source region is sampled with replacement
    so the destination still has one score per window.

    TODO: replace the with-replacement branch once every method is mapped onto
    the same cell support and region lengths can be compared directly.
    """
    values = np.asarray(scores, dtype=float)
    regions = pd.unique(np.asarray(region_ids))
    groups = [np.flatnonzero(np.asarray(region_ids) == region) for region in regions]
    if not groups:
        return values.copy()
    out = np.empty_like(values)
    for dest_i, src_i in enumerate(rng.permutation(len(groups))):
        dest = groups[dest_i]
        src = groups[int(src_i)]
        if len(src) == len(dest):
            out[dest] = values[src]
            continue
        take = rng.choice(src, size=len(dest), replace=len(src) < len(dest))
        out[dest] = values[take]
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
) -> SamplePool:
    """Build one method's pool: high activation first, stratified random after.

    The native unit depends on the method (a ProtoMIL window, a Space-GM node
    or community). If fewer than ``target_size`` eligible units exist, the pool
    is all of them. The seed and the unit definition are stored on the pool.

    TODO: call ``map_units_to_cells`` before comparing pools whose native units
    differ in spatial extent.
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


def map_units_to_cells(unit_ids, membership):
    """TODO: map each native unit onto its constituent cells and report unit size.

    Prototype crossing stays pending until this comparison is on a shared
    spatial support. ``membership`` is expected to list the cells of each unit.
    """
    raise NotImplementedError(
        "TODO: map method-native units onto constituent cells and report unit "
        "size before interpreting prototype crossing. "
        f"Received {len(np.asarray(unit_ids))} units; membership type is {type(membership).__name__}."
    )


def load_protomil_similarities(checkpoint_dir, windows):
    """TODO: out-of-fold positive-class similarities :math:`h_{i,k}`.

    Fold :math:`f` scores windows it did not train on. The score is
    :math:`h_{i,k} = \\max_z g(z, p_k)` for :math:`k` in the positive block
    :math:`P^1` (``N_PROTOTYPES`` of them). It is not the shared attention
    weight :math:`a_i`, and it is not the scalar logit-gap score :math:`s_i`.
    """
    raise NotImplementedError(
        "TODO: read positive-class h_i,k from ProtoMIL fold checkpoints "
        f"in {checkpoint_dir}. Do not threshold attention or the scalar window score. "
        f"windows has {len(windows)} rows."
    )


def load_space_gm_community_scores(embeddings):
    """TODO: soft community scores on the same top-20% rule.

    K-means or Leiden on high-attribution GNN embeddings is a hard partition.
    Those sets do not have size ``0.2 N_s``, so they do not enter this heatmap.
    Use a soft assignment when it exists. CytoCommunity soft probabilities are
    the same kind of score; that supervised run is still out of fold.
    """
    raise NotImplementedError(
        "TODO: soft Space-GM or CytoCommunity community scores. "
        "Hard cluster labels stay out of the top-20% overlap matrix. "
        f"embeddings type is {type(embeddings).__name__}."
    )


def load_shap_cluster_scores(shap_vectors):
    """TODO: soft responsibilities from clustering per-window SHAP vectors.

    Lasso yields one coefficient vector per fitted model, not a vector per
    window, so Lasso is not clustered here.
    """
    raise NotImplementedError(
        "TODO: cluster per-window SHAP vectors on the pool and use soft "
        "responsibilities as c_i,k. Do not cluster Lasso coefficients. "
        f"shap_vectors type is {type(shap_vectors).__name__}."
    )

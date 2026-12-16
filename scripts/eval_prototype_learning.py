#!/usr/bin/env python
"""Score learned prototypes/communities against real spatial motifs.

This script runs the PrototypeLearning evaluation without retraining ProtoMIL.
For each selected ``(dataset, trained_motif)`` pair and requested method:

1. Loads method-specific per-unit scores ``(N, K)``:
   * ``protomil``: out-of-fold positive-class similarities ``h_{i,k}`` from
     ``<protomil-checkpoint-dir>/<dataset>/<motif>/protomil/fold*.pt``.
   * ``cytocommunity``: out-of-fold soft community probabilities ``q_*`` (or
     unsupervised ``prop_*``) from ``<cytocommunity-dir>``.
   * ``space_gm``: soft community scores clustered from high-attribution GNN
     embeddings in ``<space-gm-dir>/<dataset>/<motif>/fold*_embeddings.csv``.
   * ``shap``: soft cluster responsibilities from per-window SHAP vectors in
     ``<shap-dir>`` (or computed out-of-fold from RF fold checkpoints).
2. Builds a method-native 500-unit sample pool via ``construct_sample_pool``
   (high-activation cap 100, then region x cell-density stratified fill,
   recording seed, native unit, and optional constituent-cell support).
3. Aligns existing continuous motif ``score_used`` columns of the same dataset
   via ``motif_scores_from_table`` (never recomputing motifs).
4. Computes Jaccard overlap, Best-in-K region-block permutation p/q-values,
   Spearman correlations, pending crossing metrics, and overlap heatmaps.

Example:
    python scripts/eval_prototype_learning.py --methods protomil cytocommunity
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.motifs.prototype_learning import (  # noqa: E402
    CAPTURE_ALPHA,
    DEFAULT_SEED,
    HIGH_ACTIVATION_CAP,
    N_PERMUTATIONS,
    N_PROTOTYPES,
    TARGET_POOL_SIZE,
    TOP_FRACTION,
    PrototypeLearningResult,
    SamplePool,
    construct_sample_pool,
    dataset_motifs,
    load_protomil_similarities,
    load_shap_cluster_scores,
    load_space_gm_community_scores,
    motif_scores_from_table,
    save_overlap_heatmap,
    score_prototypes_against_motifs,
    spatial_motif_mask,
    window_cell_membership,
)
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402

LABEL_ROOT = Path("/autofs/nas8/tywang/tjzou/PseudoNoisyDataset")
DEFAULT_WINDOW_DIR = LABEL_ROOT / "mil_windows" / "per_dataset"
DEFAULT_BAG_DIR = LABEL_ROOT / "per_dataset"
DEFAULT_FEATURE_DIR = (
    _CODE / "results" / "pseudo_labels" / "mil_windows" / "features"
)
DEFAULT_PROTOMIL_CKPT_DIR = (
    _CODE / "results" / "pseudo_labels" / "mil_windows" / "checkpoints"
)
DEFAULT_RF_CKPT_DIR = (
    _CODE / "results" / "pseudo_labels" / "mil_windows" / "extreme20_noisy" / "checkpoints"
)
DEFAULT_CYTOCOMMUNITY_DIR = (
    _CODE / "results" / "pseudo_labels" / "cytocommunity_supervised" / "knn5"
)
DEFAULT_CYTOCOMMUNITY_UNSUPERVISED_DIR = (
    _CODE / "results" / "pseudo_labels" / "cytocommunity" / "knn5"
)
DEFAULT_SPACE_GM_DIR = (
    _CODE / "results" / "pseudo_labels" / "space_gm_cell_explainer"
)
DEFAULT_SHAP_DIR = (
    _CODE / "results" / "pseudo_labels" / "mil_windows" / "shap_vectors"
)
DEFAULT_OUT_DIR = _CODE / "results" / "pseudo_labels" / "prototype_learning"
DEFAULT_FAMILIES = ("composition", "density", "mixing", "point_pattern")
ALL_METHODS = ("protomil", "cytocommunity", "space_gm", "shap")


def _unit_id_series(frame: pd.DataFrame) -> pd.Series:
    if "unit_id" in frame.columns:
        return frame["unit_id"].astype(str)
    if {"region_id", "window_id"} <= set(frame.columns):
        return frame["region_id"].astype(str) + "::" + frame["window_id"].astype(int).astype(str)
    raise ValueError("Table must contain 'unit_id' or both 'region_id' and 'window_id'")


def _density_values(frame: pd.DataFrame) -> np.ndarray:
    for col in ("n_cells", "density", "cell_density"):
        if col in frame.columns:
            return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
    return np.zeros(len(frame), dtype=np.float64)


def _merge_density_if_missing(frame: pd.DataFrame, windows: pd.DataFrame | None) -> pd.DataFrame:
    if any(col in frame.columns for col in ("n_cells", "density", "cell_density")):
        return frame
    if windows is None or "n_cells" not in windows.columns:
        return frame
    if not {"region_id", "window_id"} <= set(frame.columns):
        return frame
    lookup = windows[["region_id", "window_id", "n_cells"]].drop_duplicates(["region_id", "window_id"]).copy()
    lookup["region_id"] = lookup["region_id"].astype(str)
    lookup["window_id"] = lookup["window_id"].astype(int)
    out = frame.copy()
    out["region_id"] = out["region_id"].astype(str)
    out["window_id"] = out["window_id"].astype(int)
    return out.merge(lookup, on=["region_id", "window_id"], how="left")


def _format_shared_prototypes(shared: Mapping[int, tuple[str, ...]]) -> str:
    if not shared:
        return ""
    return "; ".join(f"{proto}:{','.join(motifs)}" for proto, motifs in sorted(shared.items()))


def _build_dataset_membership(
    dataset: str,
    data_root: str | Path,
    region_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    from benchmark.utils.registry import load_dataset

    ds = load_dataset(dataset, data_root=str(data_root))
    membership: dict[str, tuple[str, ...]] = {}
    for rid in sorted({str(r) for r in region_ids}):
        if not ds.region_dir(rid).is_dir():
            continue
        region = ds.load_region(rid, normalize=False, use_cache=False)
        membership.update(window_cell_membership(rid, region))
        ds.clear_region_cache()
    return membership


def evaluate_method_task(
    *,
    method: str,
    dataset: str,
    trained_motif: str,
    unit_ids: Sequence[str] | np.ndarray,
    region_ids: Sequence[str] | np.ndarray,
    density: Sequence[float] | np.ndarray,
    prototype_scores: np.ndarray,
    motif_table: pd.DataFrame,
    motif_ids: Sequence[str] | None = None,
    eligible: np.ndarray | None = None,
    native_unit: str = "window",
    membership=None,
    target_size: int = TARGET_POOL_SIZE,
    high_activation_cap: int = HIGH_ACTIVATION_CAP,
    top_fraction: float = TOP_FRACTION,
    n_perm: int = N_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    alpha: float = CAPTURE_ALPHA,
    out_dir: str | Path | None = None,
) -> tuple[dict, list[dict], SamplePool, PrototypeLearningResult]:
    """Run Steps 1-3 (+ pending crossing metrics) for one (method, dataset, motif)."""
    units = np.asarray(unit_ids).astype(str)
    regions = np.asarray(region_ids).astype(str)
    dens = np.asarray(density, dtype=np.float64)
    scores = np.asarray(prototype_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != units.shape[0]:
        raise ValueError("prototype_scores must be 2D and aligned with unit_ids")
    if regions.shape != units.shape or dens.shape != units.shape:
        raise ValueError("unit_ids, region_ids, and density must have the same length")
    if len(set(units.tolist())) != len(units):
        raise ValueError("unit_ids must be unique within a method task")

    # Every selected unit must have a score for every prototype in the matrix.
    finite_rows = np.isfinite(scores).all(axis=1)
    if eligible is None:
        ok = finite_rows
    else:
        eligible_mask = np.asarray(eligible, dtype=bool)
        if eligible_mask.shape != units.shape:
            raise ValueError("eligible must match unit_ids")
        ok = eligible_mask & finite_rows
    if not ok.any():
        raise ValueError(f"No eligible finite units for {method} {dataset}/{trained_motif}")

    pool = construct_sample_pool(
        units,
        scores,
        ok,
        regions,
        dens,
        method=method,
        native_unit=native_unit,
        target_size=int(target_size),
        high_activation_cap=int(high_activation_cap),
        seed=int(seed),
        membership=membership,
    )

    pos_lookup = {uid: idx for idx, uid in enumerate(units.tolist())}
    pool_pos = np.asarray([pos_lookup[str(uid)] for uid in pool.unit_ids.tolist()], dtype=int)
    pool_proto = scores[pool_pos]
    pool_regions = regions[pool_pos]

    eval_motifs = tuple(dataset_motifs(dataset)) if motif_ids is None else tuple(str(m) for m in motif_ids)
    if not eval_motifs:
        raise ValueError(f"No motifs selected for dataset {dataset!r}")
    pool_motifs = motif_scores_from_table(motif_table, eval_motifs, pool.unit_ids)
    missing_motifs = [
        eval_motifs[j]
        for j in range(len(eval_motifs))
        if not np.isfinite(pool_motifs[:, j]).any()
    ]
    if missing_motifs:
        raise ValueError(
            f"No finite score_used values in {dataset} sample pool for motifs: "
            f"{', '.join(missing_motifs)}"
        )

    result = score_prototypes_against_motifs(
        pool_proto,
        pool_motifs,
        pool_regions,
        eval_motifs,
        unit_ids=pool.unit_ids,
        fraction=float(top_fraction),
        n_perm=int(n_perm),
        seed=int(seed),
        alpha=float(alpha),
    )

    heatmap_path = ""
    overlap_csv = ""
    spearman_csv = ""
    sample_pool_csv = ""
    if out_dir is not None:
        root = Path(out_dir)
        hm_dir = root / "heatmaps" / method
        mat_dir = root / "matrices" / method
        pool_dir = root / "sample_pools" / method
        hm_dir.mkdir(parents=True, exist_ok=True)
        mat_dir.mkdir(parents=True, exist_ok=True)
        pool_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{dataset}_{trained_motif}"
        heatmap_path = save_overlap_heatmap(
            result.overlap,
            eval_motifs,
            hm_dir / f"{stem}_overlap.png",
        )
        proto_labels = [f"proto_{k}" for k in range(result.overlap.shape[0])]
        overlap_path = mat_dir / f"{stem}_overlap.csv"
        spearman_path = mat_dir / f"{stem}_spearman.csv"
        pd.DataFrame(result.overlap, index=proto_labels, columns=list(eval_motifs)).to_csv(overlap_path)
        pd.DataFrame(result.spearman, index=proto_labels, columns=list(eval_motifs)).to_csv(spearman_path)
        overlap_csv = str(overlap_path)
        spearman_csv = str(spearman_path)

    support = pool.cell_support
    mean_unit_size = float(support.mean_unit_size) if support is not None else float("nan")
    median_unit_size = float(support.median_unit_size) if support is not None else float("nan")
    n_unique_cells = int(len(support.unique_cells)) if support is not None else 0
    if out_dir is not None:
        manifest = pd.DataFrame({
            "unit_id": pool.unit_ids.astype(str),
            "region_id": pool_regions,
            "density": dens[pool_pos],
            "origin": pool.origin,
            "method": method,
            "dataset": dataset,
            "trained_motif": trained_motif,
            "native_unit": pool.definition.native_unit,
            "sampling_seed": pool.definition.seed,
            "target_size": pool.definition.target_size,
            "high_activation_cap": pool.definition.high_activation_cap,
        })
        if support is not None:
            manifest["unit_size_cells"] = support.unit_sizes
        # Preserve the exact sampled IDs and draw source for reproducibility.
        pool_path = pool_dir / f"{stem}_sample_pool.csv"
        manifest.to_csv(pool_path, index=False)
        sample_pool_csv = str(pool_path)

    spatial_mask = spatial_motif_mask(eval_motifs)
    motif_rows: list[dict] = []
    on_target_best = float("nan")
    on_target_p = float("nan")
    on_target_captured = False

    for j, eval_motif in enumerate(eval_motifs):
        best_k = int(result.best_prototype[j])
        is_on_target = str(eval_motif) == str(trained_motif)
        if is_on_target:
            on_target_best = float(result.best_match[j])
            on_target_p = float(result.p_value[j])
            on_target_captured = bool(result.captured[j])
        motif_rows.append({
            "method": method,
            "dataset": dataset,
            "trained_motif": trained_motif,
            "eval_motif": eval_motif,
            "is_on_target": is_on_target,
            "is_spatial": bool(spatial_mask[j]),
            "n_prototypes": int(result.overlap.shape[0]),
            "best_match": float(result.best_match[j]),
            "best_prototype": best_k,
            "p_value": float(result.p_value[j]),
            "q_value": float(result.q_value[j]),
            "captured": bool(result.captured[j]),
            "spearman_best": float(result.spearman[best_k, j]),
            "spearman_max": float(np.nanmax(result.spearman[:, j])) if np.isfinite(result.spearman[:, j]).any() else float("nan"),
            "pool_size": int(len(pool.unit_ids)),
            "n_high_activation": int((pool.origin == "high_activation").sum()),
            "n_stratified": int((pool.origin == "stratified").sum()),
            "n_eligible": int(pool.n_eligible),
            "native_unit": pool.definition.native_unit,
            "seed": int(pool.definition.seed),
            "mean_unit_size": mean_unit_size,
            "median_unit_size": median_unit_size,
            "n_unique_cells": n_unique_cells,
            "crossing_status": result.crossing_status,
        })

    model_row = {
        "method": method,
        "dataset": dataset,
        "trained_motif": trained_motif,
        "n_motifs": int(len(eval_motifs)),
        "n_spatial_motifs": int(spatial_mask.sum()),
        "n_prototypes": int(result.overlap.shape[0]),
        "n_captured": int(result.captured.sum()),
        "n_spatial_captured": int(result.captured[spatial_mask].sum()) if spatial_mask.any() else 0,
        "on_target_best_match": on_target_best,
        "on_target_p_value": on_target_p,
        "on_target_captured": on_target_captured,
        "mean_entropy": float(result.mean_entropy),
        "mean_purity": float(result.mean_purity),
        "mean_entropy_spatial": float(result.mean_entropy_spatial),
        "mean_purity_spatial": float(result.mean_purity_spatial),
        "shared_prototypes": _format_shared_prototypes(result.shared_prototypes),
        "crossing_status": result.crossing_status,
        "pool_size": int(len(pool.unit_ids)),
        "n_high_activation": int((pool.origin == "high_activation").sum()),
        "n_stratified": int((pool.origin == "stratified").sum()),
        "n_eligible": int(pool.n_eligible),
        "native_unit": pool.definition.native_unit,
        "seed": int(pool.definition.seed),
        "mean_unit_size": mean_unit_size,
        "median_unit_size": median_unit_size,
        "n_unique_cells": n_unique_cells,
        "heatmap_path": heatmap_path,
        "overlap_csv": overlap_csv,
        "spearman_csv": spearman_csv,
        "sample_pool_csv": sample_pool_csv,
    }
    return model_row, motif_rows, pool, result


def _load_concat_fold_csvs(task_dir: Path, pattern: str) -> pd.DataFrame | None:
    files = sorted(task_dir.glob(pattern))
    if not files:
        return None
    parts = [pd.read_csv(path) for path in files]
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df["unit_id"] = _unit_id_series(df)
    df = df.drop_duplicates("unit_id", keep="first").reset_index(drop=True)
    return df


def _prepare_protomil(
    *,
    dataset: str,
    motif: str,
    feats: pd.DataFrame,
    wins: pd.DataFrame,
    bags: pd.DataFrame,
    families: tuple[str, ...],
    checkpoint_root: Path,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, str] | None:
    ckpt_dir = checkpoint_root / dataset / motif / "protomil"
    if not ckpt_dir.is_dir() or not list(ckpt_dir.glob("fold*.pt")):
        return None

    frame = feats.copy()
    frame["region_id"] = frame["region_id"].astype(str)
    frame["window_id"] = frame["window_id"].astype(int)
    if "patient_id" not in frame.columns and "patient_id" in bags.columns:
        meta = bags[["region_id", "patient_id"]].drop_duplicates("region_id").copy()
        meta["region_id"] = meta["region_id"].astype(str)
        frame = frame.merge(meta, on="region_id", how="left")
    frame = _merge_density_if_missing(frame, wins)
    frame["unit_id"] = _unit_id_series(frame)

    label_col = f"{motif}_label_v2"
    y_r = None
    if label_col in bags.columns:
        bag_idx = bags.drop_duplicates("region_id").set_index(bags.drop_duplicates("region_id")["region_id"].astype(str))
        y_r = pd.to_numeric(bag_idx[label_col], errors="coerce")

    sims = load_protomil_similarities(
        ckpt_dir,
        frame,
        families=families,
        y_r=y_r,
        seed=seed,
        positive_only=True,
    )
    return frame, sims, "window"


def _prepare_cytocommunity(
    *,
    dataset: str,
    motif: str,
    wins: pd.DataFrame,
    cyto_dir: Path,
    unsupervised_dir: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, str] | None:
    df = _load_concat_fold_csvs(cyto_dir / dataset / motif, "fold*_windows.csv")
    if df is None:
        roots = [cyto_dir]
        if unsupervised_dir is not None and unsupervised_dir != cyto_dir:
            roots.append(unsupervised_dir)
        candidates = [
            root / f"{dataset}_window_scores.csv{suffix}"
            for root in roots
            for suffix in (".gz", "")
        ]
        unsup_path = next((path for path in candidates if path.is_file()), None)
        if unsup_path is None:
            return None
        # pandas infers gzip compression from the suffix used by existing exports.
        df = pd.read_csv(unsup_path)
        df["unit_id"] = _unit_id_series(df)
        df = df.drop_duplicates("unit_id", keep="first").reset_index(drop=True)
    df = _merge_density_if_missing(df, wins)
    scores = load_space_gm_community_scores(df, mode="probabilities")
    return df, scores, "window"


def _prepare_space_gm(
    *,
    dataset: str,
    motif: str,
    wins: pd.DataFrame,
    space_gm_dir: Path,
    mode: str,
    n_communities: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, str] | None:
    df = _load_concat_fold_csvs(space_gm_dir / dataset / motif, "fold*_embeddings.csv")
    if df is None:
        return None
    df = _merge_density_if_missing(df, wins)
    emb_cols = [c for c in df.columns if str(c).startswith("emb_")]
    if not emb_cols:
        raise ValueError(f"No emb_* columns found in {space_gm_dir / dataset / motif}")
    emb_matrix = df[emb_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    attr = None
    for attr_col in ("attribution", "score"):
        if attr_col in df.columns:
            attr = pd.to_numeric(df[attr_col], errors="coerce").to_numpy(dtype=np.float64)
            break
    if attr is None:
        win_df = _load_concat_fold_csvs(space_gm_dir / dataset / motif, "fold*_windows.csv")
        if win_df is not None and "score" in win_df.columns:
            lookup = dict(zip(win_df["unit_id"].astype(str), pd.to_numeric(win_df["score"], errors="coerce")))
            attr = np.asarray([lookup.get(uid, np.nan) for uid in df["unit_id"].astype(str)], dtype=np.float64)

    scores = load_space_gm_community_scores(
        emb_matrix,
        n_communities=n_communities,
        mode=mode,
        attribution_scores=attr,
        unit_ids=df["unit_id"].to_numpy(),
        seed=seed,
    )
    return df, scores, "window"


def _prepare_shap(
    *,
    dataset: str,
    motif: str,
    feats: pd.DataFrame | None,
    wins: pd.DataFrame,
    bags: pd.DataFrame | None,
    shap_dir: Path,
    rf_checkpoint_root: Path | None,
    shap_method: str,
    n_clusters: int,
    shap_samples: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, str] | None:
    df = _load_concat_fold_csvs(shap_dir / dataset / motif, "fold*_shap.csv")
    if df is None:
        single = shap_dir / f"{dataset}_{motif}_shap.csv"
        if single.is_file():
            df = pd.read_csv(single)
            df["unit_id"] = _unit_id_series(df)
            df = df.drop_duplicates("unit_id", keep="first").reset_index(drop=True)

    if df is None and rf_checkpoint_root is not None and feats is not None:
        rf_dir = rf_checkpoint_root / dataset / motif / "rf"
        if rf_dir.is_dir() and list(rf_dir.glob("fold*.pt")):
            from benchmark.motifs.shap_mil import load_rf_feature_shap_from_checkpoints

            frame = feats.copy()
            frame["region_id"] = frame["region_id"].astype(str)
            frame["window_id"] = frame["window_id"].astype(int)
            if "patient_id" not in frame.columns and bags is not None and "patient_id" in bags.columns:
                meta = bags[["region_id", "patient_id"]].drop_duplicates("region_id").copy()
                meta["region_id"] = meta["region_id"].astype(str)
                frame = frame.merge(meta, on="region_id", how="left")
            y_r = None
            label_col = f"{motif}_label_v2"
            if bags is not None and label_col in bags.columns:
                bag_idx = bags.drop_duplicates("region_id").set_index(
                    bags.drop_duplicates("region_id")["region_id"].astype(str)
                )
                y_r = pd.to_numeric(bag_idx[label_col], errors="coerce")
            df = load_rf_feature_shap_from_checkpoints(
                rf_dir,
                frame,
                y_r=y_r,
                n_samples=shap_samples,
                seed=seed,
            )

    if df is None:
        return None
    df = _merge_density_if_missing(df, wins)
    scores = load_shap_cluster_scores(
        df,
        n_clusters=n_clusters,
        method=shap_method,
        seed=seed,
    )
    return df, scores, "window"


def _resolve_window_file(window_dir: Path, dataset: str, label: str) -> Path:
    suffix = "_windows.csv" if label == "clean" else "_windows_noisy.csv"
    primary = window_dir / f"{dataset}{suffix}"
    if primary.is_file():
        return primary
    alt = window_dir / f"{dataset}_windows.csv"
    return alt if alt.is_file() else primary


def _resolve_bag_file(bag_dir: Path, dataset: str, label: str) -> Path:
    suffix = "_v2.csv" if label == "clean" else "_v2_noisy.csv"
    primary = bag_dir / f"{dataset}{suffix}"
    if primary.is_file():
        return primary
    alt = bag_dir / f"{dataset}_v2.csv"
    return alt if alt.is_file() else primary


def run_prototype_learning(
    *,
    methods: Sequence[str] = ALL_METHODS,
    datasets: Sequence[str] | None = None,
    motif: str = "",
    label: str = "noisy",
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    window_dir: str | Path = DEFAULT_WINDOW_DIR,
    bag_dir: str | Path = DEFAULT_BAG_DIR,
    feature_dir: str | Path = DEFAULT_FEATURE_DIR,
    protomil_checkpoint_dir: str | Path = DEFAULT_PROTOMIL_CKPT_DIR,
    rf_checkpoint_dir: str | Path | None = DEFAULT_RF_CKPT_DIR,
    cytocommunity_dir: str | Path = DEFAULT_CYTOCOMMUNITY_DIR,
    cytocommunity_unsupervised_dir: str | Path | None = DEFAULT_CYTOCOMMUNITY_UNSUPERVISED_DIR,
    space_gm_dir: str | Path = DEFAULT_SPACE_GM_DIR,
    shap_dir: str | Path = DEFAULT_SHAP_DIR,
    space_gm_mode: str = "kmeans",
    shap_method: str = "gmm",
    n_communities: int = N_PROTOTYPES,
    shap_samples: int = 16,
    target_size: int = TARGET_POOL_SIZE,
    high_activation_cap: int = HIGH_ACTIVATION_CAP,
    top_fraction: float = TOP_FRACTION,
    n_perm: int = N_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    data_root: str | Path | None = None,
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run PrototypeLearning across selected (dataset, motif) pairs and write reports."""
    selected_methods = list(ALL_METHODS) if "all" in methods else [str(m) for m in methods]
    for method in selected_methods:
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS} or 'all'")

    pairs = list(SELECTED_MOTIF_SOURCES)
    if datasets:
        wanted = set(datasets)
        pairs = [(ds, m) for ds, m in pairs if ds in wanted]
    if motif:
        pairs = [(ds, m) for ds, m in pairs if m == motif]

    by_dataset: dict[str, list[str]] = {}
    for ds, m in pairs:
        by_dataset.setdefault(ds, []).append(m)

    win_root = Path(window_dir)
    bag_root = Path(bag_dir)
    feat_root = Path(feature_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    model_rows: list[dict] = []
    motif_rows: list[dict] = []
    skipped_rows: list[dict] = []

    for ds, motifs in by_dataset.items():
        win_path = _resolve_window_file(win_root, ds, label)
        if not win_path.is_file():
            print(f"skip {ds}: missing window motif table {win_path}", flush=True)
            skipped_rows.append({
                "dataset": ds,
                "trained_motif": "",
                "method": "all",
                "reason": f"missing window motif table: {win_path}",
            })
            continue
        wins = pd.read_csv(win_path)
        wins["region_id"] = wins["region_id"].astype(str)
        wins["window_id"] = wins["window_id"].astype(int)

        bag_path = _resolve_bag_file(bag_root, ds, label)
        bags = pd.read_csv(bag_path) if bag_path.is_file() else None
        if bags is not None:
            bags["region_id"] = bags["region_id"].astype(str)

        feat_path = feat_root / f"{ds}_panel.csv"
        feats = pd.read_csv(feat_path) if feat_path.is_file() else None

        membership = None
        if data_root is not None:
            membership = _build_dataset_membership(
                ds, data_root, wins["region_id"].unique().tolist(),
            )

        for trained_motif in motifs:
            for method in selected_methods:
                prepared = None
                if method == "protomil":
                    if feats is None or bags is None:
                        reason = f"missing features ({feat_path}) or bags ({bag_path})"
                        print(
                            f"skip protomil {ds}/{trained_motif}: {reason}",
                            flush=True,
                        )
                        skipped_rows.append({
                            "dataset": ds,
                            "trained_motif": trained_motif,
                            "method": method,
                            "reason": reason,
                        })
                        continue
                    prepared = _prepare_protomil(
                        dataset=ds,
                        motif=trained_motif,
                        feats=feats,
                        wins=wins,
                        bags=bags,
                        families=families,
                        checkpoint_root=Path(protomil_checkpoint_dir),
                        seed=seed,
                    )
                elif method == "cytocommunity":
                    prepared = _prepare_cytocommunity(
                        dataset=ds,
                        motif=trained_motif,
                        wins=wins,
                        cyto_dir=Path(cytocommunity_dir),
                        unsupervised_dir=(
                            None
                            if cytocommunity_unsupervised_dir is None
                            else Path(cytocommunity_unsupervised_dir)
                        ),
                    )
                elif method == "space_gm":
                    prepared = _prepare_space_gm(
                        dataset=ds,
                        motif=trained_motif,
                        wins=wins,
                        space_gm_dir=Path(space_gm_dir),
                        mode=space_gm_mode,
                        n_communities=n_communities,
                        seed=seed,
                    )
                elif method == "shap":
                    prepared = _prepare_shap(
                        dataset=ds,
                        motif=trained_motif,
                        feats=feats,
                        wins=wins,
                        bags=bags,
                        shap_dir=Path(shap_dir),
                        rf_checkpoint_root=None if rf_checkpoint_dir is None else Path(rf_checkpoint_dir),
                        shap_method=shap_method,
                        n_clusters=n_communities,
                        shap_samples=shap_samples,
                        seed=seed,
                    )

                if prepared is None:
                    if method == "protomil":
                        expected = Path(protomil_checkpoint_dir) / ds / trained_motif / "protomil"
                    elif method == "cytocommunity":
                        expected = (
                            f"{Path(cytocommunity_dir) / ds / trained_motif} or "
                            f"{cytocommunity_unsupervised_dir}/{ds}_window_scores.csv[.gz]"
                        )
                    elif method == "space_gm":
                        expected = Path(space_gm_dir) / ds / trained_motif
                    else:
                        expected = (
                            f"{Path(shap_dir) / ds / trained_motif} or "
                            f"{Path(rf_checkpoint_dir) / ds / trained_motif / 'rf'}"
                        )
                    reason = f"no compatible upstream artifacts found under {expected}"
                    print(f"skip {method} {ds}/{trained_motif}: {reason}", flush=True)
                    skipped_rows.append({
                        "dataset": ds,
                        "trained_motif": trained_motif,
                        "method": method,
                        "reason": reason,
                    })
                    continue

                frame, proto_scores, native_unit = prepared
                m_row, eval_rows, _pool, _result = evaluate_method_task(
                    method=method,
                    dataset=ds,
                    trained_motif=trained_motif,
                    unit_ids=frame["unit_id"].to_numpy(),
                    region_ids=frame["region_id"].astype(str).to_numpy(),
                    density=_density_values(frame),
                    prototype_scores=proto_scores,
                    motif_table=wins,
                    native_unit=native_unit,
                    membership=membership,
                    target_size=target_size,
                    high_activation_cap=high_activation_cap,
                    top_fraction=top_fraction,
                    n_perm=n_perm,
                    seed=seed,
                    out_dir=out_root,
                )
                model_rows.append(m_row)
                motif_rows.extend(eval_rows)
                print(
                    f"done {method} {ds}/{trained_motif}: "
                    f"pool={m_row['pool_size']} captured={m_row['n_captured']}/{m_row['n_motifs']} "
                    f"on_target={m_row['on_target_best_match']:.3f} (p={m_row['on_target_p_value']:.4f})",
                    flush=True,
                )

    model_df = pd.DataFrame(model_rows)
    motif_df = pd.DataFrame(motif_rows)
    model_path = out_root / "model_summary.csv"
    motif_path = out_root / "motif_capture_summary.csv"
    skipped_path = out_root / "skipped_tasks.csv"
    pd.DataFrame(
        skipped_rows,
        columns=("dataset", "trained_motif", "method", "reason"),
    ).to_csv(skipped_path, index=False)
    if not model_rows:
        raise RuntimeError(
            "No Prototype Learning tasks were evaluated; see "
            f"{skipped_path} for the missing inputs."
        )
    model_df.to_csv(model_path, index=False)
    motif_df.to_csv(motif_path, index=False)
    print(f"wrote {model_path} ({len(model_df)} rows)", flush=True)
    print(f"wrote {motif_path} ({len(motif_df)} rows)", flush=True)
    return model_df, motif_df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help=f"Methods to evaluate ({', '.join(ALL_METHODS)}, or 'all').",
    )
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--motif", default="")
    parser.add_argument("--label", choices=("clean", "noisy"), default="noisy")
    parser.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    parser.add_argument("--window-dir", default=str(DEFAULT_WINDOW_DIR))
    parser.add_argument("--bag-dir", default=str(DEFAULT_BAG_DIR))
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--protomil-checkpoint-dir", default=str(DEFAULT_PROTOMIL_CKPT_DIR))
    parser.add_argument("--rf-checkpoint-dir", default=str(DEFAULT_RF_CKPT_DIR))
    parser.add_argument("--cytocommunity-dir", default=str(DEFAULT_CYTOCOMMUNITY_DIR))
    parser.add_argument(
        "--cytocommunity-unsupervised-dir",
        default=str(DEFAULT_CYTOCOMMUNITY_UNSUPERVISED_DIR),
        help="Fallback directory for existing unsupervised *_window_scores.csv[.gz] files.",
    )
    parser.add_argument("--space-gm-dir", default=str(DEFAULT_SPACE_GM_DIR))
    parser.add_argument("--shap-dir", default=str(DEFAULT_SHAP_DIR))
    parser.add_argument("--space-gm-mode", choices=("kmeans", "gmm", "leiden"), default="kmeans")
    parser.add_argument("--shap-method", choices=("gmm", "kmeans"), default="gmm")
    parser.add_argument("--n-communities", type=int, default=N_PROTOTYPES)
    parser.add_argument("--shap-samples", type=int, default=16)
    parser.add_argument("--target-size", type=int, default=TARGET_POOL_SIZE)
    parser.add_argument("--high-activation-cap", type=int, default=HIGH_ACTIVATION_CAP)
    parser.add_argument("--top-fraction", type=float, default=TOP_FRACTION)
    parser.add_argument("--n-perm", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional cellular-table root to compute shared constituent-cell support and unit sizes.",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_prototype_learning(
        methods=args.methods,
        datasets=args.datasets,
        motif=args.motif,
        label=args.label,
        families=tuple(args.families),
        window_dir=args.window_dir,
        bag_dir=args.bag_dir,
        feature_dir=args.feature_dir,
        protomil_checkpoint_dir=args.protomil_checkpoint_dir,
        rf_checkpoint_dir=args.rf_checkpoint_dir or None,
        cytocommunity_dir=args.cytocommunity_dir,
        cytocommunity_unsupervised_dir=args.cytocommunity_unsupervised_dir or None,
        space_gm_dir=args.space_gm_dir,
        shap_dir=args.shap_dir,
        space_gm_mode=args.space_gm_mode,
        shap_method=args.shap_method,
        n_communities=args.n_communities,
        shap_samples=args.shap_samples,
        target_size=args.target_size,
        high_activation_cap=args.high_activation_cap,
        top_fraction=args.top_fraction,
        n_perm=args.n_perm,
        seed=args.seed,
        data_root=args.data_root,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

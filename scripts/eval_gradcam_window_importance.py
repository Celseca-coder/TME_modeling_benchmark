#!/usr/bin/env python
"""Grad-CAM window scores for the four-family window CNN.

Patient 5-fold. The CNN trains on the region label ``Y_r``. The full-window
score is the Grad-CAM value ``L_w`` at the last convolutional layer. The
leave-one-out score is the drop in bag probability after that window's input
is zeroed. Both are compared with ``y_w``.

    python scripts/eval_gradcam_window_importance.py \\
        --families composition density mixing point_pattern
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.local_window import combo_name  # noqa: E402
from benchmark.models.window_cnn import WindowCNNModel  # noqa: E402
from benchmark.motifs.checkpoints import save_fold, gradcam_payload, gradcam_tag_matches  # noqa: E402
from benchmark.motifs.grad_cam import window_scores  # noqa: E402
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES, selected_motifs_for  # noqa: E402
from benchmark.motifs.window_extractor_eval import (  # noqa: E402
    PASS_PRECISION_AT,
    PASS_WINDOW,
    feature_columns,
    join_features_and_labels,
    within_region_auroc,
    within_region_topk,
)
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402

LABEL_ROOT = Path("/autofs/nas8/tywang/tjzou/PseudoNoisyDataset")
WINDOW_DIR = LABEL_ROOT / "mil_windows" / "per_dataset"
BAG_DIR = LABEL_ROOT / "per_dataset"
FEATURE_DIR = Path(
    "/autofs/nas8/tywang/tjzou/TME_modeling_benchmark/results/pseudo_labels/mil_windows/features"
)
DEFAULT_FAMILIES = ("composition", "density", "mixing", "point_pattern")
METHOD = "gradcam"


def _bags_for_split(table: pd.DataFrame, feat_cols: list[str], region_ids) -> pd.DataFrame:
    wanted = set(map(str, region_ids))
    rows = []
    subset = table[table["region_id"].astype(str).isin(wanted)]
    for rid, group in subset.groupby("region_id", sort=False):
        group = group.sort_values("window_id")
        patient = group["patient_id"].iloc[0] if "patient_id" in group.columns else str(rid)
        rows.append({
            "region_id": str(rid),
            "patient_id": patient,
            "features": group[feat_cols].to_numpy(np.float32),
            "cx_um": group["cx_um"].to_numpy(float),
            "cy_um": group["cy_um"].to_numpy(float),
        })
    out = pd.DataFrame(rows)
    return out.set_index("region_id") if len(out) else out


def _load_fold(directory: str | Path, fold: int) -> WindowCNNModel | None:
    path = Path(directory) / f"fold{int(fold)}.pt"
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        return None
    if payload.get("kind") != "window_cnn" or payload.get("score") != "gradcam+loo":
        return None
    return WindowCNNModel.from_payload(payload)


def _metric_frame(table: pd.DataFrame, score: np.ndarray, fold: int) -> dict:
    series = pd.Series(score, index=table.index)
    record = within_region_auroc(table["y_w"], series, table["region_id"])
    record.update(within_region_topk(table["y_w"], series, table["region_id"]))
    record["fold"] = fold
    return record


def evaluate_gradcam(
    table: pd.DataFrame,
    y_r: pd.Series,
    families,
    seed: int = 0,
    epochs: int = 80,
    patience: int = 15,
    checkpoint_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fold metrics for ``L_w`` and for the bag-probability drop."""
    feat_cols = feature_columns(table, families=families)
    meta = (
        table[["region_id", "patient_id"]]
        .dropna(subset=["patient_id"])
        .drop_duplicates("region_id")
    )
    ycol = y_r.reindex(meta["region_id"].astype(str))
    meta = meta.loc[ycol.isin([0.0, 1.0]).to_numpy()].copy()
    meta["Y_r"] = y_r.reindex(meta["region_id"].astype(str)).to_numpy(float)
    folds = safe_patient_kfold(meta, 5, "patient_id", stratify_col="Y_r", seed=seed)
    if not folds:
        return pd.DataFrame(), pd.DataFrame()
    reusable = gradcam_tag_matches(checkpoint_dir)
    full_rows = []
    loo_rows = []
    for k, (train_regions, val_regions) in enumerate(folds):
        model = _load_fold(checkpoint_dir, k) if reusable and checkpoint_dir is not None else None
        if model is None:
            train = _bags_for_split(table, feat_cols, train_regions)
            y_train = y_r.reindex(train.index)
            keep = y_train.isin([0.0, 1.0])
            train, y_train = train.loc[keep], y_train.loc[keep]
            if y_train.nunique() < 2:
                continue
            model = WindowCNNModel(seed=seed + k, epochs=epochs, patience=patience).fit(train, y_train.astype(int))
            save_fold(checkpoint_dir, k, gradcam_payload(model))
        validation = table[table["region_id"].astype(str).isin(set(map(str, val_regions)))].copy()
        heat = np.full(len(validation), np.nan)
        drop = np.full(len(validation), np.nan)
        for _, group in validation.groupby("region_id"):
            ordered = group.sort_values("window_id")
            full, loo = window_scores(
                model,
                ordered[feat_cols].to_numpy(np.float32),
                ordered["cx_um"].to_numpy(float),
                ordered["cy_um"].to_numpy(float),
            )
            slot = validation.index.get_indexer(ordered.index)
            heat[slot] = full
            drop[slot] = loo
        full_rows.append(_metric_frame(validation, heat, k))
        loo_rows.append(_metric_frame(validation, drop, k))
    return pd.DataFrame(full_rows), pd.DataFrame(loo_rows)


def _summary_row(dataset: str, motif: str, group: str, fold: pd.DataFrame, method: str) -> dict:
    if fold.empty:
        auroc = precision = prev = score = np.nan
        n_regions = n_folds = 0
    else:
        auroc = float(fold["auroc_window_mean"].mean())
        precision = float(fold["precision_at_20"].mean())
        prev = float(fold["labeled_prev"].mean()) if "labeled_prev" in fold.columns else np.nan
        score = float(fold["score_top20_mean"].mean()) if "score_top20_mean" in fold.columns else np.nan
        n_regions = int(fold["n_regions_scored"].sum()) if "n_regions_scored" in fold.columns else int(fold["n_regions_topk"].sum())
        n_folds = int(len(fold))
    return {
        "dataset": dataset,
        "motif": motif,
        "feature_group": group,
        "method": method,
        "auroc_window_mean": auroc,
        "precision_at_20": precision,
        "score_top20_mean": score,
        "labeled_prev": prev,
        "n_regions_scored": n_regions,
        "n_folds": n_folds,
        "pass_window": bool(np.isfinite(auroc) and auroc >= PASS_WINDOW),
        "pass_precision_at_20": bool(np.isfinite(precision) and precision >= PASS_PRECISION_AT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--motif", default="")
    parser.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    parser.add_argument("--feature-dir", default=str(FEATURE_DIR))
    parser.add_argument("--window-dir", default=str(WINDOW_DIR))
    parser.add_argument("--bag-dir", default=str(BAG_DIR))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--out",
        default="results/pseudo_labels/mil_windows/gradcam_localisation.csv",
    )
    args = parser.parse_args()
    datasets = list(dict.fromkeys(dataset for dataset, _motif in SELECTED_MOTIF_SOURCES))
    if args.datasets:
        datasets = list(args.datasets)
    families = tuple(args.families)
    group = combo_name(families)
    rows = []
    for dataset in datasets:
        feats = pd.read_csv(Path(args.feature_dir) / f"{dataset}_panel.csv")
        wins = pd.read_csv(Path(args.window_dir) / f"{dataset}_windows_noisy.csv")
        bags = pd.read_csv(Path(args.bag_dir) / f"{dataset}_v2_noisy.csv")
        motifs = [args.motif] if args.motif else list(selected_motifs_for(dataset))
        y_index = bags.set_index(bags["region_id"].astype(str))
        for motif in motifs:
            tab = join_features_and_labels(feats, wins, motif, bags)
            y_r = pd.to_numeric(y_index[f"{motif}_label_v2"], errors="coerce")
            full, loo = evaluate_gradcam(
                tab, y_r, families, epochs=args.epochs, patience=args.patience,
                checkpoint_dir=Path(args.out).parent / "checkpoints" / dataset / motif / METHOD,
            )
            summary = _summary_row(dataset, motif, group, full, METHOD)
            loo_summary = _summary_row(dataset, motif, group, loo, f"{METHOD}_loo")
            rows.extend([summary, loo_summary])
            print(summary, flush=True)
            print(loo_summary, flush=True)
            dest = Path(args.out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

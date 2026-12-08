#!/usr/bin/env python
"""Window GNN plus a per-region feature-mask explainer.

Stage 1 trains on the region label ``Y_r`` with patient 5-fold
(``safe_patient_kfold``). The validation patients of a fold are that fold's
test regions. Early stopping uses a patient slice inside the training fold.
Stage 2 freezes the GNN and scores each validation window by ``φ_w``.
Metrics compare ``φ_w`` with ``y_w`` through ``within_region_auroc`` and
``within_region_topk``. Leave-one-out is a second score, ``window_gnn_loo``,
and does not replace ``φ_w``.

The method key is ``window_gnn``. Checkpoint files go through
``benchmark.motifs.checkpoints.window_gnn_payload``.

    python scripts/eval_window_gnn_importance.py \\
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
from benchmark.features.window_graph import window_edge_index  # noqa: E402
from benchmark.models.window_gnn import WindowGNNModel  # noqa: E402
from benchmark.motifs.checkpoints import (  # noqa: E402
    save_fold,
    window_gnn_payload,
    window_gnn_tag_matches,
)
from benchmark.motifs.gnn_explainer import explain_windows, leave_one_out_windows  # noqa: E402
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
METHOD = "window_gnn"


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
            "bag": group[feat_cols].to_numpy(np.float32),
            "edge_index": window_edge_index(
                group["cx_um"].to_numpy(float),
                group["cy_um"].to_numpy(float),
            ),
        })
    out = pd.DataFrame(rows)
    return out.set_index("region_id") if len(out) else out


def _load_fold(directory: str | Path, fold: int) -> WindowGNNModel | None:
    path = Path(directory) / f"fold{int(fold)}.pt"
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        return None
    if payload.get("kind") != "window_gnn" or payload.get("score") != "phi":
        return None
    return WindowGNNModel.from_payload(payload)


def evaluate_window_gnn(
    table: pd.DataFrame,
    y_r: pd.Series,
    families,
    seed: int = 0,
    epochs: int = 80,
    patience: int = 15,
    checkpoint_dir: str | Path | None = None,
) -> pd.DataFrame:
    """One fold table. Columns match the other localisation fold frames.

    # TODO: feature_columns(table, families). Build edge_index per region with
    #       benchmark.features.window_graph.window_edge_index on cx_um, cy_um.
    # TODO: safe_patient_kfold on Y_r, seed+k, the same way as Additive MIL.
    # TODO: fit WindowGNNModel on the training regions. Save
    #       window_gnn_payload. Skip a finished fold only when
    #       window_gnn_tag_matches says the file is this method.
    # The returned frame is the φ fold metrics. LOO fold metrics are attached
    # as ``frame.attrs["loo_folds"]`` and do not replace φ.
    """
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
        return pd.DataFrame()
    reusable = window_gnn_tag_matches(checkpoint_dir)
    rows = []
    loo_rows = []
    for k, (tr_regs, va_regs) in enumerate(folds):
        model = _load_fold(checkpoint_dir, k) if reusable and checkpoint_dir is not None else None
        if model is None:
            tr = _bags_for_split(table, feat_cols, tr_regs)
            ytr = y_r.reindex(tr.index)
            keep = ytr.isin([0.0, 1.0])
            tr, ytr = tr.loc[keep], ytr.loc[keep]
            if ytr.nunique() < 2:
                continue
            model = WindowGNNModel(
                seed=seed + k, epochs=epochs, patience=patience,
            ).fit(tr, ytr.astype(int))
            save_fold(checkpoint_dir, k, window_gnn_payload(model))
        va = table[table["region_id"].astype(str).isin(set(map(str, va_regs)))].copy()
        held = np.full(len(va), np.nan)
        loo_values = np.full(len(va), np.nan)
        for _, group in va.groupby("region_id"):
            idx = group.sort_values("window_id").index
            bag = table.loc[idx, feat_cols].to_numpy(np.float32)
            edge = window_edge_index(
                group.loc[idx, "cx_um"].to_numpy(float),
                group.loc[idx, "cy_um"].to_numpy(float),
            )
            slot = va.index.get_indexer(idx)
            held[slot] = explain_windows(model, bag, edge, seed=seed + k)
            loo_values[slot] = leave_one_out_windows(model, bag, edge)
        score = pd.Series(held, index=va.index)
        loo_score = pd.Series(loo_values, index=va.index)
        loc = within_region_auroc(va["y_w"], score, va["region_id"])
        loc.update(within_region_topk(va["y_w"], score, va["region_id"]))
        loc["fold"] = k
        rows.append(loc)
        loc_loo = within_region_auroc(va["y_w"], loo_score, va["region_id"])
        loc_loo.update(within_region_topk(va["y_w"], loo_score, va["region_id"]))
        loc_loo["fold"] = k
        loo_rows.append(loc_loo)
    frame = pd.DataFrame(rows)
    frame.attrs["loo_folds"] = pd.DataFrame(loo_rows)
    return frame


def evaluate_window_gnn_loo(
    table: pd.DataFrame,
    y_r: pd.Series,
    families,
    seed: int = 0,
    checkpoint_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fold metrics for ``s_j^LOO`` from saved ``window_gnn`` checkpoints.

    The patient split matches ``evaluate_window_gnn``. Folds without a
    ``fold{k}.pt`` are skipped. φ is not recomputed.
    """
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
    if not folds or checkpoint_dir is None:
        return pd.DataFrame()
    loo_rows = []
    for k, (_tr_regs, va_regs) in enumerate(folds):
        model = _load_fold(checkpoint_dir, k)
        if model is None:
            print(f"skip loo fold {k}: no checkpoint", flush=True)
            continue
        va = table[table["region_id"].astype(str).isin(set(map(str, va_regs)))].copy()
        loo_values = np.full(len(va), np.nan)
        for _, group in va.groupby("region_id"):
            idx = group.sort_values("window_id").index
            bag = table.loc[idx, feat_cols].to_numpy(np.float32)
            edge = window_edge_index(
                group.loc[idx, "cx_um"].to_numpy(float),
                group.loc[idx, "cy_um"].to_numpy(float),
            )
            slot = va.index.get_indexer(idx)
            loo_values[slot] = leave_one_out_windows(model, bag, edge)
        loo_score = pd.Series(loo_values, index=va.index)
        loc_loo = within_region_auroc(va["y_w"], loo_score, va["region_id"])
        loc_loo.update(within_region_topk(va["y_w"], loo_score, va["region_id"]))
        loc_loo["fold"] = k
        loo_rows.append(loc_loo)
        print(f"  loo fold {k} regions={loc_loo.get('n_regions_scored', 0)}", flush=True)
    return pd.DataFrame(loo_rows)


def _summary_row(
    dataset: str,
    motif: str,
    group: str,
    fold: pd.DataFrame,
    table: pd.DataFrame | None = None,
    method: str = METHOD,
) -> dict:
    """Mean of the five validation folds. Method name is ``window_gnn``.

    # TODO: same fields as eval_additive_mil_window_importance._summary_row
    #       (auroc_window_mean, precision_at_20, n_windows, n_labeled, pass flags).
    #       No LOO method.
    """
    if fold.empty:
        auroc = precision = prev = score = np.nan
        n_regions = n_folds = 0
    else:
        auroc = float(fold["auroc_window_mean"].mean())
        precision = float(fold["precision_at_20"].mean())
        prev = float(fold["labeled_prev"].mean()) if "labeled_prev" in fold.columns else np.nan
        score = float(fold["score_top20_mean"].mean()) if "score_top20_mean" in fold.columns else np.nan
        if "n_regions_scored" in fold.columns:
            n_regions = int(fold["n_regions_scored"].sum())
        else:
            n_regions = int(fold["n_regions_topk"].sum())
        n_folds = int(len(fold))
    row = {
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
    if table is not None:
        row["n_windows"] = int(len(table))
        row["n_labeled"] = int(table["y_w"].isin([0.0, 1.0]).sum())
    return row


def main() -> None:
    # TODO: mirror scripts/eval_additive_mil_window_importance.py main.
    #       Read the four-family panel, loop SELECTED_MOTIF_SOURCES, and write
    #       one localisation CSV whose method column is window_gnn.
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
        default="results/pseudo_labels/mil_windows/window_gnn_localisation.csv",
    )
    args = parser.parse_args()

    datasets = list(dict.fromkeys(dataset for dataset, _ in SELECTED_MOTIF_SOURCES))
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
            fold = evaluate_window_gnn(
                tab, y_r, families, epochs=args.epochs, patience=args.patience,
                checkpoint_dir=Path(args.out).parent / "checkpoints" / dataset / motif / METHOD,
            )
            summary = _summary_row(dataset, motif, group, fold, tab)
            rows.append(summary)
            print(summary, flush=True)
            loo_fold = fold.attrs.get("loo_folds", pd.DataFrame())
            if isinstance(loo_fold, pd.DataFrame) and not loo_fold.empty:
                loo_summary = _summary_row(
                    dataset, motif, group, loo_fold, tab, method="window_gnn_loo",
                )
                rows.append(loo_summary)
                print(loo_summary, flush=True)
            dest = Path(args.out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Window importance from supervised CytoCommunity plus a cell-feature explainer.

Patients are split five ways, stratified by the region pseudo-label ``Y_r``.
One shared CytoCommunity model trains on the training regions with

    L = β L_MinCut + (1 - β) BCE(p_r, Y_r).

The explainer then freezes that model and scores cells in each test region.
A window score is the mean cell score inside the same 100 µm grid used by the
other window tables. ``y_w`` is used only for ``within_region_auroc`` and
``within_region_topk``. This entry is not part of ``--method all``.

A finished supervised checkpoint (``fold{k}_run0.pt``) is loaded instead of
training that fold again. Pass ``--supervised-dir`` to the directory that
contains ``knn{k}/``.

    python scripts/eval_cytocommunity_explainer.py --knn 5
    python scripts/eval_cytocommunity_explainer.py --knn 5 \\
        --supervised-dir results/pseudo_labels/cytocommunity_supervised
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.cell_knn_graph import knn_adjacency  # noqa: E402
from benchmark.models.cytocommunity import SupervisedCytoCommunity  # noqa: E402
from benchmark.motifs.cytocommunity_explainer import explain_cells, window_importance  # noqa: E402
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402
from benchmark.motifs.window_extractor_eval import within_region_auroc, within_region_topk  # noqa: E402
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402
from scripts.eval_cytocommunity_supervised import (  # noqa: E402
    _label_paths,
    _load_regions,
    _matrix,
)

DATA_ROOT = "/autofs/bal14/zqwu/CellularTables/TME_benchmark_data"


def _supervised_checkpoint(supervised_dir: Path | None, knn: int, dataset: str, motif: str, fold_id: int) -> Path | None:
    if supervised_dir is None:
        return None
    path = supervised_dir / f"knn{knn}" / dataset / motif / f"fold{fold_id}_run0.pt"
    return path if path.is_file() else None


def _cap_regions(meta: pd.DataFrame, max_regions: int | None, seed: int) -> pd.DataFrame:
    """Keep both classes when the raw table is larger than ``max_regions``."""
    if max_regions is None or len(meta) <= max_regions:
        return meta
    rng = np.random.default_rng(seed)
    chosen = []
    for _label, group in meta.groupby("Y_r"):
        take = max(1, int(round(max_regions * len(group) / len(meta))))
        take = min(take, len(group))
        picked = rng.choice(group.index.to_numpy(), size=take, replace=False)
        chosen.append(group.loc[picked])
    out = pd.concat(chosen)
    if len(out) > max_regions:
        out = out.sample(max_regions, random_state=seed)
    return out


def _splits(meta: pd.DataFrame, n_folds: int, seed: int):
    """One patient holdout when ``n_folds`` is 1. Otherwise patient K-fold."""
    if n_folds <= 1:
        patients = (
            meta.groupby("patient_id", sort=False)["Y_r"]
            .agg(lambda values: float(pd.Series(values).mode().iloc[0]))
        )
        stratify = patients.to_numpy() if patients.nunique() > 1 else None
        try:
            train_patients, test_patients = train_test_split(
                patients.index.to_numpy(), test_size=0.2, random_state=seed, stratify=stratify,
            )
        except ValueError:
            train_patients, test_patients = train_test_split(
                patients.index.to_numpy(), test_size=0.2, random_state=seed,
            )
        train_set = set(map(str, train_patients))
        test_set = set(map(str, test_patients))
        train = meta.loc[meta["patient_id"].astype(str).isin(train_set), "region_id"].tolist()
        test = meta.loc[meta["patient_id"].astype(str).isin(test_set), "region_id"].tolist()
        return [(train, test)] if train and test else None
    return safe_patient_kfold(meta, n_folds, "patient_id", stratify_col="Y_r", seed=seed)


def evaluate_task(packs, markers, bags, windows, dataset, motif, knn, args, out_dir: Path) -> dict:
    label_col = f"{motif}_label_v2"
    y_r = pd.to_numeric(bags.set_index("region_id")[label_col], errors="coerce")
    y_r.index = y_r.index.astype(str)
    meta = bags[["region_id", "patient_id"]].drop_duplicates("region_id").copy()
    meta["region_id"] = meta["region_id"].astype(str)
    meta = meta[meta["region_id"].isin(packs)].copy()
    meta["Y_r"] = y_r.reindex(meta["region_id"]).to_numpy(float)
    meta = meta[meta["Y_r"].isin([0.0, 1.0])]
    meta = _cap_regions(meta, args.max_regions, args.seed)
    folds = _splits(meta, args.n_folds, args.seed)
    if not folds:
        print(f"skip {dataset} {motif}: no patient fold", flush=True)
        return {}
    task_dir = out_dir / dataset / motif
    task_dir.mkdir(parents=True, exist_ok=True)
    supervised_dir = None if not args.supervised_dir else Path(args.supervised_dir)
    fold_rows = []
    for fold_id, (train_regions, test_regions) in enumerate(folds):
        score_path = task_dir / f"fold{fold_id}_windows.csv"
        if score_path.exists() and not args.rerun:
            saved = pd.read_csv(score_path)
            metrics = within_region_auroc(saved["y_w"], saved["score"], saved["region_id"])
            metrics.update(within_region_topk(saved["y_w"], saved["score"], saved["region_id"]))
            metrics.update({"dataset": dataset, "motif": motif, "knn": knn, "fold": fold_id})
            fold_rows.append(metrics)
            print(f"skip existing {score_path}", flush=True)
            continue
        train_ids = [str(region_id) for region_id in train_regions if str(region_id) in packs]
        test_ids = [str(region_id) for region_id in test_regions if str(region_id) in packs]
        type_levels = sorted({
            value
            for region_id in train_ids
            for value in packs[region_id]["types"].tolist()
            if value and value != "nan"
        })
        features = {
            region_id: _matrix(packs[region_id], type_levels, markers)
            for region_id in train_ids + test_ids
        }
        model = SupervisedCytoCommunity(
            n_communities=args.n_communities,
            epochs=args.epochs,
            seed=args.seed + fold_id,
        )
        found = _supervised_checkpoint(supervised_dir, knn, dataset, motif, fold_id)
        own_ckpt = task_dir / f"fold{fold_id}_model.pt"
        if found is not None and not args.rerun:
            model.load_state_dict(torch.load(found, map_location="cpu"))
            print(f"loaded {found}", flush=True)
        elif own_ckpt.exists() and not args.rerun:
            model.load_state_dict(torch.load(own_ckpt, map_location="cpu"))
            print(f"loaded {own_ckpt}", flush=True)
        else:
            graphs = []
            for region_id in train_ids:
                label = float(y_r.get(region_id, np.nan))
                if label not in (0.0, 1.0):
                    continue
                graphs.append({
                    "x": features[region_id],
                    "xy": packs[region_id]["xy"],
                    "y": label,
                    "knn": knn,
                })
            print(
                f"start {dataset} {motif} knn={knn} fold={fold_id} train_regions={len(graphs)}",
                flush=True,
            )
            model.fit(graphs)
            torch.save(model.state_dict(), own_ckpt)
        frames = []
        for index, region_id in enumerate(test_ids, start=1):
            adjacency, _degree = knn_adjacency(packs[region_id]["xy"], k=knn)
            phi = explain_cells(
                model,
                features[region_id],
                adjacency,
                lam=args.lam,
                steps=args.steps,
                seed=args.seed + fold_id,
            )
            table = window_importance(packs[region_id]["region"], phi)
            if table.empty:
                continue
            table.insert(0, "region_id", region_id)
            frames.append(table)
            if index % 20 == 0 or index == len(test_ids):
                print(f"  explained {index}/{len(test_ids)} {dataset} {motif} fold={fold_id}", flush=True)
        if not frames:
            print(f"skip {dataset} {motif} fold={fold_id}: no test windows", flush=True)
            continue
        test_windows = pd.concat(frames, ignore_index=True)
        test_windows.insert(0, "motif", motif)
        test_windows.insert(0, "dataset", dataset)
        labeled = windows[windows["motif_id"].astype(str) == motif][["region_id", "window_id", "label"]].copy()
        labeled["region_id"] = labeled["region_id"].astype(str)
        labeled["window_id"] = labeled["window_id"].astype(int)
        labeled["y_w"] = pd.to_numeric(labeled["label"], errors="coerce")
        test_windows["window_id"] = test_windows["window_id"].astype(int)
        test_windows = test_windows.merge(
            labeled[["region_id", "window_id", "y_w"]],
            on=["region_id", "window_id"],
            how="left",
        )
        test_windows.to_csv(score_path, index=False)
        metrics = within_region_auroc(test_windows["y_w"], test_windows["score"], test_windows["region_id"])
        metrics.update(within_region_topk(test_windows["y_w"], test_windows["score"], test_windows["region_id"]))
        metrics.update({"dataset": dataset, "motif": motif, "knn": knn, "fold": fold_id})
        fold_rows.append(metrics)
        print(
            f"done {dataset} {motif} knn={knn} fold={fold_id} "
            f"auroc={metrics['auroc_window_mean']:.4f} precision@20={metrics['precision_at_20']:.4f}",
            flush=True,
        )
    return {"folds": fold_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knn", type=int, required=True)
    parser.add_argument("--n-communities", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-regions", type=int, default=None)
    parser.add_argument("--motifs", nargs="*", default=None)
    parser.add_argument("--lam", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--supervised-dir", default=None)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--out-dir",
        default=str(_CODE / "results" / "pseudo_labels" / "cytocommunity_explainer"),
    )
    args = parser.parse_args()
    pairs = [
        (dataset, motif)
        for dataset, motif in SELECTED_MOTIF_SOURCES
        if (args.datasets is None or dataset in set(args.datasets))
        and (args.motifs is None or motif in set(args.motifs))
    ]
    out_dir = Path(args.out_dir) / f"knn{args.knn}"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, list[str]] = {}
    for dataset, motif in pairs:
        by_dataset.setdefault(dataset, []).append(motif)
    metric_rows = []
    for dataset, motifs in by_dataset.items():
        print(f"start {dataset} knn={args.knn}", flush=True)
        _win_path, bag_path = _label_paths(dataset)
        bags = pd.read_csv(bag_path)
        bags["region_id"] = bags["region_id"].astype(str)
        region_limit = None
        if args.max_regions is not None:
            pieces = []
            for motif in motifs:
                column = f"{motif}_label_v2"
                piece = bags[["region_id", "patient_id", column]].drop_duplicates("region_id").copy()
                piece["Y_r"] = pd.to_numeric(piece[column], errors="coerce")
                piece = piece[piece["Y_r"].isin([0.0, 1.0])]
                pieces.append(piece[["region_id", "patient_id", "Y_r"]])
            capped = _cap_regions(pd.concat(pieces, ignore_index=True).drop_duplicates("region_id"), args.max_regions, args.seed)
            region_limit = capped["region_id"].astype(str).tolist()
            print(f"load {len(region_limit)} regions of {dataset}", flush=True)
        loaded = _load_regions(dataset, args.data_root, region_limit)
        windows = pd.read_csv(_win_path, usecols=["region_id", "window_id", "motif_id", "label"])
        for motif in motifs:
            print(f"start {dataset} {motif} knn={args.knn}", flush=True)
            result = evaluate_task(
                loaded["regions"], loaded["markers"], bags, windows,
                dataset, motif, args.knn, args, out_dir,
            )
            metric_rows.extend(result.get("folds", []))
            print(f"done {dataset} {motif} knn={args.knn}", flush=True)
        del loaded
        print(f"done {dataset} knn={args.knn}", flush=True)
    if metric_rows:
        path = out_dir / "fold_metrics.csv"
        frame = pd.DataFrame(metric_rows)
        if path.exists() and not args.rerun:
            frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
            frame = frame.drop_duplicates(["dataset", "motif", "knn", "fold"], keep="last")
        frame.to_csv(path, index=False)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()

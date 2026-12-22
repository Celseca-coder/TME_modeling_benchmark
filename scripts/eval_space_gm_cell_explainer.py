#!/usr/bin/env python
"""Cell-level SPACE-GM plus a per-cell embedding mask, scored on windows.

Patients are split five ways, stratified by the region pseudo-label ``Y_r``.
Each training subgraph is one sample. Its target is the region label of the
region it came from. The explainer freezes the GNN and the MLP, then writes
one mask per cell of each test region. A window score is the mean mask inside
the same 100 μm grid used by the other window tables. ``y_w`` is used only for
``within_region_auroc`` and ``within_region_topk``.

This entry is not part of ``--method all``. It does not call
``benchmark.models.space_gm.SpaceGMClassifier`` and does not load
``model_results/SPACE_GM_pseudo``.

    python scripts/precompute_space_gm_cell_neighborhoods.py --out-dir /path/to/cache
    python scripts/eval_space_gm_cell_explainer.py --epochs 50 --steps 50 \
        --neighborhood-cache-dir /path/to/cache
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

from benchmark.features.space_gm_cell_graph import (  # noqa: E402
    build_region_graph,
    load_neighborhood_cache,
    neighborhood_cache_path,
)
from benchmark.models.space_gm_cell import SpaceGMCellModel  # noqa: E402
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402
from benchmark.motifs.space_gm_explainer import (  # noqa: E402
    cell_embeddings,
    explain_cells,
    leave_one_out_cells,
    window_embeddings,
    window_scores,
)
from benchmark.motifs.window_extractor_eval import within_region_auroc, within_region_topk  # noqa: E402
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402
from scripts.eval_cytocommunity_supervised import _label_paths, _load_regions  # noqa: E402

DATA_ROOT = "/autofs/bal14/zqwu/CellularTables/TME_benchmark_data"


def _type_vocabulary(packs: dict, region_ids: list[str]) -> dict[str, int]:
    names = sorted({
        str(value)
        for region_id in region_ids
        for value in np.asarray(packs[region_id]["types"]).tolist()
        if value and str(value) not in {"nan", "None"}
    })
    return {name: index for index, name in enumerate(names)}


def _region_graph(
    pack: dict,
    vocabulary: dict[str, int],
    n_markers: int,
    dataset: str | None = None,
    region_id: str | None = None,
    neighborhood_cache_dir: str | None = None,
) -> dict:
    region = pack["region"]
    coordinates = region.coordinates[["x", "y"]].to_numpy(np.float64)
    n_cells = int(coordinates.shape[0])
    types = np.asarray(pack["types"])
    if types.shape[0] != n_cells:
        type_ids = np.zeros(n_cells, dtype=np.float32)
    else:
        type_ids = np.asarray(
            [vocabulary.get(str(value), 0) for value in types], dtype=np.float32,
        )
    biomarkers = np.asarray(pack["expression"], dtype=np.float32)
    if biomarkers.ndim != 2 or biomarkers.shape[0] != n_cells or biomarkers.shape[1] != n_markers:
        fixed = np.zeros((n_cells, n_markers), dtype=np.float32)
        if biomarkers.ndim == 2 and biomarkers.shape[0] == n_cells and biomarkers.shape[1] > 0:
            width = min(n_markers, biomarkers.shape[1])
            fixed[:, :width] = biomarkers[:, :width]
        biomarkers = fixed
    composition = np.zeros((n_cells, 0), dtype=np.float32)
    graph = build_region_graph(
        coordinates,
        type_ids,
        biomarkers,
        composition,
        microns_per_pixel=float(region.microns_per_pixel),
    )
    if neighborhood_cache_dir is not None:
        if dataset is None or region_id is None:
            raise ValueError("dataset and region_id are required to load neighborhood caches.")
        cache_path = neighborhood_cache_path(neighborhood_cache_dir, dataset, region_id)
        graph["neighborhood_cache"] = load_neighborhood_cache(cache_path, coordinates)
    return graph


def _load_model(path: Path, n_types: int, n_extra: int) -> SpaceGMCellModel | None:
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("kind") != "space_gm_cell":
        return None
    if int(payload.get("n_types", -1)) != n_types or int(payload.get("n_extra", -1)) != n_extra:
        return None
    model = SpaceGMCellModel(n_types, n_extra)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _fold_metrics(saved: pd.DataFrame, dataset: str, motif: str, fold_id: int) -> dict:
    metrics = within_region_auroc(saved["y_w"], saved["score"], saved["region_id"])
    metrics.update(within_region_topk(saved["y_w"], saved["score"], saved["region_id"]))
    if "score_loo" in saved.columns:
        loo_metrics = within_region_auroc(saved["y_w"], saved["score_loo"], saved["region_id"])
        loo_metrics.update(within_region_topk(saved["y_w"], saved["score_loo"], saved["region_id"]))
        metrics["auroc_loo"] = loo_metrics["auroc_window_mean"]
        metrics["precision_at_20_loo"] = loo_metrics["precision_at_20"]
    metrics.update({"dataset": dataset, "motif": motif, "fold": fold_id})
    return metrics


def evaluate_task(packs, n_markers, bags, windows, dataset, motif, args, out_dir: Path) -> dict:
    label_col = f"{motif}_label_v2"
    y_r = pd.to_numeric(bags.set_index("region_id")[label_col], errors="coerce")
    y_r.index = y_r.index.astype(str)
    meta = bags[["region_id", "patient_id"]].drop_duplicates("region_id").copy()
    meta["region_id"] = meta["region_id"].astype(str)
    meta = meta[meta["region_id"].isin(packs)].copy()
    meta["Y_r"] = y_r.reindex(meta["region_id"]).to_numpy(float)
    meta = meta[meta["Y_r"].isin([0.0, 1.0])]
    folds = safe_patient_kfold(meta, 5, "patient_id", stratify_col="Y_r", seed=args.seed)
    if not folds:
        print(f"skip {dataset} {motif}: no patient fold", flush=True)
        return {}
    fold_pairs = list(enumerate(folds))
    requested_folds = getattr(args, "fold_ids", None)
    if requested_folds is not None:
        invalid = sorted(set(requested_folds) - {fold_id for fold_id, _ in fold_pairs})
        if invalid:
            raise ValueError(f"Invalid fold ids for {dataset} {motif}: {invalid}")
        requested = set(requested_folds)
        fold_pairs = [(fold_id, split) for fold_id, split in fold_pairs if fold_id in requested]
    task_dir = out_dir / dataset / motif
    task_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    for fold_id, (train_regions, test_regions) in fold_pairs:
        score_path = task_dir / f"fold{fold_id}_windows.csv"
        emb_path = task_dir / f"fold{fold_id}_embeddings.csv"
        export_embeddings = bool(getattr(args, "export_embeddings", True))
        train_ids = [str(region_id) for region_id in train_regions if str(region_id) in packs]
        test_ids = [str(region_id) for region_id in test_regions if str(region_id) in packs]
        if score_path.exists() and not args.rerun:
            saved = pd.read_csv(score_path)
            fold_rows.append(_fold_metrics(saved, dataset, motif, fold_id))
            if export_embeddings and not emb_path.exists():
                vocabulary = _type_vocabulary(packs, train_ids)
                n_types = max(len(vocabulary), 1)
                n_extra = int(n_markers) + 2
                ckpt = task_dir / f"fold{fold_id}_model.pt"
                loaded_model = _load_model(ckpt, n_types, n_extra)
                if loaded_model is not None:
                    emb_frames = []
                    for region_id in test_ids:
                        graph = _region_graph(
                            packs[region_id],
                            vocabulary,
                            n_markers,
                            dataset,
                            region_id,
                            args.neighborhood_cache_dir,
                        )
                        if int(graph["x"].shape[0]) == 0:
                            continue
                        emb = cell_embeddings(loaded_model, graph)
                        emb_table = window_embeddings(packs[region_id]["region"], emb)
                        if emb_table.empty:
                            continue
                        emb_table.insert(0, "region_id", region_id)
                        emb_frames.append(emb_table)
                    if emb_frames:
                        emb_df = pd.concat(emb_frames, ignore_index=True)
                        emb_df["window_id"] = emb_df["window_id"].astype(int)
                        saved_attr = saved[["region_id", "window_id", "score"]].copy()
                        saved_attr["region_id"] = saved_attr["region_id"].astype(str)
                        saved_attr["window_id"] = saved_attr["window_id"].astype(int)
                        saved_attr = saved_attr.rename(columns={"score": "attribution"})
                        emb_df = emb_df.merge(saved_attr, on=["region_id", "window_id"], how="left")
                        emb_df.insert(0, "motif", motif)
                        emb_df.insert(0, "dataset", dataset)
                        emb_df.to_csv(emb_path, index=False)
                        print(f"backfilled {emb_path}", flush=True)
            print(f"skip existing {score_path}", flush=True)
            continue
        vocabulary = _type_vocabulary(packs, train_ids)
        n_types = max(len(vocabulary), 1)
        n_extra = int(n_markers) + 2
        ckpt = task_dir / f"fold{fold_id}_model.pt"
        model = None if args.rerun else _load_model(ckpt, n_types, n_extra)
        graph_ids = train_ids + test_ids if model is None else test_ids
        graphs = {
            region_id: _region_graph(
                packs[region_id],
                vocabulary,
                n_markers,
                dataset,
                region_id,
                args.neighborhood_cache_dir,
            )
            for region_id in graph_ids
        }
        if model is None:
            train_graphs = [graphs[region_id] for region_id in train_ids]
            train_labels = np.asarray([float(y_r.get(region_id, np.nan)) for region_id in train_ids])
            print(
                f"start {dataset} {motif} fold={fold_id} train_regions={len(train_graphs)}",
                flush=True,
            )
            model = SpaceGMCellModel(n_types, n_extra)
            model.epochs = int(args.epochs)
            model.fit_regions(train_graphs, train_labels, batch_size=args.batch_size)
            torch.save({
                "kind": "space_gm_cell",
                "n_types": n_types,
                "n_extra": n_extra,
                "state_dict": model.state_dict(),
            }, ckpt)
        frames = []
        emb_frames = []
        for index, region_id in enumerate(test_ids, start=1):
            graph = graphs[region_id]
            if int(graph["x"].shape[0]) == 0:
                continue
            mask = explain_cells(
                model, graph, lam=args.lam, steps=args.steps, seed=args.seed + fold_id,
            )
            loo = leave_one_out_cells(model, graph)
            table = window_scores(packs[region_id]["region"], mask, cell_loo_score=loo)
            if table.empty:
                continue
            table.insert(0, "region_id", region_id)
            frames.append(table)
            # ProtoType Learning需要导出，其他的不需要导出
            if export_embeddings:
                emb = cell_embeddings(model, graph)
                emb_table = window_embeddings(packs[region_id]["region"], emb, cell_mask=mask)
                if not emb_table.empty:
                    emb_table.insert(0, "region_id", region_id)
                    emb_frames.append(emb_table)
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
        if export_embeddings and emb_frames:
            emb_df = pd.concat(emb_frames, ignore_index=True)
            emb_df.insert(0, "motif", motif)
            emb_df.insert(0, "dataset", dataset)
            emb_df.to_csv(emb_path, index=False)
        metrics = _fold_metrics(test_windows, dataset, motif, fold_id)
        fold_rows.append(metrics)
        print(
            f"done {dataset} {motif} fold={fold_id} "
            f"auroc={metrics['auroc_window_mean']:.4f} precision@20={metrics['precision_at_20']:.4f}",
            flush=True,
        )
    return {"folds": fold_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lam", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--motifs", nargs="*", default=None)
    parser.add_argument("--fold-ids", nargs="+", type=int)
    parser.add_argument("--neighborhood-cache-dir")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--no-export-embeddings",
        dest="export_embeddings",
        action="store_false",
        help="Skip writing fold{k}_embeddings.csv for PrototypeLearning.",
    )
    parser.set_defaults(export_embeddings=True)
    parser.add_argument(
        "--out-dir",
        default=str(_CODE / "results" / "pseudo_labels" / "space_gm_cell_explainer"),
    )
    args = parser.parse_args()
    pairs = [
        (dataset, motif)
        for dataset, motif in SELECTED_MOTIF_SOURCES
        if (args.datasets is None or dataset in set(args.datasets))
        and (args.motifs is None or motif in set(args.motifs))
    ]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, list[str]] = {}
    for dataset, motif in pairs:
        by_dataset.setdefault(dataset, []).append(motif)
    metric_rows = []
    for dataset, motifs in by_dataset.items():
        print(f"start {dataset}", flush=True)
        loaded = _load_regions(dataset, args.data_root)
        _win_path, bag_path = _label_paths(dataset)
        bags = pd.read_csv(bag_path)
        bags["region_id"] = bags["region_id"].astype(str)
        windows = pd.read_csv(_win_path, usecols=["region_id", "window_id", "motif_id", "label"])
        n_markers = len(loaded["markers"])
        for motif in motifs:
            print(f"start {dataset} {motif}", flush=True)
            result = evaluate_task(
                loaded["regions"], n_markers, bags, windows, dataset, motif, args, out_dir,
            )
            metric_rows.extend(result.get("folds", []))
            print(f"done {dataset} {motif}", flush=True)
        del loaded
        print(f"done {dataset}", flush=True)
    if metric_rows:
        path = out_dir / "fold_metrics.csv"
        frame = pd.DataFrame(metric_rows)
        if path.exists() and not args.rerun:
            frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
            frame = frame.drop_duplicates(["dataset", "motif", "fold"], keep="last")
        frame.to_csv(path, index=False)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()

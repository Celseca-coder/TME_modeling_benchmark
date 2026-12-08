#!/usr/bin/env python
"""Supervised CytoCommunity window scores on the selected motif panel.

Each motif is its own task. Patients are split five ways. The shared graph
model trains on Y_r. Test windows are scored by s_w and compared with y_w.
This entry is not part of --method all.

One dataset uses one GPU. With more than one visible GPU the datasets run at
the same time, one process per GPU. A single GPU keeps the original loop.

    python scripts/eval_cytocommunity_supervised.py --knn 5
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.cell_knn_graph import knn_adjacency  # noqa: E402
from benchmark.features.cell_phenotype import cell_type_series, phenotype_matrix_fixed  # noqa: E402
from benchmark.models.cytocommunity import SupervisedCytoCommunity  # noqa: E402
from benchmark.motifs.cytocommunity_ensemble import align_soft, community_mapping  # noqa: E402
from benchmark.motifs.cytocommunity_loo import cell_loo, window_loo  # noqa: E402
from benchmark.motifs.cytocommunity_supervised import WindowReadout, window_composition  # noqa: E402
from benchmark.motifs.detect import coordinates_um  # noqa: E402
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402
from benchmark.motifs.window_extractor_eval import within_region_auroc, within_region_topk  # noqa: E402
from benchmark.utils.registry import load_dataset  # noqa: E402
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402

DATA_ROOT = "/autofs/bal14/zqwu/CellularTables/TME_benchmark_data"
EXTREME_ROOT = Path("/autofs/nas8/tywang/tjzou/PseudoLabelDatasetExtreme20")


def _label_paths(dataset: str) -> tuple[Path, Path]:
    return (
        EXTREME_ROOT / "window" / "per_dataset" / f"{dataset}_windows_noisy.csv",
        EXTREME_ROOT / "region" / "per_dataset" / f"{dataset}_v2_noisy.csv",
    )


def _load_regions(dataset_name: str, data_root: str, region_ids: list[str] | None = None) -> dict:
    dataset = load_dataset(dataset_name, data_root=data_root)
    meta = dataset.get_metadata()
    available = [
        str(region_id)
        for region_id in meta["region_id"].astype(str).tolist()
        if dataset.region_dir(str(region_id)).is_dir()
    ]
    if region_ids is not None:
        wanted = {str(region_id) for region_id in region_ids}
        available = [region_id for region_id in available if region_id in wanted]
    region_ids = available
    packed = {}
    marker_names: list[str] = []
    for index, region_id in enumerate(region_ids, start=1):
        region = dataset.load_region(region_id, normalize=False, use_cache=False)
        types = cell_type_series(region)
        type_values = np.array([], dtype=object) if types is None else types.astype(str).to_numpy()
        if region.expression is None:
            expression = np.zeros((len(region.coordinates), 0), dtype=np.float32)
            names: list[str] = []
        else:
            names = [str(column) for column in region.expression.columns]
            if not marker_names:
                marker_names = names
            aligned = region.expression.reindex(index=region.coordinates.index, columns=marker_names)
            expression = aligned.fillna(aligned.median(numeric_only=True)).fillna(0.0).to_numpy(np.float32)
        packed[region_id] = {
            "region": region,
            "xy": coordinates_um(region).astype(np.float32),
            "types": type_values,
            "expression": expression,
        }
        dataset.clear_region_cache()
        if index % 100 == 0 or index == len(region_ids):
            print(f"loaded {index}/{len(region_ids)} {dataset_name}", flush=True)
    return {"regions": packed, "markers": marker_names}


def _matrix(pack: dict, type_levels: list[str], marker_names: list[str]) -> np.ndarray:
    region = pack["region"]
    if pack["types"].shape[0] == len(region.coordinates):
        series = pd.Series(pack["types"], index=region.coordinates.index)
        region.cell_types = pd.DataFrame({"cell_type": series})
    region.expression = pd.DataFrame(
        pack["expression"], index=region.coordinates.index, columns=marker_names
    )
    return phenotype_matrix_fixed(region, type_levels, marker_names)


def _graph(pack: dict, features: np.ndarray, knn: int):
    adjacency, degree = knn_adjacency(pack["xy"], k=knn)
    return features, adjacency, degree


def _run_forward(model: SupervisedCytoCommunity, packs: dict, features: dict, knn: int, region_ids: list[str]):
    soft = {}
    hard = {}
    for region_id in region_ids:
        x, adjacency, _degree = _graph(packs[region_id], features[region_id], knn)
        assignment = model.soft_assignment(x, adjacency)
        soft[region_id] = assignment
        hard[region_id] = np.argmax(assignment, axis=1).astype(int) if len(assignment) else np.empty((0,), dtype=int)
    return soft, hard


def _fit_run(model, packs, features, knn, region_ids, labels) -> None:
    graphs = []
    for region_id in region_ids:
        label = labels.get(region_id)
        if label not in (0.0, 1.0):
            continue
        graphs.append({
            "x": features[region_id],
            "xy": packs[region_id]["xy"],
            "y": label,
            "knn": knn,
        })
    model.fit(graphs)


def _ensemble(soft_runs, hard_runs, train_ids, n_communities: int) -> dict[str, np.ndarray]:
    reference = hard_runs[0]
    ref_pool = np.concatenate([reference[region_id] for region_id in train_ids]) if train_ids else np.empty((0,), dtype=int)
    maps = []
    for hard in hard_runs:
        if hard is reference:
            maps.append(None)
            continue
        other_pool = np.concatenate([hard[region_id] for region_id in train_ids])
        maps.append(community_mapping(ref_pool, other_pool))
    averaged = {}
    region_ids = list(soft_runs[0])
    for region_id in region_ids:
        total = np.zeros_like(soft_runs[0][region_id], dtype=np.float32)
        for soft, mapping in zip(soft_runs, maps):
            if mapping is None:
                total += soft[region_id]
            else:
                total += align_soft(soft[region_id], mapping, n_communities)
        averaged[region_id] = total / len(soft_runs)
    return averaged


def _apply_mapping(labels: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    relabeled = labels.copy()
    for src, dst in mapping.items():
        relabeled[labels == int(src)] = int(dst)
    return relabeled


def _voted_labels(hard_runs, train_ids, n_communities: int) -> dict[str, np.ndarray]:
    reference = hard_runs[0]
    ref_pool = np.concatenate([reference[region_id] for region_id in train_ids])
    aligned = [reference]
    for hard in hard_runs[1:]:
        other_pool = np.concatenate([hard[region_id] for region_id in train_ids])
        mapping = community_mapping(ref_pool, other_pool)
        next_id = max(int(n_communities), int(ref_pool.max()) + 1 if ref_pool.size else int(n_communities))
        for src in np.unique(other_pool):
            if int(src) not in mapping:
                mapping[int(src)] = next_id
                next_id += 1
        aligned.append({region_id: _apply_mapping(labels, mapping) for region_id, labels in hard.items()})
    voted = {}
    for region_id in reference:
        stack = np.vstack([run[region_id] for run in aligned])
        voted[region_id] = np.array(
            [int(np.argmax(np.bincount(stack[:, index]))) for index in range(stack.shape[1])],
            dtype=int,
        )
    return voted


def _composition_table(packs, soft, region_ids) -> pd.DataFrame:
    frames = []
    for region_id in region_ids:
        table = window_composition(packs[region_id]["region"], soft[region_id])
        if table.empty:
            continue
        table.insert(0, "region_id", region_id)
        frames.append(table)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _q_matrix(table: pd.DataFrame, n_communities: int) -> np.ndarray:
    columns = [f"q_{index}" for index in range(n_communities)]
    return table[columns].to_numpy(np.float32)


def evaluate_task(packs, markers, bags, windows, dataset, motif, knn, args, out_dir: Path) -> dict:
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
    task_dir = out_dir / dataset / motif
    task_dir.mkdir(parents=True, exist_ok=True)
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
        labels = {region_id: float(y_r.get(region_id, np.nan)) for region_id in train_ids}
        soft_runs = []
        hard_runs = []
        trained: list[SupervisedCytoCommunity] = []
        for run in range(args.runs):
            ckpt = task_dir / f"fold{fold_id}_run{run}.pt"
            model = SupervisedCytoCommunity(
                n_communities=args.n_communities,
                epochs=args.epochs,
                seed=args.seed + run,
            )
            if ckpt.exists() and not args.rerun:
                model.load_state_dict(torch.load(ckpt, map_location="cpu"))
                print(f"loaded {ckpt}", flush=True)
            else:
                print(
                    f"start {dataset} {motif} knn={knn} fold={fold_id} run={run + 1}/{args.runs} "
                    f"train_regions={len(train_ids)}",
                    flush=True,
                )
                _fit_run(model, packs, features, knn, train_ids, labels)
                torch.save(model.state_dict(), ckpt)
            soft, hard = _run_forward(model, packs, features, knn, train_ids + test_ids)
            soft_runs.append(soft)
            hard_runs.append(hard)
            trained.append(model)
        averaged = _ensemble(soft_runs, hard_runs, train_ids, args.n_communities)
        train_windows = _composition_table(packs, averaged, train_ids)
        test_windows = _composition_table(packs, averaged, test_ids)
        train_y = y_r.reindex(train_windows["region_id"]).to_numpy(float)
        readout = WindowReadout(epochs=args.epochs, seed=args.seed + fold_id)
        readout.fit(_q_matrix(train_windows, args.n_communities), train_windows["region_id"].to_numpy(), train_y)
        test_windows = test_windows.copy()
        test_windows["score"] = readout.predict(_q_matrix(test_windows, args.n_communities))
        loo_frames = []
        for region_id in test_ids:
            x, adjacency, _degree = _graph(packs[region_id], features[region_id], knn)
            cell_score = cell_loo(trained, x, adjacency)
            table = window_loo(packs[region_id]["region"], cell_score)
            if table.empty:
                continue
            table.insert(0, "region_id", region_id)
            loo_frames.append(table)
        if loo_frames:
            loo_table = pd.concat(loo_frames, ignore_index=True)
            loo_table["window_id"] = loo_table["window_id"].astype(int)
            test_windows["window_id"] = test_windows["window_id"].astype(int)
            test_windows = test_windows.merge(
                loo_table[["region_id", "window_id", "score_loo"]],
                on=["region_id", "window_id"],
                how="left",
            )
        del trained
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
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
        voted = _voted_labels(hard_runs, train_ids, args.n_communities)
        cell_rows = []
        for region_id in test_ids:
            cell_ids = packs[region_id]["region"].coordinates.index.astype(str)
            cell_rows.append(pd.DataFrame({
                "dataset": dataset,
                "motif": motif,
                "region_id": region_id,
                "cell_id": cell_ids,
                "tcn": voted[region_id],
            }))
        if cell_rows:
            pd.concat(cell_rows, ignore_index=True).to_csv(task_dir / f"fold{fold_id}_cells.csv", index=False)
        metrics = within_region_auroc(test_windows["y_w"], test_windows["score"], test_windows["region_id"])
        metrics.update(within_region_topk(test_windows["y_w"], test_windows["score"], test_windows["region_id"]))
        if "score_loo" in test_windows.columns:
            loo_metrics = within_region_auroc(
                test_windows["y_w"], test_windows["score_loo"], test_windows["region_id"],
            )
            loo_metrics.update(within_region_topk(
                test_windows["y_w"], test_windows["score_loo"], test_windows["region_id"],
            ))
            metrics["auroc_loo"] = loo_metrics["auroc_window_mean"]
            metrics["precision_at_20_loo"] = loo_metrics["precision_at_20"]
        metrics.update({"dataset": dataset, "motif": motif, "knn": knn, "fold": fold_id})
        fold_rows.append(metrics)
        print(
            f"done {dataset} {motif} knn={knn} fold={fold_id} "
            f"auroc={metrics['auroc_window_mean']:.4f} precision@20={metrics['precision_at_20']:.4f}",
            flush=True,
        )
    return {"folds": fold_rows}


def _evaluate_datasets(datasets: list[tuple[str, list[str]]], args, out_dir: Path) -> list:
    metric_rows = []
    for dataset, motifs in datasets:
        print(f"start {dataset} knn={args.knn}", flush=True)
        loaded = _load_regions(dataset, args.data_root)
        _win_path, bag_path = _label_paths(dataset)
        bags = pd.read_csv(bag_path)
        bags["region_id"] = bags["region_id"].astype(str)
        windows = pd.read_csv(
            _win_path,
            usecols=["region_id", "window_id", "motif_id", "label"],
        )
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
    return metric_rows


def _visible_gpu_ids() -> list[str]:
    """Physical GPU ids this process is allowed to use. Empty means CPU."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        items = [part.strip() for part in raw.split(",") if part.strip()]
        if not items or items == ["-1"]:
            return []
        return items
    try:
        listed = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in listed.splitlines() if line.strip()]


def _assign_datasets(
    by_dataset: dict[str, list[str]],
    gpu_ids: list[str],
) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    buckets: list[list[tuple[str, list[str]]]] = [[] for _ in gpu_ids]
    for index, dataset in enumerate(by_dataset):
        buckets[index % len(gpu_ids)].append((dataset, by_dataset[dataset]))
    return [
        (gpu_id, jobs)
        for gpu_id, jobs in zip(gpu_ids, buckets)
        if jobs
    ]


def _gpu_worker(
    gpu_id: str,
    datasets: list[tuple[str, list[str]]],
    args,
    out_dir: str,
) -> list:
    # Set before the first CUDA call so this process only sees one card.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    names = [dataset for dataset, _motifs in datasets]
    print(f"gpu {gpu_id} datasets={names}", flush=True)
    return _evaluate_datasets(datasets, args, Path(out_dir))


def _write_metrics(metric_rows: list, out_dir: Path, rerun: bool) -> None:
    if not metric_rows:
        return
    path = out_dir / "fold_metrics.csv"
    frame = pd.DataFrame(metric_rows)
    if path.exists() and not rerun:
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(["dataset", "motif", "knn", "fold"], keep="last")
    frame.to_csv(path, index=False)
    print(f"Wrote {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knn", type=int, required=True)
    parser.add_argument("--n-communities", type=int, default=10)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument(
        "--out-dir",
        default=str(_CODE / "results" / "pseudo_labels" / "cytocommunity_supervised"),
    )
    args = parser.parse_args()
    pairs = [
        (dataset, motif)
        for dataset, motif in SELECTED_MOTIF_SOURCES
        if args.datasets is None or dataset in set(args.datasets)
    ]
    out_dir = Path(args.out_dir) / f"knn{args.knn}"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_dataset: dict[str, list[str]] = {}
    for dataset, motif in pairs:
        by_dataset.setdefault(dataset, []).append(motif)
    gpu_ids = _visible_gpu_ids()
    assignments = _assign_datasets(by_dataset, gpu_ids) if len(gpu_ids) > 1 else []
    if len(assignments) <= 1:
        if gpu_ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        metric_rows = _evaluate_datasets(list(by_dataset.items()), args, out_dir)
    else:
        import multiprocessing as mp

        worker_args = [
            (gpu_id, datasets, args, str(out_dir))
            for gpu_id, datasets in assignments
        ]
        print(
            "parallel "
            + ", ".join(
                f"gpu {gpu_id}: {[name for name, _motifs in datasets]}"
                for gpu_id, datasets in assignments
            ),
            flush=True,
        )
        with mp.get_context("spawn").Pool(len(worker_args)) as pool:
            parts = pool.starmap(_gpu_worker, worker_args)
        metric_rows = [row for part in parts for row in part]
    _write_metrics(metric_rows, out_dir, args.rerun)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Distribute unfinished supervised CytoCommunity folds across visible GPUs.

Example:
    python scripts/run_cytocommunity_supervised_gpus.py --knn 5 --gpus 0,1,2,3 --epochs 50

Each GPU owns one process at a time. A process loads a dataset once and runs
its assigned folds for all selected motifs. Fold output files and checkpoints
remain compatible with eval_cytocommunity_supervised.py.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402


def pending_folds(out_dir: Path, dataset: str, motifs: list[str], rerun: bool) -> dict[int, int]:
    """Map fold ID to the number of motif tasks still requiring that fold."""
    return {
        fold: sum(
            rerun or not (out_dir / dataset / motif / f"fold{fold}_windows.csv").exists()
            for motif in motifs
        )
        for fold in range(5)
    }


def assign_jobs(out_dir: Path, datasets: dict[str, list[str]], gpus: list[str], rerun: bool):
    """Keep fold outputs exclusive to one GPU; balance by unfinished motif-folds."""
    jobs: dict[str, dict[str, list[int]]] = {gpu: {} for gpu in gpus}
    loads = {gpu: 0 for gpu in gpus}
    for dataset, motifs in datasets.items():
        for fold, weight in pending_folds(out_dir, dataset, motifs, rerun).items():
            if not weight:
                continue
            gpu = min(gpus, key=lambda item: (loads[item], len(jobs[item].get(dataset, []))))
            jobs[gpu].setdefault(dataset, []).append(fold)
            loads[gpu] += weight
    return jobs


def merge_metrics(shared: Path, private: Path) -> None:
    frame = pd.read_csv(private)
    if shared.exists():
        frame = pd.concat([pd.read_csv(shared), frame], ignore_index=True)
    frame = frame.drop_duplicates(["dataset", "motif", "knn", "fold"], keep="last")
    temporary = shared.with_name(shared.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(shared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knn", type=int, required=True)
    parser.add_argument("--gpus", default="0,1,2,3", help="Comma-separated physical GPU IDs.")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--out-dir", type=Path, default=_CODE / "results/pseudo_labels/cytocommunity_supervised")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-communities", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus or len(set(gpus)) != len(gpus) or not all(gpu.isdecimal() for gpu in gpus):
        parser.error("--gpus must list distinct nonnegative GPU IDs, e.g. 0,1,2,3")
    datasets: dict[str, list[str]] = {}
    for dataset, motif in SELECTED_MOTIF_SOURCES:
        if args.datasets is None or dataset in args.datasets:
            datasets.setdefault(dataset, []).append(motif)
    output = args.out_dir / f"knn{args.knn}"
    jobs = assign_jobs(output, datasets, gpus, args.rerun)
    if not any(jobs.values()):
        print("All requested folds already have window results.", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    shared = output / "fold_metrics.csv"

    def worker(gpu: str, dataset: str, folds: list[int], private: Path) -> Path:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        command = [
            sys.executable, str(_CODE / "scripts/eval_cytocommunity_supervised.py"),
            "--knn", str(args.knn), "--datasets", dataset,
            "--folds", *(str(fold) for fold in folds),
            "--out-dir", str(args.out_dir), "--metrics-path", str(private),
        ]
        for flag, value in (
            ("--data-root", args.data_root), ("--runs", args.runs),
            ("--epochs", args.epochs), ("--n-communities", args.n_communities),
            ("--seed", args.seed),
        ):
            if value is not None:
                command.extend((flag, str(value)))
        if args.rerun:
            command.append("--rerun")
        print(f"GPU {gpu}: {dataset}, folds={folds}", flush=True)
        subprocess.run(command, env=env, check=True)
        return private

    failed = []
    with tempfile.TemporaryDirectory(prefix="cytocommunity-metrics-") as tmp:
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = {}
            for gpu, assignments in jobs.items():
                # One worker thread per GPU, one subprocess at a time on it.
                def run_gpu(gpu=gpu, assignments=assignments):
                    completed = []
                    for index, (dataset, folds) in enumerate(assignments.items()):
                        private = Path(tmp) / f"gpu{gpu}_{index}.csv"
                        try:
                            worker(gpu, dataset, folds, private)
                        except subprocess.CalledProcessError as exc:
                            return completed, exc.returncode
                        completed.append(private)
                    return completed, None

                futures[pool.submit(run_gpu)] = gpu
            for future in as_completed(futures):
                completed, error = future.result()
                # The parent is the only writer of shared metrics.
                for private in completed:
                    if private.exists():
                        merge_metrics(shared, private)
                if error is not None:
                    failed.append((futures[future], error))
    if failed:
        raise SystemExit(f"GPU workers failed: {failed}; completed fold files are resumable.")
    print(f"Finished. Metrics: {shared}", flush=True)


if __name__ == "__main__":
    main()

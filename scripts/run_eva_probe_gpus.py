#!/usr/bin/env python
"""Run EVA + Embedding Probe across datasets on available GPU headroom.

Example (four physical GPU indices; leave 4 GiB free on each):
    python scripts/run_eva_probe_gpus.py --gpus 0 1 2 3 \
        --min-free-mib 12000 --reserve-mib 4096 --batch-size 8 \
        --data-root /path/to/TME_benchmark_data --pseudo-root /path/to/Pseudo

Each dataset has its own output directory and cache namespace. The subprocess
sees only its assigned GPU as cuda:0. Free VRAM is checked before starting a
job; it is not a reservation against allocations by other users.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402

DEFAULT_DATASETS = tuple(dict.fromkeys(ds for ds, _ in SELECTED_MOTIF_SOURCES))
WORKER = Path(__file__).with_name("eval_eva_probe_window_importance.py")


def gpu_memory(gpus: list[int]) -> dict[int, tuple[int, int]]:
    """Return {physical_index: (total MiB, free MiB)} from nvidia-smi."""
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    readings: dict[int, tuple[int, int]] = {}
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        index, total, free = (int(field.strip()) for field in line.split(","))
        if index in gpus:
            readings[index] = (total, free)
    if set(readings) != set(gpus):
        raise ValueError(f"GPU indices {sorted(set(gpus) - readings.keys())} not found in nvidia-smi")
    return readings


def choose_gpu(
    readings: dict[int, tuple[int, int]],
    busy: set[int],
    min_free_mib: int,
    reserve_mib: int,
) -> int | None:
    """Prefer the most free memory, leaving a margin for other users."""
    eligible = [
        (free - reserve_mib, index)
        for index, (_total, free) in readings.items()
        if index not in busy and free >= min_free_mib and free > reserve_mib
    ]
    return max(eligible)[1] if eligible else None


def worker_command(args: argparse.Namespace, dataset: str, output_root: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(WORKER),
        "--datasets", dataset,
        "--pack", args.pack,
        "--label", args.label,
        "--data-root", args.data_root,
        "--pseudo-root", args.pseudo_root,
        "--cache-dir", str(args.cache_dir),
        "--out-dir", str(output_root / "per_dataset" / dataset),
        "--model-name", args.model_name,
        "--pool", args.pool,
        "--color-mode", args.color_mode,
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--seed", str(args.seed),
        "--layers", *(str(layer) for layer in args.layers),
    ]
    if args.window_dir:
        cmd += ["--window-dir", args.window_dir]
    if args.bag_dir:
        cmd += ["--bag-dir", args.bag_dir]
    if args.checkpoint_path:
        cmd += ["--checkpoint-path", args.checkpoint_path]
    if args.motif:
        cmd += ["--motif", args.motif]
    if args.rerun:
        cmd.append("--rerun")
    if args.rerun_cache:
        cmd.append("--rerun-cache")
    return cmd


def merge_results(root: Path, datasets: list[str], pack: str, label: str) -> None:
    """Merge completed, non-overlapping per-dataset summaries into normal filenames."""
    dest = root / f"{pack}_{label}"
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("eva_probe_fold_metrics.csv", "eva_probe_layer_summary.csv"):
        headers: list[str] | None = None
        records: list[dict[str, str]] = []
        for dataset in datasets:
            path = root / "per_dataset" / dataset / f"{pack}_{label}" / filename
            if not path.is_file():
                continue
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                if headers is None:
                    headers = list(reader.fieldnames or [])
                elif headers != list(reader.fieldnames or []):
                    raise ValueError(f"CSV headers differ in {path}")
                records.extend(reader)
        if headers:
            with (dest / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(records)
            print(f"wrote {dest / filename} ({len(records)} rows)", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, nargs="+", required=True, help="Physical nvidia-smi GPU indices.")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    p.add_argument("--min-free-mib", type=int, default=12000)
    p.add_argument("--reserve-mib", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--poll-seconds", type=float, default=30)
    p.add_argument("--max-wait-minutes", type=float, default=60)
    p.add_argument("--pack", choices=("extreme20", "tertile", "1in3", "1in5"), default="extreme20")
    p.add_argument("--label", choices=("clean", "noisy"), default="noisy")
    p.add_argument("--data-root", required=True)
    p.add_argument("--pseudo-root", required=True)
    p.add_argument("--cache-dir", type=Path, default=_CODE / "results/pseudo_labels/eva_embedding_cache")
    p.add_argument("--out-dir", type=Path, default=_CODE / "results/pseudo_labels/eva_probe")
    p.add_argument("--window-dir", default="")
    p.add_argument("--bag-dir", default="")
    p.add_argument("--model-name", default="eva02_base_patch14_224.mim_in22k")
    p.add_argument("--checkpoint-path", default="")
    p.add_argument("--layers", type=int, nargs="+", default=[3, 6, 9, 12])
    p.add_argument("--pool", choices=("cls", "mean_patch"), default="cls")
    p.add_argument("--color-mode", choices=("cell_type",), default="cell_type")
    p.add_argument("--motif", default="")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--rerun-cache", action="store_true")
    return p


def run(args: argparse.Namespace) -> int:
    if len(set(args.gpus)) != len(args.gpus) or not args.gpus:
        raise ValueError("--gpus must contain distinct physical indices")
    if args.batch_size < 1 or args.min_free_mib < 1 or args.reserve_mib < 0:
        raise ValueError("batch size and min-free-mib must be positive; reserve-mib non-negative")
    if args.poll_seconds <= 0 or args.max_wait_minutes < 0:
        raise ValueError("poll-seconds must be positive; max-wait-minutes non-negative")
    if bool(args.window_dir) != bool(args.bag_dir):
        raise ValueError("--window-dir and --bag-dir must be provided together")
    datasets = list(dict.fromkeys(args.datasets))
    invalid = set(datasets) - set(DEFAULT_DATASETS)
    if invalid:
        raise ValueError(f"Unknown selected datasets: {sorted(invalid)}")
    if args.motif and not any(
        ds in datasets and motif == args.motif for ds, motif in SELECTED_MOTIF_SOURCES
    ):
        raise ValueError(f"Motif {args.motif!r} is not selected in requested datasets")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = list(datasets)
    active: dict[int, tuple[str, subprocess.Popen, object]] = {}
    succeeded: list[str] = []
    failed: list[str] = []
    waiting_since = time.monotonic()
    try:
        while pending or active:
            for gpu, (dataset, proc, log) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                del active[gpu]
                (succeeded if code == 0 else failed).append(dataset)
                print(f"{dataset} GPU {gpu} exited {code}", flush=True)
                waiting_since = time.monotonic()

            if pending:
                readings = gpu_memory(args.gpus)
                while pending:
                    gpu = choose_gpu(readings, set(active), args.min_free_mib, args.reserve_mib)
                    if gpu is None:
                        break
                    dataset = pending.pop(0)
                    output = args.out_dir / "per_dataset" / dataset
                    output.mkdir(parents=True, exist_ok=True)
                    log = (output / "run.log").open("w")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    env["PYTHONUNBUFFERED"] = "1"
                    # Restrict the PyTorch CUDA caching allocator; CUDA contexts
                    # and non-PyTorch allocations may still exceed this budget.
                    total, free = readings[gpu]
                    budget = min(free - args.reserve_mib, int(total * 0.9))
                    env["EVA_GPU_MEMORY_FRACTION"] = str(budget / total)
                    cmd = worker_command(args, dataset, args.out_dir)
                    try:
                        proc = subprocess.Popen(cmd, cwd=_CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
                    except Exception:
                        log.close()
                        raise
                    active[gpu] = (dataset, proc, log)
                    print(f"{dataset} -> GPU {gpu}, free {free} MiB, log {output / 'run.log'}", flush=True)
                if pending and not active and (
                    time.monotonic() - waiting_since >= args.max_wait_minutes * 60
                ):
                    print(f"No GPU has enough free memory; unstarted: {pending}", file=sys.stderr)
                    failed.extend(pending)
                    pending.clear()
            if pending or active:
                time.sleep(args.poll_seconds)
    except (KeyboardInterrupt, Exception) as exc:
        print(f"Stopping child jobs after {type(exc).__name__}: {exc}", file=sys.stderr)
        for _dataset, proc, _log in active.values():
            if proc.poll() is None:
                proc.terminate()
        for _dataset, proc, log in active.values():
            proc.wait()
            log.close()
        if isinstance(exc, KeyboardInterrupt):
            return 130
        raise
    if succeeded:
        merge_results(args.out_dir, succeeded, args.pack, args.label)
    if failed:
        print(f"Failed/unstarted datasets: {failed}; see per-dataset run.log", file=sys.stderr)
    return 1 if failed else 0


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()

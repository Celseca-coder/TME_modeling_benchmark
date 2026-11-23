#!/usr/bin/env python
"""Unsupervised CytoCommunity on each region, then a window score.

One region is one graph. Nothing is trained on Y_r or y_w. The cell table
stores the voted TCN id. The window table stores the proportion of cells in
each TCN, ``prop_0`` ... ``prop_{K-1}``.

    python scripts/eval_cytocommunity_unsupervised.py --dataset bc_jackson2020
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.cell_knn_graph import knn_adjacency  # noqa: E402
from benchmark.features.cell_phenotype import phenotype_matrix  # noqa: E402
from benchmark.motifs.cytocommunity_ensemble import ensemble_labels  # noqa: E402
from benchmark.motifs.cytocommunity_window import window_scores  # noqa: E402
from benchmark.motifs.detect import coordinates_um  # noqa: E402
from benchmark.utils.registry import load_dataset  # noqa: E402

# TODO: load regions with benchmark.utils.registry.load_dataset, the same
#       entry as scripts/generate_pseudo_labels.py.
# TODO: coordinates_um -> knn_adjacency. phenotype_matrix -> X.
# TODO: ensemble_labels, then window_scores.
# TODO: write
#       results/pseudo_labels/cytocommunity/<dataset>_cell_labels.csv
#       results/pseudo_labels/cytocommunity/<dataset>_window_scores.csv
#       Do not write into the MIL checkpoint directories.
# TODO: K and k are required CLI arguments. T defaults to 20.
# TODO: this score is unsupervised. Do not register it on
#       --method all in scripts/eval_extreme20_window_importance.py.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--n-communities", type=int, required=True)
    parser.add_argument("--knn", type=int, required=True)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-regions", type=int, default=None)
    parser.add_argument(
        "--out-dir",
        default=str(_CODE / "results" / "pseudo_labels" / "cytocommunity"),
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, data_root=args.data_root)
    meta = dataset.get_metadata().copy()
    region_ids = meta["region_id"].astype(str).tolist()
    region_ids = [rid for rid in region_ids if dataset.region_dir(rid).is_dir()]
    if args.max_regions:
        region_ids = region_ids[: args.max_regions]

    cell_frames = []
    window_frames = []
    for index, region_id in enumerate(region_ids, start=1):
        region = dataset.load_region(region_id, normalize=False, use_cache=False)
        features, _channels = phenotype_matrix(region)
        print(
            f"[{index}/{len(region_ids)}] {region_id} cells={features.shape[0]}",
            flush=True,
        )
        if features.shape[0] >= 2 and features.shape[1] > 0:
            adjacency, degree = knn_adjacency(coordinates_um(region), k=args.knn)
            labels = ensemble_labels(
                features,
                adjacency,
                degree,
                n_communities=args.n_communities,
                n_runs=args.runs,
                seed=args.seed,
                epochs=args.epochs,
            )
            cell_frames.append(pd.DataFrame({
                "dataset": args.dataset,
                "region_id": region_id,
                "cell_id": region.coordinates.index.astype(str),
                "tcn": labels.astype(int),
            }))
            scores = window_scores(region, labels, n_communities=args.n_communities)
            scores.insert(0, "region_id", region_id)
            scores.insert(0, "dataset", args.dataset)
            window_frames.append(scores)
        dataset.clear_region_cache()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_path = out_dir / f"{args.dataset}_cell_labels.csv"
    window_path = out_dir / f"{args.dataset}_window_scores.csv"
    pd.concat(cell_frames, ignore_index=True).to_csv(cell_path, index=False) if cell_frames else pd.DataFrame(
        columns=["dataset", "region_id", "cell_id", "tcn"]
    ).to_csv(cell_path, index=False)
    pd.concat(window_frames, ignore_index=True).to_csv(window_path, index=False) if window_frames else pd.DataFrame(
        columns=["dataset", "region_id", "window_id", "cx_um", "cy_um", "n_cells",
                 *[f"prop_{j}" for j in range(args.n_communities)]]
    ).to_csv(window_path, index=False)
    print(f"Wrote {cell_path}", flush=True)
    print(f"Wrote {window_path}", flush=True)


if __name__ == "__main__":
    main()

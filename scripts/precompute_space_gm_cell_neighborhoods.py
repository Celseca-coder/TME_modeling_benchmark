#!/usr/bin/env python
"""Precompute fold-independent SPACE-GM cell neighborhoods on CPU.

    python scripts/precompute_space_gm_cell_neighborhoods.py \
        --out-dir /path/to/space_gm_neighborhood_cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.space_gm_cell_graph import (  # noqa: E402
    build_region_graph,
    neighborhood_cache_path,
    neighborhood_signature,
    save_neighborhood_cache,
)
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES  # noqa: E402
from scripts.eval_cytocommunity_supervised import _load_regions  # noqa: E402

DATA_ROOT = "/autofs/bal14/zqwu/CellularTables/TME_benchmark_data"


def _cache_is_valid(path: Path, coordinates: np.ndarray) -> bool:
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as cache:
        return str(cache["signature"].item()) == neighborhood_signature(coordinates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=list(dict.fromkeys(dataset for dataset, _ in SELECTED_MOTIF_SOURCES)),
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    cache_dir = Path(args.out_dir)

    for dataset in args.datasets:
        print(f"loading {dataset}", flush=True)
        regions = _load_regions(dataset, args.data_root)["regions"]
        total = len(regions)
        built = skipped = 0
        for index, (region_id, pack) in enumerate(regions.items(), start=1):
            region = pack["region"]
            coordinates = region.coordinates[["x", "y"]].to_numpy(np.float64)
            path = neighborhood_cache_path(cache_dir, dataset, str(region_id))
            if _cache_is_valid(path, coordinates):
                skipped += 1
            else:
                n_cells = int(coordinates.shape[0])
                graph = build_region_graph(
                    coordinates,
                    np.zeros(n_cells, dtype=np.float32),
                    np.zeros((n_cells, 0), dtype=np.float32),
                    np.zeros((n_cells, 0), dtype=np.float32),
                    microns_per_pixel=float(region.microns_per_pixel),
                )
                save_neighborhood_cache(path, graph)
                built += 1
            if index % 25 == 0 or index == total:
                print(
                    f"{dataset}: {index}/{total} regions "
                    f"(built={built}, reused={skipped})",
                    flush=True,
                )
        del regions
        print(f"finished {dataset}: built={built}, reused={skipped}", flush=True)


if __name__ == "__main__":
    main()

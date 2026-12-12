#!/usr/bin/env python
"""EVA + Linear Embedding Probe window importance on the selected motif panel.

One 100 µm x 100 µm window (50 µm step) is rasterized into one simulated
224 x 224 RGB image. Frozen pre-trained EVA extracts layer-wise window
embeddings ``h_{w, k}`` for ``k in K_probe`` and caches them to disk so EVA
runs only once per window.

Patient-level 5-fold CV (``safe_patient_kfold``) matches the exact split of the
other window methods. For each fold and each probed layer ``k``, a binary linear
probe ``p_w^{(k)} = sigmoid(w_k^T h_{w, k} + b_k)`` is fit on training windows
using the region label ``Y_r`` with region-averaged BCE. Test windows are scored
by ``s_w^{(k)} = p_w^{(k)}`` and evaluated against ``y_w`` via
``within_region_auroc`` and ``within_region_topk`` (requiring at least 6 labeled
windows and both classes present per test region).

    python scripts/eval_eva_probe_window_importance.py \\
        --model-name eva02_base_patch14_224.mim_in22k \\
        --layers 3 6 9 12 \\
        --pool cls \\
        --label noisy
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_CODE))

from benchmark.features.window_raster import (  # noqa: E402
    DEFAULT_CELL_RADIUS_PX,
    DEFAULT_IMAGE_SIZE,
    build_cell_type_palette,
)
from benchmark.models.eva_extractor import (  # noqa: E402
    DEFAULT_EVA_MODEL,
    DEFAULT_PROBED_LAYERS,
    FrozenEVAExtractor,
    cache_path,
    cache_tag,
    load_region_embeddings,
    save_region_embeddings,
)
from benchmark.motifs.checkpoints import (  # noqa: E402
    eva_probe_payload,
    eva_probe_tag_matches,
    save_fold,
)
from benchmark.motifs.eva_probe import (  # noqa: E402
    LinearEmbeddingProbe,
    fit_layer_probes,
    score_layer_probes,
)
from benchmark.motifs.source_select import SELECTED_MOTIF_SOURCES, selected_motifs_for  # noqa: E402
from benchmark.motifs.window_extractor_eval import (  # noqa: E402
    PASS_PRECISION_AT,
    PASS_WINDOW,
    within_region_auroc,
    within_region_topk,
)
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402

DATA_ROOT = "/autofs/bal14/zqwu/CellularTables/TME_benchmark_data"
EXTREME_ROOT = Path("/autofs/nas8/tywang/tjzou/PseudoLabelDatasetExtreme20")
TERTILE_ROOT = Path("/autofs/nas8/tywang/tjzou/PseudoNoisyDataset")
DEFAULT_CACHE_DIR = _CODE / "results" / "pseudo_labels" / "eva_embedding_cache"
METHOD = "eva_probe"


def _label_paths(pack: str, dataset: str, label: str) -> tuple[Path, Path]:
    """Resolve window-label and region-label CSV paths for a benchmark label pack.

    # TODO: support packs: 'extreme20', 'tertile', '1in3', '1in5', and 'clean'/'noisy'
    #       matching ``scripts/eval_extreme20_window_importance.py`` and
    #       ``scripts/eval_nodirect_1in3_window_importance.py``.
    """
    raise NotImplementedError("TODO: implement _label_paths")


def extract_or_load_dataset_embeddings(
    dataset_name: str,
    region_ids: Sequence[str],
    extractor: FrozenEVAExtractor | None,
    *,
    data_root: str = DATA_ROOT,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    model_name: str = DEFAULT_EVA_MODEL,
    probed_layers: Sequence[int] = DEFAULT_PROBED_LAYERS,
    pool: str = "cls",
    color_mode: str = "cell_type",
    radius_px: int = DEFAULT_CELL_RADIUS_PX,
    image_size: int = DEFAULT_IMAGE_SIZE,
    rerun_cache: bool = False,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, pd.DataFrame]]:
    """Extract and disk-cache EVA window embeddings once per region for ``dataset_name``.

    # TODO: for ``color_mode == 'cell_type'``:
    #       1) Compute ``tag = cache_tag(model_name, pool, color_mode, radius_px, image_size)``.
    #       2) Try ``load_region_embeddings(cache_path(...), expected_layers=probed_layers)``
    #          for every region in ``region_ids``.
    #       3) Only for regions missing from cache (or when ``rerun_cache=True``):
    #          load dataset via ``benchmark.utils.registry.load_dataset``, build the
    #          shared fixed palette across all regions of the dataset via
    #          ``build_cell_type_palette``, instantiate ``FrozenEVAExtractor`` lazily
    #          if ``extractor is None``, extract ``h_{w, k}``, and write to disk via
    #          ``save_region_embeddings``.
    #       4) Call ``dataset.clear_region_cache()`` after each region to bound RAM.
    # TODO: note on ``color_mode == 'expression_pca'``: PCA must be fit per fold on
    #       training regions only, so fold-specific caching must include ``fold_id``
    #       in the cache tag instead of a single dataset-global cache.
    # TODO: return ``(embeddings_by_region, meta_by_region)``.
    """
    raise NotImplementedError("TODO: implement extract_or_load_dataset_embeddings")


def _load_fold_probes(
    directory: str | Path | None,
    fold: int,
    probed_layers: Sequence[int],
) -> dict[int, LinearEmbeddingProbe] | None:
    """Reload saved ``{layer: LinearEmbeddingProbe}`` for one fold if valid.

    # TODO: load ``fold{fold}.pt`` via ``torch.load(..., map_location='cpu',
    #       weights_only=False)``, check ``kind == 'eva_probe'`` and ``score == 'probe'``,
    #       verify all ``probed_layers`` exist, and restore each probe via
    #       ``LinearEmbeddingProbe.from_payload``.
    """
    raise NotImplementedError("TODO: implement _load_fold_probes")


def evaluate_eva_probe(
    embeddings_by_region: dict[str, dict[int, np.ndarray]],
    meta_by_region: dict[str, pd.DataFrame],
    bags: pd.DataFrame,
    windows: pd.DataFrame,
    motif: str,
    probed_layers: Sequence[int] = DEFAULT_PROBED_LAYERS,
    *,
    model_name: str = DEFAULT_EVA_MODEL,
    pool: str = "cls",
    color_mode: str = "cell_type",
    seed: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 200,
    patience: int = 20,
    standardize: bool = True,
    checkpoint_dir: str | Path | None = None,
    window_out_dir: str | Path | None = None,
    rerun: bool = False,
) -> pd.DataFrame:
    """Run patient-level 5-fold CV and return per-fold, per-layer metric rows.

    # TODO: build ``meta`` with columns ``region_id, patient_id, Y_r`` from ``bags``
    #       (filtered to regions present in ``embeddings_by_region`` with ``Y_r in {0, 1}``).
    # TODO: split patients with ``safe_patient_kfold(meta, 5, 'patient_id',
    #       stratify_col='Y_r', seed=seed)`` — exact same split as other window methods.
    # TODO: check ``eva_probe_tag_matches(checkpoint_dir, ...)`` before reusing checkpoints.
    # TODO: for each fold k, (train_regions, test_regions):
    #       1) Load fold probes if reusable & not rerun; otherwise concatenate training
    #          window embeddings per layer, broadcast region labels ``Y_r`` (NOT ``y_w``),
    #          fit independent probes via ``fit_layer_probes``, and save with
    #          ``save_fold(checkpoint_dir, k, eva_probe_payload(...))``.
    #       2) Score test regions ONLY via ``score_layer_probes`` -> ``s_w^{(layer)}``.
    #       3) Join test window scores with window pseudo-labels ``y_w`` on
    #          ``(region_id, window_id)`` for this ``motif``.
    #       4) Optionally save ``fold{k}_windows.csv`` under ``window_out_dir`` with
    #          columns ``region_id, window_id, cx_um, cy_um, n_cells, y_w, score_layer{l}...``.
    #       5) For each probed layer l, compute ``within_region_auroc(y_w, s_w, region_id)``
    #          and ``within_region_topk(y_w, s_w, region_id)`` (which enforce >= 6 labeled
    #          windows and both classes present per test region).
    # TODO: return DataFrame with one row per (fold, layer).
    """
    raise NotImplementedError("TODO: implement evaluate_eva_probe")


def _layer_summary_rows(
    dataset: str,
    motif: str,
    fold_metrics: pd.DataFrame,
    model_name: str,
    pool: str,
    color_mode: str,
) -> list[dict]:
    """Aggregate 5-fold metrics per probed layer ``k`` to compare depth vs AUROC.

    # TODO: group ``fold_metrics`` by ``layer`` and average ``auroc_window_mean``,
    #       ``precision_at_20``, ``labeled_prev``, sum ``n_regions_scored``, and
    #       compute ``pass_window`` (>= PASS_WINDOW) and ``pass_precision_at_20``
    #       (>= PASS_PRECISION_AT).
    # TODO: set ``method = f'{METHOD}_layer{layer}'`` (plus ``feature_group`` tag
    #       recording ``model_name / pool / color_mode``).
    """
    raise NotImplementedError("TODO: implement _layer_summary_rows")


def main() -> None:
    """CLI entry point for EVA + Embedding Probe across selected motif tasks.

    # TODO: parse CLI arguments:
    #       --pack (extreme20|tertile|1in3|1in5), --label (clean|noisy),
    #       --datasets, --motif, --data-root, --cache-dir,
    #       --model-name, --checkpoint-path, --layers, --pool (cls|mean_patch),
    #       --color-mode (cell_type|expression_pca), --radius-px, --image-size,
    #       --batch-size, --lr, --weight-decay, --epochs, --patience, --seed,
    #       --rerun, --rerun-cache, --out-dir.
    # TODO: group SELECTED_MOTIF_SOURCES by dataset so each dataset's EVA embeddings
    #       are extracted/loaded once and reused across all its motifs.
    # TODO: loop over motifs, call ``evaluate_eva_probe``, append layer summary rows,
    #       and incrementally write:
    #       - ``<out_dir>/eva_probe_fold_metrics.csv`` (all folds x layers)
    #       - ``<out_dir>/eva_probe_layer_summary.csv`` (mean across folds per layer)
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=["extreme20", "tertile", "1in3", "1in5"], default="extreme20")
    parser.add_argument("--label", choices=["clean", "noisy"], default="noisy")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--motif", default="")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--model-name", default=DEFAULT_EVA_MODEL)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_PROBED_LAYERS))
    parser.add_argument("--pool", choices=["cls", "mean_patch"], default="cls")
    parser.add_argument("--color-mode", choices=["cell_type", "expression_pca"], default="cell_type")
    parser.add_argument("--radius-px", type=int, default=DEFAULT_CELL_RADIUS_PX)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--rerun-cache", action="store_true")
    parser.add_argument(
        "--out-dir",
        default=str(_CODE / "results" / "pseudo_labels" / "eva_probe"),
    )
    _args = parser.parse_args()
    raise NotImplementedError("TODO: wire CLI execution in scripts/eval_eva_probe_window_importance.py")


if __name__ == "__main__":
    main()

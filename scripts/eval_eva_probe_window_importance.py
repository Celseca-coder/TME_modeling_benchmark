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

from benchmark.features.cell_phenotype import cell_type_series  # noqa: E402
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
from benchmark.utils.registry import load_dataset  # noqa: E402
from benchmark.validation.splits import safe_patient_kfold  # noqa: E402

DATA_ROOT = "/inspire/ssd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/0053-zoutongjin/BaguetteSota/TME/TME_benchmark_data"
PSEUDO_ROOT = Path(
    "/inspire/ssd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/0053-zoutongjin/BaguetteSota/TME/Pseudo"
)
EXTREME_ROOT = PSEUDO_ROOT / "PseudoLabelDatasetExtreme20"
TERTILE_ROOT = PSEUDO_ROOT / "PseudoNoisyDataset"
PACK_SUBDIRS = {
    "extreme20": "PseudoLabelDatasetExtreme20",
    "tertile": "PseudoNoisyDataset",
    "1in3": "PseudoLabelDataset1in3NoDirect",
    "1in5": "PseudoLabelDataset1in5NoDirect",
}
DEFAULT_CACHE_DIR = _CODE / "results" / "pseudo_labels" / "eva_embedding_cache"
METHOD = "eva_probe"


def _label_paths(
    pack: str,
    dataset: str,
    label: str,
    pseudo_root: str | Path = PSEUDO_ROOT,
    window_dir: str | Path | None = None,
    bag_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve window-label and region-label CSV paths for a benchmark label pack."""
    suffix = "" if label == "clean" else "_noisy"
    if window_dir and bag_dir:
        return (
            Path(window_dir) / f"{dataset}_windows{suffix}.csv",
            Path(bag_dir) / f"{dataset}_v2{suffix}.csv",
        )
    if pack not in PACK_SUBDIRS:
        raise ValueError(f"unknown pack: {pack}")
    base = Path(pseudo_root)
    candidate = base / PACK_SUBDIRS[pack]
    direct_subdir = "mil_windows" if pack == "tertile" else "window"
    if candidate.is_dir():
        root = candidate
    elif (base / direct_subdir).is_dir():
        root = base
    else:
        root = candidate
    if pack == "tertile":
        if label != "noisy":
            raise ValueError("tertile pack uses PseudoNoisyDataset (label='noisy').")
        return (
            root / "mil_windows" / "per_dataset" / f"{dataset}_windows_noisy.csv",
            root / "per_dataset" / f"{dataset}_v2_noisy.csv",
        )
    return (
        root / "window" / "per_dataset" / f"{dataset}_windows{suffix}.csv",
        root / "region" / "per_dataset" / f"{dataset}_v2{suffix}.csv",
    )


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
    batch_size: int = 64,
    checkpoint_path: str | Path | None = None,
    rerun_cache: bool = False,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, pd.DataFrame], FrozenEVAExtractor | None]:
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
    if color_mode != "cell_type":
        raise NotImplementedError(
            "expression_pca requires per-fold training PCA; use fold-scoped extraction."
        )
    layers = tuple(sorted(set(int(k) for k in probed_layers)))
    tag = cache_tag(model_name, pool, color_mode, radius_px=radius_px, image_size=image_size)
    embeddings_by_region: dict[str, dict[int, np.ndarray]] = {}
    meta_by_region: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for rid in map(str, region_ids):
        cpath = cache_path(cache_dir, dataset_name, rid, tag)
        loaded = None if rerun_cache else load_region_embeddings(cpath, expected_layers=layers)
        if loaded is not None:
            embs, meta, _cfg = loaded
            embeddings_by_region[rid] = embs
            meta_by_region[rid] = meta
        else:
            missing.append(rid)
    if not missing:
        return embeddings_by_region, meta_by_region, extractor
    ds = load_dataset(dataset_name, data_root=data_root)
    all_rids = [rid for rid in ds.all_region_ids if ds.region_dir(rid).is_dir()]
    # 在整个数据集上一次性收集所有细胞类型，确保调色板跨折/跨区域完全固定共享
    all_types: set[str] = set()
    for rid in all_rids:
        region = ds.load_region(rid, normalize=False, use_cache=False)
        series = cell_type_series(region)
        if series is not None:
            all_types.update(series.dropna().astype(str).tolist())
        ds.clear_region_cache()
    palette = build_cell_type_palette(all_types)
    if extractor is None:
        extractor = FrozenEVAExtractor(
            model_name=model_name,
            probed_layers=layers,
            pool=pool,
            batch_size=batch_size,
            checkpoint_path=checkpoint_path,
        )
    cfg = {
        "model_name": model_name,
        "pool": pool,
        "color_mode": color_mode,
        "radius_px": int(radius_px),
        "image_size": int(image_size),
        "layers": list(layers),
        "palette": palette,
    }
    for idx, rid in enumerate(missing, start=1):
        if not ds.region_dir(rid).is_dir():
            continue
        region = ds.load_region(rid, normalize=False, use_cache=False)
        embs, meta = extractor.extract_region(
            region, palette=palette, image_size=image_size, radius_px=radius_px,
        )
        cpath = cache_path(cache_dir, dataset_name, rid, tag)
        save_region_embeddings(cpath, embs, meta, cfg)
        embeddings_by_region[rid] = embs
        meta_by_region[rid] = meta
        ds.clear_region_cache()
        if idx % 20 == 0 or idx == len(missing):
            print(f"  cached EVA {idx}/{len(missing)} {dataset_name} ({rid})", flush=True)
    return embeddings_by_region, meta_by_region, extractor

def _concat_split_windows(
    region_ids: Sequence[str],
    embeddings_by_region: dict[str, dict[int, np.ndarray]],
    meta_by_region: dict[str, pd.DataFrame],
    probed_layers: Sequence[int],
    y_r_map: pd.Series,
    patient_map: pd.Series,
) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
    meta_parts = []
    layer_parts: dict[int, list[np.ndarray]] = {int(k): [] for k in probed_layers}
    for rid in map(str, region_ids):
        if rid not in embeddings_by_region or rid not in meta_by_region:
            continue
        m = meta_by_region[rid]
        if m.empty:
            continue
        part = m.copy()
        part.insert(0, "region_id", rid)
        part["patient_id"] = str(patient_map.get(rid, rid))
        part["Y_r"] = float(y_r_map.get(rid, np.nan))
        meta_parts.append(part)
        for k in probed_layers:
            layer_parts[int(k)].append(embeddings_by_region[rid][int(k)])
    if not meta_parts:
        empty_embs = {int(k): np.zeros((0, 0), dtype=np.float32) for k in probed_layers}
        return empty_embs, pd.DataFrame(columns=["region_id", "window_id", "cx_um", "cy_um", "n_cells", "patient_id", "Y_r"])
    merged_meta = pd.concat(meta_parts, ignore_index=True)
    merged_embs = {int(k): np.concatenate(layer_parts[int(k)], axis=0) for k in probed_layers}
    return merged_embs, merged_meta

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
    if directory is None:
        return None
    path = Path(directory) / f"fold{int(fold)}.pt"
    if not path.is_file():
        return None
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, dict) or payload.get("kind") != "eva_probe":
        return None
    raw_probes = payload.get("probes", {})
    needed = [int(k) for k in probed_layers]
    if not all(k in raw_probes for k in needed):
        return None
    return {k: LinearEmbeddingProbe.from_payload(raw_probes[k]) for k in needed}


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
    layers = tuple(sorted(set(int(k) for k in probed_layers)))
    bags_df = bags.drop_duplicates("region_id").copy()
    bags_df["region_id"] = bags_df["region_id"].astype(str)
    y_r = pd.to_numeric(bags_df.set_index("region_id")[f"{motif}_label_v2"], errors="coerce")
    patient_map = bags_df.set_index("region_id")["patient_id"].astype(str)
    meta = bags_df[["region_id", "patient_id"]].dropna(subset=["patient_id"]).copy()
    meta = meta[meta["region_id"].isin(embeddings_by_region)].copy()
    meta["Y_r"] = y_r.reindex(meta["region_id"]).to_numpy(float)
    meta = meta[meta["Y_r"].isin([0.0, 1.0])].copy()
    folds = safe_patient_kfold(meta, 5, "patient_id", stratify_col="Y_r", seed=seed)
    if not folds:
        return pd.DataFrame()
    # 窗口伪标签 y_w：仅用于测试集评测
    w_lab = windows[windows["motif_id"].astype(str) == str(motif)][
        ["region_id", "window_id", "label"]
    ].copy()
    w_lab["region_id"] = w_lab["region_id"].astype(str)
    w_lab["window_id"] = w_lab["window_id"].astype(int)
    w_lab["y_w"] = pd.to_numeric(w_lab["label"], errors="coerce")
    reusable = (not rerun) and eva_probe_tag_matches(
        checkpoint_dir,
        model_name=model_name,
        probed_layers=layers,
        pool=pool,
        color_mode=color_mode,
    )
    records: list[dict] = []
    for fold_id, (train_regions, test_regions) in enumerate(folds):
        probes = _load_fold_probes(checkpoint_dir, fold_id, layers) if reusable else None
        if probes is None:
            tr_embs, tr_meta = _concat_split_windows(
                train_regions, embeddings_by_region, meta_by_region, layers, y_r, patient_map,
            )
            if tr_meta.empty or tr_meta["Y_r"].dropna().nunique() < 2:
                continue
            probes = fit_layer_probes(
                tr_embs,
                region_ids=tr_meta["region_id"].to_numpy(),
                y_r=tr_meta["Y_r"].to_numpy(float),
                patient_ids=tr_meta["patient_id"].to_numpy(),
                probed_layers=layers,
                lr=lr,
                weight_decay=weight_decay,
                epochs=epochs,
                patience=patience,
                standardize=standardize,
                seed=seed + fold_id,
            )
            save_fold(
                checkpoint_dir,
                fold_id,
                eva_probe_payload(probes, model_name=model_name, pool=pool, color_mode=color_mode),
            )
        te_embs, te_meta = _concat_split_windows(
            test_regions, embeddings_by_region, meta_by_region, layers, y_r, patient_map,
        )
        if te_meta.empty:
            continue
        scores_by_layer = score_layer_probes(probes, te_embs)
        for layer in layers:
            te_meta[f"score_layer{layer}"] = scores_by_layer[layer]
        te_meta["window_id"] = te_meta["window_id"].astype(int)
        te_eval = te_meta.merge(
            w_lab[["region_id", "window_id", "y_w"]],
            on=["region_id", "window_id"],
            how="left",
        )
        if window_out_dir is not None:
            w_dir = Path(window_out_dir)
            w_dir.mkdir(parents=True, exist_ok=True)
            te_eval.to_csv(w_dir / f"fold{fold_id}_windows.csv", index=False)
        for layer in layers:
            col = f"score_layer{layer}"
            rec = within_region_auroc(te_eval["y_w"], te_eval[col], te_eval["region_id"])
            rec.update(within_region_topk(te_eval["y_w"], te_eval[col], te_eval["region_id"]))
            rec["fold"] = int(fold_id)
            rec["layer"] = int(layer)
            rec["n_windows"] = int(len(te_eval))
            rec["n_labeled"] = int(te_eval["y_w"].isin([0.0, 1.0]).sum())
            records.append(rec)
    return pd.DataFrame(records)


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
    if fold_metrics.empty:
        return []
    feature_group = f"eva:{model_name}|pool={pool}|color={color_mode}"
    rows: list[dict] = []
    for layer, sub in fold_metrics.groupby("layer", sort=True):
        auroc = float(sub["auroc_window_mean"].mean())
        prec = float(sub["precision_at_20"].mean())
        prev = float(sub["labeled_prev"].mean()) if "labeled_prev" in sub.columns else np.nan
        score_top20 = float(sub["score_top20_mean"].mean()) if "score_top20_mean" in sub.columns else np.nan
        n_regions = int(sub["n_regions_scored"].sum())
        rows.append({
            "dataset": dataset,
            "motif": motif,
            "feature_group": feature_group,
            "method": f"{METHOD}_layer{int(layer)}",
            "layer": int(layer),
            "n_windows": int(sub["n_windows"].sum()),
            "n_labeled": int(sub["n_labeled"].sum()),
            "auroc_window_mean": auroc,
            "precision_at_20": prec,
            "score_top20_mean": score_top20,
            "labeled_prev": prev,
            "n_regions_scored": n_regions,
            "n_folds": int(len(sub)),
            "pass_window": bool(np.isfinite(auroc) and auroc >= PASS_WINDOW),
            "pass_precision_at_20": bool(np.isfinite(prec) and prec >= PASS_PRECISION_AT),
        })
    return rows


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
    parser.add_argument("--pseudo-root", default=str(PSEUDO_ROOT))
    parser.add_argument("--window-dir", default="")
    parser.add_argument("--bag-dir", default="")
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
    args = parser.parse_args()
    datasets = list(dict.fromkeys(ds for ds, _m in SELECTED_MOTIF_SOURCES))
    if args.datasets:
        datasets = list(args.datasets)

    out_dir = Path(args.out_dir) / f"{args.pack}_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor: FrozenEVAExtractor | None = None
    all_folds: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for dataset in datasets:
        win_path, bag_path = _label_paths(
            args.pack,
            dataset,
            args.label,
            pseudo_root=args.pseudo_root,
            window_dir=args.window_dir or None,
            bag_dir=args.bag_dir or None,
        )
        bags = pd.read_csv(bag_path)
        bags["region_id"] = bags["region_id"].astype(str)
        windows = pd.read_csv(win_path, usecols=["region_id", "window_id", "motif_id", "label"])
        region_ids = sorted(bags["region_id"].unique().tolist())

        # 每个数据集只提取/加载一次 EVA embedding，供该数据集下所有 motif 共享
        embs_by_reg, meta_by_reg, extractor = extract_or_load_dataset_embeddings(
            dataset,
            region_ids,
            extractor,
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            model_name=args.model_name,
            probed_layers=args.layers,
            pool=args.pool,
            color_mode=args.color_mode,
            radius_px=args.radius_px,
            image_size=args.image_size,
            batch_size=args.batch_size,
            checkpoint_path=args.checkpoint_path,
            rerun_cache=args.rerun_cache,
        )

        motifs = [args.motif] if args.motif else list(selected_motifs_for(dataset))
        for motif in motifs:
            fold_df = evaluate_eva_probe(
                embs_by_reg,
                meta_by_reg,
                bags,
                windows,
                motif,
                probed_layers=args.layers,
                model_name=args.model_name,
                pool=args.pool,
                color_mode=args.color_mode,
                seed=args.seed,
                lr=args.lr,
                weight_decay=args.weight_decay,
                epochs=args.epochs,
                patience=args.patience,
                checkpoint_dir=out_dir / "checkpoints" / dataset / motif / METHOD,
                window_out_dir=out_dir / "windows" / dataset / motif,
                rerun=args.rerun,
            )
            if not fold_df.empty:
                fold_df.insert(0, "motif", motif)
                fold_df.insert(0, "dataset", dataset)
                all_folds.append(fold_df)
                rows = _layer_summary_rows(
                    dataset, motif, fold_df, args.model_name, args.pool, args.color_mode,
                )
                summary_rows.extend(rows)
                for row in rows:
                    print(row, flush=True)

            if all_folds:
                pd.concat(all_folds, ignore_index=True).to_csv(
                    out_dir / "eva_probe_fold_metrics.csv", index=False
                )
            if summary_rows:
                pd.DataFrame(summary_rows).to_csv(
                    out_dir / "eva_probe_layer_summary.csv", index=False
                )

    print(f"wrote results under {out_dir}", flush=True)


if __name__ == "__main__":
    main()

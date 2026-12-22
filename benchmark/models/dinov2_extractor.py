"""Frozen pre-trained DINOv2 ViT feature extractor and disk embedding cache.

This is the RGB drop-in for the EVA probe pipeline on ``interpreter/probe``.
Rasterization stays in ``benchmark.features.window_raster``. DINOv2 uses
ImageNet channel mean and standard deviation.

Loads DINOv2 ``ViT-B/14`` in ``eval`` mode with all parameters frozen, extracts
layer-wise window embeddings ``h_{w, k}`` for each probed Transformer block
``k in K_probe = {3, 6, 9, 12}`` using either the ``[CLS]`` token or patch mean
pooling after DINOv2's final LayerNorm, and caches ``h_{w, k}`` to disk so
DINOv2 runs only once per window. Default width is ``d_dino = 768``.

DINOv2 official weights were trained at 518 px. The current raster canvas is
224 px, so the loader must interpolate positional embeddings. At 224 px with
patch size 14, ``N = (224/14)^2 = 256``.

.. math::

    Z_{w, 0} &= [z_{\\text{cls}};\\; x_p^1 E;\\; \\dots;\\; x_p^N E] + E_{\\text{pos}} \\\\
    Z_{w, k} &= \\operatorname{TransformerBlock}_k(Z_{w, k-1}), \\qquad k = 1, \\dots, L \\\\
    h_{w, k} &= \\operatorname{LN}\\!\\left(Z_{w, k}^{[0]}\\right) \\quad \\text{or} \\quad
                \\frac{1}{N} \\sum_{n=1}^{N} \\operatorname{LN}\\!\\left(Z_{w, k}^{[n]}\\right)
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import json
import os
import re
import tempfile

import numpy as np
import pandas as pd
import torch

from benchmark.data.dataset import RegionData
from benchmark.features.window_raster import (
    DEFAULT_BACKGROUND_RGB,
    DEFAULT_CELL_RADIUS_PX,
    DEFAULT_IMAGE_SIZE,
    rasterize_region_windows,
)
from benchmark.models.window_gnn import _resolve_device

DEFAULT_DINOV2_MODEL = "vit_base_patch14_dinov2.lvd142m"
# ViT-B has 12 blocks. Probe the same four depths as EVA: 3/6/9/12.
DEFAULT_PROBED_LAYERS: tuple[int, ...] = (3, 6, 9, 12)
DEFAULT_EMBED_DIM = 768
VALID_POOL_MODES = ("cls", "mean_patch")

# DINOv2 / ImageNet normalization. Do not reuse EVA_CHANNEL_MEAN / EVA_CHANNEL_STD.
DINOV2_CHANNEL_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DINOV2_CHANNEL_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class FrozenDINOv2Extractor:
    """Frozen pre-trained DINOv2 ViT wrapper that extracts multi-layer window embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV2_MODEL,
        probed_layers: Sequence[int] = DEFAULT_PROBED_LAYERS,
        pool: str = "cls",
        batch_size: int = 32,
        device: str = "auto",
        checkpoint_path: str | Path | None = None,
        pretrained: bool = True,
        image_size: int = DEFAULT_IMAGE_SIZE,
        backbone: torch.nn.Module | None = None,
    ) -> None:
        if pool not in VALID_POOL_MODES:
            raise ValueError(f"pool must be one of {VALID_POOL_MODES}, got {pool!r}")
        self.model_name = str(model_name)
        self.probed_layers = tuple(sorted(set(int(k) for k in probed_layers)))
        self.pool = str(pool)
        self.batch_size = int(batch_size)
        self.device = _resolve_device(device)
        frac_key = (
            "DINOV2_GPU_MEMORY_FRACTION"
            if "DINOV2_GPU_MEMORY_FRACTION" in os.environ
            else "EVA_GPU_MEMORY_FRACTION"
        )
        if self.device.type == "cuda" and frac_key in os.environ:
            fraction = float(os.environ[frac_key])
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"{frac_key} must be in (0, 1]")
            # `_resolve_device("auto")` returns unindexed `cuda`; the allocator API
            # requires an explicit GPU index (or the current device).
            device_index = self.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(fraction, device=int(device_index))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.pretrained = bool(pretrained)
        self.image_size = int(image_size)
        self._model: torch.nn.Module | None = None
        self.embed_dim: int | None = None
        self.num_layers: int | None = None
        self.num_prefix_tokens: int = 1
        self.channel_mean: tuple[float, float, float] = DINOV2_CHANNEL_MEAN
        self.channel_std: tuple[float, float, float] = DINOV2_CHANNEL_STD

        if backbone is not None:
            model = backbone
        else:
            import timm

            use_pretrained = self.pretrained and (self.checkpoint_path is None)
            try:
                model = timm.create_model(
                    self.model_name,
                    pretrained=use_pretrained,
                    num_classes=0,
                    img_size=self.image_size,
                )
            except TypeError:
                model = timm.create_model(
                    self.model_name,
                    pretrained=use_pretrained,
                    num_classes=0,
                    dynamic_img_size=True,
                )
            if self.checkpoint_path is not None:
                try:
                    raw = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                except TypeError:
                    raw = torch.load(self.checkpoint_path, map_location="cpu")
                state = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
                model.load_state_dict(state, strict=False)
            data_cfg = timm.data.resolve_model_data_config(model)
            if "mean" in data_cfg and "std" in data_cfg:
                self.channel_mean = tuple(float(x) for x in data_cfg["mean"])
                self.channel_std = tuple(float(x) for x in data_cfg["std"])

        if not hasattr(model, "blocks"):
            raise ValueError(f"Model {self.model_name!r} does not expose Transformer `.blocks`.")
        if not hasattr(model, "norm"):
            raise ValueError(f"Model {self.model_name!r} does not expose final LayerNorm `.norm`.")
        self.num_layers = int(len(model.blocks))
        self.embed_dim = int(getattr(model, "embed_dim", getattr(model, "num_features", 0)))
        if self.embed_dim <= 0:
            raise ValueError(f"Model {self.model_name!r} does not expose a positive embed_dim.")
        self.num_prefix_tokens = int(getattr(model, "num_prefix_tokens", 1))
        for k in self.probed_layers:
            if k < 1 or k > self.num_layers:
                raise ValueError(f"Probed layer {k} out of range [1, {self.num_layers}].")
        for param in model.parameters():
            param.requires_grad_(False)
        model.eval()
        self._model = model.to(self.device)

    def _aggregate_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Apply final LayerNorm, then CLS or patch-mean pooling."""
        assert self._model is not None
        tokens = self._model.norm(tokens)
        if self.pool == "cls":
            return tokens[:, 0, :]
        num_prefix = int(getattr(self._model, "num_prefix_tokens", self.num_prefix_tokens))
        return tokens[:, num_prefix:, :].mean(dim=1)

    @torch.no_grad()
    def extract_batch(
        self,
        images: np.ndarray | torch.Tensor,
    ) -> dict[int, np.ndarray]:
        """Run frozen DINOv2 on ``(B, 3, H, W)`` images and return ``{k: (B, d)}``."""
        assert self._model is not None and self.embed_dim is not None
        self._model.eval()
        if isinstance(images, torch.Tensor):
            total = int(images.shape[0])
            height, width = int(images.shape[-2]), int(images.shape[-1])
        else:
            images = np.asarray(images, dtype=np.float32)
            total = int(images.shape[0])
            if total:
                height, width = int(images.shape[-2]), int(images.shape[-1])
            else:
                height = width = self.image_size
        if total == 0:
            return {k: np.zeros((0, self.embed_dim), dtype=np.float32) for k in self.probed_layers}
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected images of size {self.image_size}x{self.image_size}, got {height}x{width}."
            )
        if height % 14 != 0 or width % 14 != 0:
            raise ValueError(f"Image size {height}x{width} must be divisible by 14.")

        collected: dict[int, list[np.ndarray]] = {k: [] for k in self.probed_layers}
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_module, _inp, output):
                out = output[0] if isinstance(output, (tuple, list)) else output
                captured[layer_idx] = out.detach()
            return _hook

        try:
            for k in self.probed_layers:
                handles.append(self._model.blocks[k - 1].register_forward_hook(_make_hook(k)))
            for start in range(0, total, self.batch_size):
                end = min(start + self.batch_size, total)
                batch = images[start:end]
                if not isinstance(batch, torch.Tensor):
                    batch = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
                batch = batch.to(self.device, dtype=torch.float32, non_blocking=True)
                captured.clear()
                if hasattr(self._model, "forward_features"):
                    self._model.forward_features(batch)
                else:
                    self._model(batch)
                for k in self.probed_layers:
                    agg = self._aggregate_tokens(captured[k])
                    collected[k].append(agg.detach().cpu().numpy().astype(np.float32, copy=False))
        finally:
            for h in handles:
                h.remove()
        return {k: np.concatenate(collected[k], axis=0) for k in self.probed_layers}

    def extract_region(
        self,
        region: RegionData,
        palette: dict[str, tuple[float, float, float]] | None = None,
        *,
        cell_colors_rgb: np.ndarray | None = None,
        image_size: int = DEFAULT_IMAGE_SIZE,
        radius_px: int = DEFAULT_CELL_RADIUS_PX,
        background: tuple[float, float, float] = DEFAULT_BACKGROUND_RGB,
    ) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
        """Rasterize all non-empty windows of a region and extract ``{k: (K, d)}``."""
        images, meta = rasterize_region_windows(
            region,
            palette=palette,
            cell_colors_rgb=cell_colors_rgb,
            image_size=image_size,
            radius_px=radius_px,
            background=background,
            normalize=True,
            mean=self.channel_mean,
            std=self.channel_std,
        )
        embeddings = self.extract_batch(images)
        return embeddings, meta


def cache_tag(
    model_name: str,
    pool: str,
    color_mode: str,
    radius_px: int = DEFAULT_CELL_RADIUS_PX,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> str:
    """Deterministic filesystem-safe cache identifier for a raster + DINOv2 config."""
    safe_model = re.sub(r"[^A-Za-z0-9_-]+", "_", str(model_name)).strip("_")
    return (
        f"dinov2_{safe_model}__pool-{pool}__color-{color_mode}"
        f"__r{int(radius_px)}__img{int(image_size)}"
    )


def cache_path(
    cache_dir: str | Path,
    dataset: str,
    region_id: str,
    tag: str,
) -> Path:
    """Path to one cached region embedding file: ``<cache_dir>/<tag>/<dataset>/<region_id>.npz``."""
    return Path(cache_dir) / str(tag) / str(dataset) / f"{region_id}.npz"


def save_region_embeddings(
    path: str | Path,
    embeddings_by_layer: dict[int, np.ndarray],
    meta: pd.DataFrame,
    config: dict,
) -> Path:
    """Persist ``h_{w, k}`` and window metadata to disk so DINOv2 runs only once per window."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "layers": np.asarray(sorted(int(k) for k in embeddings_by_layer), dtype=np.int32),
        "window_id": meta["window_id"].to_numpy(dtype=np.int64) if len(meta) else np.zeros(0, dtype=np.int64),
        "cx_um": meta["cx_um"].to_numpy(dtype=np.float64) if len(meta) else np.zeros(0, dtype=np.float64),
        "cy_um": meta["cy_um"].to_numpy(dtype=np.float64) if len(meta) else np.zeros(0, dtype=np.float64),
        "n_cells": meta["n_cells"].to_numpy(dtype=np.int64) if len(meta) else np.zeros(0, dtype=np.int64),
        "config_json": np.asarray(json.dumps(config, sort_keys=True)),
    }
    for k, arr in embeddings_by_layer.items():
        arrays[f"layer_{int(k)}"] = np.asarray(arr, dtype=np.float32)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_dinov2_", suffix=".npz", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return dest


def load_region_embeddings(
    path: str | Path,
    expected_layers: Sequence[int] | None = None,
) -> tuple[dict[int, np.ndarray], pd.DataFrame, dict] | None:
    """Load cached ``(embeddings_by_layer, meta, config)`` if valid; else return ``None``."""
    src = Path(path)
    if not src.is_file():
        return None
    try:
        with np.load(src, allow_pickle=False) as data:
            saved_layers = [int(k) for k in data["layers"].tolist()]
            if expected_layers is not None:
                needed = {int(k) for k in expected_layers}
                if not needed.issubset(set(saved_layers)):
                    return None
                target_layers = sorted(needed)
            else:
                target_layers = sorted(saved_layers)
            embeddings = {
                k: np.asarray(data[f"layer_{k}"], dtype=np.float32)
                for k in target_layers
            }
            meta = pd.DataFrame({
                "window_id": data["window_id"].astype(np.int64),
                "cx_um": data["cx_um"].astype(np.float64),
                "cy_um": data["cy_um"].astype(np.float64),
                "n_cells": data["n_cells"].astype(np.int64),
            })
            config = json.loads(str(data["config_json"].item()))
    except Exception:
        return None
    return embeddings, meta, config

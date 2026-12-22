"""Unit tests for DINOv2 + Embedding Probe."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.data.dataset import RegionData


def _synthetic_region(region_id: str = "r0") -> RegionData:
    coords = pd.DataFrame(
        {"x": [10.0, 40.0, 90.0, 140.0], "y": [10.0, 50.0, 90.0, 140.0]},
        index=[0, 1, 2, 3],
    )
    coords.index.name = "cell_id"
    expr = pd.DataFrame(
        {"CD8": [1.0, 0.1, 0.9, 0.2], "CK": [0.1, 1.0, 0.2, 0.8], "CD68": [0.2, 0.2, 0.8, 0.1]},
        index=coords.index,
    )
    ct = pd.DataFrame({"cell_type": ["CD8", "Tumor", "Macrophage", "Tumor"]}, index=coords.index)
    return RegionData(
        region_id=region_id,
        coordinates=coords,
        expression=expr,
        cell_types=ct,
        microns_per_pixel=1.0,
    )


class DINOv2ProbeTest(unittest.TestCase):
    def test_rasterize_uses_imagenet_normalization(self):
        from benchmark.features.window_raster import (
            DEFAULT_IMAGE_SIZE,
            EVA_CHANNEL_MEAN,
            EVA_CHANNEL_STD,
            build_cell_type_palette,
            rasterize_region_windows,
        )
        from benchmark.models.dinov2_extractor import DINOV2_CHANNEL_MEAN, DINOV2_CHANNEL_STD

        region = _synthetic_region()
        palette = build_cell_type_palette(["CD8", "Tumor", "Macrophage"])
        dino_images, meta = rasterize_region_windows(
            region,
            palette,
            normalize=True,
            mean=DINOV2_CHANNEL_MEAN,
            std=DINOV2_CHANNEL_STD,
        )
        eva_images, _ = rasterize_region_windows(
            region,
            palette,
            normalize=True,
            mean=EVA_CHANNEL_MEAN,
            std=EVA_CHANNEL_STD,
        )
        self.assertEqual(dino_images.ndim, 4)
        self.assertEqual(dino_images.shape[1:], (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        self.assertEqual(len(dino_images), len(meta))
        self.assertFalse(np.allclose(dino_images, eva_images))

    def test_embedding_cache_round_trip(self):
        from benchmark.models.dinov2_extractor import load_region_embeddings, save_region_embeddings

        embs = {
            3: np.ones((4, 768), dtype=np.float32),
            6: np.full((4, 768), 2.0, dtype=np.float32),
            9: np.full((4, 768), 3.0, dtype=np.float32),
            12: np.full((4, 768), 4.0, dtype=np.float32),
        }
        meta = pd.DataFrame({
            "window_id": [0, 1, 2, 3],
            "cx_um": [50.0, 100.0, 50.0, 100.0],
            "cy_um": [50.0, 50.0, 100.0, 100.0],
            "n_cells": [3, 2, 5, 1],
        })
        cfg = {"model_name": "dummy", "pool": "cls", "color_mode": "cell_type"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r0.npz"
            save_region_embeddings(path, embs, meta, cfg)
            loaded = load_region_embeddings(path, expected_layers=(3, 6, 9, 12))
            self.assertIsNotNone(loaded)
            loaded_embs, loaded_meta, loaded_cfg = loaded
            for k in (3, 6, 9, 12):
                self.assertEqual(loaded_embs[k].shape, (4, 768))
                np.testing.assert_allclose(loaded_embs[k], embs[k])
            self.assertEqual(loaded_meta["window_id"].tolist(), [0, 1, 2, 3])
            self.assertEqual(loaded_cfg["pool"], "cls")
            self.assertIsNone(load_region_embeddings(path, expected_layers=(3, 6, 9, 11)))

    def test_linear_probe_reuses_eva_probe(self):
        from benchmark.motifs.dinov2_probe import LinearEmbeddingProbe
        from benchmark.motifs.eva_probe import LinearEmbeddingProbe as EvaProbe

        self.assertIs(LinearEmbeddingProbe, EvaProbe)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(12, 8)).astype(np.float32)
        regions = np.array(["r0"] * 6 + ["r1"] * 6)
        y_r = np.array([1.0] * 6 + [0.0] * 6)
        probe = LinearEmbeddingProbe(lr=5e-2, epochs=20, patience=0, seed=0, device="cpu")
        probe.fit(x, regions, y_r)
        scores = probe.predict_scores(x)
        self.assertEqual(scores.shape, (12,))

    def test_dinov2_extractor_keeps_all_backbone_weights_frozen(self):
        import torch
        from torch import nn
        from benchmark.models.dinov2_extractor import FrozenDINOv2Extractor

        class _DummyBlock(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.proj = nn.Linear(dim, dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.relu(self.proj(x))

        class _MockDINOv2(nn.Module):
            def __init__(self, dim: int = 768, depth: int = 12, n_patches: int = 9):
                super().__init__()
                self.embed_dim = dim
                self.num_prefix_tokens = 1
                self.n_patches = n_patches
                self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
                self.patch_proj = nn.Linear(3, dim)
                self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(depth)])
                self.norm = nn.LayerNorm(dim)
                self.norm_calls = 0
                original_forward = self.norm.forward

                def _counted_forward(x):
                    self.norm_calls += 1
                    return original_forward(x)

                self.norm.forward = _counted_forward

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                pooled = x.mean(dim=(-2, -1))
                patches = self.patch_proj(pooled).unsqueeze(1).repeat(1, self.n_patches, 1)
                tokens = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)
                for blk in self.blocks:
                    tokens = blk(tokens)
                return tokens

        imgs = np.random.default_rng(0).normal(size=(5, 3, 224, 224)).astype(np.float32)
        mock = _MockDINOv2()
        ext_cls = FrozenDINOv2Extractor(
            model_name="mock_dinov2",
            probed_layers=(3, 6, 9, 12),
            pool="cls",
            batch_size=2,
            device="cpu",
            backbone=mock,
        )
        out_cls = ext_cls.extract_batch(imgs)
        self.assertEqual(set(out_cls.keys()), {3, 6, 9, 12})
        for k in (3, 6, 9, 12):
            self.assertEqual(out_cls[k].shape, (5, 768))
        self.assertGreater(mock.norm_calls, 0)
        for param in ext_cls._model.parameters():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)

        ext_mean = FrozenDINOv2Extractor(
            model_name="mock_dinov2",
            probed_layers=(3, 6, 9, 12),
            pool="mean_patch",
            batch_size=2,
            device="cpu",
            backbone=_MockDINOv2(),
        )
        out_mean = ext_mean.extract_batch(imgs)
        self.assertEqual(out_mean[3].shape, (5, 768))
        self.assertFalse(np.allclose(out_cls[3], out_mean[3]))

    def test_gpu_memory_fraction_accepts_unindexed_cuda_device(self):
        import os
        import torch
        from torch import nn
        from benchmark.models.dinov2_extractor import FrozenDINOv2Extractor

        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")

        class _DummyBlock(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.proj = nn.Linear(dim, dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        class _MockDINOv2(nn.Module):
            def __init__(self, dim: int = 8, depth: int = 12):
                super().__init__()
                self.embed_dim = dim
                self.num_prefix_tokens = 1
                self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(depth)])
                self.norm = nn.LayerNorm(dim)

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                tokens = torch.zeros(b, 2, self.embed_dim, device=x.device)
                for blk in self.blocks:
                    tokens = blk(tokens)
                return tokens

        old = os.environ.get("DINOV2_GPU_MEMORY_FRACTION")
        os.environ["DINOV2_GPU_MEMORY_FRACTION"] = "0.5"
        try:
            ext = FrozenDINOv2Extractor(
                model_name="mock_dinov2",
                probed_layers=(3,),
                pool="cls",
                batch_size=1,
                device="auto",
                backbone=_MockDINOv2(),
            )
            self.assertEqual(ext.device.type, "cuda")
        finally:
            if old is None:
                os.environ.pop("DINOV2_GPU_MEMORY_FRACTION", None)
            else:
                os.environ["DINOV2_GPU_MEMORY_FRACTION"] = old


if __name__ == "__main__":
    unittest.main()
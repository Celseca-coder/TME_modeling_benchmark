"""Unit tests for EVA + Embedding Probe: rasterization, frozen extraction, and linear probe.

# TODO: implement benchmark/features/window_raster.py,
#       benchmark/models/eva_extractor.py,
#       benchmark/motifs/eva_probe.py,
#       and benchmark/motifs/checkpoints.py (eva_probe_payload / eva_probe_tag_matches),
#       then remove @unittest.skip decorators.
"""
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


class EVAProbeTest(unittest.TestCase):
    def test_palette_is_deterministic_and_distinct(self):
        from benchmark.features.window_raster import build_cell_type_palette

        p1 = build_cell_type_palette(["Tumor", "CD8", "Macrophage", "Tumor"])
        p2 = build_cell_type_palette(["Macrophage", "CD8", "Tumor"])
        self.assertEqual(p1, p2)
        self.assertEqual(len(set(p1.values())), 3)
        for rgb in p1.values():
            self.assertEqual(len(rgb), 3)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in rgb))

    def test_rasterize_window_maps_coordinates_and_omits_empty_windows(self):
        from benchmark.features.window_raster import (
            DEFAULT_IMAGE_SIZE,
            build_cell_type_palette,
            rasterize_region_windows,
        )

        region = _synthetic_region()
        palette = build_cell_type_palette(["CD8", "Tumor", "Macrophage"])
        images, meta = rasterize_region_windows(region, palette, normalize=True)
        self.assertEqual(images.ndim, 4)
        self.assertEqual(images.shape[1:], (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        self.assertEqual(len(images), len(meta))
        self.assertTrue((meta["n_cells"] > 0).all())

    def test_embedding_cache_round_trip(self):
        from benchmark.models.eva_extractor import load_region_embeddings, save_region_embeddings

        embs = {
            3: np.ones((4, 16), dtype=np.float32),
            6: np.full((4, 16), 2.0, dtype=np.float32),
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
            loaded = load_region_embeddings(path, expected_layers=(3, 6))
            self.assertIsNotNone(loaded)
            loaded_embs, loaded_meta, loaded_cfg = loaded
            np.testing.assert_allclose(loaded_embs[3], embs[3])
            np.testing.assert_allclose(loaded_embs[6], embs[6])
            self.assertEqual(loaded_meta["window_id"].tolist(), [0, 1, 2, 3])
            self.assertEqual(loaded_cfg["pool"], "cls")
            self.assertIsNone(load_region_embeddings(path, expected_layers=(3, 12)))

    def test_linear_probe_region_averaged_bce_and_predictions(self):
        from benchmark.motifs.eva_probe import LinearEmbeddingProbe

        rng = np.random.default_rng(0)
        # Region A (small, Y=1) vs Region B (large, Y=0): both regions must carry equal weight.
        x_pos = rng.normal(loc=2.0, scale=0.3, size=(4, 8)).astype(np.float32)
        x_neg = rng.normal(loc=-2.0, scale=0.3, size=(40, 8)).astype(np.float32)
        x = np.vstack([x_pos, x_neg])
        regions = np.array(["r_pos"] * 4 + ["r_neg"] * 40)
        y_r = np.array([1.0] * 4 + [0.0] * 40)

        probe = LinearEmbeddingProbe(lr=5e-2, epochs=100, patience=0, seed=0, device="cpu")
        probe.fit(x, regions, y_r)
        scores = probe.predict_scores(x)
        self.assertEqual(scores.shape, (44,))
        self.assertTrue(((scores > 0.0) & (scores < 1.0)).all())
        self.assertGreater(float(scores[:4].mean()), 0.8)
        self.assertLess(float(scores[4:].mean()), 0.2)

        restored = LinearEmbeddingProbe.from_payload(probe.to_payload(layer=6))
        np.testing.assert_allclose(restored.predict_scores(x), scores, atol=1e-6)

    def test_eva_extractor_keeps_all_backbone_weights_frozen(self):
        import torch
        from torch import nn
        from benchmark.models.eva_extractor import FrozenEVAExtractor

        class _DummyBlock(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.proj = nn.Linear(dim, dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.relu(self.proj(x))

        class _MockEVA(nn.Module):
            def __init__(self, dim: int = 16, depth: int = 4, n_patches: int = 9):
                super().__init__()
                self.embed_dim = dim
                self.num_prefix_tokens = 1
                self.n_patches = n_patches
                self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
                self.patch_proj = nn.Linear(3, dim)
                self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(depth)])

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                pooled = x.mean(dim=(-2, -1))
                patches = self.patch_proj(pooled).unsqueeze(1).repeat(1, self.n_patches, 1)
                tokens = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)
                for blk in self.blocks:
                    tokens = blk(tokens)
                return tokens

        imgs = np.random.default_rng(0).normal(size=(5, 3, 224, 224)).astype(np.float32)

        ext_cls = FrozenEVAExtractor(
            model_name="mock_eva", probed_layers=(2, 4), pool="cls",
            batch_size=2, device="cpu", backbone=_MockEVA(),
        )
        out_cls = ext_cls.extract_batch(imgs)
        self.assertEqual(set(out_cls.keys()), {2, 4})
        self.assertEqual(out_cls[2].shape, (5, 16))
        self.assertEqual(out_cls[4].shape, (5, 16))
        for param in ext_cls._model.parameters():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)

        ext_mean = FrozenEVAExtractor(
            model_name="mock_eva", probed_layers=(2, 4), pool="mean_patch",
            batch_size=2, device="cpu", backbone=_MockEVA(),
        )
        out_mean = ext_mean.extract_batch(imgs)
        self.assertEqual(out_mean[2].shape, (5, 16))
        self.assertFalse(np.allclose(out_cls[2], out_mean[2]))


if __name__ == "__main__":
    unittest.main()

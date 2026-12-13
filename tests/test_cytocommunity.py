"""Identities for the kNN graph, MinCut, and the window mean."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from benchmark.data.dataset import RegionData
from benchmark.features.cell_knn_graph import knn_adjacency
from benchmark.features.window_grid import Window
from benchmark.models.cytocommunity import SupervisedCytoCommunity, mincut_loss
from benchmark.motifs.cytocommunity_ensemble import align_soft
from benchmark.motifs.cytocommunity_explainer import explain_cells, window_importance
from benchmark.motifs.cytocommunity_loo import cell_loo
from benchmark.motifs.cytocommunity_supervised import WindowReadout, window_composition
from benchmark.motifs.cytocommunity_window import window_scores


def _region() -> RegionData:
    index = [0, 1, 2]
    return RegionData(
        region_id="r",
        coordinates=pd.DataFrame({"x": [0.0, 10.0, 20.0], "y": [0.0, 0.0, 0.0]}, index=index),
        expression=pd.DataFrame({"marker": [0.0, 0.0, 0.0]}, index=index),
        cell_types=pd.DataFrame({"cell_type": ["a", "a", "a"]}, index=index),
        microns_per_pixel=1.0,
    )


class CytoCommunityTest(unittest.TestCase):
    def test_knn_is_symmetric_and_excludes_self(self):
        coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        adjacency, degree = knn_adjacency(coordinates, k=1)
        self.assertTrue(np.array_equal(adjacency, adjacency.T))
        self.assertTrue(np.all(np.diag(adjacency) == 0))
        self.assertTrue(np.allclose(np.diag(degree), adjacency.sum(axis=1)))
        self.assertEqual(int(adjacency[0, 1]), 1)
        self.assertEqual(int(adjacency[0, 2]), 0)

    def test_mincut_prefers_a_connected_block(self):
        adjacency = torch.tensor([
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        degree = torch.diag(adjacency.sum(dim=1))
        together = torch.tensor([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ])
        checkerboard = torch.tensor([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])
        self.assertLess(
            float(mincut_loss(together, adjacency, degree)),
            float(mincut_loss(checkerboard, adjacency, degree)),
        )

    def test_window_score_is_the_cell_proportion(self):
        table = window_scores(_region(), np.array([0, 0, 2]), n_communities=3)
        self.assertEqual(len(table), 1)
        self.assertAlmostEqual(float(table.loc[0, "prop_0"]), 2.0 / 3.0, places=5)
        self.assertAlmostEqual(float(table.loc[0, "prop_1"]), 0.0, places=5)
        self.assertAlmostEqual(float(table.loc[0, "prop_2"]), 1.0 / 3.0, places=5)
        self.assertEqual(int(table.loc[0, "n_cells"]), 3)

        empty = Window(0, np.zeros(2), np.zeros(2), np.zeros(3, dtype=bool))
        with patch("benchmark.motifs.cytocommunity_window.iter_windows", return_value=[empty]):
            missing = window_scores(_region(), np.array([0, 0, 2]), n_communities=3)
        self.assertTrue(np.isnan(missing.loc[0, "prop_0"]))

    def test_soft_columns_follow_the_training_map(self):
        soft = np.array([[0.2, 0.8], [0.1, 0.9]], dtype=np.float32)
        aligned = align_soft(soft, {1: 0, 0: 1}, n_communities=2)
        self.assertAlmostEqual(float(aligned[0, 0]), 0.8)
        self.assertAlmostEqual(float(aligned[0, 1]), 0.2)

    def test_window_composition_is_the_mean_soft_row(self):
        soft = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        table = window_composition(_region(), soft)
        self.assertAlmostEqual(float(table.loc[0, "q_0"]), 2.0 / 3.0, places=5)
        self.assertEqual(int(table.loc[0, "predicted_window_label"]), 0)

    def test_supervised_fit_returns_a_probability_row(self):
        model = SupervisedCytoCommunity(
            n_communities=2, hidden_dim=4, epochs=1, device="cpu", seed=0,
        )
        regions = []
        for label, shift in ((0.0, 0.0), (1.0, 5.0)):
            xy = np.column_stack([np.linspace(0, 1, 6) + shift, np.zeros(6)]).astype(np.float32)
            features = np.random.RandomState(int(label) + 1).randn(6, 3).astype(np.float32)
            regions.append({"x": features, "xy": xy, "y": label, "knn": 1})
        model.fit(regions)
        adjacency, _degree = knn_adjacency(regions[0]["xy"], k=1)
        soft = model.soft_assignment(regions[0]["x"], adjacency)
        self.assertEqual(soft.shape, (6, 2))
        self.assertTrue(np.allclose(soft.sum(axis=1), 1.0, atol=1e-4))

    def test_supervised_fit_builds_each_graph_only_once(self):
        model = SupervisedCytoCommunity(
            n_communities=2, hidden_dim=4, epochs=3, device="cpu",
        )
        xy = np.column_stack((np.arange(6, dtype=np.float32), np.zeros(6, dtype=np.float32)))
        regions = [
            {"x": np.ones((6, 3), dtype=np.float32), "xy": xy, "y": float(label), "knn": 1}
            for label in (0, 1)
        ]
        with patch("benchmark.features.cell_knn_graph.knn_adjacency", wraps=knn_adjacency) as graph:
            model.fit(regions)
        self.assertEqual(graph.call_count, len(regions))

    def test_explainer_masks_cells_and_windows_average_phi(self):
        model = SupervisedCytoCommunity(
            n_communities=2, hidden_dim=4, epochs=1, device="cpu", seed=0,
        )
        regions = []
        for label, shift in ((0.0, 0.0), (1.0, 5.0)):
            xy = np.column_stack([np.linspace(0, 1, 6) + shift, np.zeros(6)]).astype(np.float32)
            features = np.random.RandomState(int(label) + 1).randn(6, 3).astype(np.float32)
            regions.append({"x": features, "xy": xy, "y": label, "knn": 1})
        model.fit(regions)
        adjacency, _degree = knn_adjacency(regions[0]["xy"], k=1)
        phi = explain_cells(model, regions[0]["x"], adjacency, steps=2, lam=1e-2, seed=0)
        self.assertEqual(phi.shape, (6,))
        self.assertTrue(np.isfinite(phi).all())
        for module in model._modules():
            for param in module.parameters():
                self.assertIsNone(param.grad)

        known = np.array([1.0, 2.0, 3.0])
        table = window_importance(_region(), known)
        self.assertEqual(len(table), 1)
        self.assertAlmostEqual(float(table.loc[0, "score"]), 2.0, places=5)

    def test_cell_loo_matches_deleting_one_cell_at_a_time(self):
        model = SupervisedCytoCommunity(
            n_communities=2, hidden_dim=4, epochs=2, device="cpu", seed=0,
        )
        regions = []
        for label, shift in ((0.0, 0.0), (1.0, 5.0)):
            xy = np.column_stack([np.linspace(0, 1, 6) + shift, np.zeros(6)]).astype(np.float32)
            features = np.random.RandomState(int(label) + 1).randn(6, 3).astype(np.float32)
            regions.append({"x": features, "xy": xy, "y": label, "knn": 1})
        model.fit(regions)
        features = regions[0]["x"]
        adjacency, _degree = knn_adjacency(regions[0]["xy"], k=1)
        n_cells = len(features)
        base = float(model.region_probability(features, adjacency).detach().cpu())
        serial = np.empty(n_cells, dtype=np.float64)
        for cell in range(n_cells):
            keep = np.ones(n_cells, dtype=bool)
            keep[cell] = False
            held = float(model.region_probability(features[keep], adjacency[np.ix_(keep, keep)]).detach().cpu())
            serial[cell] = base - held
        batched = cell_loo([model, model], features, adjacency, batch_size=2)
        self.assertEqual(batched.shape, (n_cells,))
        self.assertTrue(np.allclose(batched, serial.astype(np.float32), rtol=1e-5, atol=1e-6))
        single = cell_loo([model], features[:1], adjacency[:1, :1])
        alone = float(model.region_probability(features[:1], adjacency[:1, :1]).detach().cpu())
        self.assertAlmostEqual(float(single[0]), alone - 0.5, places=5)

    def test_readout_uses_only_alpha_and_bias(self):
        composition = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        regions = np.array(["neg", "neg", "pos", "pos"])
        labels = np.array([0.0, 0.0, 1.0, 1.0])
        readout = WindowReadout(epochs=80, seed=0).fit(composition, regions, labels)
        score = readout.predict(composition)
        self.assertGreater(float(score[2]), float(score[0]))


if __name__ == "__main__":
    unittest.main()

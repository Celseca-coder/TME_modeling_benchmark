"""Window GNN stage 1 and the feature-mask explainer.

These checks cover the window graph, the mean bag probability, and the
frozen explainer.

# TODO: implement the window GNN and explainer, then unskip
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from benchmark.features.window_graph import window_edge_index
from benchmark.models.window_gnn import WindowGNNModel
from benchmark.motifs.gnn_explainer import explain_windows


class WindowGNNTest(unittest.TestCase):
    def test_grid_connects_diagonal_and_not_itself(self):
        # Centers on the 50 µm lattice. (0, 0) touches the diagonal (50, 50)
        # and does not touch (100, 0). No self-loop.
        cx = np.array([0.0, 50.0, 50.0, 100.0])
        cy = np.array([0.0, 0.0, 50.0, 0.0])
        edge_index = window_edge_index(cx, cy)
        edges = {tuple(pair) for pair in edge_index.T.tolist()}
        self.assertIn((0, 2), edges)
        self.assertIn((2, 0), edges)
        self.assertNotIn((0, 3), edges)
        self.assertFalse(any(i == j for i, j in edges))

    def test_bag_probability_is_the_mean_of_window_probabilities(self):
        rng = np.random.default_rng(0)
        bags = []
        edges = []
        for _ in range(8):
            xy = rng.normal(size=(6, 2)).astype(np.float32) * 40
            bags.append(rng.normal(size=(6, 4)).astype(np.float32))
            edges.append(window_edge_index(xy[:, 0], xy[:, 1]))
        y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        feat = pd.DataFrame({"bag": bags, "edge_index": edges}, index=y.index)
        model = WindowGNNModel(epochs=2, patience=0, hidden_dim=8, n_layers=2, seed=0).fit(feat, y)
        p_bag, p_j = model.predict_windows(bags[0], edges[0])
        self.assertEqual(p_j.shape, (6,))
        self.assertAlmostEqual(p_bag, float(p_j.mean()), places=5)

    def test_explainer_updates_phi_only(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(5, 4)).astype(np.float32)
        xy = np.array([[0, 0], [50, 0], [0, 50], [50, 50], [100, 0]], dtype=float)
        edge_index = window_edge_index(xy[:, 0], xy[:, 1])
        y = pd.Series([0, 1])
        feat = pd.DataFrame(
            {"bag": [x, rng.normal(size=(5, 4)).astype(np.float32)], "edge_index": [edge_index, edge_index]},
            index=y.index,
        )
        model = WindowGNNModel(epochs=1, patience=0, hidden_dim=8, n_layers=2, seed=0).fit(feat, y)
        before = {name: param.detach().clone() for name, param in model._net.named_parameters()}
        phi = explain_windows(model, x, edge_index, steps=3, lam=1e-2)
        self.assertEqual(phi.shape, (5,))
        self.assertTrue(np.isfinite(phi).all())
        for name, param in model._net.named_parameters():
            self.assertTrue(torch.equal(before[name], param.detach()))
            self.assertIsNone(param.grad)


if __name__ == "__main__":
    unittest.main()

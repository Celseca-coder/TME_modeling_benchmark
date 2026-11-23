"""Window-grid CNN, Grad-CAM weights, and the probability-drop score."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from benchmark.features.window_image import layout_window_image
from benchmark.models.window_cnn import WindowCNNModel, _WindowCNN
from benchmark.motifs.grad_cam import leave_one_out_map, window_scores


class GradCAMTest(unittest.TestCase):
    def test_adjacent_windows_are_neighboring_cells(self):
        image, mask, flat = layout_window_image(
            np.array([0.0, 50.0]),
            np.array([0.0, 0.0]),
            np.array([[1.0], [2.0]], dtype=np.float32),
        )
        self.assertEqual(image.shape, (1, 1, 2))
        self.assertTrue(mask.all())
        self.assertEqual(float(image[0, 0, 0]), 1.0)
        self.assertEqual(float(image[0, 0, 1]), 2.0)
        self.assertEqual(flat.tolist(), [0, 1])

    def test_bag_logit_averages_windows_only(self):
        net = _WindowCNN(1, 1, 1)
        with torch.no_grad():
            net.head.weight.fill_(2.0)
            net.head.bias.zero_()
        activation = torch.tensor([[[1.0, 5.0], [0.0, -2.0]]])
        mask = torch.tensor([[True, True], [False, True]])
        logit = net.logit_from_activation(activation, mask)
        self.assertAlmostEqual(float(logit), 2.0 * (1.0 + 5.0 - 2.0) / 3.0, places=5)

    def test_gradcam_matches_channel_weight_over_window_count(self):
        torch.manual_seed(0)
        model = WindowCNNModel(hidden_dim=4, n_layers=1, epochs=1, patience=0, seed=0, device="cpu")
        features = [np.zeros((3, 2), dtype=np.float32) for _ in range(4)]
        centers = [np.array([0.0, 50.0, 0.0]), np.array([0.0, 0.0, 50.0])]
        bags = pd.DataFrame(
            {"features": features, "cx_um": [centers[0]] * 4, "cy_um": [centers[1]] * 4}
        )
        model.fit(bags, pd.Series([0, 1, 0, 1]))
        image, mask, _flat = model.layout(features[0], centers[0], centers[1])
        image_t = torch.tensor(image, dtype=torch.float32)
        mask_t = torch.tensor(mask, dtype=torch.bool)
        activation, logit = model.activation_and_logit(image_t, mask_t)
        activation.retain_grad()
        logit.backward()
        count = int(mask_t.sum())
        alpha = activation.grad[:, mask_t].mean(dim=1)
        weight = model._net.head.weight.detach().reshape(-1)
        self.assertTrue(torch.allclose(alpha, weight / count, atol=1e-5))
        heat, drop = window_scores(model, features[0], centers[0], centers[1])
        self.assertEqual(heat.shape, (3,))
        self.assertEqual(drop.shape, (3,))
        self.assertTrue(np.isfinite(heat).all())
        self.assertTrue((heat >= -1e-6).all())

    def test_leave_one_out_is_the_probability_drop(self):
        torch.manual_seed(0)
        model = WindowCNNModel(hidden_dim=4, n_layers=1, epochs=1, patience=0, seed=0, device="cpu")
        features = np.random.default_rng(0).normal(size=(3, 2)).astype(np.float32)
        bags = pd.DataFrame({
            "features": [features, features],
            "cx_um": [np.array([0.0, 50.0, 100.0])] * 2,
            "cy_um": [np.array([0.0, 0.0, 0.0])] * 2,
        })
        model.fit(bags, pd.Series([0, 1]))
        image, mask, flat = model.layout(features, bags.iloc[0]["cx_um"], bags.iloc[0]["cy_um"])
        drops = leave_one_out_map(model, image, mask).reshape(-1)[flat]
        image_t = torch.tensor(image, dtype=torch.float32)
        mask_t = torch.tensor(mask, dtype=torch.bool)
        with torch.no_grad():
            base = torch.sigmoid(model.activation_and_logit(image_t, mask_t)[1])
            knocked = image_t.clone()
            row, col = np.unravel_index(int(flat[1]), mask.shape)
            knocked[:, row, col] = 0
            held = torch.sigmoid(model.activation_and_logit(knocked, mask_t)[1])
        self.assertAlmostEqual(float(drops[1]), float(base - held), places=5)


if __name__ == "__main__":
    unittest.main()

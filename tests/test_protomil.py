"""ProtoMIL part rows, prototype projection, and the logit-gap window score."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from benchmark.models.protomil import N_PROTO, PART_DIM, ProtoMILModel


def _fitted() -> tuple[ProtoMILModel, np.ndarray]:
    rng = np.random.default_rng(0)
    bags = [rng.normal(size=(6, 4)).astype(np.float32) for _ in range(8)]
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    feat = pd.DataFrame({"bag": bags}, index=y.index)
    model = ProtoMILModel(epochs=1, patience=0, seed=0).fit(feat, y)
    return model, bags[0]


class ProtoMILTest(unittest.TestCase):
    def test_window_score_is_the_logit_gap_share(self):
        model, bag = _fitted()
        model._net.eval()
        with torch.no_grad():
            scores, logits = model._net.contribution(model._bag_tensor(bag))
            hidden, _ = model._net.similarities(model._net.parts(model._bag_tensor(bag)))
            _, weights, _ = model._net.attend(hidden)
        self.assertEqual(tuple(scores.shape), (len(bag),))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        margin = float(logits[1] - logits[0])
        bias = float(model._net.head.bias[1] - model._net.head.bias[0])
        self.assertAlmostEqual(float(scores.sum()) + bias, margin, places=4)

    def test_parts_match_projected_prototypes(self):
        model, bag = _fitted()
        model._net.eval()
        with torch.no_grad():
            parts = model._net.parts(model._bag_tensor(bag))
            self.assertEqual(tuple(parts.shape), (len(bag), 4, PART_DIM))
            self.assertTrue(torch.all(parts > 0))
            self.assertTrue(torch.all(parts < 1))
            pools = model._parts_by_class()
            prototypes = model._net.prototypes.detach()
        self.assertEqual(tuple(prototypes.shape), (2 * N_PROTO, PART_DIM))
        for label in (0, 1):
            block = prototypes[label * N_PROTO : (label + 1) * N_PROTO]
            distance = (block[:, None, :] - pools[label][None, :, :]).square().sum(dim=-1)
            self.assertLess(float(distance.min(dim=1).values.max()), 1e-5)

    def test_leave_one_out_needs_two_windows(self):
        model, bag = _fitted()
        scores = model.leave_one_out_scores(bag)
        self.assertEqual(scores.shape, (len(bag),))
        self.assertTrue(np.isfinite(scores).all())
        single = model.leave_one_out_scores(bag[:1])
        self.assertTrue(np.isnan(single).all())

    def test_single_class_fold_is_rejected(self):
        bags = [np.zeros((3, 2), dtype=np.float32) for _ in range(4)]
        y = pd.Series([0, 0, 0, 0])
        feat = pd.DataFrame({"bag": bags})
        with self.assertRaises(ValueError):
            ProtoMILModel(epochs=1, patience=0, seed=0).fit(feat, y)

    def test_prototype_similarities_returns_positive_block(self):
        model, bag = _fitted()
        pos_sim = model.prototype_similarities(bag, positive_only=True)
        all_sim = model.prototype_similarities(bag, positive_only=False)
        self.assertEqual(pos_sim.shape, (len(bag), N_PROTO))
        self.assertEqual(all_sim.shape, (len(bag), 2 * N_PROTO))
        self.assertTrue(np.allclose(pos_sim, all_sim[:, N_PROTO:]))
        empty = model.prototype_similarities(np.zeros((0, bag.shape[1]), dtype=np.float32))
        self.assertEqual(empty.shape, (0, N_PROTO))


if __name__ == "__main__":
    unittest.main()

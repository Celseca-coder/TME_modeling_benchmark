"""Overlap, pool construction, and the pending prototype-learning loaders."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.motifs.prototype_learning import (
    CHANCE_JACCARD,
    CROSSING_STATUS,
    best_match,
    best_match_test,
    benjamini_hochberg,
    save_overlap_heatmap,
    construct_sample_pool,
    high_activation_ids,
    jaccard,
    load_protomil_similarities,
    load_shap_cluster_scores,
    load_space_gm_community_scores,
    map_units_to_cells,
    motif_scores_from_table,
    overlap_matrix,
    prototype_entropy,
    prototype_purity,
    score_prototypes_against_motifs,
    spatial_motif_mask,
    spearman_matrix,
    stratified_unit_ids,
    top_fraction_mask,
)


class TopFractionTest(unittest.TestCase):
    def test_tie_keeps_the_smaller_unit_id(self):
        mask = top_fraction_mask([1.0, 1.0, 0.0], fraction=0.5, unit_ids=[2, 1, 0])
        self.assertEqual(mask.tolist(), [False, True, False])
        self.assertEqual(int(mask.sum()), 1)

    def test_non_finite_scores_are_left_out(self):
        mask = top_fraction_mask([np.nan, np.nan, 1.0], fraction=0.5, unit_ids=[0, 1, 2])
        self.assertEqual(mask.tolist(), [False, False, True])


class OverlapTest(unittest.TestCase):
    def test_identical_top_sets_have_jaccard_one(self):
        scores = np.array([[5.0], [4.0], [0.0], [0.0], [0.0]])
        grid = overlap_matrix(scores, scores, fraction=0.2)
        self.assertEqual(grid.shape, (1, 1))
        self.assertAlmostEqual(float(grid[0, 0]), 1.0)
        self.assertAlmostEqual(jaccard([1, 1, 0], [1, 0, 0]), 0.5)

    def test_empty_sets_are_not_a_perfect_match(self):
        self.assertEqual(jaccard([], []), 0.0)

    def test_best_match_uses_the_smallest_index_on_a_tie(self):
        value, index = best_match([[0.2, 0.4], [0.2, 0.4]])
        self.assertEqual(index.tolist(), [0, 0])
        self.assertAlmostEqual(float(value[1]), 0.4)

    def test_chance_level_is_one_ninth(self):
        self.assertAlmostEqual(CHANCE_JACCARD, 1.0 / 9.0)


class PolysemanticityTest(unittest.TestCase):
    def test_one_hot_is_monosemantic_and_pure(self):
        overlap = np.array([[0.0, 0.8], [0.5, 0.5]])
        entropy = prototype_entropy(overlap)
        purity = prototype_purity(overlap)
        self.assertAlmostEqual(float(entropy[0]), 0.0)
        self.assertAlmostEqual(float(entropy[1]), 1.0)
        self.assertAlmostEqual(float(purity[0]), 1.0)
        self.assertAlmostEqual(float(purity[1]), 0.5)

    def test_unmatched_prototype_has_missing_entropy_and_zero_purity(self):
        entropy = prototype_entropy([[0.0, 0.0]])
        purity = prototype_purity([[0.0, 0.0]])
        self.assertTrue(np.isnan(entropy[0]))
        self.assertEqual(float(purity[0]), 0.0)

    def test_single_motif_has_no_entropy(self):
        self.assertTrue(np.isnan(prototype_entropy([[0.4]])[0]))
        self.assertAlmostEqual(float(prototype_purity([[0.4]])[0]), 1.0)


class NullTest(unittest.TestCase):
    def test_constant_scores_are_not_called_capture(self):
        proto = np.ones((20, 2))
        motif = np.arange(40, dtype=float).reshape(20, 2)
        regions = np.repeat(np.arange(4), 5)
        _, _, _, p_value, q_value = best_match_test(
            proto, motif, regions, fraction=0.2, n_perm=20, seed=0,
        )
        self.assertTrue(np.all(p_value == 1.0))
        self.assertTrue(np.all(q_value == 1.0))

    def test_benjamini_hochberg_orders_small_p_first(self):
        q = benjamini_hochberg([0.01, 0.04, 0.20])
        self.assertAlmostEqual(float(q[0]), 0.03)
        self.assertAlmostEqual(float(q[1]), 0.06)
        self.assertAlmostEqual(float(q[2]), 0.20)

    def test_aligned_sets_beat_the_region_null(self):
        proto = np.zeros((100, 2))
        motif = np.zeros((100, 2))
        proto[80:, 0] = 1.0
        proto[:20, 1] = 1.0
        motif[80:, :] = 1.0
        regions = np.repeat(np.arange(20), 5)
        result = score_prototypes_against_motifs(
            proto,
            motif,
            regions,
            ["tumor_high", "t_tumor_mixing"],
            fraction=0.2,
            n_perm=40,
            seed=0,
        )
        self.assertEqual(result.best_match.tolist(), [1.0, 1.0])
        self.assertEqual(result.best_prototype.tolist(), [0, 0])
        self.assertTrue(bool(result.captured.all()))
        self.assertEqual(result.shared_prototypes[0], ("tumor_high", "t_tumor_mixing"))
        self.assertEqual(result.crossing_status, CROSSING_STATUS)
        self.assertGreater(float(result.spearman[0, 0]), 0.9)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "overlap.png"
            path = save_overlap_heatmap(result.overlap, ["tumor_high", "t_tumor_mixing"], dest)
            self.assertEqual(path, str(dest))
            self.assertGreater(dest.stat().st_size, 0)


class SamplePoolTest(unittest.TestCase):
    def test_high_activation_deduplicates_after_the_cap(self):
        activation = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        unique, n_raw = high_activation_ids(activation, [10, 11, 12, 13], [True] * 4, cap=4)
        self.assertEqual(n_raw, 4)
        self.assertEqual(unique.tolist(), [13, 12])

    def test_stratified_fill_is_stable_and_respects_the_target(self):
        ids = np.arange(30)
        regions = np.repeat(["a", "b", "c"], 10)
        density = np.tile(np.arange(10), 3)
        first = stratified_unit_ids(ids, regions, density, n_draw=9, seed=0)
        second = stratified_unit_ids(ids, regions, density, n_draw=9, seed=0)
        self.assertEqual(first.tolist(), second.tolist())
        self.assertEqual(len(first), 9)
        self.assertEqual(len(set(first.tolist())), 9)
        short = stratified_unit_ids(ids, regions, density, n_draw=100, seed=0, eligible=ids < 4)
        self.assertEqual(sorted(short.tolist()), [0, 1, 2, 3])

    def test_pool_records_the_seed_and_uses_every_unit_when_short(self):
        activation = np.arange(12, dtype=float).reshape(6, 2)
        pool = construct_sample_pool(
            np.arange(6),
            activation,
            np.ones(6, dtype=bool),
            np.repeat([0, 1], 3),
            np.arange(6),
            method="protomil",
            native_unit="window",
            target_size=500,
            high_activation_cap=4,
            seed=0,
        )
        self.assertEqual(pool.definition.seed, 0)
        self.assertEqual(pool.definition.native_unit, "window")
        self.assertEqual(len(pool.unit_ids), 6)
        self.assertEqual(pool.n_eligible, 6)
        self.assertLessEqual(int((pool.origin == "high_activation").sum()), 4)


class MotifScoreTest(unittest.TestCase):
    def test_long_score_used_is_aligned_and_not_recomputed(self):
        table = pd.DataFrame({
            "region_id": ["r", "r", "r"],
            "window_id": [1, 1, 2],
            "motif_id": ["tumor_high", "cd8_high", "tumor_high"],
            "score_used": [0.2, 0.8, 0.5],
        })
        scores = motif_scores_from_table(table, ["tumor_high", "cd8_high"], ["r::1", "r::2"])
        self.assertTrue(np.allclose(scores[:, 0], [0.2, 0.5]))
        self.assertTrue(np.isnan(scores[1, 1]))
        self.assertAlmostEqual(float(scores[0, 1]), 0.8)

    def test_spearman_uses_the_whole_column(self):
        proto = np.arange(6, dtype=float)[:, None]
        motif = np.arange(6, dtype=float)[::-1, None]
        rho = spearman_matrix(proto, motif)
        self.assertAlmostEqual(float(rho[0, 0]), -1.0)

    def test_spatial_mask_drops_composition_controls(self):
        mask = spatial_motif_mask(["tumor_high", "t_tumor_mixing", "cd8_high"])
        self.assertEqual(mask.tolist(), [False, True, False])


class PendingLoaderTest(unittest.TestCase):
    def test_shared_support_and_method_scores_are_still_todo(self):
        with self.assertRaises(NotImplementedError):
            map_units_to_cells([1], {})
        with self.assertRaises(NotImplementedError):
            load_protomil_similarities("checkpoints", pd.DataFrame())
        with self.assertRaises(NotImplementedError):
            load_space_gm_community_scores(np.zeros((2, 2)))
        with self.assertRaises(NotImplementedError):
            load_shap_cluster_scores(np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()

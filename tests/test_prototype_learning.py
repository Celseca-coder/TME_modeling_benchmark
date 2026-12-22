"""Overlap, pool construction, cell support, and prototype-learning loaders."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark.data.dataset import RegionData
from benchmark.features.space_gm_cell_graph import (
    build_region_graph,
    load_neighborhood_cache,
    materialize_three_hop_subgraphs,
    neighborhood_cache_path,
    precompute_three_hop_subgraphs,
    save_neighborhood_cache,
    three_hop_subgraph,
)
from benchmark.models.forest import RandomForestModel
from benchmark.models.protomil import N_PROTO, ProtoMILModel
from benchmark.models.space_gm_cell import SpaceGMCellModel
from benchmark.motifs.checkpoints import protomil_payload, rf_payload, save_fold
from benchmark.motifs.prototype_learning import (
    CHANCE_JACCARD,
    CROSSING_STATUS,
    UnitCellSupport,
    best_match,
    best_match_test,
    benjamini_hochberg,
    exchange_region_blocks,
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
    project_unit_scores_to_cells,
    prototype_entropy,
    prototype_purity,
    score_prototypes_against_motifs,
    spatial_motif_mask,
    spearman_matrix,
    stratified_unit_ids,
    top_fraction_mask,
)
from benchmark.motifs.shap_mil import feature_shap_vectors, load_rf_feature_shap_from_checkpoints
from benchmark.motifs.space_gm_explainer import (
    _masked_prediction_gradient,
    cell_embeddings,
    window_embeddings,
)
from scripts.eval_prototype_learning import run_prototype_learning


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


class CellSupportTest(unittest.TestCase):
    def test_map_units_to_cells_from_mapping_and_dataframe(self):
        membership = {
            "r1::0": ["c1", "c2", "c2"],
            "r1::1": ["c2", "c3", "c4"],
        }
        support = map_units_to_cells(["r1::0", "r1::1", "r1::missing"], membership)
        self.assertIsInstance(support, UnitCellSupport)
        self.assertEqual(support.unit_sizes.tolist(), [2, 3, 0])
        self.assertEqual(support.cells_by_unit["r1::0"], ("c1", "c2"))
        self.assertEqual(support.unique_cells, ("c1", "c2", "c3", "c4"))
        self.assertAlmostEqual(support.mean_unit_size, 5.0 / 3.0)
        self.assertAlmostEqual(support.median_unit_size, 2.0)
        self.assertEqual(support.min_unit_size, 0)
        self.assertEqual(support.max_unit_size, 3)

        df = pd.DataFrame({
            "region_id": ["r1", "r1", "r1"],
            "window_id": [0, 0, 1],
            "cell_id": ["c1", "c2", "c2"],
        })
        df_support = map_units_to_cells(["r1::0", "r1::1"], df)
        self.assertEqual(df_support.unit_sizes.tolist(), [2, 1])

    def test_project_unit_scores_to_cells_averages_overlapping_units(self):
        support = map_units_to_cells(
            ["u0", "u1"],
            {"u0": ["c1", "c2"], "u1": ["c2", "c3"]},
        )
        scores = np.array([[1.0, 2.0], [3.0, 6.0]])
        cells, projected = project_unit_scores_to_cells(["u0", "u1"], scores, support)
        self.assertEqual(cells.tolist(), ["c1", "c2", "c3"])
        self.assertTrue(np.allclose(projected[0], [1.0, 2.0]))
        self.assertTrue(np.allclose(projected[1], [2.0, 4.0]))
        self.assertTrue(np.allclose(projected[2], [3.0, 6.0]))

    def test_construct_sample_pool_attaches_cell_support(self):
        activation = np.arange(12, dtype=float).reshape(6, 2)
        units = [f"r0::{i}" for i in range(6)]
        membership = {u: [f"c{i}_a", f"c{i}_b"] for i, u in enumerate(units)}
        pool = construct_sample_pool(
            units,
            activation,
            np.ones(6, dtype=bool),
            np.repeat(["r0", "r1"], 3),
            np.arange(6),
            method="protomil",
            native_unit="window",
            target_size=500,
            high_activation_cap=4,
            seed=0,
            membership=membership,
        )
        self.assertIsNotNone(pool.cell_support)
        self.assertEqual(pool.cell_support.unit_sizes.tolist(), [2] * 6)
        self.assertEqual(pool.cell_support.mean_unit_size, 2.0)


class LoaderTest(unittest.TestCase):
    def test_load_protomil_similarities_reads_out_of_fold_positive_scores(self):
        rng = np.random.default_rng(7)
        feat_cols = ["f0", "f1", "f2", "f3"]
        rows = []
        region_bags = {}
        for r_idx in range(4):
            rid = f"r{r_idx}"
            bag = rng.normal(loc=float(r_idx % 2), size=(5, 4)).astype(np.float32)
            region_bags[rid] = bag
            for w_idx in range(5):
                row = {
                    "region_id": rid,
                    "window_id": w_idx,
                    "patient_id": f"p{r_idx}",
                    "fold": 0 if r_idx < 2 else 1,
                }
                for j, col in enumerate(feat_cols):
                    row[col] = float(bag[w_idx, j])
                rows.append(row)
        windows = pd.DataFrame(rows)

        # Fold 0 trains on r2, r3 (evaluates held-out r0, r1); fold 1 trains on r0, r1 (evaluates r2, r3).
        train0 = pd.DataFrame({"bag": [region_bags["r2"], region_bags["r3"]]}, index=["r2", "r3"])
        model0 = ProtoMILModel(epochs=1, patience=0, seed=0).fit(train0, pd.Series([0, 1], index=["r2", "r3"]))
        train1 = pd.DataFrame({"bag": [region_bags["r0"], region_bags["r1"]]}, index=["r0", "r1"])
        model1 = ProtoMILModel(epochs=1, patience=0, seed=1).fit(train1, pd.Series([0, 1], index=["r0", "r1"]))

        with tempfile.TemporaryDirectory() as tmp:
            save_fold(tmp, 0, protomil_payload(model0))
            save_fold(tmp, 1, protomil_payload(model1))
            sims = load_protomil_similarities(tmp, windows, feature_cols=feat_cols)

        self.assertEqual(sims.shape, (len(windows), N_PROTO))
        self.assertTrue(np.isfinite(sims).all())
        expected_r0 = model0.prototype_similarities(region_bags["r0"], positive_only=True)
        expected_r3 = model1.prototype_similarities(region_bags["r3"], positive_only=True)
        self.assertTrue(np.allclose(sims[:5], expected_r0, atol=1e-6))
        self.assertTrue(np.allclose(sims[15:20], expected_r3, atol=1e-6))

        # Also verify region_to_fold works without a 'fold' column.
        with tempfile.TemporaryDirectory() as tmp:
            save_fold(tmp, 0, protomil_payload(model0))
            save_fold(tmp, 1, protomil_payload(model1))
            sims_by_map = load_protomil_similarities(
                tmp,
                windows.drop(columns=["fold"]),
                feature_cols=feat_cols,
                region_to_fold={"r0": 0, "r1": 0, "r2": 1, "r3": 1},
            )
        self.assertTrue(np.allclose(sims, sims_by_map, atol=1e-6))

    def test_load_space_gm_community_scores_handles_embeddings_and_probabilities(self):
        # 1. CytoCommunity soft probabilities DataFrame (q_* columns)
        cyto_df = pd.DataFrame({
            "region_id": ["r0", "r0", "r1"],
            "window_id": [0, 1, 0],
            "q_0": [0.8, 0.1, 0.2],
            "q_1": [0.2, 0.9, 0.8],
        })
        probs = load_space_gm_community_scores(cyto_df, unit_ids=["r1::0", "r0::0", "r0::99"])
        self.assertEqual(probs.shape, (3, 2))
        self.assertTrue(np.allclose(probs[0], [0.2, 0.8]))
        self.assertTrue(np.allclose(probs[1], [0.8, 0.2]))
        self.assertTrue(np.isnan(probs[2]).all())

        # 2. Space-GM GNN embeddings with K-means on high-attribution windows -> soft scores
        rng = np.random.default_rng(42)
        c0 = rng.normal(loc=-4.0, scale=0.3, size=(15, 6))
        c1 = rng.normal(loc=0.0, scale=0.3, size=(15, 6))
        c2 = rng.normal(loc=4.0, scale=0.3, size=(15, 6))
        emb = np.vstack([c0, c1, c2])
        emb_with_nan = np.vstack([emb, np.full((1, 6), np.nan)])
        attr = np.linspace(0.0, 1.0, len(emb_with_nan))
        soft = load_space_gm_community_scores(
            emb_with_nan,
            n_communities=3,
            mode="kmeans",
            attribution_scores=attr,
            high_attribution_fraction=0.6,
            seed=0,
        )
        self.assertEqual(soft.shape, (46, 3))
        self.assertTrue(np.allclose(soft[:45].sum(axis=1), 1.0))
        self.assertTrue(np.all((soft[:45] >= 0.0) & (soft[:45] <= 1.0)))
        self.assertTrue(np.isnan(soft[45]).all())

        # 3. Hard 1D cluster labels must be rejected
        with self.assertRaises(ValueError):
            load_space_gm_community_scores(np.array([0, 1, 2, 0, 1]))

    def test_load_shap_cluster_scores_returns_soft_responsibilities_and_rejects_1d(self):
        rng = np.random.default_rng(123)
        x = np.vstack([
            rng.normal(loc=-3.0, scale=0.4, size=(20, 4)),
            rng.normal(loc=3.0, scale=0.4, size=(20, 4)),
        ])
        x_with_nan = np.vstack([x, np.full((1, 4), np.nan)])
        resp = load_shap_cluster_scores(x_with_nan, n_clusters=2, method="gmm", seed=0)
        self.assertEqual(resp.shape, (41, 2))
        self.assertTrue(np.allclose(resp[:40].sum(axis=1), 1.0))
        self.assertTrue(np.isnan(resp[40]).all())
        # Two well-separated clusters should assign opposite dominant components.
        self.assertNotEqual(int(np.argmax(resp[0])), int(np.argmax(resp[25])))

        # K-means mode on a DataFrame with metadata columns
        df = pd.DataFrame(x, columns=["s0", "s1", "s2", "s3"])
        df["unit_id"] = [f"r0::{i}" for i in range(len(x))]
        km_resp = load_shap_cluster_scores(df, n_clusters=2, method="kmeans", seed=0)
        self.assertEqual(km_resp.shape, (40, 2))
        self.assertTrue(np.allclose(km_resp.sum(axis=1), 1.0))

        # 1D Lasso coefficient vector must be rejected
        with self.assertRaises(ValueError):
            load_shap_cluster_scores(np.array([0.5, -0.2, 0.1]))


class RegionBlockPermutationTest(unittest.TestCase):
    def test_unequal_regions_permute_without_replacement(self):
        scores = np.arange(30, dtype=float).reshape(15, 2)
        regions = np.array(["a"] * 2 + ["b"] * 5 + ["c"] * 8)
        rng = np.random.default_rng(123)
        shuffled = exchange_region_blocks(scores, regions, rng)
        self.assertEqual(shuffled.shape, scores.shape)
        # Exact multiset preservation: every row appears once (no with-replacement duplication).
        self.assertTrue(np.allclose(np.sort(shuffled[:, 0]), np.sort(scores[:, 0])))
        self.assertTrue(np.allclose(np.sort(shuffled[:, 1]), np.sort(scores[:, 1])))

    def test_equal_regions_exchange_blocks_intact(self):
        scores = np.arange(12, dtype=float)[:, None]
        regions = np.array(["r0"] * 4 + ["r1"] * 4 + ["r2"] * 4)
        shuffled = exchange_region_blocks(scores, regions, np.random.default_rng(1))
        original_blocks = {tuple(scores[i : i + 4, 0].tolist()) for i in (0, 4, 8)}
        shuffled_blocks = {tuple(shuffled[i : i + 4, 0].tolist()) for i in (0, 4, 8)}
        self.assertEqual(shuffled_blocks, original_blocks)


class UpstreamArtifactsTest(unittest.TestCase):
    def test_protomil_payload_metadata_roundtrip(self):
        rng = np.random.default_rng(3)
        feat_cols = ["f0", "f1", "f2"]
        rows = []
        bags = {}
        for idx, rid in enumerate(["r0", "r1", "r2", "r3"]):
            bag = rng.normal(size=(4, 3)).astype(np.float32)
            bags[rid] = bag
            for wid in range(4):
                rows.append({
                    "region_id": rid,
                    "window_id": wid,
                    "f0": float(bag[wid, 0]),
                    "f1": float(bag[wid, 1]),
                    "f2": float(bag[wid, 2]),
                })
        windows = pd.DataFrame(rows)
        tr0 = pd.DataFrame({"bag": [bags["r2"], bags["r3"]]}, index=["r2", "r3"])
        m0 = ProtoMILModel(epochs=1, patience=0, seed=0).fit(tr0, pd.Series([0, 1], index=["r2", "r3"]))
        tr1 = pd.DataFrame({"bag": [bags["r0"], bags["r1"]]}, index=["r0", "r1"])
        m1 = ProtoMILModel(epochs=1, patience=0, seed=1).fit(tr1, pd.Series([0, 1], index=["r0", "r1"]))
        with tempfile.TemporaryDirectory() as tmp:
            save_fold(tmp, 0, protomil_payload(m0, feature_cols=feat_cols, val_regions=["r0", "r1"]))
            save_fold(tmp, 1, protomil_payload(m1, feature_cols=feat_cols, val_regions=["r2", "r3"]))
            # No fold column, no region_to_fold, no feature_cols required when saved in checkpoint.
            sims = load_protomil_similarities(tmp, windows)
        self.assertEqual(sims.shape, (len(windows), N_PROTO))
        self.assertTrue(np.isfinite(sims).all())

    def test_space_gm_cell_and_window_embeddings(self):
        coords = np.array([
            [10.0, 10.0],
            [20.0, 15.0],
            [30.0, 25.0],
            [120.0, 120.0],
            [130.0, 125.0],
        ], dtype=np.float64)
        type_ids = np.array([0, 1, 0, 1, 0], dtype=np.float32)
        biomarkers = np.ones((5, 2), dtype=np.float32)
        graph = build_region_graph(coords, type_ids, biomarkers, np.zeros((5, 0), dtype=np.float32), microns_per_pixel=1.0)
        model = SpaceGMCellModel(n_types=2, n_extra=4, emb_dim=8, n_layers=2)
        c_emb = cell_embeddings(model, graph)
        self.assertEqual(c_emb.shape, (5, 8))
        self.assertTrue(np.isfinite(c_emb).all())

        region = RegionData(
            region_id="reg0",
            coordinates=pd.DataFrame(coords, columns=["x", "y"], index=[f"c{i}" for i in range(5)]),
            expression=None,
            cell_types=None,
            microns_per_pixel=1.0,
        )
        w_emb = window_embeddings(region, c_emb, cell_mask=np.linspace(0.1, 0.9, 5))
        self.assertGreater(len(w_emb), 0)
        self.assertIn("attribution", w_emb.columns)
        for j in range(8):
            self.assertIn(f"emb_{j}", w_emb.columns)

    def test_space_gm_neighborhood_cache_matches_direct_subgraphs(self):
        coords = np.array([
            [10.123456, 10.891234],
            [20.456789, 15.678912],
            [30.789123, 25.456789],
            [120.234567, 120.345678],
            [130.567891, 125.234567],
        ], dtype=np.float64)
        graph = build_region_graph(
            coords,
            np.array([0, 1, 0, 1, 0], dtype=np.float32),
            np.ones((5, 2), dtype=np.float32),
            np.zeros((5, 0), dtype=np.float32),
            microns_per_pixel=1.0,
        )
        packed = precompute_three_hop_subgraphs(graph)
        cached = materialize_three_hop_subgraphs(graph, packed)
        for center, cached_subgraph in enumerate(cached):
            direct = three_hop_subgraph(graph, center)
            self.assertTrue(np.array_equal(cached_subgraph["C"], direct["C"][:, :1]))
            self.assertTrue(np.array_equal(cached_subgraph["edge_index"], direct["edge_index"]))
            self.assertTrue(np.array_equal(cached_subgraph["global_index"], direct["global_index"]))
            self.assertEqual(cached_subgraph["center_local"], direct["center_local"])

        with tempfile.TemporaryDirectory() as tmp:
            path = neighborhood_cache_path(tmp, "bc_jackson2020", "region/0")
            save_neighborhood_cache(path, graph)
            restored = load_neighborhood_cache(path, coords)
            self.assertTrue(np.array_equal(restored["global_index"], packed["global_index"]))
            with self.assertRaises(ValueError):
                load_neighborhood_cache(path, coords + 1)

        graph["neighborhood_cache"] = restored
        model = SpaceGMCellModel(n_types=2, n_extra=4, emb_dim=8, n_layers=1)
        model.epochs = 1
        model.fit_regions([graph], np.array([1.0], dtype=np.float32))
        self.assertEqual(len(graph["_prepared_subgraphs"]), len(coords))
        model.eval()
        samples = graph["_prepared_subgraphs"][:2]
        direct = [three_hop_subgraph(graph, center) for center in range(2)]
        with torch.no_grad():
            expected = torch.stack([
                model.subgraph_logit(
                    torch.as_tensor(sample["C"], dtype=torch.float32, device=model.device),
                    torch.as_tensor(sample["edge_index"], dtype=torch.int64, device=model.device),
                )
                for sample in direct
            ])
            actual = model._batch_subgraph_logits(samples)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

        target = model.region_probability(direct).detach()
        lam = 1e-2
        phi_full = torch.linspace(-0.2, 0.2, len(coords), device=model.device, requires_grad=True)
        weight_full = torch.sigmoid(phi_full)
        predicted_full = model.region_probability(direct, mask=weight_full)
        loss = torch.nn.functional.binary_cross_entropy(predicted_full, target) + lam * weight_full.sum()
        grad_full = torch.autograd.grad(loss, phi_full)[0]

        phi_chunked = phi_full.detach().clone().requires_grad_(True)
        weight_chunked = torch.sigmoid(phi_chunked)
        _, grad_weight = _masked_prediction_gradient(
            model,
            direct,
            weight_chunked,
            target,
            lam,
            chunk_size=2,
        )
        grad_chunked = torch.autograd.grad(weight_chunked, phi_chunked, grad_weight)[0]
        self.assertTrue(torch.allclose(grad_chunked, grad_full, atol=1e-6, rtol=1e-5))

    def test_rf_feature_shap_from_checkpoints(self):
        rng = np.random.default_rng(11)
        x = pd.DataFrame({
            "region_id": np.repeat(["r0", "r1", "r2", "r3"], 6),
            "window_id": np.tile(np.arange(6), 4),
            "f0": rng.normal(size=24),
            "f1": rng.normal(size=24),
            "f2": rng.normal(size=24),
        })
        y = pd.Series((x["f0"] > 0).astype(int).to_numpy(), index=x.index)
        m0 = RandomForestModel(seed=0, n_estimators=10).fit(x.loc[x["region_id"].isin(["r2", "r3"]), ["f0", "f1", "f2"]], y.loc[x["region_id"].isin(["r2", "r3"])])
        m1 = RandomForestModel(seed=1, n_estimators=10).fit(x.loc[x["region_id"].isin(["r0", "r1"]), ["f0", "f1", "f2"]], y.loc[x["region_id"].isin(["r0", "r1"])])

        direct = feature_shap_vectors(m0, x[["f0", "f1", "f2"]], n_samples=4, seed=0)
        self.assertEqual(direct.shape, (24, 3))
        self.assertTrue(np.isfinite(direct).all())

        with tempfile.TemporaryDirectory() as tmp:
            save_fold(tmp, 0, rf_payload(m0, val_regions=["r0", "r1"]))
            save_fold(tmp, 1, rf_payload(m1, val_regions=["r2", "r3"]))
            shap_df = load_rf_feature_shap_from_checkpoints(tmp, x, n_samples=4, seed=0)
        self.assertEqual(len(shap_df), 24)
        self.assertTrue({"shap_f0", "shap_f1", "shap_f2"} <= set(shap_df.columns))
        self.assertTrue(np.isfinite(shap_df[["shap_f0", "shap_f1", "shap_f2"]].to_numpy()).all())


class RunnerEndToEndTest(unittest.TestCase):
    def test_run_prototype_learning_end_to_end_all_four_methods(self):
        rng = np.random.default_rng(99)
        dataset = "hnc_wu2022"
        motif = "cd8_clustering"
        other_motif = "immune_exclusion"
        regions = [f"reg{i}" for i in range(6)]
        n_win = 5

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            win_dir = root / "windows"
            bag_dir = root / "bags"
            feat_dir = root / "features"
            pm_ckpt_dir = root / "pm_ckpt"
            rf_ckpt_dir = root / "rf_ckpt"
            cyto_dir = root / "cyto"
            sgm_dir = root / "sgm"
            shap_dir = root / "shap"
            out_dir = root / "out"
            for d in (win_dir, bag_dir, feat_dir):
                d.mkdir(parents=True, exist_ok=True)

            # Build window features, motif score_used long table, and bag labels
            feat_rows = []
            win_rows = []
            bag_rows = []
            bags_by_reg = {}
            for r_idx, rid in enumerate(regions):
                label = int(r_idx % 2)
                bag_rows.append({
                    "region_id": rid,
                    "patient_id": f"p{r_idx}",
                    f"{motif}_label_v2": label,
                    f"{other_motif}_label_v2": 1 - label,
                })
                bag = rng.normal(loc=float(label) * 2.0, size=(n_win, 4)).astype(np.float32)
                bags_by_reg[rid] = bag
                for wid in range(n_win):
                    feat_rows.append({
                        "region_id": rid,
                        "window_id": wid,
                        "n_cells": 20 + wid * 5 + r_idx,
                        "composition__a": float(bag[wid, 0]),
                        "composition__b": float(bag[wid, 1]),
                        "composition__c": float(bag[wid, 2]),
                        "composition__d": float(bag[wid, 3]),
                    })
                    win_rows.append({
                        "region_id": rid,
                        "window_id": wid,
                        "motif_id": motif,
                        "score_used": float(bag[wid, 0] + 0.1 * wid),
                        "label": float(label),
                    })
                    win_rows.append({
                        "region_id": rid,
                        "window_id": wid,
                        "motif_id": other_motif,
                        "score_used": float(-bag[wid, 1]),
                        "label": float(1 - label),
                    })

            feats_df = pd.DataFrame(feat_rows)
            wins_df = pd.DataFrame(win_rows)
            bags_df = pd.DataFrame(bag_rows)
            feats_df.to_csv(feat_dir / f"{dataset}_panel.csv", index=False)
            wins_df.to_csv(win_dir / f"{dataset}_windows_noisy.csv", index=False)
            bags_df.to_csv(bag_dir / f"{dataset}_v2_noisy.csv", index=False)

            feat_cols = ["composition__a", "composition__b", "composition__c", "composition__d"]

            # 1. ProtoMIL checkpoints (2 folds)
            pm_task = pm_ckpt_dir / dataset / motif / "protomil"
            fold_splits = [
                (["reg3", "reg4", "reg5"], ["reg0", "reg1", "reg2"]),
                (["reg0", "reg1", "reg2"], ["reg3", "reg4", "reg5"]),
            ]
            for fold_id, (tr_regs, va_regs) in enumerate(fold_splits):
                tr_df = pd.DataFrame({"bag": [bags_by_reg[r] for r in tr_regs]}, index=tr_regs)
                y_tr = pd.Series([int(i % 2) for i, r in enumerate(regions) if r in tr_regs], index=tr_regs)
                pm = ProtoMILModel(epochs=1, patience=0, seed=fold_id).fit(tr_df, y_tr)
                save_fold(pm_task, fold_id, protomil_payload(pm, feature_cols=feat_cols, val_regions=va_regs))

                # 4. RF checkpoints for out-of-fold feature SHAP
                tr_sub = feats_df[feats_df["region_id"].isin(tr_regs)]
                y_win = tr_sub["region_id"].map(dict(zip(bags_df["region_id"], bags_df[f"{motif}_label_v2"]))).astype(int)
                rf = RandomForestModel(seed=fold_id, n_estimators=8).fit(tr_sub[feat_cols], y_win)
                save_fold(rf_ckpt_dir / dataset / motif / "rf", fold_id, rf_payload(rf, val_regions=va_regs))

            # 2. CytoCommunity out-of-fold soft probabilities
            cyto_task = cyto_dir / dataset / motif
            cyto_task.mkdir(parents=True, exist_ok=True)
            cyto_df = feats_df[["region_id", "window_id", "n_cells"]].copy()
            probs = rng.dirichlet(np.ones(4), size=len(cyto_df))
            for k in range(4):
                cyto_df[f"q_{k}"] = probs[:, k]
            cyto_df.iloc[:15].to_csv(cyto_task / "fold0_windows.csv", index=False)
            cyto_df.iloc[15:].to_csv(cyto_task / "fold1_windows.csv", index=False)

            # 3. Space-GM out-of-fold embeddings + attributions
            sgm_task = sgm_dir / dataset / motif
            sgm_task.mkdir(parents=True, exist_ok=True)
            sgm_df = feats_df[["region_id", "window_id", "n_cells"]].copy()
            sgm_df["attribution"] = np.linspace(0.0, 1.0, len(sgm_df))
            for j in range(6):
                sgm_df[f"emb_{j}"] = rng.normal(size=len(sgm_df))
            sgm_df.to_csv(sgm_task / "fold0_embeddings.csv", index=False)

            model_df, motif_df = run_prototype_learning(
                methods=["all"],
                datasets=[dataset],
                motif=motif,
                families=("composition",),
                window_dir=win_dir,
                bag_dir=bag_dir,
                feature_dir=feat_dir,
                protomil_checkpoint_dir=pm_ckpt_dir,
                rf_checkpoint_dir=rf_ckpt_dir,
                cytocommunity_dir=cyto_dir,
                space_gm_dir=sgm_dir,
                shap_dir=shap_dir,
                n_communities=3,
                shap_samples=4,
                target_size=25,
                high_activation_cap=10,
                n_perm=20,
                seed=0,
                out_dir=out_dir,
            )

            self.assertEqual(set(model_df["method"]), {"protomil", "cytocommunity", "space_gm", "shap"})
            self.assertEqual(len(model_df), 4)
            # 2 motifs on hnc_wu2022 × 4 methods = 8 motif capture rows
            self.assertEqual(len(motif_df), 8)
            self.assertTrue((model_df["crossing_status"] == CROSSING_STATUS).all())
            self.assertTrue((out_dir / "model_summary.csv").is_file())
            self.assertTrue((out_dir / "motif_capture_summary.csv").is_file())
            for path in model_df["heatmap_path"]:
                self.assertTrue(Path(path).is_file())
                self.assertGreater(Path(path).stat().st_size, 0)
            for path in model_df["overlap_csv"]:
                self.assertTrue(Path(path).is_file())


if __name__ == "__main__":
    unittest.main()

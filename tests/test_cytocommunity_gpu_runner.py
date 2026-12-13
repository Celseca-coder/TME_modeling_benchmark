"""GPU fold scheduling and resume behavior without requiring CUDA."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.run_cytocommunity_supervised_gpus import assign_jobs, merge_metrics


class GPUFoldRunnerTest(unittest.TestCase):
    def test_only_missing_folds_are_assigned_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in (0, 1, 2, 3):
                path = root / "bc_jackson2020" / "tumor_high" / f"fold{fold}_windows.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            datasets = {"bc_jackson2020": ["tumor_high", "apc_t_contact"]}
            jobs = assign_jobs(root, datasets, ["0", "1", "2", "3"], False)
            assigned = [fold for by_dataset in jobs.values()
                        for fold in by_dataset.get("bc_jackson2020", [])]
            self.assertEqual(sorted(assigned), [0, 1, 2, 3, 4])
            self.assertEqual(len(set(assigned)), 5)
            for fold in range(5):
                for motif in datasets["bc_jackson2020"]:
                    path = root / "bc_jackson2020" / motif / f"fold{fold}_windows.csv"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            self.assertFalse(any(assign_jobs(root, datasets, ["0", "1"], False).values()))
            self.assertEqual(
                sum(map(len, assign_jobs(root, datasets, ["0", "1"], True).values())),
                2,
            )

    def test_metrics_merge_keeps_newest_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared, private = Path(tmp) / "shared.csv", Path(tmp) / "private.csv"
            columns = ["dataset", "motif", "knn", "fold", "auroc_window_mean"]
            pd.DataFrame([["ds", "motif", 5, 0, 0.1]], columns=columns).to_csv(shared, index=False)
            pd.DataFrame([["ds", "motif", 5, 0, 0.2]], columns=columns).to_csv(private, index=False)
            merge_metrics(shared, private)
            self.assertEqual(len(pd.read_csv(shared)), 1)
            self.assertAlmostEqual(pd.read_csv(shared)["auroc_window_mean"].iloc[0], 0.2)


if __name__ == "__main__":
    unittest.main()

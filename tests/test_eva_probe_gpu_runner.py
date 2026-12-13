"""GPU scheduling and isolated-output tests for the EVA + Probe launcher."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_eva_probe_gpus import (
    build_parser,
    choose_gpu,
    gpu_memory,
    merge_results,
    run,
    worker_command,
)


class GPUProbeRunnerTest(unittest.TestCase):
    def test_gpu_memory_and_headroom(self):
        with patch("scripts.run_eva_probe_gpus.subprocess.run") as query:
            query.return_value.stdout = "0, 24576, 9000\n1, 24576, 18000\n2, 24576, 2000\n"
            readings = gpu_memory([0, 1, 2])
        self.assertEqual(readings[1], (24576, 18000))
        self.assertEqual(choose_gpu(readings, set(), 10000, 4096), 1)
        self.assertIsNone(choose_gpu(readings, {1}, 10000, 4096))
        self.assertEqual(choose_gpu(readings, {1}, 8000, 4096), 0)

    def test_commands_use_dataset_specific_output_and_forward_paths(self):
        args = build_parser().parse_args([
            "--gpus", "0", "1", "2", "3",
            "--data-root", "/data/cells", "--pseudo-root", "/data/pseudo",
            "--batch-size", "4", "--window-dir", "/data/windows",
            "--bag-dir", "/data/bags",
        ])
        cmd = worker_command(args, "hnc_wu2022", Path("/output"))
        self.assertEqual(cmd[cmd.index("--datasets") + 1], "hnc_wu2022")
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], "/output/per_dataset/hnc_wu2022")
        self.assertEqual(cmd[cmd.index("--batch-size") + 1], "4")
        self.assertIn("/data/windows", cmd)
        self.assertIn("/data/bags", cmd)

    def test_merge_results_only_combines_completed_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset in ("hnc_wu2022", "tnbc_wang2023"):
                base = root / "per_dataset" / dataset / "extreme20_noisy"
                base.mkdir(parents=True)
                for filename in ("eva_probe_fold_metrics.csv", "eva_probe_layer_summary.csv"):
                    with (base / filename).open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=["dataset", "value"])
                        writer.writeheader()
                        writer.writerow({"dataset": dataset, "value": "1"})
            merge_results(root, ["hnc_wu2022", "tnbc_wang2023"], "extreme20", "noisy")
            with (root / "extreme20_noisy" / "eva_probe_layer_summary.csv").open(newline="") as stream:
                self.assertEqual(
                    [row["dataset"] for row in csv.DictReader(stream)],
                    ["hnc_wu2022", "tnbc_wang2023"],
                )

    def test_scheduler_uses_distinct_visible_devices_and_limits_allocator(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args([
                "--gpus", "2", "3", "--datasets", "hnc_wu2022", "tnbc_wang2023",
                "--data-root", "/data/cells", "--pseudo-root", "/data/pseudo",
                "--out-dir", tmp, "--poll-seconds", "0.001",
            ])
            launched = []

            class Finished:
                def poll(self):
                    return 0

            def spawn(command, *, cwd, env, stdout, stderr):
                launched.append((command, env.copy()))
                return Finished()

            with (
                patch("scripts.run_eva_probe_gpus.gpu_memory", return_value={
                    2: (24576, 20000), 3: (24576, 19000),
                }),
                patch("scripts.run_eva_probe_gpus.subprocess.Popen", side_effect=spawn),
                patch("scripts.run_eva_probe_gpus.time.sleep"),
            ):
                self.assertEqual(run(args), 0)
            self.assertEqual(
                {env["CUDA_VISIBLE_DEVICES"] for _cmd, env in launched},
                {"2", "3"},
            )
            for _cmd, env in launched:
                self.assertGreater(float(env["EVA_GPU_MEMORY_FRACTION"]), 0)
                self.assertLess(float(env["EVA_GPU_MEMORY_FRACTION"]), 1)


if __name__ == "__main__":
    unittest.main()

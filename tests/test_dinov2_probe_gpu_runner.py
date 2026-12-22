"""GPU scheduling tests for the DINOv2 + Probe launcher."""
from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_dinov2_probe_gpus import build_parser, worker_command


class DINOv2GPUProbeRunnerTest(unittest.TestCase):
    def test_worker_points_to_dinov2_eval_script(self):
        args = build_parser().parse_args([
            "--gpus", "0",
            "--data-root", "/data/cells",
            "--pseudo-root", "/data/pseudo",
        ])
        cmd = worker_command(args, "hnc_wu2022", Path("/output"))
        self.assertTrue(str(cmd[1]).endswith("eval_dinov2_probe_window_importance.py"))
        self.assertEqual(cmd[cmd.index("--datasets") + 1], "hnc_wu2022")
        self.assertEqual(cmd[cmd.index("--model-name") + 1], "vit_base_patch14_dinov2.lvd142m")
        layer_idx = cmd.index("--layers")
        self.assertEqual(cmd[layer_idx + 1: layer_idx + 5], ["3", "6", "9", "12"])
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], "/output/per_dataset/hnc_wu2022")


if __name__ == "__main__":
    unittest.main()
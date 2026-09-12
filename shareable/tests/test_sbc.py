from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from oddrin_npe.core.sbc import (
    central_coverage,
    diagnostics,
    ecdf_max_deviation,
    familywise_dkw_radius,
    plot_rank_ecdfs,
    randomized_normalized_ranks,
)


class Phase32GaussianSBCTest(unittest.TestCase):
    def test_randomized_rank_formula_and_replay(self):
        posterior = torch.tensor([
            [[0.0, 2.0], [1.0, 2.0], [2.0, 4.0]],
            [[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]],
        ])
        truth = torch.tensor([[1.0, 3.0], [0.0, 3.0]])
        uniforms = torch.rand(
            (2, 2), generator=torch.Generator().manual_seed(123),
            dtype=torch.float64)
        expected = torch.tensor([[1.0, 2.0], [0.0, 3.0]],
                                dtype=torch.float64)
        ties_plus_truth = torch.tensor([[2.0, 1.0], [1.0, 1.0]],
                                       dtype=torch.float64)
        expected = (expected + uniforms * ties_plus_truth) / 4.0
        actual = randomized_normalized_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(123))
        self.assertTrue(torch.equal(actual, expected))
        replay = randomized_normalized_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(123))
        self.assertTrue(torch.equal(actual, replay))

    def test_ecdf_deviation_known_values(self):
        value = np.array([0.1, 0.3, 0.7, 0.9])
        expected = max(
            np.max(np.arange(1, 5) / 4 - value),
            np.max(value - np.arange(0, 4) / 4),
        )
        self.assertAlmostEqual(ecdf_max_deviation(value), expected)
        self.assertGreater(familywise_dkw_radius(200, 12), 0.0)

    def test_exchangeable_synthetic_ensemble_is_calibrated(self):
        generator = torch.Generator().manual_seed(9321)
        all_draws = torch.randn(1500, 401, 2, generator=generator)
        posterior, truth = all_draws[:, :400], all_draws[:, 400]
        ranks = randomized_normalized_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(44))
        prior = torch.randn(20_000, 2, generator=torch.Generator().manual_seed(9))
        report = diagnostics(ranks, posterior, truth, prior, ["a", "b"])
        self.assertTrue(report["all_parameters_inside_familywise_dkw_band"])
        self.assertGreater(report["bonferroni_minimum_cvm_p"], 0.05)
        self.assertLess(abs(report["aggregate_coverage"]["coverage90"] - 0.9),
                        0.03)

    def test_central_coverage_shapes(self):
        posterior = torch.arange(60, dtype=torch.float32).reshape(2, 10, 3)
        truth = posterior[:, 5]
        result = central_coverage(posterior, truth)
        self.assertEqual(set(result), {0.5, 0.8, 0.9, 0.95})
        for value in result.values():
            self.assertEqual(value.shape, (3,))

    def test_plot_writes_one_file_per_parameter_and_grid(self):
        generator = torch.Generator().manual_seed(71)
        draws = torch.randn(300, 101, 2, generator=generator)
        posterior, truth = draws[:, :100], draws[:, 100]
        ranks = randomized_normalized_ranks(
            posterior, truth,
            tie_generator=torch.Generator().manual_seed(72))
        prior = torch.randn(5000, 2, generator=torch.Generator().manual_seed(73))
        report = diagnostics(ranks, posterior, truth, prior,
                             ["parameter one", "parameter/two"])
        with tempfile.TemporaryDirectory() as directory:
            paths = plot_rank_ecdfs(ranks, report, Path(directory), stem="test")
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.exists() and path.stat().st_size > 1000
                                for path in paths))


if __name__ == "__main__":
    unittest.main()

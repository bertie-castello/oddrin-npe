"""Synthetic CPU self-tests for RF preconditioning invariants."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npe_oddrin.precondition import (
    effective_sample_size,
    leaf_normalized_proximity,
    normalize_weights,
    observation_leaf_scores,
    uniform_mix_for_target_ess,
)


class PreconditioningInvariantTests(unittest.TestCase):
    def test_weight_normalization(self):
        weights = normalize_weights(np.array([0.0, 2.0, 3.0, 5.0]))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=15)
        self.assertTrue(np.all(weights >= 0))
        with self.assertRaises(ValueError):
            normalize_weights(np.array([1.0, -1.0]))

    def test_exact_leaf_normalized_formula(self):
        # Tree 1: observation leaf contains rows 0,1. Tree 2: rows 0,2.
        leaves = np.array([[1, 5], [1, 6], [2, 5], [2, 6]])
        observed = np.array([1, 5])
        expected = np.array([0.50, 0.25, 0.25, 0.00])
        actual = leaf_normalized_proximity(leaves, observed)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

        query = np.array([[1, 5], [2, 6]])
        scores = observation_leaf_scores(query, observed, leaves)
        np.testing.assert_allclose(scores, np.array([0.5, 0.0]),
                                   rtol=0, atol=1e-15)

    def test_uniform_mix_hits_ess_target_and_preserves_support(self):
        raw = normalize_weights(np.array([0.7, 0.2, 0.1, 0.0]))
        target = 3.0
        mixed, rho, achieved = uniform_mix_for_target_ess(raw, target)
        self.assertGreater(rho, 0.0)
        self.assertLess(rho, 1.0)
        self.assertAlmostEqual(achieved, target, places=12)
        self.assertAlmostEqual(effective_sample_size(mixed), target, places=12)
        self.assertTrue(np.all(mixed > 0))

        uniform, rho_uniform, ess_uniform = uniform_mix_for_target_ess(raw, 4.0)
        np.testing.assert_allclose(uniform, np.full(4, 0.25), atol=1e-15)
        self.assertEqual(rho_uniform, 0.0)
        self.assertAlmostEqual(ess_uniform, 4.0, places=12)

        # A target below the raw forest ESS is unattainable by mixing toward
        # uniform, but support must still be preserved and achieved ESS honest.
        floored, rho_floor, ess_floor = uniform_mix_for_target_ess(raw, 1.1)
        self.assertLess(rho_floor, 1.0)
        self.assertTrue(np.all(floored > 0))
        self.assertGreater(ess_floor, 1.1)

    def test_final_leaf_weight_is_x_only(self):
        # Rows 0 and 1 have identical simulated summaries but deliberately
        # different theta labels. A frozen tree maps them to identical leaves,
        # so the final proximity weight cannot distinguish their theta values.
        summaries = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 3.0]])
        theta = np.array([-100.0, 100.0, 7.0])
        del theta  # theta is intentionally not an argument to the leaf formula
        leaves = np.column_stack((
            np.where(summaries[:, 0] < 1.0, 4, 9),
            np.where(summaries[:, 1] < 2.0, 2, 8),
        ))
        weights = leaf_normalized_proximity(leaves, np.array([4, 2]))
        self.assertEqual(weights[0], weights[1])


if __name__ == "__main__":
    unittest.main()

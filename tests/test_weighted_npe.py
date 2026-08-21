from __future__ import annotations

import unittest

import numpy as np
import torch

from npe_oddrin.weighted_npe import (
    screen_cross_split_duplicates,
    split_validation_roles,
    summary_alignment_diagnostics,
    verify_preconditioning_arrays,
    verify_raw_train_outcome_hashes,
    weighted_population_moments,
)


class WeightedNPEInvariantTests(unittest.TestCase):
    def test_weighted_population_moments_use_no_bessel_correction(self):
        value = torch.tensor([[1.0, 2.0], [3.0, 6.0], [9.0, 8.0]])
        weight = np.array([0.2, 0.3, 0.5])
        mean, sd = weighted_population_moments(value, weight, chunk_size=2)
        expected_mean = np.sum(weight[:, None] * value.numpy(), axis=0)
        expected_var = np.sum(
            weight[:, None] * (value.numpy() - expected_mean) ** 2, axis=0)
        np.testing.assert_allclose(mean.numpy(), expected_mean, rtol=0, atol=1e-14)
        np.testing.assert_allclose(sd.numpy() ** 2, expected_var,
                                   rtol=0, atol=1e-13)

    def test_preconditioning_partition_and_positive_support(self):
        theta = np.arange(24, dtype=float).reshape(8, 3)
        summary = np.arange(32, dtype=float).reshape(8, 4)
        fit, validation = np.arange(6), np.arange(6, 8)
        fw = np.array([1, 2, 3, 4, 5, 6], dtype=float)
        vw = np.array([1, 2], dtype=float)
        fw /= fw.sum(); vw /= vw.sum()
        audit = verify_preconditioning_arrays(
            theta, summary, fit, validation, fw, vw,
            expected_fit_ess=1.0 / np.square(fw).sum())
        self.assertTrue(audit["strictly_positive_support"])
        bad = fw.copy(); bad[0] = 0; bad /= bad.sum()
        with self.assertRaisesRegex(ValueError, "preserve every row"):
            verify_preconditioning_arrays(
                theta, summary, fit, validation, bad, vw)

    def test_duplicate_pair_screen_fails_cross_split(self):
        theta = np.array([[1., 2.], [3., 4.], [1., 2.], [7., 8.]])
        summary = np.array([[5., 6.], [2., 3.], [5., 6.], [0., 1.]])
        with self.assertRaisesRegex(ValueError, "cross the split"):
            screen_cross_split_duplicates(
                theta, summary, np.array([0, 1]), np.array([2, 3]))
        audit = screen_cross_split_duplicates(
            theta[:3], summary[:3], np.array([0, 2]), np.array([1]))
        self.assertEqual(audit["cross_split_key_count"], 0)

    def test_validation_roles_are_deterministic_disjoint_full_cover(self):
        validation = np.array([2, 4, 7, 11, 15, 18, 23, 29], dtype=np.int64)
        weights = np.arange(1, len(validation) + 1, dtype=np.float64)
        first = split_validation_roles(validation, weights, seed=12345)
        second = split_validation_roles(validation, weights, seed=12345)
        np.testing.assert_array_equal(
            first.early_stopping_index, second.early_stopping_index)
        np.testing.assert_array_equal(
            first.calibration_index, second.calibration_index)
        self.assertEqual(
            len(np.intersect1d(first.early_stopping_index,
                               first.calibration_index)), 0)
        np.testing.assert_array_equal(
            np.sort(np.concatenate((first.early_stopping_index,
                                    first.calibration_index))), validation)
        self.assertAlmostEqual(first.early_stopping_weights.sum(), 1.0)
        self.assertAlmostEqual(first.calibration_weights.sum(), 1.0)
        self.assertTrue(first.audit["calibration_unused_for_early_stopping"])
        self.assertFalse(first.audit["assignment_uses_outcomes_or_summaries"])

    def test_raw_outcome_hash_rejects_one_float32_mutation(self):
        event = np.arange(20, dtype=np.float32).reshape(5, 4)
        poly = np.arange(30, dtype=np.float32).reshape(5, 6)
        from npe_oddrin.precondition import sha256_array
        expected_event = sha256_array(event)
        expected_poly = sha256_array(poly)
        verify_raw_train_outcome_hashes(
            event, poly, expected_event_sha256=expected_event,
            expected_poly_sha256=expected_poly)
        changed = event.copy()
        changed[2, 1] = np.nextafter(changed[2, 1], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, "event_x hash drift"):
            verify_raw_train_outcome_hashes(
                changed, poly, expected_event_sha256=expected_event,
                expected_poly_sha256=expected_poly)

    def test_summary_alignment_allows_last_place_platform_drift_only(self):
        reference = np.array([[0.0, 2.0], [-3.0, 10.0]], dtype=np.float64)
        current = reference + np.array([[2e-8, -3e-8], [5e-8, -8e-8]])
        report = summary_alignment_diagnostics(current, reference)
        self.assertTrue(report["within_declared_tolerance"])
        self.assertEqual(report["exact_mismatched_entries"], 4)
        with self.assertRaisesRegex(ValueError, "platform tolerance"):
            summary_alignment_diagnostics(
                reference + np.array([[2e-6, 0.0], [0.0, 0.0]]), reference)


if __name__ == "__main__":
    unittest.main()

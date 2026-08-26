"""Synthetic and lock-layer tests for the isolated Phase-29 screen."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from npe_oddrin.powerpost29 import (
    AffineCalibrator,
    BETA_GRID,
    GATES,
    array_sha256,
    classifier_metrics,
    deterministic_derangement,
    evaluate_release_gate,
    fit_affine_calibrator,
    frozen_bank_roles,
    load_redacted_design,
    retrieval_metrics,
    snis_diagnostics,
)


ROOT = Path(__file__).resolve().parents[1]


class Phase29ProtocolTests(unittest.TestCase):
    def test_frozen_split_precedes_normalization_and_has_disjoint_roles(self):
        roles = frozen_bank_roles()
        self.assertEqual((len(roles.fit), len(roles.validation)), (49_152, 12_288))
        self.assertEqual((len(roles.early), len(roles.calibration), len(roles.audit)),
                         (4_096, 4_096, 4_096))
        self.assertTrue(roles.provenance["created_before_any_fitted_normalization"])
        self.assertTrue(roles.provenance["fit_normalization_only"])
        self.assertEqual(len(np.intersect1d(roles.fit, roles.validation)), 0)
        self.assertEqual(len(np.intersect1d(roles.early, roles.calibration)), 0)
        self.assertEqual(len(np.intersect1d(roles.early, roles.audit)), 0)
        self.assertEqual(len(np.intersect1d(roles.calibration, roles.audit)), 0)

    def test_negative_pairing_is_exact_repeatable_derangement(self):
        index = np.arange(103, dtype=np.int64)
        first = deterministic_derangement(index, 2901)
        second = deterministic_derangement(index, 2901)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.any(first == index))
        np.testing.assert_array_equal(np.sort(first), index)
        self.assertNotEqual(array_sha256(first),
                            array_sha256(deterministic_derangement(index, 2902)))

    def test_affine_calibrator_recovers_known_probability_scale(self):
        rng = np.random.default_rng(2902)
        raw = rng.normal(size=50_000)
        eta = -0.30 + 1.70 * raw
        probability = 1.0 / (1.0 + np.exp(-eta))
        label = (rng.random(len(raw)) < probability).astype(np.float64)
        fitted = fit_affine_calibrator(raw, label)
        self.assertAlmostEqual(fitted.intercept, -0.30, delta=0.04)
        self.assertAlmostEqual(fitted.slope, 1.70, delta=0.05)

    def test_untruncated_snis_endpoints_and_degeneracy(self):
        diagonal = np.asarray((-3.0, -1.0, 1.0, 3.0))
        grid = np.zeros((5, 8), dtype=np.float64)
        report = snis_diagnostics(diagonal, grid, BETA_GRID)
        self.assertFalse(report["weights_truncated_or_clipped"])
        beta_one = next(row for row in report["rows"] if row["beta"] == 1.0)
        self.assertEqual(beta_one["global"]["ess"], 4.0)
        self.assertAlmostEqual(beta_one["conditional"]["ess_median"], 8.0)
        collapsed = snis_diagnostics(
            np.asarray((0.0, 0.0, 0.0, 100.0)),
            np.tile(np.asarray((0.0, 0.0, 0.0, 100.0)), (3, 1)), (2.0,))
        self.assertLess(collapsed["rows"][0]["global"]["ess"], 1.01)
        self.assertLess(collapsed["rows"][0]["conditional"]["ess_median"], 1.01)

    def test_classifier_and_retrieval_metrics_have_known_ordering(self):
        positive = np.full(20, 2.0)
        negative = np.full(20, -2.0)
        metric = classifier_metrics(positive, negative)
        self.assertEqual(metric["auc"], 1.0)
        retrieve = retrieval_metrics(np.ones(3), np.zeros((3, 7)))
        self.assertEqual(retrieve["mean_percentile"], 1.0)

    def test_release_gate_fails_closed_on_degenerate_weights(self):
        classification = {
            "auc": .75, "bce": .55, "ece": .01,
            "secondary_calibration_intercept": 0.0,
            "secondary_calibration_slope": 1.0,
            "negative_log_mean_ratio": 0.0,
            "joint_log_mean_inverse_ratio": 0.0,
            "absolute_logit_gt20_fraction": 0.0,
        }
        rows = []
        for beta in BETA_GRID:
            rows.append({
                "beta": beta,
                "global": {"relative_ess": 0.001, "max_weight": .9},
                "conditional": {"relative_ess_q10": .001,
                                "relative_ess_median": .001,
                                "max_weight_q95": .9},
            })
        result = {
            "classification": classification,
            "calibrator": {"intercept": 0.0, "slope": 1.0},
            "retrieval": {"mean_percentile": .75},
            "snis": {"rows": rows},
        }
        stability = {
            "audit_pairs": {"pearson": .99, "centered_rmse": .1},
            "conditional_grid": {"pearson": .99, "centered_rmse": .1},
        }
        gate = evaluate_release_gate([result, result], result, stability)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["decision"], "NO_GO")
        self.assertTrue(gate["ratio_reliability_passed"])
        self.assertFalse(gate["global_snis_passed"])
        self.assertFalse(gate["conditional_snis_passed"])

    def test_exact_redacted_artifact_contains_no_numeric_outcome(self):
        path = ROOT / "outputs/legacy/phase21_crosssplit_redacted_design_v2.pt"
        events, audit, _, _ = load_redacted_design(path)
        self.assertEqual(len(events), 170)
        self.assertFalse(audit["outcome_values_present"])
        self.assertFalse(audit["numeric_train_outcomes_referenced"])
        self.assertFalse(audit["numeric_test_outcomes_referenced"])


if __name__ == "__main__":
    unittest.main()

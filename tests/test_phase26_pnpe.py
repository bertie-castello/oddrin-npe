"""CPU-only structural and fail-closed tests for Phase-26 PNPE."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from npe_oddrin.weighted_npe26 import (
    EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256,
    EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256,
    load_phase26_preconditioning,
    strong_local_sbc_gate,
    phase26_validation_roles,
    weighted_context_dependence_gate,
)
from oddrin_npe.core.config import LEGACY_OUTPUT_DIR


ROOT = Path(__file__).resolve().parent.parent
NPZ = LEGACY_OUTPUT_DIR / "pnpe_rf/phase26_pnpe_rf_podbank_weights.npz"
AUDIT = LEGACY_OUTPUT_DIR / "pnpe_rf/phase26_pnpe_rf_podbank_audit.json"


class _ContextSensitiveModel:
    def to(self, _device):
        return self

    def cpu(self):
        return self

    def eval(self):
        return self

    def log_prob(self, theta, _polygon, event):
        return -(theta[:, 0] - event[:, 0]).square()


class Phase26PNPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = load_phase26_preconditioning(NPZ, AUDIT)

    def test_raw_weight_is_locked_and_normalization_is_numerically_audited(self):
        verification = self.frozen.audit[
            "phase26_weighted_training_verification"]
        self.assertEqual(
            verification["raw_fit_weight_sha256"],
            EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256)
        # Regression: this exact artifact sum triggered different normalized
        # byte hashes on macOS NumPy 2.5 and Linux NumPy 2.1.  It must remain
        # accepted without authorizing a different raw artifact.
        self.assertEqual(verification["raw_fit_weight_sum"],
                         0.9999999999999999)
        self.assertTrue(
            verification["derived_normalized_hash_is_not_an_authorization_condition"])
        self.assertTrue(
            verification["all_numerical_normalization_checks_passed"])
        self.assertTrue(all(
            verification["normalization_checks"].values()))
        self.assertAlmostEqual(
            verification["normalized_fit_weight_sum"], 1.0, places=14)
        self.assertAlmostEqual(
            verification["normalized_fit_weight_ess"], 12_288.0, places=7)
        self.assertGreater(verification["normalization_max_absolute_change"], 0)
        self.assertLess(verification["normalization_max_absolute_change"], 2e-19)
        self.assertTrue(np.all(self.frozen.fit_weights > 0))

    def test_validation_roles_are_frozen_and_disjoint(self):
        roles = phase26_validation_roles(self.frozen)
        self.assertEqual(
            roles.audit["roles_split_sha256"],
            EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256)
        self.assertEqual(len(roles.early_stopping_index), 6_144)
        self.assertEqual(len(roles.calibration_index), 6_144)
        self.assertEqual(
            len(np.intersect1d(
                roles.early_stopping_index, roles.calibration_index)), 0)

    def test_one_byte_artifact_change_fails_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / NPZ.name
            shutil.copyfile(NPZ, changed)
            with changed.open("r+b") as handle:
                handle.seek(-1, 2)
                byte = handle.read(1)
                handle.seek(-1, 2)
                handle.write(bytes([byte[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "npz hash drift"):
                load_phase26_preconditioning(changed, AUDIT)

    def test_context_gate_distinguishes_correct_simulated_context(self):
        n = 16
        theta = torch.zeros(n, 2)
        theta[:, 0] = torch.arange(n, dtype=torch.float32)
        event = theta[:, :1].clone()
        polygon = torch.zeros(n, 3)
        gate = weighted_context_dependence_gate(
            _ContextSensitiveModel(), theta, polygon, event,
            np.arange(n, dtype=np.int64), np.ones(n), seed=9,
            max_rows=n, minimum_margin=0.01, device="cpu", batch_size=5)
        self.assertTrue(gate["passed"])
        self.assertFalse(gate["uses_real_outcomes"])
        self.assertGreater(
            gate["mismatched_minus_correct_weighted_nll"], 0.01)

    def test_strong_sbc_gate_rejects_weak_calibration(self):
        row = {
            "parameter": "x", "occupied_rank_bins": 10,
            "mean_rank": 0.5, "rank_sd": 0.25, "coverage90": 0.9,
            "median_posterior_sd_over_local_theta_sd": 0.5,
        }
        passing = {
            "gate": {"passed": True}, "n_sbc": 200, "n_posterior": 600,
            "unique_selected_pairs": 175,
            "rank_result": {
                "per_parameter": [dict(row, parameter=f"p{i}")
                                  for i in range(13)],
                "aggregate": {"coverage90": 0.9},
            },
        }
        self.assertTrue(strong_local_sbc_gate(passing)["passed"])
        weak = dict(passing)
        weak["rank_result"] = {
            "per_parameter": [dict(row, parameter=f"p{i}")
                              for i in range(13)],
            "aggregate": {"coverage90": 0.6},
        }
        self.assertFalse(strong_local_sbc_gate(weak)["passed"])


if __name__ == "__main__":
    unittest.main()

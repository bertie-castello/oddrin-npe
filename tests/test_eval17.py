"""Synthetic-only tests for the isolated Phase17 evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.eval17 import (
    BLOCK_DRAWS, BOOTSTRAP_SEED, N_DRAWS, ensemble_crps, file_sha256,
    joint_ppc_summaries, json_sha256, load_forecast_artifact,
    paired_event_bootstrap, same_law_joint_ppc, score_forecast,
    standardization_from_feature_draws, validate_forecast_pair,
    _variogram_score,
)


def synthetic_layout():
    polygons = [1] * 170
    polygons[-1] += 1_055
    return {
        "event_names": [f"event-{i}" for i in range(170)],
        "event_ids": list(range(1, 171)),
        "event_flags": ["Train"] * 113 + ["Test"] * 57,
        "polygons_per_event": polygons,
    }


def write_artifact(directory: Path, label: str, *, alter_layout=False):
    layout = synthetic_layout()
    if alter_layout:
        layout["event_names"][0] = "drift"
    total = torch.zeros((N_DRAWS, 170), dtype=torch.int64)
    polygon = torch.zeros((N_DRAWS, 1_225), dtype=torch.int64)
    replicate = torch.arange(2).repeat_interleave(2_048)
    count_path = directory / f"{label}_counts.pt"
    torch.save({"total_count": total, "poly_count": polygon,
                "replicate": replicate}, count_path)
    metadata = {
        "candidate": label, "layout": layout,
        "layout_sha256": json_sha256(layout),
        "real_test_outcomes_accessed_or_scored": False,
        "joint_predictive_rows_paired": True,
        "forecast_persisted_before_ppc": True,
        "predictive_replicates": [
            {"replicate": 0, "draws": 2_048,
             "posterior_seed": 11, "predictive_seed": 12},
            {"replicate": 1, "draws": 2_048,
             "posterior_seed": 13, "predictive_seed": 14}],
        "artifacts": {"predictive_counts": {
            "path": str(count_path), "sha256": file_sha256(count_path),
            "total_shape": [N_DRAWS, 170],
            "poly_shape": [N_DRAWS, 1_225], "dtype": "torch.int64"}},
    }
    meta_path = directory / f"{label}_meta.json"
    meta_path.write_text(json.dumps(metadata))
    return meta_path


class Eval17Tests(unittest.TestCase):
    def test_crps_matches_brute_force(self):
        predictive = np.array([[0., 2.], [1., 4.], [3., 5.]])
        observed = np.array([2., 1.])
        got = ensemble_crps(observed, predictive)
        want = []
        for column in range(2):
            x = predictive[:, column]
            want.append(np.mean(np.abs(x - observed[column]))
                        - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))
        np.testing.assert_allclose(got, want, atol=1e-14)

    def test_variogram_matches_direct_formula(self):
        observed = np.array([[0., 1., 2., 3.]])
        predictive = np.array([[[0., 2., 1., 4.]],
                               [[1., 1., 3., 2.]]])
        got = _variogram_score(observed, predictive)[0]
        direct = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                target = abs(observed[0, i] - observed[0, j]) ** .5
                forecast = np.mean(abs(predictive[:, 0, i]
                                       - predictive[:, 0, j]) ** .5)
                direct += (target - forecast) ** 2 / 6
        self.assertAlmostEqual(got, direct, places=14)

    def test_event_score_components_and_structural_empty_exclusion(self):
        class Obs:
            total_count = np.array([0, 100])
            polygon_count = np.array([0, 999, 5])
            empty_polygon = np.array([False, True, False])
            test_event_global = np.array([0, 1])
            test_polygon_global = np.array([0, 1, 2])
            polygon_event_position = np.array([0, 0, 1])
            nonempty_count = np.array([1, 1])
        class Forecast:
            total_count = np.array([[0, 80], [1, 100], [0, 120], [2, 90]])
            polygon_count = np.array([[0, 0, 4], [1, 99, 5],
                                      [0, 9999, 6], [2, 5, 5]])
        feature = np.arange(80, dtype=float).reshape(10, 2, 4) / 10
        standard = standardization_from_feature_draws(feature)
        got = score_forecast(Forecast(), Obs(), standard)
        np.testing.assert_allclose(got["S"], got["C"] + got["T"]
                                   + 0.25 * got["Z"])
        changed = Forecast()
        changed.polygon_count = Forecast.polygon_count.copy()
        changed.polygon_count[:, 1] += 10**8
        again = score_forecast(changed, Obs(), standard)
        for key in got:
            np.testing.assert_allclose(got[key], again[key], equal_nan=True)

    def test_paired_bootstrap_uses_one_exact_event_index_matrix(self):
        delta = np.array([-1., 0., 2., 3.])
        keys = ("C", "T", "Z", "S", "zero_fraction_crps", "variogram")
        comparison = {
            "candidate": {key: delta + 10 for key in keys},
            "reference": {key: np.full(4, 10.) for key in keys},
            "delta": {key: delta.copy() for key in keys},
        }
        got = paired_event_bootstrap(comparison)
        index = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, 4, size=(20_000, 4))
        draw = delta[index].mean(1)
        self.assertEqual(got["metrics"]["C"]["upper_95"],
                         float(np.quantile(draw, .95)))
        self.assertTrue(got["same_event_indices_for_all_metrics"])

    def test_artifact_schema_and_layout_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            candidate = load_forecast_artifact(
                write_artifact(directory, "candidate"), role="candidate")
            reference = load_forecast_artifact(
                write_artifact(directory, "reference"), role="reference")
            validate_forecast_pair(candidate, reference)
            drift = load_forecast_artifact(
                write_artifact(directory, "drift", alter_layout=True), role="drift")
            with self.assertRaises(ValueError):
                validate_forecast_pair(candidate, drift)
            meta = json.loads(candidate.metadata_path.read_text())
            meta["joint_predictive_rows_paired"] = False
            candidate.metadata_path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                load_forecast_artifact(candidate.metadata_path, role="candidate")

    def test_standardization_is_training_draw_only_math(self):
        rng = np.random.default_rng(17)
        feature = rng.normal(size=(100, 3, 4))
        result = standardization_from_feature_draws(feature)
        np.testing.assert_allclose(result.center, feature.mean(0))
        np.testing.assert_allclose(result.scale, feature.std(0))
        self.assertEqual(result.provenance["rows"], 100)

    def test_block_protocol_is_exact(self):
        self.assertEqual(BLOCK_DRAWS, 512)
        self.assertEqual(N_DRAWS // BLOCK_DRAWS, 8)

    def test_joint_ppc_seed_repeatability_without_real_data(self):
        # Minimal duck-typed synthetic axes: two forecast events and three
        # polygons, both events eligible for the summaries.
        class Obs:
            empty_polygon = np.array([False, False, False])
            polygon_event_position = np.array([0, 0, 1])
            nonempty_count = np.array([2, 1])
            test_event_global = np.array([0, 1])
            test_polygon_global = np.array([0, 1, 2])
            total_count = np.array([1, 2])
            polygon_count = np.array([0, 1, 2])
        obs = Obs()
        rng = np.random.default_rng(19)
        total = rng.poisson(2, size=(N_DRAWS, 2)).astype(np.int64)
        poly = rng.poisson(1, size=(N_DRAWS, 3)).astype(np.int64)
        feature = np.zeros((50, 2, 4))
        feature[:, :, 0:2] = rng.normal(size=(50, 2, 2))
        feature[:, :, 2:4] = rng.uniform(size=(50, 2, 2))
        standard = standardization_from_feature_draws(feature)
        summaries = joint_ppc_summaries(total, poly, obs, standard)
        self.assertEqual(summaries.shape, (N_DRAWS, 6))

        class Forecast:
            total_count = total
            polygon_count = poly
        first = same_law_joint_ppc(Forecast(), obs, standard, seed=123)
        second = same_law_joint_ppc(Forecast(), obs, standard, seed=123)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["add_one_p_value"], 1 / (N_DRAWS + 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)

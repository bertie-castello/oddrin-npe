"""Synthetic-only tests for Phase21; no project outcomes are loaded."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from npe_oddrin.phase21_crosssplit import (
    EXPECTED_STUDENT_BANK, FORECAST_SCHEMA, MODEL_SEEDS, N_EVENTS,
    N_FOLDS, N_REPEATS, SCORE_SCHEMA, FoldAxes, FoldObservations,
    ForecastArtifact, Standardization, aggregate_score_reports,
    context_dependence_diagnostics,
    design_records, ensemble_crps, extract_fit_logs, fold_assignment,
    fold_indices, json_sha256, make_plan, plan_assignment, score_forecast,
    sbc_diagnostics, validate_plan)
from scripts.phase21_crosssplit import _fresh_recovery


class DesignOnlyEvent:
    """Any accidental outcome access raises, including during planning."""

    def __init__(self, index: int, n_poly: int):
        self.event_id = index + 1
        self.name = f"synthetic_{index + 1}"
        self.flag = "Train"
        self.pop = torch.tensor([float(index + 1), float((index % 7) + 1)])
        self.haz_mmi = torch.zeros(2, 1 + index % 3)
        self._n_poly = n_poly
        self.poly_empty = torch.zeros(n_poly, dtype=torch.bool)

    @property
    def n_poly(self):
        return self._n_poly

    @property
    def n_haz(self):
        return self.haz_mmi.shape[1]

    @property
    def total_mort(self):
        raise AssertionError("planner touched a total outcome")

    @property
    def poly_obs(self):
        raise AssertionError("planner touched polygon outcomes")


class GuardedOutcomeEvent(DesignOnlyEvent):
    def __init__(self, index: int, n_poly: int, allowed: set[int]):
        super().__init__(index, n_poly)
        self._index = index
        self._allowed = allowed

    @property
    def total_mort(self):
        if self._index not in self._allowed:
            raise AssertionError("fit accessor touched a held-out total")
        return float(self._index % 11)

    @property
    def poly_obs(self):
        if self._index not in self._allowed:
            raise AssertionError("fit accessor touched held-out polygons")
        return torch.full((self._n_poly,), float(self._index % 5))


def synthetic_events(cls=DesignOnlyEvent, allowed=None):
    # 169*7 + 42 = 1,225 polygons.
    counts = [7] * 169 + [42]
    if cls is DesignOnlyEvent:
        return [cls(index, count) for index, count in enumerate(counts)]
    return [cls(index, count, allowed or set()) for index, count in enumerate(counts)]


def synthetic_plan():
    records = design_records(synthetic_events())
    return make_plan(records,
                     bank_manifest_sha256=EXPECTED_STUDENT_BANK["manifest"],
                     source_sha256={})


class Phase21CrossSplitTests(unittest.TestCase):
    def test_candidate_fresh_recovery_production_branch(self):
        """Exercise the branch that previously missed its NumPy import."""

        class SyntheticPrior:
            @staticmethod
            def sample(n):
                theta = torch.zeros(n, 17)
                theta[:, 14] = torch.linspace(-1.8, 1.8, n)
                return theta

        class SyntheticSimulator:
            device = torch.device("cpu")

            @staticmethod
            def simulate(theta, subset, seed, log_scale):
                self.assertEqual(subset, "Train")
                self.assertTrue(log_scale)
                return {"poly": theta.clone(),
                        "total": torch.zeros(len(theta), 1)}

        class SyntheticModel:
            @staticmethod
            def sample(draws, poly, _total):
                offset = torch.linspace(-0.5, 0.5, draws)[:, None]
                return poly[0][None, :].expand(draws, -1) + offset

        result = _fresh_recovery(
            SyntheticModel(), SyntheticSimulator(), SyntheticPrior(),
            "candidate", repeat=0, fold=0, model_seed=31)
        self.assertTrue(result["generic_sbc_passed"])
        self.assertTrue(result["candidate_specific_control"]["passed"])
        self.assertTrue(result["passed"])

    def test_context_gate_is_deterministic_and_rejects_mismatch(self):
        class ContextModel:
            @staticmethod
            def log_prob(theta, _polygon, total):
                return -100.0 * (theta[:, 0] - total[:, 0]) ** 2

        theta = torch.arange(40, dtype=torch.float32)[:, None]
        polygon = torch.zeros(40, 2)
        total = theta.clone()
        first = context_dependence_diagnostics(
            ContextModel(), theta, polygon, total, train_seed=912)
        again = context_dependence_diagnostics(
            ContextModel(), theta, polygon, total, train_seed=912)
        self.assertEqual(first, again)
        self.assertTrue(first["passed"])
        self.assertGreater(first["paired_nll_margin"], 0.01)

    def test_sbc_gate_accepts_calibrated_and_rejects_collapsed(self):
        theta = torch.zeros(24, 13)
        support = torch.linspace(-1, 1, 256)[None, :, None]
        posterior = support.expand(24, 256, 13).clone()
        calibrated = sbc_diagnostics(theta, posterior)
        self.assertTrue(calibrated["passed"])
        self.assertAlmostEqual(calibrated["rank_grand_mean"], 0.5, places=2)
        collapsed = sbc_diagnostics(theta, torch.full_like(posterior, 10.0))
        self.assertFalse(collapsed["passed"])

    def test_planner_never_reads_outcomes_and_is_repeatable(self):
        records = design_records(synthetic_events())
        first, diag_first = plan_assignment(records, 26_170_301)
        again, diag_again = plan_assignment(records, 26_170_301)
        second, _ = plan_assignment(records, 26_170_302)
        self.assertTrue(np.array_equal(first, again))
        self.assertEqual(diag_first["assignment_sha256"],
                         diag_again["assignment_sha256"])
        self.assertEqual(sorted(np.bincount(first).tolist()), [56, 57, 57])
        self.assertLessEqual(diag_first["final_objective"],
                             diag_first["initial_objective"])
        # Compare partitions, not arbitrary fold labels.
        self.assertFalse(np.array_equal(first[:, None] == first[None],
                                        second[:, None] == second[None]))

    def test_plan_recomputes_and_fails_closed_on_tampering(self):
        plan = synthetic_plan()
        validate_plan(plan)
        broken = copy.deepcopy(plan)
        broken["repeats"][0]["assignment"][0] = (
            broken["repeats"][0]["assignment"][0] + 1) % N_FOLDS
        with self.assertRaises(ValueError):
            validate_plan(broken)
        broken = copy.deepcopy(plan)
        broken["protocol"]["model_seeds"] = [31, 32, 34]
        with self.assertRaises(ValueError):
            validate_plan(broken)

    def test_fit_accessor_cannot_touch_heldout_outcomes(self):
        plan = synthetic_plan()
        fit, heldout = fold_indices(plan, 0, 0)
        events = synthetic_events(GuardedOutcomeEvent, set(fit.tolist()))
        total, polygon = extract_fit_logs(events, plan, 0, 0)
        self.assertEqual(len(total), len(fit))
        self.assertEqual(len(polygon), sum(events[i].n_poly for i in fit))
        self.assertTrue(torch.isfinite(total).all())
        self.assertTrue(set(fit).isdisjoint(set(heldout)))

    def test_empirical_crps_matches_brute_force(self):
        observed = np.array([1.0, -0.5])
        predictive = np.array([[0.0, -1.0], [2.0, 0.0], [3.0, 1.0]])
        brute = np.mean(np.abs(predictive - observed), axis=0) \
            - 0.5 * np.mean(np.abs(predictive[:, None, :]
                                   - predictive[None, :, :]), axis=(0, 1))
        np.testing.assert_allclose(ensemble_crps(observed, predictive), brute,
                                   atol=1e-14)

    def test_event_equal_score_identity_and_structural_empty_exclusion(self):
        axes = FoldAxes(event_global=np.array([0, 1]),
                        polygon_global=np.array([0, 1, 2, 3]),
                        polygon_event_position=np.array([0, 0, 1, 1]),
                        empty_polygon=np.array([False, True, False, False]),
                        nonempty_count=np.array([1, 2]))
        observations = FoldObservations(axes=axes,
                                        total_count=np.array([0, 120]),
                                        polygon_count=np.array([0, 999, 40, 80]))
        total = np.array([[0, 100], [1, 120], [0, 140], [2, 160]])
        polygon = np.array([[0, 0, 30, 70], [1, 10_000, 40, 80],
                            [0, 0, 50, 90], [2, 3, 60, 100]])
        artifact = ForecastArtifact(
            role="candidate", label="synthetic", metadata_path=Path("meta"),
            metadata_sha256="x", count_path=Path("count"), count_sha256="y",
            total_count=total, polygon_count=polygon,
            replicate=np.array([0, 0, 1, 1]), metadata={})
        standardization = Standardization(center=np.zeros((2, 4)),
                                          scale=np.ones((2, 4)), provenance={})
        score = score_forecast(artifact, observations, standardization)
        np.testing.assert_allclose(score["S"],
                                   score["C"] + score["T"] + 0.25 * score["Z"])
        # Arbitrarily changing the structurally empty column changes no score.
        changed = copy.copy(artifact)
        object.__setattr__(changed, "polygon_count", polygon.copy())
        changed.polygon_count[:, 1] = 999_999
        second = score_forecast(changed, observations, standardization)
        for metric in score:
            np.testing.assert_allclose(score[metric], second[metric], equal_nan=True)

    def test_aggregate_uses_zero_metrics_for_reporting_only(self):
        plan = synthetic_plan()
        reports = []
        for repeat in range(N_REPEATS):
            assignment = fold_assignment(plan, repeat)
            for fold in range(N_FOLDS):
                selected = np.flatnonzero(assignment == fold)
                for seed in MODEL_SEEDS:
                    rows = []
                    for index in selected:
                        row = {"global_event_index": int(index),
                               "event_id": int(index + 1)}
                        for metric, reference, delta in (
                                ("C", 1.0, -0.10), ("S", 1.5, -0.12),
                                ("T", 0.4, -0.02), ("Z", 0.2, +0.03),
                                ("zero_fraction_crps", 0.3, +0.05),
                                ("variogram", 0.5, +0.04)):
                            row[f"reference_{metric}"] = reference
                            row[f"candidate_{metric}"] = reference + delta
                            row[f"delta_{metric}"] = delta
                        rows.append(row)
                    reports.append({
                        "schema": SCORE_SCHEMA, "repeat": repeat, "fold": fold,
                        "model_seed": seed, "event_score_rows": rows,
                        "monte_carlo": {"metrics": {
                            metric: {"block_differences": [-0.1] * 8,
                                     "replicate_differences": [-0.1, -0.1]}
                            for metric in ("C", "S")}},
                    })
        aggregate = aggregate_score_reports(reports, plan)
        self.assertTrue(aggregate["decision"]["passed"])
        self.assertFalse(aggregate["decision"]["zero_metrics_used_for_selection"])
        self.assertFalse(aggregate["decision"]["variogram_used_for_selection"])
        self.assertFalse(any("variogram" in key for key in
                             aggregate["decision"]["conditions"]))
        self.assertGreater(aggregate["paired_event_bootstrap"]["metrics"][
            "zero_fraction_crps"]["mean_difference"], 0)


if __name__ == "__main__":
    unittest.main()

"""Synthetic CPU invariants for all four isolated Phase-31 candidates."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd
import torch

from npe_oddrin.data import Event, ImpactObs, IMPACT_TYPES, MultiImpact
from npe_oddrin.multisim import MultiStudentTSimulator
from npe_oddrin.phase31_multivariate import (
    A_BD_INDEX, A_DISP_INDEX, CORR_LOCAL_INDEX, LMC_WEIGHT_SLICE,
    TAU_BD_INDEX, TAU_DISP_INDEX, ImpactTauMultiTSimulator, ImpactTauPrior,
    SeparateCorrelationMultiTSimulator, SeparateCorrelationPrior,
    TwoFactorLMCMultiTSimulator, TwoFactorLMCPrior,
    VulnerabilityScaleMultiTSimulator, VulnerabilityScalePrior)


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts/phase31_multivariate_candidates.py"
SPEC = importlib.util.spec_from_file_location("phase31_multivariate_candidates",
                                              RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


def tiny_design():
    cells = 5
    event = Event(
        event_id=31, name="phase31_tiny", flag="Train",
        pop=torch.tensor([100., 120., 90., 110., 130.]),
        covs=torch.tensor([
            [1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.],
            [0., 0., 1., 0., 0.], [0., 0., 0., 1., 0.],
            [0., 0., 0., 0., 1.]]),
        haz_mmi=torch.full((cells, 1), 7.0),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1),
        exposed_idx=torch.tensor([0, 6, 12, 18, 24]), nrow=1, ncol=25,
        total_mort=float("nan"), poly_obs=torch.full((3,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2]),
                       torch.tensor([3, 4])],
        poly_empty=torch.tensor([False, False, False]))
    observations = []
    for impact in IMPACT_TYPES:
        observations.extend((
            ImpactObs(impact, "a", float("nan"), None, False, None,
                      torch.tensor([0, 1])),
            ImpactObs(impact, "b", float("nan"), None, False, None,
                      torch.tensor([2])),
            ImpactObs(impact, "c", float("nan"), None, False, None,
                      torch.tensor([3, 4])),
        ))
    multi = MultiImpact(
        event_id=31, name="phase31_tiny", flag="Train", n_cells=cells,
        aligned=True, has_buildings=True, obs=observations,
        n_buildings=torch.tensor([30., 40., 20., 35., 45.]))
    return event, multi


class Phase31MultivariateTests(unittest.TestCase):
    def test_priors_have_finite_shrunk_draws_and_exact_nulls(self):
        configurations = (
            (SeparateCorrelationPrior(), 21,
             lambda x: x.__setitem__((slice(None), CORR_LOCAL_INDEX), x[:, 14])),
            (ImpactTauPrior(), 22,
             lambda x: (x.__setitem__((slice(None), TAU_DISP_INDEX), x[:, 1]),
                        x.__setitem__((slice(None), TAU_BD_INDEX), x[:, 1]))),
            (VulnerabilityScalePrior(), 22,
             lambda x: x[:, A_DISP_INDEX:A_BD_INDEX + 1].fill_(1.0)),
            (TwoFactorLMCPrior(), 23,
             lambda x: x[:, LMC_WEIGHT_SLICE].zero_()),
        )
        for offset, (prior, dimension, make_null) in enumerate(configurations):
            torch.manual_seed(31_010 + offset)
            theta = prior.sample(8_000)
            self.assertEqual(theta.shape, (8_000, dimension))
            self.assertTrue(prior.within_support(theta).all())
            self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
            null = theta[:17].clone()
            make_null(null)
            self.assertTrue(prior.within_support(null).all())
            self.assertTrue(torch.isfinite(prior.log_prob(null)).all())
        corr = SeparateCorrelationPrior().sample(8_000)
        self.assertLess(float((corr[:, 20] - corr[:, 14]).abs().mean()), .20)
        tau = ImpactTauPrior().sample(8_000)
        self.assertLess(float((tau[:, 20:] - tau[:, 1:2]).abs().mean()), .35)
        vuln = VulnerabilityScalePrior().sample(8_000)
        self.assertAlmostEqual(float(vuln[:, 20:].mean()), 1.0, delta=.01)
        lmc = TwoFactorLMCPrior().sample(8_000)
        self.assertAlmostEqual(float(lmc[:, 20:].mean()), .2, delta=.01)

    def test_every_declared_base_submanifold_is_bit_exact(self):
        event, multi = tiny_design()
        cases = (
            (SeparateCorrelationPrior(), SeparateCorrelationMultiTSimulator,
             lambda x: x.__setitem__((slice(None), 20), x[:, 14])),
            (ImpactTauPrior(), ImpactTauMultiTSimulator,
             lambda x: (x.__setitem__((slice(None), 20), x[:, 1]),
                        x.__setitem__((slice(None), 21), x[:, 1]))),
            (VulnerabilityScalePrior(), VulnerabilityScaleMultiTSimulator,
             lambda x: x[:, 20:22].fill_(1.0)),
            (TwoFactorLMCPrior(), TwoFactorLMCMultiTSimulator,
             lambda x: x[:, 20:23].zero_()),
        )
        for offset, (prior, simulator_type, make_null) in enumerate(cases):
            torch.manual_seed(31_020 + offset)
            theta = prior.sample(19)
            make_null(theta)
            base = MultiStudentTSimulator([event], [multi])
            candidate = simulator_type([event], [multi])
            seed = 31_200 + offset
            expected = base.simulate(theta[:, :20], subset="All", seed=seed,
                                     log_scale=False)
            actual = candidate.simulate(theta, subset="All", seed=seed,
                                        log_scale=False)
            self.assertTrue(torch.equal(expected["total"], actual["total"]))
            self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_separate_correlations_recover_distinct_event_and_local_covariance(self):
        event, multi = tiny_design()
        rows = 24_000
        theta = SeparateCorrelationPrior().sample(rows)
        theta[:, 0] = theta[:, 12] = theta[:, 13] = .7
        theta[:, 1] = 1.0
        theta[:, 14] = .20
        theta[:, 19] = 200.0
        theta[:, 20] = .75
        # This test calls the private error primitive directly with CPU
        # tensors.  Pin the simulator to CPU so the test contract is stable
        # on both GPU and CPU hosts; the public simulation path separately
        # tests automatic device transfer.
        simulator = SeparateCorrelationMultiTSimulator(
            [event], [multi], device="cpu")
        torch.manual_seed(31_030)
        event_error, local_error = simulator._draw_errors_multi(
            0, theta, theta[:, [0, 12, 13]], theta[:, 1])
        event_corr = float(torch.corrcoef(event_error[:, :2, 0].T)[0, 1])
        local_corr = float(torch.corrcoef(local_error[:, :2, 0].T)[0, 1])
        self.assertAlmostEqual(event_corr, .20, delta=.035)
        self.assertAlmostEqual(local_corr, .75, delta=.035)
        self.assertAlmostEqual(float(event_error[:, 0].std()), .7, delta=.025)
        self.assertAlmostEqual(float(local_error[:, 0].std()), .7, delta=.035)

    def test_impact_tau_controls_local_to_event_marginal_scale_ratios(self):
        event, multi = tiny_design()
        rows = 24_000
        theta = ImpactTauPrior().sample(rows)
        theta[:, 0] = theta[:, 12] = theta[:, 13] = .7
        theta[:, 1] = .25
        theta[:, 20] = .75
        theta[:, 21] = 1.50
        theta[:, 14] = 0.0
        theta[:, 19] = 200.0
        simulator = ImpactTauMultiTSimulator(
            [event], [multi], device="cpu")
        torch.manual_seed(31_040)
        event_error, local_error = simulator._draw_errors_multi(
            0, theta, theta[:, [0, 12, 13]], theta[:, 1])
        observed = (local_error[:, :, 0].std(0)
                    / event_error[:, :, 0].std(0))
        torch.testing.assert_close(
            observed, torch.tensor([.25, .75, 1.50]), atol=.04, rtol=.04)

    def test_vulnerability_multiplier_leaves_mortality_predictor_fixed(self):
        intensity = torch.tensor([[[7.0, 8.0]]])
        vulnerability = torch.tensor([[[.4, -.2]]])
        multiplier = torch.tensor([[[1.0], [1.5], [.5]]])
        damage = VulnerabilityScaleMultiTSimulator.impact_damage(
            intensity, vulnerability, multiplier)
        self.assertTrue(torch.equal(damage[:, 0],
                                    (intensity + vulnerability)[:, 0]))
        torch.testing.assert_close(damage[:, 1],
                                   torch.tensor([[7.6, 7.7]]))
        torch.testing.assert_close(damage[:, 2],
                                   torch.tensor([[7.2, 7.9]]))
        base = VulnerabilityScaleMultiTSimulator.impact_damage(
            intensity, vulnerability, torch.ones_like(multiplier))
        self.assertTrue(torch.equal(base[:, 0], base[:, 1]))
        self.assertTrue(torch.equal(base[:, 1], base[:, 2]))

    def test_twofactor_lmc_covariance_has_unit_margins_and_expected_cross_impact(self):
        rho = torch.tensor([.60])
        weight = torch.tensor([[.25, .50, .75]])
        covariance = TwoFactorLMCMultiTSimulator.covariance(rho, weight)[0]
        torch.testing.assert_close(torch.diag(covariance), torch.ones(3))
        expected_01 = (.75 ** .5) * (.50 ** .5) * .60
        self.assertAlmostEqual(float(covariance[0, 1]), expected_01, places=6)
        separated = TwoFactorLMCMultiTSimulator.covariance(
            rho, weight, correlation_long=.4, correlation_short=.1)[0]
        self.assertAlmostEqual(float(separated[0, 0]), .75 * .4 + .25 * .1,
                               places=6)

        rows = 60_000
        generator = torch.Generator().manual_seed(31_050)
        raw = torch.randn(rows, 3, 1, generator=generator)
        chol = MultiStudentTSimulator._corr_chol(
            torch.full((rows,), .60), torch.float32, torch.device("cpu"))
        long = chol @ raw
        short = torch.randn(rows, 3, 1, generator=generator)
        mixed = TwoFactorLMCMultiTSimulator.mix_fields(
            weight.expand(rows, -1), long, short)
        empirical = torch.cov(mixed[:, :, 0].T)
        torch.testing.assert_close(empirical, covariance, atol=.025, rtol=.04)

    def test_nonnull_explicit_rng_repeats_and_lmc_private_stream_is_isolated(self):
        event, multi = tiny_design()
        cases = (
            (SeparateCorrelationPrior(), SeparateCorrelationMultiTSimulator,
             lambda x: x[:, 20].fill_(.8)),
            (ImpactTauPrior(), ImpactTauMultiTSimulator,
             lambda x: (x[:, 20].fill_(.8), x[:, 21].fill_(1.2))),
            (VulnerabilityScalePrior(), VulnerabilityScaleMultiTSimulator,
             lambda x: (x[:, 20].fill_(.8), x[:, 21].fill_(1.2))),
            (TwoFactorLMCPrior(), TwoFactorLMCMultiTSimulator,
             lambda x: x[:, 20:23].fill_(.5)),
        )
        for offset, (prior, simulator_type, make_nonnull) in enumerate(cases):
            theta = prior.sample(11)
            make_nonnull(theta)
            simulator = simulator_type([event], [multi])
            seed = 31_600 + offset
            first = simulator.simulate(theta, subset="All", seed=seed,
                                       log_scale=False)
            repeated = simulator.simulate(theta, subset="All", seed=seed,
                                          log_scale=False)
            changed = simulator.simulate(theta, subset="All", seed=seed + 100,
                                         log_scale=False)
            self.assertTrue(torch.equal(first["total"], repeated["total"]))
            self.assertTrue(torch.equal(first["poly"], repeated["poly"]))
            self.assertFalse(torch.equal(first["total"], changed["total"]))
            self.assertTrue(torch.equal(first["total"], first["total"].round()))
            self.assertGreaterEqual(float(first["total"].min()), 0.0)

        lmc = TwoFactorLMCMultiTSimulator([event], [multi])
        lmc._lmc_outer_seed = 31_700
        torch.manual_seed(31_700)
        before = torch.random.get_rng_state().clone()
        first = lmc._short_field(0, 9)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first, lmc._short_field(0, 9)))

    def test_unified_runner_contract_is_phase30_eval17_compatible(self):
        expected = {"separate_corr": 21, "impact_tau": 22,
                    "vulnerability_scale": 22, "twofactor_lmc": 23}
        self.assertEqual(set(RUNNER.VARIANTS), set(expected))
        for variant, dimension in expected.items():
            spec = RUNNER.VARIANTS[variant]
            self.assertEqual(len(spec["parameter_names"]), dimension)
            self.assertIn("simbank_phase31_", str(spec["bank"]))
        self.assertEqual((RUNNER.phase30.REPLICATES, RUNNER.phase30.DRAWS),
                         (2, 2_048))
        self.assertEqual(RUNNER.DEFAULT_SEED, 31)
        source = RUNNER_PATH.read_text()
        self.assertIn("evaluator.production", source)
        self.assertIn("raw_integer_joint_counts_used", source)
        self.assertIn("forecast_persisted_before_ppc", source)
        self.assertIn("real_test_outcomes_accessed_or_scored", source)
        self.assertNotIn("multi_event_totals(", source)

    def test_runner_provenance_covers_scientific_and_embedding_dependencies(self):
        source = RUNNER._source_record()
        for dependency in (
                "npe_oddrin/phase31_multivariate.py", "npe_oddrin/priors.py",
                "npe_oddrin/twoscale.py", "npe_oddrin/summaries.py"):
            self.assertIn(dependency, source)
            self.assertEqual(len(source[dependency]), 64)

    def test_partial_bank_preflight_rejects_gaps_and_extra_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)
            (bank / "chunk_0000.pt").touch()
            (bank / "chunk_0001.pt").touch()
            RUNNER._preflight_partial_bank(bank)
            (bank / "chunk_0003.pt").touch()
            with self.assertRaisesRegex(RuntimeError, "contiguous frozen prefix"):
                RUNNER._preflight_partial_bank(bank)

        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)
            for index in range(RUNNER.phase30.BANK_ROWS // 512 + 1):
                (bank / f"chunk_{index:04d}.pt").touch()
            with self.assertRaisesRegex(RuntimeError, "contiguous frozen prefix"):
                RUNNER._preflight_partial_bank(bank)

    def test_train_only_outcome_loader_excludes_heldout_totals_and_polygons(self):
        events, multi, rows = [], [], []
        for event_id in range(1, 114):
            events.append(SimpleNamespace(event_id=event_id, flag="Train"))
            observations = [ImpactObs(
                impact, impact, float(event_id + impact_index), None, False,
                None, torch.tensor([0]))
                for impact_index, impact in enumerate(IMPACT_TYPES)]
            multi.append(MultiImpact(
                event_id=event_id, name=str(event_id), flag="Train", n_cells=1,
                aligned=True, has_buildings=True, obs=observations,
                n_buildings=torch.ones(1)))
            rows.extend({"event_i": event_id, "impact": impact,
                         "observed": float(event_id + impact_index)}
                        for impact_index, impact in enumerate(IMPACT_TYPES))
        events.append(SimpleNamespace(event_id=999, flag="Test"))
        multi.append(MultiImpact(
            event_id=999, name="heldout", flag="Test", n_cells=1,
            aligned=True, has_buildings=True,
            obs=[ImpactObs(impact, impact, 1e12, None, False, None,
                           torch.tensor([0])) for impact in IMPACT_TYPES],
            n_buildings=torch.ones(1)))
        rows.extend({"event_i": 999, "impact": impact, "observed": 1e12}
                    for impact in IMPACT_TYPES)

        with tempfile.TemporaryDirectory() as directory:
            totals = Path(directory) / "totals.feather"
            pd.DataFrame(rows).to_feather(totals)
            polygon, total, firewall = RUNNER._training_joint_observation(
                events, multi, totals)
        self.assertEqual(polygon.shape, (1, 113 * len(IMPACT_TYPES)))
        self.assertEqual(total.shape, (1, 113, len(IMPACT_TYPES)))
        self.assertLess(float(polygon.max()), 10.0)
        self.assertLess(float(total.max()), 10.0)
        self.assertFalse(firewall["test_outcomes_selected_or_scored"])
        self.assertFalse(firewall["test_total_numeric_values_materialized"])
        self.assertTrue(
            firewall["total_table_filtered_to_train_event_ids_before_materialization"])

    def test_seed31_guard_rejects_filename_only_completion(self):
        original = RUNNER.OUTPUT_DIR
        with tempfile.TemporaryDirectory() as directory:
            RUNNER.OUTPUT_DIR = Path(directory)
            meta = RUNNER.OUTPUT_DIR / "phase31_separate_corr_s31_meta.json"
            meta.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "metadata provenance"):
                RUNNER._validate_seed31_completion(
                    "separate_corr", {"manifest_sha256": "candidate-bank"},
                    {"manifest_sha256": "standard-bank"})
        RUNNER.OUTPUT_DIR = original

    def test_completed_bank_path_is_explicitly_immutable(self):
        source = RUNNER_PATH.read_text()
        self.assertIn('status == "complete"', source)
        self.assertIn("completed bank changed", source)
        self.assertIn("return previous", source)


if __name__ == "__main__":
    unittest.main()

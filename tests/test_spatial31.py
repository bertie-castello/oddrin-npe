"""Exact synthetic tests for the isolated Phase-31 spatial candidates."""

from __future__ import annotations

import math
import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator
from npe_oddrin.spatial31 import (
    EXP_RANGE_KM, MATCH_DISTANCE_KM, MATERN32_ELL_KM,
    KmExponentialStudentTSimulator, KmMatern32NuggetStudentTSimulator,
    KmMatern32StudentTSimulator, PhysicalKmGRFSampler,
    SmoothMMIThresholdStudentTSimulator, SmoothThresholdPrior,
    exact_physical_covariance, exponential_correlation, matern32_correlation,
    physical_grid_spacing, smooth_mmi_activation,
    variance_preserving_nugget)


def tiny_event() -> Event:
    return Event(
        event_id=1, name="phase31-tiny", flag="Train",
        pop=torch.tensor([100., 120., 90., 110.]),
        covs=torch.zeros(4, 5),
        haz_mmi=torch.tensor([[4.0], [4.3], [4.45], [7.0]]),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(4),
        nrow=2, ncol=2, total_mort=float("nan"),
        poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.tensor([False, False]))


class Phase31SpatialTests(unittest.TestCase):
    def test_matern_is_exactly_matched_at_111km(self):
        exponential = float(exponential_correlation(MATCH_DISTANCE_KM))
        matern = float(matern32_correlation(MATCH_DISTANCE_KM))
        self.assertAlmostEqual(exponential, math.exp(-1), places=14)
        self.assertAlmostEqual(matern, exponential, places=14)
        self.assertAlmostEqual(EXP_RANGE_KM, 111.0)
        self.assertAlmostEqual(MATERN32_ELL_KM, 89.58076923966478, places=12)

    def test_longitude_spacing_has_cosine_correction(self):
        dy, dx = physical_grid_spacing(60.0)
        self.assertAlmostEqual(dx / dy, .5, places=14)
        covariance = exact_physical_covariance(
            2, torch.tensor([0, 1, 2]), 60.0, "exponential")
        self.assertAlmostEqual(float(covariance[0, 1]),
                               math.exp(-dx / EXP_RANGE_KM), places=12)
        self.assertAlmostEqual(float(covariance[0, 2]),
                               math.exp(-dy / EXP_RANGE_KM), places=12)
        self.assertGreater(float(covariance[0, 1]), float(covariance[0, 2]))

    def test_cholesky_sampler_covariance_and_seed_repeat(self):
        index = torch.tensor([0, 1, 4, 5])
        expected = exact_physical_covariance(4, index, 45.0, "matern32")
        first_sampler = PhysicalKmGRFSampler(
            4, 4, index, 45.0, "matern32", cholesky_max_cells=100)
        torch.manual_seed(31_001)
        first = first_sampler.draw(40_000)
        empirical = torch.cov(first.T.to(torch.float64))
        self.assertLess(float((empirical - expected).abs().max()), .025)
        torch.manual_seed(31_002)
        one = first_sampler.draw(9)
        first_sampler.reset()
        torch.manual_seed(31_002)
        two = first_sampler.draw(9)
        self.assertTrue(torch.equal(one, two))

    def test_explicit_simulator_seed_repeats_raw_integer_counts(self):
        event = tiny_event()
        torch.manual_seed(31_003)
        theta = StudentTPrior().sample(12)
        simulator = KmExponentialStudentTSimulator(
            [event], [60.0], device="cpu")
        one = simulator.simulate(theta, subset="All", seed=31_004,
                                 log_scale=False)
        two = simulator.simulate(theta, subset="All", seed=31_004,
                                 log_scale=False)
        self.assertTrue(torch.equal(one["total"], two["total"]))
        self.assertTrue(torch.equal(one["poly"], two["poly"]))
        self.assertTrue(torch.equal(one["total"], one["total"].round()))
        self.assertTrue(torch.equal(one["poly"], one["poly"].round()))
        self.assertFalse(bool((one["total"] < 0).any()))
        self.assertFalse(bool((one["poly"] < 0).any()))

    def test_fft_sampler_seed_repeat_and_finite_unit_scale(self):
        index = torch.tensor([0, 1, 8, 9])
        sampler = PhysicalKmGRFSampler(
            8, 8, index, 50.0, "matern32", cholesky_max_cells=0)
        torch.manual_seed(31_004_1)
        one = sampler.draw(3)
        sampler.reset()
        torch.manual_seed(31_004_1)
        two = sampler.draw(3)
        self.assertTrue(torch.equal(one, two))
        self.assertEqual(one.shape, (3, 4))
        self.assertTrue(bool(torch.isfinite(one).all()))

    def test_matern_nugget_eta_zero_is_bit_exact(self):
        event = tiny_event()
        torch.manual_seed(31_005)
        base_theta = StudentTPrior().sample(11)
        augmented = torch.cat((base_theta, torch.zeros(11, 1)), 1)
        base = KmMatern32StudentTSimulator([event], [35.0], device="cpu")
        candidate = KmMatern32NuggetStudentTSimulator(
            [event], [35.0], device="cpu")
        expected = base.simulate(base_theta, subset="All", seed=31_006,
                                 log_scale=False)
        actual = candidate.simulate(augmented, subset="All", seed=31_006,
                                    log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_nugget_mixture_preserves_variance(self):
        generator = torch.Generator().manual_seed(31_007)
        structured = torch.randn(100_000, 3, generator=generator)
        independent = torch.randn(100_000, 3, generator=generator)
        for eta in (0.0, .2, .8, 1.0):
            mixed = variance_preserving_nugget(
                structured, independent, torch.full((len(structured),), eta))
            self.assertAlmostEqual(float(mixed.var()), 1.0, delta=.015)

    def test_positive_nugget_has_private_repeatable_rng_and_raw_counts(self):
        event = tiny_event()
        torch.manual_seed(31_007_1)
        theta = torch.cat((StudentTPrior().sample(10),
                           torch.full((10, 1), .25)), dim=1)
        simulator = KmMatern32NuggetStudentTSimulator(
            [event], [35.0], device="cpu")
        one = simulator.simulate(theta, subset="All", seed=31_007_2,
                                 log_scale=False)
        two = simulator.simulate(theta, subset="All", seed=31_007_2,
                                 log_scale=False)
        self.assertTrue(torch.equal(one["total"], two["total"]))
        self.assertTrue(torch.equal(one["poly"], two["poly"]))
        self.assertTrue(torch.equal(one["total"], one["total"].round()))
        self.assertTrue(torch.equal(one["poly"], one["poly"].round()))

    def test_smooth_activation_is_compact_monotone_and_exact_at_null(self):
        mmi = torch.tensor([3.9, 4.0, 4.3, 4.6, 4.7])
        activation = smooth_mmi_activation(mmi, torch.tensor([0.0, .3]))
        self.assertTrue(torch.equal(
            activation[0], torch.tensor([0., 0., 1., 1., 1.])))
        self.assertEqual(float(activation[1, 0]), 0.0)
        self.assertAlmostEqual(float(activation[1, 2]), .5, places=6)
        self.assertEqual(float(activation[1, 4]), 1.0)
        self.assertTrue(bool((activation[1, 1:] >= activation[1, :-1]).all()))

    def test_smooth_width_zero_is_bit_exact_student_t(self):
        event = tiny_event()
        torch.manual_seed(31_008)
        base_theta = StudentTPrior().sample(13)
        augmented = torch.cat((base_theta, torch.zeros(13, 1)), 1)
        base = StudentTSimulator([event], device="cpu")
        candidate = SmoothMMIThresholdStudentTSimulator([event], device="cpu")
        expected = base.simulate(base_theta, subset="All", seed=31_009,
                                 log_scale=False)
        actual = candidate.simulate(augmented, subset="All", seed=31_009,
                                    log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))

    def test_positive_smooth_width_repeats_raw_integer_counts(self):
        event = tiny_event()
        torch.manual_seed(31_009_1)
        theta = torch.cat((StudentTPrior().sample(10),
                           torch.full((10, 1), .2)), dim=1)
        simulator = SmoothMMIThresholdStudentTSimulator([event], device="cpu")
        one = simulator.simulate(theta, subset="All", seed=31_009_2,
                                 log_scale=False)
        two = simulator.simulate(theta, subset="All", seed=31_009_2,
                                 log_scale=False)
        self.assertTrue(torch.equal(one["total"], two["total"]))
        self.assertTrue(torch.equal(one["poly"], two["poly"]))
        self.assertTrue(torch.equal(one["total"], one["total"].round()))
        self.assertTrue(torch.equal(one["poly"], one["poly"].round()))

    def test_smooth_prior_support_and_private_parameter(self):
        torch.manual_seed(31_010)
        prior = SmoothThresholdPrior()
        theta = prior.sample(2_000)
        self.assertEqual(theta.shape, (2_000, 14))
        self.assertTrue(bool(torch.isfinite(prior.log_prob(theta)).all()))
        self.assertTrue(bool((theta[:, 13] >= 0).all()))
        self.assertTrue(bool((theta[:, 13] <= .3).all()))
        invalid = theta[:1].clone(); invalid[:, 13] = .31
        self.assertTrue(bool(torch.isneginf(prior.log_prob(invalid)).all()))


if __name__ == "__main__":
    unittest.main()

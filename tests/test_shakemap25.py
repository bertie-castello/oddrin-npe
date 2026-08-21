"""Synthetic-only tests for Phase25; no outcome-bearing loader is imported."""

import math
import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.shakemap25 import (
    C_INDEX, FixedMMIFieldSampler, LB13_WEIGHTS,
    ShakeMapUncertaintyPrior, ShakeMapUncertaintyStudentTSimulator,
    correlation_at_distance, perturb_mmi)


def _event(mmi=None):
    if mmi is None:
        mmi = torch.tensor([[4.2], [4.4], [6.0], [8.0]])
    return Event(
        event_id=1, name="synthetic", flag="Train",
        pop=torch.tensor([100., 80., 60., 40.]),
        covs=torch.zeros(4, 5), haz_mmi=mmi,
        night=torch.zeros(mmi.shape[1]),
        first_haz=torch.zeros(mmi.shape[1]),
        first_haz_night=torch.zeros(mmi.shape[1]),
        exposed_idx=torch.arange(4), nrow=2, ncol=2,
        total_mort=float("nan"), poly_obs=torch.full((2,), torch.nan),
        poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
        poly_empty=torch.zeros(2, dtype=torch.bool))


class _OnesField:
    components = ()

    def draw(self, n):
        return torch.ones(n, 4)

    def seed(self, seed):
        pass


class ShakeMap25Tests(unittest.TestCase):
    def test_fixed_correlation_formulas_and_unit_diagonal(self):
        distance = torch.tensor([0., 10., 50.], dtype=torch.float64)
        lb = correlation_at_distance(distance, "lb13")
        short, long, nugget = LB13_WEIGHTS
        expected = (short * torch.exp(-distance / (20 / 3))
                    + long * torch.exp(-distance / (70 / 3))
                    + nugget * (distance == 0))
        self.assertTrue(torch.allclose(lb, expected))
        self.assertAlmostEqual(float(lb[0]), 1.0, places=12)
        self.assertTrue(torch.all(lb[1:] < lb[:-1]))
        jb = correlation_at_distance(distance, "jb09")
        self.assertAlmostEqual(float(jb[0]), 1.0, places=12)
        self.assertTrue(torch.all(jb[1:] < jb[:-1]))
        with self.assertRaises(ValueError):
            correlation_at_distance(torch.tensor([-1.]), "lb13")

    def test_prior_support_null_endpoint_and_mean(self):
        torch.manual_seed(25)
        prior = ShakeMapUncertaintyPrior()
        theta = prior.sample(20_000)
        self.assertEqual(theta.shape, (20_000, 14))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        self.assertAlmostEqual(float(theta[:, C_INDEX].mean()), .2, delta=.01)
        boundary = theta[:1].clone()
        boundary[:, C_INDEX] = 0
        self.assertTrue(torch.isfinite(prior.log_prob(boundary)).all())
        boundary[:, C_INDEX] = 1
        self.assertTrue(torch.isneginf(prior.log_prob(boundary)).all())

    def test_c_zero_is_bit_exact_student_t_baseline(self):
        event = _event()
        torch.manual_seed(26)
        theta = ShakeMapUncertaintyPrior().sample(7)
        theta[:, C_INDEX] = 0
        base = StudentTSimulator([event])
        candidate = ShakeMapUncertaintyStudentTSimulator(
            [event], [torch.ones_like(event.haz_mmi)], [35.0])
        expected = base.simulate(theta[:, :C_INDEX], seed=25_001,
                                 log_scale=False)
        actual = candidate.simulate(theta, seed=25_001, log_scale=False)
        self.assertTrue(torch.equal(actual["total"], expected["total"]))
        self.assertTrue(torch.equal(actual["poly"], expected["poly"]))

    def test_unavailable_event_is_exact_nominal_for_every_c(self):
        event = _event()
        torch.manual_seed(27)
        theta = ShakeMapUncertaintyPrior().sample(9)
        theta[:, C_INDEX] = torch.linspace(0, 1, len(theta))
        base = StudentTSimulator([event])
        candidate = ShakeMapUncertaintyStudentTSimulator(
            [event], [None], [35.0])
        expected = base.simulate(theta[:, :C_INDEX], seed=25_002,
                                 log_scale=False)
        actual = candidate.simulate(theta, seed=25_002, log_scale=False)
        self.assertTrue(torch.equal(actual["total"], expected["total"]))
        self.assertTrue(torch.equal(actual["poly"], expected["poly"]))

    def test_invalid_relevant_sd_fails_instead_of_imputation(self):
        event = _event()
        invalid = torch.ones_like(event.haz_mmi)
        invalid[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid relevant hazSD"):
            ShakeMapUncertaintyStudentTSimulator(
                [event], [invalid], [35.0])

    def test_public_seed_replay_and_seedless_advance(self):
        event = _event()
        theta = ShakeMapUncertaintyPrior().sample(5)
        theta[:, C_INDEX] = .5
        candidate = ShakeMapUncertaintyStudentTSimulator(
            [event], [torch.ones_like(event.haz_mmi)], [35.0])
        first = candidate.simulate(theta, seed=25_003, log_scale=False)
        second = candidate.simulate(theta, seed=25_003, log_scale=False)
        self.assertTrue(torch.equal(first["total"], second["total"]))
        self.assertTrue(torch.equal(first["poly"], second["poly"]))
        candidate._mmi_outer_seed = int(torch.initial_seed())
        field = candidate._field_for(0, 0)
        field.seed(25_004)
        a, b = field.draw(5), field.draw(5)
        self.assertFalse(torch.equal(a, b))
        field.seed(25_004)
        self.assertTrue(torch.equal(a, field.draw(5)))

    def test_field_empirical_marginal_and_neighbour_correlation(self):
        # Cholesky path: adjacent east/west cells at latitude zero are 4.63 km
        # apart.  Sampling checks the implemented covariance, not only its
        # closed-form helper.
        sampler = FixedMMIFieldSampler(
            1, 2, torch.tensor([0, 1]), 0.0, "lb13")
        sampler.seed(25_005)
        draw = sampler.draw(12_000)
        self.assertAlmostEqual(float(draw.var(0, unbiased=False).mean()),
                               1.0, delta=.04)
        empirical = float(torch.corrcoef(draw.T)[0, 1])
        expected = float(correlation_at_distance(111.195 * 2.5 / 60, "lb13"))
        self.assertAlmostEqual(empirical, expected, delta=.035)

    def test_positive_c_perturbs_before_threshold_and_clips_mmi(self):
        nominal = torch.tensor([4.2, 4.4, 9.8, 10.0])
        sd = torch.ones(4)
        field = torch.tensor([[1., -1., 1., 3.], [-10., 0., 0., 0.]])
        actual = perturb_mmi(nominal, sd, field, torch.tensor([1., .5]))
        expected = torch.tensor([[5.2, 3.4, 10., 10.],
                                 [1., 4.4, 9.8, 10.]])
        self.assertTrue(torch.equal(actual, expected))
        below = actual < 4.3
        self.assertFalse(bool(below[0, 0]))  # perturbation acts before h0
        self.assertTrue(bool(below[0, 1]))


if __name__ == "__main__":
    unittest.main()

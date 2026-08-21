import unittest

import torch

from npe_oddrin.data import Event
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator
from npe_oddrin.separate_nu27 import (
    SeparateNuPrior, SeparateNuStudentTSimulator,
)


def tiny_event():
    return Event(
        event_id=1, name="phase27-tiny", flag="Train",
        pop=torch.tensor([200.0, 300.0, 400.0]),
        covs=torch.zeros(3, 5),
        haz_mmi=torch.tensor([[6.5], [7.0], [7.5]]),
        night=torch.zeros(1), first_haz=torch.zeros(1),
        first_haz_night=torch.zeros(1), exposed_idx=torch.arange(3),
        nrow=1, ncol=3, total_mort=float("nan"),
        poly_obs=torch.full((3,), torch.nan),
        poly_cell_idx=[torch.tensor([0]), torch.tensor([1]), torch.tensor([2])],
        poly_empty=torch.tensor([False, False, False]))


class SeparateNu27Tests(unittest.TestCase):
    def test_prior_shape_support_and_density(self):
        torch.manual_seed(27)
        prior = SeparateNuPrior()
        theta = prior.sample(1024)
        self.assertEqual(theta.shape, (1024, 14))
        self.assertTrue(prior.within_support(theta).all())
        self.assertTrue(torch.isfinite(prior.log_prob(theta)).all())
        bad = theta[:1].clone()
        bad[:, 13] = 30.01
        self.assertFalse(prior.within_support(bad).any())
        self.assertTrue(torch.isneginf(prior.log_prob(bad)).all())

    def test_exact_diagonal_is_public_bit_exact(self):
        torch.manual_seed(2701)
        base_theta = StudentTPrior().sample(9)
        candidate_theta = torch.cat((base_theta, base_theta[:, 12:13]), 1)
        baseline = StudentTSimulator([tiny_event()], device="cpu")
        candidate = SeparateNuStudentTSimulator([tiny_event()], device="cpu")
        expected = baseline.simulate(
            base_theta, subset="Train", seed=27_101, log_scale=False)
        actual = candidate.simulate(
            candidate_theta, subset="Train", seed=27_101, log_scale=False)
        self.assertTrue(torch.equal(expected["total"], actual["total"]))
        self.assertTrue(torch.equal(expected["poly"], actual["poly"]))
        self.assertTrue(torch.equal(expected["event_index"], actual["event_index"]))

    def test_explicit_seed_repeats_off_diagonal(self):
        torch.manual_seed(2702)
        theta = SeparateNuPrior().sample(7)
        theta[:, 12] = 3.0
        theta[:, 13] = 24.0
        simulator = SeparateNuStudentTSimulator([tiny_event()], device="cpu")
        first = simulator.simulate(theta, seed=27_102, log_scale=False)
        second = simulator.simulate(theta, seed=27_102, log_scale=False)
        self.assertTrue(torch.equal(first["total"], second["total"]))
        self.assertTrue(torch.equal(first["poly"], second["poly"]))

    def test_separate_indices_change_the_intended_latent_margins(self):
        # Direct latent draws avoid low-count binomial noise in this invariant.
        event = tiny_event()
        simulator = SeparateNuStudentTSimulator([event], device="cpu")
        n = 20_000
        base = SeparateNuPrior().sample(n)
        base[:, 0] = 1.0
        base[:, 1] = 1.0
        event_heavy = base.clone()
        event_heavy[:, 12], event_heavy[:, 13] = 2.5, 30.0
        local_heavy = base.clone()
        local_heavy[:, 12], local_heavy[:, 13] = 30.0, 2.5

        torch.manual_seed(27_103)
        eps_e, xi_e = simulator._draw_errors(
            0, event_heavy, event_heavy[:, 0], event_heavy[:, 1])
        simulator.reset_rng_buffers()
        torch.manual_seed(27_104)
        eps_l, xi_l = simulator._draw_errors(
            0, local_heavy, local_heavy[:, 0], local_heavy[:, 1])
        self.assertGreater(torch.quantile(eps_e.abs(), .99).item(),
                           torch.quantile(eps_l.abs(), .99).item())
        self.assertGreater(torch.quantile(xi_l[:, 0].abs(), .99).item(),
                           torch.quantile(xi_e[:, 0].abs(), .99).item())


if __name__ == "__main__":
    unittest.main()
